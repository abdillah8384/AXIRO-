//! Perulangan angka (`fastloop::Region`) diterjemahkan ke kode mesin saat program berjalan.
//! Hasilnya sama bit demi bit dengan penafsir: tidak ada penyusunan ulang operasi pecahan.
//! Pencacah yang selalu bulat disimpan sebagai bilangan bulat, sehingga indeks array tidak perlu dikonversi.
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

use super::{simd, LIM, defs, target, uses, Ten, I, R, T0, UNSET};

type Halt = extern "C" fn(*const c_void) -> i32;
pub type Entry = extern "C" fn(*mut f64, *const Ten, *const c_void, Halt, i64) -> u32;

pub struct Native { pub f: Entry, pub ints: Vec<R>, module: Option<JITModule> }
// SAFETY: kode sudah selesai dibuat dan hanya dibaca
unsafe impl Send for Native {}
unsafe impl Sync for Native {}
impl Drop for Native { fn drop(&mut self) { if let Some(m) = self.module.take() { unsafe { m.free_memory() } } } }

/// Bilangan bulat yang aman dihitung sebagai i64 dan f64 dengan hasil sama (bukan -0).
pub fn whole(v: f64) -> bool { v.fract() == 0.0 && v.abs() <= (1u64 << 50) as f64 && !(v == 0.0 && v.is_sign_negative()) }

struct Tr<'a, 'b> { fb: &'a mut FunctionBuilder<'b>, int: Vec<bool>, konst: HashMap<R, f64>, f: HashMap<R, Value>, i: HashMap<R, Value>, live: HashSet<R> }
impl Tr<'_, '_> {
    fn f(&mut self, r: R) -> Value {
        if let Some(v) = self.f.get(&r) { return *v; }
        let v = if let Some(k) = self.konst.get(&r) { let k = *k; self.fb.ins().f64const(k) }
            else if let Some(i) = self.i.get(&r).copied() { self.fb.ins().fcvt_from_sint(types::F64, i) }
            else if self.int[r as usize] { let i = self.fb.use_var(Variable::from_u32(r as u32)); self.fb.ins().fcvt_from_sint(types::F64, i) }
            else { self.fb.use_var(Variable::from_u32(r as u32)) };
        self.f.insert(r, v);
        v
    }
    fn i(&mut self, r: R) -> Option<Value> {
        if let Some(v) = self.i.get(&r) { return Some(*v); }
        let v = if let Some(k) = self.konst.get(&r) { if !whole(*k) { return None; } let k = *k as i64; self.fb.ins().iconst(types::I64, k) }
            else if self.int[r as usize] { self.fb.use_var(Variable::from_u32(r as u32)) } else { return None };
        self.i.insert(r, v);
        Some(v)
    }
    fn set_f(&mut self, r: R, v: Value) {
        self.i.remove(&r); self.f.insert(r, v);
        if (r as usize) < T0 || self.live.contains(&r) { self.fb.def_var(Variable::from_u32(r as u32), v); }
    }
    fn set_i(&mut self, r: R, v: Value) {
        self.f.remove(&r); self.i.insert(r, v);
        if self.int[r as usize] { self.fb.def_var(Variable::from_u32(r as u32), v); }
        else if (r as usize) < T0 || self.live.contains(&r) { let x = self.f(r); self.fb.def_var(Variable::from_u32(r as u32), x); }
    }
    /// Indeks sebagai i64; galat (bukan bulat) menjadi -1 sehingga pemeriksaan batas tak bertanda menolaknya.
    fn ix(&mut self, r: R) -> Value {
        if let Some(v) = self.i(r) { return v; }
        let x = self.f(r);
        let k = self.fb.ins().fcvt_to_sint_sat(types::I64, x);
        let b = self.fb.ins().fcvt_from_sint(types::F64, k);
        let ok = self.fb.ins().fcmp(FloatCC::Equal, b, x);
        let bad = self.fb.ins().iconst(types::I64, -1);
        self.fb.ins().select(ok, k, bad)
    }
    fn cond(&mut self, k: u8, a: R, b: R) -> Value {
        if let (Some(x), Some(y)) = (self.i(a), self.i(b)) {
            let c = [IntCC::SignedLessThan, IntCC::SignedGreaterThan, IntCC::SignedLessThanOrEqual, IntCC::SignedGreaterThanOrEqual, IntCC::Equal, IntCC::NotEqual][k as usize];
            return self.fb.ins().icmp(c, x, y);
        }
        let (x, y) = (self.f(a), self.f(b));
        if k < 4 { return self.fb.ins().fcmp([FloatCC::LessThan, FloatCC::GreaterThan, FloatCC::LessThanOrEqual, FloatCC::GreaterThanOrEqual][k as usize], x, y); }
        let d = self.fb.ins().fsub(x, y);
        let d = self.fb.ins().fabs(d);
        let e = self.fb.ins().f64const(1e-12);
        self.fb.ins().fcmp(if k == 4 { FloatCC::LessThan } else { FloatCC::GreaterThanOrEqual }, d, e)
    }
}

/// `g` adalah isi register saat ini: dipakai untuk memutuskan variabel mana yang bulat.
pub fn build(code: &[I], consts: &[(R, f64)], nvar: usize, written: &[bool], tens: usize, ranks: &HashMap<usize, usize>, heads: &[u32], kernels: &[simd::Kernel], me: &super::Region, g: &[f64; 256]) -> Result<Native, String> {
    let er = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let konst: HashMap<R, f64> = consts.iter().copied().collect();
    // Variabel bulat: hanya diisi dengan tetapan bulat, variabel bulat lain, atau variabel bulat +- langkah kecil
    let mut int = vec![false; 256];
    for i in 0..nvar { int[i] = whole(g[i]) || g[i] == UNSET; }
    loop {
        let mut again = false;
        for c in code {
            let Some(d) = defs(c).filter(|d| (*d as usize) < 128 && int[*d as usize]) else { continue };
            let iv = |r: R| (r as usize) < 128 && int[r as usize];
            let small = |r: R| konst.get(&r).is_some_and(|k| whole(*k) && k.abs() <= 1024.0);
            let ok = match *c { I::Mov(_, a) => iv(a) || small(a), I::Add(_, a, b) => iv(a) && small(b) || small(a) && iv(b), I::Sub(_, a, b) => iv(a) && small(b), _ => false };
            if !ok { int[d as usize] = false; again = true; }
        }
        if !again { break; }
    }
    // Awal blok, dan register sementara yang dibaca sebelum diisi di bloknya
    let mut lead: HashSet<u32> = [0].into();
    for (p, c) in code.iter().enumerate() { if let Some(t) = target(c) { lead.insert(t); lead.insert(p as u32 + 1); } if matches!(c, I::Exit(_)) { lead.insert(p as u32 + 1); } }
    let (mut live, mut have) = (HashSet::new(), HashSet::new());
    for (p, c) in code.iter().enumerate() {
        if matches!(c, I::Vec(..) | I::Par(..)) { have.clear(); }
        if lead.contains(&(p as u32)) { have.clear(); }
        for r in uses(c) { if r as usize >= T0 && !have.contains(&r) { live.insert(r); } }
        have.extend(defs(c));
    }

    let mut fl = settings::builder();
    fl.set("opt_level", "speed").map_err(|e| er(&e))?;
    let isa = cranelift_native::builder()?.finish(settings::Flags::new(fl)).map_err(|e| er(&e))?;
    let mut module = JITModule::new(JITBuilder::with_isa(isa, cranelift_module::default_libcall_names()));
    let ptr = module.target_config().pointer_type();
    let mut ctx = module.make_context();
    let mut sig = module.make_signature();
    for t in [ptr, ptr, ptr, ptr, types::I64] { sig.params.push(AbiParam::new(t)); }
    sig.returns.push(AbiParam::new(types::I32));
    ctx.func.signature = sig;
    let mut fctx = FunctionBuilderContext::new();
    let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let mut s1 = module.make_signature();
    s1.params.push(AbiParam::new(types::F64)); s1.returns.push(AbiParam::new(types::F64));
    let mut s2 = s1.clone(); s2.params.push(AbiParam::new(types::F64));
    let mut sh = module.make_signature();
    sh.params.push(AbiParam::new(ptr)); sh.returns.push(AbiParam::new(types::I32));
    let mut sv = module.make_signature();
    for t in [ptr, types::I64, ptr, types::F64, ptr, types::I64, ptr] { sv.params.push(AbiParam::new(t)); }
    let mut sp = module.make_signature();
    for t in [ptr, ptr, ptr, ptr, types::I64] { sp.params.push(AbiParam::new(t)); }
    sp.returns.push(AbiParam::new(types::I32));
    let (sv, sp) = (fb.import_signature(sv), fb.import_signature(sp));
    let me = me as *const super::Region as i64;
    let (s1, s2, sh) = (fb.import_signature(s1), fb.import_signature(s2), fb.import_signature(sh));

    let entry = fb.create_block();
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    let a: Vec<Value> = fb.block_params(entry).to_vec();
    let (gp, tp, hp, hf, start) = (a[0], a[1], a[2], a[3], a[4]);
    let mf = MemFlags::trusted();
    let regs: Vec<R> = (0..nvar as R).chain(live.iter().copied()).chain(code.iter().any(|c| matches!(c, I::Lim(_) | I::Vec(..))).then_some(LIM)).collect();
    for &r in &regs {
        let v = Variable::from_u32(r as u32);
        fb.declare_var(v, if int[r as usize] { types::I64 } else { types::F64 });
        let x = fb.ins().load(types::F64, mf, gp, r as i32 * 8);
        let x = if int[r as usize] { fb.ins().fcvt_to_sint_sat(types::I64, x) } else { x };
        fb.def_var(v, x);
    }
    let left = Variable::from_u32(300);
    fb.declare_var(left, types::I64);
    let many = fb.ins().iconst(types::I64, 1 << 20);
    fb.def_var(left, many);
    // Letak dan ukuran tiap array dibaca sekali di awal
    let sz = std::mem::size_of::<Ten>() as i32;
    let ten: Vec<[Value; 4]> = (0..tens as i32).map(|k| std::array::from_fn(|j| fb.ins().load(types::I64, mf, tp, k * sz + j as i32 * 8))).collect();
    let dim: HashMap<usize, Vec<Value>> = ranks.iter().map(|(&k, &n)| { let d = fb.ins().load(ptr, mf, tp, k as i32 * sz + 32); (k, (0..n as i32).map(|j| fb.ins().load(types::I64, mf, d, j * 8)).collect()) }).collect();

    let mut lead: Vec<u32> = lead.into_iter().filter(|p| (*p as usize) < code.len()).collect();
    lead.sort_unstable();
    let blk: HashMap<u32, Block> = lead.iter().map(|p| (*p, fb.create_block())).collect();
    for (k, h) in heads.iter().enumerate() {
        let next = fb.create_block();
        let c = fb.ins().icmp_imm(IntCC::Equal, start, k as i64);
        fb.ins().brif(c, blk[h], &[], next, &[]);
        fb.switch_to_block(next);
    }
    fb.ins().jump(blk[&0], &[]);

    let mut exits: HashMap<u32, Block> = HashMap::new();
    let mut t = Tr { fb: &mut fb, int, konst, f: HashMap::new(), i: HashMap::new(), live };
    let mut open = false;
    for (p, c) in code.iter().enumerate() {
        if let Some(b) = blk.get(&(p as u32)) {
            if open { t.fb.ins().jump(*b, &[]); }
            t.fb.switch_to_block(*b); t.f.clear(); t.i.clear(); open = true;
        }
        if !open { continue; }
        macro_rules! ex { ($e:expr) => { *exits.entry($e).or_insert_with(|| t.fb.create_block()) } }
        // Lanjut bila k < n (tak bertanda), kalau tidak keluar ke penafsir pada pernyataan yang sama
        macro_rules! guard { ($c:expr, $e:expr) => {{ let c = $c; let b = ex!($e); let n = t.fb.create_block(); t.fb.ins().brif(c, n, &[], b, &[]); t.fb.switch_to_block(n); }} }
        macro_rules! addr { ($s:expr, $k:expr) => {{ let o = t.fb.ins().ishl_imm($k, 3); t.fb.ins().iadd(ten[$s as usize][0], o) }} }
        macro_rules! two { ($s:expr, $i:expr, $j:expr, $e:expr) => {{
            let (i, j, [_, _, r, w]) = (t.ix($i), t.ix($j), ten[$s as usize]);
            let a = t.fb.ins().icmp(IntCC::UnsignedLessThan, i, r); let b = t.fb.ins().icmp(IntCC::UnsignedLessThan, j, w);
            let c = t.fb.ins().band(a, b); guard!(c, $e);
            let k = t.fb.ins().imul(i, w); t.fb.ins().iadd(k, j) }} }
        macro_rules! many { ($s:expr, $q:expr, $n:expr, $e:expr) => {{
            let d = &dim[&($s as usize)];
            let ix: Vec<Value> = (0..$n).map(|k| t.ix((T0 + ($q + k) as usize) as R)).collect();
            let mut ok = None; let mut k = None;
            for (i, n) in ix.iter().zip(d) {
                let c = t.fb.ins().icmp(IntCC::UnsignedLessThan, *i, *n);
                ok = Some(match ok { Some(o) => t.fb.ins().band(o, c), None => c });
                k = Some(match k { Some(k) => { let z = t.fb.ins().imul(k, *n); t.fb.ins().iadd(z, *i) } None => *i });
            }
            guard!(ok.unwrap(), $e); k.unwrap() }} }
        macro_rules! go { ($to:expr) => {{
            let b = blk[&$to];
            if $to <= p as u32 {
                let l = t.fb.use_var(left); let l = t.fb.ins().iadd_imm(l, -1); t.fb.def_var(left, l);
                let (ask, stop) = (t.fb.create_block(), ex!(u32::MAX));
                t.fb.ins().brif(l, b, &[], ask, &[]);
                t.fb.set_cold_block(ask); t.fb.switch_to_block(ask);
                let m = t.fb.ins().iconst(types::I64, 1 << 20); t.fb.def_var(left, m);
                let q = t.fb.ins().call_indirect(sh, hf, &[hp]); let q = t.fb.inst_results(q)[0];
                t.fb.ins().brif(q, stop, &[], b, &[]);
            } else { t.fb.ins().jump(b, &[]); }
        }} }
        match *c {
            I::Add(d, a, b) => match (t.i(a), t.i(b)) { (Some(x), Some(y)) => { let v = t.fb.ins().iadd(x, y); t.set_i(d, v); } _ => { let (x, y) = (t.f(a), t.f(b)); let v = t.fb.ins().fadd(x, y); t.set_f(d, v); } },
            I::Sub(d, a, b) => match (t.i(a), t.i(b)) { (Some(x), Some(y)) => { let v = t.fb.ins().isub(x, y); t.set_i(d, v); } _ => { let (x, y) = (t.f(a), t.f(b)); let v = t.fb.ins().fsub(x, y); t.set_f(d, v); } },
            I::Mul(d, a, b) => { let (x, y) = (t.f(a), t.f(b)); let v = t.fb.ins().fmul(x, y); t.set_f(d, v); }
            I::Div(d, a, b) => { let (x, y) = (t.f(a), t.f(b)); let v = t.fb.ins().fdiv(x, y); t.set_f(d, v); }
            I::Mod(d, a, b) => {
                let fast = t.konst.get(&b).is_some_and(|k| whole(*k) && *k >= 1.0).then(|| t.i(a)).flatten();
                let v = if let Some(x) = fast {
                    let (y, sx) = (t.i(b).unwrap(), t.f(a));
                    let r = t.fb.ins().srem(x, y); let r = t.fb.ins().fcvt_from_sint(types::F64, r);
                    t.fb.ins().fcopysign(r, sx)
                } else { let (x, y) = (t.f(a), t.f(b)); let f = t.fb.ins().iconst(ptr, super::rem as *const () as i64); let q = t.fb.ins().call_indirect(s2, f, &[x, y]); t.fb.inst_results(q)[0] };
                t.set_f(d, v);
            }
            I::Pow(d, a, b) => {
                let x = t.f(a);
                let v = if t.konst.get(&b) == Some(&2.0) { t.fb.ins().fmul(x, x) } else { let y = t.f(b); let f = t.fb.ins().iconst(ptr, super::pow as *const () as i64); let q = t.fb.ins().call_indirect(s2, f, &[x, y]); t.fb.inst_results(q)[0] };
                t.set_f(d, v);
            }
            I::Bi(k, d, a, b) => { let (x, y) = (t.f(a), t.f(b)); let f = t.fb.ins().iconst(ptr, super::BI[k as usize].1 as *const () as i64); let q = t.fb.ins().call_indirect(s2, f, &[x, y]); let v = t.fb.inst_results(q)[0]; t.set_f(d, v); }
            I::Un(k, d, a) => { let x = t.f(a); let v = if super::UN[k as usize].0 == "abs" { t.fb.ins().fabs(x) } else { let f = t.fb.ins().iconst(ptr, super::UN[k as usize].1 as *const () as i64); let q = t.fb.ins().call_indirect(s1, f, &[x]); t.fb.inst_results(q)[0] }; t.set_f(d, v); }
            I::Sqrt(d, a) => { let x = t.f(a); let v = t.fb.ins().sqrt(x); t.set_f(d, v); }
            I::Cmp(k, d, a, b) => { let c = t.cond(k, a, b); let (o, z) = (t.fb.ins().f64const(1.0), t.fb.ins().f64const(0.0)); let v = t.fb.ins().select(c, o, z); t.set_f(d, v); }
            I::Mov(d, a) => match t.i(a) { Some(x) => t.set_i(d, x), None => { let x = t.f(a); t.set_f(d, x); } },
            I::Ld1(d, s, i, e) => { let k = t.ix(i); let c = t.fb.ins().icmp(IntCC::UnsignedLessThan, k, ten[s as usize][1]); guard!(c, e); let a = addr!(s, k); let v = t.fb.ins().load(types::F64, mf, a, 0); t.set_f(d, v); }
            I::St1(s, i, v, e) => { let k = t.ix(i); let c = t.fb.ins().icmp(IntCC::UnsignedLessThan, k, ten[s as usize][1]); guard!(c, e); let a = addr!(s, k); let v = t.f(v); t.fb.ins().store(mf, v, a, 0); }
            I::Ld2(d, s, i, j, e) => { let k = two!(s, i, j, e); let a = addr!(s, k); let v = t.fb.ins().load(types::F64, mf, a, 0); t.set_f(d, v); }
            I::St2(s, i, j, v, e) => { let k = two!(s, i, j, e); let a = addr!(s, k); let v = t.f(v); t.fb.ins().store(mf, v, a, 0); }
            I::LdN(d, s, q, n, e) => { let k = many!(s, q, n, e); let a = addr!(s, k); let v = t.fb.ins().load(types::F64, mf, a, 0); t.set_f(d, v); }
            I::StN(s, q, n, e) => { let k = many!(s, q, n, e); let a = addr!(s, k); let v = t.f((T0 + (q + n) as usize) as R); t.fb.ins().store(mf, v, a, 0); }
            I::Jmp(q) => { go!(q); open = false; }
            I::Jf(..) | I::JnLt(..) | I::JnCmp(..) => {
                let (c, q) = match *c { I::Jf(a, q) => { let x = t.f(a); let z = t.fb.ins().f64const(0.0); (t.fb.ins().fcmp(FloatCC::NotEqual, x, z), q) } I::JnLt(a, b, q) => (t.cond(0, a, b), q), I::JnCmp(k, a, b, q) => (t.cond(k, a, b), q), _ => unreachable!() };
                if q <= p as u32 { return Err("lompatan mundur bersyarat".into()); }
                t.fb.ins().brif(c, blk[&(p as u32 + 1)], &[], blk[&q], &[]);
                open = false;
            }
            I::Lim(i) => {
                let (x, l) = (t.f(i), t.fb.use_var(Variable::from_u32(LIM as u32)));
                let c = t.fb.ins().fcmp(FloatCC::LessThan, x, l);
                guard!(c, super::PARK);
            }
            I::Vec(k, h) => {
                let (n, j) = (k, kernels[k as usize].j);
                let k = &kernels[k as usize];
                let (hi, x) = (t.f(h), t.f(j));
                let d = t.fb.ins().fsub(hi, x); let m = t.fb.ins().f64const(simd::MIN);
                let c = t.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, d, m);
                let (yes, next) = (t.fb.create_block(), t.fb.create_block());
                t.fb.ins().brif(c, yes, &[], next, &[]);
                t.fb.switch_to_block(yes);
                let slot = t.fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, k.size() as u32 * 8, 3));
                let regs: Vec<R> = std::iter::once(j).chain(k.input.iter().copied()).chain(k.acc.iter().map(|a| a.0)).chain(k.out.iter().map(|o| o.0)).collect();
                for (q, r) in regs.iter().enumerate() { let v = t.f(*r); t.fb.ins().stack_store(v, slot, q as i32 * 8); }
                let io = t.fb.ins().stack_addr(ptr, slot, 0);
                let l = t.fb.use_var(Variable::from_u32(LIM as u32)); let inf = t.fb.ins().f64const(f64::INFINITY);
                let many = t.fb.ins().fcmp(FloatCC::Equal, l, inf); let many = t.fb.ins().uextend(types::I64, many);
                let (r, kn, f) = (t.fb.ins().iconst(ptr, me), t.fb.ins().iconst(types::I64, n as i64), t.fb.ins().iconst(ptr, super::vec_call as *const () as i64));
                t.fb.ins().call_indirect(sv, f, &[r, kn, io, hi, tp, many, hp]);
                for (q, r) in regs.iter().enumerate() {
                    if q > 0 && q <= k.input.len() { continue; }
                    let v = t.fb.ins().stack_load(types::F64, slot, q as i32 * 8);
                    let v = if t.int[*r as usize] { t.fb.ins().fcvt_to_sint_sat(types::I64, v) } else { v };
                    t.fb.def_var(Variable::from_u32(*r as u32), v);
                }
                t.fb.ins().jump(next, &[]);
                t.fb.switch_to_block(next);
                t.f.clear(); t.i.clear();
            }
            I::Par(i, h) => {
                let (hi, x) = (t.f(h), t.f(i));
                let d = t.fb.ins().fsub(hi, x); let four = t.fb.ins().f64const(4.0);
                let a = t.fb.ins().fcmp(FloatCC::GreaterThanOrEqual, d, four);
                let l = t.fb.use_var(Variable::from_u32(LIM as u32)); let inf = t.fb.ins().f64const(f64::INFINITY);
                let b = t.fb.ins().fcmp(FloatCC::Equal, l, inf);
                let c = t.fb.ins().band(a, b);
                let (yes, next, out, back) = (t.fb.create_block(), t.fb.create_block(), t.fb.create_block(), t.fb.create_block());
                t.fb.ins().brif(c, yes, &[], next, &[]);
                t.fb.switch_to_block(yes);
                for r in 0..nvar { let v = t.fb.use_var(Variable::from_u32(r as u32)); let v = if t.int[r] { t.fb.ins().fcvt_from_sint(types::F64, v) } else { v }; t.fb.ins().store(mf, v, gp, r as i32 * 8); }
                t.fb.ins().store(mf, hi, gp, h as i32 * 8);
                let head = heads.iter().position(|q| *q == p as u32 + 1).ok_or("kepala perulangan baris")? as i64;
                let (r, f, ih) = (t.fb.ins().iconst(ptr, me), t.fb.ins().iconst(ptr, super::par_call as *const () as i64), t.fb.ins().iconst(types::I64, i as i64 | (h as i64) << 8 | head << 16));
                let q = t.fb.ins().call_indirect(sp, f, &[r, gp, tp, hp, ih]); let q = t.fb.inst_results(q)[0];
                t.fb.ins().brif(q, out, &[], back, &[]);
                t.fb.switch_to_block(out); t.fb.set_cold_block(out);
                t.fb.ins().return_(&[q]);
                t.fb.switch_to_block(back);
                for r in 0..nvar { let v = t.fb.ins().load(types::F64, mf, gp, r as i32 * 8); let v = if t.int[r] { t.fb.ins().fcvt_to_sint_sat(types::I64, v) } else { v }; t.fb.def_var(Variable::from_u32(r as u32), v); }
                t.fb.ins().jump(next, &[]);
                t.fb.switch_to_block(next);
                t.f.clear(); t.i.clear();
            }
            I::Exit(e) => { let b = ex!(e); t.fb.ins().jump(b, &[]); open = false; }
        }
    }
    if open { return Err("kode tanpa akhir".into()); }
    let mut exits: Vec<_> = exits.into_iter().collect();
    exits.sort_unstable_by_key(|e| e.0);
    let ints = t.int.clone();
    for (e, b) in exits {
        fb.set_cold_block(b);
        fb.switch_to_block(b);
        for r in 0..nvar {
            if !written[r] { continue; }
            let v = fb.use_var(Variable::from_u32(r as u32));
            let v = if ints[r] { fb.ins().fcvt_from_sint(types::F64, v) } else { v };
            fb.ins().store(mf, v, gp, r as i32 * 8);
        }
        let v = fb.ins().iconst(types::I32, e as i32 as i64);
        fb.ins().return_(&[v]);
    }
    fb.seal_all_blocks();
    fb.finalize();
    let id = module.declare_function("axiro_loop", Linkage::Export, &ctx.func.signature).map_err(|e| er(&e))?;
    module.define_function(id, &mut ctx).map_err(|e| er(&e))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| er(&e))?;
    // SAFETY: tanda tangan fungsi sama dengan yang dideklarasikan di atas
    let f = unsafe { std::mem::transmute::<*const u8, Entry>(module.get_finalized_function(id)) };
    Ok(Native { f, ints: (0..nvar).filter(|r| ints[*r]).map(|r| r as R).collect(), module: Some(module) })
}
