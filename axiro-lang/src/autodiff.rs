use crate::bytecode::Value;
use crate::mathlib::{bcast, ce, softmax};
use crate::special as sp;
use crate::symbolic::Fun;
use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy)]
pub enum TapeOp {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    MatMul(usize, usize),
    Relu(usize),
    Sigmoid(usize),
    Mse(usize, usize),
    /// W*(H, Y, l) = argmin_W ||H W - Y||^2 + exp(l) ||W||^2 (lapisan optimasi bi-level)
    RidgeHead(usize, usize, usize),
    /// Tambah, kurang, kali, bagi per elemen dengan penyiaran (0..=3)
    Bin(u8, usize, usize),
    Un(Fun, usize),
    Pow(usize, f64),
    /// Jumlah semua elemen dikali tetapan
    Sum(usize, f64),
    Transpose(usize),
    Softmax(usize),
    CrossEntropy(usize, usize),
}

/// Turunan fungsi elemen: x = masukan, y = keluaran.
fn slope(f: Fun, x: f64, y: f64) -> f64 {
    match f {
        Fun::Sin => x.cos(), Fun::Cos => -x.sin(), Fun::Tan => 1.0 + y * y, Fun::Atan => 1.0 / (1.0 + x * x),
        Fun::Exp => y, Fun::Log => 1.0 / x, Fun::Tanh => 1.0 - y * y, Fun::Abs => Fun::Sign.eval(x),
        Fun::Softplus => sp::sigmoid(x), Fun::Erf => 2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp(),
        _ => f64::NAN,
    }
}
/// Jumlahkan kembali dimensi yang disiarkan.
fn reduce(g: Tensor, r: usize, c: usize) -> Tensor {
    if g.rows == r && g.cols == c { return g; }
    let mut o = Tensor::zeros(r, c);
    for i in 0..g.rows { for j in 0..g.cols { o.data[(if r == 1 { 0 } else { i }) * c + if c == 1 { 0 } else { j }] += g.data[i * g.cols + j]; } }
    o
}

pub struct Node {
    pub val: Tensor,
    pub grad: Tensor,
    pub op: TapeOp,
}

pub struct Tape {
    pub nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::with_capacity(64) }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    fn push_node(&mut self, val: Tensor, op: TapeOp) -> usize {
        let grad = Tensor::zeros(val.rows, val.cols);
        let id = self.nodes.len();
        self.nodes.push(Node { val, grad, op });
        id
    }

    pub fn leaf(&mut self, val: Tensor) -> usize {
        self.push_node(val, TapeOp::Leaf)
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let val = self.nodes[a].val.add(&self.nodes[b].val);
        self.push_node(val, TapeOp::Add(a, b))
    }

    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        let val = self.nodes[a].val.sub(&self.nodes[b].val);
        self.push_node(val, TapeOp::Sub(a, b))
    }

    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let val = self.nodes[a].val.matmul(&self.nodes[b].val);
        self.push_node(val, TapeOp::MatMul(a, b))
    }

    pub fn same(&self, a: usize, b: usize) -> bool { let (x, y) = (&self.nodes[a].val, &self.nodes[b].val); x.rows == y.rows && x.cols == y.cols }

    fn put(&mut self, v: &Value) -> Result<usize, String> {
        Ok(match v { Value::Var(i) => *i, Value::Tensor(t) => self.leaf(t.clone()), Value::Scalar(x) => self.leaf(Tensor::from_vec(1, 1, vec![*x])), _ => return Err("Tipe operand tidak cocok untuk operator aritmatika".into()) })
    }

    /// Aritmetika campuran angka/tensor/param dengan penyiaran.
    pub fn arith(&mut self, k: u8, a: Value, b: Value) -> Result<Value, String> {
        let (a, b) = (column(a), column(b));
        let f = [|x: f64, y: f64| x + y, |x, y| x - y, |x, y| x * y, |x, y| x / y][k as usize];
        let sz = |x: &Tensor, y: &Tensor| format!("ukuran tidak cocok: {}x{} dan {}x{}", x.rows, x.cols, y.rows, y.cols);
        if !matches!(a, Value::Var(_)) && !matches!(b, Value::Var(_)) {
            let t = |v: Value| match v { Value::Tensor(t) => Ok(t), Value::Scalar(x) => Ok(Tensor::from_vec(1, 1, vec![x])), _ => Err("Tipe operand tidak cocok untuk operator aritmatika".to_string()) };
            let (x, y) = (t(a)?, t(b)?);
            return bcast(&x, &y, f).map(Value::Tensor).ok_or_else(|| sz(&x, &y));
        }
        let (i, j) = (self.put(&a)?, self.put(&b)?);
        let (x, y) = (&self.nodes[i].val, &self.nodes[j].val);
        let v = bcast(x, y, f).ok_or_else(|| sz(x, y))?;
        Ok(Value::Var(self.push_node(v, TapeOp::Bin(k, i, j))))
    }

    /// Fungsi pustaka yang dapat diturunkan; None bila bukan salah satunya.
    pub fn native(&mut self, name: &str, a: &[Value]) -> Option<Result<Value, String>> {
        let f = match name { "sin" => Fun::Sin, "cos" => Fun::Cos, "tan" => Fun::Tan, "atan" => Fun::Atan, "exp" => Fun::Exp, "log" => Fun::Log, "tanh" => Fun::Tanh, "abs" => Fun::Abs, "erf" => Fun::Erf, "softplus" => Fun::Softplus, _ => Fun::Gamma };
        let need = match name { "pow" | "cross_entropy" => 2, "sqrt" | "sum" | "mean" | "transpose" | "softmax" => 1, _ if f != Fun::Gamma => 1, _ => return None };
        if a.len() != need { return Some(Err(format!("{}() butuh {} argumen", name, need))); }
        Some((|| {
            let i = self.put(&a[0])?;
            let x = &self.nodes[i].val;
            let el = |g: &dyn Fn(f64) -> f64| Tensor::from_vec(x.rows, x.cols, x.data.iter().map(|v| g(*v)).collect());
            let one = |v: f64| Tensor::from_vec(1, 1, vec![v]);
            let (v, op) = match name {
                "pow" => { let Value::Scalar(p) = a[1] else { return Err("pangkat dari param() harus angka tetap".into()) }; (el(&|v| v.powf(p)), TapeOp::Pow(i, p)) }
                "sqrt" => (el(&f64::sqrt), TapeOp::Pow(i, 0.5)),
                "sum" => (one(x.data.iter().sum()), TapeOp::Sum(i, 1.0)),
                "mean" => { let k = 1.0 / x.data.len() as f64; (one(k * x.data.iter().sum::<f64>()), TapeOp::Sum(i, k)) }
                "transpose" => (x.transpose(), TapeOp::Transpose(i)),
                "softmax" => (softmax(x), TapeOp::Softmax(i)),
                "cross_entropy" => {
                    let t = self.put(&a[1])?;
                    if !self.same(i, t) { return Err("cross_entropy: ukuran logit dan target harus sama".into()); }
                    (one(ce(&self.nodes[i].val, &self.nodes[t].val)), TapeOp::CrossEntropy(i, t))
                }
                _ => (el(&|v| f.eval(v)), TapeOp::Un(f, i)),
            };
            Ok(Value::Var(self.push_node(v, op)))
        })())
    }

    pub fn relu(&mut self, a: usize) -> usize {
        let val = self.nodes[a].val.relu();
        self.push_node(val, TapeOp::Relu(a))
    }

    pub fn sigmoid(&mut self, a: usize) -> usize {
        let val = self.nodes[a].val.sigmoid();
        self.push_node(val, TapeOp::Sigmoid(a))
    }

    pub fn mse(&mut self, pred: usize, target: usize) -> usize {
        let loss = self.nodes[pred].val.mse(&self.nodes[target].val);
        self.push_node(Tensor::from_vec(1, 1, vec![loss]), TapeOp::Mse(pred, target))
    }

    /// Kepala ridge optimal sebagai lapisan terdiferensiasi: solusi level bawah dihitung eksak,
    /// gradien ke H, Y, dan log-lambda didapat dari teorema fungsi implisit.
    pub fn ridge_head(&mut self, h: usize, y: usize, l: usize) -> Result<usize, String> {
        let (hv, yv) = (&self.nodes[h].val, &self.nodes[y].val);
        if hv.rows != yv.rows || self.nodes[l].val.data.len() != 1 {
            return Err(format!("ridge_head: H {}x{}, Y {}x{}, log_lambda harus 1x1", hv.rows, hv.cols, yv.rows, yv.cols));
        }
        let f = Self::ridge_factor(hv, self.nodes[l].val.data[0]).ok_or("ridge_head: matriks tidak definit positif")?;
        let w = chol_solve(&f, &hv.transpose().matmul(yv));
        Ok(self.push_node(w, TapeOp::RidgeHead(h, y, l)))
    }

    fn ridge_factor(h: &Tensor, l: f64) -> Option<Tensor> {
        let mut a = h.transpose().matmul(h);
        for i in 0..a.rows { a.data[i * a.cols + i] += l.exp(); }
        cholesky(a)
    }

    pub fn backward(&mut self, loss_id: usize) {
        self.nodes[loss_id].grad = Tensor::from_vec(1, 1, vec![1.0]);

        for id in (0..=loss_id).rev() {
            let op = self.nodes[id].op;
            let grad_out = self.nodes[id].grad.clone();

            match op {
                TapeOp::Leaf => {}
                TapeOp::Add(a, b) => {
                    Self::accum(&mut self.nodes[a].grad, &grad_out, 1.0);
                    Self::accum(&mut self.nodes[b].grad, &grad_out, 1.0);
                }
                TapeOp::Sub(a, b) => {
                    Self::accum(&mut self.nodes[a].grad, &grad_out, 1.0);
                    Self::accum(&mut self.nodes[b].grad, &grad_out, -1.0);
                }
                TapeOp::MatMul(a, b) => {
                    let b_t = self.nodes[b].val.transpose();
                    let a_t = self.nodes[a].val.transpose();
                    let ga = grad_out.matmul(&b_t);
                    let gb = a_t.matmul(&grad_out);
                    Self::accum(&mut self.nodes[a].grad, &ga, 1.0);
                    Self::accum(&mut self.nodes[b].grad, &gb, 1.0);
                }
                TapeOp::Relu(a) => {
                    let a_val = &self.nodes[a].val.data;
                    let mut ga = vec![0.0; a_val.len()];
                    for i in 0..a_val.len() {
                        if a_val[i] > 0.0 { ga[i] = grad_out.data[i]; }
                    }
                    let t_ga = Tensor::from_vec(grad_out.rows, grad_out.cols, ga);
                    Self::accum(&mut self.nodes[a].grad, &t_ga, 1.0);
                }
                TapeOp::Sigmoid(a) => {
                    let out_val = &self.nodes[id].val.data;
                    let mut ga = vec![0.0; out_val.len()];
                    for i in 0..out_val.len() {
                        let s = out_val[i];
                        ga[i] = grad_out.data[i] * s * (1.0 - s);
                    }
                    let t_ga = Tensor::from_vec(grad_out.rows, grad_out.cols, ga);
                    Self::accum(&mut self.nodes[a].grad, &t_ga, 1.0);
                }
                TapeOp::RidgeHead(h, y, l) => {
                    let lv = self.nodes[l].val.data[0];
                    let hv = &self.nodes[h].val;
                    let Some(f) = Self::ridge_factor(hv, lv) else { continue };
                    let w = &self.nodes[id].val;
                    let v = chol_solve(&f, &grad_out);
                    let resid = self.nodes[y].val.sub(&hv.matmul(w));
                    let hvv = hv.matmul(&v);
                    let gh = resid.matmul(&v.transpose()).sub(&hvv.matmul(&w.transpose()));
                    let dot: f64 = v.data.iter().zip(&w.data).map(|(a, b)| a * b).sum();
                    let gl = Tensor::from_vec(1, 1, vec![-lv.exp() * dot]);
                    Self::accum(&mut self.nodes[h].grad, &gh, 1.0);
                    Self::accum(&mut self.nodes[y].grad, &hvv, 1.0);
                    Self::accum(&mut self.nodes[l].grad, &gl, 1.0);
                }
                TapeOp::Bin(k, a, b) => {
                    let (x, y) = (&self.nodes[a].val, &self.nodes[b].val);
                    let g = &grad_out;
                    let m = |p: &Tensor, q: &Tensor, f: fn(f64, f64) -> f64| bcast(p, q, f).unwrap();
                    let (ga, gb) = match k {
                        0 => (g.clone(), g.clone()),
                        1 => (g.clone(), m(g, g, |p, _| -p)),
                        2 => (m(g, y, |p, q| p * q), m(g, x, |p, q| p * q)),
                        _ => { let t = m(g, y, |p, q| p / q); let u = m(&t, &self.nodes[id].val, |p, q| -p * q); (t, u) }
                    };
                    let (ga, gb) = (reduce(ga, x.rows, x.cols), reduce(gb, y.rows, y.cols));
                    Self::accum(&mut self.nodes[a].grad, &ga, 1.0);
                    Self::accum(&mut self.nodes[b].grad, &gb, 1.0);
                }
                TapeOp::Un(..) | TapeOp::Pow(..) => {
                    let (a, f): (usize, Box<dyn Fn(f64, f64) -> f64>) = match op { TapeOp::Un(f, a) => (a, Box::new(move |x, y| slope(f, x, y))), TapeOp::Pow(a, p) => (a, Box::new(move |x: f64, _| p * x.powf(p - 1.0))), _ => unreachable!() };
                    let (x, y) = (&self.nodes[a].val, &self.nodes[id].val);
                    let g = Tensor::from_vec(x.rows, x.cols, (0..x.data.len()).map(|i| grad_out.data[i] * f(x.data[i], y.data[i])).collect());
                    Self::accum(&mut self.nodes[a].grad, &g, 1.0);
                }
                TapeOp::Sum(a, k) => for g in &mut self.nodes[a].grad.data { *g += k * grad_out.data[0]; },
                TapeOp::Transpose(a) => { let g = grad_out.transpose(); Self::accum(&mut self.nodes[a].grad, &g, 1.0); }
                TapeOp::Softmax(a) => {
                    let y = &self.nodes[id].val;
                    let mut g = grad_out.clone();
                    for (r, p) in g.data.chunks_mut(y.cols).zip(y.data.chunks(y.cols)) { let s: f64 = r.iter().zip(p).map(|(u, v)| u * v).sum(); for (u, v) in r.iter_mut().zip(p) { *u = v * (*u - s); } }
                    Self::accum(&mut self.nodes[a].grad, &g, 1.0);
                }
                TapeOp::CrossEntropy(a, t) => {
                    // berlaku juga bila jumlah target per baris bukan 1
                    let (x, y) = (&self.nodes[a].val, &self.nodes[t].val);
                    let (mut g, k) = (softmax(x), grad_out.data[0] / x.rows as f64);
                    for (p, q) in g.data.chunks_mut(x.cols).zip(y.data.chunks(x.cols)) { let s: f64 = q.iter().sum(); for (u, v) in p.iter_mut().zip(q) { *u = k * (*u * s - v); } }
                    Self::accum(&mut self.nodes[a].grad, &g, 1.0);
                }
                TapeOp::Mse(pred, target) => {
                    let p = &self.nodes[pred].val.data;
                    let y = &self.nodes[target].val.data;
                    let scale = 2.0 * grad_out.data[0] / (p.len() as f64);
                    let mut gp = vec![0.0; p.len()];
                    for i in 0..p.len() {
                        gp[i] = scale * (p[i] - y[i]);
                    }
                    let t_gp = Tensor::from_vec(self.nodes[pred].val.rows, self.nodes[pred].val.cols, gp);
                    Self::accum(&mut self.nodes[pred].grad, &t_gp, 1.0);
                }
            }
        }
    }

    #[inline(always)]
    fn accum(dst: &mut Tensor, src: &Tensor, sign: f64) {
        for (d, s) in dst.data.iter_mut().zip(&src.data) {
            *d += sign * (*s);
        }
    }
}

/// Faktor Cholesky segitiga bawah dari matriks simetris definit positif.
fn cholesky(mut a: Tensor) -> Option<Tensor> {
    let n = a.rows;
    for j in 0..n {
        for i in j..n {
            let s: f64 = (0..j).map(|k| a.data[i * n + k] * a.data[j * n + k]).sum();
            let v = a.data[i * n + j] - s;
            if i == j {
                if v <= 0.0 || !v.is_finite() { return None; }
                a.data[j * n + j] = v.sqrt();
            } else {
                a.data[i * n + j] = v / a.data[j * n + j];
            }
        }
    }
    Some(a)
}

fn chol_solve(l: &Tensor, b: &Tensor) -> Tensor {
    let n = l.rows;
    let mut x = b.clone();
    for c in 0..b.cols {
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l.data[i * n + k] * x.data[k * b.cols + c]).sum();
            x.data[i * b.cols + c] = (x.data[i * b.cols + c] - s) / l.data[i * n + i];
        }
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|k| l.data[k * n + i] * x.data[k * b.cols + c]).sum();
            x.data[i * b.cols + c] = (x.data[i * b.cols + c] - s) / l.data[i * n + i];
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_head_gradient_matches_finite_differences() {
        let h = Tensor::randn(7, 3, 5);
        let y = Tensor::randn(7, 2, 8);
        let t = Tensor::randn(3, 2, 21);
        let l = Tensor::from_vec(1, 1, vec![-0.4]);
        let f = |h: &Tensor, y: &Tensor, l: &Tensor| {
            let mut tp = Tape::new();
            let ids = [tp.leaf(h.clone()), tp.leaf(y.clone()), tp.leaf(l.clone())];
            let w = tp.ridge_head(ids[0], ids[1], ids[2]).unwrap();
            let tt = tp.leaf(t.clone());
            let m = tp.mse(w, tt);
            tp.backward(m);
            (tp.nodes[m].val.data[0], ids.map(|i| tp.nodes[i].grad.clone()))
        };
        let (_, g) = f(&h, &y, &l);
        let e = 1e-6;
        for (w, gr) in g.iter().enumerate() {
            for k in 0..gr.data.len() {
                let mut a = [h.clone(), y.clone(), l.clone()];
                let mut b = a.clone();
                a[w].data[k] += e;
                b[w].data[k] -= e;
                let fd = (f(&a[0], &a[1], &a[2]).0 - f(&b[0], &b[1], &b[2]).0) / (2.0 * e);
                assert!((fd - gr.data[k]).abs() < 1e-7, "arg {} idx {}: fd {} vs {}", w, k, fd, gr.data[k]);
            }
        }
    }
}

/// Daftar angka `[1, 2]` dalam perhitungan dibaca sebagai vektor kolom.
pub fn column(v: Value) -> Value {
    match &v { Value::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Value::Scalar(_))) => Value::Tensor(Tensor::from_vec(l.len(), 1, l.iter().map(|x| if let Value::Scalar(x) = x { *x } else { 0.0 }).collect())), _ => v }
}
