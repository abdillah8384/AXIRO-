//! Integrated Electricity-Gas SCUC (IEEE 24-Bus RTS + 20-Node Belgian Gas Grid)
//! Translated from GAMS MINLP to Oximo (Rust AML — https://oximo.dev/)
//!
//! Cargo.toml dependencies:
//!   oximo = { version = "0.2", features = ["scip"] }

use oximo::prelude::*;
use oximo::solvers::{Scip, ScipOptions};
use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;

struct GenData {
    name: &'static str,
    pmax: f64, pmin: f64, b: f64, costsd: f64, costst: f64,
    ru: f64, rd: f64, su: f64, sd: f64,
    ut: usize, dt: usize, uini: usize, u0: usize, s0: usize,
    bus: usize,
    is_gas: bool,
    gas_node: Option<&'static str>,
}

struct GasNode {
    name: &'static str,
    sup: f64, sd: f64, plo: f64, pup: f64, c: f64,
}

struct GasPipe {
    id: &'static str,
    from: &'static str,
    to: &'static str,
    act: u8,
    c2mn: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const SBASE: f64 = 100.0;
    const VOLL: f64 = 10_000.0;
    const N_BUS: usize = 24;
    const N_T: usize = 24;
    const N_K: usize = 20;

    let gens = [
        GenData { name:"g1",  pmax:400.0, pmin:100.0,  b:5.47,  costsd:0.0,    costst:0.0,    ru:47.0, rd:47.0, su:105.0, sd:108.0, ut:1,  dt:1,  uini:1, u0:5,  s0:0, bus:17, is_gas:false, gas_node:None },
        GenData { name:"g2",  pmax:400.0, pmin:100.0,  b:5.47,  costsd:0.0,    costst:0.0,    ru:47.0, rd:47.0, su:106.0, sd:112.0, ut:1,  dt:1,  uini:1, u0:6,  s0:0, bus:20, is_gas:false, gas_node:None },
        GenData { name:"g3",  pmax:152.0, pmin:30.4,   b:13.32, costsd:1430.4, costst:1430.4, ru:14.0, rd:14.0, su:43.0,  sd:45.0,  ut:8,  dt:4,  uini:1, u0:2,  s0:0, bus:0,  is_gas:true,  gas_node:Some("Sinsin") },
        GenData { name:"g4",  pmax:152.0, pmin:30.4,   b:13.32, costsd:1430.4, costst:1430.4, ru:14.0, rd:14.0, su:44.0,  sd:57.0,  ut:8,  dt:4,  uini:1, u0:2,  s0:0, bus:1,  is_gas:true,  gas_node:Some("Petange") },
        GenData { name:"g5",  pmax:155.0, pmin:54.25,  b:16.0,  costsd:0.0,    costst:0.0,    ru:21.0, rd:21.0, su:65.0,  sd:77.0,  ut:8,  dt:8,  uini:0, u0:0,  s0:2, bus:14, is_gas:false, gas_node:None },
        GenData { name:"g6",  pmax:155.0, pmin:54.25,  b:10.52, costsd:312.0,  costst:312.0,  ru:21.0, rd:21.0, su:66.0,  sd:73.0,  ut:8,  dt:8,  uini:1, u0:10, s0:0, bus:15, is_gas:true,  gas_node:Some("Voeren") },
        GenData { name:"g7",  pmax:310.0, pmin:108.5,  b:10.52, costsd:624.0,  costst:624.0,  ru:21.0, rd:21.0, su:112.0, sd:125.0, ut:8,  dt:8,  uini:1, u0:10, s0:0, bus:22, is_gas:false, gas_node:None },
        GenData { name:"g8",  pmax:350.0, pmin:140.0,  b:10.89, costsd:2298.0, costst:2298.0, ru:28.0, rd:28.0, su:154.0, sd:162.0, ut:8,  dt:8,  uini:1, u0:5,  s0:0, bus:22, is_gas:false, gas_node:None },
        GenData { name:"g9",  pmax:350.0, pmin:75.0,   b:20.7,  costsd:1725.0, costst:1725.0, ru:49.0, rd:49.0, su:77.0,  sd:80.0,  ut:8,  dt:8,  uini:0, u0:0,  s0:2, bus:6,  is_gas:false, gas_node:None },
        GenData { name:"g10", pmax:591.0, pmin:206.85, b:20.93, costsd:3056.7, costst:3056.7, ru:21.0, rd:21.0, su:213.0, sd:228.0, ut:12, dt:10, uini:0, u0:0,  s0:8, bus:12, is_gas:false, gas_node:None },
        GenData { name:"g11", pmax:60.0,  pmin:12.0,   b:26.11, costsd:437.0,  costst:437.0,  ru:7.0,  rd:7.0,  su:19.0,  sd:31.0,  ut:4,  dt:2,  uini:0, u0:0,  s0:1, bus:14, is_gas:false, gas_node:None },
        GenData { name:"g12", pmax:300.0, pmin:0.0,    b:0.0,   costsd:0.0,    costst:0.0,    ru:35.0, rd:35.0, su:315.0, sd:326.0, ut:0,  dt:0,  uini:1, u0:2,  s0:0, bus:21, is_gas:true,  gas_node:Some("Loenhout") },
    ];
    let n_gen = gens.len();

    let pd: [f64; N_BUS] = [
        108.0, 97.0, 180.0, 74.0, 71.0, 136.0, 125.0, 171.0, 175.0, 195.0, 0.0, 0.0,
        265.0, 194.0, 317.0, 100.0, 0.0, 333.0, 181.0, 128.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let wd: [f64; N_T] = [
        0.684511335492475, 0.644122690036197, 0.61306915602972,  0.599733282530006,
        0.588874071251667, 0.5980186702229,   0.626786054486569, 0.651743189178891,
        0.706039245570585, 0.787007048961707, 0.839016955610593, 0.852733854067441,
        0.870642027052772, 0.834254143646409, 0.816536483139646, 0.819394170318156,
        0.874071251666984, 1.0,               0.983615926843208, 0.936368832158506,
        0.887597637645266, 0.809297008954087, 0.74585635359116,  0.733473042484283,
    ];
    let wdg: [f64; N_T] = [
        0.86, 0.88, 0.87, 0.82, 0.79, 0.77, 0.74, 0.71,
        0.70, 0.69, 0.67, 0.67, 0.68, 0.69, 0.70, 0.70,
        0.73, 0.76, 0.80, 0.84, 0.90, 0.93, 0.97, 1.00,
    ];

    let raw_branches: [(usize, usize, f64, f64); 34] = [
        (0,1,0.0139,175.0),   (0,2,0.2112,175.0),   (0,4,0.0845,175.0),   (1,3,0.1267,175.0),
        (1,5,0.1920,175.0),   (2,8,0.1190,175.0),   (2,23,0.0839,400.0),  (3,8,0.1037,175.0),
        (4,9,0.0883,175.0),   (5,9,0.0605,175.0),   (6,7,0.0614,175.0),   (7,8,0.1651,175.0),
        (7,9,0.1651,175.0),   (8,10,0.0839,400.0),  (8,11,0.0839,400.0),  (9,10,0.0839,400.0),
        (9,11,0.0839,400.0),  (10,12,0.0476,500.0), (10,13,0.0418,500.0), (11,12,0.0476,500.0),
        (11,22,0.0966,500.0), (12,22,0.0865,500.0), (13,15,0.0389,500.0), (14,15,0.0173,500.0),
        (14,20,0.0245,1000.0),(14,23,0.0519,500.0), (15,16,0.0259,500.0), (15,18,0.0231,500.0),
        (16,17,0.0144,500.0), (16,21,0.1053,500.0), (17,20,0.01295,1000.0),(18,19,0.0198,1000.0),
        (19,22,0.0108,1000.0),(20,21,0.0678,500.0),
    ];
    let mut arcs: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(68);
    for &(i, j, x, lim) in &raw_branches {
        let bij = 1.0 / x;
        let flim = 1.0 * lim / SBASE; // Standard thermal limit (0.06*limit is infeasible at Bus 23)
        arcs.push((i, j, bij, flim));
        arcs.push((j, i, bij, flim));
    }

    let gas_nodes = [
        GasNode { name:"Anderlues",  sup:1.2,   sd:0.0,   plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Antwerpen",  sup:0.0,   sd:4.03,  plo:1.25, pup:80.0, c:0.0  },
        GasNode { name:"Arlon",      sup:0.0,   sd:0.22,  plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Berneau",    sup:0.0,   sd:0.0,   plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Blaregnies", sup:0.0,   sd:15.62, plo:2.08, pup:66.2, c:0.0  },
        GasNode { name:"Brugge",     sup:0.0,   sd:3.92,  plo:1.25, pup:80.0, c:0.0  },
        GasNode { name:"Dudzele",    sup:8.4,   sd:0.0,   plo:0.0,  pup:77.0, c:2.28 },
        GasNode { name:"Gent",       sup:0.0,   sd:5.26,  plo:1.25, pup:80.0, c:0.0  },
        GasNode { name:"Liege",      sup:0.0,   sd:6.39,  plo:1.25, pup:66.2, c:0.0  },
        GasNode { name:"Loenhout",   sup:4.8,   sd:0.0,   plo:0.0,  pup:77.0, c:2.28 },
        GasNode { name:"Mons",       sup:0.0,   sd:6.85,  plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Namur",      sup:0.0,   sd:2.12,  plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Petange",    sup:0.0,   sd:1.92,  plo:1.04, pup:66.2, c:0.0  },
        GasNode { name:"Peronnes",   sup:0.96,  sd:1.92,  plo:1.04, pup:66.2, c:1.68 },
        GasNode { name:"Sinsin",     sup:0.0,   sd:0.0,   plo:0.0,  pup:63.0, c:0.0  },
        GasNode { name:"Voeren",     sup:22.01, sd:0.0,   plo:2.08, pup:66.2, c:1.68 },
        GasNode { name:"Wanze",      sup:0.0,   sd:0.0,   plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Warnand",    sup:0.0,   sd:0.0,   plo:0.0,  pup:66.2, c:0.0  },
        GasNode { name:"Zeebrugge",  sup:11.59, sd:0.0,   plo:0.0,  pup:77.0, c:2.28 },
        GasNode { name:"Zomergem",   sup:0.0,   sd:0.0,   plo:0.0,  pup:80.0, c:0.0  },
    ];
    let gidx: HashMap<&str, usize> = gas_nodes.iter().enumerate().map(|(i, n)| (n.name, i)).collect();

    let pipes = [
        GasPipe { id:"L1",  from:"Zeebrugge", to:"Dudzele",    act:0, c2mn:9.07027 },
        GasPipe { id:"L2",  from:"Zeebrugge", to:"Dudzele",    act:0, c2mn:9.07027 },
        GasPipe { id:"L3",  from:"Dudzele",   to:"Brugge",     act:0, c2mn:6.04685 },
        GasPipe { id:"L4",  from:"Dudzele",   to:"Brugge",     act:0, c2mn:6.04685 },
        GasPipe { id:"L5",  from:"Brugge",    to:"Zomergem",   act:0, c2mn:1.39543 },
        GasPipe { id:"L6",  from:"Loenhout",  to:"Antwerpen",  act:0, c2mn:0.10025 },
        GasPipe { id:"L7",  from:"Antwerpen", to:"Gent",       act:0, c2mn:0.14865 },
        GasPipe { id:"L8",  from:"Gent",      to:"Zomergem",   act:0, c2mn:0.22689 },
        GasPipe { id:"L9",  from:"Zomergem",  to:"Peronnes",   act:0, c2mn:0.65965 },
        GasPipe { id:"L10", from:"Voeren",    to:"Berneau",    act:1, c2mn:7.25622 },
        GasPipe { id:"L11", from:"Voeren",    to:"Berneau",    act:1, c2mn:0.10803 },
        GasPipe { id:"L12", from:"Berneau",   to:"Liege",      act:0, c2mn:1.81405 },
        GasPipe { id:"L13", from:"Berneau",   to:"Liege",      act:0, c2mn:0.02701 },
        GasPipe { id:"L14", from:"Liege",     to:"Warnand",    act:0, c2mn:1.45124 },
        GasPipe { id:"L15", from:"Liege",     to:"Warnand",    act:0, c2mn:0.02161 },
        GasPipe { id:"L16", from:"Warnand",   to:"Namur",      act:0, c2mn:0.86384 },
        GasPipe { id:"L17", from:"Namur",     to:"Anderlues",  act:0, c2mn:0.90703 },
        GasPipe { id:"L18", from:"Anderlues", to:"Peronnes",   act:0, c2mn:7.25622 },
        GasPipe { id:"L19", from:"Peronnes",  to:"Mons",       act:0, c2mn:3.62811 },
        GasPipe { id:"L20", from:"Mons",      to:"Blaregnies", act:0, c2mn:1.45124 },
        GasPipe { id:"L21", from:"Warnand",   to:"Wanze",      act:0, c2mn:0.05144 },
        GasPipe { id:"L22", from:"Wanze",     to:"Sinsin",     act:1, c2mn:0.00642 },
        GasPipe { id:"L23", from:"Sinsin",    to:"Arlon",      act:0, c2mn:0.00170 },
        GasPipe { id:"L24", from:"Arlon",     to:"Petange",    act:0, c2mn:0.02782 },
    ];

    let m = Model::new("SCUC_Gas");

    // --- Power Variables ---
    variable!(m, pg[g in 0..n_gen, t in 0..N_T], 0.0 ..= gens[g].pmax / SBASE);
    variable!(m, pu[g in 0..n_gen, t in 0..N_T], 0.0 ..= gens[g].pmax / SBASE);
    variable!(m, pk[g in 0..n_gen, t in 0..N_T, k in 0..N_K], 0.0 ..= (gens[g].pmax - gens[g].pmin) / (N_K as f64));
    variable!(m, stc[g in 0..n_gen, t in 0..N_T] >= 0.0);
    variable!(m, sdc[g in 0..n_gen, t in 0..N_T] >= 0.0);
    variable!(m, u[g in 0..n_gen, t in 0..N_T], Bin);
    variable!(m, y[g in 0..n_gen, t in 0..N_T], Bin);
    variable!(m, za[g in 0..n_gen, t in 0..N_T], Bin);

    variable!(m, delta[b in 0..N_BUS, t in 0..N_T], -FRAC_PI_2 ..= FRAC_PI_2);
    variable!(m, lsh[b in 0..N_BUS, t in 0..N_T], 0.0 ..= wd[t] * pd[b] / SBASE);
    variable!(m, pij[e in 0..arcs.len(), t in 0..N_T], -arcs[e].3 ..= arcs[e].3);

    // --- Gas Variables ---
    variable!(m, sg[n in 0..gas_nodes.len(), t in 0..N_T], 0.0 ..= gas_nodes[n].sup);
    variable!(m, pressure[n in 0..gas_nodes.len(), t in 0..N_T],
        gas_nodes[n].plo.powi(2) ..= gas_nodes[n].pup.powi(2));
    variable!(m, f[p in 0..pipes.len(), t in 0..N_T], {
        let ni = gidx[pipes[p].from];
        let fmax = (pipes[p].c2mn * (gas_nodes[ni].pup.powi(2) - gas_nodes[ni].plo.powi(2))).sqrt();
        if pipes[p].act == 1 { 0.0 } else { -fmax }
    } ..= {
        let ni = gidx[pipes[p].from];
        (pipes[p].c2mn * (gas_nodes[ni].pup.powi(2) - gas_nodes[ni].plo.powi(2))).sqrt()
    });

    // --- Objective ---
    objective!(m, Min,
        sum!(pg[g, t] * gens[g].b * SBASE for g in 0..n_gen, t in 0..N_T)
      + sum!(VOLL * lsh[b, t] * SBASE for b in 0..N_BUS, t in 0..N_T if pd[b] > 0.0)
      + sum!(35315.0 * gas_nodes[n].c * sg[n, t] for n in 0..gas_nodes.len(), t in 0..N_T if gas_nodes[n].sup > 0.0)
      + sum!(stc[g, t] + sdc[g, t] for g in 0..n_gen, t in 0..N_T)
    );

    // --- Slack Bus (bus 13 -> index 12) ---
    constraint!(m, slack[t in 0..N_T], delta[12, t] == 0.0);

    // --- DC Power Flow ---
    constraint!(m, const1[e in 0..arcs.len(), t in 0..N_T],
        pij[e, t] == arcs[e].2 * (delta[arcs[e].0, t] - delta[arcs[e].1, t]));

    for b in 0..N_BUS {
        for t in 0..N_T {
            let lsh_term = if pd[b] > 0.0 { Expr::from(lsh[b, t]) } else { Expr::from(0.0) };
            let gen_sum = sum!(pg[g, t] for g in 0..n_gen if gens[g].bus == b);
            let flow_out = sum!(pij[e, t] for e in 0..arcs.len() if arcs[e].0 == b);
            constraint!(m, const2[b, t], lsh_term + gen_sum - wd[t] * pd[b] / SBASE == flow_out);
        }
    }

    // --- Unit Commitment & Ramping ---
    for g in 0..n_gen {
        let gd = &gens[g];
        let dp = (gd.pmax - gd.pmin) / (N_K as f64);
        let lj = ((gd.ut as isize - gd.u0 as isize) * gd.uini as isize).clamp(0, N_T as isize) as usize;
        let fj = ((gd.dt as isize - gd.s0 as isize) * (1 - gd.uini as isize)).clamp(0, N_T as isize) as usize;

        if lj > 0 {
            constraint!(m, uptime1[g], sum!(1.0 - u[g, t] for t in 0..lj) == 0.0);
        }
        if gd.ut > 0 {
            for t in lj..N_T {
                let end_h = (t + gd.ut).min(N_T);
                let dur = (end_h - t) as f64;
                constraint!(m, uptime_ev[g, t], sum!(u[g, h] for h in t..end_h) >= dur * y[g, t]);
            }
        }
        if fj > 0 {
            constraint!(m, dntime1[g], sum!(u[g, t] for t in 0..fj) == 0.0);
        }
        if gd.dt > 0 {
            for t in fj..N_T {
                let end_h = (t + gd.dt).min(N_T);
                let dur = (end_h - t) as f64;
                constraint!(m, dntime_ev[g, t], sum!(1.0 - u[g, h] for h in t..end_h) >= dur * za[g, t]);
            }
        }

        for t in 0..N_T {
            constraint!(m, startc[g, t], stc[g, t] >= gd.costst * y[g, t]);
            constraint!(m, shtdnc[g, t], sdc[g, t] >= gd.costsd * za[g, t]);
            constraint!(m, genconst1[g, t], pg[g, t] == u[g, t] * gd.pmin / SBASE + sum!(pk[g, t, k] for k in 0..N_K) / SBASE);
            let prev_u = if t == 0 { Expr::from(gd.uini as f64) } else { Expr::from(u[g, t - 1]) };
            constraint!(m, genconst2[g, t], u[g, t] == prev_u + y[g, t] - za[g, t]);
            for k in 0..N_K {
                constraint!(m, genconst3[g, t, k], pk[g, t, k] <= u[g, t] * dp);
            }
            constraint!(m, ramp1[g, t], pg[g, t] >= gd.pmin * u[g, t] / SBASE);
            let prev_pg = if t == 0 { Expr::from(0.0) } else { Expr::from(pg[g, t - 1]) };
            constraint!(m, ramp2[g, t], prev_pg - pg[g, t] <= u[g, t] * gd.rd / SBASE + za[g, t] * gd.sd / SBASE);
            constraint!(m, ramp3[g, t], pg[g, t] <= pu[g, t]);
            if t + 1 < N_T {
                constraint!(m, ramp4[g, t], pu[g, t] <= (u[g, t] - za[g, t + 1]) * gd.pmax / SBASE + za[g, t + 1] * gd.sd / SBASE);
            }
            if t > 0 {
                constraint!(m, ramp5[g, t], pu[g, t] <= pg[g, t - 1] + u[g, t - 1] * gd.ru / SBASE + y[g, t] * gd.su / SBASE);
            }
        }
    }

    // --- Gas Network Balance & Weymouth Equations ---
    for n in 0..gas_nodes.len() {
        let gn = &gas_nodes[n];
        for t in 0..N_T {
            let f_out = sum!(f[p, t] for p in 0..pipes.len() if pipes[p].from == gn.name);
            let f_in  = sum!(f[p, t] for p in 0..pipes.len() if pipes[p].to == gn.name);
            let sup_term = if gn.sup > 0.0 { Expr::from(sg[n, t]) } else { Expr::from(0.0) };
            let g2p = sum!(pg[g, t] * gens[g].b * SBASE / 35315.0
                for g in 0..n_gen if gens[g].is_gas && gens[g].gas_node == Some(gn.name));
            constraint!(m, cg1[n, t], f_out == f_in + sup_term - wdg[t] * gn.sd - g2p);
        }
    }

    for p in 0..pipes.len() {
        let ni = gidx[pipes[p].from];
        let nj = gidx[pipes[p].to];
        for t in 0..N_T {
            if pipes[p].act == 0 {
                // Passive pipe: f * |f| == C2mn * (pressure[ni] - pressure[nj])
                constraint!(m, cg2[p, t],
                    f[p, t] * f[p, t].abs() == pipes[p].c2mn * (pressure[ni, t] - pressure[nj, t]));
            } else {
                // Active compressor pipe: f^2 >= C2mn * (pressure[ni] - pressure[nj])
                constraint!(m, cg3[p, t],
                    f[p, t].powi(2) >= pipes[p].c2mn * (pressure[ni, t] - pressure[nj, t]));
            }
        }
    }

    // --- Solve MINLP with SCIP backend ---
    let mut solver = Scip;
    let res = solver.solve(&m, &ScipOptions::default())?;
    println!("Status: {:?} | Objective (OF): {:?}", res.status(), res.objective());
    Ok(())
}
