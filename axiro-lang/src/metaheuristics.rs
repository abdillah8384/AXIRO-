#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};

#[inline(always)]
fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 40) as f32 * (1.0 / 16777216.0)
}

#[inline(always)]
fn eval_sphere(x: &[f32]) -> f64 {
    #[cfg(feature = "parallel")]
    if x.len() >= 100_000 {
        return x.par_iter().map(|&v| (v as f64) * (v as f64)).sum();
    }
    x.iter().map(|&v| (v as f64) * (v as f64)).sum()
}

/// Particle Swarm Optimization (PSO) Skala Besar hingga 10^6 dimensi
/// Mengembalikan (best_fitness, history_per_iter)
pub fn pso_sphere_with_history(dim: usize, swarm_size: usize, iters: usize) -> (f64, Vec<f64>) {
    if dim == 0 || swarm_size == 0 {
        return (0.0, vec![0.0]);
    }
    let w: f32 = 0.729;
    let c1: f32 = 1.49445;
    let c2: f32 = 1.49445;

    let mut pos: Vec<Vec<f32>> = (0..swarm_size)
        .map(|p| {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64
                .wrapping_add((p as u64).wrapping_add(1).wrapping_mul(1337))
                | 1;
            (0..dim).map(|_| (xorshift64(&mut seed) - 0.5) * 10.0).collect()
        })
        .collect();

    let mut vel: Vec<Vec<f32>> = (0..swarm_size).map(|_| vec![0.0f32; dim]).collect();
    let mut pbest_pos = pos.clone();
    let mut pbest_val: Vec<f64> = pos.iter().map(|x| eval_sphere(x)).collect();

    let mut gbest_idx = 0;
    let mut gbest_val = pbest_val[0];
    for (i, &v) in pbest_val.iter().enumerate() {
        if v < gbest_val { gbest_val = v; gbest_idx = i; }
    }
    let mut gbest_pos = pbest_pos[gbest_idx].clone();
    let mut history = Vec::with_capacity(iters + 1);
    history.push(gbest_val);

    for iter in 0..iters {
        #[cfg(feature = "parallel")]
        let iter_results: Vec<(usize, f64)> = pos
            .par_iter_mut()
            .zip(vel.par_iter_mut())
            .zip(pbest_pos.par_iter_mut())
            .zip(pbest_val.par_iter_mut())
            .enumerate()
            .map(|(p_idx, (((x, v), pb_x), pb_v))| {
                let mut seed = ((iter as u64).wrapping_add(1) << 32)
                    ^ ((p_idx as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95))
                    | 1;
                let mut sum_sq: f64 = 0.0;
                for d in 0..dim {
                    let r1 = xorshift64(&mut seed);
                    let r2 = xorshift64(&mut seed);
                    let nv = w * v[d] + c1 * r1 * (pb_x[d] - x[d]) + c2 * r2 * (gbest_pos[d] - x[d]);
                    let nx = x[d] + nv;
                    v[d] = nv;
                    x[d] = nx;
                    let nx64 = nx as f64;
                    sum_sq += nx64 * nx64;
                }
                if sum_sq < *pb_v { *pb_v = sum_sq; pb_x.copy_from_slice(x); }
                (p_idx, sum_sq)
            })
            .collect();

        #[cfg(not(feature = "parallel"))]
        let iter_results: Vec<(usize, f64)> = pos
            .iter_mut()
            .zip(vel.iter_mut())
            .zip(pbest_pos.iter_mut())
            .zip(pbest_val.iter_mut())
            .enumerate()
            .map(|(p_idx, (((x, v), pb_x), pb_v))| {
                let mut seed = ((iter as u64).wrapping_add(1) << 32)
                    ^ ((p_idx as u64).wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95))
                    | 1;
                let mut sum_sq: f64 = 0.0;
                for d in 0..dim {
                    let r1 = xorshift64(&mut seed);
                    let r2 = xorshift64(&mut seed);
                    let nv = w * v[d] + c1 * r1 * (pb_x[d] - x[d]) + c2 * r2 * (gbest_pos[d] - x[d]);
                    let nx = x[d] + nv;
                    v[d] = nv;
                    x[d] = nx;
                    let nx64 = nx as f64;
                    sum_sq += nx64 * nx64;
                }
                if sum_sq < *pb_v { *pb_v = sum_sq; pb_x.copy_from_slice(x); }
                (p_idx, sum_sq)
            })
            .collect();

        for (p_idx, val) in iter_results {
            if val < gbest_val {
                gbest_val = val;
                gbest_pos.copy_from_slice(&pos[p_idx]);
            }
        }
        history.push(gbest_val);
    }
    (gbest_val, history)
}

pub fn pso_sphere_large_scale(dim: usize, swarm_size: usize, iters: usize) -> f64 {
    pso_sphere_with_history(dim, swarm_size, iters).0
}

/// Differential Evolution (DE/best/1/bin) Skala Besar hingga 10^6 dimensi
pub fn de_sphere_large_scale(dim: usize, pop_size: usize, gens: usize) -> f64 {
    if dim == 0 {
        return 0.0;
    }
    let pop_n = pop_size.max(4);
    let f_mut: f32 = 0.5;
    let cr: f32 = 0.7;

    let mut pop: Vec<Vec<f32>> = (0..pop_n)
        .map(|i| {
            let mut seed = 0xD1B5_4A32_D192_ED03u64
                .wrapping_add((i as u64).wrapping_add(1).wrapping_mul(7919))
                | 1;
            (0..dim).map(|_| (xorshift64(&mut seed) - 0.5) * 10.0).collect()
        })
        .collect();

    let mut fitness: Vec<f64> = pop.iter().map(|x| eval_sphere(x)).collect();
    let mut best_idx = 0;
    for (i, &v) in fitness.iter().enumerate() {
        if v < fitness[best_idx] { best_idx = i; }
    }

    for g in 0..gens {
        let snap = pop.clone();
        let best_vec = &snap[best_idx];

        #[cfg(feature = "parallel")]
        let updates: Vec<Option<(Vec<f32>, f64)>> = (0..pop_n)
            .into_par_iter()
            .map(|i| {
                let mut seed = ((g as u64).wrapping_add(1) << 32)
                    ^ ((i as u64).wrapping_add(1).wrapping_mul(0x94D0_49BB_1331_11EB))
                    | 1;
                let r1 = (i + 1 + ((xorshift64(&mut seed) * 100.0) as usize)) % pop_n;
                let r2 = (r1 + 1 + ((xorshift64(&mut seed) * 100.0) as usize)) % pop_n;
                let j_rand = (xorshift64(&mut seed) * (dim as f32)) as usize % dim;

                let mut trial = vec![0.0f32; dim];
                let mut sum_sq: f64 = 0.0;
                for d in 0..dim {
                    let val = if xorshift64(&mut seed) < cr || d == j_rand {
                        best_vec[d] + f_mut * (snap[r1][d] - snap[r2][d])
                    } else {
                        snap[i][d]
                    };
                    trial[d] = val;
                    let v64 = val as f64;
                    sum_sq += v64 * v64;
                }
                if sum_sq < fitness[i] { Some((trial, sum_sq)) } else { None }
            })
            .collect();

        #[cfg(not(feature = "parallel"))]
        let updates: Vec<Option<(Vec<f32>, f64)>> = (0..pop_n)
            .map(|i| {
                let mut seed = ((g as u64).wrapping_add(1) << 32)
                    ^ ((i as u64).wrapping_add(1).wrapping_mul(0x94D0_49BB_1331_11EB))
                    | 1;
                let r1 = (i + 1 + ((xorshift64(&mut seed) * 100.0) as usize)) % pop_n;
                let r2 = (r1 + 1 + ((xorshift64(&mut seed) * 100.0) as usize)) % pop_n;
                let j_rand = (xorshift64(&mut seed) * (dim as f32)) as usize % dim;

                let mut trial = vec![0.0f32; dim];
                let mut sum_sq: f64 = 0.0;
                for d in 0..dim {
                    let val = if xorshift64(&mut seed) < cr || d == j_rand {
                        best_vec[d] + f_mut * (snap[r1][d] - snap[r2][d])
                    } else {
                        snap[i][d]
                    };
                    trial[d] = val;
                    let v64 = val as f64;
                    sum_sq += v64 * v64;
                }
                if sum_sq < fitness[i] { Some((trial, sum_sq)) } else { None }
            })
            .collect();

        for (i, upd) in updates.into_iter().enumerate() {
            if let Some((t_vec, t_fit)) = upd {
                pop[i] = t_vec;
                fitness[i] = t_fit;
                if t_fit < fitness[best_idx] { best_idx = i; }
            }
        }
    }
    fitness[best_idx]
}

pub struct MetaheuristicsLib;

impl AxiroLibrary for MetaheuristicsLib {
    fn name(&self) -> &'static str { "metaheuristics" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("pso_optimize", |args| {
            if args.len() != 3 { return Err("pso_optimize(dim, swarm_size, iters) butuh 3 argumen".into()); }
            let dim = match args[0] { Value::Scalar(v) => v as usize, _ => return Err("dim harus angka".into()) };
            let swarm = match args[1] { Value::Scalar(v) => v as usize, _ => return Err("swarm_size harus angka".into()) };
            let iters = match args[2] { Value::Scalar(v) => v as usize, _ => return Err("iters harus angka".into()) };
            Ok(Value::Scalar(pso_sphere_large_scale(dim, swarm, iters)))
        });
        registry.register_fn("de_optimize", |args| {
            if args.len() != 3 { return Err("de_optimize(dim, pop_size, gens) butuh 3 argumen".into()); }
            let dim = match args[0] { Value::Scalar(v) => v as usize, _ => return Err("dim harus angka".into()) };
            let pop = match args[1] { Value::Scalar(v) => v as usize, _ => return Err("pop_size harus angka".into()) };
            let gens = match args[2] { Value::Scalar(v) => v as usize, _ => return Err("gens harus angka".into()) };
            Ok(Value::Scalar(de_sphere_large_scale(dim, pop, gens)))
        });
    }
}
