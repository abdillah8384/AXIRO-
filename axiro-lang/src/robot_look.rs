//! Rupa robot AXIRO (sama dengan contoh 07 dan 08) untuk model humanoid MuJoCo.
//! Hanya gambar: massa, tumbukan, dan gerak tetap dari MuJoCo. Tiap bagian menempel pada satu badan model.
use serde_json::{json, Value as J};

pub const BODIES: [&str; 16] = ["torso", "head", "waist_lower", "pelvis", "thigh_right", "shin_right", "foot_right", "thigh_left", "shin_left", "foot_left", "upper_arm_right", "lower_arm_right", "hand_right", "upper_arm_left", "lower_arm_left", "hand_left"];

type V = [f64; 3];
fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn unit(a: V) -> V { let l = dot(a, a).sqrt(); [a[0] / l, a[1] / l, a[2] / l] }
/// Sudut x-y-z (derajat) untuk benda yang sumbu -z-nya menuju `along` dan sumbu x-nya sedekat mungkin dengan `front`.
fn aim(along: V, front: V) -> V {
    let z = unit([-along[0], -along[1], -along[2]]); let k = dot(front, z); let x = unit([front[0] - k * z[0], front[1] - k * z[1], front[2] - k * z[2]]); let y = cross(z, x);
    [y[2].atan2(z[2]).to_degrees(), (-x[2]).asin().to_degrees(), x[1].atan2(x[0]).to_degrees()]
}

pub fn parts(n: &str, accent: &str, floor: bool) -> Vec<J> {
    let mut out = vec![];
    if floor { out.push(json!({ "k": "ground", "a": [format!("{n}.floor")], "o": { "size": 12, "grid": 0.25 } })); }
    // Jangkar tiap badan: titik kecil yang tertutup bagian lain
    for b in BODIES { out.push(json!({ "k": "ball", "a": [format!("{n}.{b}")], "o": { "r": 0.002, "color": "#1e293b" } })); }
    let white = json!({ "color": "#f1f5f9", "shine": 0.55 }); let dark = json!({ "color": "#1e293b", "shine": 0.5, "metal": 0.5 });
    let glass = json!({ "color": "#0b1120", "shine": 0.95 }); let tint = json!({ "color": accent, "shine": 0.6 }); let glow = json!({ "color": "#22d3ee" });
    let mut k = 0;
    let mut add = |kind: &str, on: &str, at: V, look: &J, shape: J| -> String {
        k += 1; let id = format!("{n}.part{k}"); let mut o = shape; for (a, b) in look.as_object().unwrap() { o[a] = b.clone(); }
        o["at"] = json!(at); o["on"] = json!(format!("{n}.{on}")); out.push(json!({ "k": kind, "a": [id], "o": o })); format!("part{k}")
    };
    // Badan
    add("box", "torso", [0.0, 0.0, -0.005], &white, json!({ "size": [0.2, 0.31, 0.27], "round": 0.08 }));
    add("box", "torso", [0.092, 0.0, 0.035], &glass, json!({ "size": [0.03, 0.17, 0.1], "round": 0.012 }));
    add("box", "torso", [0.105, 0.0, 0.035], &glow, json!({ "size": [0.012, 0.1, 0.012], "round": 0.005 }));
    add("box", "torso", [-0.115, 0.0, 0.01], &dark, json!({ "size": [0.1, 0.23, 0.22], "round": 0.035 }));
    add("tube", "torso", [0.0, 0.0, 0.125], &dark, json!({ "r": 0.04, "h": 0.08 }));
    add("capsule", "waist_lower", [0.0, 0.0, 0.01], &dark, json!({ "r": 0.075, "top": 0.085, "h": 0.1 }));
    add("box", "pelvis", [0.0; 3], &white, json!({ "size": [0.16, 0.22, 0.13], "round": 0.05 }));
    add("box", "pelvis", [0.0, 0.0, 0.045], &tint, json!({ "size": [0.165, 0.2, 0.025], "round": 0.012 }));
    // Kepala
    add("capsule", "head", [0.0, 0.0, 0.01], &white, json!({ "r": 0.076, "top": 0.09, "h": 0.07 }));
    add("box", "head", [0.066, 0.0, 0.02], &glass, json!({ "size": [0.07, 0.145, 0.085], "round": 0.032 }));
    for y in [0.033, -0.033] { add("ball", "head", [0.096, y, 0.027], &json!({ "color": "#67e8f9" }), json!({ "r": 0.011 })); }
    add("tube", "head", [0.0, 0.0, 0.015], &dark, json!({ "r": 0.034, "h": 0.2, "turn": [90, 0, 0] }));
    for (s, y) in [("right", -1.0), ("left", 1.0)] {
        // Kaki
        let (thigh, shin, foot) = (format!("thigh_{s}"), format!("shin_{s}"), format!("foot_{s}"));
        add("ball", &thigh, [0.0; 3], &dark, json!({ "r": 0.066 }));
        add("capsule", &thigh, [0.0, 0.0, -0.2], &white, json!({ "r": 0.052, "top": 0.07, "h": 0.23 }));
        add("box", &thigh, [0.063, 0.0, -0.18], &tint, json!({ "size": [0.02, 0.05, 0.17], "round": 0.009, "turn": [0, 4, 0] }));
        add("ball", &shin, [0.0; 3], &dark, json!({ "r": 0.054 }));
        add("box", &shin, [0.04, 0.0, 0.005], &tint, json!({ "size": [0.04, 0.07, 0.09], "round": 0.018 }));
        add("capsule", &shin, [0.0, 0.0, -0.185], &white, json!({ "r": 0.037, "top": 0.052, "h": 0.22 }));
        add("ball", &foot, [0.0, 0.0, 0.05], &dark, json!({ "r": 0.04 }));
        add("box", &foot, [0.035, 0.0, -0.016], &dark, json!({ "size": [0.25, 0.098, 0.022], "round": 0.01 }));
        add("box", &foot, [0.035, 0.0, 0.016], &white, json!({ "size": [0.225, 0.088, 0.055], "round": 0.026 }));
        // Lengan: pada model, lengan atas menuju siku (1, y, -1) dan lengan bawah menuju tangan (1, -y, 1)
        let (upper, lower) = (format!("upper_arm_{s}"), format!("lower_arm_{s}")); let (u, f) = ([1.0, y, -1.0], [1.0, -y, 1.0]);
        add("ball", "torso", [0.0, 0.165 * y, 0.06], &dark, json!({ "r": 0.058 }));
        let a = add("ball", &upper, [0.0; 3], &dark, json!({ "r": 0.05, "turn": aim(u, f) }));
        add("capsule", &a, [0.0, 0.0, 0.008], &tint, json!({ "r": 0.054, "top": 0.06, "h": 0.03 }));
        add("capsule", &a, [0.0, 0.0, -0.165], &white, json!({ "r": 0.038, "top": 0.047, "h": 0.17 }));
        let b = add("ball", &lower, [0.0; 3], &dark, json!({ "r": 0.041, "turn": aim(f, [-u[0], -u[1], -u[2]]) }));
        add("capsule", &b, [0.0, 0.0, -0.14], &white, json!({ "r": 0.029, "top": 0.04, "h": 0.18 }));
        add("box", &b, [0.0, 0.0, -0.3], &dark, json!({ "size": [0.055, 0.032, 0.075], "round": 0.014 }));
        for x in [-0.018, 0.0, 0.018] { add("capsule", &b, [x, 0.0, -0.358], &dark, json!({ "r": 0.0085, "h": 0.045 })); }
        add("capsule", &b, [0.04, 0.0, -0.313], &dark, json!({ "r": 0.009, "h": 0.035, "turn": [0, -35, 0] }));
    }
    out
}
