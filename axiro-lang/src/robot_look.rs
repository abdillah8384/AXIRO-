//! Rupa robot AXIRO (sama dengan contoh 07 dan 08) untuk model `axiro_humanoid.xml`.
//! Hanya gambar: massa, tumbukan, dan gerak tetap dari mesin fisika. Tiap bagian menempel pada satu badan model.
use serde_json::{json, Value as J};

pub const BODIES: [&str; 16] = ["pelvis", "waist", "chest", "head", "thigh_r", "shin_r", "foot_r", "thigh_l", "shin_l", "foot_l", "upper_arm_r", "forearm_r", "hand_r", "upper_arm_l", "forearm_l", "hand_l"];

type V = [f64; 3];
pub fn parts(n: &str, accent: &str, floor: bool) -> Vec<J> {
    let mut out = vec![];
    if floor { out.push(json!({ "k": "ground", "a": [format!("{n}.floor")], "o": { "size": 12, "grid": 0.25 } })); }
    // Jangkar tiap badan: titik kecil yang tertutup bagian lain
    for b in BODIES { out.push(json!({ "k": "ball", "a": [format!("{n}.{b}")], "o": { "r": 0.002, "color": "#1e293b" } })); }
    let white = json!({ "color": "#f1f5f9", "shine": 0.55 }); let dark = json!({ "color": "#1e293b", "shine": 0.5, "metal": 0.5 });
    let glass = json!({ "color": "#0b1120", "shine": 0.95 }); let tint = json!({ "color": accent, "shine": 0.6 }); let glow = json!({ "color": "#22d3ee" });
    let mut k = 0;
    let mut add = |kind: &str, on: &str, at: V, look: &J, shape: J| {
        k += 1; let mut o = shape; for (a, b) in look.as_object().unwrap() { o[a] = b.clone(); }
        o["at"] = json!(at); o["on"] = json!(format!("{n}.{on}")); out.push(json!({ "k": kind, "a": [format!("{n}.part{k}")], "o": o }));
    };
    // Badan
    add("box", "pelvis", [0.0; 3], &white, json!({ "size": [0.16, 0.22, 0.13], "round": 0.05 }));
    add("box", "pelvis", [0.0, 0.0, 0.045], &tint, json!({ "size": [0.165, 0.2, 0.025], "round": 0.012 }));
    add("capsule", "waist", [0.0; 3], &dark, json!({ "r": 0.075, "top": 0.085, "h": 0.1 }));
    add("box", "chest", [0.0; 3], &white, json!({ "size": [0.2, 0.33, 0.29], "round": 0.08 }));
    add("box", "chest", [0.092, 0.0, 0.04], &glass, json!({ "size": [0.03, 0.17, 0.1], "round": 0.012 }));
    add("box", "chest", [0.105, 0.0, 0.04], &glow, json!({ "size": [0.012, 0.1, 0.012], "round": 0.005 }));
    add("box", "chest", [-0.115, 0.0, 0.02], &dark, json!({ "size": [0.1, 0.23, 0.24], "round": 0.035 }));
    add("tube", "chest", [0.0, 0.0, 0.17], &dark, json!({ "r": 0.04, "h": 0.1 }));
    // Kepala
    add("capsule", "head", [0.0; 3], &white, json!({ "r": 0.078, "top": 0.092, "h": 0.075 }));
    add("box", "head", [0.066, 0.0, 0.01], &glass, json!({ "size": [0.07, 0.145, 0.085], "round": 0.032 }));
    for y in [0.033, -0.033] { add("ball", "head", [0.096, y, 0.017], &json!({ "color": "#67e8f9" }), json!({ "r": 0.011 })); }
    add("tube", "head", [0.0, 0.0, 0.005], &dark, json!({ "r": 0.034, "h": 0.2, "turn": [90, 0, 0] }));
    for (s, y) in [("r", -1.0), ("l", 1.0)] {
        // Kaki
        let (thigh, shin, foot) = (format!("thigh_{s}"), format!("shin_{s}"), format!("foot_{s}"));
        add("ball", &thigh, [0.0; 3], &dark, json!({ "r": 0.066 }));
        add("capsule", &thigh, [0.0, 0.0, -0.2], &white, json!({ "r": 0.052, "top": 0.07, "h": 0.23 }));
        add("box", &thigh, [0.063, 0.0, -0.18], &tint, json!({ "size": [0.02, 0.05, 0.17], "round": 0.009, "turn": [0, 4, 0] }));
        add("ball", &shin, [0.0; 3], &dark, json!({ "r": 0.054 }));
        add("box", &shin, [0.04, 0.0, 0.005], &tint, json!({ "size": [0.04, 0.07, 0.09], "round": 0.018 }));
        add("capsule", &shin, [0.0, 0.0, -0.2], &white, json!({ "r": 0.037, "top": 0.052, "h": 0.24 }));
        add("ball", &foot, [0.0; 3], &dark, json!({ "r": 0.04 }));
        add("box", &foot, [0.04, 0.0, -0.069], &dark, json!({ "size": [0.25, 0.098, 0.022], "round": 0.01 }));
        add("box", &foot, [0.04, 0.0, -0.037], &white, json!({ "size": [0.225, 0.088, 0.055], "round": 0.026 }));
        // Lengan
        let (upper, lower) = (format!("upper_arm_{s}"), format!("forearm_{s}"));
        add("ball", &upper, [0.0; 3], &dark, json!({ "r": 0.06 }));
        add("capsule", &upper, [0.0, 0.022 * y, 0.012], &tint, json!({ "r": 0.052, "top": 0.058, "h": 0.03 }));
        add("capsule", &upper, [0.0, 0.015 * y, -0.14], &white, json!({ "r": 0.038, "top": 0.047, "h": 0.15 }));
        add("ball", &lower, [0.0; 3], &dark, json!({ "r": 0.041 }));
        add("capsule", &lower, [0.0, 0.0, -0.12], &white, json!({ "r": 0.029, "top": 0.04, "h": 0.15 }));
        add("box", &lower, [0.0, 0.0, -0.262], &dark, json!({ "size": [0.055, 0.032, 0.075], "round": 0.014 }));
        for x in [-0.018, 0.0, 0.018] { add("capsule", &lower, [x, 0.0, -0.32], &dark, json!({ "r": 0.0085, "h": 0.045 })); }
        add("capsule", &lower, [0.04, 0.0, -0.275], &dark, json!({ "r": 0.009, "h": 0.035, "turn": [0, -35, 0] }));
    }
    out
}
