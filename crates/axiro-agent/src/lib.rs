//! AXIRO Studio AI Agent.
//!
//! * **Code Doctor**: deterministic rules first ([`doctor`]); LLM is only used when rules are insufficient.
//!   Every LLM proposal is verified by the compiler. No edit is applied without user confirmation.
//! * **AI Chat Assistant**: multi-turn Q&A supporting Local AI (Ollama / OpenAI-compatible) and commercial
//!   APIs (Google Gemini, OpenAI GPT, Anthropic Claude, xAI Grok).

pub mod diff;
pub use axiro::agent::{doctor, llm, GUIDE};

use axiro::agent::llm::{Config, Message};
use serde::Serialize;
use serde_json::{json, Value as J};

#[derive(Clone, Debug, Serialize)]
pub struct Proposal {
    /// "rules", "llm", or "explain"
    pub source: String,
    pub diagnosis: String,
    pub explanation: String,
    /// Full repaired script; None if explanation only
    pub fixed: Option<String>,
    pub unified_diff: String,
    pub rows: Vec<diff::Row>,
    /// Passes the AXIRO compiler
    pub compiles: bool,
    pub remaining: Option<String>,
    pub line: Option<usize>,
}

fn window(code: &str, line: Option<usize>, r: usize) -> String {
    let n = code.lines().count();
    let (a, b) = match line { Some(l) => (l.saturating_sub(r).max(1), (l + r).min(n)), None => (1, n.min(4 * r)) };
    code.lines().enumerate().skip(a - 1).take(b + 1 - a).map(|(i, l)| format!("{:>4}{} {}", i + 1, if Some(i + 1) == line { ">" } else { "|" }, l)).collect::<Vec<_>>().join("\n")
}

fn schema() -> J {
    json!({ "type": "object", "required": ["diagnosis", "explanation", "edits"], "properties": {
        "diagnosis": { "type": "string" }, "explanation": { "type": "string" },
        "edits": { "type": "array", "items": { "type": "object", "required": ["start", "end", "text"], "properties": { "start": { "type": "integer" }, "end": { "type": "integer" }, "text": { "type": "string" } } } } } })
}

fn apply(code: &str, e: &J) -> Result<String, String> {
    let mut ls: Vec<String> = code.lines().map(str::to_string).collect();
    let mut v: Vec<(usize, usize, String)> = e.as_array().ok_or("model did not return an edits list")?.iter().map(|q| Some((q["start"].as_u64()? as usize, q["end"].as_u64()? as usize, q["text"].as_str()?.to_string()))).collect::<Option<_>>().ok_or("invalid edit format")?;
    v.sort_by_key(|q| q.0);
    let mut last = 0;
    for q in &v { if q.0 == 0 || q.0 <= last || q.1 + 1 < q.0 || q.1 > ls.len() { return Err("edit points to out-of-range or overlapping lines".into()); } last = q.1.max(q.0 - 1); }
    for (a, b, t) in v.into_iter().rev() { let new: Vec<String> = if t.is_empty() { vec![] } else { t.trim_end_matches('\n').lines().map(str::to_string).collect() }; ls.splice(a - 1..b, new); }
    Ok(ls.join("\n") + if code.ends_with('\n') { "\n" } else { "" })
}

fn proposal(source: &str, code: &str, fixed: String, diagnosis: String, explanation: String, line: Option<usize>) -> Proposal {
    let rows = diff::rows(code, &fixed);
    let remaining = doctor::check(&fixed).err();
    Proposal { source: source.into(), diagnosis, explanation, unified_diff: diff::unified(&rows, 3), rows, compiles: remaining.is_none(), remaining, line, fixed: Some(fixed) }
}

/// Diagnose a compiler or runtime error. `cfg = None` runs offline rules only.
pub fn diagnose(code: &str, err: &str, cfg: Option<&Config>) -> Result<Proposal, String> {
    let line = doctor::deep_line(err);
    let head = err.trim().to_string();
    let rule = doctor::repair(code, err).map(|f| {
        let why = f.notes.iter().map(|(l, w)| if *l > 0 { format!("Line {l}: {w}") } else { w.clone() }).collect::<Vec<_>>().join("\n");
        proposal("rules", code, f.code, head.clone(), why, line)
    });
    if let Some(p) = &rule { if p.compiles { return Ok(p.clone()); } }
    if let Some(c) = cfg {
        let sys = format!("{GUIDE}\n\nRespond ONLY with JSON: {{\"diagnosis\": one sentence, \"explanation\": brief reason in English, \"edits\": [{{\"start\": start line, \"end\": end line, \"text\": replacement text with indentation}}]}}. Line numbers follow the snippet. Leave edits empty if it is not a code bug.");
        let base = format!("Error:\n{head}\n\nSnippet (line marked > is the error location):\n{}", window(code, line, 25));
        let mut ask = base.clone();
        let mut last: Option<Proposal> = None;
        for _ in 0..2 {
            let t = llm::chat(c, &sys, &ask, Some(&schema()))?;
            let j: J = serde_json::from_str(t.trim().trim_start_matches("```json").trim_matches('`').trim()).map_err(|_| "model response was not valid JSON; try another model".to_string())?;
            let s = |k: &str| j[k].as_str().unwrap_or("").to_string();
            if j["edits"].as_array().map_or(true, |a| a.is_empty()) { return Ok(Proposal { source: "llm".into(), diagnosis: s("diagnosis"), explanation: s("explanation"), fixed: None, unified_diff: String::new(), rows: vec![], compiles: false, remaining: None, line }); }
            match apply(code, &j["edits"]) {
                Ok(f) => { let p = proposal("llm", code, f, s("diagnosis"), s("explanation"), line); if p.compiles { return Ok(p); } ask = format!("{base}\n\nYour previous proposal:\n{}\nstill failed to compile: {}\nFix the proposal using the original snippet line numbers.", p.unified_diff, p.remaining.clone().unwrap_or_default()); last = Some(p); }
                Err(e) => ask = format!("{base}\n\nYour proposal was rejected: {e}."),
            }
        }
        if let Some(p) = last.or(rule) { return Ok(p); }
        return Err("model did not produce a usable fix".into());
    }
    if let Some(p) = rule { return Ok(p); }
    let known = doctor::explain(err);
    Ok(Proposal { source: "explain".into(), diagnosis: head, explanation: known.unwrap_or("No automatic repair rule for this error yet. Configure an AI provider in the AI Chat panel to get a suggested fix.").into(), fixed: None, unified_diff: String::new(), rows: vec![], compiles: false, remaining: None, line })
}

/// Single-turn question with active script as context.
pub fn ask(question: &str, code: &str, context: &str, cfg: &Config) -> Result<String, String> {
    chat(&[Message { role: "user".into(), content: question.into() }], code, context, cfg)
}

/// Multi-turn AI chat with optional active script & solver context.
pub fn chat(history: &[Message], code: &str, context: &str, cfg: &Config) -> Result<String, String> {
    let mut sys = format!(
        "{GUIDE}\n\nYou are the AXIRO Studio AI Assistant. Answer clearly and concisely in English. \
         You help users write AXIRO scripts, design mathematical optimization models, configure external solvers, \
         and build 3D engineering simulations (e.g., inverted pendulum, rotary pendulum, quadcopter, control systems). \
         When providing AXIRO code, wrap it in ```axiro ... ``` code blocks."
    );
    if !context.trim().is_empty() {
        sys.push_str("\n\nAXIRO runtime context:\n");
        sys.push_str(context.trim());
    }
    if !code.trim().is_empty() {
        let c: String = code.chars().take(12_000).collect();
        sys.push_str("\n\nActive AXIRO script in editor:\n```axiro\n");
        sys.push_str(&c);
        sys.push_str("\n```");
    }
    llm::chat_messages(cfg, &sys, history, None)
}

#[cfg(test)]
mod tests;
