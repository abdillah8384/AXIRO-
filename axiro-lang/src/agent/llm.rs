//! Multi-provider LLM client for AXIRO.
//! Supports Local AI (Ollama & OpenAI-compatible local servers like LM Studio / vLLM / llama.cpp)
//! as well as commercial cloud APIs: Google Gemini, OpenAI GPT, Anthropic Claude, and xAI Grok.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    /// "ollama" | "local" | "openai" | "gemini" | "claude" | "grok"
    pub kind: String,
    pub url: String,
    pub model: String,
    #[serde(skip_serializing)]
    pub key: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    /// "user" or "assistant"
    pub role: String,
    pub content: String,
}

fn agent(t: u64) -> Result<ureq::Agent, String> {
    let c = native_tls::TlsConnector::new().map_err(|e| e.to_string())?;
    Ok(ureq::AgentBuilder::new()
        .tls_connector(Arc::new(c))
        .timeout_connect(Duration::from_secs(5))
        .timeout(Duration::from_secs(t))
        .build())
}

fn local(u: &str) -> bool {
    let h = u.split("://").nth(1).unwrap_or("").split(['/', ':']).next().unwrap_or("");
    ["localhost", "127.0.0.1", "[", "[::1]"].contains(&h)
}

fn default_url(kind: &str) -> &'static str {
    match kind {
        "local" => "http://localhost:1234/v1",
        "openai" => "https://api.openai.com/v1",
        "gemini" => "https://generativelanguage.googleapis.com/v1beta",
        "claude" => "https://api.anthropic.com/v1",
        "grok" => "https://api.x.ai/v1",
        _ => "http://localhost:11434",
    }
}

pub fn preset_models(kind: &str) -> Vec<String> {
    let list: &[&str] = match kind {
        "openai" => &["gpt-5.2", "gpt-5", "gpt-5-mini", "gpt-4.1", "o3", "o4-mini"],
        "gemini" => &["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
        "claude" => &["claude-opus-4-6", "claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5"],
        "grok" => &["grok-4", "grok-4-fast", "grok-3", "grok-3-mini"],
        "local" => &["qwen2.5-coder", "deepseek-r1", "llama3.3"],
        _ => &["qwen2.5-coder", "llama3.3", "deepseek-r1"],
    };
    list.iter().map(|s| (*s).to_string()).collect()
}

impl Config {
    /// Human-readable location where the model runs, displayed to the user.
    pub fn place(&self) -> String {
        match self.base() {
            Ok(b) if local(&b) => "this computer (local)".into(),
            Ok(b) => format!("{} (script and prompt are sent to this endpoint)", b.split("://").nth(1).unwrap_or(&b).split('/').next().unwrap_or("")),
            Err(e) => e,
        }
    }

    fn kind_norm(&self) -> &str {
        if self.kind.trim().is_empty() { "ollama" } else { self.kind.trim() }
    }

    fn base(&self) -> Result<String, String> {
        let k = self.kind_norm();
        let u = if self.url.trim().is_empty() { default_url(k) } else { self.url.trim() };
        if !(u.starts_with("http://") || u.starts_with("https://")) {
            return Err("Endpoint URL must start with http:// or https://".into());
        }
        if u.starts_with("http://") && !local(u) {
            return Err("Remote endpoints outside this computer must use https://".into());
        }
        Ok(u.trim_end_matches('/').to_string())
    }
}

fn show(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(c, r) => format!("Server responded {c}: {}", r.into_string().unwrap_or_default().chars().take(350).collect::<String>()),
        ureq::Error::Transport(t) => format!("Connection failed ({})", t.kind()),
    }
}

fn read(r: ureq::Response) -> Result<J, String> {
    let t = r.into_string().map_err(|e| e.to_string())?;
    serde_json::from_str(&t).map_err(|_| "Server response is not valid JSON".into())
}

fn strip_think(t: &str) -> String {
    match t.rfind("</think>") {
        Some(i) => t[i + 8..].trim().to_string(),
        None => t.trim().to_string(),
    }
}

/// List available models for the configured provider (or return latest presets if the provider requires a key / returns empty).
pub fn models(c: &Config) -> Result<Vec<String>, String> {
    let k = c.kind_norm();
    let (b, a) = (c.base()?, agent(10)?);
    match k {
        "gemini" => {
            if c.key.trim().is_empty() { return Err("Enter your Google Gemini API key first.".into()); }
            let r = a.get(&format!("{b}/models")).set("x-goog-api-key", c.key.trim());
            let j = read(r.call().map_err(show)?)?;
            let mut v: Vec<String> = j["models"].as_array().map(|arr| {
                arr.iter().filter_map(|m| {
                    let methods = m["supportedGenerationMethods"].as_array()?;
                    if !methods.iter().any(|x| x.as_str() == Some("generateContent")) { return None; }
                    let name = m["name"].as_str()?;
                    Some(name.strip_prefix("models/").unwrap_or(name).to_string())
                }).collect()
            }).unwrap_or_default();
            if v.is_empty() { v = preset_models(k); }
            Ok(v)
        }
        "claude" => {
            if c.key.trim().is_empty() { return Err("Enter your Anthropic Claude API key first.".into()); }
            let r = a.get(&format!("{b}/models"))
                .set("x-api-key", c.key.trim())
                .set("anthropic-version", "2023-06-01");
            match r.call() {
                Ok(resp) => {
                    let j = read(resp)?;
                    let mut v: Vec<String> = j["data"].as_array().map(|arr| {
                        arr.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect()
                    }).unwrap_or_default();
                    if v.is_empty() { v = preset_models(k); }
                    Ok(v)
                }
                Err(e) => Err(show(e)),
            }
        }
        "openai" | "grok" | "local" => {
            if matches!(k, "openai" | "grok") && c.key.trim().is_empty() {
                return Err(format!("Enter your {} API key first.", if k == "grok" { "xAI Grok" } else { "OpenAI" }));
            }
            let mut r = a.get(&format!("{b}/models"));
            if !c.key.trim().is_empty() { r = r.set("Authorization", &format!("Bearer {}", c.key.trim())); }
            let j = read(r.call().map_err(show)?)?;
            let mut v: Vec<String> = j["data"].as_array().map(|arr| {
                arr.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect()
            }).unwrap_or_default();
            if v.is_empty() { v = preset_models(k); }
            Ok(v)
        }
        _ => {
            let mut r = a.get(&format!("{b}/api/tags"));
            if !c.key.trim().is_empty() { r = r.set("Authorization", &format!("Bearer {}", c.key.trim())); }
            let j = read(r.call().map_err(show)?)?;
            Ok(j["models"].as_array().map(|arr| {
                arr.iter().filter_map(|m| m["name"].as_str().map(str::to_string)).collect()
            }).unwrap_or_default())
        }
    }
}

/// Multi-turn conversation with full message history.
pub fn chat_messages(c: &Config, system: &str, messages: &[Message], schema: Option<&J>) -> Result<String, String> {
    let model = c.model.trim();
    if model.is_empty() { return Err("Select or enter a model name first.".into()); }
    if messages.is_empty() { return Err("Message cannot be empty.".into()); }
    let k = c.kind_norm();
    let (b, a) = (c.base()?, agent(300)?);

    match k {
        "gemini" => {
            if c.key.trim().is_empty() { return Err("Enter your Google Gemini API key first.".into()); }
            let contents: Vec<J> = messages.iter().map(|m| {
                let role = if m.role == "assistant" { "model" } else { "user" };
                json!({ "role": role, "parts": [{ "text": m.content }] })
            }).collect();
            let mut q = json!({
                "systemInstruction": { "parts": [{ "text": system }] },
                "contents": contents,
                "generationConfig": { "temperature": 0.2 }
            });
            if schema.is_some() {
                q["generationConfig"]["responseMimeType"] = json!("application/json");
            }
            let r = a.post(&format!("{b}/models/{model}:generateContent"))
                .set("Content-Type", "application/json")
                .set("x-goog-api-key", c.key.trim());
            let j = read(r.send_string(&q.to_string()).map_err(show)?)?;
            let parts = j.pointer("/candidates/0/content/parts").and_then(|v| v.as_array()).ok_or("Empty response from Gemini")?;
            let text: String = parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("");
            if text.trim().is_empty() { return Err("Empty response from Gemini".into()); }
            Ok(strip_think(&text))
        }
        "claude" => {
            if c.key.trim().is_empty() { return Err("Enter your Anthropic Claude API key first.".into()); }
            let msgs: Vec<J> = messages.iter().map(|m| {
                let role = if m.role == "assistant" { "assistant" } else { "user" };
                json!({ "role": role, "content": m.content })
            }).collect();
            let q = json!({
                "model": model,
                "max_tokens": 4096,
                "system": system,
                "messages": msgs
            });
            let r = a.post(&format!("{b}/messages"))
                .set("Content-Type", "application/json")
                .set("x-api-key", c.key.trim())
                .set("anthropic-version", "2023-06-01");
            let j = read(r.send_string(&q.to_string()).map_err(show)?)?;
            let blocks = j["content"].as_array().ok_or("Empty response from Claude")?;
            let text: String = blocks.iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("");
            if text.trim().is_empty() { return Err("Empty response from Claude".into()); }
            Ok(strip_think(&text))
        }
        "openai" | "grok" | "local" => {
            if matches!(k, "openai" | "grok") && c.key.trim().is_empty() {
                return Err(format!("Enter your {} API key first.", if k == "grok" { "xAI Grok" } else { "OpenAI" }));
            }
            let mut msgs = vec![json!({ "role": "system", "content": system })];
            for m in messages {
                let role = if m.role == "assistant" { "assistant" } else { "user" };
                msgs.push(json!({ "role": role, "content": m.content }));
            }
            let mut q = json!({ "model": model, "messages": msgs });
            let is_reasoning = model.starts_with("o1") || model.starts_with("o3") || model.starts_with("o4") || model.starts_with("gpt-5");
            if !is_reasoning { q["temperature"] = json!(0.2); }
            if schema.is_some() { q["response_format"] = json!({ "type": "json_object" }); }
            let mut r = a.post(&format!("{b}/chat/completions")).set("Content-Type", "application/json");
            if !c.key.trim().is_empty() { r = r.set("Authorization", &format!("Bearer {}", c.key.trim())); }
            let j = read(r.send_string(&q.to_string()).map_err(show)?)?;
            let t = j.pointer("/choices/0/message/content").and_then(|v| v.as_str()).ok_or("Empty model response")?;
            Ok(strip_think(t))
        }
        _ => {
            let mut msgs = vec![json!({ "role": "system", "content": system })];
            for m in messages {
                let role = if m.role == "assistant" { "assistant" } else { "user" };
                msgs.push(json!({ "role": role, "content": m.content }));
            }
            let mut q = json!({ "model": model, "messages": msgs, "stream": false, "options": { "temperature": 0.2, "num_ctx": 8192 } });
            if let Some(s) = schema { q["format"] = s.clone(); }
            let mut r = a.post(&format!("{b}/api/chat")).set("Content-Type", "application/json");
            if !c.key.trim().is_empty() { r = r.set("Authorization", &format!("Bearer {}", c.key.trim())); }
            let j = read(r.send_string(&q.to_string()).map_err(show)?)?;
            let t = j.pointer("/message/content").and_then(|v| v.as_str()).ok_or("Empty model response")?;
            Ok(strip_think(t))
        }
    }
}

/// Single-turn convenience wrapper.
pub fn chat(c: &Config, system: &str, user: &str, schema: Option<&J>) -> Result<String, String> {
    chat_messages(c, system, &[Message { role: "user".into(), content: user.into() }], schema)
}
