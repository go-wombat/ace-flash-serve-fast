use anyhow::{Context, Result, ensure};
use serde_yaml_ng::{Mapping, Value};

const INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";

pub fn chat(caption: &str, lyrics: &str) -> String {
    let lyric = lyrics.replace("\r\n", "\n").replace('\r', "\n");
    let lyric = lyric.lines().map(str::trim).collect::<Vec<_>>().join("\n");
    let lyric = if instrumental(&lyric) {
        "[Instrumental]"
    } else {
        &lyric
    };
    let user = format!("# Caption\n{}\n\n# Lyric\n{lyric}\n", caption.trim())
        .chars()
        .take(4096)
        .collect::<String>();
    format!(
        "<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"
    )
}

fn instrumental(s: &str) -> bool {
    let mut tag = false;
    for c in s.chars() {
        match c {
            '[' => tag = true,
            ']' if tag => tag = false,
            _ if !tag && !c.is_whitespace() => return false,
            _ => (),
        }
    }
    !tag
}

pub struct Plan {
    pub music_prefix: String,
    pub prompt: String,
    pub lyric: String,
}

impl Plan {
    pub fn from_generated(
        chat: &str,
        plan: &str,
        caption: &str,
        lyrics: &str,
        seconds: u32,
        language: Option<&str>,
    ) -> Result<Self> {
        let body = plan
            .trim()
            .strip_prefix("<think>")
            .and_then(|p| p.strip_suffix("</think>"))
            .context("invalid plan markers")?;
        let meta: Mapping = serde_yaml_ng::from_str(body).context("invalid YAML music plan")?;
        let field = |key: &str| {
            meta.get(Value::String(key.to_owned()))
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                })
                .filter(|s| !matches!(s.trim(), "" | "None" | "none" | "null" | "N/A" | "-1"))
        };
        let cap = field("caption").unwrap_or_else(|| caption.to_owned());
        let bpm = field("bpm").unwrap_or_else(|| "N/A".into());
        let meter = field("timesignature")
            .unwrap_or_else(|| "N/A".into())
            .replace("time signature", "");
        let key = field("keyscale").unwrap_or_else(|| "N/A".into());
        let lang = if instrumental(lyrics) {
            "zxx".into()
        } else {
            language
                .map(str::to_owned)
                .or_else(|| field("language"))
                .unwrap_or_else(|| "und".into())
        };
        let prompt = format!(
            "# Instruction\n{INSTRUCTION}\n\n# Caption\n{cap}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {}\n- keyscale: {key}\n- duration: {seconds} seconds\n<|endoftext|>\n",
            meter.trim()
        );
        let lyric = format!(
            "# Languages\n{}\n\n# Lyric\n{lyrics}<|endoftext|>\n",
            lang.split(',').next().unwrap_or("und").trim()
        );
        let mut lines = Vec::new();
        let mut seen = false;
        for l in body.lines() {
            if l.starts_with("duration:") {
                ensure!(!seen, "duplicate plan duration");
                seen = true;
                lines.push(format!("duration: {seconds}"));
            } else {
                lines.push(l.to_owned());
            }
        }
        if !seen {
            lines.push(format!("duration: {seconds}"));
        }
        let music_prefix = format!("{chat}<think>{}\n</think>\n\n", lines.join("\n"));
        Ok(Self {
            music_prefix,
            prompt,
            lyric,
        })
    }
}
