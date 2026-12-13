use anyhow::{Context, Result, ensure};
use serde_yaml_ng::{Mapping, Value};

const INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";

pub fn chat(caption: &str, lyrics: &str, abc: bool) -> String {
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
        "<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {abc}<|im_end|>\n<|im_start|>assistant\n"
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
    pub prefix: String,
    pub prompt: String,
    pub lyric: String,
    pub language: String,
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
        let mut meta: Mapping = serde_yaml_ng::from_str(body).context("invalid YAML music plan")?;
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
        let planned = field("language");
        let lang = if instrumental(lyrics) {
            "zxx".into()
        } else {
            language
                .filter(|s| !s.trim().is_empty())
                .or(planned.as_deref())
                .and_then(|s| s.split(',').next())
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .filter(|s| !matches!(s.as_str(), "" | "unknown" | "zxx"))
                .unwrap_or_else(|| "und".into())
        };
        ensure!(
            lang.bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
            "expected a vocal language code"
        );
        let prompt = format!(
            "# Instruction\n{INSTRUCTION}\n\n# Caption\n{cap}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {}\n- keyscale: {key}\n- duration: {seconds} seconds\n<|endoftext|>\n",
            meter.trim()
        );
        let lyric = format!("# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|>\n");
        let mut lines = Vec::new();
        let mut duration_seen = false;
        let mut language_seen = false;
        for l in body.lines() {
            if l.starts_with("duration:") {
                ensure!(!duration_seen, "duplicate plan duration");
                duration_seen = true;
                lines.push(format!("duration: {seconds}"));
            } else if l.starts_with("language:") {
                ensure!(!language_seen, "duplicate plan language");
                language_seen = true;
                lines.push(format!("language: {lang}"));
            } else {
                lines.push(l.to_owned());
            }
        }
        if !duration_seen {
            lines.push(format!("duration: {seconds}"));
        }
        if !language_seen {
            let at = lines
                .iter()
                .position(|l| l.starts_with("timesignature:"))
                .unwrap_or(lines.len());
            lines.insert(at, format!("language: {lang}"));
        }
        // Keep the model's formatting in the common case. A quoted key, a flow
        // mapping or a block scalar may prevent a safe line-by-line replacement.
        meta.insert("duration".into(), seconds.into());
        meta.insert("language".into(), lang.as_str().into());
        let mut fields = lines.join("\n");
        if serde_yaml_ng::from_str::<Mapping>(&fields).ok().as_ref() != Some(&meta) {
            fields = format!("\n{}", serde_yaml_ng::to_string(&meta)?.trim_end());
        }
        let prefix = format!("{chat}<think>{fields}\n</think>");
        Ok(Self {
            prefix,
            prompt,
            lyric,
            language: lang,
        })
    }
}

/// Keep complete measures if the text sampler runs out of score tokens.
/// A comment, chord label or header can contain a literal bar.
pub fn finish_score(text: &str) -> Result<String> {
    let (music, closed) = text
        .split_once("</abc>")
        .map_or((text, false), |(s, _)| (s, true));
    let mut key = false;
    let mut note = false;
    let mut boundary = None;
    let mut offset = 0;
    for line in music.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        if line.starts_with("K:") {
            key = true;
        }
        if !key
            || matches!(
                line.trim_start().as_bytes(),
                [b'a'..=b'z' | b'A'..=b'Z', b':', ..]
            )
        {
            continue;
        }
        let mut quoted = false;
        for (i, c) in line.bytes().enumerate() {
            match c {
                b'"' => quoted = !quoted,
                _ if quoted => (),
                b'%' => break,
                b'a'..=b'g' | b'A'..=b'G' | b'z' | b'Z' => note = true,
                b'|' if note => {
                    let extra = matches!(line.as_bytes().get(i + 1), Some(b']' | b':'));
                    boundary = Some(start + i + 1 + usize::from(extra));
                }
                _ => (),
            }
        }
    }
    let end = boundary.context("ABC stage produced no complete measure")?;
    let score = if closed {
        music
    } else {
        eprintln!("ABC limit reached, keeping complete measures");
        &music[..end]
    };
    Ok(score.trim_end().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocal_language_reaches_both_stages_and_keeps_the_lyrics() -> Result<()> {
        let lyrics = "[Verse]\nSing, sing!";
        let chat = chat("rock", lyrics, true);
        assert!(chat.contains("use_abc: true<|im_end|>"));
        let plan = Plan::from_generated(
            &chat,
            "<think>\ncaption: rock\nduration: 12\nlanguage: en\n</think>",
            "rock",
            lyrics,
            180,
            Some(" UK "),
        )?;
        assert_eq!(
            plan.prefix,
            format!("{chat}<think>\ncaption: rock\nduration: 180\nlanguage: uk\n</think>")
        );
        assert_eq!(
            plan.lyric,
            format!("# Languages\nuk\n\n# Lyric\n{lyrics}<|endoftext|>\n")
        );
        Ok(())
    }

    #[test]
    fn missing_inferred_and_instrumental_languages() -> Result<()> {
        assert!(chat("rock", "", false).contains("use_abc: false<|im_end|>"));
        for (fields, lyrics, override_code, want) in [
            ("timesignature: 4", "Sing!", Some("uk"), "uk"),
            (
                "{\"language\": en, duration: 12}",
                "Sing!",
                Some("uk"),
                "uk",
            ),
            ("language: es,en", "Sing!", None, "es"),
            ("language: en", "[Instrumental]", Some("uk"), "zxx"),
            ("bpm: 120", "Sing!", None, "und"),
        ] {
            let body = format!("<think>\n{fields}\n</think>");
            let plan = Plan::from_generated("", &body, "rock", lyrics, 30, override_code)?;
            assert_eq!(plan.language, want);
            assert!(plan.prefix.contains(&format!("\nlanguage: {want}\n")));
            assert_eq!(plan.prefix.matches("language:").count(), 1);
            assert!(plan.lyric.starts_with(&format!("# Languages\n{want}\n")));
        }
        Ok(())
    }

    #[test]
    fn score_stops_at_marker_or_last_real_bar() -> Result<()> {
        let score = "X:1\nK:C\n\"C\" CDEF | GABc |]";
        assert_eq!(finish_score(&format!("{score}\n</abc>\nextra"))?, score);
        assert_eq!(
            finish_score(&format!("{score} \"G|7\" C % |\nw: test |\nD"))?,
            score
        );
        assert!(finish_score("K:C\n% G |\n\"C|\" CDE").is_err());
        assert!(finish_score("X:1\nCDEF |").is_err());
        Ok(())
    }
}
