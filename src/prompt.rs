use crate::Controls;
use anyhow::{Context, Result, ensure};
use serde_yaml_ng::{Mapping, Value};

const INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";
const CAPTION_HEADER: &str = "# Caption\n";
const USER_LIMIT: usize = 4096;

pub fn dit_prompt(caption: &str, metas: &str) -> String {
    format!("# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n{metas}")
}

pub fn check_voice_caption(caption: &str) -> Result<()> {
    ensure!(
        CAPTION_HEADER.len() + caption.chars().count() <= USER_LIMIT,
        "prompt and voice exceed the ACE planner limit, shorten the description"
    );
    Ok(())
}

pub fn chat(caption: &str, lyrics: &str, abc: bool) -> String {
    let lyric = lyrics.replace("\r\n", "\n").replace('\r', "\n");
    let lyric = lyric.lines().map(str::trim).collect::<Vec<_>>().join("\n");
    let lyric = if instrumental(&lyric) {
        "[Instrumental]"
    } else {
        &lyric
    };
    let user = format!("{CAPTION_HEADER}{}\n\n# Lyric\n{lyric}\n", caption.trim())
        .chars()
        .take(USER_LIMIT)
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
    pub metas: String,
    pub lyric: String,
    pub language: String,
    pub dit_caption: String,
}

impl Plan {
    pub fn from_generated(
        chat: &str,
        plan: &str,
        caption: &str,
        lyrics: &str,
        seconds: u32,
        language: Option<&str>,
        controls: &Controls,
    ) -> Result<Self> {
        let body = plan
            .trim()
            .strip_prefix("<think>")
            .and_then(|p| p.strip_suffix("</think>"))
            .context("invalid plan markers")?;
        let mut meta: Mapping = serde_yaml_ng::from_str(body).context("invalid YAML music plan")?;
        // A voice request pins the user's description in the music prefix as well
        // as the planner input. A rewritten caption can contradict the singer.
        if controls.voice.is_some() {
            meta.insert("caption".into(), caption.into());
        }
        if let Some(score) = &controls.score {
            score_metas(&mut meta, score);
        }
        if let Some(bpm) = controls.bpm {
            meta.insert("bpm".into(), tempo(bpm));
        }
        if let Some(key) = &controls.keyscale {
            meta.insert("keyscale".into(), key.trim().into());
        }
        if let Some(beats) = controls.timesignature {
            meta.insert("timesignature".into(), beats.into());
        }
        let field = |key: &str| {
            meta.get(Value::String(key.to_owned()))
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                })
                .filter(|s| !matches!(s.trim(), "" | "None" | "none" | "null" | "N/A" | "-1"))
        };
        // A direct DiT override must never affect the Qwen prefix or ABC score.
        let cap = match &controls.dit_caption {
            Some(direct) => controls.with_voice(direct.trim()).into_owned(),
            None => field("caption").unwrap_or_else(|| caption.to_owned()),
        };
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
        let metas = format!(
            "- bpm: {bpm}\n- timesignature: {}\n- keyscale: {key}\n- duration: {seconds} seconds\n<|endoftext|>\n",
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
            metas,
            lyric,
            language: lang,
            dit_caption: cap,
        })
    }
}

fn tempo(bpm: f64) -> Value {
    if bpm.fract() == 0. {
        (bpm as u32).into()
    } else {
        bpm.into()
    }
}

// Match the key, metre and quarter-note tempo used by ACE's score conditioning.
fn score_metas(meta: &mut Mapping, score: &str) {
    for line in score.lines() {
        let Some((tag, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match tag {
            "K" => {
                let Some(root @ 'A'..='G') = value.chars().next() else {
                    continue;
                };
                let (accidental, suffix) = match &value[1..] {
                    s if s.starts_with('b') => ("♭", &s[1..]),
                    s if s.starts_with('#') => ("#", &s[1..]),
                    s => ("", s),
                };
                let mode = match suffix.trim() {
                    "m" | "min" | "minor" => "minor",
                    "" | "maj" | "major" => "major",
                    _ => continue,
                };
                meta.insert(
                    "keyscale".into(),
                    format!("{root}{accidental} {mode}").into(),
                );
            }
            "M" => {
                if let Some((beats, _)) = value.split_once('/')
                    && let Ok(n @ 1..) = beats.parse::<u8>()
                {
                    meta.insert("timesignature".into(), n.into());
                }
            }
            "Q" => {
                if let Some((unit, rate)) = value.split_once('=')
                    && let Some((num, den)) = unit.trim().split_once('/')
                    && let (Ok(n), Ok(d), Ok(r)) = (
                        num.parse::<f64>(),
                        den.parse::<f64>(),
                        rate.trim().parse::<f64>(),
                    )
                {
                    let bpm = (40. * r * n / d).round() / 10.;
                    if (0.08..=300.).contains(&bpm) {
                        meta.insert("bpm".into(), tempo(bpm));
                    }
                }
            }
            _ => (),
        }
    }
}

pub fn validate_score(text: &str) -> Result<()> {
    ensure!(
        !["<abc>", "</abc>", "<|", "</think>"]
            .iter()
            .any(|tag| text.contains(tag)),
        "provide plain ABC without wrapper tokens"
    );
    let score = text.trim();
    let end = last_bar(score)?;
    ensure!(
        score[end..].trim().is_empty(),
        "ABC must end at a complete bar"
    );
    Ok(())
}

/// Keep complete measures if the text sampler runs out of score tokens.
/// A comment, chord label or header can contain a literal bar.
pub fn finish_score(text: &str) -> Result<String> {
    let (music, closed) = text
        .split_once("</abc>")
        .map_or((text, false), |(s, _)| (s, true));
    let end = last_bar(music)?;
    let score = if closed {
        music
    } else {
        eprintln!("ABC limit reached, keeping complete measures");
        &music[..end]
    };
    Ok(score.trim_end().to_owned())
}

fn last_bar(music: &str) -> Result<usize> {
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
    boundary.context("ABC needs a K: header and at least one complete measure")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_survives_rewriting_and_a_direct_caption_is_dit_only() -> Result<()> {
        let body = "<think>\nbpm: 120\ncaption: |\n  rock with a male tenor\nduration: 12\nlanguage: en\n</think>";
        let mut settings = Controls {
            voice: Some("Lead: deep alto, warm and husky.".into()),
            ..Default::default()
        };
        let make = |c: &Controls| {
            let caption = c.with_voice("Soul.");
            let chat = chat(&caption, "Sing!", true);
            Plan::from_generated(&chat, body, &caption, "Sing!", 12, None, c)
        };
        let pinned = make(&settings)?;
        assert_eq!(pinned.dit_caption, "Soul. Lead: deep alto, warm and husky.");
        assert!(!pinned.prefix.contains("tenor"));
        let fields = pinned
            .prefix
            .split_once("<think>")
            .unwrap()
            .1
            .trim_end_matches("</think>");
        let parsed: Mapping = serde_yaml_ng::from_str(fields)?;
        assert_eq!(
            parsed["caption"].as_str(),
            Some(pinned.dit_caption.as_str())
        );
        settings.dit_caption = Some("Piano trio".into());
        let direct = make(&settings)?;
        assert_eq!(direct.prefix, pinned.prefix);
        assert_eq!(direct.lyric, pinned.lyric);
        assert_eq!(
            direct.dit_caption,
            "Piano trio. Lead: deep alto, warm and husky."
        );
        assert!(direct.metas.contains("- bpm: 120"));
        settings.voice = None;
        let only_dit = make(&settings)?;
        assert_eq!(only_dit.prefix, make(&Controls::default())?.prefix);
        assert_eq!(only_dit.dit_caption, "Piano trio");
        Ok(())
    }

    #[test]
    fn score_headers_override_the_plan_and_explicit_values_win() -> Result<()> {
        let controls = Controls {
            score: Some("X:1\nM:6/8\nQ:3/8=80\nK:Bbm\nCDEF |]".into()),
            timesignature: Some(3),
            ..Default::default()
        };
        controls.validate()?;
        let fields = "<think>\nbpm: 90\ncaption: pop\ntimesignature: 4\n</think>";
        let plan = Plan::from_generated("", fields, "pop", "Sing!", 30, None, &controls)?;
        for expected in ["bpm: 120", "timesignature: 3", "keyscale: B♭ minor"] {
            assert!(plan.prefix.contains(expected));
            assert!(plan.metas.contains(expected));
        }
        assert!(validate_score("K:C\nCDEF | GAB").is_err());
        assert!(validate_score("K:C\nCDEF |</abc>").is_err());
        Ok(())
    }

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
            &Controls::default(),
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
            let plan = Plan::from_generated(
                "",
                &body,
                "rock",
                lyrics,
                30,
                override_code,
                &Controls::default(),
            )?;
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
