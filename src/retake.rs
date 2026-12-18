//! Fixed-length edits. Qwen continues from the left, while DiT receives the
//! original right context too. Splicing happens after WAV mastering.
use crate::{Engine, Sampling, StageSampling, Take, audio::SAMPLES, encode, prompt};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MusicContext {
    pub prefix: String,
    pub sampling: StageSampling,
}

impl MusicContext {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.prefix.is_empty(), "missing music prefix");
        Sampling {
            music: self.sampling,
            ..Default::default()
        }
        .validate()
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replacement {
    pub from: String,
    pub to: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retake {
    pub start: f64,
    pub end: f64,
    pub seed: u64,
    pub replace: Option<Replacement>,
    /// Optional original ABC for legacy files that predate stored LM prefixes.
    pub score: Option<String>,
    pub sampling: Option<StageSampling>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Splice {
    /// Half-open range of stereo sample frames at 48 kHz.
    pub start: usize,
    pub end: usize,
    pub source_checksum: u64,
}

impl Splice {
    pub(crate) fn validate(&self, frames: usize) -> Result<()> {
        ensure!(
            self.end <= frames * SAMPLES && self.end.saturating_sub(self.start) >= 2 * SAMPLES,
            "retake must fit the song and cover at least 80 ms"
        );
        Ok(())
    }
    pub fn tokens(&self) -> Range<usize> {
        self.start / SAMPLES..self.end.div_ceil(SAMPLES)
    }
}

impl Retake {
    pub fn selection(&self, frames: usize, source_checksum: u64) -> Result<Splice> {
        ensure!(
            self.start >= 0. && self.start < self.end && self.end <= 600.,
            "expected 0 <= start < end <= 600 seconds"
        );
        let edit = Splice {
            start: (self.start * 48000.).round() as usize,
            end: (self.end * 48000.).round() as usize,
            source_checksum,
        };
        edit.validate(frames)?;
        if let Some(score) = &self.score {
            prompt::validate_score(score)?;
        }
        if let Some(sampling) = self.sampling {
            Sampling {
                music: sampling,
                ..Default::default()
            }
            .validate()?;
        }
        if let Some(r) = &self.replace {
            ensure!(
                r.from != r.to
                    && [&r.from, &r.to].iter().all(|s| !s.trim().is_empty()
                        && !s.contains(['\n', '\r'])
                        && !s.contains("<|")
                        && !s.contains("</think>")),
                "provide two different single-line lyric fragments"
            );
        }
        Ok(edit)
    }
}

// Older .ace files only have DiT conditioning. Rebuild a minimal plan from
// those fields. Preserve the exact prompt and score for all newer takes.
fn legacy_context(take: &Take, score: Option<&str>) -> Result<MusicContext> {
    let lyric = take
        .lyric
        .split_once("\n\n# Lyric\n")
        .and_then(|(_, s)| s.strip_suffix("<|endoftext|>\n"))
        .context("invalid saved lyrics")?;
    let chat = prompt::chat(&take.dit_caption, lyric, score.is_some());
    let mut fields = serde_yaml_ng::Mapping::new();
    for line in take.metas.lines() {
        if let Some((key, value)) = line.strip_prefix("- ").and_then(|s| s.split_once(": ")) {
            let value = value.strip_suffix(" seconds").unwrap_or(value);
            let field = match key {
                "bpm" | "timesignature" | "duration" => value
                    .parse::<u32>()
                    .map(Into::into)
                    .unwrap_or_else(|_| value.into()),
                "keyscale" => value.into(),
                _ => continue,
            };
            fields.insert(key.into(), field);
        }
    }
    fields.insert("caption".into(), take.dit_caption.clone().into());
    fields.insert("language".into(), take.language.clone().into());
    let mut prefix = format!(
        "{chat}<think>\n{}</think>",
        serde_yaml_ng::to_string(&fields)?
    );
    if let Some(abc) = score {
        prefix.push_str("\n<abc>\n");
        prefix.push_str(abc.trim());
        prefix.push_str("\n</abc>");
    }
    prefix.push_str("\n\n");
    Ok(MusicContext {
        prefix,
        sampling: StageSampling::default(),
    })
}

fn replace_line(text: &str, end: &str, change: &Replacement) -> Result<String> {
    let (start, body) = text
        .split_once("\n\n# Lyric\n")
        .context("missing lyric section")?;
    let (lyric, tail) = body.split_once(end).context("invalid lyric boundary")?;
    ensure!(
        lyric.matches(&change.from).count() == 1,
        "replace.from must occur exactly once in the saved lyrics"
    );
    let new = lyric.replacen(&change.from, &change.to, 1);
    Ok(format!("{start}\n\n# Lyric\n{new}{end}{tail}"))
}

impl Engine {
    /// Resample only the selected tokens. Render the result with replay(),
    /// then apply its splice to the source WAV after export.
    pub fn retake(
        &mut self,
        take: &mut Take,
        request: &Retake,
        source_checksum: u64,
    ) -> Result<Duration> {
        ensure!(self.usable, "reopen engine after an interrupted generation");
        ensure!(
            matches!(self.renderer, crate::Renderer::Ace(_)),
            "retake requires the ACE renderer"
        );
        let tokenizer = self.tokenizer.as_deref().context("missing ACE tokenizer")?;
        let edit = request.selection(take.frames(), source_checksum)?;
        ensure!(
            take.wav_checksum.is_none_or(|v| v == source_checksum),
            "source WAV does not match the saved take"
        );
        let started = Instant::now();
        let mut context = match &take.context {
            Some(c) => {
                ensure!(
                    request.score.is_none(),
                    "this take already contains its score and plan"
                );
                c.clone()
            }
            None => {
                eprintln!("Legacy take | reconstructing music prompt from DiT settings");
                legacy_context(take, request.score.as_deref())?
            }
        };
        let mut lyric = take.lyric.clone();
        if let Some(r) = &request.replace {
            context.prefix = replace_line(&context.prefix, "\n\n# Reference\n", r)?;
            lyric = replace_line(&lyric, "<|endoftext|>", r)?;
            ensure!(
                encode(tokenizer, &lyric)?.len() <= 2048,
                "updated lyrics exceed the DiT limit"
            );
        }
        if let Some(s) = request.sampling {
            let saved = context.sampling;
            context.sampling = StageSampling {
                temperature: s.temperature.or(saved.temperature),
                top_k: s.top_k.or(saved.top_k),
                top_p: s.top_p.or(saved.top_p),
                penalty: s.penalty.or(saved.penalty),
                window: s.window.or(saved.window),
            };
        }
        let span = edit.tokens();
        let prefix = encode(tokenizer, &context.prefix)?;
        let lm = self.lm.as_mut().context("Qwen is not loaded")?;
        self.usable = false;
        let codes = lm.retake(
            prefix,
            &take.ids[..span.start],
            span.len(),
            request.seed,
            context.sampling,
        )?;
        lm.park();
        self.usable = true;
        take.ids[span].copy_from_slice(&codes);
        take.lyric = lyric;
        take.context = Some(context);
        take.splice = Some(edit);
        take.wav_checksum = None;
        Ok(started.elapsed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_audio_bounds_use_covering_token_range() -> Result<()> {
        let mut r: Retake = serde_yaml_ng::from_str("{start: 4.42, end: 8.98, seed: 7}")?;
        let edit = r.selection(921, 0)?;
        assert_eq!((edit.start, edit.end), (212160, 431040));
        assert_eq!(edit.tokens(), 110..225);
        assert!(r.selection(224, 0).is_err());
        for v in [4.42, 4.49, f64::NAN, f64::INFINITY] {
            r.end = v;
            assert!(r.selection(921, 0).is_err());
        }
        Ok(())
    }
    #[test]
    fn word_edits_stay_in_the_lyric_field() -> Result<()> {
        let r = Replacement {
            from: "rain".into(),
            to: "snow".into(),
        };
        let end = "\n\n# Reference\n";
        let chat = prompt::chat("rain", "cold rain", true);
        assert_eq!(
            replace_line(&chat, end, &r)?,
            prompt::chat("rain", "cold snow", true)
        );
        assert!(replace_line(&prompt::chat("rain", "rain rain", false), end, &r).is_err());
        assert!(
            replace_line(
                &chat,
                end,
                &Replacement {
                    from: "none".into(),
                    to: "other".into()
                }
            )
            .is_err()
        );
        Ok(())
    }
}
