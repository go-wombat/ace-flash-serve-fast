use crate::{Sampling, prompt};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::borrow::Cow;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Deserialize, serde::Serialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Sampler {
    #[default]
    Ab3,
    Euler,
}

/// Per-song controls for the planner, music tokens and audio renderer.
#[derive(Clone, Debug, Default, Deserialize, clap::Args)]
#[serde(default)]
#[group(id = "song_controls", multiple = true)]
pub struct Controls {
    /// Keep this lead vocal description in the plan, music and DiT prompts
    #[arg(long)]
    pub voice: Option<String>,
    /// Replace the description for DiT only, keeping voice and musical metadata
    #[arg(long)]
    pub dit_caption: Option<String>,
    /// Set the DiT noise seed independently from Qwen
    #[arg(long)]
    pub dit_seed: Option<u64>,
    /// Print the final DiT caption to stderr
    #[arg(long)]
    pub show_caption: bool,
    /// Qwen overrides, e.g. '{music: {temperature: 1.1, top_k: 120}}'
    #[arg(long, value_name = "YAML", value_parser = parse_sampling)]
    pub sampling: Option<Sampling>,
    /// Tempo in quarter notes per minute
    #[arg(long)]
    pub bpm: Option<f64>,
    /// Key, e.g. "F# minor"
    #[arg(long)]
    pub keyscale: Option<String>,
    /// Beats per bar
    #[arg(long)]
    pub timesignature: Option<u8>,
    /// Follow a saved ABC score (CLI file, YAML inline ABC)
    #[arg(long, value_name = "FILE", value_parser = read_score)]
    pub score: Option<String>,
    /// Shift the ABC vocal line in octaves, generating a score if needed
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    pub vocal_octave: i8,
    /// Denoise the complete song together (more VRAM, later first PCM)
    #[arg(long, num_args=0..=1, require_equals=true, default_missing_value="true")]
    pub whole_song: Option<bool>,
    /// DiT solver (default ab3)
    #[arg(long, value_enum)]
    pub sampler: Option<Sampler>,
}

fn parse_sampling(value: &str) -> Result<Sampling> {
    let sampling: Sampling = serde_yaml_ng::from_str(value)?;
    sampling.validate()?;
    Ok(sampling)
}

fn read_score(path: &str) -> std::io::Result<String> {
    std::fs::read_to_string(path)
}

impl Controls {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("voice", &self.voice),
            ("dit_caption", &self.dit_caption),
            ("keyscale", &self.keyscale),
        ] {
            if let Some(s) = value {
                ensure!(!s.trim().is_empty(), "{name} cannot be empty");
                ensure!(
                    !s.contains("<|") && !s.contains("</think>"),
                    "reserved token in {name}"
                );
            }
        }
        ensure!(
            self.bpm.is_none_or(|v| (0.08..=300.).contains(&v)),
            "bpm must be in 0.08..=300"
        );
        ensure!(
            self.timesignature != Some(0),
            "timesignature must be positive"
        );
        ensure!(
            (-2..=2).contains(&self.vocal_octave),
            "vocal_octave must be in -2..=2"
        );
        if let Some(score) = &self.score {
            prompt::validate_score(score)?;
        }
        self.sampling.unwrap_or_default().validate()
    }

    pub fn validate_replay(&self) -> Result<()> {
        self.validate()?;
        ensure!(
            self.voice.is_none()
                && self.score.is_none()
                && self.vocal_octave == 0
                && self.sampling.is_none()
                && self.bpm.is_none()
                && self.keyscale.is_none()
                && self.timesignature.is_none(),
            "saved tokens already fix the voice prompt, score, sampling and musical metadata"
        );
        Ok(())
    }

    pub(crate) fn with_voice<'a>(&self, caption: &'a str) -> Cow<'a, str> {
        match &self.voice {
            Some(voice) => {
                let caption = caption.trim();
                let separator = if caption.ends_with(['.', '!', '?', '。']) {
                    " "
                } else {
                    ". "
                };
                Cow::Owned(format!("{caption}{separator}{}", voice.trim()))
            }
            None => Cow::Borrowed(caption),
        }
    }
}
