//! Local music generation with configurable weight placement.
mod audio;
mod controls;
mod lm;
mod prompt;
mod sampling;
mod solver;
mod spectrum;
mod target;

use anyhow::{Context, Result, ensure};
use audio::{Audio, CONTEXT, DIM, SAMPLES, WINDOW};
pub use controls::{Controls, Sampler};
pub use sampling::{Sampling, StageSampling};
use std::path::Path;
use std::time::{Duration, Instant};

/// Speculative music decoding with the optional ACE drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DSpark {
    /// Unload the drafter on tracks with low acceptance.
    Auto,
    /// Keep proposing throughout the song.
    Always,
}

/// Weight placement between render stages. Computation stays on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Memory {
    #[default]
    Gpu,
    Fast,
    Balanced,
    Minimal,
}

impl Memory {
    pub fn ram_layers(self) -> u8 {
        match self {
            Self::Gpu => 0,
            Self::Fast => 8,
            Self::Balanced => 16,
            Self::Minimal => 20,
        }
    }
}

pub struct Engine {
    lm: lm::Lm,
    audio: Audio,
    max_seconds: u32,
    usable: bool,
}

pub struct Song<'a> {
    pub prompt: &'a str,
    pub lyrics: &'a str,
    /// Duration requested in the music plan and DiT conditioning.
    pub seconds: u32,
    pub seed: u64,
    pub language: Option<&'a str>,
    pub steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    EndToken,
    MaxSeconds,
}

#[derive(Debug)]
pub struct Stats {
    pub frames: usize,
    pub stop_reason: StopReason,
    pub language: String,
    /// Final text sent to the DiT prompt encoder, excluding metadata.
    pub dit_caption: String,
    /// Generated notation, without the model's wrapper tags.
    pub score: Option<String>,
    pub scoring: Duration,
    pub elapsed: Duration,
    pub first_pcm: Duration,
    pub planning: Duration,
    pub conditioning: Duration,
    pub music: Duration,
    pub dit: Duration,
    pub decoder: Duration,
}

impl Engine {
    pub fn open(runtime: &Path, max_seconds: u32, loop_depth: u8) -> Result<Self> {
        Self::open_with_memory(runtime, max_seconds, loop_depth, Memory::Gpu, None)
    }

    /// Override the preset's DiT layer count with 0..=24. Minimal also parks
    /// the Flash LM and audio decoder weights between their respective stages.
    pub fn open_with_memory(
        runtime: &Path,
        max_seconds: u32,
        loop_depth: u8,
        memory: Memory,
        ram_layers: Option<u8>,
    ) -> Result<Self> {
        let layers = ram_layers.unwrap_or_else(|| memory.ram_layers());
        let minimal = memory == Memory::Minimal;
        ensure!(layers <= 24, "ram_layers must be in 0..=24");
        ensure!(
            cfg!(feature = "cuda") || (layers == 0 && !minimal),
            "RAM offload requires the CUDA build"
        );
        ensure!(
            (1..=600).contains(&max_seconds),
            "maximum duration must be 1..600 seconds"
        );
        // Leave space for Unicode prompts and the model's planning tokens.
        let context = (25 * max_seconds as usize + 8192)
            .next_multiple_of(256)
            .min(24576);
        let lm = lm::Lm::open(runtime, loop_depth, context, minimal)?;
        Ok(Self {
            lm,
            audio: Audio::open(&runtime.join("gguf"), layers, minimal)?,
            max_seconds,
            usable: true,
        })
    }

    /// Enable the optional ACE music drafter before the first song.
    pub fn enable_dspark(&mut self, weights: &Path, mode: DSpark) -> Result<()> {
        self.lm.enable_dspark(weights, mode)
    }

    /// The callback receives committed, interleaved stereo PCM at 48 kHz, in order.
    pub fn generate(
        &mut self,
        song: Song<'_>,
        output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        let limit = song.seconds;
        self.generate_with_limit(song, limit, output)
    }

    /// Keep the requested song length in the plan while allowing the model to
    /// finish on its own up to `max_seconds`. Open the engine for that limit.
    pub fn generate_with_limit(
        &mut self,
        song: Song<'_>,
        max_seconds: u32,
        output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        self.generate_with_options(song, max_seconds, false, output)
    }

    /// Generate an optional ABC melody and harmony before sampling music.
    pub fn generate_with_options(
        &mut self,
        song: Song<'_>,
        max_seconds: u32,
        abc: bool,
        output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        self.generate_controlled(song, max_seconds, abc, &Controls::default(), output)
    }

    /// Controls are scoped to one request, including in a warm batch.
    pub fn generate_controlled(
        &mut self,
        song: Song<'_>,
        max_seconds: u32,
        abc: bool,
        controls: &Controls,
        mut output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        ensure!(self.usable, "reopen engine after an interrupted generation");
        ensure!(!song.prompt.trim().is_empty(), "empty music prompt");
        ensure!(
            (1..=self.max_seconds).contains(&max_seconds)
                && (1..=max_seconds).contains(&song.seconds),
            "invalid duration for this engine"
        );
        controls.validate()?;
        let steps = song.steps;
        ensure!((1..=100).contains(&steps), "solver steps must be 1..100");
        let sampling = controls.sampling.unwrap_or_default();
        let abc = abc || controls.score.is_some();
        let start = Instant::now();
        let caption = controls.with_voice(song.prompt);
        if controls.voice.is_some() {
            prompt::check_voice_caption(&caption)?;
        }
        let chat = prompt::chat(&caption, song.lyrics, abc);
        let chat_ids = self.lm.encode(&chat)?;
        let mut plan = None;
        let mut last_error = None;
        for i in 0..5 {
            match self
                .lm
                .plan(
                    &chat_ids,
                    song.seed.wrapping_add(i * 1_000_003),
                    sampling.plan,
                )
                .and_then(|p| {
                    prompt::Plan::from_generated(
                        &chat,
                        &p,
                        &caption,
                        song.lyrics,
                        song.seconds,
                        song.language,
                        controls,
                    )
                }) {
                Ok(p) => {
                    plan = Some(p);
                    break;
                }
                Err(e) => last_error = Some(e),
            }
        }
        let mut plan = plan
            .ok_or_else(|| last_error.unwrap())
            .context("music planning failed")?;
        let planning = start.elapsed();
        let mut caption = self.lm.encode(&plan.prompt)?;
        ensure!(
            caption.len() <= 512 || (controls.voice.is_none() && controls.dit_caption.is_none()),
            "explicit DiT prompt needs {} tokens including metadata (limit 512), shorten the caption or voice",
            caption.len()
        );
        caption.truncate(512);
        if controls.show_caption {
            eprintln!("DiT caption | {}", plan.dit_caption);
        }
        let budget = max_seconds as usize * 25;
        let mut scoring = Duration::ZERO;
        let score = if abc {
            let started = Instant::now();
            plan.prefix.push_str("\n<abc>\n");
            let score = if let Some(given) = &controls.score {
                given.trim().to_owned()
            } else {
                let input = self.lm.encode(&plan.prefix)?;
                self.lm.score(&input, song.seed, budget, sampling.abc)?
            };
            plan.prefix.push_str(&score);
            plan.prefix.push_str("\n</abc>");
            scoring = started.elapsed();
            Some(score)
        } else {
            None
        };
        plan.prefix.push_str("\n\n");
        let condition_start = Instant::now();
        let prefix = self.lm.encode(&plan.prefix)?;
        let mut lyric = self.lm.encode(&plan.lyric)?;
        lyric.truncate(2048);
        self.lm.park();
        self.audio.condition(caption, lyric)?;
        let conditioning = condition_start.elapsed();
        let mut timeline = Timeline::default();
        let mut ids = Vec::with_capacity(WINDOW);
        let mut first = None;
        let mut dit = Duration::ZERO;
        let mut decoder = Duration::ZERO;
        let mut emit = |pcm: &[f32]| {
            if !pcm.is_empty() {
                first.get_or_insert_with(|| start.elapsed());
                output(pcm)?;
            }
            Ok(())
        };
        let mut render = |ids: &[i32], timeline: &mut Timeline, final_window: bool| -> Result<()> {
            let time = Instant::now();
            let latents = self.audio.denoise(
                ids,
                &timeline.reference,
                controls.dit_seed.unwrap_or(song.seed),
                steps,
                controls.sampler.unwrap_or_default(),
            )?;
            dit += time.elapsed();
            let time = Instant::now();
            timeline.decode(&mut self.audio, &latents, final_window, &mut emit)?;
            decoder += time.elapsed();
            Ok(())
        };
        let mut frames = 0;
        // An interrupted generation may leave the recurrent state ahead of the published audio.
        self.usable = false;
        let music_start = Instant::now();
        let stop_reason = self.lm.music(
            &prefix,
            budget,
            song.seed.wrapping_add(1),
            sampling.music,
            |token, target| {
                ids.push(token);
                frames += 1;
                if ids.len() == WINDOW {
                    target.park();
                    render(&ids, &mut timeline, frames == budget)?;
                    ids.drain(..WINDOW - CONTEXT);
                }
                Ok(())
            },
        )?;
        ensure!(frames >= 2, "model ended before it generated enough music");
        if ids.len() > timeline.reference.len() / DIM {
            self.lm.park();
            render(&ids, &mut timeline, true)?;
        } else {
            emit(&timeline.tail)?;
        }
        let music = music_start.elapsed().saturating_sub(dit + decoder);
        self.usable = true;
        Ok(Stats {
            frames,
            stop_reason,
            language: plan.language,
            dit_caption: plan.dit_caption,
            score,
            scoring,
            elapsed: start.elapsed(),
            first_pcm: first.context("no PCM produced")?,
            planning,
            conditioning,
            music,
            dit,
            decoder,
        })
    }
}

#[derive(Default)]
struct Timeline {
    decoder_overlap: audio::DecoderOverlap,
    reference: Vec<f32>,
    tail: Vec<f32>,
}

impl Timeline {
    fn decode(
        &mut self,
        audio: &mut Audio,
        latent: &[f32],
        final_window: bool,
        emit: &mut impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let frames = latent.len() / DIM;
        let stable = if final_window {
            frames
        } else {
            frames - CONTEXT
        } * SAMPLES
            * 2;
        let previous = std::mem::take(&mut self.tail);
        let mut position = 0;
        let mut blended = Vec::new();
        audio.decode(latent, &mut self.decoder_overlap, final_window, |piece| {
            let count = previous.len().saturating_sub(position).min(piece.len());
            let pcm = if count > 0 {
                blended.clear();
                blended.extend_from_slice(piece);
                let last_pair = (previous.len() / 2 - 1).max(1) as f32;
                for (i, s) in blended[..count].iter_mut().enumerate() {
                    let j = position + i;
                    let w = (j / 2) as f32 / last_pair;
                    *s = previous[j] * (1. - w) + *s * w;
                }
                blended.as_slice()
            } else {
                piece
            };
            let ready = stable.saturating_sub(position).min(pcm.len());
            emit(&pcm[..ready])?;
            self.tail.extend_from_slice(&pcm[ready..]);
            position += pcm.len();
            Ok(())
        })?;
        ensure!(
            position == frames * SAMPLES * 2,
            "decoder produced wrong number of samples"
        );
        self.reference.clear();
        // Keep overlap even for a full final window so the caller recognizes it as rendered.
        self.reference
            .extend_from_slice(&latent[frames.saturating_sub(CONTEXT) * DIM..]);
        Ok(())
    }
}
