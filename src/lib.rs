//! Local music generation with configurable weight placement.
mod audio;
mod controls;
mod lm;
mod octave;
mod prompt;
mod retake;
mod sampling;
mod solver;
mod spectrum;
mod take;
mod target;
pub mod yue2;

use anyhow::{Context, Result, ensure};
use audio::{Audio, CONTEXT, DIM, SAMPLES, WINDOW};
pub use controls::{Controls, Sampler};
pub use retake::{Replacement, Retake, Splice};
pub use sampling::{Sampling, StageSampling};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
pub use take::Take;
use tokenizers::Tokenizer;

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
    lm: Option<lm::Lm>,
    tokenizer: Option<Arc<Tokenizer>>,
    renderer: Renderer,
    max_seconds: u32,
    usable: bool,
}

enum Renderer {
    Ace(Audio),
    Yue2(yue2::Weights),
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StopReason {
    EndToken,
    MaxSeconds,
}

#[derive(Debug)]
pub struct Stats {
    pub take: Take,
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
    /// Full YuE2 acoustic pass, including its VAE, when rendering ACE tokens.
    pub yue2: Option<Duration>,
}

struct MusicInput {
    prefix: Vec<i32>,
    budget: usize,
    seed: u64,
    sampling: StageSampling,
}

impl MusicInput {
    fn sample(
        self,
        lm: &mut lm::Lm,
        ids: &mut Vec<i32>,
        mut emit: impl FnMut(&[i32], bool, &mut target::Target) -> Result<()>,
    ) -> Result<StopReason> {
        ids.reserve(self.budget);
        let stop = lm.music(
            &self.prefix,
            self.budget,
            self.seed,
            self.sampling,
            |token, target| {
                ids.push(token);
                emit(ids, ids.len() == self.budget, target)
            },
        )?;
        lm.park();
        Ok(stop)
    }
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>> {
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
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
        Self::open_inner(
            runtime,
            max_seconds,
            Some(loop_depth),
            memory,
            ram_layers,
            None,
        )
    }

    /// Open only the text encoders, DiT and audio decoder for saved takes.
    pub fn open_renderer(runtime: &Path, memory: Memory, ram_layers: Option<u8>) -> Result<Self> {
        Self::open_inner(runtime, 600, None, memory, ram_layers, None)
    }

    /// Compose with ACE and render with YuE2. Pass no depth for .ace replay
    /// without any ACE weights or tokenizer.
    pub fn open_hybrid(runtime: &Path, max_seconds: u32, loop_depth: Option<u8>) -> Result<Self> {
        ensure!(
            max_seconds <= yue2::MAX_SECONDS,
            "ACE + YuE2 supports up to 360 seconds"
        );
        Self::open_inner(
            runtime,
            max_seconds,
            loop_depth,
            Memory::Gpu,
            None,
            Some(yue2::Weights::open(runtime)?),
        )
    }

    fn open_inner(
        runtime: &Path,
        max_seconds: u32,
        loop_depth: Option<u8>,
        memory: Memory,
        ram_layers: Option<u8>,
        hybrid: Option<yue2::Weights>,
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
        let tokenizer = if hybrid.is_some() && loop_depth.is_none() {
            None
        } else {
            Some(Arc::new(
                Tokenizer::from_file(runtime.join("gguf/tokenizer.json"))
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            ))
        };
        let offload = minimal || (hybrid.is_some() && cfg!(feature = "cuda"));
        let lm = loop_depth
            .map(|depth| {
                lm::Lm::open(
                    runtime,
                    depth,
                    context,
                    offload,
                    tokenizer.clone().context("missing ACE tokenizer")?,
                )
            })
            .transpose()?;
        Ok(Self {
            lm,
            tokenizer,
            renderer: match hybrid {
                Some(weights) => Renderer::Yue2(weights),
                None => Renderer::Ace(Audio::open(&runtime.join("gguf"), layers, minimal)?),
            },
            max_seconds,
            usable: true,
        })
    }

    /// Enable the optional ACE music drafter before the first song.
    pub fn enable_dspark(&mut self, weights: &Path, mode: DSpark) -> Result<()> {
        self.lm
            .as_mut()
            .context("Qwen is not loaded")?
            .enable_dspark(weights, mode)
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
        output: impl FnMut(&[f32]) -> Result<()>,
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
        let hybrid = matches!(self.renderer, Renderer::Yue2(_));
        if hybrid {
            yue2::validate_hybrid(controls, max_seconds, song.seed)?;
        }
        let lm = self.lm.as_mut().context("Qwen is not loaded")?;
        let tokenizer = self.tokenizer.as_deref().context("missing ACE tokenizer")?;
        let abc = abc || controls.score.is_some() || controls.vocal_octave != 0;
        let start = Instant::now();
        let caption = controls.with_voice(song.prompt);
        if controls.voice.is_some() {
            prompt::check_voice_caption(&caption)?;
        }
        let chat = prompt::chat(&caption, song.lyrics, abc);
        let chat_ids = encode(tokenizer, &chat)?;
        let mut plan = None;
        let mut last_error = None;
        for i in 0..5 {
            match lm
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
        let budget = max_seconds as usize * 25;
        let mut scoring = Duration::ZERO;
        let score = if abc {
            let started = Instant::now();
            plan.prefix.push_str("\n<abc>\n");
            let score = if let Some(given) = &controls.score {
                given.trim().to_owned()
            } else {
                let input = encode(tokenizer, &plan.prefix)?;
                lm.score(&input, song.seed, budget, sampling.abc)?
            };
            let score = if controls.vocal_octave == 0 {
                score
            } else {
                octave::transpose(&score, controls.vocal_octave)?
            };
            plan.prefix.push_str(&score);
            plan.prefix.push_str("\n</abc>");
            scoring = started.elapsed();
            Some(score)
        } else {
            None
        };
        plan.prefix.push_str("\n\n");
        let source = MusicInput {
            prefix: encode(tokenizer, &plan.prefix)?,
            budget,
            seed: song.seed.wrapping_add(1),
            sampling: sampling.music,
        };
        if !hybrid {
            lm.park();
        }
        let take = Take {
            language: plan.language,
            dit_caption: plan.dit_caption,
            voice: controls.voice.clone(),
            metas: plan.metas,
            lyric: plan.lyric,
            seed: controls.dit_seed.unwrap_or(song.seed),
            steps: if hybrid { 15 } else { steps as u8 },
            yue2_steps: hybrid.then_some(steps as u8),
            sampler: controls.sampler.unwrap_or_default(),
            whole_song: controls.whole_song.unwrap_or(false),
            stop_reason: StopReason::MaxSeconds,
            mix: None,
            context: Some(retake::MusicContext {
                prefix: plan.prefix,
                sampling: sampling.music,
            }),
            splice: None,
            wav_checksum: None,
            ids: Vec::new(),
        };
        let mut stats = self.render(take, Some(source), controls, start, output)?;
        stats.score = score;
        stats.scoring = scoring;
        stats.planning = planning;
        Ok(stats)
    }

    /// Keep the sampled music fixed. Unspecified renderer settings come from the take.
    pub fn replay(
        &mut self,
        mut take: Take,
        controls: &Controls,
        steps: Option<u8>,
        output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        ensure!(self.usable, "reopen engine after an interrupted generation");
        controls.validate_replay()?;
        let hybrid = matches!(self.renderer, Renderer::Yue2(_));
        if hybrid {
            take.validate_hybrid(controls)?;
            take.yue2_steps = Some(steps.or(take.yue2_steps).unwrap_or(yue2::DEFAULT_STEPS));
        }
        if let Some(steps) = steps {
            ensure!((1..=100).contains(&steps), "solver steps must be 1..100");
            if !hybrid {
                take.steps = steps;
            }
        }
        take.seed = controls.dit_seed.unwrap_or(take.seed);
        take.sampler = controls.sampler.unwrap_or(take.sampler);
        take.whole_song = controls.whole_song.unwrap_or(take.whole_song);
        if let Some(caption) = &controls.dit_caption {
            let saved = Controls {
                voice: take.voice.clone(),
                ..Default::default()
            };
            take.dit_caption = saved.with_voice(caption.trim()).into_owned();
        }
        self.render(take, None, controls, Instant::now(), output)
    }

    fn render(
        &mut self,
        mut take: Take,
        source: Option<MusicInput>,
        controls: &Controls,
        start: Instant,
        mut output: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        let audio = match &mut self.renderer {
            Renderer::Ace(audio) => audio,
            Renderer::Yue2(weights) => {
                if controls.show_caption {
                    eprintln!("YuE2 style {}", take.dit_caption);
                }
                self.usable = false;
                let music = if let Some(input) = source {
                    let clock = Instant::now();
                    take.stop_reason = input.sample(
                        self.lm.as_mut().context("Qwen is not loaded")?,
                        &mut take.ids,
                        |_, _, _| Ok(()),
                    )?;
                    clock.elapsed()
                } else {
                    Duration::ZERO
                };
                ensure!(
                    take.frames() >= 2,
                    "model ended before it generated enough music"
                );
                let mut first = None;
                let rendered = weights.replay(&take, &mut |pcm| {
                    first.get_or_insert_with(|| start.elapsed());
                    output(pcm)
                })?;
                self.usable = true;
                return Ok(Stats {
                    frames: take.frames(),
                    stop_reason: take.stop_reason,
                    language: take.language.clone(),
                    dit_caption: take.dit_caption.clone(),
                    take,
                    score: None,
                    scoring: Duration::ZERO,
                    elapsed: start.elapsed(),
                    first_pcm: first.context("no PCM produced")?,
                    planning: Duration::ZERO,
                    conditioning: Duration::ZERO,
                    music,
                    dit: Duration::ZERO,
                    decoder: Duration::ZERO,
                    yue2: Some(rendered.elapsed),
                });
            }
        };
        let tokenizer = self.tokenizer.as_deref().context("missing ACE tokenizer")?;
        let condition_start = Instant::now();
        let prompt = prompt::dit_prompt(&take.dit_caption, &take.metas);
        let mut caption = encode(tokenizer, &prompt)?;
        ensure!(
            caption.len() <= 512 || (take.voice.is_none() && controls.dit_caption.is_none()),
            "explicit DiT prompt needs {} tokens including metadata (limit 512), shorten the caption or voice",
            caption.len()
        );
        caption.truncate(512);
        if controls.show_caption {
            eprintln!("DiT caption | {}", take.dit_caption);
        }
        let mut lyric = encode(tokenizer, &take.lyric)?;
        lyric.truncate(2048);
        audio.condition(caption, lyric)?;
        let conditioning = condition_start.elapsed();
        let mut timeline = Timeline::default();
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
            let latents = audio.denoise(
                ids,
                &timeline.reference,
                take.seed,
                take.steps.into(),
                take.sampler,
                take.whole_song,
            )?;
            dit += time.elapsed();
            let time = Instant::now();
            timeline.decode(audio, &latents, final_window, &mut emit)?;
            decoder += time.elapsed();
            Ok(())
        };
        // A window ending exactly at the budget is final. At EOS its tail
        // was still pending when the LM stopped, so replay must flush it too.
        self.usable = false;
        let music_start = Instant::now();
        let mut offset = 0;
        let generated = source.is_some();
        let mut window =
            |ids: &[i32], last: bool, target: Option<&mut target::Target>| -> Result<()> {
                if !take.whole_song && ids.len() - offset == WINDOW {
                    if let Some(target) = target {
                        target.park();
                    }
                    render(&ids[offset..], &mut timeline, last)?;
                    offset += WINDOW - CONTEXT;
                }
                Ok(())
            };
        if let Some(input) = source {
            let lm = self.lm.as_mut().context("Qwen is not loaded")?;
            take.stop_reason = input.sample(lm, &mut take.ids, |ids, last, target| {
                window(ids, last, Some(target))
            })?;
        } else if !take.whole_song {
            for end in (WINDOW..=take.ids.len()).step_by(WINDOW - CONTEXT) {
                window(
                    &take.ids[..end],
                    end == take.ids.len() && take.stop_reason == StopReason::MaxSeconds,
                    None,
                )?;
            }
        }
        let frames = take.ids.len();
        ensure!(frames >= 2, "model ended before it generated enough music");
        let rest = &take.ids[offset..];
        if rest.len() > timeline.reference.len() / DIM {
            render(rest, &mut timeline, true)?;
        } else {
            emit(&timeline.tail)?;
        }
        let music = if generated {
            music_start.elapsed().saturating_sub(dit + decoder)
        } else {
            Duration::ZERO
        };
        self.usable = true;
        Ok(Stats {
            frames,
            stop_reason: take.stop_reason,
            language: take.language.clone(),
            dit_caption: take.dit_caption.clone(),
            take,
            score: None,
            scoring: Duration::ZERO,
            elapsed: start.elapsed(),
            first_pcm: first.context("no PCM produced")?,
            planning: Duration::ZERO,
            conditioning,
            music,
            dit,
            decoder,
            yue2: None,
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
