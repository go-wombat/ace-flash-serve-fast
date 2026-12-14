use ace_flash::{Controls, DSpark, Engine, Memory, Sampler, Song, StopReason, Take};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use hound::WavWriter;
use serde::Deserialize;
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

mod deshimmer;
mod export;
mod lyrics;

const DEFAULT_DESHIMMER: u8 = 100;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn ace_cuda_blocking_wait();
}

#[derive(Parser)]
#[command(
    version,
    about = "Generate 48 kHz stereo music locally with ACE Music V1 Flash"
)]
struct Args {
    /// Description of the music
    #[arg(required_unless_present_any = ["batch", "export_wav", "check_lyrics", "load_tokens"], conflicts_with_all = ["batch", "export_wav"])]
    prompt: Option<String>,
    /// YAML list of songs or a mapping with memory settings and jobs
    #[arg(long, conflicts_with = "song_controls")]
    batch: Option<PathBuf>,
    #[arg(short, long, default_value = "song.wav")]
    output: PathBuf,
    /// Save music tokens and render settings to a .ace file
    #[arg(long, conflicts_with_all=["batch","export_wav","check_lyrics"])]
    save_tokens: Option<PathBuf>,
    /// Render a .ace file without loading the music LM
    #[arg(long, conflicts_with_all=["prompt","batch","export_wav","check_lyrics","lyrics_file","language","abc","seconds","max_seconds","seed","depth"])]
    load_tokens: Option<PathBuf>,
    /// Keep the decoder's original 32-bit float WAV instead of the ACE 24-bit export
    #[arg(long, conflicts_with = "pcm_stdout")]
    raw: bool,
    /// Deshimmer mix for 24-bit WAV export (default 100%, 0 disables repair)
    #[arg(long, num_args=0..=1, require_equals=true, default_missing_value="100",
          value_parser=clap::value_parser!(u8).range(0..=100), conflicts_with_all=["raw","pcm_stdout"])]
    deshimmer: Option<u8>,
    /// Export a saved raw 48 kHz stereo float WAV without loading the models
    #[arg(long, conflicts_with_all = ["batch", "pcm_stdout", "raw", "lyrics_file", "song_controls"])]
    export_wav: Option<PathBuf>,
    /// Optional UTF-8 lyrics
    #[arg(long)]
    lyrics_file: Option<PathBuf>,
    /// Preview prepared lyrics and estimated Ukrainian syllable counts without loading models
    #[arg(long, conflicts_with_all = ["export_wav", "pcm_stdout"])]
    check_lyrics: bool,
    /// Vocal language for both the music plan and DiT (e.g. uk)
    #[arg(long)]
    language: Option<String>,
    /// Compose melody and chords before audio. Save the score next to the WAV
    #[arg(long, conflicts_with = "export_wav")]
    abc: bool,
    /// Target length in the song plan
    #[arg(long,default_value_t=30,value_parser=clap::value_parser!(u32).range(1..=600))]
    seconds: u32,
    /// Hard stop in seconds. Set above --seconds to allow a natural ending
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..=600))]
    max_seconds: Option<u32>,
    /// Use -1 to draw a fresh seed for each song
    #[arg(long, default_value = "42", allow_negative_numbers = true, value_parser = parse_seed)]
    seed: Seed,
    #[command(flatten)]
    controls: Controls,
    /// Number of recurrent LM passes per token
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u8).range(1..=3))]
    depth: u8,
    /// Solver intervals (default 15 for AB3, 16 for Euler)
    #[arg(long, value_parser=clap::value_parser!(u8).range(1..=100))]
    steps: Option<u8>,
    /// Verify speculative music tokens from gguf/dspark.gguf
    #[arg(long, value_enum, env = "ACE_DSPARK", num_args=0..=1, require_equals=true, default_missing_value="auto")]
    dspark: Option<DSpark>,
    /// Weight placement across GPU and host RAM
    #[arg(long, value_enum, env = "ACE_MEMORY", default_value = "gpu")]
    memory: Memory,
    /// Override the number of DiT layers stored in host RAM between windows
    #[arg(long, env = "ACE_RAM_LAYERS", value_parser=clap::value_parser!(u8).range(0..=24))]
    ram_layers: Option<u8>,
    /// Stream interleaved stereo f32le to stdout instead of writing a WAV file
    #[arg(long,conflicts_with_all=["batch","output"])]
    pcm_stdout: bool,
    #[arg(long, default_value = ".runtime")]
    runtime: PathBuf,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "i128")]
struct Seed(Option<u64>);

impl TryFrom<i128> for Seed {
    type Error = &'static str;
    fn try_from(value: i128) -> Result<Self, Self::Error> {
        match value {
            -1 => Ok(Self(None)),
            n => Ok(Self(Some(
                u64::try_from(n).map_err(|_| "seed must be -1 or a u64")?,
            ))),
        }
    }
}

fn parse_seed(value: &str) -> Result<Seed> {
    value
        .parse::<i128>()?
        .try_into()
        .map_err(anyhow::Error::msg)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    #[serde(default)]
    prompt: String,
    save_tokens: Option<PathBuf>,
    load_tokens: Option<PathBuf>,
    output: PathBuf,
    raw: Option<bool>,
    deshimmer: Option<u8>,
    lyrics: Option<String>,
    #[serde(default)]
    pronunciation: lyrics::Dictionary,
    language: Option<String>,
    abc: Option<bool>,
    seconds: Option<u32>,
    max_seconds: Option<u32>,
    seed: Option<Seed>,
    steps: Option<u8>,
    #[serde(flatten)]
    controls: Controls,
}

impl Job {
    /// None keeps the original float samples. Some(0) still runs ACE's 24-bit export.
    fn wav_mix(&self, raw: bool, deshimmer: Option<u8>) -> Result<Option<u8>> {
        let mix = self.deshimmer.or(deshimmer);
        ensure!(mix.is_none_or(|v| v <= 100), "deshimmer must be in 0..=100");
        if self.raw.unwrap_or(raw) {
            ensure!(mix.unwrap_or(0) == 0, "deshimmer requires 24-bit export");
            return Ok(None);
        }
        Ok(Some(mix.unwrap_or(DEFAULT_DESHIMMER)))
    }

    fn timing(&self, seconds: u32, max_seconds: Option<u32>) -> Result<(u32, u32)> {
        let target = self.seconds.unwrap_or(seconds);
        let limit = self.max_seconds.or(max_seconds).unwrap_or(target);
        ensure!(
            (1..=600).contains(&target) && (target..=600).contains(&limit),
            "expected 1 <= seconds <= max_seconds <= 600, got {target} and {limit}"
        );
        Ok((target, limit))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    #[serde(default)]
    check_lyrics: bool,
    dspark: Option<DSpark>,
    memory: Option<Memory>,
    ram_layers: Option<u8>,
    jobs: Vec<Job>,
}

fn read_batch(input: &str) -> Result<Batch> {
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(input)?;
    if value.is_sequence() {
        return Ok(Batch {
            check_lyrics: false,
            dspark: None,
            memory: None,
            ram_layers: None,
            jobs: serde_yaml_ng::from_value(value)?,
        });
    }
    Ok(serde_yaml_ng::from_value(value)?)
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    if let Some(input) = &args.export_wav {
        return export::save(
            input,
            &args.output,
            args.deshimmer.unwrap_or(DEFAULT_DESHIMMER),
        );
    }
    let jobs: Vec<Job> = if let Some(batch) = &args.batch {
        ensure!(
            args.lyrics_file.is_none(),
            "specify lyrics per song in batch mode"
        );
        let batch = read_batch(&fs::read_to_string(batch)?)?;
        args.check_lyrics |= batch.check_lyrics;
        args.dspark = batch.dspark.or(args.dspark);
        args.memory = batch.memory.unwrap_or(args.memory);
        args.ram_layers = batch.ram_layers.or(args.ram_layers);
        batch.jobs
    } else {
        vec![Job {
            prompt: args.prompt.unwrap_or_default(),
            output: args.output,
            save_tokens: args.save_tokens,
            load_tokens: args.load_tokens,
            raw: None,
            deshimmer: None,
            lyrics: args.lyrics_file.map(fs::read_to_string).transpose()?,
            pronunciation: Default::default(),
            language: None,
            abc: None,
            seconds: None,
            max_seconds: None,
            seed: None,
            steps: None,
            controls: args.controls,
        }]
    };
    ensure!(!jobs.is_empty(), "empty batch");
    let mut queue = Vec::with_capacity(jobs.len());
    let mut limit = 0;
    let mut saved = std::collections::HashSet::new();
    let mut paths = std::collections::HashSet::new();
    for mut job in jobs {
        let take = if let Some(path) = &job.load_tokens {
            job.controls.validate_replay()?;
            ensure!(
                job.prompt.is_empty()
                    && job.lyrics.is_none()
                    && job.language.is_none()
                    && job.abc.is_none()
                    && job.seed.is_none()
                    && job.seconds.is_none()
                    && job.max_seconds.is_none()
                    && !args.abc
                    && args.language.is_none()
                    && !args.check_lyrics,
                "use only renderer and export settings with load_tokens"
            );
            // A previous job in this batch can create a take. Validate every
            // existing file before allocating GPU memory or writing any audio.
            if saved.contains(path) {
                None
            } else {
                Some(
                    Take::load(path)
                        .with_context(|| format!("cannot replay {}", path.display()))?,
                )
            }
        } else {
            job.controls.validate()?;
            ensure!(!job.prompt.trim().is_empty(), "empty music prompt");
            None
        };
        ensure!(
            job.steps.is_none_or(|v| (1..=100).contains(&v)),
            "steps must be in 1..=100"
        );
        if !job.pronunciation.is_empty() || args.check_lyrics {
            let text = job
                .lyrics
                .as_mut()
                .filter(|s| !s.trim().is_empty())
                .context("provide lyrics for pronunciation or preview")?;
            if !job.pronunciation.is_empty() {
                *text = lyrics::prepare(text, &job.pronunciation)?;
            }
            if args.check_lyrics {
                let language = job.language.as_deref().or(args.language.as_deref());
                eprintln!("{}", job.output.display());
                lyrics::preview(text, language, io::stdout().lock())?;
                continue;
            }
        }
        let (seconds, max_seconds) = if job.load_tokens.is_some() {
            (0, 0)
        } else {
            job.timing(args.seconds, args.max_seconds)?
        };
        let mix = job.wav_mix(args.raw || args.pcm_stdout, args.deshimmer)?;
        let shifted = job.controls.vocal_octave != 0;
        let abc = job.abc.unwrap_or(args.abc) || job.controls.score.is_some() || shifted;
        let score = (abc && (job.controls.score.is_none() || shifted))
            .then(|| job.output.with_extension("abc"));
        let outputs = (!args.pcm_stdout)
            .then_some(&job.output)
            .into_iter()
            .chain(score.iter().filter(|_| !args.pcm_stdout))
            .chain(job.save_tokens.iter());
        for path in outputs {
            ensure!(parent(path).is_dir(), "missing output directory");
            ensure!(
                !path.try_exists()?,
                "output already exists: {}",
                path.display()
            );
            ensure!(
                paths.insert(path.clone()),
                "duplicate output: {}",
                path.display()
            );
        }
        if let Some(path) = &job.save_tokens {
            saved.insert(path.clone());
        }
        limit = limit.max(max_seconds);
        queue.push((job, seconds, max_seconds, mix, abc, take));
    }
    if args.check_lyrics {
        return Ok(());
    }
    let started = Instant::now();
    // The standalone process owns its CUDA context. Embedders keep their wait policy.
    #[cfg(feature = "cuda")]
    unsafe {
        ace_cuda_blocking_wait();
    }

    eprintln!(
        "Memory {:?} | DiT {}/24 layers in RAM",
        args.memory,
        args.ram_layers.unwrap_or_else(|| args.memory.ram_layers())
    );
    let mut engine = if limit == 0 {
        eprintln!("Replay | skipping Qwen and DSpark weights");
        Engine::open_renderer(&args.runtime, args.memory, args.ram_layers)?
    } else {
        let mut engine = Engine::open_with_memory(
            &args.runtime,
            limit,
            args.depth,
            args.memory,
            args.ram_layers,
        )?;
        if let Some(mode) = args.dspark {
            engine.enable_dspark(&args.runtime.join("gguf/dspark.gguf"), mode)?;
        }
        engine
    };
    eprintln!("Loaded models in {:.2}s", started.elapsed().as_secs_f64());
    for (job, seconds, max_seconds, mix, abc, take) in queue {
        let take = match (&job.load_tokens, take) {
            (Some(path), None) => Some(Take::load(path)?),
            (_, take) => take,
        };
        let mix = match &take {
            Some(take)
                if !args.pcm_stdout
                    && !args.raw
                    && args.deshimmer.is_none()
                    && job.raw.is_none()
                    && job.deshimmer.is_none() =>
            {
                take.mix
            }
            _ => mix,
        };
        let generate = |out: &mut dyn FnMut(&[f32]) -> Result<()>| {
            if let Some(take) = take {
                return engine.replay(take, &job.controls, job.steps.or(args.steps), out);
            }
            let seed = job.seed.unwrap_or(args.seed).0.unwrap_or_else(|| {
                let seed = u64::from(rand::random::<u32>());
                eprintln!("Seed {seed}");
                seed
            });
            let song = Song {
                prompt: &job.prompt,
                lyrics: job.lyrics.as_deref().unwrap_or(""),
                seconds,
                seed,
                language: job.language.as_deref().or(args.language.as_deref()),
                steps: job
                    .steps
                    .or(args.steps)
                    .unwrap_or(if job.controls.sampler == Some(Sampler::Euler) {
                        16
                    } else {
                        15
                    })
                    .into(),
            };
            engine.generate_controlled(song, max_seconds, abc, &job.controls, out)
        };
        let mut stats = if args.pcm_stdout {
            let mut out = BufWriter::new(io::stdout().lock());
            generate(&mut |pcm| {
                for &s in pcm {
                    out.write_all(&s.to_le_bytes())?;
                }
                out.flush()?;
                Ok(())
            })?
        } else {
            let mut tmp = tempfile::NamedTempFile::new_in(parent(&job.output))?;
            let mut wav = WavWriter::new(BufWriter::new(tmp.as_file_mut()), export::RAW)?;
            let stats = generate(&mut |pcm| {
                for &s in pcm {
                    wav.write_sample(s)?;
                }
                Ok(())
            })?;
            wav.finalize()?;
            if let Some(mix) = mix {
                export::save(tmp.path(), &job.output, mix)?;
            } else {
                tmp.persist_noclobber(&job.output)
                    .context("could not save WAV")?;
            }
            if let Some(score) = &stats.score
                && (job.controls.score.is_none() || job.controls.vocal_octave != 0)
            {
                let path = job.output.with_extension("abc");
                writeln!(fs::File::create_new(&path)?, "{score}")?;
                eprintln!("{}", path.display());
            }
            eprintln!("{}", job.output.display());
            stats
        };
        if let Some(path) = &job.save_tokens {
            stats.take.mix = mix;
            stats.take.save(path)?;
            eprintln!("{} | {} music tokens", path.display(), stats.frames);
        }
        eprintln!("Vocal language {}", stats.language);
        if let Some(score) = &stats.score {
            eprintln!(
                "ABC | {} bytes | {:.2}s",
                score.len(),
                stats.scoring.as_secs_f64()
            );
        }
        let duration = stats.frames as f64 / 25.;
        let reason = match stats.stop_reason {
            StopReason::EndToken => "eos",
            StopReason::MaxSeconds => "max_seconds",
        };
        let music = if job.load_tokens.is_some() {
            "skipped".to_string()
        } else {
            eprintln!("Target {seconds}s | limit {max_seconds}s | stop {reason}");
            format!(
                "{:.1} tok/s",
                stats.frames as f64 / stats.music.as_secs_f64()
            )
        };
        eprintln!(
            "{duration:.2}s audio | {:.2}s generation | {:.2}x realtime | first PCM {:.2}s | music LM {music} | plan {:.2}s | condition {:.2}s | DiT {:.2}s | codec {:.2}s",
            stats.elapsed.as_secs_f64(),
            duration / stats.elapsed.as_secs_f64(),
            stats.first_pcm.as_secs_f64(),
            stats.planning.as_secs_f64(),
            stats.conditioning.as_secs_f64(),
            stats.dit.as_secs_f64(),
            stats.decoder.as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_are_scoped_to_one_job_and_match_cli() -> Result<()> {
        let jobs = read_batch(
            "- {prompt: rock, output: a.wav, voice: bass, dit_caption: jazz, seed: -1, dit_seed: 73, sampler: euler, sampling: {music: {top_k: 200}}}\n\
             - {prompt: rock, output: b.wav, seed: 18446744073709551615}",
        )?.jobs;
        let args = Args::try_parse_from([
            "ace-flash",
            "rock",
            "--seed",
            "-1",
            "--voice",
            "bass",
            "--dit-caption",
            "jazz",
            "--dit-seed",
            "73",
            "--sampling",
            "{music: {top_k: 200}}",
            "--sampler",
            "euler",
        ])?;
        for c in [&jobs[0].controls, &args.controls] {
            assert_eq!(c.voice.as_deref(), Some("bass"));
            assert_eq!(c.dit_caption.as_deref(), Some("jazz"));
            assert_eq!(c.dit_seed, Some(73));
            assert_eq!(c.sampler, Some(Sampler::Euler));
            assert_eq!(c.sampling.unwrap().music.top_k, Some(200));
            assert!(c.sampling.unwrap().plan.top_k.is_none());
        }
        assert!(args.seed.0.is_none() && jobs[0].seed.unwrap().0.is_none());
        assert_eq!(jobs[1].seed.unwrap().0, Some(u64::MAX));
        assert!(jobs[1].controls.voice.is_none() && jobs[1].controls.sampling.is_none());
        assert!(Args::try_parse_from(["ace-flash", "--batch", "b", "--voice", "bass"]).is_err());
        Ok(())
    }

    #[test]
    fn replay_and_vocal_controls_work_in_cli_and_batch() -> Result<()> {
        let args = Args::try_parse_from([
            "ace-flash",
            "rock",
            "--vocal-octave",
            "-1",
            "--whole-song",
            "--save-tokens",
            "a.ace",
        ])?;
        assert_eq!(args.controls.vocal_octave, -1);
        assert_eq!(args.controls.whole_song, Some(true));
        let replay =
            Args::try_parse_from(["ace-flash", "--load-tokens", "a.ace", "--whole-song=false"])?;
        assert_eq!(replay.controls.whole_song, Some(false));
        assert!(
            Args::try_parse_from(["ace-flash", "--load-tokens", "a.ace", "--seed", "3"]).is_err()
        );
        let jobs=read_batch("- {load_tokens: a.ace, output: b.wav, whole_song: true}\n- {load_tokens: a.ace, output: c.wav, vocal_octave: 1}")?.jobs;
        assert!(jobs[0].controls.validate_replay().is_ok());
        assert!(jobs[1].controls.validate_replay().is_err());
        Ok(())
    }

    #[test]
    fn malformed_controls_fail_before_loading_weights() {
        for field in [
            "voic: bass",
            "vocal_octave: -3",
            "voice: ' '",
            "seed: -2",
            "bpm: .nan",
            "timesignature: 0",
            "score: incomplete",
            "sampling: {other: {}}",
            "sampling: {music: {topk: 50}}",
            "sampling: {abc: {window: 101}}",
            "sampling: {plan: {temperature: .nan}}",
            "sampling: {music: {penalty: 0.9}}",
            "sampling: {music: {top_k: 0}}",
            "sampling: {music: {top_p: 1.01}}",
        ] {
            let yaml = format!("- {{prompt: rock, output: a.wav, {field}}}");
            assert!(
                read_batch(&yaml)
                    .and_then(|b| b.jobs[0].controls.validate())
                    .is_err(),
                "{field}"
            );
        }
    }

    #[test]
    fn batch_accepts_lists_and_memory_settings() -> Result<()> {
        let list = "- {prompt: jazz, output: jazz.wav}";
        let plain = read_batch(list)?;
        assert_eq!(plain.jobs.len(), 1);
        assert!(plain.memory.is_none() && plain.ram_layers.is_none() && plain.dspark.is_none());

        let configured = read_batch(&format!(
            "memory: minimal\nram_layers: 12\ndspark: auto\njobs:\n{list}"
        ))?;
        assert_eq!(configured.dspark, Some(DSpark::Auto));
        assert_eq!(configured.memory, Some(Memory::Minimal));
        assert_eq!(configured.ram_layers, Some(12));
        assert_eq!(configured.jobs[0].prompt, "jazz");
        assert!(read_batch(&format!("memory: typo\njobs:\n{list}")).is_err());
        assert!(read_batch(&format!("ram_layer: 8\njobs:\n{list}")).is_err());
        Ok(())
    }

    #[test]
    fn song_target_and_ceiling_are_independent() -> Result<()> {
        let args = Args::try_parse_from([
            "ace-flash",
            "rock",
            "--seconds",
            "180",
            "--max-seconds",
            "240",
        ])?;
        let batch = read_batch(
            "- {prompt: rock, output: a.wav}\n\
             - {prompt: rock, output: b.wav, seconds: 45, max_seconds: 70}\n\
             - {prompt: rock, output: c.wav, seconds: 50}",
        )?;
        let timing = |job: &Job| job.timing(args.seconds, args.max_seconds);
        assert_eq!(timing(&batch.jobs[0])?, (180, 240));
        assert_eq!(timing(&batch.jobs[1])?, (45, 70));
        assert_eq!(batch.jobs[2].timing(30, None)?, (50, 50));
        assert!(batch.jobs[2].timing(30, Some(49)).is_err());
        assert!(batch.jobs[0].timing(180, Some(601)).is_err());
        Ok(())
    }

    #[test]
    fn score_is_opt_in_for_cli_and_batch() -> Result<()> {
        assert!(!Args::try_parse_from(["ace-flash", "rock"])?.abc);
        assert!(Args::try_parse_from(["ace-flash", "rock", "--abc"])?.abc);
        let jobs = read_batch(
            "- {prompt: rock, output: a.wav, abc: true, language: uk}\n\
             - {prompt: jazz, output: b.wav, abc: false}\n\
             - {prompt: jazz, output: c.wav}",
        )?
        .jobs;
        assert_eq!(jobs[0].abc, Some(true));
        assert_eq!(jobs[0].language.as_deref(), Some("uk"));
        assert_eq!(jobs[1].abc, Some(false));
        assert_eq!(jobs[2].abc, None);
        Ok(())
    }

    #[test]
    fn output_flags_and_batch_defaults() -> Result<()> {
        let args = Args::try_parse_from(["ace-flash", "jazz"])?;
        assert!(!args.raw && !args.pcm_stdout);
        assert!(Args::try_parse_from(["ace-flash", "jazz", "--raw"])?.raw);
        assert!(Args::try_parse_from(["ace-flash", "--export-wav", "take.wav"]).is_ok());
        assert!(Args::try_parse_from(["ace-flash", "--export-wav", "take.wav", "--raw"]).is_err());
        let batch = read_batch("- {prompt: rock, output: take.wav, raw: true}")?;
        assert_eq!(batch.jobs[0].raw, Some(true));
        Ok(())
    }

    #[test]
    fn deshimmer_defaults_to_full_only_for_24_bit_wav() -> Result<()> {
        let args = Args::try_parse_from(["ace-flash", "test"])?;
        let batch = read_batch(
            "- {prompt: rock, output: take.wav}\n\
             - {prompt: rock, output: off.wav, deshimmer: 0}\n\
             - {prompt: rock, output: raw.wav, raw: true}\n\
             - {prompt: rock, output: mix.wav, deshimmer: 75}\n\
             - {prompt: rock, output: invalid.wav, deshimmer: 101}",
        )?;
        let jobs = &batch.jobs;
        assert_eq!(jobs[0].wav_mix(args.raw, args.deshimmer)?, Some(100));
        assert_eq!(jobs[0].wav_mix(true, None)?, None);
        assert_eq!(jobs[0].wav_mix(false, Some(40))?, Some(40));
        assert_eq!(jobs[1].wav_mix(false, Some(40))?, Some(0));
        assert_eq!(jobs[2].wav_mix(false, None)?, None);
        assert!(jobs[2].wav_mix(false, Some(40)).is_err());
        assert_eq!(jobs[3].wav_mix(false, Some(0))?, Some(75));
        assert!(jobs[4].wav_mix(false, None).is_err());
        assert_eq!(
            Args::try_parse_from(["ace-flash", "test", "--deshimmer"])?.deshimmer,
            Some(100)
        );
        assert_eq!(
            Args::try_parse_from(["ace-flash", "test", "--deshimmer=0"])?.deshimmer,
            Some(0)
        );
        assert_eq!(
            Args::try_parse_from(["ace-flash", "--export-wav", "take.wav", "--deshimmer=65"])?
                .deshimmer,
            Some(65)
        );
        assert!(Args::try_parse_from(["ace-flash", "test", "--deshimmer=101"]).is_err());
        assert!(Args::try_parse_from(["ace-flash", "test", "--raw", "--deshimmer"]).is_err());
        assert!(
            Args::try_parse_from(["ace-flash", "test", "--pcm-stdout", "--deshimmer"]).is_err()
        );
        Ok(())
    }

    #[test]
    fn rejects_too_many_layers_before_reading_weights() {
        assert!(Args::try_parse_from(["ace-flash", "jazz", "--ram-layers", "25"]).is_err());
        let err = Engine::open_with_memory(Path::new("."), 1, 2, Memory::Fast, Some(25));
        assert_eq!(
            err.err().unwrap().to_string(),
            "ram_layers must be in 0..=24"
        );
    }
}
