use ace_flash::{Engine, Song};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use hound::{SampleFormat, WavSpec, WavWriter};
use serde::Deserialize;
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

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
    #[arg(required_unless_present = "batch", conflicts_with = "batch")]
    prompt: Option<String>,
    /// YAML sequence of songs, processed with the same resident models
    #[arg(long)]
    batch: Option<PathBuf>,
    #[arg(short, long, default_value = "song.wav")]
    output: PathBuf,
    /// Optional UTF-8 lyrics
    #[arg(long)]
    lyrics_file: Option<PathBuf>,
    /// DiT language code for vocals (e.g. en); otherwise use the model's plan
    #[arg(long)]
    language: Option<String>,
    /// Requested maximum audio length in seconds
    #[arg(long,default_value_t=30,value_parser=clap::value_parser!(u32).range(1..=600))]
    seconds: u32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of recurrent LM passes per token
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u8).range(1..=3))]
    depth: u8,
    /// AB3 intervals (one extra forward evaluation for the midpoint startup)
    #[arg(long,default_value_t=15,value_parser=clap::value_parser!(u8).range(1..=64))]
    steps: u8,
    /// Stream interleaved stereo f32le to stdout instead of writing a WAV file
    #[arg(long,conflicts_with_all=["batch","output"])]
    pcm_stdout: bool,
    #[arg(long, default_value = ".runtime")]
    runtime: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    prompt: String,
    output: PathBuf,
    lyrics: Option<String>,
    language: Option<String>,
    seconds: Option<u32>,
    seed: Option<u64>,
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut jobs: Vec<Job> = if let Some(batch) = &args.batch {
        ensure!(
            args.lyrics_file.is_none(),
            "specify lyrics per song in batch mode"
        );
        serde_yaml_ng::from_str(&fs::read_to_string(batch)?)?
    } else {
        vec![Job {
            prompt: args.prompt.unwrap(),
            output: args.output,
            lyrics: args.lyrics_file.map(fs::read_to_string).transpose()?,
            language: None,
            seconds: None,
            seed: None,
        }]
    };
    ensure!(!jobs.is_empty(), "empty batch");
    for job in &jobs {
        ensure!(
            !job.prompt.trim().is_empty()
                && (1..=600).contains(&job.seconds.unwrap_or(args.seconds)),
            "invalid prompt or length"
        );
        if !args.pcm_stdout {
            ensure!(parent(&job.output).is_dir(), "missing output directory");
            ensure!(
                !job.output.exists(),
                "output already exists: {}",
                job.output.display()
            );
        }
    }
    let started = Instant::now();
    // The standalone process owns its CUDA context. Embedders keep their wait policy.
    #[cfg(feature = "cuda")]
    unsafe {
        ace_cuda_blocking_wait();
    }

    let limit = jobs
        .iter()
        .map(|j| j.seconds.unwrap_or(args.seconds))
        .max()
        .unwrap();
    let mut engine = Engine::open(&args.runtime, limit, args.depth)?;
    eprintln!("Loaded models in {:.2}s", started.elapsed().as_secs_f64());
    for job in jobs.drain(..) {
        let song = Song {
            prompt: &job.prompt,
            lyrics: job.lyrics.as_deref().unwrap_or(""),
            seconds: job.seconds.unwrap_or(args.seconds),
            seed: job.seed.unwrap_or(args.seed),
            language: job.language.as_deref().or(args.language.as_deref()),
            steps: args.steps.into(),
        };
        let stats = if args.pcm_stdout {
            let mut out = BufWriter::new(io::stdout().lock());
            engine.generate(song, |pcm| {
                for &s in pcm {
                    out.write_all(&s.to_le_bytes())?;
                }
                out.flush()?;
                Ok(())
            })?
        } else {
            let mut tmp = tempfile::NamedTempFile::new_in(parent(&job.output))?;
            let spec = WavSpec {
                channels: 2,
                sample_rate: 48000,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            };
            let mut wav = WavWriter::new(BufWriter::new(tmp.as_file_mut()), spec)?;
            let stats = engine.generate(song, |pcm| {
                for &s in pcm {
                    wav.write_sample(s)?;
                }
                Ok(())
            })?;
            wav.finalize()?;
            tmp.persist_noclobber(&job.output)
                .context("could not save WAV")?;
            eprintln!("{}", job.output.display());
            stats
        };
        let duration = stats.frames as f64 / 25.;
        eprintln!(
            "{duration:.2}s audio | {:.2}s generation | {:.2}x realtime | first PCM {:.2}s | music LM {:.1} tok/s | plan {:.2}s | condition {:.2}s | DiT {:.2}s | codec {:.2}s",
            stats.elapsed.as_secs_f64(),
            duration / stats.elapsed.as_secs_f64(),
            stats.first_pcm.as_secs_f64(),
            stats.frames as f64 / stats.music.as_secs_f64(),
            stats.planning.as_secs_f64(),
            stats.conditioning.as_secs_f64(),
            stats.dit.as_secs_f64(),
            stats.decoder.as_secs_f64()
        );
    }
    Ok(())
}
