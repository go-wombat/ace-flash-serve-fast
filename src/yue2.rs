//! YuE2 uses its own score/semantic model and VAE, with the same 48 kHz
//! interleaved stereo sink as ACE. The native store evicts between stages.
use crate::{Controls, Song, Take, octave};
use anyhow::{Context, Result, bail, ensure};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[repr(C)]
struct Output {
    owner: *mut c_void,
    pcm: *const f32,
    score: *const c_char,
    frames: i32,
    truncated: i32,
}

unsafe extern "C" {
    fn ace_yue_render(
        model: *const c_char,
        vae: *const c_char,
        style: *const c_char,
        lyrics: *const c_char,
        score: *const c_char,
        codes: *const i32,
        count: usize,
        seed: i64,
        limit: i32,
        steps: i32,
        out: *mut Output,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn ace_yue_free(owner: *mut c_void);
}

impl Drop for Output {
    fn drop(&mut self) {
        // Only a successful call initializes Output. Its song owns both buffers.
        unsafe { ace_yue_free(self.owner) }
    }
}

pub struct Stats {
    pub frames: usize,
    pub truncated: bool,
    pub score: String,
    pub elapsed: Duration,
}

pub const DEFAULT_STEPS: u8 = 32;
pub const MAX_SECONDS: u32 = 360;

pub fn validate_hybrid(controls: &Controls, seconds: u32, seed: u64) -> Result<()> {
    ensure!(
        seconds <= MAX_SECONDS,
        "ACE + YuE2 supports up to {MAX_SECONDS} seconds"
    );
    ensure!(
        controls.dit_seed.unwrap_or(seed) <= i64::MAX as u64,
        "YuE2 seed exceeds i64::MAX"
    );
    ensure!(
        controls.sampler.is_none() && controls.whole_song != Some(false),
        "ACE + YuE2 renders the full song with the YuE2 solver. Omit sampler and whole_song=false"
    );
    Ok(())
}

impl Take {
    pub fn validate_hybrid(&self, controls: &Controls) -> Result<()> {
        ensure!(
            self.splice.is_none(),
            "ACE + YuE2 cannot replay a WAV splice"
        );
        validate_hybrid(controls, self.frames().div_ceil(25) as u32, self.seed)?;
        lyrics(&self.lyric)?;
        Ok(())
    }
}

// Remove only the two markers added by ACE. Keep section tags and line breaks.
fn lyrics(condition: &str) -> Result<&str> {
    condition
        .strip_prefix("# Languages\n")
        .and_then(|text| text.split_once("\n\n# Lyric\n"))
        .and_then(|(_, text)| text.strip_suffix("<|endoftext|>\n"))
        .map(str::trim)
        .context("missing ACE lyrics wrapper")
}

pub fn validate(controls: &Controls, limit: u32, seed: u64) -> Result<()> {
    controls.validate()?;
    ensure!(
        (1..=MAX_SECONDS).contains(&limit),
        "YuE2 supports a limit of 1..=360 seconds"
    );
    ensure!(seed <= i64::MAX as u64, "YuE2 seed exceeds i64::MAX");
    ensure!(
        controls.dit_seed.is_none()
            && controls.dit_caption.is_none()
            && controls.sampler.is_none()
            && controls.whole_song.is_none()
            && controls.sampling.is_none(),
        "ACE sampler, sampling, whole_song and DiT overrides do not apply to YuE2"
    );
    ensure!(
        controls.bpm.is_none() && controls.keyscale.is_none() && controls.timesignature.is_none(),
        "set YuE2 tempo, key and meter in the style or ABC score"
    );
    ensure!(
        controls.vocal_octave == 0 || controls.score.is_some(),
        "YuE2 vocal_octave needs a supplied ABC score"
    );
    Ok(())
}

fn weight(runtime: &Path, name: &str) -> Result<CString> {
    let path = runtime.join("gguf").join(name);
    ensure!(
        path.is_file(),
        "missing {} (run scripts/prepare-yue2.sh)",
        path.display()
    );
    Ok(CString::new(path.as_os_str().as_encoded_bytes())?)
}

/// The song duration is an upper bound. An end token can finish the song earlier.
pub fn generate(
    runtime: &Path,
    song: Song<'_>,
    controls: &Controls,
    out: &mut dyn FnMut(&[f32]) -> Result<()>,
) -> Result<Stats> {
    validate(controls, song.seconds, song.seed)?;
    ensure!((1..=100).contains(&song.steps), "steps must be in 1..=100");
    ensure!(!song.prompt.trim().is_empty(), "empty music prompt");
    ensure!(
        song.language.is_none(),
        "YuE2 takes the language from the lyrics and style"
    );
    let weights = Weights::open(runtime)?;
    let style = controls.with_voice(song.prompt);
    if controls.show_caption {
        eprintln!("YuE2 style {style}");
    }
    let score = controls.score.as_deref().unwrap_or_default();
    let score = if controls.vocal_octave == 0 {
        CString::new(score)?
    } else {
        CString::new(octave::transpose(score, controls.vocal_octave)?)?
    };

    weights.render(
        Song {
            prompt: &style,
            ..song
        },
        score,
        &[],
        out,
    )
}

pub(crate) struct Weights {
    model: CString,
    vae: CString,
}

impl Weights {
    pub fn open(runtime: &Path) -> Result<Self> {
        Ok(Self {
            model: weight(runtime, "YuE2-3B-Q8_0.gguf")?,
            vae: weight(runtime, "YuE2-Vae-F32.gguf")?,
        })
    }

    pub fn replay(&self, take: &Take, out: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<Stats> {
        let song = Song {
            prompt: &take.dit_caption,
            lyrics: lyrics(&take.lyric)?,
            seconds: take.frames().div_ceil(25) as u32,
            seed: take.seed,
            language: None,
            steps: take.yue2_steps.unwrap_or(DEFAULT_STEPS).into(),
        };
        self.render(song, CString::default(), &take.ids, out)
    }

    fn render(
        &self,
        song: Song<'_>,
        score: CString,
        codes: &[i32],
        out: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<Stats> {
        let style = CString::new(song.prompt)?;
        let lyrics = CString::new(song.lyrics)?;
        // The pinned implementation has a process-global backend cache.
        static BACKEND: Mutex<()> = Mutex::new(());
        let guard = BACKEND
            .lock()
            .map_err(|_| anyhow::anyhow!("YuE2 lock poisoned"))?;
        let start = Instant::now();
        let mut error = [0 as c_char; 1024];
        let mut result = std::mem::MaybeUninit::uninit();
        // Inputs live through the synchronous call. On success the native side
        // provides two contiguous channels and a NUL-terminated score.
        let output = unsafe {
            if !ace_yue_render(
                self.model.as_ptr(),
                self.vae.as_ptr(),
                style.as_ptr(),
                lyrics.as_ptr(),
                score.as_ptr(),
                codes.as_ptr(),
                codes.len(),
                song.seed as i64,
                song.seconds as i32,
                song.steps as i32,
                result.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            ) {
                bail!("YuE2: {}", CStr::from_ptr(error.as_ptr()).to_string_lossy());
            }
            result.assume_init()
        };
        let elapsed = start.elapsed();
        drop(guard);
        let frames = usize::try_from(output.frames)?;
        ensure!(
            frames > 0 && frames <= song.seconds as usize * 48000,
            "invalid YuE2 duration"
        );
        let abc = unsafe { CStr::from_ptr(output.score) }
            .to_str()
            .context("invalid YuE2 ABC")?
            .to_owned();
        let pcm = unsafe { std::slice::from_raw_parts(output.pcm, 2 * frames) };
        let (left, right) = pcm.split_at(frames);
        let mut block = [0f32; 8192];
        for (l, r) in left.chunks(4096).zip(right.chunks(4096)) {
            for (pair, (&a, &b)) in block.chunks_exact_mut(2).zip(l.iter().zip(r)) {
                pair.copy_from_slice(&[a, b]);
            }
            let samples = &block[..2 * l.len()];
            ensure!(
                samples.iter().all(|s| s.is_finite()),
                "non-finite YuE2 audio"
            );
            out(samples)?;
        }
        Ok(Stats {
            frames,
            truncated: output.truncated != 0,
            score: abc,
            elapsed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ace_lyrics_preserve_sections_and_instrumentals() -> Result<()> {
        for text in ["", "[Instrumental]", "[Verse]\nСніг\n\n[Chorus]\nДім"] {
            let wrapped = format!("# Languages\nuk\n\n# Lyric\n{text}\n<|endoftext|>\n");
            assert_eq!(lyrics(&wrapped)?, text);
        }
        assert!(lyrics("[Verse]").is_err());
        Ok(())
    }
}
