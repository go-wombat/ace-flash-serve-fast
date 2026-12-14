use crate::spectrum::StereoIstft;
use anyhow::{Context, Result, ensure};
use std::{
    ffi::{CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
};

pub const DIM: usize = 128;
pub const WINDOW: usize = 768;
pub const CONTEXT: usize = 256;
pub const SAMPLES: usize = 1920;
const CHUNK: usize = 128;
const LOCK_BLEND: usize = 16;
const OVERLAP_START: usize = WINDOW - CONTEXT;
// The decoder and centered iSTFT use fewer than 12 latent rows on each side.
const GUARD: usize = 12;
const STRIDE: usize = CHUNK - 2 * GUARD;
const _: () = assert!(STRIDE + CHUNK <= CONTEXT - LOCK_BLEND);

#[derive(Default)]
pub(crate) struct DecoderOverlap {
    // Raw stereo blocks, before the inter-window crossfade.
    blocks: [Vec<f32>; 2],
}

unsafe extern "C" {
    fn ace_open(
        dit: *const c_char,
        decoder: *const c_char,
        refiner: *const c_char,
        ram_layers: i32,
        offload_decoder: bool,
    ) -> *mut c_void;
    fn ace_close(audio: *mut c_void);
    fn ace_condition(
        audio: *mut c_void,
        prompt: *const i32,
        plen: i32,
        lyric: *const i32,
        llen: i32,
    ) -> bool;
    fn ace_window(
        audio: *mut c_void,
        ids: *const i32,
        n: i32,
        seed: u64,
        noise: *mut f32,
        whole: bool,
    ) -> f32;
    #[cfg(feature = "cuda")]
    fn ace_backbone_done(audio: *mut c_void);
    #[cfg(feature = "cuda")]
    fn ace_decoder_window_done(audio: *mut c_void);
    fn ace_velocity(audio: *mut c_void, x: *const f32, t: f32, v: *mut f32);
    fn ace_spectrum(
        audio: *mut c_void,
        latent: *const f32,
        n: i32,
        front: i32,
        back: i32,
        left: *mut f32,
        right: *mut f32,
        count: usize,
    ) -> i32;
}

pub struct Audio {
    handle: NonNull<c_void>,
    istft: StereoIstft,
    left: Vec<f32>,
    right: Vec<f32>,
    cached_condition: Option<(Vec<i32>, Vec<i32>)>,
}

impl Drop for Audio {
    fn drop(&mut self) {
        unsafe { ace_close(self.handle.as_ptr()) }
    }
}

impl Audio {
    pub fn open(dir: &Path, ram_layers: u8, offload_decoder: bool) -> Result<Self> {
        let path = |name| -> Result<_> {
            let path = dir.join(name);
            ensure!(
                path.is_file(),
                "missing {} (run scripts/prepare-weights.sh)",
                path.display()
            );
            Ok(CString::new(path.as_os_str().as_encoded_bytes())?)
        };
        let dit = path("dit.gguf")?;
        let codec = path("decoder.gguf")?;
        let digest = std::fs::read_to_string(dir.join("refiner.sha256"))
            .context("missing refiner.sha256")?;
        ensure!(
            digest.trim().len() == 64 && digest.trim().bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid DiT refiner digest"
        );
        let digest = CString::new(digest.trim())?;
        let handle = NonNull::new(unsafe {
            ace_open(
                dit.as_ptr(),
                codec.as_ptr(),
                digest.as_ptr(),
                ram_layers.into(),
                offload_decoder,
            )
        })
        .context("failed to load DiT or audio decoder weights")?;
        Ok(Self {
            handle,
            istft: StereoIstft::new(),
            left: vec![],
            right: vec![],
            cached_condition: None,
        })
    }

    pub fn condition(&mut self, prompt: Vec<i32>, lyric: Vec<i32>) -> Result<()> {
        ensure!(
            (1..=512).contains(&prompt.len()) && (1..=2048).contains(&lyric.len()),
            "invalid text conditioning lengths"
        );
        let (new_prompt, new_lyric) = self
            .cached_condition
            .as_ref()
            .map_or((true, true), |(p, l)| (p != &prompt, l != &lyric));
        if !new_prompt && !new_lyric {
            return Ok(());
        }
        let encoded = unsafe {
            ace_condition(
                self.handle.as_ptr(),
                prompt.as_ptr(),
                if new_prompt { prompt.len() as i32 } else { 0 },
                lyric.as_ptr(),
                if new_lyric { lyric.len() as i32 } else { 0 },
            )
        };
        ensure!(encoded, "could not allocate the text encoder weights");
        self.cached_condition = Some((prompt, lyric));
        Ok(())
    }

    pub fn denoise(
        &mut self,
        ids: &[i32],
        reference: &[f32],
        seed: u64,
        steps: usize,
        sampler: crate::Sampler,
        whole: bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            self.cached_condition.is_some()
                && (1..=if whole { 15000 } else { WINDOW }).contains(&ids.len())
                && (!whole || reference.is_empty())
                && ids.iter().all(|id| (0..32768).contains(id)),
            "invalid DiT input"
        );
        ensure!(
            reference.len().is_multiple_of(DIM)
                && reference.len() < ids.len() * DIM
                && reference.len() <= CONTEXT * DIM,
            "invalid overlap"
        );
        let valid = ids.len() * DIM;
        let padded = if whole {
            ids.len().next_multiple_of(2)
        } else {
            ids.len()
        };
        let mut noise = vec![0.; padded * DIM];
        let shift = unsafe {
            ace_window(
                self.handle.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                seed,
                noise.as_mut_ptr(),
                whole,
            )
        };
        ensure!(shift.is_finite(), "failed to load DiT weights into VRAM");
        let redo = (reference.len() / DIM).min(LOCK_BLEND);
        let locked = reference.len() - redo * DIM;
        let mut input = vec![0.; noise.len()];
        let mut state = crate::solver::solve(sampler, &noise, steps, shift, |x, t, velocity| {
            input[..locked]
                .iter_mut()
                .zip(&reference[..locked])
                .zip(&noise[..locked])
                .for_each(|((v, r), n)| *v = (1. - t) * r + t * n);
            input[locked..valid].copy_from_slice(&x[locked..valid]);
            input[valid..].copy_from_slice(&noise[valid..]);
            unsafe {
                ace_velocity(
                    self.handle.as_ptr(),
                    input.as_ptr(),
                    t,
                    velocity.as_mut_ptr(),
                )
            };
        });
        #[cfg(feature = "cuda")]
        unsafe {
            ace_backbone_done(self.handle.as_ptr())
        };
        state.truncate(valid);
        state[..locked].copy_from_slice(&reference[..locked]);
        for row in 0..redo {
            let blend = row as f32 / (redo - 1).max(1) as f32;
            for k in locked + row * DIM..locked + (row + 1) * DIM {
                state[k] = reference[k] + blend * (state[k] - reference[k]);
            }
        }
        ensure!(
            state.iter().all(|x| x.is_finite()),
            "DiT returned non-finite latents"
        );
        Ok(state)
    }

    fn decode_chunk(
        &mut self,
        latent: &[f32],
        front: usize,
        back: usize,
    ) -> Result<(&[f32], usize)> {
        let n = latent.len() / DIM;
        let bins = n * 4 * 4096;
        self.left.resize(bins, 0.);
        self.right.resize(bins, 0.);
        let kept = unsafe {
            ace_spectrum(
                self.handle.as_ptr(),
                latent.as_ptr(),
                n as i32,
                front as i32,
                back as i32,
                self.left.as_mut_ptr(),
                self.right.as_mut_ptr(),
                bins,
            )
        } as usize;
        ensure!(
            kept == n || (kept > 0 && kept + front + back == n),
            "decoder graph or output shape failed"
        );
        let bins = kept * 4 * 4096;
        let pcm = self
            .istft
            .synthesize(&self.left[..bins], &self.right[..bins], kept * 4);
        Ok((pcm, if kept == n { 0 } else { front }))
    }

    pub(crate) fn decode(
        &mut self,
        latent: &[f32],
        overlap: &mut DecoderOverlap,
        final_window: bool,
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let frames = latent.len() / DIM;
        let last = frames.saturating_sub(CHUNK);
        let aligned = cfg!(feature = "cuda") && (!final_window || !overlap.blocks[0].is_empty());
        let guard = if aligned { GUARD } else { 16 };
        let stride = CHUNK - 2 * guard;
        let mut start = 0;
        let mut written = 0;
        loop {
            let end = (start + CHUNK).min(frames);
            let reuse = [0, STRIDE]
                .iter()
                .position(|&offset| offset == start)
                .filter(|&i| !overlap.blocks[i].is_empty());
            let stable = if start == last { end } else { end - guard };
            let (pcm, skipped) = if let Some(i) = reuse {
                (&overlap.blocks[i][..], 0)
            } else {
                let save = [OVERLAP_START, OVERLAP_START + STRIDE]
                    .iter()
                    .position(|&offset| offset == start)
                    .filter(|_| aligned && !final_window);
                // After both time upsamplers, five blocks reach 10 rows to
                // either side. The output filter adds 3 and the iSTFT at most
                // 5. Keep 6 latent rows (24 spectral rows) at each cut.
                const HALO: usize = 6;
                let back = if aligned {
                    (end - stable).saturating_sub(HALO)
                } else {
                    0
                };
                let front = if aligned && save.is_none() {
                    (written - start)
                        .saturating_sub(HALO)
                        .min(CHUNK - back - 32)
                } else {
                    0
                };
                let (samples, skipped) =
                    self.decode_chunk(&latent[start * DIM..end * DIM], front, back)?;
                // Cached blocks also serve the next window from their left edge.
                if let Some(i) = save {
                    overlap.blocks[i].clear();
                    overlap.blocks[i].extend_from_slice(samples);
                }
                (samples, skipped)
            };
            let origin = start + skipped;
            let piece = &pcm[(written - origin) * SAMPLES * 2..(stable - origin) * SAMPLES * 2];
            ensure!(
                piece.iter().all(|s| s.is_finite()),
                "decoder returned non-finite PCM"
            );
            emit(piece)?;
            written = stable;
            if start == last {
                break;
            }
            let next = (start + stride).min(last);
            start = if aligned && !final_window && start < OVERLAP_START {
                next.min(OVERLAP_START)
            } else {
                next
            };
        }
        // Qwen can generate the next window without the spectral decoder's workspace.
        #[cfg(feature = "cuda")]
        unsafe {
            ace_decoder_window_done(self.handle.as_ptr());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    // Exercise both sides of the stereo seam and the shortest possible continuation.
    #[test]
    #[ignore = "requires prepared weights and an NVIDIA GPU"]
    fn overlap_matches_independent_windows() -> Result<()> {
        let weights =
            std::env::var_os("ACE_TEST_WEIGHTS").unwrap_or_else(|| ".runtime/gguf".into());
        let mut audio = Audio::open(Path::new(&weights), 0, false)?;
        let mut rng = StdRng::seed_from_u64(75);
        let mut latent: Vec<f32> = (0..WINDOW * DIM)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let mut overlap = DecoderOverlap::default();
        for final_window in [false, true] {
            let mut reference = Vec::new();
            audio.decode(&latent, &mut DecoderOverlap::default(), true, |pcm| {
                reference.extend_from_slice(pcm);
                Ok(())
            })?;
            let mut offset = 0;
            audio.decode(&latent, &mut overlap, final_window, |pcm| {
                let end = offset + pcm.len();
                assert!(
                    pcm.iter()
                        .zip(&reference[offset..end])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "PCM mismatch at block starting at {offset}"
                );
                offset = end;
                Ok(())
            })?;
            assert_eq!(offset, reference.len());
            if !final_window {
                latent.drain(..OVERLAP_START * DIM);
                latent.truncate((CONTEXT - LOCK_BLEND) * DIM);
                latent.resize_with((CONTEXT + 1) * DIM, || rng.random_range(-1.0..1.0));
            }
        }
        Ok(())
    }
}
