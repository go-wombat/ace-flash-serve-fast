use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::sync::Arc;

const N: usize = 4096;
const BINS: usize = N / 2;
const HOP: usize = 480;

pub struct StereoIstft {
    fft: Arc<dyn Fft<f32>>,
    frame: Vec<Complex32>,
    scratch: Vec<Complex32>,
    hann: Vec<f32>,
    normalization: Vec<f32>,
    pcm: Vec<f32>,
}

impl StereoIstft {
    pub fn new() -> Self {
        let fft = FftPlanner::new().plan_fft_inverse(N);
        Self {
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            frame: vec![Complex32::default(); N],
            hann: (0..N)
                .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N as f64).cos()) as f32)
                .collect(),
            normalization: vec![],
            pcm: vec![],
        }
    }

    pub fn synthesize(&mut self, left: &[f32], right: &[f32], frames: usize) -> &[f32] {
        let samples = HOP * frames;
        let span = samples + N - HOP;
        if self.normalization.len() != span {
            self.normalization.clear();
            self.normalization.resize(span, 0.);
            for t in 0..frames {
                for (e, w) in self.normalization[t * HOP..][..N]
                    .iter_mut()
                    .zip(&self.hann)
                {
                    *e += w * w;
                }
            }
            for w in &mut self.normalization[BINS..BINS + samples] {
                *w = (N as f32 * *w).recip();
            }
        }
        self.pcm.resize(2 * span, 0.);
        self.pcm.fill(0.);
        let (lr, li) = left.split_at(frames * BINS);
        let (rr, ri) = right.split_at(frames * BINS);
        for t in 0..frames {
            let off = t * BINS;
            // One complex inverse FFT recovers the left channel in Re and the right in Im.
            self.frame[0] = Complex32::new(lr[off], rr[off]);
            self.frame[BINS] = Complex32::default();
            for k in 1..BINS {
                let i = off + k;
                self.frame[k] = Complex32::new(lr[i] - ri[i], li[i] + rr[i]);
                self.frame[N - k] = Complex32::new(lr[i] + ri[i], rr[i] - li[i]);
            }
            self.fft
                .process_with_scratch(&mut self.frame, &mut self.scratch);
            for ((pair, s), w) in self.pcm[t * HOP * 2..][..N * 2]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&self.frame)
                .zip(&self.hann)
            {
                pair[0] += s.re * w;
                pair[1] += s.im * w;
            }
        }
        let out = &mut self.pcm[BINS * 2..(BINS + samples) * 2];
        for (pair, w) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.normalization[BINS..])
        {
            pair[0] *= w;
            pair[1] *= w;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_stereo_matches_two_one_sided_inverse_transforms() {
        let frames = 8;
        let mut left = vec![0.; 2 * frames * BINS];
        let mut right = left.clone();
        let k = 17;
        for t in 0..frames {
            left[t * BINS + k] = 1.;
            right[(t + frames) * BINS + k] = 1.;
        }
        let mut synth = StereoIstft::new();
        let pcm = synth.synthesize(&left, &right, frames);
        for (i, pair) in pcm.as_chunks::<2>().0.iter().enumerate().step_by(7) {
            let at = i + BINS;
            let (mut l, mut r, mut env) = (0., 0., 0.);
            for t in 0..frames {
                if let Some(n) = at.checked_sub(t * HOP).filter(|n| *n < N) {
                    let phase = std::f64::consts::TAU * n as f64 / N as f64;
                    let hann = 0.5 - 0.5 * phase.cos();
                    l += hann * (k as f64 * phase).cos();
                    r -= hann * (k as f64 * phase).sin();
                    env += hann * hann;
                }
            }
            let scale = 2. / (N as f64 * env);
            assert!((pair[0] as f64 - l * scale).abs() < 2e-8);
            assert!((pair[1] as f64 - r * scale).abs() < 2e-8);
        }
    }
}
