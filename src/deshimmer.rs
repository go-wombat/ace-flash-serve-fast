//! Rust adaptation of Deshimmer's ShimmerStageRT and SwishRepairStageRT.
//! TheApeMachine/deshimmer 69753c0, MIT, see dist/licenses/Deshimmer.txt.
//! Only the repair delta is synthesized. ACE still handles the final level.

use anyhow::{Context, Result, ensure};
use hound::{WavReader, WavWriter};
use rustfft::{FftPlanner, num_complex::Complex32 as C};
use std::io::{Read, Seek, Write};

const N: usize = 2048;
const HOP: usize = N / 4;
const BINS: usize = N / 2 + 1;
const HZ: f32 = 48_000. / N as f32;
const EPS: f32 = 1e-12;
const LO: usize = (3200. / HZ).ceil() as usize;
const HI: usize = (14000. / HZ).floor() as usize;
const BAND: usize = HI - LO + 1;
const START: usize = (5100. / HZ).ceil() as usize;
const END: usize = (7200. / HZ).floor() as usize;
const WIDTH: usize = END - START + 1;
type Stereo = [C; 2];

fn ramp(x: f32, lo: f32, hi: f32) -> f32 {
    ((x - lo) / (hi - lo)).clamp(0., 1.)
}

// A median on log magnitudes needs only the middle order statistic, or
// the geometric mean of the middle two while the history is filling.
fn median(x: &mut [f32]) -> f32 {
    let n = x.len();
    let (low, mid, _) = x.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n.is_multiple_of(2) {
        (*mid * low.iter().copied().fold(0., f32::max)).sqrt()
    } else {
        *mid
    }
}

fn flatness(power: &[f32]) -> (f32, f32) {
    let mut sum = 0.;
    let mut logs = 0.;
    for &p in power {
        sum += p as f64;
        logs += (p as f64).ln();
    }
    let mean = sum / power.len() as f64 + EPS as f64;
    let flat = (logs / power.len() as f64).exp() / mean;
    (ramp(flat as f32, 0.25, 0.70), (10. * mean.log10()) as f32)
}

// Perceptual masking floor for the shimmer band. Keep the spreading weights
// for just these bins, with the same -70 dB cutoff as the real-time plugin.
struct Mask {
    first: usize,
    weights: Vec<f32>,
    floor: f32,
    previous: f32,
    taper: f32,
}

impl Mask {
    fn new(k: usize) -> Self {
        let bark = |f: f32| 13. * (0.00076 * f).atan() + 3.5 * (f / 7500.).powi(2).atan();
        let hz = k as f32 * HZ;
        let f = hz / 1000.;
        let ath = 3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3).powi(2)).exp() + 0.001 * f.powi(4);
        let edge = (hz - 5100.).min(7200. - hz).min(200.);
        let mut first = BINS;
        let mut weights = Vec::new();
        for j in 0..BINS {
            let d = bark(hz) - bark(j as f32 * HZ);
            let db = (10. * d).min(-25. * d) - 18.;
            if db >= -70. {
                first = first.min(j);
                weights.push(10f32.powf(db / 10.));
            }
        }
        Self {
            first,
            weights,
            previous: 0.,
            floor: 10f32.powf((ath - 96.) / 10.),
            taper: 0.5 - 0.5 * (std::f32::consts::PI * edge / 200.).cos(),
        }
    }

    fn update(&mut self, power: &[f32], decay: f32) {
        let spread = self
            .weights
            .iter()
            .zip(&power[self.first..])
            .map(|(w, p)| w * p)
            .sum::<f32>();
        self.previous = spread.max(self.floor).max(decay * self.previous);
    }
}

// Shimmer suppression uses one stereo-linked gain. A burst across many bins,
// a pitched note, or a drum attack reduces the depth of the correction.
fn suppress(mag: &[f32], power: &[f32], mask: &[Mask], spectrum: &mut [Stereo], attack: f32) {
    const THRESHOLD: f32 = 6.5;
    let noise = flatness(&power[START..=END]).0;
    if noise == 0. || attack == 1. {
        return;
    }
    let band = &mag[START..=END];
    let mut excess = [0.; WIDTH];
    let mut peaks = 0;
    for (i, value) in excess.iter_mut().enumerate() {
        let mut neighbors: [f32; 9] =
            std::array::from_fn(|j| band[(i + j).saturating_sub(4).min(WIDTH - 1)]);
        *value = 20. * ((band[i] + EPS) / (median(&mut neighbors) + EPS)).log10() - THRESHOLD;
        peaks += usize::from(*value > 0.);
    }
    let narrow = 1. - ramp(peaks as f32 / WIDTH as f32, 0.02, 0.15);
    let depth = noise * (1. - attack) * narrow;
    for (i, db) in excess.into_iter().enumerate() {
        if db <= 0. {
            continue;
        }
        let k = START + i;
        let repair = depth * mask[i].taper * (db / THRESHOLD).min(1.);
        let gain = 1. - repair * (1. - 10f32.powf(-db / 20.));
        let floor = (mask[i].previous / (power[k] + EPS)).sqrt();
        let gain = gain.max(floor).clamp(0.25118864, 1.); // 12 dB cap
        for z in &mut spectrum[k - LO] {
            *z *= gain;
        }
    }
}

#[derive(Default)]
struct History {
    last: C,
    magnitude: [f32; 15],
    weighted: [Stereo; 7],
}

fn unit(x: C) -> C {
    x / (x.norm() + EPS)
}

// Causal HPSS and phase repair. Phase instability is measured relative to
// this frame's quartiles. Only update phase here, retaining both magnitudes.
fn repair_phase(
    frame: usize,
    spectrum: &mut [Stereo],
    mag: &[f32],
    history: &mut [History],
    attack: f32,
) {
    let mut instability = [0.; BAND];
    let mut units = [[C::default(); 2]; BAND];
    let mut previous = C::default();
    for (i, (&pair, h)) in spectrum.iter().zip(history.iter_mut()).enumerate() {
        let mid = pair[0] + pair[1];
        // A missing neighbor has no phase. atan2 on signed zeros can return pi.
        let time = if frame == 0 {
            0.
        } else {
            (mid * h.last.conj()).arg().abs()
        };
        let freq = if i == 0 {
            0.
        } else {
            (mid * previous.conj()).arg().abs()
        };
        instability[i] = time + 0.65 * freq;
        previous = mid;
        h.last = mid;
        h.magnitude[frame % 15] = mag[i + LO];
        h.weighted[frame % 7] = pair.map(|z| z * mag[i + LO]);
        units[i] = pair.map(unit);
    }
    let mut sorted = instability;
    let low = *sorted.select_nth_unstable_by(BAND / 4, f32::total_cmp).1;
    let high = *sorted
        .select_nth_unstable_by(BAND * 3 / 4, f32::total_cmp)
        .1;
    let mut depth = [0.; BAND];
    for (i, h) in history.iter().enumerate() {
        let unstable = ramp(instability[i], low, high.max(low + 0.04));
        if unstable == 0. {
            continue;
        }
        let mut past = h.magnitude;
        let mut neighbors = [0.; 17];
        neighbors.copy_from_slice(&mag[i + LO - 8..=i + LO + 8]);
        let harmonic = median(&mut past[..(frame + 1).clamp(3, 15)]).powi(2);
        let percussive = median(&mut neighbors).powi(2);
        let mh = harmonic / (harmonic + percussive + EPS);
        depth[i] = 0.45 * unstable * (1. - 0.85 * attack) * mh * (1. - 0.45 * mh);
        for (c, u) in units[i].iter_mut().enumerate() {
            let dir = unit(h.weighted.iter().map(|z| z[c]).sum());
            *u = unit(*u + (dir - *u) * (0.55 * depth[i]));
        }
    }
    for i in 0..BAND {
        if depth[i] == 0. {
            continue;
        }
        let mut sum = [C::default(); 2];
        for j in i..i + 5 {
            let k = j.saturating_sub(2).min(BAND - 1);
            let weight = mag[k + LO] * spectrum[k][0].norm();
            for (s, u) in sum.iter_mut().zip(units[k]) {
                *s += u * weight;
            }
        }
        for (c, z) in spectrum[i].iter_mut().enumerate() {
            let u = units[i][c];
            *z = unit(u + (unit(sum[c]) - u) * (0.30 * depth[i])) * z.norm();
        }
    }
}

pub fn process(
    input: &mut WavReader<impl Read>,
    output: &mut WavWriter<impl Write + Seek>,
    mix: u8,
) -> Result<()> {
    ensure!(mix <= 100, "deshimmer must be in 0..=100");
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(N);
    let inverse = planner.plan_fft_inverse(N);
    let mut scratch = vec![
        C::default();
        forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len())
    ];
    let window: Vec<_> = (0..N)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos())
        .collect();
    let mut mask: Vec<_> = (START..=END).map(Mask::new).collect();
    let mut history: Vec<_> = (0..BAND).map(|_| History::default()).collect();
    let mut prev_db = None;
    let mut dry = vec![C::default(); N];
    let mut delta = dry.clone();
    let mut fft = dry.clone();
    let mut mag = [0.; BINS];
    let mut power = [0.; BINS];
    let mut orig = [[C::default(); 2]; BAND];
    let length = input.duration() as usize;
    let mut samples = input.samples::<f32>();
    // Four squared periodic Hann windows sum to 1.5. Prime and drain three
    // hops of zeros so even partial first and last hops have full coverage.
    let scale = mix as f32 / (100. * 1.5 * N as f32);
    let decay = (-(HOP as f32) / (48000. * 0.015)).exp();
    for frame in 0..length.div_ceil(HOP) + 3 {
        dry.copy_within(HOP.., 0);
        for (i, x) in dry[N - HOP..].iter_mut().enumerate() {
            *x = if frame * HOP + i < length {
                let l = samples.next().context("missing left sample")??;
                let r = samples.next().context("missing right sample")??;
                ensure!(l.is_finite() && r.is_finite(), "non-finite decoder PCM");
                C::new(l, r)
            } else {
                C::default()
            };
        }
        for ((z, x), w) in fft.iter_mut().zip(&dry).zip(&window) {
            *z = *x * w;
        }
        forward.process_with_scratch(&mut fft, &mut scratch);
        // Pack L+iR into one transform. Recover each channel before measuring
        // magnitudes, so anti-phase stereo material cannot cancel the detector.
        for k in 0..BINS {
            let a = fft[k];
            let b = fft[(N - k) % N].conj();
            let pair = [(a + b) * 0.5, (a - b) * C::new(0., -0.5)];
            mag[k] = (pair[0].norm() + pair[1].norm()) * (2. / N as f32);
            power[k] = mag[k] * mag[k] + EPS;
            if (LO..=HI).contains(&k) {
                orig[k - LO] = pair;
            }
        }
        let (flat, db) = flatness(&power);
        let attack = ramp(db - prev_db.unwrap_or(db), 6., 14.);
        prev_db = Some(db);
        for m in &mut mask {
            m.update(&power, decay * flat);
        }
        let mut repaired = orig;
        suppress(&mag, &power, &mask, &mut repaired, attack);
        repair_phase(frame, &mut repaired, &mag, &mut history, attack);
        fft.fill(C::default());
        for (i, [l, r]) in repaired.iter().enumerate() {
            let left = *l - orig[i][0];
            let right = *r - orig[i][1];
            fft[LO + i] = left + C::i() * right;
            fft[N - LO - i] = left.conj() + C::i() * right.conj();
        }
        inverse.process_with_scratch(&mut fft, &mut scratch);
        for ((sum, z), w) in delta.iter_mut().zip(&fft).zip(&window) {
            *sum += *z * (scale * w);
        }
        if frame >= 3 {
            let count = (length - (frame - 3) * HOP).min(HOP);
            for i in 0..count {
                let x = dry[i] + delta[i];
                output.write_sample(x.re)?;
                output.write_sample(x.im)?;
            }
        }
        delta.copy_within(HOP.., 0);
        delta[N - HOP..].fill(C::default());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::RAW;
    use std::io::Cursor;

    #[test]
    fn cuts_isolated_peaks_but_protects_attacks() {
        let mask: Vec<_> = (START..=END).map(Mask::new).collect();
        let k = (START + END) / 2;
        let mut mag = [0.01; BINS];
        mag[k] = 0.05;
        let power = mag.map(|m| m * m);
        let dry = [[C::new(0.05, 0.), C::new(0., -0.05)]; BAND];
        let mut wet = dry;
        suppress(&mag, &power, &mask, &mut wet, 1.);
        assert_eq!(wet, dry);
        suppress(&mag, &power, &mask, &mut wet, 0.);
        let [l, r] = wet[k - LO];
        assert!((0.012..0.03).contains(&l.re));
        assert_eq!(l.re, -r.im);
        assert_eq!(wet[k - LO + 1], dry[k - LO + 1]);
    }

    fn filter(input: &[f32], mix: u8) -> Result<Vec<f32>> {
        let mut src = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(&mut src, RAW)?;
        for &s in input {
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        src.rewind()?;
        let mut dst = Cursor::new(Vec::new());
        let mut out = WavWriter::new(&mut dst, RAW)?;
        process(&mut WavReader::new(src)?, &mut out, mix)?;
        out.finalize()?;
        dst.rewind()?;
        Ok(WavReader::new(dst)?
            .into_samples::<f32>()
            .collect::<hound::Result<_>>()?)
    }

    #[test]
    fn preserves_timing_and_blends_stereo_delta() -> Result<()> {
        let input: Vec<_> = (0..2 * (N * 4 + 39))
            .map(|i| ((i * 197 % 1031) as f32 * 0.43).sin() * 0.5)
            .collect();
        let full = filter(&input, 100)?;
        let half = filter(&input, 50)?;
        assert_eq!(input.len(), full.len());
        assert_eq!(input.len(), half.len());
        assert!(input.iter().zip(&full).any(|(x, y)| (x - y).abs() > 1e-4));
        for ((x, y), z) in input.iter().zip(full).zip(half) {
            assert!((z - (x + y) * 0.5).abs() < 1e-6);
        }
        assert_eq!(filter(&[0.; 16], 100)?, [0.; 16]);
        assert!(filter(&[0., f32::NAN], 100).is_err());
        Ok(())
    }
}
