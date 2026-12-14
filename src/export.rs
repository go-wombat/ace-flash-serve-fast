//! Rust port of ACE Music V1 Flash's acemusic/audio_output.py (Apache-2.0).
//! Read the decoder recording twice so the working set stays small for long songs.

use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::Path;
use std::time::Instant;

pub const RAW: WavSpec = WavSpec {
    channels: 2,
    sample_rate: 48_000,
    bits_per_sample: 32,
    sample_format: SampleFormat::Float,
};

pub fn save(input: &Path, output: &Path, mix: u8) -> Result<()> {
    let tmp = master(input, output, mix)?;
    tmp.persist_noclobber(output)
        .context("could not save 24-bit WAV")?;
    Ok(())
}

pub fn master(input: &Path, output: &Path, mix: u8) -> Result<tempfile::NamedTempFile> {
    ensure!(
        !output.exists(),
        "output already exists: {}",
        output.display()
    );
    let mut wav = WavReader::open(input)?;
    ensure!(wav.spec() == RAW, "expected 48 kHz stereo float32 WAV");
    if mix > 0 {
        let start = Instant::now();
        let mut file = tempfile::tempfile_in(super::parent(output))?;
        let mut writer = hound::WavWriter::new(BufWriter::new(&mut file), RAW)?;
        super::deshimmer::process(&mut wav, &mut writer, mix)?;
        writer.finalize()?;
        file.rewind()?;
        wav = WavReader::new(BufReader::new(file))?;
        eprintln!("Deshimmer {mix}% | {:.2}s", start.elapsed().as_secs_f64());
    }
    let start = Instant::now();
    let mut tmp = tempfile::NamedTempFile::new_in(super::parent(output))?;
    let gain = render(&mut wav, BufWriter::new(tmp.as_file_mut()))?;
    eprintln!(
        "ACE 24-bit WAV | gain {:+.2} dB | export {:.2}s",
        20. * gain.log10(),
        start.elapsed().as_secs_f64()
    );
    Ok(tmp)
}

const HOP: usize = 4800;
const TARGET_LUFS: f64 = -16.0;

// BS.1770 K-weighting at 48 kHz. Each channel keeps both biquad states
// continuously across the 100 ms hops, including quiet passages.
const SECTIONS: [[f64; 5]; 2] = [
    [
        1.53512485958697,
        -2.69169618940638,
        1.19839281085285,
        -1.69065929318241,
        0.73248077421585,
    ],
    [1., -2., 1., -1.99004745483398, 0.99007225036621],
];

fn track_gain(wav: &mut WavReader<impl Read>) -> Result<f32> {
    let frames = wav.duration() as usize;
    let mut state = [[[0.; 2]; 2]; 2];
    let mut energies = Vec::with_capacity(frames / HOP + 4);
    let mut power = 0.;
    let mut samples = wav.samples::<f32>();
    for i in 0..frames {
        let mut stereo = 0.;
        for channel in &mut state {
            let mut x = samples.next().context("missing PCM")?? as f64;
            ensure!(x.is_finite(), "non-finite decoder PCM");
            for ([s0, s1], [b0, b1, b2, a1, a2]) in channel.iter_mut().zip(SECTIONS) {
                let y = b0 * x + *s0;
                *s0 = b1 * x - a1 * y + *s1;
                *s1 = b2 * x - a2 * y;
                x = y;
            }
            stereo += x * x;
        }
        power += stereo;
        if (i + 1) % HOP == 0 {
            energies.push(power / HOP as f64);
            power = 0.;
        }
    }
    // ACE pads tracks shorter than 400 ms and ignores a partial final hop otherwise.
    if frames < 4 * HOP {
        energies.push(power / HOP as f64);
        energies.resize(4, 0.);
    }
    let floor = 10_f64.powf((-70. + 0.691) / 10.);
    let mut blocks: Vec<_> = energies
        .windows(4)
        .map(|w| w.iter().sum::<f64>() * 0.25)
        .filter(|&p| p > floor)
        .collect();
    if blocks.is_empty() {
        return Ok(1.);
    }
    let mean = |p: &[f64]| p.iter().sum::<f64>() / p.len() as f64;
    let gate = mean(&blocks) * 0.1;
    blocks.retain(|&p| p >= gate);
    let loudness = -0.691 + 10. * mean(&blocks).log10();
    Ok(10_f64.powf((TARGET_LUFS - loudness) / 20.) as f32)
}

const RADIUS: usize = 135;
const PAD: usize = RADIUS.div_ceil(4);
const CONTEXT: usize = 70;
const TILE: usize = 2048;

fn filter() -> [f32; 2 * RADIUS + 1] {
    use std::f64::consts::PI;
    std::array::from_fn(|i| {
        let x = (i as f64 - RADIUS as f64) * (0.95 / 4.);
        let sinc = if x == 0. {
            1.
        } else {
            (PI * x).sin() / (PI * x)
        };
        (sinc * (x.clamp(-32., 32.) * PI / 64.).cos().powi(2) * (0.95 / 4.)) as f32
    })
}

fn add_tap(dest: &mut [f32], source: &[f32], tap: f32) {
    for (y, x) in dest.iter_mut().zip(source) {
        *y += x * tap;
    }
}

fn soft_clip(samples: &mut [f32]) {
    let ceiling = 10_f64.powf(-0.01 / 20.);
    let knee = 10_f64.powf(-2. / 20.);
    let room = (ceiling - knee) as f32;
    for x in samples {
        if x.abs() > knee as f32 {
            *x = (ceiling as f32 - room * (-(x.abs() - knee as f32) / room).exp()).copysign(*x);
        }
    }
}

// The reference writer uses classic PCM rather than a WAVE_FORMAT_EXTENSIBLE header.
fn pcm24_header(out: &mut impl Write, frames: u32) -> std::io::Result<()> {
    let bytes = frames * 6;
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt \x10\0\0\0\x01\0\x02\0")?;
    out.write_all(&RAW.sample_rate.to_le_bytes())?;
    out.write_all(&(RAW.sample_rate * 6).to_le_bytes())?;
    out.write_all(b"\x06\0\x18\0data")?;
    out.write_all(&bytes.to_le_bytes())
}

// Both FIR passes are centered. Store the four phases separately so each tap
// can operate on consecutive stereo samples in the same order as upfirdn.
fn render(wav: &mut WavReader<impl Read + Seek>, mut out: impl Write) -> Result<f32> {
    let gain = track_gain(wav)?;
    let frames = wav.duration() as usize;
    pcm24_header(&mut out, wav.duration())?;
    let fir = filter();
    let size = 2 * (TILE + 2 * (CONTEXT + PAD));
    let mut input = vec![0.; size];
    let mut up = [(); 4].map(|_| vec![0.; size]);
    let mut output = vec![0.; 2 * TILE];
    for start in (0..frames).step_by(TILE) {
        let end = (start + TILE).min(frames);
        let left = start.saturating_sub(CONTEXT);
        let right = (end + CONTEXT).min(frames);
        let active = 2 * PAD..2 * (PAD + right - left);
        input.fill(0.);
        wav.seek(left as u32)?;
        for (x, s) in input[active.clone()].iter_mut().zip(wav.samples::<f32>()) {
            *x = s? * gain;
        }
        for (phase, plane) in up.iter_mut().enumerate() {
            plane.fill(0.);
            let active = &mut plane[active.clone()];
            // A tap contributes only where the upsampled position is divisible by four.
            for (i, &tap) in fir.iter().enumerate() {
                let offset = i + phase + 4 * PAD - RADIUS;
                if offset.is_multiple_of(4) {
                    add_tap(active, &input[2 * (offset / 4)..], tap * 4.);
                }
            }
            soft_clip(active);
        }
        let block = &mut output[..2 * (end - start)];
        block.fill(0.);
        for (i, &tap) in fir.iter().enumerate() {
            let offset = 4 * (PAD + start - left) + i - RADIUS;
            add_tap(block, &up[offset % 4][2 * (offset / 4)..], tap);
        }
        for &sample in block.iter() {
            let pcm = (sample * 8_388_608.)
                .round_ties_even()
                .clamp(-8_388_608., 8_388_607.) as i32;
            out.write_all(&pcm.to_le_bytes()[..3])?;
        }
    }
    out.flush()?;
    Ok(gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn recording(samples: &[[f32; 2]]) -> Result<WavReader<Cursor<Vec<u8>>>> {
        let mut data = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut data, RAW)?;
        for &sample in samples.as_flattened() {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        data.set_position(0);
        Ok(WavReader::new(data)?)
    }

    #[test]
    fn short_stereo_export_matches_ace_across_tile_boundary() -> Result<()> {
        let mut samples = vec![[0., 0.]; 2049];
        samples[0] = [0.5, -0.5];
        samples[2047] = [1.2, -2.];
        samples[2048] = [0.25, 1.3];
        let mut wav = Vec::new();
        let gain = render(&mut recording(&samples)?, &mut wav)?;
        // Reference values from ACE audio_output.write_wav with SciPy 1.18.
        assert_eq!(gain, 5.453469);
        let mut reader = WavReader::new(Cursor::new(wav))?;
        assert_eq!(reader.duration(), 2049);
        assert_eq!(
            reader.spec(),
            WavSpec {
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
                ..RAW
            }
        );
        let pcm: Vec<_> = reader.samples::<i32>().collect::<hound::Result<_>>()?;
        for (frame, left, right) in [
            (0, 6682458, -6682458),
            (1, 1633839, -1633839),
            (2046, -1591643, 1940920),
            (2047, 8388607, -8388608),
            (2048, 3077210, 8388607),
        ] {
            for (actual, expected) in pcm[frame * 2..].iter().zip([left, right]) {
                assert!(
                    actual.abs_diff(expected) <= 3,
                    "frame {frame}: {actual} vs {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn relative_gate_excludes_quiet_tail_and_incomplete_hop() -> Result<()> {
        let mut frames = vec![[0.; 2]; HOP * 14 + 25];
        for (i, frame) in frames.iter_mut().enumerate() {
            let level = if i < 5 * HOP { 0.125 } else { 0.0025 };
            frame[0] = if i % 48 < 24 { level } else { -level };
            if i >= 14 * HOP {
                frame[1] = 1.25;
            }
        }
        assert_eq!(track_gain(&mut recording(&frames)?)?, 1.3779299);
        Ok(())
    }

    #[test]
    fn silence_stays_silent_and_invalid_pcm_is_rejected() -> Result<()> {
        let mut wav = Vec::new();
        assert_eq!(render(&mut recording(&[[0., 0.]; 10])?, &mut wav)?, 1.);
        assert_eq!(wav[44..], [0; 60]);
        for s in [f32::NAN, f32::INFINITY] {
            assert!(track_gain(&mut recording(&[[0., s]])?).is_err());
        }
        Ok(())
    }
}
