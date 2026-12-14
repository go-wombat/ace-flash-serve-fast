//! Copy original mastered PCM on both sides of the edit, including the WAV
//! header. Read only the two transition regions into RAM.
use ace_flash::Splice;
use anyhow::{Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub fn checksum(file: &mut File) -> Result<u64> {
    file.rewind()?;
    let mut buf = [0u8; 65536];
    let mut hash = 0xcbf29ce484222325u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    Ok(hash)
}

pub struct Source {
    file: File,
    header: u64,
    width: usize,
    pub checksum: u64,
}

impl Source {
    pub fn open(path: &Path, frames: usize, raw: bool) -> Result<Self> {
        let mut file = File::open(path)?;
        let wav = WavReader::new(&mut file)?;
        let (spec, width) = if raw {
            (crate::export::RAW, 4)
        } else {
            (
                WavSpec {
                    sample_format: SampleFormat::Int,
                    bits_per_sample: 24,
                    ..crate::export::RAW
                },
                3,
            )
        };
        ensure!(
            wav.spec() == spec && wav.duration() as usize == frames * 1920,
            "source WAV must match the take duration and 48 kHz stereo export format"
        );
        let header = file.stream_position()?;
        ensure!(
            file.metadata()?.len() == header + (frames * 1920 * 2 * width) as u64,
            "use the original ACE WAV without extra chunks"
        );
        let checksum = checksum(&mut file)?;
        Ok(Self {
            file,
            header,
            width,
            checksum,
        })
    }

    pub fn apply(mut self, dst: &mut File, edit: Splice) -> Result<()> {
        ensure!(
            self.checksum == edit.source_checksum,
            "wrong original WAV for this retake"
        );
        let length = self.file.metadata()?.len();
        let stride = self.width * 2;
        let a = self.header + (edit.start * stride) as u64;
        let b = self.header + (edit.end * stride) as u64;
        ensure!(
            dst.metadata()?.len() == length && a < b && b <= length,
            "incompatible retake WAV"
        );
        self.file.rewind()?;
        dst.rewind()?;
        ensure!(
            io::copy(&mut (&mut self.file).take(a), dst)? == a,
            "truncated source"
        );
        let n = 1920.min((edit.end - edit.start) / 2);
        if edit.start > 0 {
            self.fade(dst, a, n, false)?;
        }
        if b < length {
            self.fade(dst, b - (n * stride) as u64, n, true)?;
            ensure!(
                io::copy(&mut self.file, dst)? == length - b,
                "truncated source"
            );
        }
        Ok(())
    }

    fn fade(&mut self, dst: &mut File, at: u64, n: usize, reverse: bool) -> Result<()> {
        self.file.seek(SeekFrom::Start(at))?;
        dst.seek(SeekFrom::Start(at))?;
        let mut old = vec![0u8; n * self.width * 2];
        let mut new = vec![0u8; old.len()];
        self.file.read_exact(&mut old)?;
        dst.read_exact(&mut new)?;
        for (i, (x, y)) in old
            .chunks_exact(self.width)
            .zip(new.chunks_exact_mut(self.width))
            .enumerate()
        {
            let frame = if reverse { n - 1 - i / 2 } else { i / 2 };
            if frame == 0 {
                y.copy_from_slice(x);
                continue;
            }
            if frame == n - 1 {
                continue;
            }
            let w = (frame as f64 * std::f64::consts::FRAC_PI_2 / (n - 1) as f64)
                .sin()
                .powi(2);
            if self.width == 3 {
                let pcm = |s: &[u8]| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f64;
                let val = (pcm(x) * (1. - w) + pcm(y) * w).round() as i32;
                y.copy_from_slice(&val.to_le_bytes()[..3]);
            } else {
                let a = f32::from_le_bytes(x.try_into()?);
                let b = f32::from_le_bytes((&*y).try_into()?);
                let val = (a as f64 * (1. - w) + b as f64 * w) as f32;
                ensure!(val.is_finite(), "non-finite sample at retake boundary");
                y.copy_from_slice(&val.to_le_bytes());
            }
        }
        dst.seek(SeekFrom::Start(at))?;
        dst.write_all(&new)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_splice_for_stereo_including_tracks_edges() -> Result<()> {
        for width in [3, 4] {
            for (start, end) in [(0, 4000), (1963, 5967), (3000, 7680), (0, 7680)] {
                let mut src = tempfile::tempfile()?;
                let mut dst = tempfile::tempfile()?;
                let stride = 2 * width;
                let mut before = vec![65u8; 44];
                let mut after = vec![65u8; 44];
                for _ in 0..7680 {
                    for sign in [1, -1] {
                        for (v, file) in [(1, &mut before), (-1, &mut after)] {
                            let s = sign * v;
                            if width == 3 {
                                file.extend_from_slice(&(s * 90000_i32).to_le_bytes()[..3]);
                            } else {
                                file.extend_from_slice(&(s as f32 * 0.25).to_le_bytes());
                            }
                        }
                    }
                }
                src.write_all(&before)?;
                dst.write_all(&after)?;
                let sum = checksum(&mut src)?;
                let source = Source {
                    file: src,
                    width,
                    header: 44,
                    checksum: sum,
                };
                source.apply(
                    &mut dst,
                    Splice {
                        start,
                        end,
                        source_checksum: sum,
                    },
                )?;
                let mut result = Vec::new();
                dst.rewind()?;
                dst.read_to_end(&mut result)?;
                let a = 44 + start * stride;
                let b = 44 + end * stride;
                assert_eq!(&result[..a], &before[..a]);
                assert_eq!(&result[b..], &before[b..]);
                assert_eq!(
                    &result[a + 1920 * stride..b - 1920 * stride],
                    &after[a + 1920 * stride..b - 1920 * stride]
                );
                if start > 0 {
                    assert_eq!(&result[a..a + stride], &before[a..a + stride]);
                }
                if end < 7680 {
                    assert_eq!(&result[b - stride..b], &before[b - stride..b]);
                }
            }
        }
        Ok(())
    }
}
