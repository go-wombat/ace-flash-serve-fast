//! Versioned replay file. Little-endian header length, UTF-8 YAML,
//! one u16 per music frame and a checksum over the complete payload.
use crate::{
    Sampler, StopReason,
    retake::{MusicContext, Splice},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"ACEFLAS1";
const MAX_BYTES: usize = 512 * 1024;

/// A finished music sequence with its exact DiT conditioning and export mix.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Take {
    pub(crate) language: String,
    pub(crate) dit_caption: String,
    pub(crate) voice: Option<String>,
    pub(crate) metas: String,
    pub(crate) lyric: String,
    pub(crate) seed: u64,
    pub(crate) steps: u8,
    /// Keep the YuE2 solver budget separate so an ACE take can move both ways.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) yue2_steps: Option<u8>,
    pub(crate) sampler: Sampler,
    pub(crate) whole_song: bool,
    pub(crate) stop_reason: StopReason,
    /// Deshimmer percentage for 24-bit WAV, or None for raw float.
    pub mix: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) context: Option<MusicContext>,
    /// Exact PCM selection and checksum of the original WAV for an edited take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splice: Option<Splice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wav_checksum: Option<u64>,
    #[serde(skip)]
    pub(crate) ids: Vec<i32>,
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

impl Take {
    pub fn frames(&self) -> usize {
        self.ids.len()
    }

    fn validate(&self) -> Result<()> {
        if let Some(context) = &self.context {
            context.validate()?;
        }
        if let Some(edit) = &self.splice {
            edit.validate(self.frames())?;
        }
        ensure!(
            (2..=15000).contains(&self.ids.len())
                && self.ids.iter().all(|i| (0..32768).contains(i)),
            "invalid music tokens"
        );
        ensure!(
            (1..=100).contains(&self.steps)
                && self.yue2_steps.is_none_or(|n| (1..=100).contains(&n))
                && self.mix.is_none_or(|m| m <= 100),
            "invalid render settings"
        );
        ensure!(
            !self.lyric.is_empty() && !self.metas.is_empty(),
            "missing DiT conditioning"
        );
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            (24..=MAX_BYTES).contains(&bytes.len()) && bytes.starts_with(MAGIC),
            "invalid ACE replay file or version"
        );
        let (payload, sum) = bytes.split_at(bytes.len() - 8);
        ensure!(
            checksum(payload).to_le_bytes() == sum,
            "damaged ACE replay file"
        );
        let len = u32::from_le_bytes(payload[8..12].try_into()?) as usize;
        let (header, codes) = payload[12..]
            .split_at_checked(len)
            .context("invalid replay header length")?;
        ensure!(codes.len().is_multiple_of(2), "truncated music token");
        let mut take: Self = serde_yaml_ng::from_slice(header)?;
        take.ids = codes
            .chunks_exact(2)
            .map(|p| i32::from(u16::from_le_bytes([p[0], p[1]])))
            .collect();
        take.validate()?;
        Ok(take)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let header = serde_yaml_ng::to_string(self)?;
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&u32::try_from(header.len())?.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for &id in &self.ids {
            bytes.extend_from_slice(&(id as u16).to_le_bytes());
        }
        bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
        ensure!(bytes.len() <= MAX_BYTES, "replay file too large");
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        tmp.write_all(&bytes)?;
        tmp.persist_noclobber(path)
            .context("could not save replay file")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_detects_damage_and_never_overwrites() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("demo.ace");
        let mut take = Take {
            language: "uk".into(),
            dit_caption: "rock".into(),
            voice: None,
            metas: "- bpm: 105\n".into(),
            lyric: "Сонце\n".into(),
            seed: u64::MAX,
            steps: 16,
            yue2_steps: None,
            sampler: Sampler::Euler,
            whole_song: true,
            stop_reason: StopReason::EndToken,
            mix: Some(70),
            context: None,
            splice: None,
            wav_checksum: None,
            ids: vec![0, 123, 32767],
        };
        take.save(&path)?;
        assert!(take.save(&path).is_err());
        let copy = Take::load(&path)?;
        assert_eq!(copy.ids, take.ids);
        assert_eq!(copy.seed, take.seed);
        assert_eq!(copy.yue2_steps, None);
        let hybrid = dir.path().join("hybrid.ace");
        take.yue2_steps = Some(32);
        take.save(&hybrid)?;
        let copy = Take::load(&hybrid)?;
        assert_eq!(copy.steps, 16);
        assert_eq!(copy.yue2_steps, Some(32));
        assert_eq!(copy.lyric, take.lyric);
        assert_eq!(copy.mix, take.mix);
        assert!(copy.whole_song);
        let mut bytes = std::fs::read(&path)?;
        let n = bytes.len();
        bytes[n - 9] ^= 1;
        std::fs::write(&path, bytes)?;
        assert!(Take::load(&path).is_err());
        Ok(())
    }
}
