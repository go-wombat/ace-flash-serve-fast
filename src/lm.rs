use crate::target::Target;
use anyhow::{Context, Result, anyhow, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Lm {
    target: Target,
    tokenizer: Tokenizer,
    context: usize,
    first: i32,
    last: i32,
    eos: i32,
    end: i32,
    think: i32,
}
impl Lm {
    pub fn open(root: &Path, depth: u8, context: usize, offload: bool) -> Result<Self> {
        ensure!((1..=3).contains(&depth), "invalid loop count");
        let dir = root.join("gguf");
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
        let special = |s: &str| {
            tokenizer
                .token_to_id(s)
                .map(|id| id as i32)
                .with_context(|| format!("missing special token {s}"))
        };
        let (first, last) = (special("<|00000|>")?, special("<|32767|>")?);
        ensure!(last - first == 32767, "incompatible music vocabulary");
        let (eos, end, think) = (
            special("<|endoftext|>")?,
            special("<|im_end|>")?,
            special("</think>")?,
        );
        let target = Target::open(&dir.join("lm-Q4_K_M.gguf"), depth, context, offload)?;
        Ok(Self {
            target,
            tokenizer,
            context,
            first,
            last,
            eos,
            end,
            think,
        })
    }
    pub fn park(&mut self) {
        self.target.park();
    }
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
    }

    fn sample(
        &mut self,
        prefix: &[i32],
        limit: usize,
        seed: u64,
        music: bool,
        mut emit: impl FnMut(i32, &mut Target) -> Result<()>,
    ) -> Result<Option<i32>> {
        ensure!(
            !prefix.is_empty() && prefix.len() + limit <= self.context,
            "prompt exceeds context"
        );
        let start = if music {
            self.eos.min(self.end).min(self.first)
        } else {
            0
        };
        let end = if music { self.last } else { self.first - 1 };
        let count = end - start + 1;
        // Repetition can only lower a logit. At most 50 distinct penalized IDs
        // plus the non-music gap can fall out of the original top candidates.
        let keep = if music {
            100 + 50 + self.first - start
        } else {
            30
        };
        if !prefix.starts_with(&self.target.prefix) || prefix.len() == self.target.prefix.len() {
            self.target.reset();
        }
        let offset = self.target.prefix.len();
        for chunk in prefix[offset..].chunks(128) {
            self.target.forward(chunk, start, count, keep)?;
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let mut history = Vec::with_capacity(limit);
        let mut candidates = Vec::with_capacity(keep as usize);
        for i in 0..limit {
            candidates.clear();
            for (&offset, &score) in self.target.selected.iter().zip(&self.target.logits) {
                let id = start + offset;
                if !score.is_finite()
                    || (music && id < self.first && id != self.eos && id != self.end)
                {
                    continue;
                }
                let mut score = score;
                if music {
                    for &prev in history.iter().rev().take(50) {
                        if id == prev {
                            score = if score < 0. { score * 1.2 } else { score / 1.2 };
                        }
                    }
                }
                candidates.push((id, score));
            }
            ensure!(!candidates.is_empty(), "no finite LM logits");
            let k = candidates.len().min(if music { 100 } else { 30 });
            let by_logit = |a: &(i32, f32), b: &(i32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if k < candidates.len() {
                candidates.select_nth_unstable_by(k, by_logit);
            }
            candidates.truncate(k);
            candidates.sort_unstable_by(by_logit);
            let max = candidates[0].1;
            let mut sum = 0.;
            for (_, v) in &mut candidates {
                *v = (*v - max).exp();
                sum += *v;
            }
            let cutoff = sum * if music { 0.95 } else { 0.9 };
            let mut mass = 0.;
            let mut nucleus = 0;
            for &(_, v) in &candidates {
                mass += v;
                nucleus += 1;
                if mass >= cutoff {
                    break;
                }
            }
            let mut draw = rng.random::<f32>() * mass;
            let choices = &candidates[..nucleus];
            let mut id = choices.last().unwrap().0;
            for &(token, p) in choices {
                draw -= p;
                if draw <= 0. {
                    id = token;
                    break;
                }
            }
            if id == self.eos || id == self.end || (!music && id == self.think) {
                return Ok(Some(id));
            }
            emit(id, &mut self.target)?;
            history.push(id);
            if i + 1 < limit {
                self.target.forward(&[id], start, count, keep)?;
            }
        }
        Ok(None)
    }
    pub fn plan(&mut self, prefix: &[i32], seed: u64) -> Result<String> {
        let mut ids = Vec::new();
        let stop = self.sample(prefix, 1024, seed, false, |id, _| {
            ids.push(id as u32);
            Ok(())
        })?;
        ensure!(
            stop == Some(self.think),
            "plan did not terminate with its expected marker"
        );
        ids.push(self.think as u32);
        self.tokenizer
            .decode(&ids, false)
            .map_err(|e| anyhow!("{e}"))
    }
    pub fn music(
        &mut self,
        prefix: &[i32],
        limit: usize,
        seed: u64,
        mut emit: impl FnMut(i32, &mut Target) -> Result<()>,
    ) -> Result<usize> {
        let first = self.first;
        let mut n = 0;
        self.sample(prefix, limit, seed, true, |id, target| {
            emit(id - first, target)?;
            n += 1;
            Ok(())
        })?;
        Ok(n)
    }
}
