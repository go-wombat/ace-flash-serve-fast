use crate::{DSpark, StageSampling, StopReason, target::Target};
use anyhow::{Context, Result, anyhow, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Plan,
    Score,
    Music,
    // Number of music tokens already supplied at the end of the prefix.
    Retake(usize),
}

const SCORE_END: &str = "</abc>";

pub struct Lm {
    target: Target,
    draft: Option<(DSpark, PathBuf)>,
    tokenizer: Arc<Tokenizer>,
    context: usize,
    first: i32,
    last: i32,
    eos: i32,
    end: i32,
    think: i32,
}
impl Lm {
    pub fn open(
        root: &Path,
        depth: u8,
        context: usize,
        offload: bool,
        tokenizer: Arc<Tokenizer>,
    ) -> Result<Self> {
        ensure!((1..=3).contains(&depth), "invalid loop count");
        let dir = root.join("gguf");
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
            draft: None,
            tokenizer,
            context,
            first,
            last,
            eos,
            end,
            think,
        })
    }
    pub fn enable_dspark(&mut self, weights: &Path, mode: DSpark) -> Result<()> {
        self.target.enable_dspark(weights)?;
        self.draft = Some((mode, weights.to_owned()));
        Ok(())
    }
    pub fn park(&mut self) {
        self.target.park();
    }
    fn sample(
        &mut self,
        prefix: &[i32],
        limit: usize,
        seed: u64,
        stage: Stage,
        sampling: StageSampling,
        mut emit: impl FnMut(i32, &mut Target) -> Result<()>,
    ) -> Result<Option<i32>> {
        ensure!(
            !prefix.is_empty() && prefix.len() + limit <= self.context,
            "prompt exceeds context"
        );
        let music = matches!(stage, Stage::Music | Stage::Retake(_));
        // ACE's score uses ordinary text only, including the multi-token closing tag.
        let (start, end, top_k, top_p, temperature, penalty, window) = match stage {
            Stage::Plan => (0, self.first - 1, 30, 0.9, 1.0, 1.0, 0),
            Stage::Score => (0, self.eos - 1, 30, 0.9, 0.7, 1.005, 100),
            Stage::Music | Stage::Retake(_) => (
                self.eos.min(self.end).min(self.first),
                self.last,
                100,
                0.95,
                1.0,
                1.2,
                50,
            ),
        };
        let top_k = sampling.top_k.unwrap_or(top_k);
        let top_p = sampling.top_p.unwrap_or(top_p);
        let temperature = sampling.temperature.unwrap_or(temperature);
        let penalty = sampling.penalty.unwrap_or(penalty);
        let window = sampling.window.unwrap_or(window);
        let count = end - start + 1;
        // Keep enough candidates for every penalized ID and the non-music gap.
        let keep = (top_k + window) as i32 + if music { self.first - start } else { 0 };
        if !prefix.starts_with(&self.target.prefix) || prefix.len() == self.target.prefix.len() {
            self.target.reset();
        }
        let offset = self.target.prefix.len();
        for chunk in prefix[offset..].chunks(128) {
            self.target.forward(chunk, start, count, keep)?;
        }
        let mut rng = StdRng::seed_from_u64(seed);
        // A retake must fill exactly the hole even if EOS has high probability.
        // Include the retained codes in the penalty window, never emit them twice.
        let fixed = matches!(stage, Stage::Retake(_));
        let retained = match stage {
            Stage::Retake(n) => n.min(window),
            _ => 0,
        };
        let limit = limit + retained;
        let mut history = Vec::with_capacity(limit);
        history.extend_from_slice(&prefix[prefix.len() - retained..]);
        let mut candidates = Vec::with_capacity(keep as usize);
        // Speculation never draws from the target RNG. Only committed output
        // advances the same nucleus sampler used for one-token decoding.
        let mut sample_row = |target: &Target, row: usize, history: &[i32]| -> Result<i32> {
            candidates.clear();
            let from = row * keep as usize;
            let ids = &target.selected[from..from + keep as usize];
            for (&offset, &score) in ids.iter().zip(&target.logits[from..]) {
                let id = start + offset;
                if !score.is_finite()
                    || (music && id < self.first && (fixed || (id != self.eos && id != self.end)))
                {
                    continue;
                }
                let mut score = score;
                for &prev in history.iter().rev().take(window) {
                    if id == prev {
                        score = if score < 0. {
                            score * penalty
                        } else {
                            score / penalty
                        };
                    }
                }
                candidates.push((id, score));
            }
            ensure!(!candidates.is_empty(), "no finite LM logits");
            let k = candidates.len().min(top_k);
            let by_logit = |a: &(i32, f32), b: &(i32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if k < candidates.len() {
                candidates.select_nth_unstable_by(k, by_logit);
            }
            candidates.truncate(k);
            candidates.sort_unstable_by(by_logit);
            let max = candidates[0].1;
            let mut sum = 0.;
            for (_, v) in &mut candidates {
                *v = ((*v - max) / temperature).exp();
                sum += *v;
            }
            let cutoff = sum * top_p;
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
            Ok(id)
        };
        let speculate = music && self.target.has_dspark();
        let adaptive = matches!(self.draft, Some((DSpark::Auto, _)));
        let mut block = [0; 3];
        let mut rows = 1;
        let mut rounds = 0usize;
        let mut accepted = 0;
        let mut proposed = 0;
        let mut stop = None;
        let mut width = if speculate { 2 } else { 1 };
        let mut hits = 0;
        while history.len() < limit {
            let from = history.len();
            for row in 0..rows {
                let id = sample_row(&self.target, row, &history)?;
                if id == self.eos || id == self.end || (stage == Stage::Plan && id == self.think) {
                    stop = Some(id);
                    break;
                }
                history.push(id);
                if row + 1 == rows || id != block[row + 1] {
                    break;
                }
                accepted += 1;
                hits += 1;
            }
            // The input anchor is always valid. Install only accepted state
            // before a streaming callback can park the model or free its graph.
            if rows > 1 {
                let used = history.len() - from + usize::from(stop.is_some());
                self.target.commit(&block[..used])?;
                // Verification costs about 1.6 single steps on SM120. Check
                // accepted *extra tokens per round*, including partial hits.
                if rounds.is_multiple_of(64) {
                    if adaptive && hits < 32 {
                        self.target.disable_dspark();
                        width = 1;
                    } else {
                        width = if hits >= 32 { 3 } else { 2 };
                    }
                    hits = 0;
                }
            }
            for &id in &history[from..] {
                emit(id, &mut self.target)?;
            }
            if stop.is_some() || history.len() == limit {
                break;
            }
            if stage == Stage::Score {
                // A byte-level token may contain only part of the closing tag,
                // or the closing bracket followed by newlines.
                let mut tail = [0u32; SCORE_END.len()];
                let n = history.len().min(tail.len());
                for (out, &id) in tail.iter_mut().zip(&history[history.len() - n..]) {
                    *out = id as u32;
                }
                if self.decode(&tail[..n])?.contains(SCORE_END) {
                    break;
                }
            }
            block[0] = *history.last().unwrap();
            let remaining = limit - history.len();
            let in_bucket = 256 - self.target.prefix.len() % 256;
            rows = width.min(remaining).min(in_bucket);
            if rows == 1 {
                self.target.forward(&block[..1], start, count, keep)?;
            } else {
                self.target
                    .propose(block[0], self.first, &mut block[1..rows])?;
                self.target.verify(&block[..rows], start, count, keep)?;
                rounds += 1;
                proposed += rows - 1;
            }
        }
        if speculate {
            let status = if width == 1 { " | serial fallback" } else { "" };
            eprintln!(
                "DSpark | {rounds} rounds | {accepted}/{proposed} draft tokens accepted{status}"
            );
        }
        Ok(stop)
    }
    pub fn plan(&mut self, prefix: &[i32], seed: u64, sampling: StageSampling) -> Result<String> {
        if let Some((_, path)) = &self.draft
            && !self.target.has_dspark()
        {
            self.target.reset();
            self.target.enable_dspark(path)?;
        }
        let mut ids = Vec::new();
        let stop = self.sample(prefix, 1024, seed, Stage::Plan, sampling, |id, _| {
            ids.push(id as u32);
            Ok(())
        })?;
        ensure!(
            stop == Some(self.think),
            "plan did not terminate with its expected marker"
        );
        ids.push(self.think as u32);
        self.decode(&ids)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow!("{e}"))
    }

    pub fn score(
        &mut self,
        prefix: &[i32],
        seed: u64,
        budget: usize,
        sampling: StageSampling,
    ) -> Result<String> {
        // Leave the entire music budget and room to close and re-encode the score.
        let limit = self
            .context
            .saturating_sub(prefix.len() + budget + 8)
            .min(8192);
        ensure!(limit > 0, "no context left for an ABC score");
        let mut ids = Vec::new();
        self.sample(prefix, limit, seed, Stage::Score, sampling, |id, _| {
            ids.push(id as u32);
            Ok(())
        })?;
        let text = self.decode(&ids)?;
        crate::prompt::finish_score(&text)
    }
    pub fn retake(
        &mut self,
        mut prefix: Vec<i32>,
        left: &[i32],
        length: usize,
        seed: u64,
        sampling: StageSampling,
    ) -> Result<Vec<i32>> {
        let first = self.first;
        prefix.extend(left.iter().map(|&code| first + code));
        let mut codes = Vec::with_capacity(length);
        self.sample(
            &prefix,
            length,
            seed,
            Stage::Retake(left.len()),
            sampling,
            |id, _| {
                codes.push(id - first);
                Ok(())
            },
        )?;
        ensure!(codes.len() == length, "incomplete music retake");
        Ok(codes)
    }

    pub fn music(
        &mut self,
        prefix: &[i32],
        limit: usize,
        seed: u64,
        sampling: StageSampling,
        mut emit: impl FnMut(i32, &mut Target) -> Result<()>,
    ) -> Result<StopReason> {
        let first = self.first;
        let stop = self.sample(prefix, limit, seed, Stage::Music, sampling, |id, target| {
            emit(id - first, target)
        })?;
        Ok(if stop.is_some() {
            StopReason::EndToken
        } else {
            StopReason::MaxSeconds
        })
    }
}
