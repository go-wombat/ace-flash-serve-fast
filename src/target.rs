//! Flash target model. Rust assembles the transformer, shares the eight core layers
//! across visits, and retains a separate KV or delta-state bank per logical layer.
use anyhow::{Context, Result, ensure};
use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;

type Ptr = *mut c_void;
unsafe extern "C" {
    fn ace_target_open(path: *const c_char, visits: i32, context: i32, offload: bool) -> Ptr;
    #[cfg(feature = "cuda")]
    fn ace_target_park(target: Ptr) -> bool;
    fn ace_target_close(target: Ptr);
    fn ace_target_reset(target: Ptr);
    fn ace_enable_dspark(target: Ptr, path: *const c_char, context: i32) -> bool;
    fn ace_disable_dspark(target: Ptr);
    fn ace_tap(target: Ptr, slot: i32, hidden: Ptr);
    fn ace_propose(target: Ptr, past: i32, anchor: i32, n: i32, out: *mut i32) -> bool;
    fn ace_commit(target: Ptr, used: i32) -> bool;
    fn ace_loop_projection(target: Ptr, weight: Ptr, x: Ptr) -> Ptr;
    fn ace_graph_begin(
        target: Ptr,
        n: i32,
        bucket: i32,
        table_first: i32,
        count: i32,
        verify: bool,
    ) -> Ptr;
    fn ace_graph_finish(target: Ptr, logits: Ptr, keep: i32) -> bool;
    fn ace_graph_run(
        target: Ptr,
        ids: *const i32,
        past: i32,
        selected: *mut i32,
        out: *mut f32,
        count: i32,
    ) -> bool;
    fn ace_weight(target: Ptr, name: *const c_char) -> Ptr;
    fn ace_head(target: Ptr, x: Ptr, first: i32, count: i32) -> Ptr;
    fn ace_embed(target: Ptr, position_table: Ptr) -> Ptr;
    fn ace_attention(target: Ptr, layer: i32, qg: Ptr, k: Ptr, v: Ptr, qw: Ptr, kw: Ptr) -> Ptr;
    fn ace_recurrent(
        target: Ptr,
        layer: i32,
        qkvz: Ptr,
        ba: Ptr,
        kernel: Ptr,
        bias: Ptr,
        decay: Ptr,
        norm: Ptr,
    ) -> Ptr;
    fn ggml_add(c: Ptr, a: Ptr, b: Ptr) -> Ptr;
    fn ggml_sub(c: Ptr, a: Ptr, b: Ptr) -> Ptr;
    fn ggml_mul(c: Ptr, a: Ptr, b: Ptr) -> Ptr;
    fn ggml_div(c: Ptr, a: Ptr, b: Ptr) -> Ptr;
    fn ace_target_norm(c: Ptr, x: *mut Ptr, w: Ptr) -> Ptr;
    fn ggml_sum_rows(c: Ptr, x: Ptr) -> Ptr;
    fn ggml_scale_bias(c: Ptr, x: Ptr, scale: f32, bias: f32) -> Ptr;
    fn ggml_mul_mat(c: Ptr, w: Ptr, x: Ptr) -> Ptr;
    fn ggml_swiglu_split(c: Ptr, gate: Ptr, up: Ptr) -> Ptr;
}

struct Handle(NonNull<c_void>);
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { ace_target_close(self.0.as_ptr()) }
    }
}

enum Mixer {
    Attention([Ptr; 6]),
    Delta([Ptr; 7]),
}
struct Layer {
    input: Ptr,
    post: Ptr,
    gate: Ptr,
    up: Ptr,
    down: Ptr,
    mixer: Mixer,
}
#[derive(PartialEq, Eq)]
struct Shape {
    verify: bool,
    n: usize,
    bucket: usize,
    first: i32,
    table_first: i32,
    count: i32,
    keep: i32,
}

pub struct Target {
    handle: Handle,
    output_norm: Ptr,
    projection: Ptr,
    scale: Ptr,
    decay: Ptr,
    initial: Ptr,
    layers: Vec<Layer>,
    order: Vec<usize>,
    shape: Option<Shape>,
    dspark: bool,
    pub logits: Vec<f32>,
    pub selected: Vec<i32>,
    pub prefix: Vec<i32>,
    context: usize,
}

impl Target {
    pub fn open(path: &Path, depth: u8, context: usize, offload: bool) -> Result<Self> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes())?;
        let handle = Handle(
            NonNull::new(unsafe {
                ace_target_open(cpath.as_ptr(), depth.into(), context as i32, offload)
            })
            .context("could not load ACE Q4 target and cache")?,
        );
        let w = |name: &str| -> Result<Ptr> {
            let c = CString::new(name)?;
            let t = unsafe { ace_weight(handle.0.as_ptr(), c.as_ptr()) };
            ensure!(!t.is_null(), "missing LM weight {name}");
            Ok(t)
        };
        let mut layers = Vec::new();
        for physical in 0..24 {
            // Conversion reserves all three logical visits. The coda starts at slot 32.
            let slot = if physical >= 16 {
                physical + 16
            } else {
                physical
            };
            let tensor = |name: &str| w(&format!("blk.{slot}.{name}"));
            let mixer = if physical % 4 == 3 {
                Mixer::Attention([
                    tensor("attn_q.weight")?,
                    tensor("attn_k.weight")?,
                    tensor("attn_v.weight")?,
                    tensor("attn_q_norm.weight")?,
                    tensor("attn_k_norm.weight")?,
                    tensor("attn_output.weight")?,
                ])
            } else {
                Mixer::Delta([
                    tensor("attn_qkv_gate.weight")?,
                    tensor("ssm_beta_alpha.weight")?,
                    tensor("ssm_conv1d.weight")?,
                    tensor("ssm_dt.bias")?,
                    tensor("ssm_a")?,
                    tensor("ssm_norm.weight")?,
                    tensor("ssm_out.weight")?,
                ])
            };
            layers.push(Layer {
                input: tensor("attn_norm.weight")?,
                post: tensor("post_attention_norm.weight")?,
                gate: tensor("ffn_gate.weight")?,
                up: tensor("ffn_up.weight")?,
                down: tensor("ffn_down.weight")?,
                mixer,
            });
        }
        let order = (0..8)
            .chain((0..depth).flat_map(|_| 8..16))
            .chain(16..24)
            .collect();
        Ok(Self {
            output_norm: w("output_norm.weight")?,
            projection: w("loop.projection")?,
            scale: w("loop.scale")?,
            decay: w("loop.decay")?,
            initial: w("loop.initial_state")?,
            handle,
            layers,
            order,
            shape: None,
            dspark: false,
            logits: vec![],
            selected: vec![],
            prefix: vec![],
            context,
        })
    }
    pub fn enable_dspark(&mut self, path: &Path) -> Result<()> {
        ensure!(cfg!(feature = "cuda"), "DSpark requires CUDA");
        ensure!(
            !self.dspark && self.prefix.is_empty(),
            "enable DSpark before generating"
        );
        let path = CString::new(path.as_os_str().as_encoded_bytes())?;
        ensure!(
            unsafe {
                ace_enable_dspark(self.handle.0.as_ptr(), path.as_ptr(), self.context as i32)
            },
            "cannot load dspark.gguf, run scripts/prepare-weights.sh --dspark"
        );
        self.dspark = true;
        self.shape = None;
        Ok(())
    }
    pub fn has_dspark(&self) -> bool {
        self.dspark
    }
    pub fn disable_dspark(&mut self) {
        unsafe { ace_disable_dspark(self.handle.0.as_ptr()) };
        self.shape = None;
        self.dspark = false;
    }
    pub fn propose(&self, anchor: i32, first_music: i32, out: &mut [i32]) -> Result<()> {
        ensure!(
            self.dspark && (1..=2).contains(&out.len()),
            "invalid draft width"
        );
        ensure!(
            unsafe {
                ace_propose(
                    self.handle.0.as_ptr(),
                    self.prefix.len() as i32,
                    anchor - first_music,
                    out.len() as i32,
                    out.as_mut_ptr(),
                )
            },
            "DSpark proposal failed"
        );
        for token in out {
            ensure!((0..32768).contains(token), "invalid draft token");
            *token += first_music;
        }
        Ok(())
    }
    fn build(&mut self, s: Shape) -> Result<()> {
        let target = self.handle.0.as_ptr();
        self.shape = None;
        // All graph nodes refer to weights and cache owned by handle; native graph execution
        // is synchronous. Only the graph arena is replaced when the shape changes.
        unsafe {
            let c = ace_graph_begin(
                target,
                s.n as i32,
                s.bucket as i32,
                s.table_first,
                s.count,
                s.verify,
            );
            ensure!(!c.is_null(), "cannot load target vocabulary");
            let linear = |x, w| ggml_mul_mat(c, w, x);
            let norm = |x: &mut Ptr, w| ace_target_norm(c, x, w);
            let mut x = ace_embed(target, std::ptr::null_mut());
            let mut write = std::ptr::null_mut();
            let mut length = std::ptr::null_mut();
            // The final three taps follow the last visit of the shared block.
            let n = self.order.len();
            let taps = [1, 6, n - 9, n - 6, n - 3];
            for (logical, &physical) in self.order.iter().enumerate() {
                if physical == 8 {
                    if logical == 8 {
                        write = ggml_mul(
                            c,
                            ace_loop_projection(target, self.projection, x),
                            self.scale,
                        );
                        length = ggml_scale_bias(
                            c,
                            ggml_sum_rows(c, ggml_mul(c, write, write)),
                            1.,
                            1e-6,
                        );
                        x = ace_embed(target, self.initial);
                    }
                    let retained = ggml_mul(c, x, self.decay);
                    let dot = ggml_sum_rows(c, ggml_mul(c, retained, write));
                    let parallel = ggml_mul(c, write, ggml_div(c, dot, length));
                    x = ggml_add(c, ggml_sub(c, retained, parallel), write);
                }
                let l = &self.layers[physical];
                let h = norm(&mut x, l.input);
                let mixed = match l.mixer {
                    Mixer::Attention([q, k, v, qn, kn, out]) => linear(
                        ace_attention(
                            target,
                            logical as i32,
                            linear(h, q),
                            linear(h, k),
                            linear(h, v),
                            qn,
                            kn,
                        ),
                        out,
                    ),
                    Mixer::Delta([qkvz, ba, conv, bias, decay, gn, out]) => linear(
                        ace_recurrent(
                            target,
                            logical as i32,
                            linear(h, qkvz),
                            linear(h, ba),
                            conv,
                            bias,
                            decay,
                            gn,
                        ),
                        out,
                    ),
                };
                x = ggml_add(c, x, mixed);
                let h = norm(&mut x, l.post);
                x = ggml_add(
                    c,
                    x,
                    linear(
                        ggml_swiglu_split(c, linear(h, l.gate), linear(h, l.up)),
                        l.down,
                    ),
                );
                if self.dspark
                    && let Some(slot) = taps.iter().position(|&i| i == logical)
                {
                    ace_tap(target, slot as i32, x);
                }
            }
            let logits = ace_head(target, norm(&mut x, self.output_norm), s.first, s.count);
            ensure!(
                ace_graph_finish(target, logits, s.keep),
                "cannot allocate target graph"
            );
        }
        self.shape = Some(s);
        Ok(())
    }
    pub fn park(&mut self) {
        #[cfg(feature = "cuda")]
        if unsafe { ace_target_park(self.handle.0.as_ptr()) } {
            self.shape = None;
        }
    }
    pub fn reset(&mut self) {
        unsafe { ace_target_reset(self.handle.0.as_ptr()) };
        self.prefix.clear();
    }
    pub fn forward(&mut self, ids: &[i32], first: i32, count: i32, keep: i32) -> Result<()> {
        self.run(ids, first, count, keep, false)?;
        self.prefix.extend_from_slice(ids);
        Ok(())
    }
    pub fn verify(&mut self, ids: &[i32], first: i32, count: i32, keep: i32) -> Result<()> {
        ensure!(
            self.dspark
                && (2..=3).contains(&ids.len())
                && self.prefix.len() % 256 + ids.len() <= 256,
            "invalid verification block"
        );
        self.run(ids, first, count, keep, true)
    }
    pub fn commit(&mut self, ids: &[i32]) -> Result<()> {
        ensure!(
            unsafe { ace_commit(self.handle.0.as_ptr(), ids.len() as i32) },
            "DSpark commit failed"
        );
        self.prefix.extend_from_slice(ids);
        Ok(())
    }
    fn run(&mut self, ids: &[i32], first: i32, count: i32, keep: i32, verify: bool) -> Result<()> {
        let past = self.prefix.len();
        ensure!(
            !ids.is_empty() && past + ids.len() <= self.context,
            "LM context exhausted"
        );
        // A music block uses one compact table for embedding and output.
        let mut relative = [0; 3];
        let (table_first, input_ids) = if cfg!(feature = "cuda")
            && (ids.len() == 1 || verify)
            && first > 0
            && ids.iter().all(|&id| id >= first && id - first < count)
        {
            for (dst, &id) in relative.iter_mut().zip(ids) {
                *dst = id - first;
            }
            (first, &relative[..ids.len()])
        } else {
            (0, ids)
        };
        let s = Shape {
            verify,
            n: ids.len(),
            bucket: (past + ids.len()).next_multiple_of(256),
            first,
            table_first,
            count,
            keep,
        };
        if self.shape.as_ref() != Some(&s) {
            self.build(s)?;
        }
        let keep = if verify {
            keep * ids.len() as i32
        } else {
            keep
        };
        self.logits.resize(keep as usize, 0.);
        self.selected.resize(keep as usize, 0);
        ensure!(
            unsafe {
                ace_graph_run(
                    self.handle.0.as_ptr(),
                    input_ids.as_ptr(),
                    past as i32,
                    self.selected.as_mut_ptr(),
                    self.logits.as_mut_ptr(),
                    keep,
                )
            },
            "LM forward failed"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::Tokenizer;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires SM120 and prepared ACE and DSpark weights"]
    fn sm120_draft_commits_match_serial_decode() -> Result<()> {
        let dir = Path::new(".runtime/gguf");
        let mut model = Target::open(&dir.join("lm-Q4_K_M.gguf"), 2, 512, false)?;
        let ids: Vec<_> = (0..384).map(|p| 248077 + p * 31337 % 32768).collect();
        let scores = |model: &Target, row: usize| {
            let mut pairs: Vec<_> = model
                .selected
                .iter()
                .copied()
                .zip(model.logits.iter().map(|x| x.to_bits()))
                .skip(row * 183)
                .take(183)
                .collect();
            pairs.sort_unstable();
            pairs
        };
        model.forward(&ids[..128], 248044, 32801, 183)?;
        let mut reference = Vec::new();
        for id in &ids[128..] {
            model.forward(&[*id], 248044, 32801, 183)?;
            reference.push(scores(&model, 0));
        }
        model.reset();
        model.enable_dspark(&dir.join("dspark.gguf"))?;
        for width in [2, 3] {
            model.reset();
            model.forward(&ids[..128], 248044, 32801, 183)?;
            let mut draft = [0; 2];
            model.propose(ids[128], 248077, &mut draft[..width - 1])?;
            assert!(
                draft[..width - 1]
                    .iter()
                    .all(|id| (248077..280845).contains(id))
            );
            let mut step = 0;
            while model.prefix.len() + width < ids.len() {
                let at = model.prefix.len();
                if at % 256 + width > 256 {
                    model.forward(&[ids[at]], 248044, 32801, 183)?;
                    continue;
                }
                // Force every acceptance length, including rejection at the
                // first proposal, then check every logit after the rollback.
                model.verify(&ids[at..at + width], 248044, 32801, 183)?;
                for row in 0..width {
                    assert_eq!(scores(&model, row), reference[at + row - 128]);
                }
                model.commit(&ids[at..at + step % width + 1])?;
                step += 1;
            }
        }
        model.disable_dspark();
        let at = model.prefix.len();
        model.forward(&[ids[at]], 248044, 32801, 183)?;
        assert_eq!(scores(&model, 0), reference[at - 128]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires SM120 and the pinned Q4_K_M weights"]
    fn sm120_decode_matches_unfused_logits() -> Result<()> {
        let path = Path::new(".runtime/gguf/lm-Q4_K_M.gguf");
        let mut target = Target::open(path, 2, 2048, false)?;
        for id in [300, 301] {
            target.forward(&[id; 128], 248044, 32801, 183)?;
        }
        // Cross six graph buckets using fixed inputs. Compare every selected
        // ID and logit bit, independent of the order returned by GPU top-k.
        let mut digest = 0xcbf29ce484222325u64;
        let mut pairs = Vec::with_capacity(183);
        for i in 0..1536 {
            target.forward(&[248077 + (i * 31337) % 32768], 248044, 32801, 183)?;
            pairs.clear();
            pairs.extend(
                target
                    .selected
                    .iter()
                    .copied()
                    .zip(target.logits.iter().copied()),
            );
            pairs.sort_unstable_by_key(|&(id, _)| id);
            for &(id, score) in &pairs {
                for bits in [id as u32, score.to_bits()] {
                    digest = (digest ^ u64::from(bits)).wrapping_mul(0x100000001b3);
                }
            }
        }
        assert_eq!(digest, 0xe525224476496b77);
        Ok(())
    }

    // Greedy tokens from the official v0.1.0 ARM64 and x86-64 CPU workers, the pinned Q4_K_M
    // GGUF, two loop visits and the same prompt. Exercises prefill plus cached decode.
    #[test]
    #[ignore = "requires the prepared ACE weights"]
    fn released_target_matches_text_and_music() -> Result<()> {
        let dir = Path::new(".runtime/gguf");
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let prompt = crate::prompt::chat("An acoustic guitar waltz", "", false);
        let prompt: Vec<i32> = tokenizer
            .encode(prompt, false)
            .unwrap()
            .get_ids()
            .iter()
            .map(|&x| x as i32)
            .collect();
        let mut target = Target::open(&dir.join("lm-Q4_K_M.gguf"), 2, 512, false)?;
        let text = [248068, 198, 65, 5022, 25, 220, 16, 22];
        let arm_music = [
            268666, 265444, 259100, 270036, 272758, 253024, 253024, 252644,
        ];
        let x86_music = [
            268666, 265444, 259100, 270036, 272758, 254477, 254477, 254477,
        ];
        for (first, count, oracles) in [
            (0, 248077, [text, text]),
            (248077, 32768, [arm_music, x86_music]),
        ] {
            target.reset();
            target.forward(&prompt, first, count, 1)?;
            let mut ids = [0; 8];
            for id in &mut ids {
                *id = first + target.selected[0];
                target.forward(&[*id], first, count, 1)?;
            }
            assert!(
                oracles.contains(&ids),
                "unexpected greedy continuation {ids:?}"
            );
        }
        Ok(())
    }
}
