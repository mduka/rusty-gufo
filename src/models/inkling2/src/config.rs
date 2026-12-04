//! The hyper-parameters of Inkling 2 Mini, read and checked from the GGUF
//! metadata of the layout mainline llama.cpp loads (`config.{hpp,cpp}`):
//! architecture `inkling2_loop`, 24 physical blocks, the loop keys
//! `loop.start/end/count/gate_rank/varying`.

use gufo_core::gguf::{Gguf, Value};

/// Physical blocks (`Inkling2Config::kPhysLayers`).
pub const PHYS_LAYERS: usize = 24;

/// The one hyper-parameter set the model serves (`Inkling2Config`). The
/// defaults are the exact values of Inkling 2 Mini; [`Inkling2Config::from_gguf`]
/// refuses a file that differs.
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2Config {
    // Trunk.
    pub n_phys: u32,
    /// Layer applications per token.
    pub n_visits: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    /// Padded embedding rows.
    pub n_vocab: u32,
    /// Tokenizer size; the logits are cropped to it.
    pub n_vocab_text: u32,
    pub n_ctx_train: u32,
    pub rms_eps: f32,
    pub logit_softcap: f32,

    // MoE.
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_expert: u32,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,

    // Attention: no RoPE, a content-conditioned relative bias.
    pub n_swa: u32,
    pub rel_dim: u32,
    pub rel_extent: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: u32,
    pub log_scale_alpha: f32,
    pub conv_kernel: u32,
    /// Layers per attention-residual block.
    pub attn_res_block: u32,

    // Loop: layers [core_start, core_end) run `n_passes` times.
    pub core_start: u32,
    pub core_end: u32,
    pub n_passes: u32,
    pub gate_rank: u32,

    /// True for the full-attention layers (5, 11, 17, 23).
    pub global_layer: [bool; PHYS_LAYERS],
}

impl Default for Inkling2Config {
    fn default() -> Self {
        Self {
            n_phys: PHYS_LAYERS as u32,
            n_visits: 48,
            n_embd: 2304,
            n_head: 24,
            n_head_kv: 8,
            head_dim: 128,
            n_vocab: 201024,
            n_vocab_text: 200058,
            n_ctx_train: 1048576,
            rms_eps: 1e-6,
            logit_softcap: 30.0,
            n_expert: 128,
            n_expert_used: 8,
            n_ff_expert: 1152,
            expert_weights_scale: 8.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            n_swa: 1024,
            rel_dim: 16,
            rel_extent: 1024,
            qk_clip: 22.627417,
            rel_clip: 8.0,
            log_scale_floor: 8192,
            log_scale_alpha: 0.1,
            conv_kernel: 4,
            attn_res_block: 6,
            core_start: 6,
            core_end: 18,
            n_passes: 3,
            gate_rank: 64,
            global_layer: [false; PHYS_LAYERS],
        }
    }
}

impl Inkling2Config {
    /// Layers of the loop's core (`CoreLen`).
    pub fn core_len(&self) -> u32 {
        self.core_end - self.core_start
    }

    /// Whether physical layer `il` belongs to the core (`IsCore`).
    pub fn is_core(&self, il: u32) -> bool {
        il >= self.core_start && il < self.core_end
    }

    /// The physical layer applied at visit `v`, `0 <= v < n_visits`
    /// (`PhysOfVisit`): the prelude, the core `n_passes` times, the postlude.
    pub fn phys_of_visit(&self, v: u32) -> u32 {
        let core_visits = self.n_passes * self.core_len();
        if v < self.core_start {
            return v;
        }
        if v < self.core_start + core_visits {
            return self.core_start + (v - self.core_start) % self.core_len();
        }
        v - (self.n_passes - 1) * self.core_len()
    }

    /// Reads and checks the metadata of `gguf` (`ParseConfig`). The error is
    /// the first difference from Inkling 2 Mini, worded as the C++ does.
    pub fn from_gguf(gguf: &Gguf<'_>) -> Result<Self, String> {
        let Some(arch) = gguf.string("general.architecture") else {
            return Err("general.architecture is missing".into());
        };
        // The layout mainline llama.cpp loads: 24 physical blocks and the
        // loop keys `loop.start/end/count/gate_rank/varying`.
        if arch != b"inkling2_loop" {
            return Err(format!(
                "architecture '{}' is not inkling2_loop",
                String::from_utf8_lossy(arch)
            ));
        }
        let mut config = Self::default();
        let mut c = Checker { gguf, prefix: "inkling2_loop", why: None };

        c.expect("block_count", config.n_phys);
        c.expect("loop.count", config.n_passes);
        c.expect("loop.start", config.core_start);
        c.expect("loop.end", config.core_end);
        // `loop.varying` is absent from older conversions; only a true value
        // (a variable pass count) is refused.
        if gguf.bool(&c.key("loop.varying")) == Some(true) {
            c.fail(format!("{} is true; variable passes are not supported", c.key("loop.varying")));
        }
        c.expect("loop.gate_rank", config.gate_rank);
        c.expect("context_length", config.n_ctx_train);
        c.expect("embedding_length", config.n_embd);
        c.expect("feed_forward_length", config.n_ff_expert);
        c.expect("expert_feed_forward_length", config.n_ff_expert);
        c.expect("expert_count", config.n_expert);
        c.expect("expert_used_count", config.n_expert_used);
        c.expect("vocab_size", config.n_vocab);
        c.expect("vocab_size_unpadded", config.n_vocab_text);
        c.expect("attention.key_length", config.head_dim);
        c.expect("attention.value_length", config.head_dim);
        c.expect("attention.key_length_swa", config.head_dim);
        c.expect("attention.value_length_swa", config.head_dim);
        c.expect("attention.sliding_window", config.n_swa);
        c.expect("attention.relative_length", config.rel_dim);
        c.expect("attention.relative_extent", config.rel_extent);
        c.expect("attention.log_scale_floor", config.log_scale_floor);
        c.expect("rope.dimension_count", 0); // no RoPE
        c.expect("shortconv.l_cache", config.conv_kernel);
        c.expect("attn_res.block_size", config.attn_res_block);
        c.expect_float("attention.layer_norm_rms_epsilon", config.rms_eps);
        c.expect_float("attention.qk_clip", config.qk_clip);
        c.expect_float("attention.relative_clip", config.rel_clip);
        c.expect_float("attention.log_scale_alpha", config.log_scale_alpha);
        c.expect_float("expert_weights_scale", config.expert_weights_scale);
        c.expect_float("activation.situ_beta", config.situ_beta);
        c.expect_float("activation.situ_linear_beta", config.situ_linear_beta);
        c.expect_float("final_logit_softcapping", config.logit_softcap);

        // Per-layer arrays have one entry per physical block.
        let entries = config.n_phys as usize;
        c.expect_constant_array("attention.head_count", entries, config.n_head);
        c.expect_constant_array("attention.head_count_kv", entries, config.n_head_kv);
        let pattern = c.array("attention.sliding_window_pattern");
        if c.why.is_none() && pattern.len() != entries {
            c.fail(format!(
                "{} has {} entries, expected {entries}",
                c.key("attention.sliding_window_pattern"),
                pattern.len()
            ));
        }
        if let Some(why) = c.why {
            return Err(why);
        }
        // The pattern is true for sliding-window layers, so a global layer
        // is `false`.
        for (il, &entry) in pattern.iter().enumerate() {
            let global = entry == 0;
            // Global attention at layers 5, 11, 17, 23: the last of every six.
            let expected = il % 6 == 5;
            if global != expected {
                return Err(format!(
                    "{} marks layer {il}{}; expected global layers 5, 11, 17, 23",
                    c.key("attention.sliding_window_pattern"),
                    if expected { " as sliding-window" } else { " as global" }
                ));
            }
            config.global_layer[il] = global;
        }
        Ok(config)
    }
}

/// `std::to_string(float)`: `%f` of the value.
fn float_text(value: f32) -> String {
    format!("{:.6}", f64::from(value))
}

/// Collects the first mismatch while a file is checked field by field
/// (`Checker`).
struct Checker<'g, 'a> {
    gguf: &'g Gguf<'a>,
    prefix: &'static str,
    why: Option<String>,
}

impl Checker<'_, '_> {
    fn fail(&mut self, message: String) {
        if self.why.is_none() {
            self.why = Some(message);
        }
    }

    fn key(&self, key: &str) -> String {
        format!("{}.{key}", self.prefix)
    }

    /// `<arch>.<key>` must be the unsigned integer `expected`.
    fn expect(&mut self, key: &str, expected: u32) {
        let name = self.key(key);
        match self.gguf.u32(&name) {
            None => self.fail(format!("{name} is missing")),
            Some(value) if value != expected => {
                self.fail(format!("{name} is {value}, expected {expected}"));
            }
            Some(_) => {}
        }
    }

    /// `<arch>.<key>` must be the float `expected`, within the float32
    /// storage tolerance (compared in `f32`, as the C++ does).
    fn expect_float(&mut self, key: &str, expected: f32) {
        let name = self.key(key);
        match self.gguf.f32(&name) {
            None => self.fail(format!("{name} is missing")),
            Some(value) if (value - expected).abs() > 1e-5 * expected.abs() => {
                self.fail(format!(
                    "{name} is {}, expected {}",
                    float_text(value),
                    float_text(expected)
                ));
            }
            Some(_) => {}
        }
    }

    /// An integer array as unsigned numbers; writers may store the counts as
    /// signed integers, whose negatives never match.
    fn array(&mut self, key: &str) -> Vec<u64> {
        let name = self.key(key);
        match self.gguf.metadata(&name) {
            None => {
                self.fail(format!("{name} is missing"));
                Vec::new()
            }
            Some(Value::UIntArray(values)) => values.clone(),
            Some(Value::IntArray(values)) => values.iter().map(|&v| v as u64).collect(),
            Some(_) => {
                self.fail(format!("{name} is not an integer array"));
                Vec::new()
            }
        }
    }

    /// `<arch>.<key>` is an array of `count` copies of `expected`.
    fn expect_constant_array(&mut self, key: &str, count: usize, expected: u32) {
        let values = self.array(key);
        if self.why.is_some() {
            return;
        }
        if values.len() != count {
            self.fail(format!("{} has {} entries, expected {count}", self.key(key), values.len()));
            return;
        }
        if let Some(value) = values.iter().find(|&&v| v != u64::from(expected)) {
            self.fail(format!("{} holds {value}, expected {expected} everywhere", self.key(key)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_run_the_core_three_times() {
        let c = Inkling2Config::default();
        let phys: Vec<u32> = (0..c.n_visits).map(|v| c.phys_of_visit(v)).collect();
        let core: Vec<u32> = (6..18).collect();
        let expected: Vec<u32> =
            (0..6).chain(core.iter().copied().cycle().take(36)).chain(18..24).collect();
        assert_eq!(phys, expected);
        assert_eq!(c.core_len(), 12);
        assert!(!c.is_core(5) && c.is_core(6) && c.is_core(17) && !c.is_core(18));
    }

    #[test]
    fn floats_print_as_to_string() {
        assert_eq!(float_text(1e-6), "0.000001");
        assert_eq!(float_text(22.627417), "22.627417");
        assert_eq!(float_text(11.0), "11.000000");
    }
}
