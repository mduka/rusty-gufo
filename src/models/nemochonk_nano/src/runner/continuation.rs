//! What a checkpoint of a session holds and means: its components
//! (`StateLayout`), its metadata (`StateMeta`) and the compatibility
//! identity of the cache (`BuildIdentity`), which are the C++ runner's to
//! the byte.
//!
//! A checkpoint is the 64-byte metadata, the frontier's logits, per Gated
//! DeltaProduct block its recurrent state and convolution rows, per
//! attention block its K, V and indexer key rows, and with an MTP head that
//! block's rows, one fewer, and the trunk's hidden row of the last position.

use gufo_core::gguf_identity;
use gufo_ext_llm::Inventory;
use sha2::{Digest, Sha256};

use crate::config::{Config, Mixer};
use crate::engine::{PASS_ROWS, Part};
use crate::text::gguf_meta::TokenizerData;

/// The state ABI the descriptor and the identity name (`kStateAbi`).
pub const STATE_ABI: &str = "nemochonk-hip-v1";
const LAYOUT_VERSION: u32 = 2;
/// Rows of attention keys the cache moves at once.
const ROWS_PER_CHUNK: u64 = 256;
/// The count the MTP head's rows follow: one behind the position.
pub(crate) const MTP_ROWS: u32 = 1;

pub(crate) fn mtp_rows(position: u32) -> u32 {
    position.saturating_sub(1)
}

/// The components of a session's checkpoints, in the C++ layout's order.
pub(crate) fn inventory(config: &Config, context: u32, mtp: bool) -> Inventory {
    let mut inventory = Inventory::new(context, LAYOUT_VERSION);
    // The rows lie in demand-mapped regions at fixed addresses: a checkpoint
    // may keep their pages.
    inventory.lend_append_rows();
    inventory.engine_metadata(StateMeta::BYTES);
    inventory.private(Part::Logits as u32, 0, Part::Logits.bytes());
    for (block, kind) in (0..).zip(&config.blocks) {
        match kind.mixer {
            Mixer::Gdp => {
                for part in [Part::State, Part::Conv] {
                    inventory.private(part as u32, block, part.bytes());
                }
            }
            Mixer::Mqa => {
                for part in [Part::Key, Part::Value, Part::IndexKey] {
                    inventory.append_rows(part as u32, block, part.bytes(), ROWS_PER_CHUNK);
                }
            }
        }
    }
    if mtp {
        for part in [Part::MtpKey, Part::MtpValue, Part::MtpIndexKey] {
            let rows = part.bytes();
            inventory.counted_append_rows(part as u32, 0, rows, ROWS_PER_CHUNK, MTP_ROWS);
        }
        inventory.private(Part::MtpHidden as u32, 0, Part::MtpHidden.bytes());
    }
    inventory
}

/// Blocks of each mixer: attention, Gated DeltaProduct.
fn mixers(config: &Config) -> (u32, u32) {
    let attention = config.blocks.iter().filter(|block| block.mixer == Mixer::Mqa).count();
    (attention as u32, (config.blocks.len() - attention) as u32)
}

/// The metadata component of a checkpoint, little endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateMeta {
    version: u32,
    layout_version: u32,
    pub position: u64,
    /// 0 or 1: the checkpoint holds its frontier's logits.
    pub logits_valid: u32,
    mqa_blocks: u32,
    gdp_blocks: u32,
    mtp: u32,
}

impl StateMeta {
    pub const BYTES: usize = 64;
    const VERSION: u32 = 1;

    pub fn new(config: &Config, mtp: bool, position: u32, logits_valid: bool) -> Self {
        let (mqa_blocks, gdp_blocks) = mixers(config);
        Self {
            version: Self::VERSION,
            layout_version: LAYOUT_VERSION,
            position: position.into(),
            logits_valid: logits_valid.into(),
            mqa_blocks,
            gdp_blocks,
            mtp: mtp.into(),
        }
    }

    /// The fields, then 32 reserved bytes.
    pub fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::BYTES);
        bytes.extend(self.version.to_le_bytes());
        bytes.extend(self.layout_version.to_le_bytes());
        bytes.extend(self.position.to_le_bytes());
        for field in [self.logits_valid, self.mqa_blocks, self.gdp_blocks, self.mtp] {
            bytes.extend(field.to_le_bytes());
        }
        bytes.resize(Self::BYTES, 0);
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTES {
            return None;
        }
        let word = |i: usize| {
            let field = bytes.get(4 * i..4 * i + 4)?;
            Some(u32::from_le_bytes(field.try_into().ok()?))
        };
        Some(Self {
            version: word(0)?,
            layout_version: word(1)?,
            position: u64::from(word(2)?) | u64::from(word(3)?) << 32,
            logits_valid: word(4)?,
            mqa_blocks: word(5)?,
            gdp_blocks: word(6)?,
            mtp: word(7)?,
        })
    }
}

/// How the identity names a GGUF: by its contents, which a disk cache
/// needs, or as this process's, so that a cache in RAM never crosses loads.
pub(crate) enum Artifact {
    Fingerprint(String),
    Process(String),
}

impl std::fmt::Display for Artifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fingerprint(hex) => write!(f, "{}:{hex}", gguf_identity::SCHEME),
            Self::Process(name) => write!(f, "process:{name}"),
        }
    }
}

/// Everything that changes what a restored checkpoint means
/// (`BuildIdentity`): the model, its tokenizer and template, the layout and
/// the MTP head, whose rows are cached state.
pub(crate) fn identity(
    model: &Artifact,
    mtp: Option<&Artifact>,
    tokenizer: &TokenizerData<'_>,
    config: &Config,
    max_context: usize,
) -> String {
    let (mqa, gdp) = mixers(config);
    let speculative = mtp.map_or_else(|| "none".to_owned(), |mtp| format!("mtp:{mtp}"));
    format!(
        "schema=nemochonk-component-cache-v1\n\
         artifact_id={model}\n\
         tokenizer_template_sha256={}\n\
         template_impl=nemochonk-cpp-renderer-v1\n\
         state_abi={STATE_ABI}\n\
         layout_version={LAYOUT_VERSION}\n\
         kv_dtype=f16\nindexer_dtype=f16\ngdp_state_dtype=f32\n\
         conv_dtype=f32\nlogits_dtype=f32\nlogits_vocab={}\n\
         blocks={} mqa:{mqa} gdp:{gdp} chunk_rows:{ROWS_PER_CHUNK}\n\
         max_context={max_context}\n\
         pass_rows={PASS_ROWS}\n\
         speculative={speculative}\nadapters=none\n",
        tokenizer_digest(tokenizer),
        Config::VOCAB,
        config.blocks.len(),
    )
}

/// SHA-256 over the tokenizer's metadata and the chat template, each value
/// after its length.
fn tokenizer_digest(tokenizer: &TokenizerData<'_>) -> String {
    let mut hasher = Sha256::new();
    let mut feed = |text: &[u8]| {
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text);
    };
    feed(tokenizer.model);
    feed(tokenizer.pre);
    tokenizer.tokens.iter().for_each(|token| feed(token));
    for kind in &tokenizer.token_types {
        feed(kind.to_string().as_bytes());
    }
    tokenizer.merges.iter().for_each(|merge| feed(merge));
    feed(tokenizer.chat_template);
    hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use gufo_ext_llm::Storage;

    use super::*;
    use crate::config::{BlockKind, Ffn};

    /// The released model's mixers.
    fn config() -> Config {
        let kind = |block| {
            let attention = [3, 7, 12, 17, 22, 27, 32, 36].contains(&block);
            BlockKind { mixer: if attention { Mixer::Mqa } else { Mixer::Gdp }, ffn: Ffn::Moe }
        };
        Config {
            n_layers: 40,
            blocks: (0..40).map(kind).collect(),
            context_length: 1 << 20,
            rms_eps: 1e-5,
            ln_eps: 1e-6,
            expert_weights_scale: 1.0,
        }
    }

    #[test]
    fn metadata_is_the_cpp_struct() {
        let meta = StateMeta::new(&config(), true, 0x0102_0304, true);
        let mut bytes = vec![1, 0, 0, 0, 2, 0, 0, 0, 4, 3, 2, 1, 0, 0, 0, 0];
        bytes.extend([1, 0, 0, 0, 8, 0, 0, 0, 32, 0, 0, 0, 1, 0, 0, 0]);
        bytes.extend([0; 32]);
        assert_eq!(meta.to_bytes(), bytes);
        assert_eq!(StateMeta::from_bytes(&bytes), Some(meta));
        assert_eq!(StateMeta::from_bytes(&bytes[..63]), None);
    }

    /// `StateLayout`'s components: the kind and bytes of each, in order.
    #[test]
    fn inventory_is_the_cpp_layout() {
        let layout = |mtp| -> Vec<(u32, usize, usize)> {
            let inventory = inventory(&config(), 4096, mtp);
            let component = |c: &gufo_ext_llm::Component| {
                let part = match c.storage {
                    Storage::State { part, .. } => part,
                    _ => u32::MAX,
                };
                (part, c.descriptor.row_bytes, c.descriptor.state_bytes)
            };
            inventory.components().iter().map(component).collect()
        };
        let trunk = layout(false);
        assert_eq!(trunk.len(), 2 + 32 * 2 + 8 * 3);
        assert_eq!(trunk[0], (u32::MAX, 0, 64));
        assert_eq!(trunk[1], (Part::Logits as u32, 0, 1 << 20));
        assert_eq!(trunk[2], (Part::State as u32, 0, 24 * 64 * 128 * 4));
        assert_eq!(trunk[3], (Part::Conv as u32, 0, 3 * 16_896 * 4));
        // Block 3, the first of attention.
        assert_eq!(trunk[8], (Part::Key as u32, 512, 0));
        assert_eq!(trunk[9], (Part::Value as u32, 512, 0));
        assert_eq!(trunk[10], (Part::IndexKey as u32, 256, 0));
        let with_head = layout(true);
        assert_eq!(with_head[..trunk.len()], trunk);
        assert_eq!(
            with_head[trunk.len()..],
            [
                (Part::MtpKey as u32, 512, 0),
                (Part::MtpValue as u32, 512, 0),
                (Part::MtpIndexKey as u32, 256, 0),
                (Part::MtpHidden as u32, 0, 3072 * 4),
            ]
        );
    }

    #[test]
    fn identity_is_the_cpp_text() {
        let tokenizer = TokenizerData {
            model: b"gpt2",
            pre: b"tekken-num3",
            tokens: vec![b"<s>", b"a"],
            token_types: vec![3, 1],
            merges: vec![b"a b"],
            chat_template: b"{{ x }}",
            ..TokenizerData::default()
        };
        let model = Artifact::Fingerprint("ab12".into());
        let text = |mtp: Option<&Artifact>| identity(&model, mtp, &tokenizer, &config(), 65_536);
        assert_eq!(
            text(None),
            "schema=nemochonk-component-cache-v1\n\
             artifact_id=gguf-sha256-v1:ab12\n\
             tokenizer_template_sha256=\
             2a1012afab0404c01d9bc11a4ffd0a45c1b6014fbfd737145cb8e2d30fc5b0de\n\
             template_impl=nemochonk-cpp-renderer-v1\nstate_abi=nemochonk-hip-v1\n\
             layout_version=2\nkv_dtype=f16\nindexer_dtype=f16\ngdp_state_dtype=f32\n\
             conv_dtype=f32\nlogits_dtype=f32\nlogits_vocab=262144\n\
             blocks=40 mqa:8 gdp:32 chunk_rows:256\nmax_context=65536\npass_rows=32768\n\
             speculative=none\nadapters=none\n"
        );
        let speculative = |mtp: &Artifact| {
            let named = text(Some(mtp));
            named.lines().find(|line| line.starts_with("speculative=")).unwrap().to_owned()
        };
        assert_eq!(
            speculative(&Artifact::Fingerprint("cd".into())),
            "speculative=mtp:gguf-sha256-v1:cd"
        );
        assert_eq!(
            speculative(&Artifact::Process("/m.gguf".into())),
            "speculative=mtp:process:/m.gguf"
        );
    }
}
