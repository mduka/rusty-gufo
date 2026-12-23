//! The configuration, the tensor tables and the probe on generated GGUF files
//! (`tests/nemochonk_probe_test.cpp`). No device and no model files:
//! `weights_model.rs` binds the released ones.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/bound.rs"]
mod bound;
#[path = "common/gguf_builder.rs"]
mod gguf_builder;

use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use bound::trunk_bound;
use gguf_builder::{Kv, TensorSpec, Value, build_gguf, build_header};
use gufo_core::gguf::Gguf;
use gufo_formats::GgmlType;
use gufo_nemochonk_nano::config::{BlockKind, Config, Ffn, Mixer};
use gufo_nemochonk_nano::gguf_files::GgufFiles;
use gufo_nemochonk_nano::probe::{probe_nemochonk, probe_nemochonk_gguf};
use gufo_nemochonk_nano::weights::{MtpWeights, TrunkWeights};

/// The released blocks: `M` is a Gated DeltaProduct block and `*` an MQA
/// one, `-` adds a dense FFN and `E` experts.
const RELEASED: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

fn blocks(pattern: &str) -> Vec<BlockKind> {
    let mut blocks = Vec::new();
    for symbol in pattern.chars() {
        let last = blocks.last_mut();
        match (symbol, last) {
            ('M', _) => blocks.push(BlockKind { mixer: Mixer::Gdp, ffn: Ffn::None }),
            ('*', _) => blocks.push(BlockKind { mixer: Mixer::Mqa, ffn: Ffn::None }),
            ('-', Some(BlockKind { ffn, .. })) => *ffn = Ffn::Dense,
            ('E', Some(BlockKind { ffn, .. })) => *ffn = Ffn::Moe,
            _ => panic!("pattern {pattern}"),
        }
    }
    blocks
}

fn key(name: &str) -> String {
    format!("nemochonk.{name}")
}

/// The metadata of a trunk of `pattern`'s blocks (`ValidMeta`).
fn trunk_meta(pattern: &str) -> Vec<Kv> {
    let blocks = blocks(pattern);
    let per_block =
        |value: fn(&BlockKind) -> u32| Value::U32Array(blocks.iter().map(value).collect());
    let u32 = |name: &str, value| Kv::new(key(name), Value::U32(value));
    vec![
        Kv::new("general.architecture", Value::Str("nemochonk".into())),
        u32("block_count", blocks.len() as u32),
        u32("context_length", 1_048_576),
        u32("embedding_length", 3072),
        u32("vocab_size", 262_144),
        Kv::new(
            key("feed_forward_length"),
            per_block(|block| if block.ffn == Ffn::Dense { 12_288 } else { 0 }),
        ),
        u32("attention.head_count", 16),
        Kv::new(
            key("attention.head_count_kv"),
            per_block(|block| u32::from(block.mixer == Mixer::Mqa)),
        ),
        Kv::new(key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        u32("attention.key_length", 256),
        u32("attention.value_length", 256),
        u32("expert_count", 512),
        u32("expert_used_count", 10),
        u32("expert_shared_count", 1),
        Kv::new(
            key("expert_feed_forward_length"),
            per_block(|block| if block.ffn == Ffn::Moe { 4096 } else { 0 }),
        ),
        Kv::new(key("expert_weights_scale"), Value::F32(3.16)),
        Kv::new(key("expert_weights_norm"), Value::Bool(true)),
        u32("expert_gating_func", 2),
        u32("moe_latent_size", 768),
        u32("attention.indexer.head_count", 4),
        u32("attention.indexer.key_length", 128),
        u32("attention.indexer.top_k", 2048),
        Kv::new(key("attention.layer_norm_epsilon"), Value::F32(1e-6)),
        u32("ssm.conv_kernel", 4),
        u32("ssm.group_count", 24),
        u32("ssm.state_size", 128),
        u32("ssm.time_step_rank", 24),
        u32("ssm.inner_size", 1536),
        Kv::new(key("router_bias_space"), Value::Str("score".into())),
        u32("hyper_connection.count", 3),
    ]
}

/// The metadata of the MTP sidecar of a trunk of `pattern`'s blocks.
fn mtp_meta(pattern: &str) -> Vec<Kv> {
    let mut meta = trunk_meta(&format!("{pattern}*E"));
    meta.push(Kv::new(key("nextn_predict_layers"), Value::U32(1)));
    meta
}

/// `meta` with `name` set to `value` (`Set`).
fn with(mut meta: Vec<Kv>, name: &str, value: Value) -> Vec<Kv> {
    match meta.iter_mut().find(|kv| kv.key == name) {
        Some(kv) => kv.value = value,
        None => meta.push(Kv::new(name, value)),
    }
    meta
}

fn without(mut meta: Vec<Kv>, name: &str) -> Vec<Kv> {
    meta.retain(|kv| kv.key != name);
    meta
}

fn config(meta: &[Kv]) -> Result<Config, String> {
    Config::from_gguf(&Gguf::parse(&build_gguf(meta, &[])).expect("reader"))
}

/// `TestValidConfig`.
#[test]
fn valid_config() {
    let meta = trunk_meta(RELEASED);
    let c = config(&meta).unwrap();
    assert_eq!((c.n_layers, c.context_length), (40, 1_048_576));
    assert_eq!((c.rms_eps, c.ln_eps, c.expert_weights_scale), (1e-5, 1e-6, 3.16));
    assert_eq!((c.count_mixer(Mixer::Gdp), c.count_mixer(Mixer::Mqa)), (32, 8));
    assert_eq!(c.blocks, blocks(RELEASED));
    assert_eq!(c.blocks[0].ffn, Ffn::Dense);
    assert_eq!(c.blocks[2].ffn, Ffn::None);
    assert_eq!(c.blocks[3], BlockKind { mixer: Mixer::Mqa, ffn: Ffn::Moe });
    assert_eq!(c.blocks[39].ffn, Ffn::Dense);
    // No tensors: the probe refuses with the first missing one.
    let image = build_gguf(&meta, &[]);
    assert_eq!(
        probe_nemochonk_gguf(&[Gguf::parse(&image).unwrap()]),
        Err("nemochonk: missing tensor token_embd.weight".to_owned())
    );
    assert!(probe_nemochonk_gguf(&[]).is_err());

    // Epsilons a file leaves out have defaults, and one count may stand for
    // every block.
    let sparse = without(
        without(meta, &key("attention.layer_norm_rms_epsilon")),
        &key("attention.layer_norm_epsilon"),
    );
    let sparse = with(sparse, &key("attention.head_count_kv"), Value::U32(0));
    let c = config(&sparse).unwrap();
    assert_eq!((c.rms_eps, c.ln_eps), (1e-5, 1e-6));
    assert_eq!(c.count_mixer(Mixer::Gdp), 40);
    // Some writers store counts signed.
    let signed = Value::I32Array(
        blocks(RELEASED).iter().map(|b| i32::from(b.mixer == Mixer::Mqa)).collect(),
    );
    let c = config(&with(trunk_meta(RELEASED), &key("attention.head_count_kv"), signed)).unwrap();
    assert_eq!(c.blocks, blocks(RELEASED));
}

/// `TestRefusals`, and the refusals that the C++ test leaves out.
#[test]
fn refusals() {
    let refusal = |name: &str, value| config(&with(trunk_meta(RELEASED), name, value)).unwrap_err();
    assert_eq!(
        refusal("general.architecture", Value::Str("qwen4exp".into())),
        "not a nemochonk GGUF"
    );
    for (name, value, expected) in [
        ("embedding_length", 2048, 3072),
        ("expert_shared_count", 0, 1),
        ("expert_gating_func", 1, 2),
        ("ssm.state_size", 64, 128),
        ("hyper_connection.count", 4, 3),
    ] {
        assert_eq!(
            refusal(&key(name), Value::U32(value)),
            format!("nemochonk: nemochonk.{name} must be {expected}")
        );
    }
    for count in [0, 257] {
        assert_eq!(refusal(&key("block_count"), Value::U32(count)), "nemochonk: bad block_count");
    }
    assert_eq!(
        refusal(&key("ssm.decay_min"), Value::F32(0.0)),
        "nemochonk: ssm.decay_min is not supported"
    );
    assert_eq!(
        refusal(&key("router_bias_space"), Value::Str("logit".into())),
        "nemochonk: router_bias_space must be score"
    );
    assert_eq!(
        refusal(&key("expert_weights_norm"), Value::Bool(false)),
        "nemochonk: expert_weights_norm must be true"
    );
    for scale in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        assert_eq!(
            refusal(&key("expert_weights_scale"), Value::F32(scale)),
            "nemochonk: bad expert_weights_scale"
        );
    }
    assert_eq!(refusal(&key("context_length"), Value::U32(0)), "nemochonk: bad context_length");
    assert_eq!(
        config(&mtp_meta(RELEASED)).unwrap_err(),
        "nemochonk: this GGUF carries MTP layers; pass it as --mtp-model"
    );

    // The per-block arrays.
    let shape = "nemochonk: per-block arrays missing or misshapen";
    let per_block = |name: &str, block: usize, value| {
        let mut meta = trunk_meta(RELEASED);
        let kv = meta.iter_mut().find(|kv| kv.key == key(name)).unwrap();
        let Value::U32Array(values) = &mut kv.value else { panic!("{name}") };
        values[block] = value;
        config(&meta).unwrap_err()
    };
    assert_eq!(refusal(&key("feed_forward_length"), Value::U32Array(vec![0; 39])), shape);
    assert_eq!(refusal(&key("feed_forward_length"), Value::F32(0.0)), shape);
    assert_eq!(
        config(&without(trunk_meta(RELEASED), &key("attention.head_count_kv"))).unwrap_err(),
        shape
    );
    assert_eq!(
        per_block("attention.head_count_kv", 5, 2),
        "nemochonk: block 5 has an unsupported KV head count"
    );
    assert_eq!(
        per_block("feed_forward_length", 3, 12_288),
        "nemochonk: block 3 has both a dense FFN and experts"
    );
    assert_eq!(
        per_block("feed_forward_length", 0, 4096),
        "nemochonk: block 0 has an unsupported FFN size"
    );
}

/// `TestMtpConfig`.
#[test]
fn mtp_config() {
    let trunk = config(&trunk_meta(RELEASED)).unwrap();
    let check = |meta: &[Kv]| trunk.check_mtp(&Gguf::parse(&build_gguf(meta, &[])).unwrap());
    let meta = mtp_meta(RELEASED);
    assert_eq!(check(&meta), Ok(()));
    let image = build_gguf(&meta, &[]);
    assert_eq!(
        MtpWeights::bind(&[Gguf::parse(&image).unwrap()], &trunk).unwrap_err(),
        "nemochonk: missing tensor blk.40.nextn.eh_proj.weight"
    );
    assert_eq!(
        check(&trunk_meta(RELEASED)).unwrap_err(),
        "nemochonk MTP: block_count must be the trunk's + 1"
    );
    assert_eq!(
        check(&with(meta, &key("nextn_predict_layers"), Value::U32(2))).unwrap_err(),
        "nemochonk MTP: nextn_predict_layers must be 1"
    );
    let nextn = |meta| with(meta, &key("nextn_predict_layers"), Value::U32(1));
    assert_eq!(
        check(&nextn(trunk_meta(&format!("{RELEASED}ME")))).unwrap_err(),
        "nemochonk MTP: the MTP block must be MQA + MoE"
    );
    assert_eq!(
        check(&nextn(trunk_meta(&format!("*{}*E", &RELEASED[1..])))).unwrap_err(),
        "nemochonk MTP: block pattern differs from the trunk"
    );
}

// Binding. The tensors of even a short trunk take gigabytes, so the files are
// sparse: only their headers are written. The tensors are listed as
// `trunk_bound` lists the bound ones.

/// A trunk with every kind of block.
const SHORT: &str = "M-M*EME";

/// A tensor of the format `ty`.
fn tensor(name: String, ty: GgmlType, dims: &[u64]) -> TensorSpec {
    let bytes = ty.encoded_bytes(dims.iter().product()).expect("whole blocks");
    TensorSpec { name, dims: dims.to_vec(), ty: ty.id(), bytes }
}

fn f32(name: &str, dims: &[u64]) -> TensorSpec {
    tensor(name.to_owned(), GgmlType::F32, dims)
}

fn q8(name: &str, dims: [u64; 2]) -> TensorSpec {
    tensor(name.to_owned(), GgmlType::Q8_0, &dims)
}

fn hyper_connection(stem: &str) -> Vec<TensorSpec> {
    vec![
        f32(&format!("hc_{stem}_read.weight"), &[3]),
        f32(&format!("hc_{stem}_write.weight"), &[3]),
        f32(&format!("hc_{stem}_mix.weight"), &[3, 3]),
    ]
}

fn gdp() -> Vec<TensorSpec> {
    vec![
        q8("attn_q.weight", [3072, 3072]),
        q8("attn_k.weight", [3072, 9216]),
        q8("attn_v.weight", [3072, 4608]),
        q8("attn_gate.weight", [3072, 1536]),
        q8("attn_output.weight", [1536, 3072]),
        q8("ssm_alpha.weight", [3072, 24]),
        q8("ssm_beta.weight", [3072, 72]),
        f32("ssm_conv1d.weight", &[4, 16_896]),
        f32("ssm_a.weight", &[24]),
        f32("ssm_dt.bias", &[24]),
        f32("ssm_norm.weight", &[1536]),
    ]
}

fn mqa() -> Vec<TensorSpec> {
    vec![
        q8("attn_q.weight", [3072, 4096]),
        q8("attn_k.weight", [3072, 256]),
        q8("attn_v.weight", [3072, 256]),
        q8("attn_output.weight", [4096, 3072]),
        q8("indexer.attn_k.weight", [3072, 128]),
        q8("indexer.attn_q_b.weight", [3072, 512]),
        f32("indexer.k_norm.weight", &[128]),
        f32("indexer.k_norm.bias", &[128]),
        f32("indexer.q_norm.weight", &[3072]),
        f32("indexer.q_norm.bias", &[3072]),
        f32("indexer.proj.weight", &[3072, 4]),
    ]
}

fn moe() -> Vec<TensorSpec> {
    let mxfp4 = |name: &str, dims| tensor(name.to_owned(), GgmlType::Mxfp4, dims);
    vec![
        f32("ffn_gate_inp.weight", &[3072, 512]),
        f32("exp_probs_b.bias", &[512]),
        q8("ffn_latent_down.weight", [3072, 768]),
        q8("ffn_latent_up.weight", [768, 3072]),
        f32("ffn_routed_norm.weight", &[768]),
        f32("ffn_pre_exp_norm.weight", &[3072]),
        mxfp4("ffn_up_exps.weight", &[768, 4096, 512]),
        mxfp4("ffn_down_exps.weight", &[4096, 768, 512]),
        q8("ffn_up_shexp.weight", [3072, 4096]),
        q8("ffn_down_shexp.weight", [4096, 3072]),
    ]
}

/// `tensors` as those of block `index`.
fn in_block(index: usize, tensors: Vec<TensorSpec>) -> impl Iterator<Item = TensorSpec> {
    tensors
        .into_iter()
        .map(move |spec| TensorSpec { name: format!("blk.{index}.{}", spec.name), ..spec })
}

fn trunk_tensors(pattern: &str) -> Vec<TensorSpec> {
    let mut all = vec![
        q8("token_embd.weight", [3072, 262_144]),
        q8("output.weight", [3072, 262_144]),
        f32("output_norm.weight", &[3072]),
        f32("hc_head_read.weight", &[3]),
    ];
    for (index, block) in blocks(pattern).iter().enumerate() {
        let mut tensors = vec![f32("attn_norm.weight", &[3072])];
        tensors.extend(hyper_connection("attn"));
        tensors.extend(if block.mixer == Mixer::Gdp { gdp() } else { mqa() });
        if block.ffn != Ffn::None {
            tensors.push(f32("ffn_norm.weight", &[3072]));
            tensors.extend(hyper_connection("ffn"));
        }
        match block.ffn {
            Ffn::None => {}
            Ffn::Dense => tensors.extend([
                q8("ffn_up.weight", [3072, 12_288]),
                q8("ffn_down.weight", [12_288, 3072]),
            ]),
            Ffn::Moe => {
                tensors.push(f32("hc_moe_read.weight", &[3]));
                tensors.extend(moe());
            }
        }
        all.extend(in_block(index, tensors));
    }
    all
}

/// The tensors of the sidecar's MTP block `index`.
fn mtp_tensors(index: usize) -> Vec<TensorSpec> {
    let mut tensors = vec![
        q8("nextn.eh_proj.weight", [6144, 3072]),
        f32("nextn.enorm.weight", &[3072]),
        f32("nextn.hnorm.weight", &[3072]),
        f32("nextn.shared_head_norm.weight", &[3072]),
        f32("attn_norm.weight", &[3072]),
        f32("ffn_norm.weight", &[3072]),
    ];
    tensors.extend(mqa());
    tensors.extend(moe());
    in_block(index, tensors).collect()
}

/// A directory of sparse GGUF files, removed at the end of the test.
struct Files(PathBuf);

impl Files {
    fn new(test: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("nemochonk-{test}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, meta: &[Kv], tensors: &[TensorSpec]) -> PathBuf {
        let path = self.0.join(name);
        let (header, size) = build_header(meta, tensors);
        let mut file = File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        file.set_len(size).unwrap();
        path
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bind_trunk(path: &Path) -> Result<TrunkWeights, String> {
    TrunkWeights::bind(&GgufFiles::open(path)?.parse()?)
}

/// The released trunk is a split set: the first shard has the metadata, all
/// have tensors, and any shard names the set.
#[test]
fn binds_a_split_trunk() {
    let files = Files::new("split");
    let split = |no| {
        vec![
            Kv::new("split.no", Value::U32(no)),
            Kv::new("split.count", Value::U32(2)),
            Kv::new("split.tensors.count", Value::U32(trunk_tensors(SHORT).len() as u32)),
        ]
    };
    let tensors = trunk_tensors(SHORT);
    let (first, second) = tensors.split_at(30);
    let meta: Vec<Kv> = trunk_meta(SHORT).into_iter().chain(split(0)).collect();
    let a = files.write("m-00001-of-00002.gguf", &meta, first);
    assert!(!probe_nemochonk(&a), "the second shard is missing");
    let b = files.write("m-00002-of-00002.gguf", &split(1), second);
    assert!(probe_nemochonk(&a) && probe_nemochonk(&b));
    assert!(!probe_nemochonk(&files.0));

    let set = GgufFiles::open(&a).unwrap();
    let shards = set.parse().unwrap();
    let weights = TrunkWeights::bind(&shards).unwrap();
    assert_eq!(weights.config.blocks, blocks(SHORT));
    let bound = trunk_bound(&weights);
    // Every tensor is bound under its own name, in the order written here.
    assert_eq!(bound.len(), tensors.len());
    for (spec, tensor) in tensors.iter().zip(&bound) {
        let (shard, found) = shards
            .iter()
            .enumerate()
            .find_map(|(shard, gguf)| Some((shard, gguf.tensor(&spec.name)?)))
            .unwrap();
        assert_eq!((tensor.shard, tensor.offset), (shard, found.offset), "{}", spec.name);
        assert_eq!(
            (tensor.ty.id(), tensor.size_bytes as u64),
            (spec.ty, spec.bytes),
            "{}",
            spec.name
        );
        assert_eq!(tensor.elements(), spec.dims.iter().product::<u64>(), "{}", spec.name);
        assert!(tensor.offset + tensor.size_bytes <= set.files()[shard].bytes().len());
    }
}

#[test]
fn binding_refusals() {
    let files = Files::new("refusals");
    let refusal = |edit: fn(&mut Vec<TensorSpec>)| {
        let mut tensors = trunk_tensors(SHORT);
        edit(&mut tensors);
        let path = files.write("trunk.gguf", &trunk_meta(SHORT), &tensors);
        assert_eq!(bind_trunk(&path).is_ok(), probe_nemochonk(&path));
        bind_trunk(&path).err().unwrap_or_default()
    };
    fn at<'t>(tensors: &'t mut [TensorSpec], name: &str) -> &'t mut TensorSpec {
        tensors.iter_mut().find(|spec| spec.name == name).unwrap()
    }
    assert_eq!(refusal(|_| {}), "");
    // Tensors the engine does not use are left alone, as in C++.
    assert_eq!(refusal(|tensors| tensors.push(f32("rope_freqs.weight", &[64]))), "");
    assert_eq!(
        refusal(|tensors| tensors.retain(|spec| spec.name != "blk.2.indexer.proj.weight")),
        "nemochonk: missing tensor blk.2.indexer.proj.weight"
    );
    assert_eq!(
        refusal(|tensors| *at(tensors, "blk.3.ffn_down_exps.weight") =
            tensor("blk.3.ffn_down_exps.weight".into(), GgmlType::Q8_0, &[4096, 768, 512])),
        "nemochonk: blk.3.ffn_down_exps.weight is Q8_0, expected MXFP4"
    );
    // The first failure in binding order counts, not in the file's.
    assert_eq!(
        refusal(|tensors| {
            at(tensors, "blk.0.ffn_up.weight").dims = vec![12_288, 3072];
            at(tensors, "output_norm.weight").dims = vec![1536, 2];
        }),
        "nemochonk: output_norm.weight has an unexpected shape"
    );
    // Trailing dimensions of 1 are ignored, others are not.
    assert_eq!(refusal(|tensors| at(tensors, "blk.1.ssm_a.weight").dims = vec![24, 1, 1]), "");
    assert_eq!(
        refusal(|tensors| at(tensors, "blk.1.ssm_a.weight").dims = vec![1, 24]),
        "nemochonk: blk.1.ssm_a.weight has an unexpected shape"
    );
    assert_eq!(
        refusal(|tensors| at(tensors, "blk.0.hc_attn_mix.weight").dims = vec![9]),
        "nemochonk: blk.0.hc_attn_mix.weight has an unexpected shape"
    );
}

#[test]
fn binds_the_mtp_sidecar() {
    let files = Files::new("mtp");
    let trunk = config(&trunk_meta(SHORT)).unwrap();
    let bind = |tensors: &[TensorSpec]| {
        let path = files.write("mtp.gguf", &mtp_meta(SHORT), tensors);
        assert!(!probe_nemochonk(&path), "a sidecar is no trunk");
        MtpWeights::bind(&GgufFiles::open(&path)?.parse()?, &trunk)
    };
    let mut tensors = mtp_tensors(4);
    let weights = bind(&tensors).unwrap();
    assert_eq!(weights.eh_proj.ne, [6144, 3072, 1]);
    assert_eq!(weights.moe.up_exps.ne, [768, 4096, 512]);
    tensors.retain(|spec| spec.name != "blk.4.ffn_pre_exp_norm.weight");
    assert_eq!(
        bind(&tensors).unwrap_err(),
        "nemochonk: missing tensor blk.4.ffn_pre_exp_norm.weight"
    );
}
