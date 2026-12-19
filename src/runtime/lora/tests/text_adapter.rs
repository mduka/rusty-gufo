//! The adapter reader's host cases of `tests/runtime/lora/text_lora_test.cpp`
//! (Gufo #1535, #1958, #1968): staging budgets, binding to declared sites,
//! factor widening and every refusal, with the C++ messages.

use std::path::{Path, PathBuf};

use gufo_core::GgmlType;
use gufo_core::gguf::Gguf;
use gufo_core::text::lora::TEXT_LORA_MAX_RANK;
use gufo_lora::fixture::{
    DEFAULT_SEED, FactorFixture, GgufBuilder, TemporaryDirectory, text_lora_metadata,
    write_text_lora,
};
use gufo_lora::text_adapter::{TextAdapter, TextLayout, TextSite, read_text_adapter};

/// The fixture's factors: a dense pair, an expert stack and an embedding.
fn factors() -> Vec<FactorFixture> {
    vec![
        FactorFixture::new("dense.lora_a", &[3, 2]),
        FactorFixture::typed("dense.lora_b", &[2, 5], GgmlType::F16),
        FactorFixture::typed("expert.lora_a", &[7, 2, 3], GgmlType::Bf16),
        FactorFixture::new("expert.lora_b", &[2, 5, 3]),
        FactorFixture::new("embed.lora_a", &[2, 19]),
        FactorFixture::new("embed.lora_b", &[2, 7]),
    ]
}

fn site(name: &str, id: u32, layout: TextLayout, inputs: u64, outputs: u64) -> TextSite {
    TextSite { name: name.into(), id, layout, inputs, outputs, experts: 1 }
}

fn sites() -> Vec<TextSite> {
    vec![
        site("dense", 0, TextLayout::Dense, 3, 5),
        TextSite { experts: 3, ..site("expert", 1, TextLayout::ExpertStack, 7, 5) },
        site("embed", 2, TextLayout::Embedding, 19, 7),
    ]
}

/// The fixture's metadata: alpha under llama.cpp's older key and a task.
fn meta() -> GgufBuilder {
    let mut meta = text_lora_metadata("fixture");
    meta.add_f32("adapter.lora_alpha", 2.0).add_string("adapter.lora.task_name", "test");
    meta
}

struct Fixture {
    _directory: TemporaryDirectory,
    path: PathBuf,
    sites: Vec<TextSite>,
    budget: usize,
}

impl Fixture {
    fn new() -> Self {
        let directory = TemporaryDirectory::new("gufo-text-lora");
        let path = directory.path().join("adapter.gguf");
        Self { _directory: directory, path, sites: sites(), budget: usize::MAX }
    }

    fn write(&self, meta: &GgufBuilder, factors: &[FactorFixture]) {
        write_text_lora(&self.path, meta, factors, DEFAULT_SEED);
    }

    fn file_size(&self) -> usize {
        std::fs::metadata(&self.path).expect("the fixture exists").len() as usize
    }

    fn read(&self) -> Result<TextAdapter, String> {
        read_text_adapter(&self.path, "fixture", &self.sites, self.budget, &[])
    }

    /// The refusal is exactly `why`, prefixed with the path.
    fn reject(&self, why: &str) {
        match self.read() {
            Ok(_) => panic!("accepted invalid fixture: {why}"),
            Err(error) => assert_eq!(error, format!("{}: {why}", self.path.display())),
        }
    }

    fn corrupt(&self, change: impl FnOnce(&mut Vec<FactorFixture>), why: &str) {
        let mut f = factors();
        change(&mut f);
        self.write(&meta(), &f);
        self.reject(why);
    }
}

fn header_limit(bytes: usize) -> String {
    if bytes.is_multiple_of(1 << 20) {
        format!("GGUF metadata and tensor index exceed the header limit of {} MiB", bytes >> 20)
    } else {
        format!("GGUF metadata and tensor index exceed the header limit of {bytes} bytes")
    }
}

#[test]
fn the_staging_budget_bounds_file_descriptors_strings_and_factors() {
    let mut fixture = Fixture::new();
    fixture.write(&meta(), &factors());
    fixture.budget = fixture.file_size() - 1;
    fixture.reject("file exceeds available registration staging memory");
    fixture.budget += 1;
    fixture.reject(&header_limit(0));

    let mut rich = meta();
    rich.add_string("adapter.lora.prompt_prefix", "x".repeat(16384))
        .add_i32_array("fixture.table", &[17; 1024])
        .add_u32("prism.hadamard.version", 1);
    fixture.write(&rich, &factors());
    let snapshot = fixture.file_size();
    fixture.budget = snapshot + 512;
    fixture.reject(&header_limit(512));
    fixture.budget = snapshot + 32768;
    fixture.reject("adapter.lora.prompt_prefix exceeds available registration staging memory");
    fixture.budget = snapshot + 65536;
    assert_eq!(fixture.read().unwrap().prompt_prefix.len(), 16384);
    let excluded = ["prism.hadamard.version"];
    let error =
        read_text_adapter(&fixture.path, "fixture", &fixture.sites, fixture.budget, &excluded)
            .unwrap_err();
    assert_eq!(error, format!("{}: prism.hadamard.version is unsupported", fixture.path.display()));

    let mut large: Vec<_> = factors()[..2].to_vec();
    large[0].dims[0] = 4096;
    fixture.sites[0].inputs = 4096;
    fixture.write(&meta(), &large);
    fixture.budget = fixture.file_size() + 8192;
    fixture.reject("dense.lora_a exceeds available FP32 staging memory");
    // A pair at the largest rank passes the rank check and is then refused
    // for memory, before any staging.
    let rank = u64::from(TEXT_LORA_MAX_RANK);
    large[0].dims = vec![64, rank];
    large[1].dims = vec![rank, 5];
    fixture.sites[0].inputs = 64;
    fixture.write(&meta(), &large);
    fixture.budget = fixture.file_size() + 8192;
    fixture.reject("dense.lora_a exceeds available FP32 staging memory");
}

/// Every charge of the C++ reader, at the sizes of its types: the file, the
/// descriptors, 72 bytes per site, 240 per tensor, the task name and its
/// terminator, 64 per pair and the FP32 factors, in that order.
#[test]
fn the_staging_charges_are_the_cpp_readers() {
    let mut fixture = Fixture::new();
    fixture.write(&meta(), &factors());
    let bytes = std::fs::read(&fixture.path).unwrap();
    let mut allowance = usize::MAX;
    Gguf::parse_single_file(&bytes, &mut allowance).unwrap();
    let descriptors = usize::MAX - allowance;
    let floats = 6 + 10 + 42 + 30 + 38 + 14;
    let fixed = bytes.len() + descriptors + 3 * 72 + 6 * 240 + "test".len() + 1 + 3 * 64;
    fixture.budget = fixed + 4 * floats;
    assert_eq!(fixture.read().unwrap().pairs.len(), 3);
    // The pairs stage in name order: dense, embed, then expert.
    fixture.budget -= 1;
    fixture.reject("expert.lora_b exceeds available FP32 staging memory");
    fixture.budget = fixed + 4 * 6 - 1;
    fixture.reject("dense.lora_a exceeds available FP32 staging memory");
    fixture.budget = fixed - 1;
    fixture.reject("factor pairs exceeds available registration staging memory");
    fixture.budget = fixed - 3 * 64 - 1;
    fixture.reject("adapter.lora.task_name exceeds available registration staging memory");
    fixture.budget = bytes.len() + descriptors + 3 * 72 + 6 * 240 - 1;
    fixture.reject("factor index exceeds available registration staging memory");
    fixture.budget = bytes.len() + descriptors + 3 * 72 - 1;
    fixture.reject("site index exceeds available registration staging memory");
    fixture.budget = bytes.len() + descriptors - 1;
    fixture.reject(&header_limit(descriptors - 1));
}

#[test]
fn pairs_bind_to_their_declared_sites() {
    let mut fixture = Fixture::new();
    fixture.write(&meta(), &factors());
    let good = fixture.read().unwrap();
    assert_eq!(good.pairs.len(), 3);
    assert_eq!(good.alpha, 2.0);
    assert_eq!(good.task_name, "test");
    assert_eq!(good.prompt_prefix, "");
    assert_eq!(good.fingerprint.len(), 64);
    assert!(good.fingerprint.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    assert_eq!(good.pairs[0].a.len(), 6);
    assert_eq!(good.pairs[2].a.len(), 42);
    let bound: Vec<_> = good.pairs.iter().map(|p| (p.declaration, p.rank)).collect();
    assert_eq!(bound, [(0, 2), (2, 2), (1, 2)]);

    // The declaration index names the exact site.
    fixture.sites.insert(0, site("other-name", 0, TextLayout::Dense, 4, 8));
    fixture.write(&meta(), &factors()[..2]);
    assert_eq!(fixture.read().unwrap().pairs[0].declaration, 1);
    fixture.sites.remove(0);

    // F16 and BF16 factors widen to the same values as F32 ones.
    let mut f32_factors = factors();
    for f in &mut f32_factors {
        f.ty = GgmlType::F32;
    }
    fixture.write(&meta(), &f32_factors);
    let f32 = fixture.read().unwrap();
    for (good, f32) in good.pairs.iter().zip(&f32.pairs) {
        assert_eq!((&good.a, &good.b), (&f32.a, &f32.b));
    }
    assert_ne!(good.fingerprint, f32.fingerprint);
    // The fingerprint is the file's.
    assert_eq!(fixture.read().unwrap().fingerprint, f32.fingerprint);
}

#[test]
fn half_factors_widen_exactly() {
    let fixture = Fixture::new();
    let halves = [
        1.0,
        -2.0f32.powi(-14),
        2.0f32.powi(-24),
        -1023.0 * 2.0f32.powi(-24),
        65504.0,
        -0.0,
        0.5,
        3.0,
        -1.5,
        0.25,
    ];
    let mut f = factors()[..2].to_vec();
    f[1].values = halves.to_vec();
    // BF16 keeps the exponent range of F32.
    let brains =
        [2.0f32.powi(-126), -2.0f32.powi(100), 1.0, -0.5, f32::from_bits(0x0001_0000), 6.0];
    f[0].ty = GgmlType::Bf16;
    f[0].values = brains.to_vec();
    fixture.write(&meta(), &f);
    let adapter = fixture.read().unwrap();
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&adapter.pairs[0].a), bits(&brains));
    assert_eq!(bits(&adapter.pairs[0].b), bits(&halves));
}

#[test]
fn invalid_factors_are_refused() {
    let mut fixture = Fixture::new();
    fixture.corrupt(
        |f| {
            f.pop();
        },
        "embed.lora_b is missing",
    );
    fixture.corrupt(
        |f| {
            f.remove(4);
        },
        "embed.lora_a is missing",
    );
    fixture.corrupt(
        |f| {
            f[0].dims[1] = 513;
            f[1].dims[0] = 513;
        },
        "dense.lora_a rank must be 1..512",
    );
    fixture.corrupt(
        |f| f[1].dims[0] = 1,
        "dense.lora_b dimensions disagree with rank or declared site",
    );
    fixture.corrupt(
        |f| f[3].dims[2] = 1,
        "expert.lora_b dimensions disagree with rank or declared site",
    );
    fixture
        .corrupt(|f| f[4].dims.swap(0, 1), "embed.lora_a dimensions disagree with declared site");
    fixture.corrupt(
        |f| {
            f[2].dims.pop();
        },
        "expert.lora_a dimensions disagree with declared site",
    );
    fixture.corrupt(|f| f[1].offset = Some(0), "dense.lora_b overlaps another factor");
    // expert.lora_b starts inside expert.lora_a's 84 bytes at 64.
    fixture.corrupt(|f| f[3].offset = Some(128), "expert.lora_b overlaps another factor");
    fixture.corrupt(|f| f[1].name = f[0].name.clone(), "Duplicate GGUF tensor name: dense.lora_a");
    fixture.corrupt(
        |f| f[0].name = "dora_magnitude".into(),
        "dora_magnitude requires .lora_a or .lora_b",
    );
    fixture.corrupt(
        |f| {
            f[0].name = "layer.dense.lora_a".into();
            f[1].name = "layer.dense.lora_b".into();
        },
        "layer.dense has no declared site (this model accepts factors only for dense, expert and \
         embed)",
    );
    let mut declared = fixture.sites.clone();
    declared[0].name = "blk.0.attn_output.weight".into();
    declared[1].name = "blk.1.attn_output.weight".into();
    declared[2].name = "token_embd.weight".into();
    let error =
        read_text_adapter(&fixture.path, "fixture", &declared, fixture.budget, &[]).unwrap_err();
    assert!(
        error.ends_with(
            "embed has no declared site (this model accepts factors only for attn_output and \
             token_embd)"
        ),
        "{error}"
    );
    fixture.sites[0].inputs = 32;
    fixture.corrupt(
        |f| {
            f[0].dims = vec![32, 2];
            f[0].ty = GgmlType::Q8_0;
        },
        "dense.lora_a requires F32, F16 or BF16 factors",
    );
    fixture.sites[0].inputs = 3;
    let mut max_rank = factors();
    max_rank[0].dims[1] = u64::from(TEXT_LORA_MAX_RANK);
    max_rank[1].dims[0] = u64::from(TEXT_LORA_MAX_RANK);
    fixture.write(&meta(), &max_rank);
    assert_eq!(fixture.read().unwrap().pairs[0].rank, TEXT_LORA_MAX_RANK);
}

#[test]
fn sites_are_declared_once_and_bound_once() {
    let mut fixture = Fixture::new();
    fixture.write(&meta(), &factors());
    fixture.sites[2].id = 0;
    fixture.reject("embed overlaps an already bound site");
    fixture.sites[2].id = 2;
    fixture.sites.push(fixture.sites[0].clone());
    fixture.reject("dense is declared twice");
}

#[test]
fn metadata_is_checked() {
    let fixture = Fixture::new();
    fixture.write(&text_lora_metadata("other"), &factors());
    fixture.reject("general.architecture must be fixture");
    let mut untyped = GgufBuilder::new();
    untyped.add_string("general.architecture", "fixture").add_string("adapter.type", "lora");
    fixture.write(&untyped, &factors());
    fixture.reject("general.type must be adapter");
    let mut control = GgufBuilder::new();
    control
        .add_string("general.type", "adapter")
        .add_string("general.architecture", "fixture")
        .add_string("adapter.type", "control_vector");
    fixture.write(&control, &factors());
    fixture.reject("adapter.type must be lora");

    for (alpha, why) in [
        (1.0, "conflicting adapter.lora.alpha and adapter.lora_alpha"),
        (f32::INFINITY, "adapter.lora.alpha requires a finite F32"),
    ] {
        let mut m = meta();
        m.add_f32("adapter.lora.alpha", alpha);
        fixture.write(&m, &factors());
        fixture.reject(why);
    }
    // The stored type counts: an exact FLOAT64 alpha is still refused.
    let mut wide = text_lora_metadata("fixture");
    wide.add_f64("adapter.lora_alpha", 2.0);
    fixture.write(&wide, &factors());
    fixture.reject("adapter.lora_alpha requires a finite F32");

    let mut split = meta();
    split.add_u32("split.count", 2);
    fixture.write(&split, &factors());
    fixture.reject("expected one GGUF file (invalid or split declaration)");
    let mut activated = meta();
    activated.add_i32_array("adapter.alora.invocation_tokens", &[1, 2]);
    fixture.write(&activated, &factors());
    fixture.reject("adapter.alora.invocation_tokens is unsupported");
    let mut dora = meta();
    dora.add_bool("adapter.lora.use_dora", false);
    fixture.write(&dora, &factors());
    fixture.reject("adapter.lora.use_dora is unsupported");
    let mut numbered = meta();
    numbered.add_u32("adapter.lora.prompt_prefix", 1);
    fixture.write(&numbered, &factors());
    fixture.reject("adapter.lora.prompt_prefix requires a string");
    fixture.write(&meta(), &[]);
    fixture.reject("no factor pairs");

    let mut canonical = meta();
    canonical.add_f32("adapter.lora.alpha", 2.0);
    fixture.write(&canonical, &factors());
    assert_eq!(fixture.read().unwrap().alpha, 2.0);
    let mut missing = text_lora_metadata("fixture");
    fixture.write(&missing, &factors());
    assert_eq!(fixture.read().unwrap().alpha, 0.0);
    missing.add_f32("adapter.lora.alpha", 0.0);
    fixture.write(&missing, &factors());
    assert_eq!(fixture.read().unwrap().alpha, 0.0);

    // The last value of the last factor.
    let mut bytes = std::fs::read(&fixture.path).unwrap();
    let end = bytes.len();
    bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(&fixture.path, bytes).unwrap();
    fixture.reject("embed.lora_b contains a nonfinite factor");
}

#[test]
fn unreadable_files_are_named() {
    let directory = TemporaryDirectory::new("gufo-text-lora");
    let missing = directory.path().join("missing.gguf");
    let read = |path: &Path| read_text_adapter(path, "fixture", &sites(), usize::MAX, &[]);
    assert_eq!(
        read(&missing).unwrap_err(),
        format!("{}: cannot read adapter file size", missing.display())
    );
    let short = directory.path().join("short.gguf");
    std::fs::write(&short, b"GGUF").unwrap();
    assert_eq!(
        read(&short).unwrap_err(),
        format!("{}: Invalid memory buffer for GGUF", short.display())
    );
}
