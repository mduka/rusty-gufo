//! The image path against the C++ build: what `tests/reference/vision_dump.cpp`
//! wrote of synthetic images, of files and of prompts with images must come
//! out here bit for bit: the decoded and the preprocessed pixels, the
//! encoder's rows, the prompts' tokens and image positions, and the answers.
//! A prompt whose passes pause between layer groups answers the same.
//!
//! `cargo test --profile gpu-test -p gufo-nemochonk-nano --features
//! gpu,models --test vision_model`, with `GUFO_NEMOCHONK_NANO_MODEL`,
//! `GUFO_NEMOCHONK_NANO_MTP_MODEL`, `GUFO_NEMOCHONK_NANO_MMPROJ` and
//! `GUFO_NEMOCHONK_NANO_FIXTURES`, whose `vision` directory holds the files
//! (`images`) and `vision.txt`. A missing model, device or fixture fails:
//! none of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use gufo_cache::Adapter;
use gufo_core::image::Image;
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ImageDetail, ImagePart, PromptContext, TextModelRunner,
    TextRunnerState,
};
use gufo_engine_runner::InventoryAdapter;
use gufo_engine_runner::testing::{Guard, sync, sync_in_groups};
use gufo_hip::Stream;
use gufo_nemochonk_nano::runner::{NemoChonkEngine, NemoChonkRunner, RunnerOptions, load};
use gufo_nemochonk_nano::vision::{Projector, VisionEncoder, decode_image, plan_grid, preprocess};

const CONTEXT: u32 = 16384;
const TOKENS: usize = 48;

fn path(name: &str) -> PathBuf {
    let value = std::env::var_os(name).filter(|value| !value.is_empty());
    value.unwrap_or_else(|| panic!("{name} must be set for this test")).into()
}

/// FNV-1a over 32-bit words.
fn fnv(words: impl IntoIterator<Item = u32>) -> u64 {
    words.into_iter().fold(14_695_981_039_346_656_037, |hash, word| {
        (hash ^ u64::from(word)).wrapping_mul(1_099_511_628_211)
    })
}

/// A gradient with noise (`Synthetic`).
fn synthetic(width: u32, height: u32) -> Image {
    let mut noise = 0x9e37_79b9 ^ (width * 131 + height);
    let mut pixels = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let smooth = ((x * (c + 1) + y * (3 - c)) >> 2) & 255;
                pixels.push(((smooth * 3 + (noise >> 24)) >> 2) as u8);
            }
        }
    }
    Image { width, height, pixels }
}

/// The files of `images` in name order.
fn files() -> Vec<(String, Arc<Vec<u8>>)> {
    let images = path("GUFO_NEMOCHONK_NANO_FIXTURES").join("vision/images");
    let mut files: Vec<_> = std::fs::read_dir(&images)
        .unwrap_or_else(|e| panic!("{}: {e}", images.display()))
        .map(|entry| {
            let entry = entry.unwrap();
            let bytes = std::fs::read(entry.path()).unwrap();
            (entry.file_name().into_string().unwrap(), Arc::new(bytes))
        })
        .collect();
    files.sort();
    files
}

fn encode(encoder: &VisionEncoder, stream: &Stream, name: &str, image: &Image) -> String {
    let grid = plan_grid(image.width as usize, image.height as usize);
    let pixels = preprocess(image, grid);
    let rows = encoder.encode_pixels(&pixels, grid).unwrap();
    let mut host = vec![0f32; rows.rows.len()];
    stream.download(rows.rows.view(), &mut host).unwrap();
    format!(
        "{name}: {}x{} {:016x} grid {}x{} {:016x} {:016x}",
        image.width,
        image.height,
        fnv(image.pixels.iter().map(|&byte| u32::from(byte))),
        grid.cols,
        grid.rows,
        fnv(pixels.iter().map(|value| value.to_bits())),
        fnv(host.iter().map(|value| value.to_bits())),
    )
}

fn message(role: ChatRole, text: &str, images: &[(usize, &Arc<Vec<u8>>)]) -> ChatMessage {
    let part = |&(offset, bytes): &(usize, &Arc<Vec<u8>>)| ImagePart {
        offset,
        bytes: Arc::clone(bytes),
        detail: ImageDetail::Auto,
    };
    ChatMessage { images: images.iter().map(part).collect(), ..ChatMessage::new(role, text) }
}

/// The request's prompt and its answer, prefilled in passes of `groups`
/// layer groups.
fn answer(
    runner: &NemoChonkRunner,
    adapter: &InventoryAdapter<NemoChonkEngine>,
    messages: &[ChatMessage],
    groups: usize,
) -> String {
    let request = ChatRequest { messages: messages.to_vec(), ..ChatRequest::default() };
    let prompt = runner.prepare_prompt(&request).unwrap().unwrap();
    let ids = &prompt.tokens;
    let mut out = format!(
        "{} tokens {:016x}, stable {}, shared {}\n",
        ids.len(),
        fnv(ids.iter().copied()),
        prompt.cache_prefix_tokens,
        prompt.shared_prefix_tokens,
    );
    let context = prompt.context.as_ref().unwrap();
    for prefix in context.cache_prefixes() {
        let before = if prefix.identity.is_empty() { "nothing" } else { "images" };
        writeln!(out, "image at {} after {before}", prefix.token_count).unwrap();
    }
    let mut slot = adapter.create_slot(Arc::new(Guard::default())).unwrap();
    slot.set_stop_at_eos(true).unwrap();
    runner.set_prompt_context(&mut slot, Some(context)).unwrap();
    if groups == 1 {
        sync(runner, &mut slot, ids);
    } else {
        assert!(sync_in_groups(runner, &mut slot, ids, groups) > 0, "no pass paused");
    }
    runner.reconcile_state(&mut slot, ids.len()).unwrap();
    let config = SamplingConfig { seed: 0, ..SamplingConfig::default() };
    let mut sampler = SamplerState::new(config, ids).unwrap();
    let (mut count, mut drafted, mut accepted) = (0, 0, 0);
    while count < TOKENS {
        let step = runner.decode_step(&mut slot, TOKENS - count, &mut sampler).unwrap();
        drafted += step.draft_tokens;
        accepted += step.draft_accepted_tokens;
        for selection in &step.selections {
            write!(out, "{} ", selection.token).unwrap();
            sampler.accept(selection.token).unwrap();
        }
        count += step.selections.len();
        if step.stop {
            break;
        }
    }
    writeln!(out, "\n{accepted} of {drafted} drafts kept").unwrap();
    out
}

#[test]
fn images_match_cpp() {
    let reference = path("GUFO_NEMOCHONK_NANO_FIXTURES").join("vision/vision.txt");
    let reference = std::fs::read_to_string(&reference)
        .unwrap_or_else(|e| panic!("{}: {e}", reference.display()));
    let mut scenarios = reference.split("== ");
    let mut encodes = scenarios.next().unwrap().lines();
    let mut failures = Vec::new();
    let mut check = |name: &str, ours: &str, theirs: &str| {
        let same = ours == theirs;
        println!("{name}: {}", if same { "equal" } else { "DIFFERENT" });
        if !same {
            failures.push(format!("{name}:\n{ours}\nC++:\n{theirs}"));
        }
    };

    let files = files();
    let projector = Projector::open(&path("GUFO_NEMOCHONK_NANO_MMPROJ")).unwrap();
    {
        let encoder = VisionEncoder::new(&projector).unwrap();
        let stream = Stream::new().unwrap();
        let sizes = [
            (1, 1),
            (28, 28),
            (30, 700),
            (200, 333),
            (448, 448),
            (640, 480),
            (1021, 767),
            (1540, 28),
            (900, 1540),
            (3080, 1540),
            (1540, 1540),
            (4000, 3000),
            (17, 5000),
        ];
        for (width, height) in sizes {
            let ours = encode(&encoder, &stream, "synthetic", &synthetic(width, height));
            check(&format!("{width}x{height}"), &ours, encodes.next().unwrap());
        }
        for (name, bytes) in &files {
            let ours = encode(&encoder, &stream, name, &decode_image(bytes).unwrap());
            check(name, &ours, encodes.next().unwrap());
        }
        assert_eq!(encodes.next(), None, "images the reference has beyond these");
    }

    let runner = load(&RunnerOptions {
        model_path: path("GUFO_NEMOCHONK_NANO_MODEL"),
        mtp_model_path: Some(path("GUFO_NEMOCHONK_NANO_MTP_MODEL")),
        vision_model_path: Some(path("GUFO_NEMOCHONK_NANO_MMPROJ")),
        max_context: CONTEXT,
        max_draft_tokens: 7,
        ..RunnerOptions::default()
    })
    .unwrap();
    let adapter = InventoryAdapter::new(Arc::clone(runner.engine()), b"vision".to_vec()).unwrap();
    use ChatRole::{Assistant, System, User};
    let image = |i: usize| &files[i].1;
    let lines: String = (0..700).map(|i| format!("line {i}\n")).collect();
    let long = format!("{lines}What does the image show?");
    let prompts = [
        ("one", vec![message(User, "Describe this image in detail.", &[(0, image(0))])]),
        (
            "two",
            vec![
                message(System, "You answer briefly.", &[]),
                message(User, "First: , then: . What differs?", &[(7, image(1)), (15, image(0))]),
            ],
        ),
        (
            "history",
            vec![
                message(User, "What is this?", &[(0, image(0))]),
                message(Assistant, "A photograph.", &[]),
                message(User, "And this?", &[(9, image(2))]),
            ],
        ),
        ("long", vec![message(User, &long, &[(lines.len(), image(1))])]),
    ];
    for (name, messages) in &prompts {
        let theirs = scenarios.next().unwrap().strip_prefix(&format!("{name}\n")).unwrap();
        check(name, &answer(&runner, &adapter, messages, 1), theirs);
        check(&format!("{name} in groups"), &answer(&runner, &adapter, messages, 5), theirs);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
