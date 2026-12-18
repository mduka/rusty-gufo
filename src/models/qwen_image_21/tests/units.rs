//! The image, schedule and validation cases of the C++ test
//! (`tests/models/qwen_image_21/model_test.cpp`), Turbo's schedule and the
//! adapter selection included; no device or checkpoint.

#![allow(clippy::unwrap_used)]

use gufo_core::json;
use gufo_core::text::ErrorKind;
use gufo_qwen_image_21::image::{
    decode_image, encode_png, flow_sigmas, initial_noise_seed, resize_image, resolve_guidance,
    strength_tail, token_mask, validate_request,
};
use gufo_qwen_image_21::weights::read_sampling_config;
use gufo_qwen_image_21::{Image, Lora, Mask, Request, SamplingConfig};

fn small() -> Image {
    Image {
        width: 2,
        height: 2,
        rgba: vec![255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 127, 63, 21, 255],
    }
}

#[test]
fn png_round_trips_every_byte() {
    let image = small();
    assert_eq!(decode_image(&encode_png(&image).unwrap()).unwrap(), image);
    let mut textured = Image { width: 65, height: 17, rgba: vec![0; 65 * 17 * 4] };
    for (i, value) in textured.rgba.iter_mut().enumerate() {
        *value = ((i * 73) ^ (i >> 3)) as u8;
    }
    assert_eq!(decode_image(&encode_png(&textured).unwrap()).unwrap(), textured);
}

#[test]
fn resize_follows_pillow_rgba_lanczos() {
    let image = small();
    assert_eq!(resize_image(&image, 2, 2).unwrap().rgba, image.rgba);
    // Premultiplication, two uint8 passes, unpremultiplication.
    let resized: [u8; 64] = [
        255, 0, 0, 255, 225, 33, 0, 254, 87, 180, 0, 151, 0, 255, 0, 80, 255, 0, 0, 196, 215, 37,
        1, 186, 103, 131, 6, 167, 63, 238, 10, 141, 255, 0, 0, 59, 179, 46, 10, 98, 120, 81, 16,
        187, 132, 106, 22, 220, 0, 0, 0, 0, 8, 102, 51, 30, 130, 48, 23, 203, 175, 61, 29, 255,
    ];
    assert_eq!(resize_image(&image, 4, 4).unwrap().rgba, resized);
}

#[test]
fn flow_schedule_ends_at_the_terminal_sigma_and_zero() {
    let schedule = flow_sigmas(40, 4096).unwrap();
    assert_eq!(schedule.len(), 41);
    assert_eq!((schedule[0], schedule[40]), (1.0, 0.0));
    assert!((schedule[39] - 0.02).abs() < 1e-6);
    assert!(schedule.windows(2).all(|w| w[1].is_finite() && w[1] < w[0]));
    assert!(flow_sigmas(1, 4096).is_err());
}

/// Turbo's eight checkpoint sigmas from independent checkpoint metadata
/// (not a call to the native schedule builder), the base schedule, and the
/// configurations and step counts each refuses.
#[test]
fn turbo_schedule_comes_from_the_checkpoint() {
    let turbo_index = json::parse(
        br#"{"sample_sigmas":
        [1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568]}"#,
    )
    .unwrap();
    let turbo_scheduler = json::parse(
        br#"{
        "_class_name":"FlowMatchEulerDiscreteScheduler",
        "base_image_seq_len":256,"max_image_seq_len":8192,
        "base_shift":0.5,"max_shift":0.9,"num_train_timesteps":1000,
        "time_shift_type":"exponential","shift":1.0,"shift_terminal":null,
        "use_dynamic_shifting":false,"invert_sigmas":false,
        "stochastic_sampling":false,"use_beta_sigmas":false,
        "use_exponential_sigmas":false,"use_karras_sigmas":false}"#,
    )
    .unwrap();
    let turbo = read_sampling_config(&turbo_index, &turbo_scheduler).unwrap();
    let expected =
        vec![1.0, 0.978453f32, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0];
    assert!(turbo.is_turbo() && turbo.default_steps() == 8);
    assert_eq!(turbo.resolve_steps(0).unwrap(), 8);
    assert_eq!(turbo.resolve_steps(8).unwrap(), 8);
    assert_eq!(turbo.sigmas(0, 256).unwrap(), expected);
    assert_eq!(turbo.sigmas(8, 8160).unwrap(), expected);
    let base = SamplingConfig::default();
    assert!(!base.is_turbo());
    assert_eq!(base.resolve_steps(0).unwrap(), 40);
    assert_eq!(base.sigmas(0, 4096).unwrap(), flow_sigmas(40, 4096).unwrap());
    let mut base_scheduler = turbo_scheduler.clone();
    base_scheduler.set("use_dynamic_shifting", true);
    base_scheduler.set("shift_terminal", 0.02);
    assert!(!read_sampling_config(&json::Value::object(), &base_scheduler).unwrap().is_turbo());
    let rejected = |index: &json::Value, scheduler: &json::Value| {
        let error = read_sampling_config(index, scheduler).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Runtime, "{}", error.message());
    };
    rejected(&turbo_index, &base_scheduler);
    rejected(&json::Value::object(), &turbo_scheduler);
    for sigmas in [
        "[]",
        "[1,0.5]",
        "[1,1,0.9,0.8,0.7,0.6,0.5,0.4]",
        "[1,0.9,0.8,0.7,0.6,0.5,0.4,0]",
        "[1,0.9,0.8,0.7,0.6,0.5,0.4,1e-100]",
        "[1,0.9,0.8,0.7,0.6,0.5,0.4,\"x\"]",
    ] {
        let index = json::parse(format!(r#"{{"sample_sigmas":{sigmas}}}"#).as_bytes()).unwrap();
        rejected(&index, &turbo_scheduler);
    }
    for steps in [2, 7, 9, 40, 100] {
        let error = turbo.resolve_steps(steps).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.message(), "Qwen-Image-2.1-Turbo requires its fixed eight-step schedule");
    }
    // Zero (the default) passes request validation; the runner resolves it.
    validate_request(&Request::default()).unwrap();
}

#[test]
fn adapter_selections_are_validated_like_cpp() {
    let lora = |name: &str, scale: f32| Lora { name: name.into(), scale };
    validate_request(&Request {
        prompt: "a red cube".into(),
        loras: vec![lora("style", 0.8), lora("ink", -10.0)],
        ..Request::default()
    })
    .unwrap();
    let seventeen: Vec<Lora> = (0..17).map(|i| lora(&format!("a{i}"), 1.0)).collect();
    for loras in [
        seventeen,
        vec![lora("", 1.0)],
        vec![lora("style", 1.0), lora("style", 0.5)],
        vec![lora("style", f32::NAN)],
        vec![lora("style", f32::INFINITY)],
        vec![lora("style", 10.5)],
    ] {
        let error =
            validate_request(&Request { prompt: "a red cube".into(), loras, ..Request::default() })
                .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
}

#[test]
fn requests_are_validated_like_cpp() {
    validate_request(&Request { prompt: "a red cube".into(), ..Request::default() }).unwrap();
    // Every recommended Qwen-Image-2.1 size is accepted (#1324).
    for (width, height) in [(2048, 2048), (2400, 1792), (2528, 1696), (2752, 1536)] {
        for (width, height) in [(width, height), (height, width)] {
            validate_request(&Request {
                prompt: "a red cube".into(),
                width,
                height,
                ..Request::default()
            })
            .unwrap();
        }
    }
    for invalid in [
        Request { width: 31, ..Request::default() },
        Request { steps: 1, ..Request::default() },
        Request { height: 8192, ..Request::default() },
        Request { width: 2432, height: 1952, ..Request::default() },
    ] {
        let error = validate_request(&invalid).unwrap_err();
        assert_eq!(error.kind(), gufo_core::text::ErrorKind::InvalidArgument);
    }
}

#[test]
fn codec_errors_keep_their_cpp_kind_and_message() {
    use gufo_core::text::ErrorKind;
    use gufo_qwen_image_21::image::encode_rgba_png;
    let cases: [(&[u8], &str); 3] = [
        (b"short", "invalid or oversized input image"),
        (b"\x89PNG\r\n\x1a\nbroken", "invalid PNG image"),
        (b"neither png nor jpeg", "image must be PNG, JPEG or WebP"),
    ];
    for (bytes, message) in cases {
        let error = decode_image(bytes).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{message}");
        assert_eq!(error.message(), message);
    }
    let error = encode_rgba_png(2, 2, &[0; 3]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.message(), "invalid RGBA image dimensions");
}

#[test]
fn a_missing_checkpoint_reports_the_cpp_error() {
    let error =
        gufo_qwen_image_21::weights::Weights::load(std::path::Path::new("/nonexistent/qwen-image"))
            .err()
            .unwrap();
    assert_eq!(error.kind(), gufo_core::text::ErrorKind::Runtime);
    assert_eq!(
        error.message(),
        "cannot read Qwen-Image metadata: /nonexistent/qwen-image/model_index.json"
    );
}

/// Initial noise never repeats the noise that generated a reference at the
/// same seed and size, and re-editing the result draws anew.
#[test]
fn edit_noise_binds_its_references() {
    let image = small();
    assert_eq!(initial_noise_seed(42, &[], None).unwrap(), 42);
    assert_eq!(initial_noise_seed(0, &[], None).unwrap(), 0);
    let edit = initial_noise_seed(42, std::slice::from_ref(&image), None).unwrap();
    // Upstream's independent hashlib SHA-256 golden: little-endian fields
    // and digest.
    assert_eq!(edit, 9_781_428_742_393_689_377);
    assert_eq!(initial_noise_seed(42, std::slice::from_ref(&image), None).unwrap(), edit);
    assert_ne!(initial_noise_seed(43, std::slice::from_ref(&image), None).unwrap(), edit);
    let seed = |images: &[Image]| initial_noise_seed(42, images, None).unwrap();
    let mut changed = image.clone();
    changed.rgba[0] ^= 1;
    assert_ne!(seed(std::slice::from_ref(&changed)), edit);
    let mut alpha = image.clone();
    alpha.rgba[3] ^= 1;
    assert_ne!(seed(std::slice::from_ref(&alpha)), edit);
    let pair = seed(&[image.clone(), alpha.clone()]);
    assert_ne!(pair, edit);
    assert_ne!(pair, seed(&[alpha, image.clone()]));
    let reshaped = Image { width: 1, height: 4, ..image.clone() };
    assert_ne!(seed(&[reshaped]), edit);
    let roundtrip = decode_image(&encode_png(&image).unwrap()).unwrap();
    assert_eq!(seed(&[roundtrip]), edit);
    // Image to image: the start image binds its own noise stream.
    let references = [image.clone(), image.clone()];
    let start = initial_noise_seed(42, &[], Some(&image)).unwrap();
    assert_ne!(start, 42);
    assert_ne!(start, edit);
    assert_ne!(initial_noise_seed(42, &references, Some(&image)).unwrap(), start);
    assert!(initial_noise_seed(42, &[Image { width: 0, ..image }], None).is_err());
}

/// Diffusers' img2img strength: the last int-truncated `steps * strength`
/// steps of the requested schedule, at least one; the fixed Turbo schedule
/// truncates the same way.
#[test]
fn strength_runs_the_tail_of_the_schedule() {
    let schedule = flow_sigmas(40, 4096).unwrap();
    assert_eq!(strength_tail(schedule.clone(), 1.0).unwrap(), schedule);
    let base = SamplingConfig::default();
    let half = base.denoise_sigmas(40, 0.5, 4096).unwrap();
    assert_eq!(half.len(), 21);
    assert_eq!(half[20], 0.0);
    assert_eq!(half[..], schedule[20..]);
    assert_eq!(strength_tail(flow_sigmas(20, 1024).unwrap(), 0.6).unwrap().len(), 13);
    // 25 * 0.56 is 14.000000000000002 in double; Python's
    // int(25 - 25 * 0.56) skips 10 steps, so 15 run, as in Diffusers.
    assert_eq!(strength_tail(flow_sigmas(25, 1024).unwrap(), 0.56).unwrap().len(), 16);
    assert_eq!(strength_tail(schedule.clone(), 0.01).unwrap().len(), 2);
    assert!(strength_tail(schedule, 0.0).is_err());
    let turbo = SamplingConfig {
        sample_sigmas: vec![
            1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
        ],
    };
    let full = turbo.sigmas(0, 256).unwrap();
    let turbo_half = turbo.denoise_sigmas(0, 0.5, 256).unwrap();
    assert_eq!(turbo_half[..], full[full.len() - 5..]);
}

/// An omitted scale is unguided, also with a negative prompt, as the
/// Qwen-Image-2.1 pipeline's `true_cfg_scale` default of 1; the guidance
/// and strength fields are validated with the C++ messages.
#[test]
fn guidance_and_strength_requests_are_validated() {
    assert_eq!(resolve_guidance(&Request::default()), 1.0);
    assert_eq!(
        resolve_guidance(&Request { negative_prompt: "blurry".into(), ..Request::default() }),
        1.0
    );
    assert_eq!(resolve_guidance(&Request { guidance_scale: Some(2.5), ..Request::default() }), 2.5);
    for (invalid, message) in [
        (
            Request { guidance_scale: Some(101.0), ..Request::default() },
            "guidance_scale must be between 0 and 100",
        ),
        (
            Request { guidance_scale: Some(-1.0), ..Request::default() },
            "guidance_scale must be between 0 and 100",
        ),
        (
            Request { guidance_scale: Some(f32::NAN), ..Request::default() },
            "guidance_scale must be between 0 and 100",
        ),
        (
            Request { strength: 0.5, ..Request::default() },
            "strength below 1 requires an input image",
        ),
        (Request { strength: 0.0, ..Request::default() }, "strength must be between 0.01 and 1"),
        (
            Request { negative_prompt: "x".repeat(65537), ..Request::default() },
            "negative prompt exceeds 64 KiB",
        ),
    ] {
        let error = validate_request(&invalid).unwrap_err();
        assert_eq!((error.kind(), error.message()), (ErrorKind::InvalidArgument, message));
    }
    validate_request(&Request { init_image: Some(small()), strength: 0.5, ..Request::default() })
        .unwrap();
}

fn mask(width: i32, height: i32, values: Vec<u8>) -> Mask {
    Mask { width, height, values }
}

/// Gufo #2081's inpainting cases: the mask needs the start image's size, at
/// any strength, and selects 16 x 16 tokens after the resize to the output.
#[test]
fn inpainting_masks() {
    assert!(gufo_qwen_image_21::image_model::info().capabilities.inpainting);
    let pixel_mask = mask(2, 2, vec![0, 0, 255, 0]);
    let masked = |mask: Option<Mask>, init: bool| Request {
        init_image: init.then(small),
        mask,
        ..Request::default()
    };
    validate_request(&masked(Some(pixel_mask.clone()), true)).unwrap();
    for invalid in [
        masked(Some(pixel_mask), false),
        masked(Some(mask(1, 2, vec![0, 255])), true),
        masked(Some(mask(2, 2, vec![255])), true),
        // Nonzero but never half selected (OpenAI alpha 200): no token.
        masked(Some(mask(2, 2, vec![55; 4])), true),
        masked(Some(mask(2, 2, vec![0; 4])), true),
    ] {
        let error = validate_request(&invalid).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
    // One value per 16 x 16 token, max-pooled after the resize to the
    // output.
    let mut values = vec![0; 64 * 32];
    values[5 * 64 + 40] = 255; // token (0, 2)
    values[31 * 64 + 63] = 128; // token (1, 3), at the threshold
    values[20 * 64 + 3] = 127; // below it
    let grid = mask(64, 32, values);
    assert_eq!(token_mask(&grid, 64, 32).unwrap(), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    // A start image at another size resizes its mask with it.
    let mut values = vec![0; 32 * 16];
    for y in 0..16 {
        values[y * 32 + 16..y * 32 + 32].fill(255);
    }
    assert_eq!(
        token_mask(&mask(32, 16, values), 64, 32).unwrap(),
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    );
    // An invalid output size, or a mask whose selected pixels fall below the
    // threshold after the resize, is refused.
    let mut values = vec![0; 128 * 64];
    values[10 * 128 + 10] = 255; // a lone pixel averages away at 1/2
    let speck = mask(128, 64, values);
    assert_eq!(token_mask(&speck, 128, 64).unwrap()[0], 1.0);
    for (invalid, width) in [(grid, 72), (speck, 64), (mask(64, 32, vec![127; 64 * 32]), 64)] {
        let error = token_mask(&invalid, width, width / 2).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
}
