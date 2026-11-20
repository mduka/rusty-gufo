//! A request whose condition caches do not fit into the free device memory
//! is refused as `InsufficientMemory` before they fill (the server's 503),
//! with its `event=memory_check` line, and leaves the model usable: Gufo
//! v0.35.0's memory check of large requests (#1212). The free memory is
//! capped through `gufo_hip::cap_reported_device_free`, never exhausted.
//!
//! cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu,models --test memory

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use gufo_qwen_image_21::{GenerateError, MemoryEvent, Model, Request};

#[test]
fn large_requests_beyond_free_memory_are_refused() {
    let model = Model::load(&common::model_root()).unwrap();
    // Two references of about one megapixel each: more than 6144
    // condition rows.
    let large = Request {
        prompt: "Put the second object next to the first.".into(),
        images: vec![common::pattern(300, 500, 1), common::pattern(96, 64, 2)],
        width: 256,
        height: 256,
        steps: 2,
        seed: 3,
        ..Request::default()
    };
    gufo_hip::cap_reported_device_free(1 << 30);
    let refused = model.generate(&large, None, None);
    gufo_hip::cap_reported_device_free(usize::MAX);
    let Err(GenerateError::InsufficientMemory { message, events }) = refused else {
        panic!("expected InsufficientMemory, got {refused:?}");
    };
    assert!(
        message.starts_with("Qwen-Image needs about ")
            && message.ends_with(" GiB are free; use fewer or smaller reference images")
            && message.contains(" condition rows, but only 1 GiB are free"),
        "{message}"
    );
    let [
        MemoryEvent::Check {
            need, available, ..
        },
    ] = events[..]
    else {
        panic!("{events:?}");
    };
    assert_eq!(available, 1 << 30);
    assert!(need > available);
    assert!(events[0].line().starts_with("event=memory_check need_mib="));
    assert!(!model.device_lost());
    // The model stays usable: the same request now fits and reports its
    // check, a small one none.
    let generation = model.generate(&large, None, None).unwrap();
    assert!(matches!(
        generation.metrics.memory_check,
        Some(MemoryEvent::Check { .. })
    ));
    assert_eq!(generation.metrics.guidance_scale, 1.0);
    let small = Request {
        prompt: "A red cube on a white table.".into(),
        width: 256,
        height: 256,
        steps: 2,
        seed: 42,
        ..Request::default()
    };
    let generation = model.generate(&small, None, None).unwrap();
    assert_eq!(generation.metrics.memory_check, None);
    assert!(!model.device_lost());
}
