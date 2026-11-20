//! Condition caches read in place (`tests/models/qwen_image_21/kernel_test.hip`,
//! `Fused`): the keys of a contiguous head-major attention split into three
//! head-major segments with padded strides give bit-identical outputs, masked
//! and unmasked, for long segments and for short ones inside one 32-key
//! block.
//!
//! cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu --test attention_kernel

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{Bf16, DeviceBuffer, IndexSpec, Stream};
use gufo_qwen_image_21_kernels as k;

const HEADS: usize = 2;
const DIM: usize = 128;
const SENTINEL: u16 = 0x7fc1;

/// BF16 values in [-1, 1] on a 1e-4 grid from a 64-bit LCG.
struct Uniform(u64);

impl Uniform {
    fn bf16(&mut self) -> Bf16 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        Bf16::from_f32(((self.0 >> 33) % 20_001) as f32 / 10_000.0 - 1.0)
    }

    fn values(&mut self, count: usize) -> Vec<Bf16> {
        (0..count).map(|_| self.bf16()).collect()
    }
}

fn device(stream: &Stream, host: &[Bf16]) -> DeviceBuffer<Bf16> {
    let mut buffer = stream.alloc::<Bf16>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download(stream: &Stream, buffer: &DeviceBuffer<Bf16>) -> Vec<u16> {
    let mut host = vec![Bf16(0); buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host.iter().map(|value| value.0).collect()
}

/// Rows `first..first + rows` of every head of `[head][keys][128]`, at a
/// per-head stride of `stride` rows padded with the sentinel.
fn segment(host: &[Bf16], keys: usize, first: usize, rows: usize, stride: usize) -> Vec<Bf16> {
    let mut part = vec![Bf16(SENTINEL); HEADS * stride * DIM];
    for head in 0..HEADS {
        let from = (head * keys + first) * DIM;
        let to = head * stride * DIM;
        part[to..to + rows * DIM].copy_from_slice(&host[from..from + rows * DIM]);
    }
    part
}

#[test]
fn segmented_keys_match_contiguous_attention() {
    let stream = Stream::new().unwrap();
    let mut random = Uniform(43);
    for keys in [512usize, 513, 4132, 8230] {
        let rows = if keys == 513 { 253 } else { 384 };
        let queries = random.values(HEADS * rows * DIM);
        let key_values = random.values(HEADS * keys * DIM);
        let values = random.values(HEADS * keys * DIM);
        let (q, kd, vd) = (
            device(&stream, &queries),
            device(&stream, &key_values),
            device(&stream, &values),
        );
        let limits: Vec<u32> = (0..rows)
            .map(|q| match q % 3 {
                0 => 1,
                1 => keys / 2,
                _ => keys,
            } as u32)
            .collect();
        let bound = u32::try_from(keys + 1).unwrap();
        let mut indices = stream
            .zeroed_indices_with(
                stream.alloc::<u32>(rows).unwrap(),
                IndexSpec::below(bound).signed(),
            )
            .unwrap();
        stream.upload_indices(&limits, &mut indices).unwrap();
        let (h, r, count) = (HEADS as u32, rows as u32, keys as u32);
        for masked in [false, true] {
            let mut contiguous = device(&stream, &vec![Bf16(SENTINEL); rows * HEADS * DIM]);
            if masked {
                k::fused_attention128_masked(
                    &stream,
                    q.as_slice(),
                    kd.as_slice(),
                    vd.as_slice(),
                    contiguous.as_mut_slice(),
                    h,
                    r,
                    count,
                    0,
                    r,
                    indices.view(),
                )
                .unwrap();
            } else {
                k::fused_attention128(
                    &stream,
                    q.as_slice(),
                    kd.as_slice(),
                    vd.as_slice(),
                    contiguous.as_mut_slice(),
                    h,
                    r,
                    count,
                    0,
                    r,
                )
                .unwrap();
            }
            let expected = download(&stream, &contiguous);
            for sizes in [
                [keys / 3, keys / 2 - keys / 3, keys - keys / 2],
                [keys - 40, 9, 31],
            ] {
                let strides = [sizes[0] + 7, sizes[1], sizes[2] + 3];
                let mut parts = Vec::new();
                let mut first = 0;
                for s in 0..3 {
                    parts.push((
                        device(
                            &stream,
                            &segment(&key_values, keys, first, sizes[s], strides[s]),
                        ),
                        device(
                            &stream,
                            &segment(&values, keys, first, sizes[s], strides[s]),
                        ),
                    ));
                    first += sizes[s];
                }
                let mut output = device(&stream, &vec![Bf16(SENTINEL); rows * HEADS * DIM]);
                let (rows0, rows1, rows2) = (sizes[0] as u32, sizes[1] as u32, sizes[2] as u32);
                let (stride0, stride1, stride2) =
                    (strides[0] as u32, strides[1] as u32, strides[2] as u32);
                if masked {
                    k::fused_attention128_segmented_masked(
                        &stream,
                        q.as_slice(),
                        parts[0].0.as_slice(),
                        parts[0].1.as_slice(),
                        rows0,
                        stride0,
                        parts[1].0.as_slice(),
                        parts[1].1.as_slice(),
                        rows1,
                        stride1,
                        parts[2].0.as_slice(),
                        parts[2].1.as_slice(),
                        rows2,
                        stride2,
                        output.as_mut_slice(),
                        h,
                        r,
                        0,
                        r,
                        indices.view(),
                    )
                    .unwrap();
                } else {
                    k::fused_attention128_segmented(
                        &stream,
                        q.as_slice(),
                        parts[0].0.as_slice(),
                        parts[0].1.as_slice(),
                        rows0,
                        stride0,
                        parts[1].0.as_slice(),
                        parts[1].1.as_slice(),
                        rows1,
                        stride1,
                        parts[2].0.as_slice(),
                        parts[2].1.as_slice(),
                        rows2,
                        stride2,
                        output.as_mut_slice(),
                        h,
                        r,
                        0,
                        r,
                    )
                    .unwrap();
                }
                assert!(
                    download(&stream, &output) == expected,
                    "keys {keys}, masked {masked}, segments {sizes:?}"
                );
            }
        }
    }
}
