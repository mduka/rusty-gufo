//! Tiny in-memory GGUF files for refusal tests (`tests/nemochonk_gguf_builder.hpp`).

#![allow(dead_code)]

/// A metadata value (`Value`).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    U32Array(Vec<u32>),
    /// Not in the C++ builder: counts some writers store signed.
    I32Array(Vec<i32>),
}

/// One metadata entry (`Kv`).
#[derive(Debug, Clone, PartialEq)]
pub struct Kv {
    pub key: String,
    pub value: Value,
}

impl Kv {
    pub fn new(key: impl Into<String>, value: Value) -> Self {
        Self { key: key.into(), value }
    }
}

/// A tensor descriptor (`TensorSpec`): its ggml type id and the payload
/// bytes reserved for it in the data section.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSpec {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub bytes: u64,
}

impl TensorSpec {
    pub fn new(name: &str, dims: &[u64], ty: u32, bytes: u64) -> Self {
        Self { name: name.into(), dims: dims.to_vec(), ty, bytes }
    }
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            string(out, s);
        }
        Value::U32(u) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&u.to_le_bytes());
        }
        Value::F32(f) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&f.to_le_bytes());
        }
        Value::Bool(b) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*b));
        }
        Value::U32Array(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for x in values {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Value::I32Array(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for x in values {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// A GGUF v3 image (`BuildGguf`): `kvs` in order, then `tensors` laid out
/// back to back (32-byte aligned) with zeroed payloads.
pub fn build_gguf(kvs: &[Kv], tensors: &[TensorSpec]) -> Vec<u8> {
    let (mut image, size) = build_header(kvs, tensors);
    image.resize(size as usize, 0);
    image
}

/// The image of [`build_gguf`] without its payloads, and the size with them:
/// the tensors of a model are too large for memory, not for a sparse file.
pub fn build_header(kvs: &[Kv], tensors: &[TensorSpec]) -> (Vec<u8>, u64) {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        string(&mut out, &kv.key);
        value(&mut out, &kv.value);
    }
    let mut offset = 0u64;
    for t in tensors {
        string(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += t.bytes.next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    let size = out.len() as u64 + offset;
    (out, size)
}
