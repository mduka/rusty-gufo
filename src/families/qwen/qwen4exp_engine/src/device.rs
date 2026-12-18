//! The trunk (and the MTP draft block) in device memory, a port of
//! `DeviceModel::Upload` (`kernels/rocm/device_model.cpp`). Weights keep
//! their GGUF encoding where the kernels decode it; projections of one input
//! are stacked into one Q8_0 matrix, the F32 router and alpha/beta stacks
//! narrowed to F16, and the MTP input projection split into its two halves.
//! Formats the kernels do not decode are re-encoded as Q8_0 on the host
//! (Gufo #1614: an IQ4_NL or Q6_K embedding, Q6_K projections and experts,
//! the Q5_K blocks of the model file's MTP block), and a Q6_K output head is
//! also kept as stored for the head projection. The n-gram table stays on
//! disk.

use std::sync::Arc;

use gufo_formats::GgmlType;
use gufo_hip::{
    DeviceSlice, DeviceTensor, F16, IndexSpec, IndexTensor, LoadedWeights, MappedFile, Pending,
    Placement, QuantSlice, QuantTensor, Stream, WeightLoader,
};
use gufo_qwen::draft_vocab::DRAFT_VOCAB_EXTRA_ROWS;
use gufo_qwen4exp_kernels as k;

use crate::c12;
use crate::config::Config;
use crate::reencode;
use crate::weights::{LayerRefs, MixerKind, MixerRefs, ModelTensors, MtpTensors, TensorRef};

/// Zero bytes after every weight: the quantized tier reads whole 256-value
/// k-iterations, past the last row of a matrix whose rows are only a
/// multiple of 32 values (`kTailMargin`).
pub const TAIL: usize = 4096;

/// Widens little-endian BF16 values to F32 exactly: a BF16 value is the
/// upper half of an F32 (`WidenBF16`).
fn widen_bf16(src: &[u8], dst: &mut [f32]) {
    let (pairs, _) = src.as_chunks::<2>();
    for (value, bits) in dst.iter_mut().zip(pairs) {
        *value = f32::from_bits(u32::from(u16::from_le_bytes(*bits)) << 16);
    }
}

/// A weight matrix in its GGUF encoding, followed by [`TAIL`] zero bytes.
#[derive(Clone)]
pub struct Matrix {
    weights: QuantTensor,
    pub rows: u32,
    pub cols: u32,
    pub experts: u32,
    /// The lossless 12.25-bit copy decode rows read instead (a BF16
    /// projection's, Gufo #2002: `DeviceTensor::c12`); never on a slice of
    /// the matrix's rows.
    pub c12: Option<C12Copy>,
}

/// A BF16 projection's 12.25-bit copy ([`crate::c12`]): its rows, then the
/// table of the blocks it keeps whole, in one allocation as the C++ upload
/// makes it (`AddBf16C12`).
#[derive(Clone)]
pub struct C12Copy {
    bytes: DeviceTensor<u8>,
    rows_bytes: usize,
}

impl C12Copy {
    /// The copy's rows (49 bytes per 32 weights).
    pub fn rows(&self) -> DeviceSlice<'_, u8> {
        self.bytes.slice(0..self.rows_bytes)
    }

    /// The escaped blocks' table, with its unused room.
    pub fn side(&self) -> DeviceSlice<'_, u8> {
        self.bytes.slice(self.rows_bytes..self.bytes.len())
    }
}

impl Matrix {
    pub fn format(&self) -> GgmlType {
        self.weights.format()
    }

    /// The encoded matrix with its tail.
    pub fn view(&self) -> QuantSlice<'_> {
        self.weights.view()
    }

    /// An F32 matrix as floats (the fused mixer inject).
    pub fn floats(&self) -> Option<gufo_hip::DeviceSlice<'_, f32>> {
        (self.format() == GgmlType::F32).then_some(())?;
        let len = self.rows as usize * self.cols as usize * self.experts as usize;
        self.weights.bytes().slice(0..len * 4).cast::<f32>()
    }

    /// The last `rows` rows of a single matrix, sharing its bytes and tail.
    pub fn last_rows(&self, rows: u32) -> Option<Matrix> {
        let (values, bytes) = self.format().block();
        if self.experts != 1 || rows > self.rows || !(self.cols as usize).is_multiple_of(values) {
            return None;
        }
        let row_bytes = self.cols as usize / values * bytes;
        Some(Self {
            weights: self.weights.tail((self.rows - rows) as usize * row_bytes)?,
            rows,
            cols: self.cols,
            experts: 1,
            c12: None,
        })
    }

    /// The first `rows` rows of a single matrix, sharing its bytes; the rows
    /// after them stand in for its tail.
    pub fn first_rows(&self, rows: u32) -> Option<Matrix> {
        let (values, bytes) = self.format().block();
        if self.experts != 1 || rows >= self.rows || !(self.cols as usize).is_multiple_of(values) {
            return None;
        }
        let row_bytes = self.cols as usize / values * bytes;
        Some(Self {
            weights: self.weights.head(rows as usize * row_bytes + TAIL)?,
            rows,
            cols: self.cols,
            experts: 1,
            c12: None,
        })
    }

    /// Bytes of one row of a single matrix.
    pub fn row_bytes(&self) -> Option<usize> {
        let (values, bytes) = self.format().block();
        (self.experts == 1 && (self.cols as usize).is_multiple_of(values))
            .then(|| self.cols as usize / values * bytes)
    }

    fn quant(weights: QuantTensor, rows: u64, cols: u64, experts: u64) -> Self {
        Self { weights, rows: rows as u32, cols: cols as u32, experts: experts as u32, c12: None }
    }

    /// A copy of the matrix in its own memory whose first weight is a NaN
    /// (a Q8_0 matrix's first block scale): the router fixture of Gufo
    /// #1596's `InvalidRouterChecks`, which writes it into the weights in
    /// place.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn with_nan_first(&self, stream: &Stream) -> Result<Matrix, String> {
        let nan: &[u8] = match self.format() {
            GgmlType::F32 => &[0x00, 0x00, 0xc0, 0x7f],
            GgmlType::Bf16 => &[0xc0, 0x7f],
            GgmlType::F16 | GgmlType::Q8_0 => &[0x00, 0x7e],
            other => return Err(format!("no NaN fixture for {other:?} weights")),
        };
        let error = |e: gufo_hip::HipError| format!("NaN fixture: {e}");
        let bytes = self.weights.bytes();
        let mut host = vec![0u8; bytes.len()];
        stream.download_blocking(bytes.view(), &mut host).map_err(error)?;
        host[..nan.len()].copy_from_slice(nan);
        let mut copy = stream.alloc_persistent::<u8>(host.len()).map_err(error)?;
        stream.upload_blocking(&host, copy.as_mut_slice()).map_err(error)?;
        let weights = QuantTensor::new(copy.freeze(stream).map_err(error)?, self.format());
        Ok(Self { weights, rows: self.rows, cols: self.cols, experts: self.experts, c12: None })
    }
}

/// One hyper-connection mixer.
#[derive(Clone)]
pub struct Mixer {
    pub norm: DeviceTensor<f32>,
    pub down: Matrix,
    pub up: Matrix,
    pub inject: Option<Matrix>,
}

pub struct Linear {
    /// q|k|v and z rows stacked (both Q8_0): [hidden -> channels + value_dim].
    pub ssm_in: Option<Matrix>,
    /// Separate projections otherwise.
    pub qkv: Option<Matrix>,
    pub gate: Option<Matrix>,
    pub conv1d: DeviceTensor<f32>,
    /// alpha and beta rows stacked, narrowed to F16: [hidden -> 2 * v_heads].
    pub alpha_beta: Matrix,
    pub dt: DeviceTensor<f32>,
    pub a: DeviceTensor<f32>,
    pub norm: DeviceTensor<f32>,
    pub out: Matrix,
}

pub struct Attention {
    /// [q|gate ; k ; v] rows stacked when all three are Q8_0.
    pub qkv: Option<Matrix>,
    /// Separate projections otherwise.
    pub q: Option<Matrix>,
    pub k: Option<Matrix>,
    pub v: Option<Matrix>,
    pub out: Matrix,
    pub q_norm: DeviceTensor<f32>,
    pub k_norm: DeviceTensor<f32>,
    pub indexer_q: Matrix,
    pub indexer_k: Matrix,
    pub indexer_q_norm: DeviceTensor<f32>,
    pub indexer_k_norm: DeviceTensor<f32>,
}

pub enum Block {
    Linear(Linear),
    Attention(Attention),
}

impl Block {
    /// The first projection of the mixer output the block reads.
    pub fn first_projection(&self) -> Option<&Matrix> {
        match self {
            Block::Linear(l) => l.ssm_in.as_ref().or(l.qkv.as_ref()),
            Block::Attention(a) => a.qkv.as_ref().or(a.q.as_ref()),
        }
    }
}

pub struct Ple {
    pub key: Matrix,
    pub value: Matrix,
    pub norm_key: DeviceTensor<f32>,
    pub norm_query: DeviceTensor<f32>,
    pub norm_conv: DeviceTensor<f32>,
    pub conv1d: DeviceTensor<f32>,
}

pub struct Moe {
    /// Router rows and the shared-expert gate row, narrowed to F16:
    /// [hidden -> num_experts + 1].
    pub router: Matrix,
    pub gate_exps: Matrix,
    pub up_exps: Matrix,
    pub down_exps: Matrix,
    pub shexp_gate: Matrix,
    pub shexp_up: Matrix,
    pub shexp_down: Matrix,
}

pub struct Nextn {
    pub enorm: DeviceTensor<f32>,
    pub hnorm: DeviceTensor<f32>,
    /// The two halves of `nextn.eh_proj`.
    pub fc_embedding: Matrix,
    pub fc_hidden: Matrix,
    pub head: Mixer,
}

pub struct Layer {
    pub hc_attn: Mixer,
    pub hc_ffn: Mixer,
    pub block: Block,
    pub ple: Option<Ple>,
    pub moe: Moe,
    pub nextn: Option<Nextn>,
}

impl Layer {
    pub fn linear(&self) -> bool {
        matches!(self.block, Block::Linear(_))
    }
}

pub struct DeviceModel {
    pub config: Config,
    pub token_embd: Matrix,
    pub output: Matrix,
    /// The output head as the GGUF stores it when that is Q6_K, which every
    /// head projection reads (`output_q6k`); `output` then holds its Q8_0
    /// re-encoding for the draft tables.
    pub output_q6k: Option<Matrix>,
    pub hc_head: Mixer,
    pub layers: Vec<Layer>,
    pub mtp: Option<Layer>,
    /// Device bytes as the C++ upload counts them (every tensor plus its tail).
    pub resident_bytes: usize,
    /// Widest K among the BF16/F16 matrices (hipBLASLt activation staging).
    pub max_half_cols: usize,
    /// Widest K among the dense Q8_0 matrices (decode quantization).
    pub max_q8_cols: usize,
    /// The small MTP draft head, when the draft scores a vocabulary subset.
    pub draft: Option<DraftHead>,
}

/// The leading output rows the MTP draft head scores (a Q4_K copy of a
/// Q8_0 head, else those rows in place), and the special tokens above them
/// that start every session's draft table (see [`gufo_qwen::draft_vocab`]).
pub struct DraftHead {
    pub prefix: Matrix,
    pub specials: Vec<i32>,
    /// Bytes of one output row.
    pub row_bytes: usize,
    /// The two-bit sketch of a Q4_K prefix (Gufo #1459), when its rows are
    /// at most 3,072 wide.
    pub sketch: Option<DraftSketch>,
    /// The table's on-demand extension groups, when the model has any.
    pub extension: Option<DraftExtensionRows>,
}

/// The on-demand extension groups of the draft table
/// ([`crate::model_traits::ModelTraits::draft_extension`], Gufo #1872):
/// their token IDs and head rows, contiguous on the device in group order
/// and shared by every extended table. Group g is entries `offsets[g] ..
/// offsets[g + 1]`. The rows are Q4_K for a Q8_0 head, as the prefix,
/// else the head's.
pub struct DraftExtensionRows {
    /// The rows, then the GEMV tail.
    pub rows: Matrix,
    pub ids: IndexTensor,
    pub offsets: Vec<u32>,
}

impl DraftExtensionRows {
    /// Entries `first .. first + count` as a matrix sharing the rows (the
    /// rows after them stand in for its tail).
    pub fn run(&self, first: u32, count: u32) -> Option<Matrix> {
        let row_bytes = self.rows.row_bytes()?;
        let weights = self
            .rows
            .weights
            .tail(first as usize * row_bytes)?
            .head(count as usize * row_bytes + TAIL)?;
        Some(Matrix { weights, rows: count, cols: self.rows.cols, experts: 1, c12: None })
    }

    /// Calls `run(first, count)` for each maximal run of consecutive groups
    /// set in `groups`, in entries, stopping at the first error
    /// (`ForEachExtensionRun`).
    pub fn for_each_run<E>(
        &self,
        groups: u32,
        mut run: impl FnMut(u32, u32) -> Result<(), E>,
    ) -> Result<(), E> {
        let count = self.offsets.len() - 1;
        let mut g = 0;
        while g < count {
            if groups >> g & 1 == 0 {
                g += 1;
                continue;
            }
            let mut end = g + 1;
            while end < count && groups >> end & 1 != 0 {
                end += 1;
            }
            if self.offsets[end] > self.offsets[g] {
                run(self.offsets[g], self.offsets[end] - self.offsets[g])?;
            }
            g = end;
        }
        Ok(())
    }
}

/// A two-bit sketch of the Q4_K draft head (`SketchQ4K`, 2.25 bits per
/// weight): per 32 weights eight bytes of codes and one scale byte, and one
/// scale per row. Greedy draft steps find their argmax candidates in it and
/// rescore only those (`DeviceModel::draft_sketch`); each executor keeps the
/// counters of its launches.
pub struct DraftSketch {
    pub codes: DeviceTensor<u8>,
    pub scales: DeviceTensor<u8>,
    pub row_scales: DeviceTensor<f32>,
}

impl DraftHead {
    /// Whether the prefix is a requantized copy rather than the head's own
    /// rows.
    pub fn requantized(&self) -> bool {
        self.prefix.format() == GgmlType::Q4K
    }

    /// Rows of a session's draft table before it is extended: the special
    /// tokens, then the request's own tokens (`draft_table_rows`).
    pub fn table_rows(&self) -> u32 {
        DRAFT_VOCAB_EXTRA_ROWS
    }

    /// Rows a draft table with every extension group scores
    /// (`draft_table_capacity`).
    pub fn table_capacity(&self) -> u32 {
        self.table_rows() + self.extension.as_ref().map_or(0, |e| e.ids.len() as u32)
    }
}

impl DeviceModel {
    /// Lets drafts score output rows `[0, prefix_rows)` plus a per-session
    /// table that starts with `specials` and may take each of the disjoint
    /// `extension` groups on demand (`SetDraftVocab`). The rows of a Q8_0
    /// head are requantized to Q4_K once, here, on `stream`, the prefix's
    /// and the extension groups'; the table keeps the head's format. Draft
    /// proposals only steer speculation: the target still verifies every
    /// token, so greedy text is unchanged; sampled text can differ, since a
    /// smaller head changes acceptance and so the later draws.
    pub fn set_draft_vocab(
        &mut self,
        stream: &Stream,
        prefix_rows: u32,
        specials: Vec<i32>,
        extension: Vec<Vec<i32>>,
    ) -> Result<(), String> {
        let row_bytes = self
            .output
            .row_bytes()
            .ok_or("draft vocabulary needs a row-addressable output head")?;
        let mut prefix = self
            .output
            .first_rows(prefix_rows)
            .filter(|_| prefix_rows > 0)
            .ok_or("draft vocabulary prefix must leave rows out")?;
        if specials.len() >= DRAFT_VOCAB_EXTRA_ROWS as usize {
            return Err("draft table must leave rows after its special tokens".into());
        }
        if specials.iter().any(|&id| id < prefix_rows as i32 || id as u32 >= self.output.rows) {
            return Err("draft special tokens must lie above the prefix".into());
        }
        let extension = self.upload_draft_extension(stream, prefix_rows, extension)?;
        let mut sketch = None;
        if self.output.format() == GgmlType::Q8_0 && self.output.cols.is_multiple_of(256) {
            // Drafts read a Q4_K copy of the Q8_0 prefix: the head is the
            // larger part of each draft step's weight traffic, and its
            // proposals are verified, so this changes acceptance only. Each
            // row of the copy is the same at any batch width.
            let rows = prefix_rows as usize;
            let cols = self.output.cols;
            let bytes = rows * (cols as usize / 256) * 144;
            let mut q4k = stream
                .alloc_persistent::<u8>(bytes + TAIL)
                .map_err(|e| format!("device allocation failed for the Q4_K draft head: {e}"))?;
            let failed = |e: String| format!("Q4_K draft head quantization failed: {e}");
            k::quantize_q8_0_to_q4k(
                stream,
                prefix.weights.bytes().slice(0..rows * row_bytes),
                q4k.slice_mut(0..bytes),
                rows,
                cols,
            )
            .map_err(|e| failed(e.to_string()))?;
            stream
                .fill_bytes(q4k.slice_mut(bytes..bytes + TAIL), 0)
                .map_err(|e| failed(e.to_string()))?;
            // Greedy drafts find their argmax candidates in a two-bit
            // sketch of these rows and rescore only those (`DraftLogits`).
            if cols <= 3072 {
                let groups = rows * (cols as usize / 32);
                let sketch_failed = |e: String| format!("draft head sketch failed: {e}");
                let alloc = |len| {
                    stream.alloc_persistent::<u8>(len).map_err(|e| {
                        format!("device allocation failed for the draft head sketch: {e}")
                    })
                };
                let (mut codes, mut scales) = (alloc(groups * 8)?, alloc(groups)?);
                let mut row_scales = stream.alloc_persistent::<f32>(rows).map_err(|e| {
                    format!("device allocation failed for the draft head sketch: {e}")
                })?;
                let launched = k::sketch_q4k(
                    stream,
                    q4k.slice(0..bytes),
                    codes.as_mut_slice(),
                    scales.as_mut_slice(),
                    row_scales.as_mut_slice(),
                    prefix_rows,
                    cols,
                )
                .map_err(|e| sketch_failed(e.to_string()))?;
                if launched != gufo_hip::Launch::Launched {
                    return Err(sketch_failed("unsupported shape".into()));
                }
                let freeze = |e: gufo_hip::HipError| sketch_failed(e.to_string());
                sketch = Some(DraftSketch {
                    codes: codes.freeze(stream).map_err(freeze)?,
                    scales: scales.freeze(stream).map_err(freeze)?,
                    row_scales: row_scales.freeze(stream).map_err(freeze)?,
                });
                self.resident_bytes += groups * 9 + rows * 4;
            }
            let tensor = q4k.freeze(stream).map_err(|e| failed(e.to_string()))?;
            self.resident_bytes += bytes + TAIL;
            prefix = Matrix::quant(
                QuantTensor::new(tensor, GgmlType::Q4K),
                u64::from(prefix_rows),
                u64::from(cols),
                1,
            );
        }
        self.draft = Some(DraftHead { prefix, specials, row_bytes, sketch, extension });
        Ok(())
    }

    /// The extension groups' rows, gathered once on `stream` (one copy per
    /// run of consecutive IDs) and, like the prefix, requantized to Q4_K
    /// from a Q8_0 head: half the bytes per draft step, and only acceptance
    /// can change. Extended tables score them in place.
    fn upload_draft_extension(
        &mut self,
        stream: &Stream,
        prefix_rows: u32,
        extension: Vec<Vec<i32>>,
    ) -> Result<Option<DraftExtensionRows>, String> {
        let mut ids = Vec::new();
        let mut offsets = vec![0u32];
        for group in &extension {
            for &id in group {
                if id < prefix_rows as i32 || id as u32 >= self.output.rows {
                    return Err("draft extension tokens must lie above the prefix".into());
                }
                ids.push(id as u32);
            }
            offsets.push(ids.len() as u32);
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let row_bytes = self.output.row_bytes().ok_or("draft extension needs row access")?;
        let cols = self.output.cols;
        let count = ids.len();
        let q4k = self.output.format() == GgmlType::Q8_0 && cols.is_multiple_of(256);
        let (format, stored_row_bytes) = if q4k {
            (GgmlType::Q4K, cols as usize / 256 * 144)
        } else {
            (self.output.format(), row_bytes)
        };
        let failed = |e: String| format!("draft extension upload failed: {e}");
        let rows_bytes = count * stored_row_bytes + TAIL;
        let mut rows = stream
            .alloc_persistent::<u8>(rows_bytes)
            .map_err(|e| format!("device allocation failed for the draft extension: {e}"))?;
        let mut gathered =
            if q4k {
                Some(stream.alloc::<u8>(count * row_bytes).map_err(|e| {
                    format!("device allocation failed for the draft extension: {e}")
                })?)
            } else {
                None
            };
        {
            let output = self.output.view().bytes();
            let mut target = match gathered.as_mut() {
                Some(gathered) => gathered.as_mut_slice(),
                None => rows.slice_mut(0..count * row_bytes),
            };
            // One copy per run of consecutive IDs.
            let mut i = 0;
            while i < count {
                let mut run = 1;
                while i + run < count && ids[i + run] == ids[i] + run as u32 {
                    run += 1;
                }
                let id = ids[i] as usize;
                stream
                    .copy(
                        output.range(id * row_bytes..(id + run) * row_bytes),
                        target.reborrow().range(i * row_bytes..(i + run) * row_bytes),
                    )
                    .map_err(|e| format!("draft extension row copy failed: {e}"))?;
                i += run;
            }
        }
        if let Some(gathered) = &gathered {
            k::quantize_q8_0_to_q4k(
                stream,
                gathered.as_slice(),
                rows.slice_mut(0..count * stored_row_bytes),
                count,
                cols,
            )
            .map_err(|e| failed(e.to_string()))?;
        }
        stream
            .fill_bytes(rows.slice_mut(count * stored_row_bytes..rows_bytes), 0)
            .map_err(|e| failed(e.to_string()))?;
        let mut device_ids = stream
            .zeroed_indices_with(
                stream.alloc_persistent::<u32>(count).map_err(|e| {
                    format!("device allocation failed for the draft extension: {e}")
                })?,
                IndexSpec::below(self.config.vocab_size).signed(),
            )
            .map_err(|e| failed(e.to_string()))?;
        stream.upload_indices(&ids, &mut device_ids).map_err(|e| failed(e.to_string()))?;
        let rows = rows.freeze(stream).map_err(|e| failed(e.to_string()))?;
        let ids = device_ids.freeze(stream).map_err(|e| failed(e.to_string()))?;
        drop(gathered);
        self.resident_bytes += rows_bytes + count * 4;
        Ok(Some(DraftExtensionRows {
            rows: Matrix::quant(QuantTensor::new(rows, format), count as u64, u64::from(cols), 1),
            ids,
            offsets,
        }))
    }

    /// Uploads the trunk from `files` (its shards, in order) and, with
    /// `mtp`, the draft block from the sidecar's files.
    pub fn upload(
        stream: &Stream,
        model: &ModelTensors,
        files: &[Arc<MappedFile>],
        mtp: Option<(&MtpTensors, &[Arc<MappedFile>])>,
    ) -> Result<Self, String> {
        let mut up =
            Uploader { stream, files, resident_bytes: 0, max_half_cols: 1, max_q8_cols: 32 };
        // One loader for every tensor: its arenas are allocated while the
        // earlier ones fill, like the C++ upload's single stager.
        let all = up.group(|g| {
            let token_embd = g.q8_0(&model.token_embd)?;
            let tied = model.output == model.token_embd;
            let output = if tied { None } else { Some(g.q8_0(&model.output)?) };
            let output_q6k = if !tied && model.output.ty == GgmlType::Q6K {
                Some(g.matrix(&model.output)?)
            } else {
                None
            };
            let hc_head = g.mixer(&model.hc_head)?;
            let layers = model.layers.iter().map(|l| g.layer(l)).collect::<Result<Vec<_>, _>>()?;
            let mtp = match mtp {
                Some((m, mtp_files)) => {
                    // The sidecar's shards index its own files.
                    let trunk = std::mem::replace(&mut g.up.files, mtp_files);
                    let layer = g.layer(&m.block);
                    g.up.files = trunk;
                    Some(layer?)
                }
                None => None,
            };
            Ok(((token_embd, output, output_q6k, hc_head), layers, mtp))
        })?;
        let ((token_embd, output, output_q6k, hc_head), layers, mtp_layer) = up.redeem(all);
        // Every tensor is on the device: the shards' pages the host read
        // go (Gufo #1657), each mapping once (an MTP block inside the model
        // file shares the trunk's, Gufo #1717).
        let mut released: Vec<&Arc<MappedFile>> = Vec::new();
        for file in files.iter().chain(mtp.into_iter().flat_map(|(_, files)| files)) {
            if !released.iter().any(|done| Arc::ptr_eq(done, file)) {
                file.release_pages();
                released.push(file);
            }
        }
        let output = output.unwrap_or_else(|| token_embd.clone());
        Ok(Self {
            config: model.config.clone(),
            token_embd,
            output,
            output_q6k,
            hc_head,
            layers,
            mtp: mtp_layer,
            resident_bytes: up.resident_bytes,
            max_half_cols: up.max_half_cols,
            max_q8_cols: up.max_q8_cols,
            draft: None,
        })
    }
}

/// A tensor queued with a group's loader, redeemed once it finished.
enum Queued {
    Matrix(Pending<u8>, GgmlType, u64, u64, u64),
    /// A BF16 projection that also keeps its 12.25-bit copy, encoded on the
    /// host from the mapped rows.
    MatrixC12(Pending<u8>, TensorRef),
    Vector(Pending<f32>),
    /// F32 stacks narrowed to F16 after loading.
    Narrow(Pending<f32>, u64, u64),
    /// Q8_0 stacks expanded to F32, then narrowed to F16 after loading.
    NarrowQ8(Pending<u8>, u64, u64),
    /// Q8_0 matrices expanded to F32 after loading.
    Expand(Pending<u8>, u64, u64, u64),
    /// BF16 matrices widened to F32 on the host.
    Widen(TensorRef),
    /// F16, BF16 or Q5_K tensors widened to F32 on the host, as vectors
    /// (`UploadWidened`: the PLE conv taps).
    WidenVector(TensorRef),
    /// Tensors re-encoded as Q8_0 on the host (`CopyAsQ8_0`).
    Reencode(TensorRef),
    /// BF16 stacks widened to F32 on the host, then narrowed to F16 like an
    /// F32 stack.
    WidenNarrow(Vec<TensorRef>, u64, u64),
    /// `nextn.eh_proj`, split into its two halves after loading.
    Split(Pending<u8>, TensorRef),
    /// A Q5_K `nextn.eh_proj` (the model file's own MTP block), re-encoded
    /// as Q8_0 on the host and then split.
    SplitReencode(TensorRef),
    /// Single-expert Q5_K matrices of one width, each re-encoded as Q8_0 on
    /// the host and stacked along rows into one Q8_0 tensor.
    StackReencode(Vec<TensorRef>, u64, u64),
}

/// Queued tensors of one group: loaded tensors after `finish`.
struct Group<'u, 's> {
    up: &'u mut Uploader<'s>,
    loader: WeightLoader<'s>,
    /// The F32 and combined sources of conversions: their arenas go once
    /// the converted tensors exist.
    sources: WeightLoader<'s>,
    queued: Vec<Queued>,
}

/// A handle into a group's queue.
#[derive(Clone, Copy)]
struct Slot(usize);

/// What a group's closure returns: slots, redeemed into tensors.
trait Redeem {
    type Output;
    fn redeem(self, loaded: &Loaded) -> Self::Output;
}

struct Loaded {
    matrices: Vec<Option<Matrix>>,
    vectors: Vec<Option<DeviceTensor<f32>>>,
    splits: Vec<Option<(Matrix, Matrix)>>,
}

impl Redeem for Slot {
    type Output = Matrix;
    fn redeem(self, loaded: &Loaded) -> Matrix {
        loaded.matrices[self.0].clone().expect("a matrix slot")
    }
}

struct VectorSlot(usize);

impl Redeem for VectorSlot {
    type Output = DeviceTensor<f32>;
    fn redeem(self, loaded: &Loaded) -> DeviceTensor<f32> {
        loaded.vectors[self.0].clone().expect("a vector slot")
    }
}

struct SplitSlot(usize);

impl Redeem for SplitSlot {
    type Output = (Matrix, Matrix);
    fn redeem(self, loaded: &Loaded) -> (Matrix, Matrix) {
        loaded.splits[self.0].clone().expect("a split slot")
    }
}

impl<T: Redeem> Redeem for Option<T> {
    type Output = Option<T::Output>;
    fn redeem(self, loaded: &Loaded) -> Self::Output {
        self.map(|s| s.redeem(loaded))
    }
}

struct MixerSlots {
    norm: VectorSlot,
    down: Slot,
    up: Slot,
    inject: Option<Slot>,
}

impl Redeem for MixerSlots {
    type Output = Mixer;
    fn redeem(self, loaded: &Loaded) -> Mixer {
        Mixer {
            norm: self.norm.redeem(loaded),
            down: self.down.redeem(loaded),
            up: self.up.redeem(loaded),
            inject: self.inject.redeem(loaded),
        }
    }
}

impl<T: Redeem> Redeem for Vec<T> {
    type Output = Vec<T::Output>;
    fn redeem(self, loaded: &Loaded) -> Self::Output {
        self.into_iter().map(|t| t.redeem(loaded)).collect()
    }
}

impl<A: Redeem, B: Redeem, C: Redeem> Redeem for (A, B, C) {
    type Output = (A::Output, B::Output, C::Output);
    fn redeem(self, loaded: &Loaded) -> Self::Output {
        (self.0.redeem(loaded), self.1.redeem(loaded), self.2.redeem(loaded))
    }
}

impl<A: Redeem, B: Redeem, C: Redeem, D: Redeem> Redeem for (A, B, C, D) {
    type Output = (A::Output, B::Output, C::Output, D::Output);
    fn redeem(self, loaded: &Loaded) -> Self::Output {
        (self.0.redeem(loaded), self.1.redeem(loaded), self.2.redeem(loaded), self.3.redeem(loaded))
    }
}

struct Uploader<'s> {
    stream: &'s Stream,
    files: &'s [Arc<MappedFile>],
    resident_bytes: usize,
    max_half_cols: usize,
    max_q8_cols: usize,
}

/// Loaded group results kept until redeemed.
struct Finished<T> {
    slots: T,
    loaded: Loaded,
}

impl<'s> Uploader<'s> {
    /// Queues a group of tensors with `queue`, loads them into one arena,
    /// then narrows and splits what needs it.
    fn group<T>(
        &mut self,
        queue: impl FnOnce(&mut Group<'_, 's>) -> Result<T, String>,
    ) -> Result<Finished<T>, String> {
        let mut group = Group {
            loader: WeightLoader::new(self.stream, Placement::DirectCopy),
            sources: WeightLoader::new(self.stream, Placement::DirectCopy),
            queued: Vec::new(),
            up: self,
        };
        let slots = queue(&mut group)?;
        let Group { loader, sources, queued, .. } = group;
        let loaded = loader.finish().map_err(|e| format!("weight upload failed: {e}"))?;
        let sources = sources.finish().map_err(|e| format!("weight upload failed: {e}"))?;
        let loaded = self.convert(queued, loaded, sources)?;
        Ok(Finished { slots, loaded })
    }

    fn redeem<T: Redeem>(&self, finished: Finished<T>) -> T::Output {
        finished.slots.redeem(&finished.loaded)
    }

    /// Redeems every queued tensor: narrowed F16 stacks and split halves get
    /// their own buffers, after which the F32 and combined sources, still in
    /// the loader's arena, are released with it.
    fn convert(
        &mut self,
        queued: Vec<Queued>,
        loaded: LoadedWeights,
        sources: LoadedWeights,
    ) -> Result<Loaded, String> {
        let error = |e: gufo_hip::HipError| format!("weight conversion failed: {e}");
        let mut out = Loaded { matrices: Vec::new(), vectors: Vec::new(), splits: Vec::new() };
        for q in queued {
            let (mut matrix, mut vector, mut split) = (None, None, None);
            match q {
                Queued::Matrix(pending, format, rows, cols, experts) => {
                    let tensor = loaded.get(pending);
                    matrix =
                        Some(Matrix::quant(QuantTensor::new(tensor, format), rows, cols, experts));
                }
                Queued::MatrixC12(pending, t) => {
                    let tensor = loaded.get(pending);
                    let mut m =
                        Matrix::quant(QuantTensor::new(tensor, t.ty), t.rows, t.cols, t.experts);
                    m.c12 = self.c12_copy(&t)?;
                    matrix = Some(m);
                }
                Queued::Vector(pending) => vector = Some(loaded.get(pending)),
                Queued::Narrow(pending, rows, cols) => {
                    let source = sources.get(pending);
                    let count = (rows * cols) as usize;
                    matrix = Some(self.narrow(source.slice(0..count), rows, cols)?);
                }
                Queued::NarrowQ8(pending, rows, cols) => {
                    let source = sources.get(pending);
                    let count = (rows * cols) as usize;
                    // Freed once narrowed, like the C++ conversion source.
                    let mut values = self.stream.alloc_persistent::<f32>(count).map_err(error)?;
                    k::expand_q8_0(
                        self.stream,
                        source.slice(0..count / 32 * 34),
                        values.as_mut_slice(),
                        count,
                    )
                    .map_err(|e| format!("weight conversion failed: {e}"))?;
                    matrix = Some(self.narrow(values.as_slice(), rows, cols)?);
                }
                Queued::Expand(pending, rows, cols, experts) => {
                    let source = sources.get(pending);
                    let count = (rows * cols * experts) as usize;
                    let mut values =
                        self.stream.alloc_persistent::<u8>(count * 4 + TAIL).map_err(error)?;
                    let target = values
                        .slice_mut(0..count * 4)
                        .cast::<f32>()
                        .ok_or("misaligned F32 weights")?;
                    k::expand_q8_0(self.stream, source.slice(0..count / 32 * 34), target, count)
                        .map_err(|e| format!("weight conversion failed: {e}"))?;
                    self.stream
                        .fill_bytes(values.slice_mut(count * 4..count * 4 + TAIL), 0)
                        .map_err(error)?;
                    let tensor = values.freeze(self.stream).map_err(error)?;
                    self.resident_bytes += count * 4 + TAIL;
                    matrix = Some(Matrix::quant(
                        QuantTensor::new(tensor, GgmlType::F32),
                        rows,
                        cols,
                        experts,
                    ));
                }
                Queued::Widen(t) => {
                    let count = (t.rows * t.cols * t.experts) as usize;
                    let host = reencode::to_f32(t.ty, self.encoded(&t)?, count, t.cols as usize)
                        .map_err(|e| format!("{}: {e}", t.name))?;
                    self.release(&t);
                    let mut values =
                        self.stream.alloc_persistent::<u8>(count * 4 + TAIL).map_err(error)?;
                    let target = values
                        .slice_mut(0..count * 4)
                        .cast::<f32>()
                        .ok_or("misaligned F32 weights")?;
                    self.stream.upload(&host, target).map_err(error)?;
                    self.stream
                        .fill_bytes(values.slice_mut(count * 4..count * 4 + TAIL), 0)
                        .map_err(error)?;
                    let tensor = values.freeze(self.stream).map_err(error)?;
                    self.resident_bytes += count * 4 + TAIL;
                    matrix = Some(Matrix::quant(
                        QuantTensor::new(tensor, GgmlType::F32),
                        t.rows,
                        t.cols,
                        t.experts,
                    ));
                }
                Queued::WidenVector(t) => {
                    let count = (t.rows * t.cols * t.experts) as usize;
                    let host = reencode::to_f32(t.ty, self.encoded(&t)?, count, t.cols as usize)
                        .map_err(|e| format!("{}: {e}", t.name))?;
                    self.release(&t);
                    let mut values = self.stream.alloc_persistent::<f32>(count).map_err(error)?;
                    self.stream.upload(&host, values.as_mut_slice()).map_err(error)?;
                    // Counted like the C++ upload, which pads every tensor.
                    self.resident_bytes += count * 4 + TAIL;
                    vector = Some(values.freeze(self.stream).map_err(error)?);
                }
                Queued::Reencode(t) => {
                    let rows = (t.rows * t.experts) as usize;
                    let host = reencode::to_q8_0(t.ty, self.encoded(&t)?, rows, t.cols as usize)
                        .map_err(|e| format!("{}: {e}", t.name))?;
                    self.release(&t);
                    let tensor = self.upload_padded(&host)?;
                    matrix = Some(Matrix::quant(
                        QuantTensor::new(tensor, GgmlType::Q8_0),
                        t.rows,
                        t.cols,
                        t.experts,
                    ));
                }
                Queued::StackReencode(parts, rows, cols) => {
                    let mut host = Vec::with_capacity(rows as usize * cols as usize / 32 * 34);
                    for t in &parts {
                        let part = reencode::to_q8_0(
                            t.ty,
                            self.encoded(t)?,
                            t.rows as usize,
                            cols as usize,
                        )
                        .map_err(|e| format!("{}: {e}", t.name))?;
                        self.release(t);
                        host.extend_from_slice(&part);
                    }
                    let tensor = self.upload_padded(&host)?;
                    matrix = Some(Matrix::quant(
                        QuantTensor::new(tensor, GgmlType::Q8_0),
                        rows,
                        cols,
                        1,
                    ));
                }
                Queued::WidenNarrow(parts, rows, cols) => {
                    let count = (rows * cols) as usize;
                    let mut host = Vec::with_capacity(count);
                    for t in &parts {
                        let n = (t.rows * t.cols) as usize;
                        let mut part = vec![0f32; n];
                        widen_bf16(self.encoded(t)?, &mut part);
                        self.release(t);
                        host.extend_from_slice(&part);
                    }
                    // The F32 source lives only until it is narrowed.
                    let mut values = self.stream.alloc_persistent::<f32>(count).map_err(error)?;
                    self.stream.upload(&host, values.as_mut_slice()).map_err(error)?;
                    matrix = Some(self.narrow(values.as_slice(), rows, cols)?);
                }
                Queued::SplitReencode(t) => {
                    // The Q5_K or Q6_K block becomes Q8_0 first; its halves
                    // then split on a Q8_0 block boundary.
                    let rows = t.rows as usize;
                    let combined =
                        reencode::to_q8_0(t.ty, self.encoded(&t)?, rows, t.cols as usize)
                            .map_err(|e| format!("{}: {e}", t.name))?;
                    self.release(&t);
                    let row_bytes = t.cols as usize / 32 * 34 / 2;
                    let mut halves = Vec::with_capacity(2);
                    for part in 0..2 {
                        let host: Vec<u8> = combined
                            .chunks_exact(2 * row_bytes)
                            .flat_map(|row| &row[part * row_bytes..(part + 1) * row_bytes])
                            .copied()
                            .collect();
                        let tensor = self.upload_padded(&host)?;
                        halves.push(Matrix::quant(
                            QuantTensor::new(tensor, GgmlType::Q8_0),
                            t.rows,
                            t.cols / 2,
                            1,
                        ));
                    }
                    // The combined re-encoding is freed again: only the
                    // halves stay resident, as the C++ upload counts them
                    // since Gufo #1822.
                    self.max_q8_cols = self.max_q8_cols.max(t.cols as usize);
                    let fc_hidden = halves.pop().expect("two halves");
                    let fc_embedding = halves.pop().expect("two halves");
                    split = Some((fc_embedding, fc_hidden));
                }
                Queued::Split(pending, t) => {
                    // GGUF packs [fc_embedding | fc_hidden] across each row:
                    // split on a block boundary without touching a weight.
                    let combined = sources.get(pending);
                    let row_bytes = t.row_bytes() / 2;
                    let rows = t.rows as usize;
                    let part_bytes = row_bytes * rows;
                    let mut halves = Vec::with_capacity(2);
                    for part in 0..2 {
                        let mut buffer =
                            self.stream.alloc_persistent::<u8>(part_bytes + TAIL).map_err(error)?;
                        self.stream
                            .copy_2d(
                                combined.slice(part * row_bytes..t.bytes),
                                2 * row_bytes,
                                buffer.slice_mut(0..part_bytes),
                                row_bytes,
                                row_bytes,
                                rows,
                            )
                            .map_err(error)?;
                        self.stream
                            .fill_bytes(buffer.slice_mut(part_bytes..part_bytes + TAIL), 0)
                            .map_err(error)?;
                        let tensor = buffer.freeze(self.stream).map_err(error)?;
                        self.resident_bytes += part_bytes + TAIL;
                        halves.push(Matrix::quant(
                            QuantTensor::new(tensor, t.ty),
                            t.rows,
                            t.cols / 2,
                            1,
                        ));
                    }
                    let fc_hidden = halves.pop().expect("two halves");
                    let fc_embedding = halves.pop().expect("two halves");
                    // The C++ upload copies the combined Q8_0 projection
                    // first, which sizes the decode staging for its width.
                    if t.ty == GgmlType::Q8_0 {
                        self.max_q8_cols = self.max_q8_cols.max(t.cols as usize);
                    }
                    split = Some((fc_embedding, fc_hidden));
                }
            }
            out.matrices.push(matrix);
            out.vectors.push(vector);
            out.splits.push(split);
        }
        // The sources above were read by stream-ordered work; the freezes
        // waited for it before their arenas can go.
        drop((loaded, sources));
        Ok(out)
    }

    /// The encoded bytes of `t` in its mapped file.
    fn encoded(&self, t: &TensorRef) -> Result<&'s [u8], String> {
        let file = self
            .files
            .get(t.shard)
            .ok_or_else(|| format!("no file for shard {} of {}", t.shard, t.name))?;
        file.bytes()
            .get(t.offset..t.offset + t.bytes)
            .ok_or_else(|| format!("{} lies outside its file", t.name))
    }

    /// Drops the mapped pages of `t` once the host has read it
    /// (`ReleaseTensorPages`, Gufo #1657), so the upload's resident file
    /// pages stay bounded.
    fn release(&self, t: &TensorRef) {
        if let Some(file) = self.files.get(t.shard) {
            file.release_range(t.offset, t.bytes);
        }
    }

    /// The 12.25-bit copy of the BF16 projection `t` (`AddBf16C12`): its
    /// rows, then room for 1 % of its blocks and 16 more kept whole. None,
    /// with nothing allocated, when more blocks need that room; the C++
    /// upload allocates and counts the room before it encodes.
    fn c12_copy(&mut self, t: &TensorRef) -> Result<Option<C12Copy>, String> {
        let (rows, cols) = (t.rows as usize, t.cols as usize);
        let encoded = c12::encode_bf16(self.encoded(t)?, rows, cols);
        self.release(t);
        let Some(encoded) = encoded else {
            return Ok(None);
        };
        let error = |e: gufo_hip::HipError| format!("upload failed for {}: {e}", t.name);
        let rows_bytes = encoded.rows.len();
        let total = rows_bytes + c12::side_capacity(rows, cols) * 32 * 2;
        let mut buffer = self.stream.alloc_persistent::<u8>(total).map_err(error)?;
        self.stream.upload(&encoded.rows, buffer.slice_mut(0..rows_bytes)).map_err(error)?;
        if !encoded.side.is_empty() {
            let side: Vec<u8> = encoded.side.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.stream
                .upload(&side, buffer.slice_mut(rows_bytes..rows_bytes + side.len()))
                .map_err(error)?;
        }
        self.resident_bytes += total;
        Ok(Some(C12Copy { bytes: buffer.freeze(self.stream).map_err(error)?, rows_bytes }))
    }

    /// `host` in device memory, followed by [`TAIL`] zero bytes.
    fn upload_padded(&mut self, host: &[u8]) -> Result<DeviceTensor<u8>, String> {
        let error = |e: gufo_hip::HipError| format!("weight upload failed: {e}");
        let size = host.len();
        let mut buffer = self.stream.alloc_persistent::<u8>(size + TAIL).map_err(error)?;
        self.stream.upload(host, buffer.slice_mut(0..size)).map_err(error)?;
        self.stream.fill_bytes(buffer.slice_mut(size..size + TAIL), 0).map_err(error)?;
        self.resident_bytes += size + TAIL;
        buffer.freeze(self.stream).map_err(error)
    }

    /// The F16 copy of an F32 stack of `rows` x `cols`, which the wide-batch
    /// GEMM tier runs at speed.
    fn narrow(
        &mut self,
        source: DeviceSlice<'_, f32>,
        rows: u64,
        cols: u64,
    ) -> Result<Matrix, String> {
        let error = |e: gufo_hip::HipError| format!("weight conversion failed: {e}");
        let count = (rows * cols) as usize;
        let mut half = self.stream.alloc_persistent::<u8>(count * 2 + TAIL).map_err(error)?;
        let target = half.slice_mut(0..count * 2).cast::<F16>().ok_or("misaligned F16 stack")?;
        k::narrow_f16(self.stream, source, target, count)
            .map_err(|e| format!("weight conversion failed: {e}"))?;
        self.stream.fill_bytes(half.slice_mut(count * 2..count * 2 + TAIL), 0).map_err(error)?;
        let tensor = half.freeze(self.stream).map_err(error)?;
        self.resident_bytes += count * 2 + TAIL;
        self.max_half_cols = self.max_half_cols.max(cols as usize);
        Ok(Matrix::quant(QuantTensor::new(tensor, GgmlType::F16), rows, cols, 1))
    }
}

struct LayerSlots {
    hc_attn: MixerSlots,
    hc_ffn: MixerSlots,
    block: BlockSlots,
    ple: Option<PleSlots>,
    moe: MoeSlots,
    nextn: Option<NextnSlots>,
}

enum BlockSlots {
    Linear {
        ssm_in: Option<Slot>,
        qkv: Option<Slot>,
        gate: Option<Slot>,
        conv1d: VectorSlot,
        alpha_beta: Slot,
        dt: VectorSlot,
        a: VectorSlot,
        norm: VectorSlot,
        out: Slot,
    },
    Attention {
        qkv: Option<Slot>,
        q: Option<Slot>,
        k: Option<Slot>,
        v: Option<Slot>,
        out: Slot,
        q_norm: VectorSlot,
        k_norm: VectorSlot,
        indexer_q: Slot,
        indexer_k: Slot,
        indexer_q_norm: VectorSlot,
        indexer_k_norm: VectorSlot,
    },
}

struct PleSlots {
    key: Slot,
    value: Slot,
    norm_key: VectorSlot,
    norm_query: VectorSlot,
    norm_conv: VectorSlot,
    conv1d: VectorSlot,
}

struct MoeSlots {
    router: Slot,
    gate_exps: Slot,
    up_exps: Slot,
    down_exps: Slot,
    shexp_gate: Slot,
    shexp_up: Slot,
    shexp_down: Slot,
}

struct NextnSlots {
    enorm: VectorSlot,
    hnorm: VectorSlot,
    eh_proj: SplitSlot,
    head: MixerSlots,
}

impl Redeem for LayerSlots {
    type Output = Layer;
    fn redeem(self, d: &Loaded) -> Layer {
        let block = match self.block {
            BlockSlots::Linear { ssm_in, qkv, gate, conv1d, alpha_beta, dt, a, norm, out } => {
                Block::Linear(Linear {
                    ssm_in: ssm_in.redeem(d),
                    qkv: qkv.redeem(d),
                    gate: gate.redeem(d),
                    conv1d: conv1d.redeem(d),
                    alpha_beta: alpha_beta.redeem(d),
                    dt: dt.redeem(d),
                    a: a.redeem(d),
                    norm: norm.redeem(d),
                    out: out.redeem(d),
                })
            }
            BlockSlots::Attention {
                qkv,
                q,
                k,
                v,
                out,
                q_norm,
                k_norm,
                indexer_q,
                indexer_k,
                indexer_q_norm,
                indexer_k_norm,
            } => Block::Attention(Attention {
                qkv: qkv.redeem(d),
                q: q.redeem(d),
                k: k.redeem(d),
                v: v.redeem(d),
                out: out.redeem(d),
                q_norm: q_norm.redeem(d),
                k_norm: k_norm.redeem(d),
                indexer_q: indexer_q.redeem(d),
                indexer_k: indexer_k.redeem(d),
                indexer_q_norm: indexer_q_norm.redeem(d),
                indexer_k_norm: indexer_k_norm.redeem(d),
            }),
        };
        Layer {
            hc_attn: self.hc_attn.redeem(d),
            hc_ffn: self.hc_ffn.redeem(d),
            block,
            ple: self.ple.map(|p| Ple {
                key: p.key.redeem(d),
                value: p.value.redeem(d),
                norm_key: p.norm_key.redeem(d),
                norm_query: p.norm_query.redeem(d),
                norm_conv: p.norm_conv.redeem(d),
                conv1d: p.conv1d.redeem(d),
            }),
            moe: Moe {
                router: self.moe.router.redeem(d),
                gate_exps: self.moe.gate_exps.redeem(d),
                up_exps: self.moe.up_exps.redeem(d),
                down_exps: self.moe.down_exps.redeem(d),
                shexp_gate: self.moe.shexp_gate.redeem(d),
                shexp_up: self.moe.shexp_up.redeem(d),
                shexp_down: self.moe.shexp_down.redeem(d),
            },
            nextn: self.nextn.map(|n| {
                let (fc_embedding, fc_hidden) = n.eh_proj.redeem(d);
                Nextn {
                    enorm: n.enorm.redeem(d),
                    hnorm: n.hnorm.redeem(d),
                    fc_embedding,
                    fc_hidden,
                    head: n.head.redeem(d),
                }
            }),
        }
    }
}

impl Group<'_, '_> {
    fn file(&self, t: &TensorRef) -> Result<&Arc<MappedFile>, String> {
        self.up
            .files
            .get(t.shard)
            .ok_or_else(|| format!("no file for shard {} of {}", t.shard, t.name))
    }

    fn push(&mut self, q: Queued) -> usize {
        self.queued.push(q);
        self.queued.len() - 1
    }

    fn fail(t: &TensorRef, e: gufo_hip::HipError) -> String {
        format!("upload failed for {}: {e}", t.name)
    }

    /// One weight with its tail.
    fn matrix(&mut self, t: &TensorRef) -> Result<Slot, String> {
        let file = Arc::clone(self.file(t)?);
        let pending = self
            .loader
            .add_parts::<u8>(&[(&file, t.offset, t.bytes)], TAIL)
            .map_err(|e| Self::fail(t, e))?;
        self.up.resident_bytes += t.bytes + TAIL;
        if matches!(t.ty, GgmlType::Bf16 | GgmlType::F16) {
            self.up.max_half_cols = self.up.max_half_cols.max(t.cols as usize);
        }
        if t.ty == GgmlType::Q8_0 && t.experts == 1 {
            self.up.max_q8_cols = self.up.max_q8_cols.max(t.cols as usize);
        }
        Ok(Slot(self.push(Queued::Matrix(pending, t.ty, t.rows, t.cols, t.experts))))
    }

    /// A tensor in a format the kernels do not decode (an IQ4_NL or Q6_K
    /// embedding or head, Q6_K projections and experts, the Q5_K blocks of
    /// the model file's MTP block), re-encoded as Q8_0 on the host; any
    /// other format as stored (`CopyAsQ8_0`).
    fn q8_0(&mut self, t: &TensorRef) -> Result<Slot, String> {
        if !reencode::reencodes(t.ty) {
            return self.matrix(t);
        }
        if t.experts == 1 {
            self.up.max_q8_cols = self.up.max_q8_cols.max(t.cols as usize);
        }
        Ok(Slot(self.push(Queued::Reencode(t.clone()))))
    }

    /// A projection the executor runs through `dense` or the routed
    /// experts (`Projection`): the dense kernels decode neither Q6_K nor
    /// Q5_K (the model file's MTP block); those are re-encoded as Q8_0.
    /// Routed experts keep Q6_K (Gufo #1712).
    fn projection(&mut self, t: &TensorRef) -> Result<Slot, String> {
        if matches!(t.ty, GgmlType::Q6K | GgmlType::Q5K) && t.experts == 1 {
            return self.q8_0(t);
        }
        // Wide BF16 projections (the PLE key and value rows) also keep a
        // 12.25-bit copy for decode rows (Gufo #2002).
        if t.ty == GgmlType::Bf16
            && c12::keeps_copy(t.rows as usize, t.cols as usize, t.experts as usize)
        {
            let file = Arc::clone(self.file(t)?);
            let pending = self
                .loader
                .add_parts::<u8>(&[(&file, t.offset, t.bytes)], TAIL)
                .map_err(|e| Self::fail(t, e))?;
            self.up.resident_bytes += t.bytes + TAIL;
            self.up.max_half_cols = self.up.max_half_cols.max(t.cols as usize);
            return Ok(Slot(self.push(Queued::MatrixC12(pending, t.clone()))));
        }
        self.matrix(t)
    }

    /// A small F16 or BF16 tensor the kernels read as F32 (the PLE conv
    /// taps), widened exactly on the host; an F32 one as stored
    /// (`Widened`).
    fn widened(&mut self, t: &TensorRef) -> Result<VectorSlot, String> {
        if !matches!(t.ty, GgmlType::F16 | GgmlType::Bf16) {
            return self.vector(t);
        }
        Ok(VectorSlot(self.push(Queued::WidenVector(t.clone()))))
    }

    /// A narrow projection the quantized tier does not cover (the
    /// hyper-connection inject) as F32. A Q8_0 tensor is loaded as is and
    /// expanded after loading, so it runs the F32 kernels with its
    /// dequantized values instead of quantizing their activations. A BF16
    /// tensor is widened exactly on the host: the fused inject kernels then
    /// compute a prompt row the same way at any pass width, where a separate
    /// 16-bit projection would take the library GEMM, whose sums depend on
    /// the pass width (`HcInjectUploadFor`).
    fn matrix_f32(&mut self, t: &TensorRef) -> Result<Slot, String> {
        match t.ty {
            GgmlType::Q8_0 => {}
            // The model file's MTP block: Q5_K rows dequantized on the host.
            GgmlType::Bf16 | GgmlType::Q5K => return Ok(Slot(self.push(Queued::Widen(t.clone())))),
            _ => return self.matrix(t),
        }
        let file = Arc::clone(self.file(t)?);
        let pending = self
            .sources
            .add_parts::<u8>(&[(&file, t.offset, t.bytes)], 0)
            .map_err(|e| Self::fail(t, e))?;
        // The C++ upload copies the Q8_0 tensor first, which sizes the decode
        // staging for its width too.
        if t.experts == 1 {
            self.up.max_q8_cols = self.up.max_q8_cols.max(t.cols as usize);
        }
        Ok(Slot(self.push(Queued::Expand(pending, t.rows, t.cols, t.experts))))
    }

    /// An F32 vector (norms, biases, convolution taps).
    fn vector(&mut self, t: &TensorRef) -> Result<VectorSlot, String> {
        let file = Arc::clone(self.file(t)?);
        let pending =
            self.loader.add::<f32>(&file, t.offset, t.bytes / 4).map_err(|e| Self::fail(t, e))?;
        // Counted like the C++ upload, which pads every tensor.
        self.up.resident_bytes += t.bytes + TAIL;
        Ok(VectorSlot(self.push(Queued::Vector(pending))))
    }

    /// Matrices of one type and width stacked along rows: Q8_0 into one
    /// decode GEMV, unless `expand_q8` asks for the F32 stack's F16 route
    /// over its dequantized values; F32 (router, alpha/beta) narrowed to F16
    /// afterwards. A Q5_K or Q6_K stack (the draft block's query, key and
    /// value rows) is re-encoded as one Q8_0 tensor, which is what each part
    /// takes on its own: the draft block then keeps the fused projection and
    /// its cache-only catch-up (Gufo #1712, #1822).
    fn stack(&mut self, parts: &[&TensorRef], expand_q8: bool) -> Result<Slot, String> {
        let first = parts[0];
        let ty = first.ty;
        let k_stack = matches!(ty, GgmlType::Q5K | GgmlType::Q6K);
        if parts.iter().any(|t| t.ty != ty || t.cols != first.cols || (k_stack && t.experts != 1))
            || !matches!(
                ty,
                GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::Q5K | GgmlType::Q6K
            )
        {
            return Err("stacked upload needs F32, BF16, Q8_0 or single-expert Q5_K/Q6_K \
                        tensors of one shape"
                .into());
        }
        if k_stack {
            let rows: u64 = parts.iter().map(|t| t.rows).sum();
            self.up.max_q8_cols = self.up.max_q8_cols.max(first.cols as usize);
            let parts = parts.iter().map(|&t| t.clone()).collect();
            return Ok(Slot(self.push(Queued::StackReencode(parts, rows, first.cols))));
        }
        if ty == GgmlType::Bf16 {
            // GDN alpha/beta in llama.cpp's Q8_0 conversion: widened exactly
            // to F32 on the host, then the F32 route.
            let rows: u64 = parts.iter().map(|t| t.rows).sum();
            let parts = parts.iter().map(|&t| t.clone()).collect();
            return Ok(Slot(self.push(Queued::WidenNarrow(parts, rows, first.cols))));
        }
        let files: Vec<Arc<MappedFile>> =
            parts.iter().map(|t| self.file(t).map(Arc::clone)).collect::<Result<_, _>>()?;
        let ranges: Vec<_> =
            parts.iter().zip(&files).map(|(t, f)| (f, t.offset, t.bytes)).collect();
        let rows: u64 = parts.iter().map(|t| t.rows).sum();
        let bytes: usize = parts.iter().map(|t| t.bytes).sum();
        let fail = |e| format!("upload failed for {}: {e}", first.name);
        if ty == GgmlType::Q8_0 && expand_q8 {
            // The Q8_0 source lives only until it is expanded and narrowed.
            let pending = self.sources.add_parts::<u8>(&ranges, 0).map_err(fail)?;
            return Ok(Slot(self.push(Queued::NarrowQ8(pending, rows, first.cols))));
        }
        if ty == GgmlType::Q8_0 {
            let pending = self.loader.add_parts::<u8>(&ranges, TAIL).map_err(fail)?;
            self.up.resident_bytes += bytes + TAIL;
            self.up.max_q8_cols = self.up.max_q8_cols.max(first.cols as usize);
            return Ok(Slot(self.push(Queued::Matrix(pending, ty, rows, first.cols, 1))));
        }
        // The F32 source lives only until it is narrowed.
        let pending = self.sources.add_parts::<f32>(&ranges, 0).map_err(fail)?;
        Ok(Slot(self.push(Queued::Narrow(pending, rows, first.cols))))
    }

    fn split(&mut self, t: &TensorRef) -> Result<SplitSlot, String> {
        // A Q5_K or Q6_K block (the model file's own) is re-encoded as Q8_0
        // first (Gufo #1822).
        if matches!(t.ty, GgmlType::Q5K | GgmlType::Q6K) {
            return Ok(SplitSlot(self.push(Queued::SplitReencode(t.clone()))));
        }
        let file = Arc::clone(self.file(t)?);
        let pending = self
            .sources
            .add_parts::<u8>(&[(&file, t.offset, t.bytes)], 0)
            .map_err(|e| Self::fail(t, e))?;
        Ok(SplitSlot(self.push(Queued::Split(pending, t.clone()))))
    }

    fn mixer(&mut self, m: &MixerRefs) -> Result<MixerSlots, String> {
        // Q5_K / Q6_K projections (the model file's MTP block) become Q8_0.
        let dense = |g: &mut Self, t: &TensorRef| {
            if matches!(t.ty, GgmlType::Q5K | GgmlType::Q6K) { g.q8_0(t) } else { g.matrix(t) }
        };
        Ok(MixerSlots {
            norm: self.vector(&m.norm)?,
            down: dense(self, &m.down)?,
            up: dense(self, &m.up)?,
            inject: m.inject.as_ref().map(|t| self.matrix_f32(t)).transpose()?,
        })
    }

    fn layer(&mut self, l: &LayerRefs) -> Result<LayerSlots, String> {
        let hc_attn = self.mixer(&l.hc_attn)?;
        let hc_ffn = self.mixer(&l.hc_ffn)?;
        // Projections of one input share one Q8_0 GEMV where the formats
        // allow; otherwise they stay separate. Q5_K / Q6_K parts (the draft
        // block) are re-encoded as one Q8_0 stack.
        let stackable = |parts: &[&TensorRef]| {
            let ty = parts[0].ty;
            let k_quant = matches!(ty, GgmlType::Q5K | GgmlType::Q6K);
            (ty == GgmlType::Q8_0 || k_quant)
                && parts
                    .iter()
                    .all(|t| t.ty == ty && t.cols == parts[0].cols && (!k_quant || t.experts == 1))
        };
        let block = match &l.mixer {
            MixerKind::Linear(s) => {
                let (ssm_in, qkv, gate) = if stackable(&[&s.qkv, &s.gate]) {
                    (Some(self.stack(&[&s.qkv, &s.gate], false)?), None, None)
                } else {
                    (None, Some(self.projection(&s.qkv)?), Some(self.projection(&s.gate)?))
                };
                BlockSlots::Linear {
                    ssm_in,
                    qkv,
                    gate,
                    conv1d: self.vector(&s.conv1d)?,
                    alpha_beta: self.stack(&[&s.alpha, &s.beta], true)?,
                    dt: self.vector(&s.dt)?,
                    a: self.vector(&s.a)?,
                    norm: self.vector(&s.norm)?,
                    out: self.projection(&s.out)?,
                }
            }
            MixerKind::Attention(a) => {
                let (qkv, q, k, v) = if stackable(&[&a.q, &a.k, &a.v]) {
                    (Some(self.stack(&[&a.q, &a.k, &a.v], false)?), None, None, None)
                } else {
                    (
                        None,
                        Some(self.projection(&a.q)?),
                        Some(self.projection(&a.k)?),
                        Some(self.projection(&a.v)?),
                    )
                };
                BlockSlots::Attention {
                    qkv,
                    q,
                    k,
                    v,
                    out: self.projection(&a.out)?,
                    q_norm: self.vector(&a.q_norm)?,
                    k_norm: self.vector(&a.k_norm)?,
                    indexer_q: self.projection(&a.indexer_q)?,
                    indexer_k: self.projection(&a.indexer_k)?,
                    indexer_q_norm: self.vector(&a.indexer_q_norm)?,
                    indexer_k_norm: self.vector(&a.indexer_k_norm)?,
                }
            }
        };
        let ple = match &l.ple {
            // Q6_K or Q5_K PLE projections take their Q8_0 re-encoding
            // (Gufo #1822).
            Some(p) => Some(PleSlots {
                key: self.projection(&p.key)?,
                value: self.projection(&p.value)?,
                norm_key: self.vector(&p.norm_key)?,
                norm_query: self.vector(&p.norm_query)?,
                norm_conv: self.vector(&p.norm_conv)?,
                conv1d: self.widened(&p.conv1d)?,
            }),
            None => None,
        };
        let m = &l.moe;
        let moe = MoeSlots {
            router: self.stack(&[&m.router, &m.shexp_gate_inp], false)?,
            gate_exps: self.projection(&m.gate_exps)?,
            up_exps: self.projection(&m.up_exps)?,
            down_exps: self.projection(&m.down_exps)?,
            shexp_gate: self.projection(&m.shexp_gate)?,
            shexp_up: self.projection(&m.shexp_up)?,
            shexp_down: self.projection(&m.shexp_down)?,
        };
        let nextn = match &l.nextn {
            Some(n) => Some(NextnSlots {
                enorm: self.vector(&n.enorm)?,
                hnorm: self.vector(&n.hnorm)?,
                eh_proj: self.split(&n.eh_proj)?,
                head: self.mixer(&n.head)?,
            }),
            None => None,
        };
        Ok(LayerSlots { hc_attn, hc_ffn, block, ple, moe, nextn })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BF16 inject rows reach the device as the exact F32 values whose upper
    /// halves they are, signs, subnormals and non-finite values included.
    #[test]
    fn bf16_widening_is_exact() {
        let halves: [u16; 8] = [0x0000, 0x8000, 0x3F80, 0xC2F7, 0x0001, 0x807F, 0x7F80, 0xFFC1];
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut widened = [0f32; 8];
        widen_bf16(&bytes, &mut widened);
        for (value, half) in widened.iter().zip(halves) {
            assert_eq!(value.to_bits(), u32::from(half) << 16);
        }
        assert_eq!(widened[2], 1.0);
        assert_eq!(widened[3], -123.5);
    }
}
