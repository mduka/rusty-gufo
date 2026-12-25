//! A read-only reader of a PyTorch state dict (`torch.save`): a ZIP archive
//! of uncompressed entries, one of which describes the tensors as a pickle.
//! A pickle is a program; this one interprets the opcodes and the handful of
//! names a state dict consists of and refuses everything else, so a file can
//! only ever name tensors, never run code. NVIDIA NeMo packs such a file with
//! its configuration into a tar archive, `.nemo`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use gufo_hip::MappedFile;

/// A float32 tensor in the file. `bytes` is `None` where its rows do not
/// follow each other, as after a transposition.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Tensor {
    shape: Vec<usize>,
    bytes: Option<Range<usize>>,
}

/// The float32 tensors of a mapped state dict by name.
pub struct Checkpoint {
    file: Arc<MappedFile>,
    /// Where the state dict is in the file.
    part: Range<usize>,
    tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    /// Maps a file and reads its table of tensors.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_part(path, |file| Ok(0..file.len()))
    }

    /// The state dict that is the member `name` of a tar archive.
    pub fn open_packed(path: &Path, name: &str) -> Result<Self, String> {
        Self::open_part(path, |file| member(file, name))
    }

    fn open_part(
        path: &Path,
        part: impl Fn(&[u8]) -> Result<Range<usize>, String>,
    ) -> Result<Self, String> {
        let at = |error: String| format!("{}: {error}", path.display());
        let file = MappedFile::open(path).map_err(|error| at(error.to_string()))?;
        let part = part(file.bytes()).map_err(at)?;
        let tensors = read(&file.bytes()[part.clone()]).map_err(at)?;
        Ok(Self { file, part, tensors })
    }

    /// Drops the file's pages from memory once its values are read.
    pub fn release_pages(&self) {
        self.file.release_pages();
    }

    /// The values of the float32 tensor `name`, which has this shape.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let tensor =
            self.tensors.get(name).ok_or_else(|| format!("the model lacks a float32 {name}"))?;
        if tensor.shape != shape {
            return Err(format!("{name} is {:?}, expected {shape:?}", tensor.shape));
        }
        let bytes = tensor.bytes.clone();
        let bytes = bytes.ok_or_else(|| format!("{name} does not hold its rows in order"))?;
        let bytes = &self.file.bytes()[self.part.clone()][bytes];
        Ok(bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect())
    }
}

/// Little-endian fields read in order, each checked against the end.
struct Fields<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(len).filter(|&end| end <= self.bytes.len());
        let taken = &self.bytes[self.at..end.ok_or("the file is cut short")?];
        self.at += len;
        Ok(taken)
    }

    fn skip(&mut self, len: usize) -> Result<(), String> {
        self.take(len).map(|_| ())
    }

    fn number(&mut self, len: usize) -> Result<usize, String> {
        Ok(self.take(len)?.iter().rev().fold(0, |value, &byte| value << 8 | usize::from(byte)))
    }

    fn expect(&mut self, signature: &[u8], what: &str) -> Result<(), String> {
        if self.take(signature.len())? == signature {
            return Ok(());
        }
        Err(format!("not a PyTorch checkpoint: no {what}"))
    }

    fn text(&mut self, len: usize) -> Result<&'a str, String> {
        std::str::from_utf8(self.take(len)?).map_err(|_| "a name is not UTF-8".into())
    }

    /// The text up to the next line feed.
    fn line(&mut self) -> Result<&'a str, String> {
        let len = self.bytes[self.at..].iter().position(|&byte| byte == b'\n');
        let line = self.text(len.ok_or("the file is cut short")?)?;
        self.at += 1;
        Ok(line)
    }
}

/// The byte range of the member `name` of a tar archive, which may be stored
/// as `./name`.
fn member(file: &[u8], name: &str) -> Result<Range<usize>, String> {
    const BLOCK: usize = 512;
    let mut fields = Fields { bytes: file, at: 0 };
    loop {
        let header = fields.take(BLOCK)?;
        if &header[257..262] != b"ustar" {
            return Err(format!("the archive has no {name}"));
        }
        // Text ends at the first zero, numbers are octal text.
        let text = |field: Range<usize>| {
            let field = header[field].split(|&byte| byte == 0).next().unwrap_or_default();
            std::str::from_utf8(field).map_err(|_| "a name is not UTF-8")
        };
        let size = usize::from_str_radix(text(124..136)?.trim(), 8);
        let size = size.map_err(|_| "a member of the archive has no size")?;
        let begin = fields.at;
        fields.skip(size)?;
        let found = text(0..100)?;
        if found.strip_prefix("./").unwrap_or(found) == name {
            return Ok(begin..fields.at);
        }
        fields.skip(size.next_multiple_of(BLOCK) - size)?;
    }
}

/// The byte ranges of an archive's entries by name.
fn entries(file: &[u8]) -> Result<HashMap<&str, Range<usize>>, String> {
    // The end record is the file's last 22 bytes: PyTorch writes no comment.
    const END: usize = 22;
    let begin = file.len().checked_sub(END).ok_or("not a PyTorch checkpoint: too short")?;
    let mut end = Fields { bytes: file, at: begin };
    end.expect(b"PK\x05\x06", "ZIP archive")?;
    end.skip(6)?;
    let count = end.number(2)?;
    end.skip(4)?;
    let mut directory = Fields { bytes: file, at: end.number(4)? };
    let mut entries = HashMap::with_capacity(count);
    for _ in 0..count {
        if directory.at > begin {
            return Err("the archive's directory is out of place".into());
        }
        directory.expect(b"PK\x01\x02", "ZIP directory")?;
        directory.skip(6)?;
        let method = directory.number(2)?;
        directory.skip(8)?;
        let (packed, size) = (directory.number(4)?, directory.number(4)?);
        let (name, extra, comment) =
            (directory.number(2)?, directory.number(2)?, directory.number(2)?);
        directory.skip(8)?;
        let header = directory.number(4)?;
        let name = directory.text(name)?;
        directory.skip(extra + comment)?;
        if method != 0 || packed != size {
            return Err(format!("{name} is compressed"));
        }
        // The entry follows its own header, whose extra field pads it.
        let mut local = Fields { bytes: file, at: header.min(file.len()) };
        local.expect(b"PK\x03\x04", "ZIP entry")?;
        local.skip(22)?;
        let (name_len, extra) = (local.number(2)?, local.number(2)?);
        local.skip(name_len + extra)?;
        let data = local.at;
        local.skip(size)?;
        entries.insert(name, data..local.at);
    }
    Ok(entries)
}

/// What the pickle of a state dict builds.
#[derive(Debug, Clone)]
enum Value {
    Mark,
    Flag,
    Integer(usize),
    Text(Rc<str>),
    /// `module name` of a class or function.
    Global(Rc<str>),
    Tuple(Rc<[Value]>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    /// The entry of a storage under `data/` and whether it is float32.
    Storage(Rc<str>, bool),
    /// First element, shape and steps in a storage.
    Tensor {
        storage: Rc<str>,
        float32: bool,
        offset: usize,
        shape: Rc<[usize]>,
        steps: Rc<[usize]>,
    },
}

impl Value {
    fn integer(&self) -> Result<usize, String> {
        match self {
            Self::Integer(value) => Ok(*value),
            _ => Err("unexpected value in the pickle".into()),
        }
    }

    fn integers(&self) -> Result<Rc<[usize]>, String> {
        match self {
            Self::Tuple(items) => items.iter().map(Self::integer).collect(),
            _ => Err("unexpected value in the pickle".into()),
        }
    }
}

/// The stack machine of a pickle.
#[derive(Default)]
struct Machine {
    stack: Vec<Value>,
    memo: HashMap<usize, Value>,
}

impl Machine {
    fn pop(&mut self) -> Result<Value, String> {
        self.stack.pop().ok_or_else(|| "the pickle's stack is empty".into())
    }

    /// The values above the last mark.
    fn marked(&mut self) -> Result<Vec<Value>, String> {
        let mark = self.stack.iter().rposition(|value| matches!(value, Value::Mark));
        let mark = mark.ok_or("the pickle lacks a mark")?;
        let values = self.stack.split_off(mark + 1);
        self.stack.pop();
        Ok(values)
    }

    fn tuple(&mut self, len: usize) -> Result<Value, String> {
        let begin = self.stack.len().checked_sub(len).ok_or("the pickle's stack is empty")?;
        Ok(Value::Tuple(self.stack.split_off(begin).into()))
    }

    fn put(&mut self, slot: usize) -> Result<(), String> {
        let top = self.stack.last().ok_or("the pickle's stack is empty")?;
        self.memo.insert(slot, top.clone());
        Ok(())
    }

    fn get(&mut self, slot: usize) -> Result<Value, String> {
        self.memo.get(&slot).cloned().ok_or_else(|| "the pickle's memo lacks a value".into())
    }

    /// Adds `items`, keys and values in turn, to the dictionary on top.
    fn set(&mut self, items: &[Value]) -> Result<(), String> {
        let Some(Value::Dict(dict)) = self.stack.last() else {
            return Err("unexpected value in the pickle".into());
        };
        let pairs = items.as_chunks::<2>().0;
        dict.borrow_mut().extend(pairs.iter().map(|[key, value]| (key.clone(), value.clone())));
        Ok(())
    }
}

/// `('storage', class, key, device, elements)`.
fn storage(id: &Value) -> Result<Value, String> {
    if let Value::Tuple(parts) = id
        && let [Value::Text(kind), Value::Global(class), Value::Text(key), ..] = &**parts
        && &**kind == "storage"
    {
        return Ok(Value::Storage(key.clone(), &**class == "torch FloatStorage"));
    }
    Err("unexpected storage in the pickle".into())
}

/// The calls a state dict consists of.
fn call(function: &Value, arguments: &Value) -> Result<Value, String> {
    let (Value::Global(name), Value::Tuple(arguments)) = (function, arguments) else {
        return Err("unexpected call in the pickle".into());
    };
    match (&**name, &**arguments) {
        ("collections OrderedDict", []) => Ok(Value::Dict(Rc::default())),
        // (storage, offset, shape, steps, requires_grad, hooks).
        (
            "torch._utils _rebuild_tensor_v2",
            [Value::Storage(storage, float32), offset, shape, steps, ..],
        ) => Ok(Value::Tensor {
            storage: storage.clone(),
            float32: *float32,
            offset: offset.integer()?,
            shape: shape.integers()?,
            steps: steps.integers()?,
        }),
        // (function, class, arguments, attributes) of a tensor with
        // attributes, which change nothing about its values.
        ("torch._tensor _rebuild_from_type_v2", [function, _, arguments, _]) => {
            call(function, arguments)
        }
        _ => Err(format!("the pickle calls {name}, which a state dict does not")),
    }
}

/// The named values of a pickled state dict.
fn unpickle(pickle: &[u8]) -> Result<Vec<(Value, Value)>, String> {
    let mut code = Fields { bytes: pickle, at: 0 };
    code.expect(b"\x80\x02", "pickle of protocol 2")?;
    let mut machine = Machine::default();
    loop {
        let value = match code.number(1)? as u8 {
            b'(' => Value::Mark,
            b')' => Value::Tuple([].into()),
            b'}' => Value::Dict(Rc::default()),
            0x88 | 0x89 => Value::Flag,
            b'K' => Value::Integer(code.number(1)?),
            b'M' => Value::Integer(code.number(2)?),
            // Signed, but a state dict has no negative numbers.
            b'J' => Value::Integer(code.number(4)?),
            b'X' => {
                let len = code.number(4)?;
                Value::Text(code.text(len)?.into())
            }
            b'c' => {
                let module = code.line()?;
                Value::Global(format!("{module} {}", code.line()?).into())
            }
            0x85 => machine.tuple(1)?,
            0x86 => machine.tuple(2)?,
            0x87 => machine.tuple(3)?,
            b't' => Value::Tuple(machine.marked()?.into()),
            b'h' => machine.get(code.number(1)?)?,
            b'j' => machine.get(code.number(4)?)?,
            b'Q' => storage(&machine.pop()?)?,
            b'R' => {
                let arguments = machine.pop()?;
                call(&machine.pop()?, &arguments)?
            }
            b'q' => {
                machine.put(code.number(1)?)?;
                continue;
            }
            b'r' => {
                machine.put(code.number(4)?)?;
                continue;
            }
            b's' => {
                let value = machine.pop()?;
                let key = machine.pop()?;
                machine.set(&[key, value])?;
                continue;
            }
            b'u' => {
                let items = machine.marked()?;
                machine.set(&items)?;
                continue;
            }
            // The dictionary's own attributes (its `_metadata`).
            b'b' => {
                machine.pop()?;
                continue;
            }
            b'.' => {
                return match machine.pop()? {
                    Value::Dict(dict) => Ok(dict.take()),
                    _ => Err("the pickle is not a state dict".into()),
                };
            }
            other => return Err(format!("unsupported pickle opcode {other:#04x}")),
        };
        machine.stack.push(value);
    }
}

fn read(file: &[u8]) -> Result<HashMap<String, Tensor>, String> {
    let entries = entries(file)?;
    // Every name begins with the archive's own.
    let (root, pickle) = entries
        .iter()
        .find_map(|(name, range)| Some((name.strip_suffix("/data.pkl")?, range.clone())))
        .ok_or("not a PyTorch checkpoint: no data.pkl")?;
    let entry = |name: &str| entries.get(format!("{root}/{name}").as_str()).cloned();
    if entry("byteorder").is_some_and(|range| &file[range] != b"little") {
        return Err("the checkpoint is not little-endian".into());
    }
    let mut tensors = HashMap::new();
    for (name, value) in unpickle(&file[pickle])? {
        let (Value::Text(name), Value::Tensor { storage, float32, offset, shape, steps }) =
            (name, value)
        else {
            return Err("the pickle is not a state dict".into());
        };
        if !float32 {
            continue;
        }
        let mut count = 1usize;
        let mut in_order = shape.len() == steps.len();
        for (&size, &step) in shape.iter().zip(&*steps).rev() {
            in_order &= size == 1 || step == count;
            count = count.checked_mul(size).ok_or_else(|| format!("{name} is too large"))?;
        }
        let data = entry(&format!("data/{storage}"));
        let data = data.ok_or_else(|| format!("the checkpoint lacks the data of {name}"))?;
        let elements = offset.checked_add(count).filter(|&end| end <= data.len() / 4);
        let end = elements.ok_or_else(|| format!("{name} exceeds its storage"))?;
        let bytes = in_order.then(|| data.start + offset * 4..data.start + end * 4);
        tensors.insert(name.to_string(), Tensor { shape: shape.to_vec(), bytes });
    }
    Ok(tensors)
}
