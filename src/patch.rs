//! Patching a binary (batch 10b, track patch).
//!
//! Named, versioned patch sets per binary, kept in the annotation layer
//! (kind [`KIND`], key = the set name), so their storage, history,
//! concurrency and export are the annotations'. A patch states new bytes at
//! addresses of the stored input; the original bytes are the input's own (a
//! binary ID is the input's SHA-256), so only new bytes are stored. Every
//! operation is resolved to bytes when it is added; writing a set needs no
//! assembly or name resolution again.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::analysis::{self, FunctionGraph, Limits};
use crate::annotations::{self, Applied, Edit, Source, WriteOptions};
use crate::function_index::{Containing, FunctionIndex, NameKind};
use crate::image::Image;
use crate::onecall::{Session, hex};

pub mod asm;
mod asm_a64;
#[cfg(test)]
mod asm_a64_samples;
#[cfg(test)]
mod asm_tests;
mod asm_x86;
#[cfg(feature = "cli")]
pub mod cli;
pub mod layout;
pub mod preview;
#[cfg(test)]
mod tests;
pub mod tools;
pub mod write;

use asm::{Arch, Symbol};
use layout::Layout;

/// The annotation kind of a patch set.
pub const KIND: &str = "patch.set";
/// The format of a stored set.
pub const FORMAT: u64 = 1;
/// At most this many operations per set.
pub const MAX_OPS: usize = 256;
/// At most this many bytes per operation.
pub const MAX_OP_BYTES: u64 = 4096;
/// At most this many operations changed per call.
pub const MAX_REQUEST_OPS: usize = 64;
/// At most this many patch sets per binary are listed or read.
pub const MAX_SETS: usize = 1024;
/// Conflicting writers: attempts before `conflict` is returned.
const MAX_ATTEMPTS: usize = 8;

const ANALYSIS_LIMITS: Limits = Limits {
    max_instructions: 100_000,
    max_blocks: 10_000,
};

/// What an operation does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    Bytes,
    Assemble,
    Fill,
}

impl OpKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bytes => "bytes",
            Self::Assemble => "assemble",
            Self::Fill => "fill",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "bytes" => Self::Bytes,
            "assemble" => Self::Assemble,
            "fill" => Self::Fill,
            _ => return None,
        })
    }
}

/// One stored, resolved operation.
#[derive(Debug, Clone, PartialEq)]
pub struct Op {
    pub id: u64,
    pub kind: OpKind,
    pub address: u64,
    /// The new bytes (length = the patched range).
    pub bytes: Vec<u8>,
    /// Assembly text, or the fill value, as given.
    pub source: Option<String>,
    /// Assembled rows: address, source, bytes, decoded text.
    pub instructions: Vec<Value>,
    /// Original instructions overwritten (assemble).
    pub replaced: Option<u64>,
    /// Bytes of nop padding (assemble).
    pub padding: Option<u64>,
    pub function: Option<u64>,
    /// Checks overridden with force, each in words.
    pub forced: Vec<String>,
    /// Facts worth knowing that refused nothing.
    pub notes: Vec<String>,
}

impl Op {
    pub fn end(&self) -> u64 {
        self.address + self.bytes.len() as u64
    }

    pub fn json(&self) -> Value {
        let mut row = json!({
            "id": self.id,
            "kind": self.kind.name(),
            "address": hex(self.address),
            "length": self.bytes.len(),
            "bytes": asm::hex_bytes(&self.bytes),
        });
        if let Some(source) = &self.source {
            row["source"] = json!(source);
        }
        if !self.instructions.is_empty() {
            row["instructions"] = json!(self.instructions);
        }
        if let Some(replaced) = self.replaced {
            row["replaced"] = json!(replaced);
        }
        if let Some(padding) = self.padding {
            row["padding"] = json!(padding);
        }
        if let Some(function) = self.function {
            row["function"] = json!(hex(function));
        }
        if !self.forced.is_empty() {
            row["forced"] = json!(self.forced);
        }
        if !self.notes.is_empty() {
            row["notes"] = json!(self.notes);
        }
        row
    }

    fn from_json(value: &Value) -> Result<Self> {
        let text = |key: &str| value.get(key).and_then(Value::as_str);
        let id = value.get("id").and_then(Value::as_u64).context("op id")?;
        let kind = text("kind").and_then(OpKind::parse).context("op kind")?;
        let address = text("address")
            .and_then(|text| text.strip_prefix("0x"))
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            .context("op address")?;
        let bytes = asm::parse_hex(text("bytes").context("op bytes")?)?;
        anyhow::ensure!(
            !bytes.is_empty() && bytes.len() as u64 <= MAX_OP_BYTES,
            "op {id} covers {} bytes, outside 1..={MAX_OP_BYTES}",
            bytes.len()
        );
        anyhow::ensure!(
            address.checked_add(bytes.len() as u64).is_some(),
            "op {id} wraps the address space"
        );
        let strings = |key: &str| -> Vec<String> {
            value
                .get(key)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .take(64)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(Self {
            id,
            kind,
            address,
            bytes,
            source: text("source").map(str::to_owned),
            instructions: value
                .get("instructions")
                .and_then(Value::as_array)
                .map(|rows| rows.iter().take(asm::MAX_INSTRUCTIONS).cloned().collect())
                .unwrap_or_default(),
            replaced: value.get("replaced").and_then(Value::as_u64),
            padding: value.get("padding").and_then(Value::as_u64),
            function: text("function")
                .and_then(|text| text.strip_prefix("0x"))
                .and_then(|digits| u64::from_str_radix(digits, 16).ok()),
            forced: strings("forced"),
            notes: strings("notes"),
        })
    }
}

/// A named, versioned patch set.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchSet {
    pub name: String,
    pub version: u64,
    pub architecture: String,
    pub next_id: u64,
    pub description: Option<String>,
    /// Ordered by address; never overlapping.
    pub ops: Vec<Op>,
}

impl PatchSet {
    pub fn new(name: &str, arch: Arch) -> Self {
        Self {
            name: name.to_owned(),
            version: 0,
            architecture: arch.name().to_owned(),
            next_id: 1,
            description: None,
            ops: Vec::new(),
        }
    }

    pub fn value(&self) -> Value {
        let mut value = json!({
            "format": FORMAT,
            "version": self.version,
            "architecture": self.architecture,
            "next_id": self.next_id,
            "ops": self.ops.iter().map(Op::json).collect::<Vec<_>>(),
        });
        if let Some(description) = &self.description {
            value["description"] = json!(description);
        }
        value
    }

    /// Read a stored set. The value may come from an import: every field
    /// is checked.
    pub fn from_value(name: &str, value: &Value) -> Result<Self> {
        let format = value.get("format").and_then(Value::as_u64);
        anyhow::ensure!(
            format == Some(FORMAT),
            "patch set {name:?} has format {format:?}; this zword reads format {FORMAT}"
        );
        let ops_value = value
            .get("ops")
            .and_then(Value::as_array)
            .context("patch set without ops")?;
        anyhow::ensure!(ops_value.len() <= MAX_OPS, "more than {MAX_OPS} operations");
        let mut ops = ops_value
            .iter()
            .map(Op::from_json)
            .collect::<Result<Vec<_>>>()
            .with_context(|| format!("patch set {name:?}"))?;
        ops.sort_by_key(|op| op.address);
        for pair in ops.windows(2) {
            anyhow::ensure!(
                pair[0].end() <= pair[1].address,
                "patch set {name:?}: operations {} and {} overlap",
                pair[0].id,
                pair[1].id
            );
        }
        Ok(Self {
            name: name.to_owned(),
            version: value.get("version").and_then(Value::as_u64).unwrap_or(0),
            architecture: value
                .get("architecture")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            next_id: value
                .get("next_id")
                .and_then(Value::as_u64)
                .unwrap_or(ops.iter().map(|op| op.id + 1).max().unwrap_or(1)),
            description: value
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_owned),
            ops,
        })
    }

    pub fn changed_bytes(&self) -> u64 {
        self.ops.iter().map(|op| op.bytes.len() as u64).sum()
    }

    pub fn summary(&self) -> Value {
        json!({
            "name": self.name,
            "version": self.version,
            "architecture": self.architecture,
            "ops": self.ops.len(),
            "bytes": self.changed_bytes(),
            "description": self.description,
        })
    }
}

/// Check a set name: 1..=64 bytes of `[A-Za-z0-9_.-]`.
pub fn validate_name(name: &str) -> Result<()> {
    anyhow::ensure!(
        !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')),
        "a patch set name is 1 to 64 characters of letters, digits, _ . -"
    );
    Ok(())
}

/// A stored set with the annotation revision it was read at and the
/// annotation entry's author, source and time.
pub struct Stored {
    pub set: PatchSet,
    pub revision: u64,
    pub entry: Option<annotations::Entry>,
}

/// Read one set; `None` when absent. `revision` is the annotation revision.
pub fn load(root: &Path, binary_id: &str, name: &str) -> Result<(Option<Stored>, u64)> {
    validate_name(name)?;
    let set = annotations::load(root, binary_id)?;
    let revision = set.revision();
    let Some(entry) = set.get(KIND, name) else {
        return Ok((None, revision));
    };
    Ok((
        Some(Stored {
            set: PatchSet::from_value(name, &entry.value)?,
            revision,
            entry: Some(entry.clone()),
        }),
        revision,
    ))
}

/// Every set of a binary (each read or its error), in name order.
pub fn load_all(root: &Path, binary_id: &str) -> Result<(Vec<(String, Result<Stored>)>, u64)> {
    let set = annotations::load(root, binary_id)?;
    let revision = set.revision();
    let sets = set
        .kind(KIND)
        .take(MAX_SETS)
        .map(|(name, entry)| {
            (
                name.to_owned(),
                PatchSet::from_value(name, &entry.value).map(|set| Stored {
                    set,
                    revision,
                    entry: Some(entry.clone()),
                }),
            )
        })
        .collect();
    Ok((sets, revision))
}

/// The stored input of a binary, its layout and architecture.
pub struct Input {
    pub bytes: Arc<Vec<u8>>,
    pub layout: Layout,
    pub arch: Arch,
}

/// Read the stored input and its layout; `Err(reply)` when the binary
/// cannot be patched (with the reason). `verify` hashes the bytes against
/// the binary ID.
pub fn read_input(
    root: &Path,
    binary_id: &str,
    verify: bool,
) -> Result<std::result::Result<Input, Value>> {
    read_input_within(root, binary_id, verify, MAX_PATCH_INPUT_BYTES)
}

/// The largest stored input the patch tools open. They hold the whole file
/// in memory (and the writer a patched copy of it), so the store's own
/// input limit, 32 GiB by default, is not theirs.
pub const MAX_PATCH_INPUT_BYTES: u64 = 1 << 30;

/// [`read_input`] with the size limit given.
pub(crate) fn read_input_within(
    root: &Path,
    binary_id: &str,
    verify: bool,
    max_bytes: u64,
) -> Result<std::result::Result<Input, Value>> {
    let path = crate::store::open_snapshot(root, binary_id)?;
    let file = File::open(&path).with_context(|| format!("reading {}", path.display()))?;
    read_input_from_file(file, binary_id, verify, max_bytes, None)
}

pub(crate) fn read_input_from_file(
    mut file: File,
    binary_id: &str,
    verify: bool,
    max_bytes: u64,
    expected_size: Option<u64>,
) -> Result<std::result::Result<Input, Value>> {
    let size = file.metadata()?.len();
    if expected_size.is_some_and(|expected| expected != size) {
        return Ok(Err(json!({"status": "failed", "binary_id": binary_id,
            "reason": "snapshot_size_changed", "expected_input_bytes": expected_size,
            "input_bytes": size})));
    }
    if size > max_bytes {
        let mut reply = unsupported(
            binary_id,
            "the patch tools read the whole input into memory and do not open an input this large",
        );
        reply["input_bytes"] = serde_json::json!(size);
        reply["max_input_bytes"] = serde_json::json!(max_bytes);
        return Ok(Err(reply));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(usize::try_from(size)?)?;
    file.by_ref()
        .take(size.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != size {
        return Ok(Err(json!({"status": "failed", "binary_id": binary_id,
            "reason": "snapshot_size_changed", "expected_input_bytes": size,
            "input_bytes": bytes.len()})));
    }
    if verify {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(&bytes);
        let text: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        if !text.eq_ignore_ascii_case(binary_id) {
            return Ok(Err(unsupported(
                binary_id,
                "the stored input of this binary is not the file the binary ID names (a view of \
                 a container member); import the file on its own to patch it",
            )));
        }
    }
    let layout = match layout::parse(&bytes) {
        Ok(layout) => layout,
        Err(reason) => return Ok(Err(unsupported(binary_id, &reason))),
    };
    let Some(arch) = layout.arch else {
        return Ok(Err(unsupported(
            binary_id,
            &format!(
                "patching assembles x86-64 and AArch64 only; this {} file's {} is neither \
                 (bytes and fill operations need an architecture too)",
                layout.format.name(),
                layout.machine
            ),
        )));
    };
    Ok(Ok(Input {
        bytes: Arc::new(bytes),
        layout,
        arch,
    }))
}

pub(crate) fn unsupported(binary_id: &str, message: &str) -> Value {
    json!({"status": "unsupported", "binary_id": binary_id, "message": message})
}

/// One requested change of a set.
#[derive(Debug, Clone, PartialEq)]
pub enum OpRequest {
    Bytes {
        address: u64,
        hex: String,
    },
    Assemble {
        address: u64,
        text: String,
        replace: Option<u64>,
        force: bool,
    },
    Fill {
        address: u64,
        length: u64,
        value: String,
        force: bool,
    },
    Remove {
        id: u64,
    },
}

impl OpRequest {
    /// From the JSON form the tools take: `{"kind": "bytes", "address":
    /// "0x..", "hex": ".."}`, `{"kind": "assemble", "address", "text",
    /// "replace", "force"}`, `{"kind": "fill", "address", "length",
    /// "value"}`, `{"kind": "remove", "id"}`.
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value.as_object().context("an operation is a JSON object")?;
        for key in object.keys() {
            anyhow::ensure!(
                matches!(
                    key.as_str(),
                    "kind"
                        | "address"
                        | "hex"
                        | "text"
                        | "replace"
                        | "force"
                        | "length"
                        | "value"
                        | "id"
                ),
                "unknown operation field {key:?}; accepted: kind, address, hex, text, replace, \
                 force, length, value, id"
            );
        }
        let kind = object
            .get("kind")
            .and_then(Value::as_str)
            .context("an operation needs kind: bytes, assemble, fill or remove")?;
        let address = || -> Result<u64> {
            let value = object
                .get("address")
                .context("an operation needs address")?;
            parse_u64(value).context("address is a 0x hexadecimal or decimal number")
        };
        let force = object
            .get("force")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(match kind {
            "bytes" => Self::Bytes {
                address: address()?,
                hex: object
                    .get("hex")
                    .and_then(Value::as_str)
                    .context("bytes needs hex")?
                    .to_owned(),
            },
            "assemble" => Self::Assemble {
                address: address()?,
                text: object
                    .get("text")
                    .and_then(Value::as_str)
                    .context("assemble needs text")?
                    .to_owned(),
                replace: object.get("replace").map(parse_u64).transpose()?,
                force,
            },
            "fill" => Self::Fill {
                address: address()?,
                length: parse_u64(object.get("length").context("fill needs length")?)?,
                value: object
                    .get("value")
                    .map(|value| match value {
                        Value::String(text) => text.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_else(|| "nop".to_owned()),
                force,
            },
            "remove" => Self::Remove {
                id: parse_u64(object.get("id").context("remove needs id")?)?,
            },
            other => bail!("operation kind {other:?} is not bytes, assemble, fill or remove"),
        })
    }
}

/// A number given as JSON: an integer or a `0x` hexadecimal or decimal
/// string.
pub fn parse_u64(value: &Value) -> Result<u64> {
    match value {
        Value::Number(number) => number.as_u64().context("expected a non-negative integer"),
        Value::String(text) => parse_u64_text(text),
        _ => bail!("expected a number"),
    }
}

pub fn parse_u64_text(text: &str) -> Result<u64> {
    let text = text.trim();
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => u64::from_str_radix(digits, 16)
            .with_context(|| format!("{text:?} is not a hexadecimal number")),
        None => text
            .parse()
            .with_context(|| format!("{text:?} is not a number")),
    }
}

/// What a whole edit asks for.
#[derive(Debug, Clone, Default)]
pub struct EditRequest {
    pub set: String,
    pub ops: Vec<OpRequest>,
    /// Remove the whole set.
    pub drop: bool,
    pub description: Option<String>,
    /// Apply only when the set is at this version (0: the set must not exist).
    pub expected_version: Option<u64>,
    pub by: Source,
    pub author: Option<String>,
}

/// What the analysis of the image says about an address: the function, its
/// graph, the instruction boundaries.
struct CodeContext {
    function: Option<(u64, u64)>,
    /// Instruction (address, size) of the graph, by address.
    instructions: Vec<(u64, u64)>,
    /// Direct successors of every instruction, with their source.
    edges: Vec<(u64, u64)>,
    graph_status: Option<&'static str>,
}

fn code_context(image: &Image, index: Option<&FunctionIndex>, address: u64) -> CodeContext {
    let mut context = CodeContext {
        function: None,
        instructions: Vec::new(),
        edges: Vec::new(),
        graph_status: None,
    };
    let Some(index) = index else {
        return context;
    };
    let Containing::Inside(function) = index.containing(address) else {
        return context;
    };
    context.function = Some((function.address, function.end));
    let graph: FunctionGraph =
        match analysis::analyze_function(image, function.address, ANALYSIS_LIMITS) {
            Ok(graph) => graph,
            Err(_) => {
                context.graph_status = Some("failed");
                return context;
            }
        };
    context.graph_status = Some(match graph.status {
        analysis::AnalysisStatus::Complete => "complete",
        analysis::AnalysisStatus::Partial => "partial",
    });
    for block in &graph.blocks {
        for instruction in &block.instructions {
            context
                .instructions
                .push((instruction.address, u64::from(instruction.size)));
            for successor in &instruction.successors {
                context.edges.push((instruction.address, *successor));
            }
        }
    }
    context.instructions.sort_unstable();
    context.instructions.dedup();
    context
}

/// The names an operation's assembly may use.
fn resolver<'a>(
    index: Option<&'a FunctionIndex>,
    annotated: Option<&'a annotations::AnnotationSet>,
) -> impl Fn(&str) -> Option<Symbol> + 'a {
    move |name: &str| {
        if let Some(index) = index {
            let range = index.names_exact(name);
            let mut slot = None;
            for ordinal in range {
                let found = index.name(ordinal);
                match found.kind {
                    NameKind::Function | NameKind::ImportThunk | NameKind::Data => {
                        return Some(Symbol::Address(found.address));
                    }
                    NameKind::Import => slot = Some(Symbol::Slot(found.address)),
                }
            }
            if slot.is_some() {
                return slot;
            }
        }
        annotated
            .and_then(|set| set.named(name))
            .map(|(address, _)| Symbol::Address(address))
    }
}

/// Everything resolving an operation needs.
pub(crate) struct Resolving<'a> {
    pub input: &'a Input,
    pub image: Arc<Image>,
    pub index: Option<Arc<FunctionIndex>>,
    pub annotated: Option<Arc<annotations::AnnotationSet>>,
}

/// Why an operation was refused.
#[derive(Debug, Clone)]
pub struct Refusal {
    /// unsupported, invalid, unmapped, header, signature, encrypted,
    /// compressed, not_executable, overlap, boundary, overrun,
    /// next_function, branch_target, alignment, too_large, not_found.
    pub reason: String,
    pub message: String,
}

fn refuse(reason: &str, message: impl Into<String>) -> Refusal {
    Refusal {
        reason: reason.to_owned(),
        message: message.into(),
    }
}

impl Resolving<'_> {
    fn locate(&self, address: u64, length: u64) -> std::result::Result<layout::Located, Refusal> {
        if length == 0 || length > MAX_OP_BYTES {
            return Err(refuse(
                "too_large",
                format!("an operation covers 1 to {MAX_OP_BYTES} bytes, not {length}"),
            ));
        }
        self.input
            .layout
            .locate(address, length)
            .map_err(|(kind, message)| refuse(kind, message))
    }

    fn original(&self, address: u64, length: u64) -> Vec<u8> {
        match self.input.layout.locate(address, length) {
            Ok(located) => {
                let start = located.file_offset as usize;
                self.input.bytes[start..start + length as usize].to_vec()
            }
            Err(_) => Vec::new(),
        }
    }

    /// Resolve a new operation (`Remove` is handled by the caller).
    pub(crate) fn resolve(&self, id: u64, request: &OpRequest) -> std::result::Result<Op, Refusal> {
        let arch = self.input.arch;
        match request {
            OpRequest::Bytes { address, hex } => {
                let bytes =
                    asm::parse_hex(hex).map_err(|error| refuse("invalid", error.to_string()))?;
                let located = self.locate(*address, bytes.len() as u64)?;
                let mut op = Op {
                    id,
                    kind: OpKind::Bytes,
                    address: *address,
                    bytes,
                    source: None,
                    instructions: Vec::new(),
                    replaced: None,
                    padding: None,
                    function: None,
                    forced: Vec::new(),
                    notes: Vec::new(),
                };
                if located.executable {
                    self.note_splits(&mut op);
                }
                Ok(op)
            }
            OpRequest::Fill {
                address,
                length,
                value,
                force: _,
            } => {
                let bytes = if value == "nop" {
                    let nop = arch.nop();
                    if length % nop.len() as u64 != 0 || address % arch.alignment() != 0 {
                        return Err(refuse(
                            "alignment",
                            format!(
                                "a nop fill on {} needs an address and a length that are \
                                 multiples of {}",
                                arch.name(),
                                nop.len()
                            ),
                        ));
                    }
                    if *length > MAX_OP_BYTES {
                        return Err(refuse("too_large", format!("at most {MAX_OP_BYTES} bytes")));
                    }
                    nop.repeat((*length / nop.len() as u64) as usize)
                } else {
                    let byte = parse_u64_text(value)
                        .ok()
                        .filter(|byte| *byte <= 0xff)
                        .ok_or_else(|| {
                            refuse("invalid", "value is nop or a byte (0x00 to 0xff)")
                        })?;
                    if *length > MAX_OP_BYTES {
                        return Err(refuse("too_large", format!("at most {MAX_OP_BYTES} bytes")));
                    }
                    vec![byte as u8; *length as usize]
                };
                let located = self.locate(*address, bytes.len() as u64)?;
                let mut op = Op {
                    id,
                    kind: OpKind::Fill,
                    address: *address,
                    bytes,
                    source: Some(value.clone()),
                    instructions: Vec::new(),
                    replaced: None,
                    padding: None,
                    function: None,
                    forced: Vec::new(),
                    notes: Vec::new(),
                };
                if located.executable {
                    self.note_splits(&mut op);
                }
                Ok(op)
            }
            OpRequest::Assemble {
                address,
                text,
                replace,
                force,
            } => self.assemble(id, *address, text, *replace, *force),
            OpRequest::Remove { .. } => Err(refuse("invalid", "remove is not resolved")),
        }
    }

    /// Note original instructions the range starts or ends inside.
    fn note_splits(&self, op: &mut Op) {
        let context = code_context(&self.image, self.index.as_deref(), op.address);
        op.function = context.function.map(|(start, _)| start);
        let end = op.end();
        for (start, size) in &context.instructions {
            let stop = start + size;
            let cut_start = *start < op.address && stop > op.address;
            let cut_end = *start < end && stop > end;
            if cut_start || cut_end {
                op.notes.push(format!(
                    "the range {} the original instruction at {} ({} bytes); check the preview",
                    if cut_start {
                        "starts inside"
                    } else {
                        "ends inside"
                    },
                    hex(*start),
                    size
                ));
            }
        }
        if context.function.is_none() {
            op.notes
                .push("no indexed function holds this range; boundaries not checked".to_owned());
        }
    }

    fn assemble(
        &self,
        id: u64,
        address: u64,
        text: &str,
        replace: Option<u64>,
        force: bool,
    ) -> std::result::Result<Op, Refusal> {
        let arch = self.input.arch;
        let located = self.locate(address, arch.alignment().max(1))?;
        if !located.executable {
            return Err(refuse(
                "not_executable",
                format!(
                    "{} is in {}, which is not executable; use a bytes operation to change data",
                    hex(address),
                    located.mapping
                ),
            ));
        }
        let names = resolver(self.index.as_deref(), self.annotated.as_deref());
        let assembled = asm::assemble(arch, address, text, &names).map_err(|(index, error)| {
            refuse(
                error.status(),
                format!("instruction {}: {}", index + 1, error.message()),
            )
        })?;
        let length: u64 = assembled.iter().map(|row| row.bytes.len() as u64).sum();
        let mut code: Vec<u8> = assembled.iter().flat_map(|row| row.bytes.clone()).collect();
        let mut forced = Vec::new();
        let mut notes = Vec::new();
        let context = code_context(&self.image, self.index.as_deref(), address);
        // Original instruction boundaries from the address: the graph's
        // contiguous instructions, then a linear decode.
        let mut originals: Vec<(u64, u64, bool)> = Vec::new();
        let in_graph = context
            .instructions
            .iter()
            .any(|(start, _)| *start == address);
        if !in_graph {
            let why = match (context.function, context.graph_status) {
                (None, _) => "no indexed function holds it".to_owned(),
                (Some(_), Some("failed")) => {
                    "the containing function could not be analysed".to_owned()
                }
                (Some((start, _)), _) => format!(
                    "it is not an instruction start of the control-flow graph of the function \
                     at {}",
                    hex(start)
                ),
            };
            if !force {
                return Err(refuse(
                    "boundary",
                    format!(
                        "{} is not a known instruction boundary: {why}. Pass force to decode \
                         linearly from it.",
                        hex(address)
                    ),
                ));
            }
            forced.push(format!(
                "{} is not a known instruction boundary: {why}",
                hex(address)
            ));
        } else {
            let mut at = address;
            for (start, size) in context
                .instructions
                .iter()
                .filter(|(start, _)| *start >= address)
            {
                if *start != at {
                    break;
                }
                originals.push((*start, *size, true));
                at = start + size;
                if originals.len() > 64 {
                    break;
                }
            }
        }
        let wanted = replace.unwrap_or(assembled.len() as u64).clamp(1, 64);
        // Extend by a linear decode where the graph's run ends.
        let need_bytes = length.max(1);
        let covered_by = |originals: &[(u64, u64, bool)], count: usize| -> u64 {
            originals.iter().take(count).map(|(_, size, _)| size).sum()
        };
        while originals.len() < 64
            && (originals.len() < wanted as usize
                || covered_by(&originals, originals.len()) < need_bytes)
        {
            let at = originals
                .last()
                .map_or(address, |(start, size, _)| start + size);
            let window = self.original(at, 16u64.min(located_remaining(&self.input.layout, at)));
            let rows = asm::disassemble(arch, at, &window, 1);
            let Some((start, bytes, text)) = rows.into_iter().next() else {
                break;
            };
            if text.starts_with("(bad)") || text.starts_with(".word") {
                break;
            }
            originals.push((start, bytes.len() as u64, false));
        }
        // Without an explicit replace, overwrite no more original
        // instructions than the new code needs (at most as many as it has).
        let wanted = match replace {
            Some(_) => wanted,
            None => (1..=originals.len())
                .find(|count| covered_by(&originals, *count) >= length)
                .map_or(wanted, |count| (count as u64).min(wanted)),
        };
        if (originals.len() as u64) < wanted {
            return Err(refuse(
                "boundary",
                format!(
                    "only {} original instructions could be read from {}; replace asks for {}",
                    originals.len(),
                    hex(address),
                    wanted
                ),
            ));
        }
        let mut count = wanted as usize;
        let mut covered = covered_by(&originals, count);
        if length > covered {
            let mut extended = count;
            while extended < originals.len() && covered_by(&originals, extended) < length {
                extended += 1;
            }
            if covered_by(&originals, extended) < length {
                return Err(refuse(
                    "overrun",
                    format!("the {length} assembled bytes run past the readable instructions"),
                ));
            }
            if !force {
                return Err(refuse(
                    "overrun",
                    format!(
                        "the {length} assembled bytes overrun the {} original instruction(s) \
                         being replaced ({covered} bytes) into the next instruction at {}; pass \
                         replace {extended} to overwrite {extended} original instructions, or \
                         force",
                        count,
                        hex(address + covered)
                    ),
                ));
            }
            forced.push(format!(
                "overruns {} following original instruction(s) up to {}",
                extended - count,
                hex(address + covered_by(&originals, extended))
            ));
            count = extended;
            covered = covered_by(&originals, count);
        }
        if originals
            .iter()
            .take(count)
            .any(|(_, _, from_graph)| !from_graph)
            && in_graph
        {
            notes.push(
                "some overwritten instructions are past the graph's run and were decoded \
                 linearly"
                    .to_owned(),
            );
        }
        let end = address + covered;
        // Pad with nops to the boundary.
        let padding = covered - length;
        let nop = arch.nop();
        if padding % nop.len() as u64 != 0 {
            return Err(refuse(
                "alignment",
                "the padding is not a whole number of nops",
            ));
        }
        code.extend(nop.repeat((padding / nop.len() as u64) as usize));
        self.locate(address, covered)?;
        // The containing function's extent.
        if let Some((start, function_end)) = context.function {
            let crosses_end = function_end > start && end > function_end;
            let next = self
                .index
                .as_deref()
                .and_then(|index| match index.containing(end - 1) {
                    Containing::Inside(other) if other.address != start => Some(other.address),
                    _ => None,
                });
            if crosses_end || next.is_some() {
                let message = format!(
                    "the overwritten range {}..{} leaves the function at {} (extent end {}{})",
                    hex(address),
                    hex(end),
                    hex(start),
                    hex(function_end),
                    next.map(|next| format!(", next function {}", hex(next)))
                        .unwrap_or_default()
                );
                if !force {
                    return Err(refuse(
                        "next_function",
                        format!("{message}; pass force to allow it"),
                    ));
                }
                forced.push(message);
            }
        }
        // Branches from elsewhere into the middle of the range.
        let mut entered = Vec::new();
        for (source, target) in &context.edges {
            let inside_source = *source >= address && *source < end;
            if !inside_source && *target > address && *target < end {
                entered.push(format!("{} -> {}", hex(*source), hex(*target)));
            }
        }
        entered.sort();
        entered.dedup();
        if !entered.is_empty() {
            let message = format!(
                "other code branches into the overwritten range: {}",
                entered
                    .iter()
                    .take(8)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if !force {
                return Err(refuse(
                    "branch_target",
                    format!("{message}; pass force to allow it"),
                ));
            }
            forced.push(message);
        }
        Ok(Op {
            id,
            kind: OpKind::Assemble,
            address,
            bytes: code,
            source: Some(text.trim().to_owned()),
            instructions: assembled.iter().map(asm::Assembled::json).collect(),
            replaced: Some(count as u64),
            padding: Some(padding),
            function: context.function.map(|(start, _)| start),
            forced,
            notes,
        })
    }
}

/// Bytes of the mapping holding `address` from it to the mapping's end.
fn located_remaining(layout: &Layout, address: u64) -> u64 {
    layout
        .mappings
        .iter()
        .find(|mapping| address >= mapping.address && address < mapping.address + mapping.size)
        .map_or(0, |mapping| mapping.address + mapping.size - address)
}

/// Apply an edit to a binary's sets. One call is one new version (or
/// nothing, with the reason).
pub fn edit(session: &Session<'_>, request: &EditRequest) -> Result<Value> {
    validate_name(&request.set)?;
    anyhow::ensure!(
        request.ops.len() <= MAX_REQUEST_OPS,
        "at most {MAX_REQUEST_OPS} operations per call"
    );
    if let Some(description) = &request.description {
        anyhow::ensure!(
            description.len() <= 1024,
            "a description is at most 1,024 bytes"
        );
    }
    let root = session.root;
    let binary_id = session.binary_id;
    let needs_code = request
        .ops
        .iter()
        .any(|op| !matches!(op, OpRequest::Remove { .. }));
    let input = match read_input(root, binary_id, false)? {
        Ok(input) => input,
        Err(reply) => return Ok(reply),
    };
    let mut index = None;
    let mut image = None;
    if needs_code {
        index = match session.functions(0, 1)? {
            Ok(index) => Some(index),
            Err(reply) => return Ok(reply),
        };
        image = Some(match session.image()? {
            Ok((_, image)) => image.clone(),
            Err(message) => return Ok(unsupported(binary_id, message)),
        });
    }
    for _attempt in 0..MAX_ATTEMPTS {
        let (stored, revision) = load(root, binary_id, &request.set)?;
        let current_version = stored.as_ref().map_or(0, |stored| stored.set.version);
        if let Some(expected) = request.expected_version
            && expected != current_version
        {
            return Ok(json!({
                "status": "conflict",
                "binary_id": binary_id,
                "set": request.set,
                "version": current_version,
                "expected_version": expected,
                "message": "the set is not at expected_version; read it with patches and retry",
            }));
        }
        if request.drop {
            let Some(stored) = stored else {
                return Ok(
                    json!({"status": "unchanged", "binary_id": binary_id, "set": request.set,
                    "message": "no such patch set"}),
                );
            };
            let applied = annotations::apply(
                root,
                binary_id,
                &[Edit::remove(KIND, request.set.clone())],
                &WriteOptions {
                    by: request.by,
                    author: request.author.as_deref(),
                    expected_revision: Some(revision),
                },
            )?;
            match applied {
                Applied::Conflict { .. } => continue,
                Applied::Rejected { errors, .. } => bail!("{}", errors[0].message),
                _ => {}
            }
            return Ok(json!({
                "status": "applied",
                "binary_id": binary_id,
                "set": request.set,
                "dropped": stored.set.summary(),
                "message": "the patch set is removed; its earlier versions stay in the annotation history",
            }));
        }
        let mut set = match stored {
            Some(stored) => stored.set,
            None => PatchSet::new(&request.set, input.arch),
        };
        if !set.architecture.is_empty() && set.architecture != input.arch.name() {
            bail!(
                "patch set {:?} is for {}, this binary is {}",
                set.name,
                set.architecture,
                input.arch.name()
            );
        }
        let annotated = if needs_code {
            annotations::load(root, binary_id).ok()
        } else {
            None
        };
        let resolving = image.clone().map(|image| Resolving {
            input: &input,
            image,
            index: index.clone(),
            annotated,
        });
        let mut errors = Vec::new();
        let mut added = Vec::new();
        let mut removed = Vec::new();
        let mut next_id = set.next_id;
        let mut ops = set.ops.clone();
        for (position, request_op) in request.ops.iter().enumerate() {
            match request_op {
                OpRequest::Remove { id } => match ops.iter().position(|op| op.id == *id) {
                    Some(at) => removed.push(ops.remove(at)),
                    None => errors.push(json!({"index": position, "reason": "not_found",
                        "message": format!("no operation {id} in set {:?}", set.name)})),
                },
                other => {
                    let resolving = resolving.as_ref().expect("code context for new operations");
                    match resolving.resolve(next_id, other) {
                        Ok(op) => {
                            if let Some(existing) = ops
                                .iter()
                                .find(|old| old.address < op.end() && op.address < old.end())
                            {
                                errors.push(json!({"index": position, "reason": "overlap",
                                    "message": format!("{}..{} overlaps operation {} ({}..{}); remove it first",
                                        hex(op.address), hex(op.end()), existing.id,
                                        hex(existing.address), hex(existing.end()))}));
                                continue;
                            }
                            // Two addresses can name one file byte (segments
                            // that overlap in the file): compare file ranges too.
                            let in_file = |op: &Op| {
                                input
                                    .layout
                                    .locate(op.address, op.bytes.len() as u64)
                                    .ok()
                                    .map(|located| {
                                        let start = located.file_offset;
                                        (start, start.saturating_add(op.bytes.len() as u64))
                                    })
                            };
                            if let Some((start, end)) = in_file(&op)
                                && let Some(existing) = ops.iter().find(|old| {
                                    in_file(old).is_some_and(|(old_start, old_end)| {
                                        old_start < end && start < old_end
                                    })
                                })
                            {
                                errors.push(json!({"index": position, "reason": "overlap",
                                    "message": format!("{}..{} is at file offset {start:#x}, which operation {} ({}..{}) also writes: the image maps one file range at two addresses; remove it first",
                                        hex(op.address), hex(op.end()), existing.id,
                                        hex(existing.address), hex(existing.end()))}));
                                continue;
                            }
                            next_id += 1;
                            added.push(op.clone());
                            ops.push(op);
                        }
                        Err(refusal) => errors
                            .push(json!({"index": position, "reason": refusal.reason,
                            "message": refusal.message})),
                    }
                }
            }
        }
        if !errors.is_empty() {
            return Ok(json!({
                "status": "rejected",
                "binary_id": binary_id,
                "set": request.set,
                "version": set.version,
                "errors": errors,
                "message": "nothing was saved: every operation of a call applies, or none",
            }));
        }
        if ops.len() > MAX_OPS {
            return Ok(
                json!({"status": "rejected", "binary_id": binary_id, "set": request.set,
                "errors": [{"reason": "too_large", "message": format!("a set holds at most {MAX_OPS} operations")}]}),
            );
        }
        let description_changed =
            request.description.is_some() && request.description != set.description;
        if added.is_empty() && removed.is_empty() && !description_changed && set.version > 0 {
            return Ok(
                json!({"status": "unchanged", "binary_id": binary_id, "set": set.summary()}),
            );
        }
        ops.sort_by_key(|op| op.address);
        set.ops = ops;
        set.next_id = next_id;
        set.version += 1;
        if request.description.is_some() {
            set.description = request.description.clone();
        }
        let value = set.value();
        let size = serde_json::to_vec(&value)?.len();
        if size > annotations::MAX_VALUE_BYTES {
            return Ok(
                json!({"status": "rejected", "binary_id": binary_id, "set": request.set,
                "errors": [{"reason": "too_large", "message": format!(
                    "the set would take {size} bytes of JSON, above {}: split it into several sets",
                    annotations::MAX_VALUE_BYTES)}]}),
            );
        }
        let applied = annotations::apply(
            root,
            binary_id,
            &[Edit::set(KIND, set.name.clone(), value)],
            &WriteOptions {
                by: request.by,
                author: request.author.as_deref(),
                expected_revision: Some(revision),
            },
        )?;
        let revision = match applied {
            Applied::Conflict { .. } => continue,
            Applied::Rejected { errors, .. } => {
                bail!(
                    "the annotation layer refused the set: {}",
                    errors[0].message
                )
            }
            Applied::Applied { revision, .. } | Applied::Unchanged { revision, .. } => revision,
        };
        return Ok(json!({
            "status": "applied",
            "binary_id": binary_id,
            "set": set.summary(),
            "annotation_revision": revision,
            "added": added.iter().map(|op| {
                let mut row = op.json();
                row["original"] = json!(asm::hex_bytes(
                    &resolving.as_ref().map(|r| r.original(op.address, op.bytes.len() as u64)).unwrap_or_default()));
                if let Ok(located) = input.layout.locate(op.address, op.bytes.len() as u64) {
                    row["file_offset"] = json!(hex(located.file_offset));
                    row["region"] = json!(located.mapping);
                }
                row
            }).collect::<Vec<_>>(),
            "removed": removed.iter().map(|op| op.id).collect::<Vec<_>>(),
            "observed_vs_proposed": "original bytes are the stored input's (observed); bytes are the patch (proposed by the caller); nothing is written to any file until patch_write",
            "next": "patch_preview shows the disassembly and pseudocode before and after; patch_write writes a patched copy",
        }));
    }
    Ok(json!({
        "status": "conflict",
        "binary_id": binary_id,
        "set": request.set,
        "message": "other writers changed this binary's annotations repeatedly; retry",
    }))
}

/// List the sets, or one set's operations (paged).
pub fn list(
    session: &Session<'_>,
    set: Option<&str>,
    offset: usize,
    limit: usize,
    full: bool,
) -> Result<Value> {
    let root = session.root;
    let binary_id = session.binary_id;
    let limit = limit.clamp(1, 256);
    match set {
        None => {
            let (sets, revision) = load_all(root, binary_id)?;
            let total = sets.len();
            let rows: Vec<Value> = sets
                .iter()
                .skip(offset)
                .take(limit)
                .map(|(name, stored)| match stored {
                    Ok(stored) => {
                        let mut row = stored.set.summary();
                        if let Some(entry) = &stored.entry {
                            row["by"] = json!(entry.by.as_str());
                            row["author"] = json!(entry.author);
                            row["time_ms"] = json!(entry.time_ms);
                        }
                        row
                    }
                    Err(error) => {
                        json!({"name": name, "status": "failed", "message": format!("{error:#}")})
                    }
                })
                .collect();
            let next = offset + rows.len();
            Ok(json!({
                "status": if sets.iter().any(|(_, stored)| stored.is_err()) { "partial" } else { "complete" },
                "binary_id": binary_id,
                "annotation_revision": revision,
                "total": total,
                "sets": rows,
                "offset": offset,
                "next_offset": (next < total).then_some(next),
            }))
        }
        Some(name) => {
            let (stored, revision) = load(root, binary_id, name)?;
            let Some(stored) = stored else {
                return Ok(
                    json!({"status": "not_found", "binary_id": binary_id, "set": name,
                    "message": "no such patch set; patches without set lists the sets"}),
                );
            };
            let total = stored.set.ops.len();
            let input = read_input(root, binary_id, false)?.ok();
            let rows: Vec<Value> = stored
                .set
                .ops
                .iter()
                .skip(offset)
                .take(limit)
                .map(|op| {
                    let mut row = op.json();
                    if !full {
                        if let Some(object) = row.as_object_mut() {
                            object.remove("instructions");
                        }
                    }
                    if let Some(input) = &input
                        && let Ok(located) = input.layout.locate(op.address, op.bytes.len() as u64)
                    {
                        let start = located.file_offset as usize;
                        row["original"] =
                            json!(asm::hex_bytes(&input.bytes[start..start + op.bytes.len()]));
                        row["file_offset"] = json!(hex(located.file_offset));
                    }
                    row
                })
                .collect();
            let next = offset + rows.len();
            Ok(json!({
                "status": "complete",
                "binary_id": binary_id,
                "annotation_revision": revision,
                "set": stored.set.summary(),
                "ops": rows,
                "offset": offset,
                "next_offset": (next < total).then_some(next),
                "history": format!("earlier versions: annotations with kind {KIND} key {name} and history"),
            }))
        }
    }
}

/// The patched bytes of `input` under `set` and the changes made.
pub struct Applied2 {
    pub bytes: Vec<u8>,
    /// (op id, address, file offset, original, new).
    pub changes: Vec<PatchChange>,
}

pub(crate) type PatchChange = (u64, u64, u64, Vec<u8>, Vec<u8>);

/// Apply a set to the input bytes. Each operation is located again (the
/// layout of the input is the same one it was checked against).
pub fn apply_set(input: &Input, set: &PatchSet) -> std::result::Result<Applied2, (u64, String)> {
    let changes = validated_changes(input, set)?;
    let mut bytes = input.bytes.as_ref().clone();
    for (_, _, file_offset, _, new) in &changes {
        let start = *file_offset as usize;
        bytes[start..start + new.len()].copy_from_slice(new);
    }
    Ok(Applied2 { bytes, changes })
}

pub(crate) fn validated_changes(
    input: &Input,
    set: &PatchSet,
) -> std::result::Result<Vec<PatchChange>, (u64, String)> {
    let mut changes = Vec::new();
    // File ranges written so far. Two addresses can name one file byte (an
    // image whose segments overlap in the file): operations that do not
    // overlap by address must not overlap in the file either.
    let mut written: Vec<(usize, usize, u64)> = Vec::new();
    for op in &set.ops {
        let located = input
            .layout
            .locate(op.address, op.bytes.len() as u64)
            .map_err(|(_, message)| (op.id, message))?;
        let start = located.file_offset as usize;
        let end = start
            .checked_add(op.bytes.len())
            .filter(|end| *end <= input.bytes.len())
            .ok_or_else(|| (op.id, "the operation is outside the file".to_owned()))?;
        if let Some((_, _, other)) = written
            .iter()
            .find(|(other_start, other_end, _)| start < *other_end && *other_start < end)
        {
            return Err((
                op.id,
                format!(
                    "the bytes at file offset {start:#x} are also written by operation {other}: the image maps one file range at two addresses"
                ),
            ));
        }
        written.push((start, end, op.id));
        // The original is the input's byte, never one already patched.
        let original = input.bytes[start..end].to_vec();
        changes.push((
            op.id,
            op.address,
            located.file_offset,
            original,
            op.bytes.clone(),
        ));
    }
    Ok(changes)
}
