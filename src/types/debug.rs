//! Load debug info for a binary from a file the caller names: DWARF from
//! the ELF itself or from a separate debug file, PDB for a PE. Nothing is
//! fetched. The file's identity (build ID, PDB GUID and age) must match the
//! binary's, unless the caller forces it. The import is one annotation
//! revision of source `debug_info`.

use std::{
    collections::HashMap,
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result};
use object::{Object, ObjectSection};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    c::{self, Resolver},
    dwarf, layout,
    model::{Abi, DebugIdentity, DebugInfo, DebugLimits, DefKind, Location, Ty, TypeDef},
    pdb,
    store::{self},
    tools::{self, Target},
};
use crate::{
    annotations::{self, Applied, Edit, address_key, load, tools::Writer},
    onecall::Session,
};

/// Bytes of a debug file read.
pub const MAX_DEBUG_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Bytes of a PDB hashed or pinned for an import (issue #38). Its streams
/// are read in the ranges the parser asks for, within their own budgets, so
/// the bound is on hashing and copying, not on memory.
pub const MAX_PDB_FILE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Bytes of one decompressed DWARF section.
const MAX_SECTION_BYTES: u64 = 1024 * 1024 * 1024;
/// Decompressed bytes of all DWARF sections of one file together (TP-M1,
/// P1-L3). The decompressor reserves (and for zstd zero-fills) the claimed
/// size before decoding, so nine sections at the per-section limit kept
/// about 9 GiB resident.
const MAX_DWARF_TOTAL_BYTES: u64 = 1024 * 1024 * 1024;
/// Claimed expansion of one compressed section over its stored bytes.
/// Compiler DWARF compresses about 3-10:1; runs of zeros reach 1,000:1
/// (zlib) or 4,000:1 (zstd), which is what an amplification needs.
const MAX_COMPRESSION_RATIO: u64 = 64;
/// Sections this small are read whatever their ratio.
const SMALL_SECTION_BYTES: u64 = 1024 * 1024;

/// Whether to decompress a section of `stored` bytes that claims
/// `claimed` bytes uncompressed, charging `total`. A refusal is recorded in
/// `problems`, and the section is then not read (the import is partial).
fn admit_section(
    name: &str,
    compressed: bool,
    stored: u64,
    claimed: u64,
    total: &mut u64,
    problems: &mut Vec<String>,
) -> bool {
    if claimed > MAX_SECTION_BYTES {
        problems.push(format!(
            "{name} claims {claimed} bytes uncompressed; at most {MAX_SECTION_BYTES} are read"
        ));
        return false;
    }
    if compressed
        && claimed > SMALL_SECTION_BYTES
        && claimed > stored.saturating_mul(MAX_COMPRESSION_RATIO)
    {
        problems.push(format!(
            "{name} claims {claimed} bytes from {stored} compressed, more than \
             {MAX_COMPRESSION_RATIO}:1; not read"
        ));
        return false;
    }
    // Stored sections are bounded by the file's own size limit; only
    // decompressed bytes are charged.
    if compressed {
        if total.saturating_add(claimed) > MAX_DWARF_TOTAL_BYTES {
            problems.push(format!(
                "{name} not read: the compressed DWARF sections expand to more than \
                 {MAX_DWARF_TOTAL_BYTES} bytes together"
            ));
            return false;
        }
        *total += claimed;
    }
    true
}
/// Bytes of edits one import writes across chunked revisions (within
/// `annotations::MAX_SET_BYTES` = 256 MiB).
const MAX_IMPORT_BYTES: usize = 200 * 1024 * 1024;
/// Maximum serialized edit bytes written in a single annotation revision
/// (strictly below `annotations::MAX_REVISION_BYTES` = 64 MiB).
const MAX_CHUNK_BYTES: usize = 48 * 1024 * 1024;
/// Value bytes of one entry before it is slimmed.
const SLIM_VALUE_BYTES: usize = annotations::MAX_VALUE_BYTES - 1024;
/// Problems shown in a reply.
const MAX_SHOWN_PROBLEMS: usize = 32;

/// What a `load_debug_info` call asks.
#[derive(Debug, Clone, Default)]
pub struct Load {
    /// The debug file; None reads DWARF from the binary itself.
    pub path: Option<PathBuf>,
    /// Import even when the identity does not match or cannot be checked.
    pub force: bool,
    /// Replace entries a user or an agent declared (otherwise they are
    /// kept and listed as skipped).
    pub replace: bool,
    /// Read and report; store nothing.
    pub dry_run: bool,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A GUID as Windows prints it, from its stored bytes.
fn guid_text(guid: &[u8; 16]) -> String {
    format!(
        "{:08X}-{:04X}-{:04X}-{}-{}",
        u32::from_le_bytes([guid[0], guid[1], guid[2], guid[3]]),
        u16::from_le_bytes([guid[4], guid[5]]),
        u16::from_le_bytes([guid[6], guid[7]]),
        hex(&guid[8..10]).to_uppercase(),
        hex(&guid[10..16]).to_uppercase()
    )
}

fn identity_json(identity: &DebugIdentity) -> Value {
    let mut value = json!({});
    if let Some(build_id) = &identity.build_id {
        value["build_id"] = json!(hex(build_id));
    }
    if let Some(guid) = &identity.pdb_guid {
        value["pdb_guid"] = json!(guid_text(guid));
    }
    if let Some(age) = identity.pdb_age {
        value["pdb_age"] = json!(age);
    }
    value
}

/// A file read in the ranges a parser asks for (each range read once and
/// kept), within [`MAX_DEBUG_FILE_BYTES`].
type CachedFile = object::read::ReadCache<fs::File>;

fn open_cached(path: &Path) -> Result<CachedFile> {
    let mut file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    file.seek(SeekFrom::Start(0))?;
    let length = file.metadata()?.len();
    anyhow::ensure!(
        length <= MAX_DEBUG_FILE_BYTES,
        "{} is {length} bytes; debug files of at most {MAX_DEBUG_FILE_BYTES} bytes are read",
        path.display()
    );
    Ok(object::read::ReadCache::new(file))
}

/// The size bound of a debug file by its signature, and the files it
/// bounds (for a refusal): [`MAX_PDB_FILE_BYTES`] for a PDB,
/// [`MAX_DEBUG_FILE_BYTES`] for any other debug file.
fn size_limit(file: &mut fs::File) -> Result<(u64, &'static str)> {
    file.seek(SeekFrom::Start(0))?;
    let mut signature = Vec::new();
    (&mut *file).take(16).read_to_end(&mut signature)?;
    file.seek(SeekFrom::Start(0))?;
    Ok(if signature.starts_with(b"Microsoft C/C++ ") {
        (MAX_PDB_FILE_BYTES, "PDBs")
    } else {
        (MAX_DEBUG_FILE_BYTES, "debug files")
    })
}

/// The size bound of an admitted debug file, chosen before it is copied or
/// hashed. A file above it is refused with its size, named as `shown`: the
/// path the caller admitted, not the pinned handle it reads (`/dev/fd/N`,
/// `/proc/self/fd/N` or a staging copy), which means nothing to a client.
pub fn debug_file_limit(file: &mut fs::File, shown: &Path) -> Result<u64> {
    let length = file.metadata()?.len();
    let (max, files) = size_limit(file)?;
    anyhow::ensure!(
        length <= max,
        "{} is {length} bytes; {files} of at most {max} bytes are read",
        shown.display()
    );
    Ok(max)
}

/// The SHA-256 of a file (hexadecimal), its size and its first 16 bytes,
/// read in pieces. `path` names the file in a refusal.
fn digest_file(file: &mut fs::File, path: &Path) -> Result<(String, u64, Vec<u8>)> {
    file.seek(SeekFrom::Start(0))?;
    let length = file.metadata()?.len();
    let max = debug_file_limit(file, path)?;
    file.seek(SeekFrom::Start(0))?;
    let mut reader = file.take(max + 1);
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    let mut head = Vec::new();
    let mut size = 0u64;
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        if head.len() < 16 {
            let take = (16 - head.len()).min(read);
            head.extend_from_slice(&buffer[..take]);
        }
        hasher.update(&buffer[..read]);
        size += read as u64;
    }
    anyhow::ensure!(size == length, "{} changed while hashing", path.display());
    Ok((hex(&hasher.finalize()), size, head))
}

/// The binary's identity: its build ID or CodeView record.
fn binary_identity(data: &CachedFile) -> (DebugIdentity, Option<String>) {
    let mut identity = DebugIdentity::default();
    let mut pdb_path = None;
    if let Ok(file) = object::File::parse(data) {
        if let Ok(Some(build_id)) = file.build_id() {
            identity.build_id = Some(build_id.to_vec());
        }
        if let Ok(Some(info)) = file.pdb_info() {
            identity.pdb_guid = Some(info.guid());
            identity.pdb_age = Some(info.age());
            pdb_path = Some(String::from_utf8_lossy(info.path()).into_owned());
        }
    }
    (identity, pdb_path)
}

/// DWARF sections of an ELF, decompressed within bounds.
struct ElfDwarf<'a> {
    sections: HashMap<&'static str, std::borrow::Cow<'a, [u8]>>,
    little_endian: bool,
    arch: dwarf::Arch,
    build_id: Option<Vec<u8>>,
    problems: Vec<String>,
}

const DWARF_SECTIONS: [&str; 11] = [
    ".debug_info",
    ".debug_abbrev",
    ".debug_str",
    ".debug_line_str",
    ".debug_str_offsets",
    ".debug_addr",
    ".debug_ranges",
    ".debug_rnglists",
    ".debug_types",
    ".debug_line",
    ".debug_loc",
];

fn elf_dwarf(data: &CachedFile) -> Result<ElfDwarf<'_>> {
    let file = object::File::parse(data).context("the debug file is not an object file")?;
    let arch = match file.architecture() {
        object::Architecture::X86_64 => dwarf::Arch::X86_64,
        object::Architecture::I386 => dwarf::Arch::X86,
        object::Architecture::Aarch64 => dwarf::Arch::Aarch64,
        object::Architecture::Arm => dwarf::Arch::Arm,
        object::Architecture::PowerPc64 => dwarf::Arch::PowerPc64,
        object::Architecture::PowerPc => dwarf::Arch::PowerPc32,
        _ => dwarf::Arch::Other,
    };
    let mut out = ElfDwarf {
        sections: HashMap::new(),
        little_endian: file.is_little_endian(),
        arch,
        build_id: file.build_id().ok().flatten().map(<[u8]>::to_vec),
        problems: Vec::new(),
    };
    let mut total = 0;
    for name in DWARF_SECTIONS {
        let Some(section) = file.section_by_name(name) else {
            continue;
        };
        match section.compressed_data() {
            Ok(compressed) => {
                if !admit_section(
                    name,
                    compressed.format != object::CompressionFormat::None,
                    compressed.data.len() as u64,
                    compressed.uncompressed_size,
                    &mut total,
                    &mut out.problems,
                ) {
                    continue;
                }
                // The decompressor reserves the declared size up front. A
                // size the stored bytes cannot expand to is refused before
                // that: a 700-byte file must not ask for a gigabyte.
                if compressed.format != object::CompressionFormat::None
                    && compressed.uncompressed_size > max_expansion(compressed.data.len())
                {
                    out.problems.push(format!(
                        "{name} claims {} bytes uncompressed, more than its {} stored bytes can \
                         hold",
                        compressed.uncompressed_size,
                        compressed.data.len()
                    ));
                    continue;
                }
                match compressed.decompress() {
                    Ok(data) => {
                        out.sections.insert(name, data);
                    }
                    Err(error) => out.problems.push(format!("{name}: {error}")),
                }
            }
            Err(error) => out.problems.push(format!("{name}: {error}")),
        }
    }
    Ok(out)
}

/// The most bytes `stored` compressed bytes can expand to. Deflate reaches
/// at most 1032:1. Zstandard's densest block is a 3-byte RLE block of
/// 128 KiB, about 43,700:1; 65,536:1 bounds both, with a constant for the
/// frame overhead of tiny sections.
fn max_expansion(stored: usize) -> u64 {
    (stored as u64)
        .saturating_mul(65_536)
        .saturating_add(65_536)
}

/// The import of one debug file, ready to write.
struct Import {
    edits: Vec<Edit>,
    edit_sizes: Vec<usize>,
    bytes: usize,
    counts: HashMap<&'static str, usize>,
    skipped_declared: usize,
    /// Entries of a matched debug file a forced import left in place (T2).
    skipped_matched: usize,
    slimmed: usize,
    dropped: Vec<String>,
    dropped_count: usize,
    truncated: bool,
}

impl Import {
    fn push(&mut self, kind: &'static str, key: String, value: Value) -> bool {
        let mut value = value;
        let mut size = annotations::json_size(&value).unwrap_or(usize::MAX);
        if size > SLIM_VALUE_BYTES {
            // Drop the readable parts first: the C text and listed locals.
            if let Some(object) = value.as_object_mut() {
                object.remove("decl");
                object.remove("locals");
            }
            size = annotations::json_size(&value).unwrap_or(usize::MAX);
            self.slimmed += 1;
        }
        if size > SLIM_VALUE_BYTES {
            self.dropped_count += 1;
            if self.dropped.len() < MAX_SHOWN_PROBLEMS {
                self.dropped.push(format!(
                    "{} {key}: the entry would be {size} bytes, above the {} byte bound",
                    kind.trim_start_matches("type."),
                    annotations::MAX_VALUE_BYTES
                ));
            }
            return true;
        }
        if self.bytes + size + key.len() > MAX_IMPORT_BYTES {
            self.truncated = true;
            return false;
        }
        let entry_bytes = size + key.len() + 64;
        self.bytes += entry_bytes;
        *self.counts.entry(kind).or_default() += 1;
        self.edit_sizes.push(entry_bytes);
        self.edits.push(Edit::set(kind, key, store::pack(value)));
        true
    }
}

/// Definitions of the debug file, for sizes.
struct DebugResolver<'a> {
    defs: HashMap<(DefKind, &'a str), &'a TypeDef>,
}

impl Resolver for DebugResolver<'_> {
    fn lookup(&self, kind: DefKind, name: &str) -> Option<TypeDef> {
        self.defs.get(&(kind, name)).map(|def| (*def).clone())
    }

    fn layout_of(&self, kind: DefKind, name: &str) -> Option<(Option<u64>, Option<u32>, bool)> {
        self.defs
            .get(&(kind, name))
            .map(|def| (def.size, def.align, def.declaration_only))
    }
}

fn location_json(location: &Location) -> Value {
    match location {
        Location::Register { name } => json!({"register": name}),
        Location::Frame { base, offset } => json!({"base": base, "offset": offset}),
        Location::Static { address } => json!({"static": format!("0x{address:x}")}),
        Location::Complex { what } => json!({"complex": what}),
        Location::None => json!(null),
    }
}

/// A frame location as an offset from the stack pointer at entry, when
/// the base allows it: the canonical frame address always; the frame
/// pointer under the standard prologue (`push rbp; mov rbp, rsp`).
pub(crate) fn entry_slot(abi: &Abi, location: &Location) -> Option<(i64, &'static str)> {
    let Location::Frame { base, offset } = location else {
        return None;
    };
    match (abi.name, base.as_str()) {
        ("sysv-x86_64" | "win64", "cfa") => Some((offset.checked_add(8)?, "cfa")),
        ("sysv-x86_64", "rbp") => Some((offset.checked_sub(8)?, "rbp")),
        ("sysv-i386" | "win32-x86", "cfa") => Some((offset.checked_add(4)?, "cfa")),
        ("sysv-i386", "ebp") => Some((offset.checked_sub(4)?, "ebp")),
        ("aapcs64" | "apple-arm64" | "aapcs32", "cfa") => Some((*offset, "cfa")),
        ("cell-ppu-ilp32" | "ppc64-be" | "ppc64-le" | "ppc32-be", "cfa") => Some((*offset, "cfa")),
        ("cell-ppu-ilp32" | "ppc64-be" | "ppc64-le" | "ppc32-be", "r1") => Some((*offset, "sp")),
        _ => None,
    }
}

/// The import of `info`. The functions, public functions and globals are
/// taken out of `info` and each is dropped once its entry is built, so the
/// model and the import are not both held whole.
fn convert(
    info: &mut DebugInfo,
    abi: &Abi,
    debug_file: &str,
    set: &annotations::AnnotationSet,
    replace: bool,
    forced: bool,
) -> Import {
    let functions = std::mem::take(&mut info.functions);
    let public_functions = std::mem::take(&mut info.public_functions);
    let globals = std::mem::take(&mut info.globals);
    let info = &*info;
    let resolver = DebugResolver {
        defs: info
            .types
            .iter()
            .map(|def| ((def.kind, def.name.as_str()), def))
            .collect(),
    };
    let cap = functions.len()
        + public_functions.len()
        + globals.len()
        + info.types.len()
        + info.compile_units.len()
        + 3;
    let mut import = Import {
        // Every item is at most one edit; the caller adds three.
        edits: Vec::with_capacity(cap),
        edit_sizes: Vec::with_capacity(cap),
        bytes: 0,
        counts: HashMap::new(),
        skipped_declared: 0,
        skipped_matched: 0,
        slimmed: 0,
        dropped: Vec::new(),
        dropped_count: 0,
        truncated: false,
    };
    // Declared and imported entries are kept unless the caller replaces
    // them. A forced import (a file that did not match the binary) also
    // keeps the entries of a debug file that was not forced (T2).
    let keep = |kind: &str, key: &str| -> Keep {
        let Some(entry) = set.get(kind, key) else {
            return Keep::Write;
        };
        let value = &entry.value;
        if replace {
            Keep::Write
        } else if value["source"] != store::DEBUG_INFO {
            Keep::Declared
        } else if forced && value["forced"] != true && value["debug_file"] != debug_file {
            Keep::Matched
        } else {
            Keep::Write
        }
    };
    // Every entry of a forced import says so, and its layouts are not
    // observed in a file of this binary.
    let mark = |value: &mut Value| {
        if forced {
            value["forced"] = json!(true);
            if value.get("layout").is_some() {
                value["layout"] = json!("forced");
            }
        }
    };
    let skip = |import: &mut Import, kept: Keep| match kept {
        Keep::Declared => import.skipped_declared += 1,
        Keep::Matched => import.skipped_matched += 1,
        Keep::Write => {}
    };
    // Types and compile-unit object clusters FIRST so every struct/class/union/
    // enum/typedef and source-file cluster is guaranteed to persist even on
    // massive C++ binaries with 75k+ functions.
    for def in &info.types {
        if import.truncated {
            break;
        }
        let kind = store::def_kind_name(def.kind);
        let kept = keep(kind, &def.name);
        if kept != Keep::Write {
            skip(&mut import, kept);
            continue;
        }
        let mut value =
            store::def_to_json(def, store::DEBUG_INFO, abi, &resolver, Some(debug_file));
        mark(&mut value);
        if !import.push(kind, def.name.clone(), value) {
            break;
        }
    }
    for (cu_idx, cu) in info.compile_units.iter().enumerate() {
        if import.truncated {
            break;
        }
        let key = if cu.name.is_empty() {
            format!("cu_{cu_idx}")
        } else if cu.name.len() > annotations::MAX_KEY_BYTES {
            let mut end = annotations::MAX_KEY_BYTES;
            while end > 0 && !cu.name.is_char_boundary(end) {
                end -= 1;
            }
            cu.name[..end].to_owned()
        } else {
            cu.name.clone()
        };
        let kept = keep(store::COMPILE_UNIT, &key);
        if kept != Keep::Write {
            skip(&mut import, kept);
            continue;
        }
        let mut value = json!({
            "source": store::DEBUG_INFO,
            "name": cu.name,
            "function_count": cu.functions.len(),
            "type_count": cu.types.len(),
            "source_files": cu.source_files,
            "functions": cu.functions.iter().map(|a| format!("0x{a:x}")).collect::<Vec<_>>(),
            "debug_file": debug_file,
        });
        if let Some(dir) = &cu.comp_dir {
            value["comp_dir"] = json!(dir);
        }
        if let Some(prod) = &cu.producer {
            value["producer"] = json!(prod);
        }
        if let Some(lo) = cu.low_pc {
            value["low_pc"] = json!(format!("0x{lo:x}"));
        }
        if let Some(hi) = cu.high_pc {
            value["high_pc"] = json!(format!("0x{hi:x}"));
        }
        mark(&mut value);
        if !import.push(store::COMPILE_UNIT, key, value) {
            break;
        }
    }
    for function in functions {
        if import.truncated {
            break;
        }
        let key = address_key(function.low);
        let kept = keep(store::SIGNATURE, &key);
        if kept != Keep::Write {
            skip(&mut import, kept);
            continue;
        }
        // A procedure record without a type (CodeView `T_NOTYPE`, common
        // in stripped PDBs) and without variables states only the name: it
        // is stored as a name, not as an unknown-returning prototype.
        let untyped = matches!(function.signature.ret, Some(Ty::Unknown { .. }))
            && function.signature.params.is_empty()
            && function.params.is_empty()
            && function.locals.is_empty();
        let mut value = if untyped {
            json!({
                "source": store::DEBUG_INFO,
                "name": function.name,
                "name_only": true,
            })
        } else {
            store::signature_to_json(Some(&function.name), &function.signature, store::DEBUG_INFO)
        };
        value["debug_file"] = json!(debug_file);
        mark(&mut value);
        if let Some(linkage) = &function.linkage_name {
            value["linkage_name"] = json!(linkage);
        }
        if let Some(high) = function.high {
            value["end"] = json!(format!("0x{high:x}"));
        }
        if let Some(src) = &function.source_file {
            value["source_file"] = json!(src);
        }
        if let Some(line) = function.decl_line {
            value["decl_line"] = json!(line);
        }
        if let Some(cu) = &function.compile_unit {
            value["compile_unit"] = json!(cu);
        }
        if let Some(params) = value["params"].as_array_mut() {
            for (row, param) in params.iter_mut().zip(&function.params) {
                let location = location_json(&param.location);
                if !location.is_null() {
                    row["location"] = location;
                }
            }
        }
        let mut slots = Vec::new();
        let mut assumed = false;
        for variable in function.params.iter().chain(&function.locals) {
            if let Some((offset, base)) = entry_slot(abi, &variable.location)
                && !variable.name.is_empty()
            {
                assumed |= base != "cfa";
                slots.push(json!({
                    "offset": offset,
                    "base": base,
                    "name": variable.name,
                    "type": store::ty_to_json(&variable.ty),
                }));
            }
        }
        if !slots.is_empty() {
            value["slots"] = json!(slots);
            if assumed {
                value["slots_assume"] = json!(
                    "frame-pointer locations were converted assuming the standard prologue (push of the frame pointer, then a move of the stack pointer into it)"
                );
            }
        }
        // Locals at a frame slot are in `slots`; the rest (registers,
        // location lists) are counted only, to keep large imports small.
        if !function.locals.is_empty() {
            value["locals_count"] = json!(function.locals.len());
        }
        if !import.push(store::SIGNATURE, key, value) {
            break;
        }
    }
    // Functions with only a public symbol: the name, and the prototype a
    // decorated C++ name states. A C name states none, so its entry is
    // marked `name_only`: it names the function and its call sites, and
    // is never read as a prototype without parameters.
    for function in public_functions {
        if import.truncated {
            break;
        }
        let key = address_key(function.address);
        let kept = keep(store::SIGNATURE, &key);
        if kept != Keep::Write {
            skip(&mut import, kept);
            continue;
        }
        let mut value = match &function.signature {
            Some(signature) => {
                let mut value =
                    store::signature_to_json(Some(&function.name), signature, store::DEBUG_INFO);
                value["prototype"] = json!(store::PROTOTYPE_DECORATED_NAME);
                value
            }
            None => json!({
                "source": store::DEBUG_INFO,
                "name": function.name,
                "name_only": true,
            }),
        };
        value["public"] = json!(true);
        value["debug_file"] = json!(debug_file);
        mark(&mut value);
        if let Some(linkage) = &function.linkage_name {
            value["linkage_name"] = json!(linkage);
        }
        if function.alias_count > 0 {
            value["aliases"] = json!(function.aliases);
            value["alias_count"] = json!(function.alias_count);
        }
        if !import.push(store::SIGNATURE, key, value) {
            break;
        }
    }
    for global in globals {
        if import.truncated {
            break;
        }
        let key = address_key(global.address);
        let kept = keep(store::GLOBAL, &key);
        if kept != Keep::Write {
            skip(&mut import, kept);
            continue;
        }
        let mut value = json!({
            "source": store::DEBUG_INFO,
            "name": global.name,
            "type": store::ty_to_json(&global.ty),
            "c": c::render(&global.ty, ""),
            "debug_file": debug_file,
        });
        if let Some((size, _)) = layout::size_align(&global.ty, abi, &resolver) {
            value["size"] = json!(size);
        }
        if let Some(linkage) = &global.linkage_name {
            value["linkage_name"] = json!(linkage);
        }
        mark(&mut value);
        if !import.push(store::GLOBAL, key, value) {
            break;
        }
    }
    import
}

/// The last component of a shown debug-file path: what the stored record
/// keeps of it. Both separators count, so a Windows path read elsewhere
/// is cut too.
fn stored_file_name(shown: &str) -> String {
    shown
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(shown)
        .to_owned()
}

/// What [`convert`] does with an entry the set already holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    Write,
    /// Declared or imported, and not replaced.
    Declared,
    /// From a debug file that matched; the import is forced.
    Matched,
}

/// Do two identities name the same build?
fn matches(binary: &DebugIdentity, file: &DebugIdentity, format: &str) -> Result<(), String> {
    if format == "pdb" {
        return match (binary.pdb_guid, file.pdb_guid) {
            (Some(a), Some(b)) if a == b => match (binary.pdb_age, file.pdb_age) {
                (Some(a), Some(b)) if a == b => Ok(()),
                (a, b) => Err(format!(
                    "the PDB GUID matches but the age differs (binary {a:?}, PDB {b:?})"
                )),
            },
            (None, _) => {
                Err("the PE has no CodeView (RSDS) record to match a PDB against".to_owned())
            }
            (_, None) => Err("the PDB has no GUID".to_owned()),
            _ => Err("the PDB GUID differs from the PE's CodeView record".to_owned()),
        };
    }
    match (&binary.build_id, &file.build_id) {
        (Some(a), Some(b)) if a == b => Ok(()),
        (Some(_), Some(_)) => Err("the build IDs differ".to_owned()),
        (None, _) => Err("the binary has no build ID to match against".to_owned()),
        (_, None) => Err("the debug file has no build ID".to_owned()),
    }
}

/// Read the debug file, check it against the binary and import it.
pub fn load_debug_info(session: &Session<'_>, request: &Load, writer: &Writer) -> Result<Value> {
    load_debug_info_with_display(session, request, writer, None)
}

/// Use a request-scoped pinned byte source while recording the admitted path
/// in replies and durable debug-file provenance.
pub fn load_debug_info_with_display(
    session: &Session<'_>,
    request: &Load,
    writer: &Writer,
    displayed_path: Option<&Path>,
) -> Result<Value> {
    let started = Instant::now();
    let target: Target = match tools::target(session)? {
        Ok(target) => target,
        Err(answer) => return Ok(answer),
    };
    // The files are read, checked and converted to the debug model in
    // this block; their bytes are freed before the import is converted
    // and written.
    let (info, file_identity, extra_problems, size, sha256, path_shown, own, binary) = {
        // ELF files are read in the ranges their headers and DWARF sections
        // occupy (a cache of file reads), not whole.
        let binary_file = open_cached(&target.path)?;
        let (binary, pdb_path) = binary_identity(&binary_file);
        let (debug_path, path_shown, own) = match &request.path {
            Some(path) => (
                path.as_path(),
                displayed_path.unwrap_or(path).display().to_string(),
                false,
            ),
            None => (
                target.path.as_path(),
                "(the binary itself)".to_owned(),
                true,
            ),
        };
        // A refusal names the file as the caller admitted it: a pinned
        // handle's path (`/dev/fd/N`, `/proc/self/fd/N`, a staging copy)
        // means nothing to a client.
        let named = match &request.path {
            Some(path) => displayed_path.unwrap_or(path.as_path()),
            None => target.path.as_path(),
        };
        let mut debug_source =
            fs::File::open(debug_path).with_context(|| format!("opening {}", named.display()))?;
        let mut signature = Vec::new();
        (&mut debug_source).take(16).read_to_end(&mut signature)?;
        let is_pdb = signature.starts_with(b"Microsoft C/C++ ");
        let pdb_identity = if is_pdb {
            if target.format != "pe" {
                return Ok(json!({
                    "status": "unsupported",
                    "binary_id": session.binary_id,
                    "message": format!("a PDB describes a PE image; this binary is {}", target.format),
                }));
            }
            let length = debug_source.metadata()?.len();
            anyhow::ensure!(
                length <= MAX_PDB_FILE_BYTES,
                "{} is {length} bytes; PDBs of at most {MAX_PDB_FILE_BYTES} bytes are read",
                named.display()
            );
            Some(match pdb::identity_file(&mut debug_source) {
                Ok(identity) => identity,
                Err(message) => {
                    return Ok(json!({
                        "status": if message.starts_with("unsupported") { "unsupported" } else { "failed" },
                        "binary_id": session.binary_id,
                        "path": path_shown,
                        "message": message,
                    }));
                }
            })
        } else {
            None
        };
        let (sha256, size, head) = digest_file(&mut debug_source, named)?;
        let limits = DebugLimits::default();
        let (info, file_identity, extra_problems) = if let Some(file_identity) = pdb_identity {
            if !request.force
                && let Err(reason) = matches(&binary, &file_identity, "pdb")
            {
                return Ok(refused(
                    session,
                    &path_shown,
                    &sha256,
                    &binary,
                    &file_identity,
                    &reason,
                    pdb_path,
                ));
            }
            let layout = object::File::parse(&binary_file).ok().map(|file| {
                let base = file.relative_address_base();
                pdb::PeLayout {
                    image_base: base,
                    sections: file
                        .sections()
                        .map(|section| {
                            (
                                section.address().saturating_sub(base) as u32,
                                section.size() as u32,
                            )
                        })
                        .collect(),
                }
            });
            let machine = match target.architecture.as_str() {
                "x86_64" => pdb::Machine::X64,
                "aarch64" => pdb::Machine::Arm64,
                "x86" | "i386" | "i686" => pdb::Machine::X86,
                _ => pdb::Machine::Other,
            };
            (
                pdb::read_file(&mut debug_source, layout.as_ref(), machine, &limits),
                file_identity,
                Vec::new(),
            )
        } else if head.starts_with(b"\x7fELF") {
            if target.format != "elf" {
                return Ok(json!({
                    "status": "unsupported",
                    "binary_id": session.binary_id,
                    "message": format!("an ELF debug file describes an ELF image; this binary is {}", target.format),
                }));
            }
            let separate;
            let file = if own {
                &binary_file
            } else {
                separate = open_cached(debug_path)?;
                &separate
            };
            let elf = match elf_dwarf(file) {
                Ok(elf) => elf,
                Err(error) => {
                    return Ok(json!({
                        "status": "failed",
                        "binary_id": session.binary_id,
                        "path": path_shown,
                        "message": format!("{error:#}"),
                    }));
                }
            };
            let file_identity = DebugIdentity {
                build_id: elf.build_id.clone(),
                ..Default::default()
            };
            if !own
                && !request.force
                && let Err(reason) = matches(&binary, &file_identity, "dwarf")
            {
                return Ok(refused(
                    session,
                    &path_shown,
                    &sha256,
                    &binary,
                    &file_identity,
                    &reason,
                    None,
                ));
            }
            if !elf.sections.contains_key(".debug_info") {
                return Ok(json!({
                    "status": "not_found",
                    "binary_id": session.binary_id,
                    "path": path_shown,
                    "message": "the file has no .debug_info section (stripped, or the debug info is in a separate file: pass its path)",
                    "problems": elf.problems,
                }));
            }
            let get = |name: &str| elf.sections.get(name).map(|data| &**data);
            let sections = dwarf::Sections {
                info: get(".debug_info"),
                abbrev: get(".debug_abbrev"),
                str: get(".debug_str"),
                line_str: get(".debug_line_str"),
                str_offsets: get(".debug_str_offsets"),
                addr: get(".debug_addr"),
                ranges: get(".debug_ranges"),
                rnglists: get(".debug_rnglists"),
                types: get(".debug_types"),
                line: get(".debug_line"),
                loc: get(".debug_loc"),
            };
            let info = dwarf::read(&sections, elf.little_endian, elf.arch, &limits);
            (info, file_identity, elf.problems)
        } else {
            return Ok(json!({
                "status": "unsupported",
                "binary_id": session.binary_id,
                "path": path_shown,
                "message": "the file is neither a PDB (MSF 7.0) nor an ELF with DWARF; Mach-O dSYM bundles and other formats are not read",
            }));
        };
        (
            info,
            file_identity,
            extra_problems,
            size,
            sha256,
            path_shown,
            own,
            binary,
        )
    };
    let read_ms = started.elapsed().as_millis() as u64;
    let identity_check = if own {
        json!({"result": "same_file"})
    } else {
        match matches(&binary, &file_identity, info.format) {
            Ok(()) => json!({"result": "match"}),
            Err(reason) => json!({"result": "forced", "reason": reason}),
        }
    };
    let set = load(session.root, session.binary_id)?;
    let forced = identity_check["result"] == "forced";
    // Counted before the import takes the functions and globals.
    let counts = json!({
        "types": info.types.len(),
        "functions": info.functions.len(),
        "public_functions": info.public_functions.len(),
        "public_prototypes": info.public_functions.iter().filter(|f| f.signature.is_some()).count(),
        "globals": info.globals.len(),
        "variables": info.functions.iter().map(|f| f.params.len() + f.locals.len()).sum::<usize>(),
        "compile_units": info.compile_units.len(),
        "units": info.units,
        "units_failed": info.units_failed,
    });
    let mut info = info;
    let import = convert(
        &mut info,
        &target.abi,
        store::debug_ref(&sha256),
        &set,
        request.replace,
        forced,
    );
    let mut problems: Vec<String> = extra_problems;
    problems.extend(info.problems.iter().cloned());
    problems.extend(import.dropped.iter().cloned());
    problems.truncate(MAX_SHOWN_PROBLEMS);
    let partial =
        info.is_partial() || import.truncated || import.dropped_count > 0 || !problems.is_empty();
    // The stored record names the file, not where it lay on this host (E2):
    // the SHA-256 identifies it, and the operator supplies the path again
    // to read it again. The reply below still shows the path given.
    let file_entry = json!({
        "path": stored_file_name(&path_shown),
        "size": size,
        "sha256": sha256,
        "format": info.format,
        "version": info.version,
        "identity": identity_json(&file_identity),
        "binary_identity": identity_json(&binary),
        "match": identity_check,
        "forced": request.force && identity_check["result"] == "forced",
        "counts": counts,
        "partial": partial,
        "problem_count": info.problem_count + import.dropped_count,
        "problems": problems,
    });
    let imported: serde_json::Map<String, Value> = import
        .counts
        .iter()
        .map(|(kind, count)| (kind.trim_start_matches("type.").to_owned(), json!(count)))
        .collect();
    let mut answer = json!({
        "binary_id": session.binary_id,
        "debug_file": file_entry,
        "imported": imported,
        "read_ms": read_ms,
        "source": if forced {
            "debug_info_forced: metadata of the file named, which did not match this binary; every entry is marked forced"
        } else {
            "debug_info: observed metadata of the file named, matched to this binary by its identity"
        },
    });
    answer["debug_file"]["path"] = json!(path_shown);
    if import.skipped_matched > 0 {
        answer["skipped_matched"] = json!(import.skipped_matched);
        answer["skipped_matched_note"] = json!(
            "Entries from a debug file that matched this binary were kept; pass replace true to overwrite them with this forced import."
        );
    }
    if import.skipped_declared > 0 {
        answer["skipped_declared"] = json!(import.skipped_declared);
        answer["skipped_note"] = json!(
            "Entries a user or an agent declared were kept; pass replace true to overwrite them with the debug file's."
        );
    }
    if import.slimmed > 0 {
        answer["slimmed"] = json!(import.slimmed);
    }
    if import.truncated {
        answer["truncated"] =
            json!("The import reached its size bound; the remaining items were not stored.");
    }
    if request.force && identity_check["result"] == "forced" {
        answer["forced"] = json!(
            "The identity did not match; the caller forced the import. Names and types may not describe this binary."
        );
    }
    if request.dry_run {
        answer["status"] = json!(if partial { "partial" } else { "checked" });
        answer["message"] = json!("dry run: nothing was stored");
        return Ok(answer);
    }
    // The debug model is not needed to write the import.
    let info_format = info.format;
    drop(info);
    let mut edits = import.edits;
    let mut edit_sizes = import.edit_sizes;
    edits.push(Edit::set(store::DEBUG_FILE, sha256.clone(), file_entry));
    edit_sizes.push(4096);
    if own {
        // The binary's own DWARF was imported once: a decompile does not
        // import it again after its entries are removed (see
        // super::embedded).
        edits.push(Edit::set(
            store::CONFIG,
            super::embedded::MARKER_KEY,
            json!({"format": info_format, "path": "(the binary itself)"}),
        ));
        edit_sizes.push(256);
    }
    edits.push(Edit::set(
        store::CONFIG,
        store::CONFIG_KEY,
        store::config_value(
            &target.abi,
            target.platform,
            &target.format,
            &target.architecture,
        ),
    ));
    edit_sizes.push(256);
    // Apply in bounded revision chunks (each <= MAX_CHUNK_BYTES < 64 MiB) so
    // huge DWARF imports (e.g. 121 MB `.debug_info`) persist every struct,
    // compile unit, and function without hitting the single-revision cap.
    let mut base_options = tools::options(writer);
    let mut applied = Applied::Unchanged {
        revision: 0,
        outcomes: Vec::new(),
    };
    let mut chunk: Vec<Edit> = Vec::new();
    let mut chunk_bytes: usize = 0;
    let total_edits = edits.len();
    for (idx, (edit, est)) in edits.into_iter().zip(edit_sizes).enumerate() {
        if !chunk.is_empty() && chunk_bytes + est > MAX_CHUNK_BYTES {
            let batch = std::mem::take(&mut chunk);
            chunk_bytes = 0;
            applied =
                annotations::apply_owned(session.root, session.binary_id, batch, &base_options)?;
            match applied {
                Applied::Applied { revision, .. } | Applied::Unchanged { revision, .. } => {
                    base_options.expected_revision = Some(revision);
                }
                _ => break,
            }
        }
        chunk_bytes += est;
        chunk.push(edit);
        if idx + 1 == total_edits && !chunk.is_empty() {
            let batch = std::mem::take(&mut chunk);
            applied =
                annotations::apply_owned(session.root, session.binary_id, batch, &base_options)?;
        }
    }
    let (status, revision) = match &applied {
        Applied::Applied { revision, .. } => {
            (if partial { "partial" } else { "applied" }, *revision)
        }
        Applied::Unchanged { revision, .. } => ("unchanged", *revision),
        Applied::Rejected { revision, errors } => {
            answer["errors"] = json!(
                errors
                    .iter()
                    .take(MAX_SHOWN_PROBLEMS)
                    .map(|error| json!({"index": error.index, "message": error.message}))
                    .collect::<Vec<_>>()
            );
            ("failed", *revision)
        }
        Applied::Conflict { revision, .. } => ("conflict", *revision),
    };
    answer["status"] = json!(status);
    answer["revision"] = json!(revision);
    answer["total_ms"] = json!(started.elapsed().as_millis() as u64);
    answer["next"] = json!(
        "decompile now shows the debug file's names, prototypes, locals and field accesses where they match exactly; types lists what was imported; remove_types with debug_file removes it."
    );
    Ok(answer)
}

fn refused(
    session: &Session<'_>,
    path: &str,
    sha256: &str,
    binary: &DebugIdentity,
    file: &DebugIdentity,
    reason: &str,
    pdb_path: Option<String>,
) -> Value {
    let mut answer = json!({
        "status": "refused",
        "binary_id": session.binary_id,
        "path": path,
        "sha256": sha256,
        "reason": reason,
        "binary_identity": identity_json(binary),
        "file_identity": identity_json(file),
        "message": "The debug file does not match this binary, so nothing was imported. Pass force true to import it anyway; the import is then marked forced.",
    });
    if let Some(pdb_path) = pdb_path {
        answer["binary_pdb_path"] = json!(pdb_path);
    }
    answer
}

#[cfg(test)]
mod section_budget_tests {
    use super::*;

    /// TP-M1: compressed DWARF sections are admitted against a ratio and a
    /// total before anything is reserved for them.
    #[test]
    fn compressed_sections_are_charged_before_decompression() {
        const MIB: u64 = 1024 * 1024;
        let mut total = 0;
        let mut problems = Vec::new();
        // A real section: 40 MiB from 8 MiB.
        assert!(admit_section(
            ".debug_info",
            true,
            8 * MIB,
            40 * MIB,
            &mut total,
            &mut problems
        ));
        // Zeros: 1 GiB claimed from 256 KiB.
        assert!(!admit_section(
            ".debug_str",
            true,
            256 * 1024,
            1024 * MIB,
            &mut total,
            &mut problems
        ));
        // Small sections are read whatever their ratio.
        assert!(admit_section(
            ".debug_abbrev",
            true,
            16,
            64 * 1024,
            &mut total,
            &mut problems
        ));
        // Stored sections are not charged.
        assert!(admit_section(
            ".debug_line",
            false,
            900 * MIB,
            900 * MIB,
            &mut total,
            &mut problems
        ));
        // Nine sections that each pass the ratio stop at the total.
        let admitted = (0..9)
            .filter(|_| {
                admit_section(
                    ".debug_ranges",
                    true,
                    4 * MIB,
                    200 * MIB,
                    &mut total,
                    &mut problems,
                )
            })
            .count();
        assert_eq!(admitted, 4);
        assert!(total <= MAX_DWARF_TOTAL_BYTES);
        assert_eq!(problems.len(), 6, "{problems:?}");
    }

    /// TP-M1, from the fuzzer: a 704-byte ELF whose SHF_COMPRESSED
    /// `.debug_info` declares 268,435,533 uncompressed bytes, which the
    /// decompressor reserved before reading a byte.
    #[test]
    fn a_fuzzed_compressed_section_claim_is_refused() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fuzz/dwarf-compressed-claim.debug");
        let dwarf = open_cached(&path).and_then(|file| {
            let dwarf = elf_dwarf(&file)?;
            Ok((dwarf.sections.contains_key(".debug_info"), dwarf.problems))
        });
        let (kept, problems) = dwarf.unwrap();
        assert!(!kept);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains(".debug_info claims 268435533 bytes")),
            "{problems:?}"
        );
        assert_eq!(max_expansion(0), 65_536);
        assert_eq!(max_expansion(usize::MAX), u64::MAX);
    }

    /// T2: a forced import marks every entry it writes and leaves the
    /// entries of a matched debug file in place.
    #[test]
    fn a_forced_import_is_marked_and_keeps_matched_entries() {
        use crate::types::model::{Abi, DefKind, TypeDef};
        let matched = "a".repeat(16);
        let other = "b".repeat(16);
        let mut set = annotations::AnnotationSet::default();
        set.insert_for_tests(
            store::STRUCT,
            "A",
            annotations::Entry {
                value: json!({"source": "debug_info", "debug_file": matched, "fields": []}),
                by: annotations::Source::Agent,
                author: None,
                time_ms: 0,
                revision: 1,
            },
        );
        let info = DebugInfo {
            types: vec![
                TypeDef::new(DefKind::Struct, "A"),
                TypeDef::new(DefKind::Struct, "B"),
            ],
            ..Default::default()
        };
        let written = |import: &Import| -> Vec<(String, Value)> {
            import
                .edits
                .iter()
                .filter_map(|edit| match edit {
                    Edit::Set { key, value, .. } => {
                        Some((key.clone(), store::unpack(value).into_owned()))
                    }
                    _ => None,
                })
                .collect()
        };
        let forced = convert(
            &mut info.clone(),
            &Abi::SYSV_X86_64,
            &other,
            &set,
            false,
            true,
        );
        assert_eq!(forced.skipped_matched, 1);
        let rows = written(&forced);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, "B");
        assert_eq!(rows[0].1["forced"], true);
        assert_eq!(rows[0].1["layout"], "forced");
        // With replace, or when matched, the entry is written as before.
        let replaced = convert(
            &mut info.clone(),
            &Abi::SYSV_X86_64,
            &other,
            &set,
            true,
            true,
        );
        assert_eq!(written(&replaced).len(), 2);
        let matched_import = convert(
            &mut info.clone(),
            &Abi::SYSV_X86_64,
            &other,
            &set,
            false,
            false,
        );
        let rows = written(&matched_import);
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|(_, value)| value["forced"].is_null() && value["layout"] == "observed")
        );
    }
}

#[cfg(all(test, unix))]
mod pinned_tests {
    use super::*;
    use std::os::unix::fs::symlink;

    /// A sparse file of `length` bytes that starts with `head`; Windows
    /// would write the zeros, so these tests run on Unix only.
    fn sparse_file(path: &Path, head: &[u8], length: u64) -> Result<()> {
        use std::io::Write;
        let mut file = fs::File::create(path)?;
        file.write_all(head)?;
        file.set_len(length)?;
        Ok(())
    }

    /// A debug file above its bound is refused with its size, under the
    /// name the caller gives (the admitted path), whatever path the handle
    /// was opened by (PR #53 follow-up).
    #[test]
    fn an_oversized_debug_file_is_refused_by_the_name_shown() -> Result<()> {
        let scratch = crate::strings::fixtures::Scratch::new("oversized-debug-file");
        let shown = Path::new("admitted/shown.debug");
        for (head, max, files) in [
            (
                &b"Microsoft C/C++ MSF 7.00\r\n"[..],
                MAX_PDB_FILE_BYTES,
                "PDBs",
            ),
            (&b"\x7fELF"[..], MAX_DEBUG_FILE_BYTES, "debug files"),
        ] {
            let path = scratch.0.join("handle.bin");
            sparse_file(&path, head, max)?;
            assert_eq!(debug_file_limit(&mut fs::File::open(&path)?, shown)?, max);
            sparse_file(&path, head, max + 1)?;
            for error in [
                debug_file_limit(&mut fs::File::open(&path)?, shown).unwrap_err(),
                digest_file(&mut fs::File::open(&path)?, shown).unwrap_err(),
            ] {
                let error = error.to_string();
                assert_eq!(
                    error,
                    format!(
                        "admitted/shown.debug is {} bytes; {files} of at most {max} bytes are read",
                        max + 1
                    )
                );
            }
        }
        Ok(())
    }

    /// A load of a pinned handle (MCP, the symbol-path auto-load) names the
    /// admitted path in a size refusal, not the handle's path.
    #[test]
    fn a_pinned_load_refuses_an_oversized_pdb_by_its_admitted_path() -> Result<()> {
        use crate::annotations::Source;
        let scratch = crate::strings::fixtures::Scratch::new("oversized-pinned-pdb");
        let store_root = scratch.0.join("store");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/types/pdb");
        let snapshot =
            crate::store::snapshot_input(&fixtures.join("t64.exe"), &store_root, 1 << 24)?;
        let open = || {
            let image = crate::lookup::open_image_in_store(&store_root, &snapshot.binary_id)?;
            Ok((snapshot.path.clone(), image))
        };
        let session = Session::new(&store_root, &snapshot.binary_id, &open);
        let handle = scratch.0.join("handle.pdb");
        sparse_file(
            &handle,
            b"Microsoft C/C++ MSF 7.00\r\n",
            MAX_PDB_FILE_BYTES + 1,
        )?;
        let writer = Writer {
            by: Source::Agent,
            author: Some("test".to_owned()),
            expected_revision: None,
        };
        let request = Load {
            path: Some(handle.clone()),
            force: false,
            replace: false,
            dry_run: true,
        };
        let shown = Path::new("admitted/t64.pdb");
        let error =
            load_debug_info_with_display(&session, &request, &writer, Some(shown)).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "admitted/t64.pdb is {} bytes; PDBs of at most {MAX_PDB_FILE_BYTES} bytes are read",
                MAX_PDB_FILE_BYTES + 1
            )
        );
        // Without a displayed path (the CLI), the path is the one read.
        let error = load_debug_info(&session, &request, &writer)
            .unwrap_err()
            .to_string();
        assert!(error.starts_with(&handle.display().to_string()), "{error}");
        Ok(())
    }

    #[test]
    fn debug_digest_keeps_admitted_bytes_after_path_swap() -> Result<()> {
        use crate::strings::fixtures::Scratch;

        let scratch = Scratch::new("pinned-debug-file-swap");
        let imports = scratch.0.join("imports");
        fs::create_dir(&imports)?;
        let source = imports.join("t64.pdb");
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/types/pdb/t64.pdb"),
            &source,
        )?;
        let expected = digest_file(&mut fs::File::open(&source)?, &source)?;
        let outside = scratch.0.join("outside.pdb");
        fs::write(&outside, b"replacement debug file")?;
        let root = imports.canonicalize()?;
        let canonical = source.canonicalize()?;
        let pinned = crate::store::pin_input_under_root(
            &canonical,
            &root,
            &scratch.0.join("store"),
            MAX_DEBUG_FILE_BYTES,
        )?;
        fs::rename(&source, imports.join("saved.pdb"))?;
        symlink(&outside, &source)?;
        let observed = digest_file(&mut fs::File::open(pinned.path())?, pinned.path())?;
        assert_eq!(observed, expected);
        Ok(())
    }
}
