//! Load debug info for a binary from a file the caller names: DWARF from
//! the ELF itself or from a separate debug file, PDB for a PE. Nothing is
//! fetched. The file's identity (build ID, PDB GUID and age) must match the
//! binary's, unless the caller forces it. The import is one annotation
//! revision of source `debug_info`.

use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::{Instant, SystemTime},
};

use anyhow::{Context, Result};
use object::{Object, ObjectSection, ObjectSymbol, ObjectSymbolTable, SymbolIndex, read::ReadRef};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    c::{self, Resolver},
    dwarf, layout,
    model::{
        Abi, DebugIdentity, DebugInfo, DebugLimits, DefKind, Location, NO_FUNCTION_TYPE, THIS, Ty,
        TypeDef,
    },
    pdb,
    store::{self},
    tools::{self, Target},
};
use crate::{
    annotations::{self, Applied, Edit, address_key, tools::Writer},
    elf_rel,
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
/// Stored bytes of one entry before it is slimmed.
const SLIM_VALUE_BYTES: usize = annotations::MAX_VALUE_BYTES - 1024;
/// Raised when the same file gives other entries than before. An automatic
/// import of an earlier reader is made again (2, in 0.2.5: `this` and the
/// order of a PDB's parameters, and the pointer of a class to its virtual
/// functions; in DWARF the registers of location lists, how a class is
/// passed, and Rust).
pub(super) const READER: u64 = 2;
/// The key of a debug file's entry with the revision of the import it was
/// read again from: what was removed after that stays away.
const AGAIN: &str = "again_since";
/// The key of a debug file's entry that says which version last tried to
/// read an import of an earlier one again.
const READ_AGAIN: &str = "read_again";
/// How often the mark of an attempt is taken back while others write.
const MAX_CONFLICTS: usize = 4;
/// The counts of the entries of an earlier import that a new reading does
/// not have, in a reply.
const OUTDATED_REMOVED: &str = "outdated_removed";
const OUTDATED_KEPT: &str = "outdated_kept";
/// Problems shown in a reply.
const MAX_SHOWN_PROBLEMS: usize = 32;

/// The one attempt of this version to read the import of an earlier one
/// again: the edit that records it, and the revision of that import. None
/// if this version made the import, or the attempt.
pub(super) fn attempt(set: &annotations::AnnotationSet, sha256: &str) -> Option<(Edit, u64)> {
    let stored = set.get(store::DEBUG_FILE, sha256)?;
    let mut entry = stored.value.clone();
    if entry["reader"] == READER || entry[READ_AGAIN] == READER {
        return None;
    }
    let first = entry[AGAIN].as_u64().unwrap_or(stored.revision);
    entry[READ_AGAIN] = json!(READER);
    entry[AGAIN] = json!(first);
    Some((Edit::set(store::DEBUG_FILE, sha256, entry), first))
}

/// Let the next `decompile` read the import again after an attempt that
/// stored nothing. Says whether it will.
fn forget_attempt(root: &Path, id: &str, sha256: &str, writer: &Writer) -> Result<bool> {
    let mut options = tools::options(writer);
    for _ in 0..MAX_CONFLICTS {
        let set = annotations::load_stored(root, id)?;
        let Some(entry) = set.get(store::DEBUG_FILE, sha256) else {
            return Ok(false);
        };
        let mut value = entry.value.clone();
        if value
            .as_object_mut()
            .and_then(|value| value.remove(READ_AGAIN))
            != Some(json!(READER))
        {
            return Ok(false);
        }
        options.expected_revision = Some(set.revision());
        let edit = Edit::set(store::DEBUG_FILE, sha256, value);
        match annotations::apply(root, id, &[edit], &options)? {
            Applied::Conflict { .. } => {}
            applied => return Ok(!matches!(applied, Applied::Rejected { .. })),
        }
    }
    Ok(false)
}

/// Edits that remove what the import of revision `first` stored at addresses
/// and `edits`, a new reading of the same file, does not. An entry that
/// another writer than `reader` changed since is not the import's any more.
/// Types stay: they have names, which a declaration may use.
fn outdated(
    set: &annotations::AnnotationSet,
    debug_file: &str,
    edits: &[Edit],
    first: u64,
    reader: Option<&str>,
) -> Vec<Edit> {
    let imported = |entry: &annotations::Entry| {
        let value = &entry.value;
        value["source"] == store::DEBUG_INFO
            && value["debug_file"] == debug_file
            && value["forced"] != true
            && (entry.revision <= first || (reader.is_some() && entry.author.as_deref() == reader))
    };
    let mut outdated = Vec::new();
    for kind in [store::SIGNATURE, store::GLOBAL] {
        let of_kind = edits.iter().filter(|edit| edit.kind() == kind);
        let mut read: Vec<&str> = of_kind.map(Edit::key).collect();
        read.sort_unstable();
        outdated.extend(
            set.kind(kind)
                .filter(|(key, entry)| read.binary_search(key).is_err() && imported(entry))
                .map(|(key, _)| Edit::remove(kind, key)),
        );
    }
    outdated
}

/// Leave out of `edits`, which were made for `set`, those of entries that
/// were changed or removed since: whoever did it was not asked. Returns the
/// revision the rest fits, which is the old one, a conflict, when it was the
/// record of the debug file `sha256`.
fn leave_changed(
    root: &Path,
    id: &str,
    set: &annotations::AnnotationSet,
    sha256: &str,
    edits: &mut Vec<Edit>,
) -> Result<u64> {
    let now = annotations::load_stored(root, id)?;
    if now.revision() == set.revision() {
        return Ok(set.revision());
    }
    let removed = annotations::removed_since(root, id, &now, set.revision(), None)?;
    let changed = |kind: &str, key: &str| match now.get(kind, key) {
        Some(entry) => entry.revision > set.revision(),
        None => !removed.is_empty() && removed.contains(&(kind.to_owned(), key.to_owned())),
    };
    if changed(store::DEBUG_FILE, sha256) {
        return Ok(set.revision());
    }
    edits.retain(|edit| !changed(edit.kind(), edit.key()));
    Ok(now.revision())
}

/// Copy what reading an import again left out or removed from the `answer`
/// into the block an automatic load reports.
pub(super) fn again_notes(answer: &Value, block: &mut Value) {
    let mut notes = Vec::new();
    for count in ["skipped_removed", OUTDATED_REMOVED, OUTDATED_KEPT] {
        if answer[count].is_u64() {
            block["import"][count] = answer[count].clone();
            notes.extend(answer[format!("{count}_note")].as_str());
        }
    }
    if !notes.is_empty() {
        block["message"] = json!(notes.join(" "));
    }
}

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
    /// Reads an earlier import again, by its revision: the entries removed
    /// after it stay away.
    pub again: Option<u64>,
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

pub(super) fn identity_json(identity: &DebugIdentity) -> Value {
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

fn open(path: &Path) -> Result<fs::File> {
    fs::File::open(path).with_context(|| format!("opening {}", path.display()))
}

fn open_cached(path: &Path) -> Result<CachedFile> {
    cached(&open(path)?, path)
}

/// A cache over the open `file` itself, named `path` in a refusal. Both use
/// one position in the file; the cache sets it before each read.
fn cached(file: &fs::File, path: &Path) -> Result<CachedFile> {
    let length = file.metadata()?.len();
    anyhow::ensure!(
        length <= MAX_DEBUG_FILE_BYTES,
        "{} is {length} bytes; debug files of at most {MAX_DEBUG_FILE_BYTES} bytes are read",
        path.display()
    );
    Ok(object::read::ReadCache::new(file.try_clone()?))
}

/// The size of an open file and when it was last written, to notice that it
/// was written to while it was read.
fn stamp(file: &fs::File) -> Result<(u64, Option<SystemTime>)> {
    let metadata = file.metadata()?;
    Ok((metadata.len(), metadata.modified().ok()))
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

#[cfg(test)]
thread_local! {
    /// Debug files this thread has hashed.
    pub(super) static DIGESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The SHA-256 of a file (hexadecimal), its size and its first 16 bytes,
/// read in pieces. `path` names the file in a refusal.
pub(super) fn digest_file(file: &mut fs::File, path: &Path) -> Result<(String, u64, Vec<u8>)> {
    #[cfg(test)]
    DIGESTS.set(DIGESTS.get() + 1);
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

/// Symbols at one address that are compared with a name.
const MAX_SYMBOLS_AT: usize = 64;

/// The function symbols of a linked ELF, read when one is first asked for.
#[derive(Debug)]
struct Symbols<'a> {
    file: object::File<'a, &'a CachedFile>,
    /// Address and index of each, in this order.
    rows: OnceCell<Vec<(u64, u32)>>,
}

impl dwarf::FunctionSymbols for Symbols<'_> {
    fn has(&self, address: u64, name: &str) -> bool {
        let Some(table) = self.file.symbol_table() else {
            return false;
        };
        let rows = self.rows.get_or_init(|| {
            // Bit 0 of an ARM function symbol says Thumb.
            let arm = self.file.architecture() == object::Architecture::Arm;
            let mut rows: Vec<(u64, u32)> = table
                .symbols()
                .filter(|symbol| {
                    symbol.kind() == object::SymbolKind::Text && symbol.is_definition()
                })
                .filter_map(|symbol| {
                    let index = u32::try_from(symbol.index().0).ok()?;
                    Some((symbol.address() & !u64::from(arm), index))
                })
                .collect();
            rows.sort_unstable();
            rows
        });
        rows[rows.partition_point(|row| row.0 < address)..]
            .iter()
            .take_while(|row| row.0 == address)
            .take(MAX_SYMBOLS_AT)
            .filter_map(|row| table.symbol_by_index(SymbolIndex(row.1 as usize)).ok())
            .any(|symbol| symbol.name().is_ok_and(|found| found == name))
    }
}

/// DWARF sections of an ELF, decompressed within bounds.
struct ElfDwarf<'a> {
    sections: HashMap<&'static str, std::borrow::Cow<'a, [u8]>>,
    /// Not for a relocatable object, whose symbols state no address.
    symbols: Option<Symbols<'a>>,
    /// Set for a relocatable object, whose sections were relocated.
    relocated: Option<elf_rel::dwarf::Relocated>,
    little_endian: bool,
    arch: dwarf::Arch,
    build_id: Option<Vec<u8>>,
    problems: Vec<String>,
}

/// In the order they are admitted: the lists come last, so that a bound cuts
/// the registers of parameters and not types or names.
const DWARF_SECTIONS: [&str; 12] = [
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
    ".debug_loclists",
];

impl<'a> ElfDwarf<'a> {
    fn new(file: &object::File<'a, &'a CachedFile>) -> Self {
        let arch = match file.architecture() {
            object::Architecture::X86_64 => dwarf::Arch::X86_64,
            object::Architecture::I386 => dwarf::Arch::X86,
            object::Architecture::Aarch64 => dwarf::Arch::Aarch64,
            object::Architecture::Arm => dwarf::Arch::Arm,
            object::Architecture::PowerPc64 => dwarf::Arch::PowerPc64,
            object::Architecture::PowerPc => dwarf::Arch::PowerPc32,
            _ => dwarf::Arch::Other,
        };
        ElfDwarf {
            sections: HashMap::new(),
            symbols: None,
            relocated: None,
            little_endian: file.is_little_endian(),
            arch,
            build_id: file.build_id().ok().flatten().map(<[u8]>::to_vec),
            problems: Vec::new(),
        }
    }
}

/// Whether the ELF `data` holds is a relocatable object (`ET_REL`) of any
/// machine.
fn is_relocatable(data: &CachedFile) -> bool {
    data.read_bytes_at(0, 18).is_ok_and(|header| {
        header.starts_with(b"\x7fELF")
            && match header[5] {
                2 => header[16..18] == [0, 1],
                _ => header[16..18] == [1, 0],
            }
    })
}

/// The DWARF of the relocatable object `source`, which `data` also reads,
/// relocated to the addresses of `layout` ([`elf_rel::dwarf`]).
///
/// A section is read from the file into a buffer of its own and changed
/// there, not through `data`, which would keep a second copy of it.
fn relocated_dwarf<'a>(
    data: &'a CachedFile,
    source: &mut fs::File,
    layout: Option<&elf_rel::dwarf::Layout>,
) -> Result<ElfDwarf<'a>> {
    let file = object::File::parse(data).context("the debug file is not an object file")?;
    let length = source.metadata()?.len();
    let mut out = ElfDwarf::new(&file);
    let mut joined = Vec::new();
    // Bytes expanded, and bytes read: sections that share bytes are not read
    // more than once in all.
    let (mut total, mut stored) = (0, 0u64);
    for name in DWARF_SECTIONS {
        let gnu_name = name.replacen(".debug_", ".zdebug_", 1);
        let mut buffer = elf_rel::dwarf::Joined {
            name,
            ..Default::default()
        };
        let mut whole = true;
        for section in file.sections() {
            if !section
                .name()
                .is_ok_and(|found| found == name || found == gnu_name)
            {
                continue;
            }
            let start = buffer.bytes.len();
            if let Err(problem) = read_part(
                &section,
                name,
                source,
                length,
                &mut buffer.bytes,
                (&mut total, &mut stored),
                &mut out.problems,
            ) {
                out.problems.extend(problem);
                whole = false;
                break;
            }
            let part = (section.index().0, start, buffer.bytes.len() - start);
            buffer.parts.push(part);
        }
        // With a part missing, offsets into the others would be wrong.
        if whole && !buffer.parts.is_empty() {
            joined.push(buffer);
        }
    }
    let relocated = elf_rel::dwarf::relocate(data, source, &mut joined, layout)?;
    out.relocated = Some(relocated);
    for buffer in joined {
        out.sections.insert(buffer.name, buffer.bytes.into());
    }
    Ok(out)
}

/// Append the contents of one debug section to `bytes`, expanded. `Err` is
/// the reason it was not read, or None when it is among `problems` already.
fn read_part<'a>(
    section: &impl ObjectSection<'a>,
    name: &str,
    source: &mut fs::File,
    length: u64,
    bytes: &mut Vec<u8>,
    (total, stored): (&mut u64, &mut u64),
    problems: &mut Vec<String>,
) -> Result<(), Option<String>> {
    let range = section
        .compressed_file_range()
        .map_err(|error| format!("{name}: {error}"))?;
    let compressed = range.format != object::CompressionFormat::None;
    if !admit_section(
        name,
        compressed,
        range.compressed_size,
        range.uncompressed_size,
        total,
        problems,
    ) {
        return Err(None);
    }
    *stored = stored.saturating_add(range.compressed_size);
    if *stored > length || bytes.len() as u64 + range.uncompressed_size > MAX_SECTION_BYTES {
        return Err(Some(format!(
            "{name} not read: the debug sections of its name are together larger than \
             {MAX_SECTION_BYTES} bytes, or debug sections share bytes of the file"
        )));
    }
    let size = usize::try_from(range.compressed_size).map_err(|error| error.to_string())?;
    let read = |source: &mut fs::File, into: &mut Vec<u8>| -> std::io::Result<()> {
        source.seek(SeekFrom::Start(range.offset))?;
        into.reserve_exact(size);
        let read = source.take(range.compressed_size).read_to_end(into)?;
        if read == size {
            Ok(())
        } else {
            Err(std::io::ErrorKind::UnexpectedEof.into())
        }
    };
    if !compressed {
        return read(source, bytes).map_err(|error| Some(format!("{name}: {error}")));
    }
    if range.uncompressed_size > max_expansion(size) {
        return Err(Some(expansion_problem(name, range.uncompressed_size, size)));
    }
    let mut packed = Vec::new();
    read(source, &mut packed).map_err(|error| format!("{name}: {error}"))?;
    let data = object::CompressedData {
        format: range.format,
        data: &packed,
        uncompressed_size: range.uncompressed_size,
    }
    .decompress()
    .map_err(|error| format!("{name}: {error}"))?
    .into_owned();
    if bytes.is_empty() {
        *bytes = data;
    } else {
        bytes.extend_from_slice(&data);
    }
    Ok(())
}

/// A compressed section that claims more than its bytes can hold.
fn expansion_problem(name: &str, claimed: u64, stored: usize) -> String {
    format!(
        "{name} claims {claimed} bytes uncompressed, more than its {stored} stored bytes can hold"
    )
}

fn elf_dwarf(data: &CachedFile) -> Result<ElfDwarf<'_>> {
    let file = object::File::parse(data).context("the debug file is not an object file")?;
    let mut out = ElfDwarf::new(&file);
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
                    out.problems.push(expansion_problem(
                        name,
                        compressed.uncompressed_size,
                        compressed.data.len(),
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
    out.symbols = Some(Symbols {
        file,
        rows: OnceCell::new(),
    });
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

/// Coarse return-type classification for [`crate::image::EmbedderFunctionSignature`].
/// `0 = Unknown`, `1 = Void`, `2 = IntOrPtr`, `3 = Float`.
fn classify_ty_return_kind(ty: &Ty) -> u8 {
    match ty {
        Ty::Void => 1,
        Ty::Qualified { ty, .. } => classify_ty_return_kind(ty),
        Ty::Base { encoding, .. } => match encoding {
            super::model::Encoding::Float => 3,
            super::model::Encoding::Other => 0,
            _ => 2,
        },
        Ty::Pointer { .. } | Ty::Array { .. } | Ty::Function(_) => 2,
        Ty::Named {
            kind: DefKind::Enum,
            ..
        } => 2,
        Ty::Named { .. } | Ty::Unknown { .. } => 0,
    }
}

fn summarize_signature(
    sig: &super::model::Signature,
    param_fallback: usize,
) -> Option<crate::image::EmbedderFunctionSignature> {
    let return_kind = sig.ret.as_ref().map_or(0, classify_ty_return_kind);
    let raw_params = if !sig.params.is_empty() {
        Some(sig.params.len())
    } else if param_fallback > 0 {
        Some(param_fallback)
    } else if sig.ret.is_some() {
        Some(0)
    } else {
        None
    };
    let param_count = raw_params.and_then(|n| u8::try_from(n).ok());
    if return_kind == 0 && param_count.is_none() {
        None
    } else {
        Some(crate::image::EmbedderFunctionSignature {
            param_count,
            return_kind,
        })
    }
}

/// Returns true for internal branch/auto-generated labels that IDA's PDB
/// exporter emits into `S_PUB32` public records (not real function entries).
fn is_non_function_pdb_public(name: &str) -> bool {
    name.starts_with("loc_")
        || name.starts_with("locret_")
        || name.starts_with("def_")
        || name.starts_with("jpt_")
        || name.starts_with("sub_")
        || name.starts_with("nullsub_")
        || name.starts_with("j_sub_")
        || name.starts_with("SEH_")
        || name.starts_with("$LN")
        || name.starts_with("__$")
        || name.starts_with("??_C@")
        || name.starts_with("unk_")
        || name.starts_with("off_")
        || name.starts_with("byte_")
        || name.starts_with("word_")
        || name.starts_with("dword_")
        || name.starts_with("qword_")
        || name.starts_with("stru_")
        || name.starts_with("asc_")
        || name.starts_with("a")
            && name.len() > 8
            && name[1..]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && name.contains("_0")
}

/// Embedded ELF DWARF function symbols and compile-unit groupings extracted via
/// zword's bounded [`dwarf::read`] parser.
#[derive(Debug, Default)]
pub(crate) struct ElfDwarfEmbedderInfo {
    pub function_symbols: std::collections::BTreeMap<u64, String>,
    pub function_compile_units: std::collections::BTreeMap<u64, u32>,
    pub function_signatures:
        std::collections::BTreeMap<u64, crate::image::EmbedderFunctionSignature>,
}

/// Reads ELF embedded DWARF `DW_TAG_subprogram` function names and
/// `DW_TAG_compile_unit` groupings keyed by entry VA directly through zword's
/// bounded [`dwarf::read`] parser. Returns empty maps immediately when
/// `.debug_info` is absent or empty.
pub(crate) fn read_elf_dwarf_embedder_info<'a, R: object::read::ReadRef<'a>>(
    data: R,
) -> ElfDwarfEmbedderInfo {
    let mut out = ElfDwarfEmbedderInfo::default();
    let Ok(file) = object::File::parse(data) else {
        return out;
    };
    let has_debug_info = file
        .section_by_name(".debug_info")
        .is_some_and(|s| s.size() > 0 && s.kind() != object::SectionKind::UninitializedData);
    if !has_debug_info {
        return out;
    }
    let arch = match file.architecture() {
        object::Architecture::X86_64 => dwarf::Arch::X86_64,
        object::Architecture::I386 => dwarf::Arch::X86,
        object::Architecture::Aarch64 => dwarf::Arch::Aarch64,
        object::Architecture::Arm => dwarf::Arch::Arm,
        object::Architecture::PowerPc64 => dwarf::Arch::PowerPc64,
        object::Architecture::PowerPc => dwarf::Arch::PowerPc32,
        _ => dwarf::Arch::Other,
    };
    let little_endian = file.is_little_endian();
    let mut section_bufs: HashMap<&'static str, std::borrow::Cow<'a, [u8]>> = HashMap::new();
    let mut total = 0_u64;
    let mut problems = Vec::new();
    for name in DWARF_SECTIONS {
        let Some(section) = file.section_by_name(name) else {
            continue;
        };
        let Ok(compressed) = section.compressed_data() else {
            continue;
        };
        let is_compressed = compressed.format != object::CompressionFormat::None;
        if !admit_section(
            name,
            is_compressed,
            compressed.data.len() as u64,
            compressed.uncompressed_size,
            &mut total,
            &mut problems,
        ) {
            continue;
        }
        if is_compressed && compressed.uncompressed_size > max_expansion(compressed.data.len()) {
            continue;
        }
        if let Ok(decompressed) = compressed.decompress() {
            section_bufs.insert(name, decompressed);
        }
    }
    if !section_bufs.contains_key(".debug_info") {
        return out;
    }
    let get = |name: &str| section_bufs.get(name).map(|d| &**d);
    let sections = dwarf::Sections {
        info: get(".debug_info"),
        abbrev: get(".debug_abbrev"),
        str: get(".debug_str"),
        line_str: get(".debug_line_str"),
        str_offsets: get(".debug_str_offsets"),
        addr: get(".debug_addr"),
        ranges: get(".debug_ranges"),
        rnglists: get(".debug_rnglists"),
        loc: get(".debug_loc"),
        types: get(".debug_types"),
        line: get(".debug_line"),
        ..dwarf::Sections::default()
    };
    let limits = DebugLimits {
        max_records: 16_000_000,
        ..DebugLimits::default()
    };
    let info = dwarf::read(&sections, little_endian, arch, &limits);
    let mut cu_ids: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
    for func in info.functions {
        if func.low == 0 {
            continue;
        }
        let addr = if arch == dwarf::Arch::Arm {
            func.low & !1
        } else {
            func.low
        };
        let chosen = func
            .linkage_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(func.name.as_str());
        if !chosen.is_empty() {
            out.function_symbols
                .entry(addr)
                .or_insert_with(|| chosen.to_owned());
        }
        if let Some(cu) = func.compile_unit.as_deref().filter(|s| !s.is_empty()) {
            let next_id = u32::try_from(cu_ids.len()).unwrap_or(u32::MAX);
            let id = *cu_ids.entry(cu.to_owned()).or_insert(next_id);
            out.function_compile_units.entry(addr).or_insert(id);
        }
        if let Some(sig) = summarize_signature(&func.signature, func.params.len()) {
            out.function_signatures.entry(addr).or_insert(sig);
        }
    }
    out
}

/// PE PDB function symbols and module/compile-unit groupings extracted via
/// zword's bounded [`pdb::read`] parser.
#[derive(Debug, Default)]
pub(crate) struct PePdbEmbedderInfo {
    pub function_symbols: std::collections::BTreeMap<u64, String>,
    pub function_original_symbols: std::collections::BTreeMap<u64, String>,
    pub function_compile_units: std::collections::BTreeMap<u64, u32>,
    pub function_signatures:
        std::collections::BTreeMap<u64, crate::image::EmbedderFunctionSignature>,
    pub identity_warning: Option<String>,
}

/// Extracts the safe filename component of a PE's CodeView RSDS PDB path
/// (never returning directory traversals or path separators).
pub(crate) fn pe_codeview_pdb_name<'a, R: object::read::ReadRef<'a>>(data: R) -> Option<String> {
    let file = object::File::parse(data).ok()?;
    let info = file.pdb_info().ok()??;
    let raw = std::str::from_utf8(info.path()).ok()?;
    let name = raw.rsplit(['/', '\\']).next()?.trim();
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
        return None;
    }
    Some(name.to_owned())
}

/// Reads PE PDB function procedures (`S_GPROC32`/`S_LPROC32`), public code
/// symbols (`S_PUB32`), and DBI module compile-unit groupings keyed by entry
/// VA directly through zword's bounded [`pdb::read`] parser.
///
/// When `verify_identity` is `true`, the PDB's GUID and age must match the
/// PE's CodeView RSDS record; mismatches return `Err(reason)` so stale
/// auto-discovered sibling PDBs are never applied. When `false`, identity
/// mismatches are recorded in `identity_warning` and parsing proceeds.
pub(crate) fn read_pe_pdb_embedder_info<'a, R: object::read::ReadRef<'a>>(
    pe_data: R,
    pdb_bytes: &[u8],
    image_base_override: Option<u64>,
    verify_identity: bool,
) -> std::result::Result<PePdbEmbedderInfo, String> {
    if pdb_bytes.len() as u64 > MAX_PDB_FILE_BYTES {
        return Err(format!(
            "PDB is {} bytes; exceeds MAX_PDB_FILE_BYTES ({MAX_PDB_FILE_BYTES})",
            pdb_bytes.len()
        ));
    }
    let file = object::File::parse(pe_data).map_err(|e| format!("PE parse failed: {e}"))?;
    let mut binary_id = DebugIdentity::default();
    if let Ok(Some(cv)) = file.pdb_info() {
        binary_id.pdb_guid = Some(cv.guid());
        binary_id.pdb_age = Some(cv.age());
    }
    let pdb_id = pdb::identity(pdb_bytes)?;
    let mut identity_warning = None;
    if let Err(reason) = matches(&binary_id, &pdb_id, "pdb") {
        if verify_identity {
            return Err(reason);
        }
        identity_warning = Some(reason);
    }

    let base = image_base_override
        .filter(|&b| b != 0)
        .unwrap_or_else(|| file.relative_address_base());
    let layout = pdb::PeLayout {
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
    };
    let machine = match file.architecture() {
        object::Architecture::X86_64 => pdb::Machine::X64,
        object::Architecture::I386 => pdb::Machine::X86,
        object::Architecture::Aarch64 => pdb::Machine::Arm64,
        _ => pdb::Machine::Other,
    };
    let limits = DebugLimits {
        max_items: 2_000_000,
        max_records: 16_000_000,
        ..DebugLimits::default()
    };
    let info = pdb::read(pdb_bytes, Some(&layout), machine, &limits);
    if info.functions.is_empty()
        && info.public_functions.is_empty()
        && let Some(first_problem) = info.problems.first()
    {
        return Err(first_problem.clone());
    }

    let mut out = PePdbEmbedderInfo {
        identity_warning,
        ..PePdbEmbedderInfo::default()
    };
    let mut cu_ids: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
    for func in info.functions {
        if func.low == 0 {
            continue;
        }
        let chosen = func
            .linkage_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(func.name.as_str());
        if !chosen.is_empty() {
            out.function_symbols
                .entry(func.low)
                .or_insert_with(|| chosen.to_owned());
        }
        if let Some(cu) = func.compile_unit.as_deref().filter(|s| !s.is_empty()) {
            let next_id = u32::try_from(cu_ids.len()).unwrap_or(u32::MAX);
            let id = *cu_ids.entry(cu.to_owned()).or_insert(next_id);
            out.function_compile_units.entry(func.low).or_insert(id);
        }
        if let Some(sig) = summarize_signature(&func.signature, func.params.len()) {
            out.function_signatures.entry(func.low).or_insert(sig);
        }
    }
    for pub_fn in info.public_functions {
        if pub_fn.address == 0 || pub_fn.name.is_empty() || is_non_function_pdb_public(&pub_fn.name)
        {
            continue;
        }
        if let std::collections::btree_map::Entry::Vacant(slot) =
            out.function_symbols.entry(pub_fn.address)
        {
            slot.insert(pub_fn.name);
            if let Some(raw) = pub_fn.linkage_name.filter(|s| !s.is_empty()) {
                out.function_original_symbols.insert(pub_fn.address, raw);
            }
        }
        if let Some(sig) = pub_fn
            .signature
            .as_ref()
            .and_then(|s| summarize_signature(s, 0))
        {
            out.function_signatures.entry(pub_fn.address).or_insert(sig);
        }
    }
    Ok(out)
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
    skipped_removed: usize,
    slimmed: usize,
    dropped: Vec<String>,
    dropped_count: usize,
    truncated: bool,
}

impl Import {
    fn push(&mut self, kind: &'static str, key: String, value: Value) -> bool {
        // Both bounds are of what is stored. Packing keeps the value as text
        // in a JSON string, where each of its quotes takes two bytes: an
        // entry measured before it may be refused with the whole batch.
        let stored_bytes = |value: &Value| annotations::json_size(value).unwrap_or(usize::MAX);
        let mut stored = store::pack(value);
        let mut size = stored_bytes(&stored);
        if size > SLIM_VALUE_BYTES {
            // Drop the readable parts first: the C text and listed locals.
            let mut value = store::unpack(&stored).into_owned();
            if let Some(object) = value.as_object_mut() {
                object.remove("decl");
                object.remove("locals");
            }
            stored = store::pack(value);
            size = stored_bytes(&stored);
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
        self.edits.push(Edit::set(kind, key, stored));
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
        Location::Entry { name } => json!({"entry_register": name}),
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

/// The entries the import of `info` writes: their kind, key and value.
#[cfg(test)]
pub(super) fn entries(info: &mut DebugInfo, abi: &Abi, file: &str) -> Vec<(String, String, Value)> {
    let set = annotations::AnnotationSet::default();
    let import = convert(info, abi, file, &set, false, false, &HashSet::new());
    let written = import.edits.into_iter().filter_map(|edit| match edit {
        Edit::Set {
            kind, key, value, ..
        } => Some((kind.to_string(), key, value)),
        _ => None,
    });
    written.collect()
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
    removed: &HashSet<(String, String)>,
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
        skipped_removed: 0,
        slimmed: 0,
        dropped: Vec::new(),
        dropped_count: 0,
        truncated: false,
    };
    // Declared and imported entries are kept unless the caller replaces
    // them. A forced import (a file that did not match the binary) also
    // keeps the entries of a debug file that was not forced (T2).
    // An entry skipped here must not be one that `outdated` can remove: the
    // file has it, but the edits do not.
    let keep = |kind: &str, key: &str| -> Keep {
        let Some(entry) = set.get(kind, key) else {
            let gone = !removed.is_empty() && removed.contains(&(kind.to_owned(), key.to_owned()));
            return if gone { Keep::Removed } else { Keep::Write };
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
        Keep::Removed => import.skipped_removed += 1,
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
        // in stripped PDBs) states only the name, and its variables are
        // those of another function ([`NO_FUNCTION_TYPE`]): it is stored as
        // a name, not as an unknown-returning prototype. So is a function of
        // a DWARF unit that describes no types.
        let untyped = function.name_only
            || match &function.signature.ret {
                Some(Ty::Unknown { reason, .. }) => {
                    reason == NO_FUNCTION_TYPE
                        || function.signature.params.is_empty()
                            && function.params.is_empty()
                            && function.locals.is_empty()
                }
                _ => false,
            };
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
        // `this` is a parameter of the prototype. An import before 0.2.5
        // left it out of a PDB's, so this one says whether there is one.
        if info.format == "pdb" && !untyped {
            let first = function.signature.params.first();
            let listed = first.is_some_and(|(name, _)| name == THIS);
            value[THIS] = json!(listed && !function.rust && function.name.contains("::"));
        }
        if function.rust && !untyped {
            value["language"] = json!("rust");
        } else if function.go && !untyped {
            value["language"] = json!(store::GO);
        } else if *abi == Abi::AAPCS32 && !function.c && !untyped {
            // An `extern "C"` function can take a C++ class, and its name
            // does not say so. In 32-bit ARM code the parameters behind one
            // depend on it.
            value["language"] = json!(store::NOT_C);
        }
        let empty = function.signature.ret.is_none() && function.signature.params.is_empty();
        if info.format == "dwarf" && empty && !function.name_only {
            value[store::DESCRIBED] = json!(true);
        }
        if function.reordered && !untyped {
            value[store::REORDERED] = json!(true);
        }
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
                // A compiler can leave out the record of an unused parameter;
                // the others then name no row, and their place is not known.
                let location = location_json(&param.location);
                if !location.is_null() && row["name"].as_str().unwrap_or_default() == param.name {
                    row["location"] = location;
                }
            }
        }
        let mut slots = Vec::new();
        let mut assumed = false;
        let variables = function.params.iter().chain(&function.locals);
        for variable in variables.filter(|_| !untyped) {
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
        if !function.locals.is_empty() && !untyped {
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
    /// Removed after the import that is read again.
    Removed,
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
    let mut relocations = Value::Null;
    let mut object = false;
    let (info, file_identity, extra_problems, size, sha256, path_shown, own, binary) = {
        // ELF files are read in the ranges their headers and DWARF sections
        // occupy (a cache of file reads), not whole.
        let binary_source = open(&target.path)?;
        let binary_file = cached(&binary_source, &target.path)?;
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
        // One handle: what is hashed is what is read, also when another file
        // takes the path in between.
        let mut debug_source = if own {
            binary_source
        } else {
            fs::File::open(debug_path).with_context(|| format!("opening {}", named.display()))?
        };
        let before = stamp(&debug_source)?;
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
                separate = cached(&debug_source, named)?;
                &separate
            };
            let relocatable = is_relocatable(file);
            object = is_relocatable(&binary_file);
            if object && !relocatable {
                return Ok(json!({
                    "status": "unsupported",
                    "binary_id": session.binary_id,
                    "path": path_shown,
                    "message": "the debug file is linked and this binary is a relocatable object: the addresses in the file are not addresses of this object",
                }));
            }
            if relocatable && let Some(reason) = elf_rel::dwarf::unsupported(file) {
                return Ok(json!({
                    "status": "unsupported",
                    "binary_id": session.binary_id,
                    "path": path_shown,
                    "message": reason,
                }));
            }
            let read = if relocatable {
                object_layout(&binary_file, target.layout.as_deref())
                    .and_then(|layout| relocated_dwarf(file, &mut debug_source, layout.as_ref()))
            } else {
                elf_dwarf(file)
            };
            let elf = match read {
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
                loc: get(".debug_loc"),
                loclists: get(".debug_loclists"),
                types: get(".debug_types"),
                line: get(".debug_line"),
                relocated: elf.relocated.as_ref(),
                symbols: elf
                    .symbols
                    .as_ref()
                    .map(|symbols| symbols as &dyn dwarf::FunctionSymbols),
            };
            let info = dwarf::read(&sections, elf.little_endian, elf.arch, &limits);
            if let Some(relocated) = &elf.relocated {
                relocations = json!({
                    "layout_version": elf_rel::LAYOUT_VERSION,
                    "applied": relocated.applied,
                    "not_applied": relocated.unresolved,
                });
                if relocated.unresolved != 0 {
                    relocations["examples"] = json!(relocated.examples);
                }
            }
            (info, file_identity, elf.problems)
        } else {
            return Ok(json!({
                "status": "unsupported",
                "binary_id": session.binary_id,
                "path": path_shown,
                "message": "the file is neither a PDB (MSF 7.0) nor an ELF with DWARF; Mach-O dSYM bundles and other formats are not read",
            }));
        };
        if stamp(&debug_source)? != before {
            return Ok(json!({
                "status": "failed",
                "binary_id": session.binary_id,
                "path": path_shown,
                "message": "the file was written to while it was read; nothing was imported",
            }));
        }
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
    let stored = annotations::load_stored(session.root, session.binary_id)?;
    let set = annotations::shown(session.root, session.binary_id, stored.clone());
    let forced = identity_check["result"] == "forced";
    let removed = match request.again {
        Some(earlier) => {
            let own = writer.author.as_deref();
            annotations::removed_since(session.root, session.binary_id, &set, earlier, own)?
        }
        None => HashSet::new(),
    };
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
        &removed,
    );
    let whole = extra_problems.is_empty()
        && info.is_whole()
        && !import.truncated
        && import.dropped_count == 0;
    let mut problems: Vec<String> = extra_problems;
    problems.extend(info.problems.iter().cloned());
    problems.extend(import.dropped.iter().cloned());
    problems.truncate(MAX_SHOWN_PROBLEMS);
    let partial =
        info.is_partial() || import.truncated || import.dropped_count > 0 || !problems.is_empty();
    // The stored record names the file, not where it lay on this host (E2):
    // the SHA-256 identifies it, and the operator supplies the path again
    // to read it again. The reply below still shows the path given.
    let mut file_entry = json!({
        "path": stored_file_name(&path_shown),
        "size": size,
        "sha256": sha256,
        "format": info.format,
        "reader": READER,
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
    if !relocations.is_null() {
        file_entry["relocations"] = relocations;
    }
    // What an earlier version read from a relocatable object without its
    // relocations is taken back in the same revision.
    let mut taken_back = Vec::new();
    if object {
        let written: HashSet<(&str, &str)> = import
            .edits
            .iter()
            .map(|edit| (edit.kind(), edit.key()))
            .collect();
        taken_back = unplaced_entries(&stored, |kind, key| {
            written.contains(&(kind, key)) || (kind == store::DEBUG_FILE && key == sha256)
        });
    }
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
    if !taken_back.is_empty() {
        answer["taken_back"] = json!(taken_back.len());
        answer["taken_back_note"] = json!(
            "Entries that an earlier version read from this object's debug information without applying its relocations had wrong names or addresses. They were removed; entries a user or an agent declared were kept."
        );
    }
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
    if import.skipped_removed > 0 {
        answer["skipped_removed"] = json!(import.skipped_removed);
        answer["skipped_removed_note"] = json!(
            "Entries removed after the earlier import of this file stay away; types-load (load_debug_info) imports them again."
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
    let any_taken_back = !taken_back.is_empty();
    for edit in &taken_back {
        edit_sizes.push(edit.key().len() + 64);
    }
    edits.append(&mut taken_back);
    let mut kept = 0;
    if let Some(earlier) = request.again {
        file_entry[AGAIN] = json!(earlier);
        let debug_file = store::debug_ref(&sha256);
        let old = outdated(&set, debug_file, &edits, earlier, writer.author.as_deref());
        let bytes: usize = old.iter().map(|edit| edit.key().len() + 64).sum();
        if whole && import.bytes + bytes <= MAX_IMPORT_BYTES {
            for edit in &old {
                edit_sizes.push(edit.key().len() + 64);
            }
            edits.extend(old);
        } else {
            kept = old.len();
        }
    }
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
    } else if info_format == "pdb" && identity_check["result"] == "match" {
        edits.push(super::symbols::marker(identity_json(&file_identity)));
        edit_sizes.push(256);
    }
    edits.push(Edit::set(store::CONFIG, store::CONFIG_KEY, target.config()));
    edit_sizes.push(256);
    let mut base_options = tools::options(writer);
    if request.again.is_some() {
        let (root, id) = (session.root, session.binary_id);
        base_options.expected_revision = Some(leave_changed(root, id, &set, &sha256, &mut edits)?);
        edit_sizes.resize(edits.len(), 256);
    }
    let removals = edits
        .iter()
        .filter(|edit| matches!(edit, Edit::Remove { .. }));
    // An import that is taken back is counted as that, whole.
    let gone = if any_taken_back { 0 } else { removals.count() };
    let total_est: usize = edit_sizes.iter().sum();
    let applied = if total_est <= MAX_CHUNK_BYTES {
        annotations::apply_owned(session.root, session.binary_id, edits, &base_options)?
    } else {
        // Apply in bounded revision chunks (each <= MAX_CHUNK_BYTES < 64 MiB) so
        // huge DWARF imports persist every struct, compile unit, and function
        // without hitting the single-revision cap.
        let mut last = Applied::Unchanged {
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
                last = annotations::apply_owned(
                    session.root,
                    session.binary_id,
                    batch,
                    &base_options,
                )?;
                match last {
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
                last = annotations::apply_owned(
                    session.root,
                    session.binary_id,
                    batch,
                    &base_options,
                )?;
            }
        }
        last
    };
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
        Applied::Conflict { revision, .. } => {
            if request.again.is_some() {
                let next = forget_attempt(session.root, session.binary_id, &sha256, writer)?;
                answer["reason"] = json!(if next {
                    "the annotations were changed while the debug information was read; the next decompile reads it again"
                } else {
                    "the annotations were changed while the debug information was read"
                });
            }
            ("conflict", *revision)
        }
    };
    answer["status"] = json!(status);
    answer["revision"] = json!(revision);
    answer["total_ms"] = json!(started.elapsed().as_millis() as u64);
    if matches!(applied, Applied::Rejected { .. } | Applied::Conflict { .. }) {
        // The batch is stored whole or not at all.
        answer["imported"] = json!({});
        answer["next"] =
            json!("Nothing of this debug file was stored; what was imported before is unchanged.");
        return Ok(answer);
    }
    for (count, value, note) in [
        (
            OUTDATED_REMOVED,
            gone,
            "signatures and globals of the earlier import were removed: the file, now read whole, has none at their addresses.",
        ),
        (
            OUTDATED_KEPT,
            kept,
            "signatures and globals of the earlier import are not in this reading, which did not cover the whole file; they stay and may be wrong.",
        ),
    ] {
        if value > 0 {
            answer[count] = json!(value);
            answer[format!("{count}_note")] = json!(format!("{value} {note}"));
        }
    }
    answer["next"] = json!(
        "decompile now shows the debug file's names, prototypes, locals and field accesses where they match exactly; types lists what was imported; remove_types with debug_file removes it."
    );
    Ok(answer)
}

/// Where the layout at `path` put the sections of the relocatable object
/// `object`; None when the binary is not one.
fn object_layout(
    object: &CachedFile,
    path: Option<&Path>,
) -> Result<Option<elf_rel::dwarf::Layout>> {
    let Some(path) = path.filter(|_| is_relocatable(object)) else {
        return Ok(None);
    };
    let image = open_cached(path)?;
    elf_rel::dwarf::Layout::read(object, &image).map(Some)
}

/// The debug files recorded for a relocatable object whose names and
/// addresses are not those of its layout: 0.2.4 read the DWARF of an object
/// without applying its relocations and recorded nothing about them.
pub(super) fn unplaced_files(
    set: &annotations::AnnotationSet,
) -> impl Iterator<Item = (&str, &Value)> {
    set.kind(store::DEBUG_FILE)
        .map(|(sha256, entry)| (sha256, &entry.value))
        .filter(|(_, value)| {
            value["format"] == "dwarf"
                && value["relocations"]["layout_version"] != elf_rel::LAYOUT_VERSION
        })
}

/// Edits that remove the [`unplaced_files`] and what was read from them,
/// except the entries `keep` names. What a user or an agent stated is not
/// from a debug file and stays.
pub(super) fn unplaced_entries(
    set: &annotations::AnnotationSet,
    keep: impl Fn(&str, &str) -> bool,
) -> Vec<Edit> {
    let files: HashSet<&str> = unplaced_files(set)
        .map(|(sha256, _)| store::debug_ref(sha256))
        .collect();
    if files.is_empty() {
        return Vec::new();
    }
    let from_them = |kind: &str, key: &str, value: &Value| match kind {
        store::DEBUG_FILE => files.contains(store::debug_ref(key)),
        _ => {
            value["source"] == store::DEBUG_INFO
                && value["debug_file"]
                    .as_str()
                    .is_some_and(|file| files.contains(store::debug_ref(file)))
        }
    };
    store::KINDS
        .into_iter()
        .filter(|kind| *kind != store::CONFIG)
        .flat_map(|kind| set.kind(kind).map(move |(key, entry)| (kind, key, entry)))
        .filter(|(kind, key, entry)| from_them(kind, key, &entry.value) && !keep(kind, key))
        .map(|(kind, key, _)| Edit::remove(kind, key))
        .collect()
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
mod changed_meanwhile_tests {
    use super::*;
    use crate::strings::{fixtures, import_fixture};

    /// A store whose debug file "file" an earlier version imported, with the
    /// entries `a` to `d`.
    fn imported(name: &str) -> (fixtures::Scratch, String) {
        let scratch = fixtures::Scratch::new(name);
        let id = import_fixture(&scratch.0, &fixtures::elf64());
        let entries = ["a", "b", "c", "d"].map(|key| Edit::set(store::SIGNATURE, key, "old"));
        let record = Edit::set(store::DEBUG_FILE, "file", json!({"format": "dwarf"}));
        write(&scratch.0, &id, &[&entries[..], &[record]].concat());
        (scratch, id)
    }

    fn write(root: &Path, id: &str, edits: &[Edit]) {
        let applied = annotations::apply(root, id, edits, &Default::default()).unwrap();
        assert!(matches!(applied, Applied::Applied { .. }), "{applied:?}");
    }

    /// What a second reading writes: `new` everywhere, and `d` is gone.
    fn reading() -> Vec<Edit> {
        let mut edits = ["a", "b", "c", "e"]
            .map(|key| Edit::set(store::SIGNATURE, key, "new"))
            .to_vec();
        edits.push(Edit::remove(store::SIGNATURE, "d"));
        edits.push(Edit::set(
            store::DEBUG_FILE,
            "file",
            json!({"reader": READER}),
        ));
        edits
    }

    fn apply(
        root: &Path,
        id: &str,
        set: &annotations::AnnotationSet,
        between: impl FnOnce(),
    ) -> Applied {
        let mut edits = reading();
        between();
        let revision = leave_changed(root, id, set, "file", &mut edits).unwrap();
        let options = annotations::WriteOptions {
            expected_revision: Some(revision),
            ..Default::default()
        };
        annotations::apply_owned(root, id, edits, &options).unwrap()
    }

    #[test]
    fn what_was_written_while_a_file_was_read_again_stays() {
        let (scratch, id) = imported("changed-meanwhile");
        let (root, id) = (&*scratch.0, id.as_str());
        let set = annotations::load_stored(root, id).unwrap();
        let applied = apply(root, id, &set, || {
            write(
                root,
                id,
                &[
                    Edit::set(store::SIGNATURE, "a", "ours"),
                    Edit::remove(store::SIGNATURE, "b"),
                    Edit::set(store::SIGNATURE, "d", "ours"),
                ],
            );
        });
        assert!(matches!(applied, Applied::Applied { .. }), "{applied:?}");
        let set = annotations::load_stored(root, id).unwrap();
        let value = |key| Some(set.get(store::SIGNATURE, key)?.value.clone());
        let expected = [
            ("a", Some(json!("ours"))),
            ("b", None),
            ("c", Some(json!("new"))),
            ("d", Some(json!("ours"))),
            ("e", Some(json!("new"))),
        ];
        for (key, expected) in expected {
            assert_eq!(value(key), expected, "{key}");
        }
    }

    /// Somebody removed the import or loaded the file while it was read.
    #[test]
    fn a_reading_writes_nothing_when_the_record_of_its_file_changed() {
        for (name, change) in [
            ("record-removed", Edit::remove(store::DEBUG_FILE, "file")),
            (
                "record-changed",
                Edit::set(store::DEBUG_FILE, "file", json!({"loaded": true})),
            ),
        ] {
            let (scratch, id) = imported(name);
            let (root, id) = (&*scratch.0, id.as_str());
            let set = annotations::load_stored(root, id).unwrap();
            let applied = apply(root, id, &set, || write(root, id, &[change]));
            assert!(matches!(applied, Applied::Conflict { .. }), "{applied:?}");
            let set = annotations::load_stored(root, id).unwrap();
            let entry = set.get(store::SIGNATURE, "c").unwrap();
            assert_eq!(entry.value, json!("old"), "{name}");
        }
    }

    #[test]
    fn an_attempt_that_stored_nothing_is_made_again() {
        let (scratch, id) = imported("attempt-forgotten");
        let (root, id) = (&*scratch.0, id.as_str());
        let writer = Writer {
            by: annotations::Source::Agent,
            author: None,
            expected_revision: None,
        };
        let mark = || attempt(&annotations::load_stored(root, id).unwrap(), "file");
        let forget = || forget_attempt(root, id, "file", &writer).unwrap();
        assert!(!forget(), "no attempt was made");
        let (edit, first) = mark().unwrap();
        write(root, id, &[edit]);
        assert!(mark().is_none());
        assert!(forget());
        // The next one keeps the revision of the import.
        assert_eq!(mark().unwrap().1, first);
        write(root, id, &[Edit::remove(store::DEBUG_FILE, "file")]);
        assert!(!forget());
        assert!(mark().is_none(), "it is not brought back");
    }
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

    fn object_fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/object_dwarf")
            .join(name)
    }

    /// A compressed section of a relocatable object is expanded and then
    /// relocated: its rows count bytes of the expanded section.
    #[test]
    fn compressed_sections_of_an_object_are_expanded_and_then_relocated() {
        let read = |name: &str| -> HashMap<&'static str, Vec<u8>> {
            let path = object_fixture(name);
            let image = elf_rel::layout(&fs::read(&path).unwrap(), &"0".repeat(64)).unwrap();
            let mut source = open(&path).unwrap();
            let data = cached(&source, &path).unwrap();
            let layout = elf_rel::dwarf::Layout::read(&data, &image.bytes[..]).unwrap();
            let elf = relocated_dwarf(&data, &mut source, Some(&layout)).unwrap();
            assert!(elf.problems.is_empty(), "{name}: {:?}", elf.problems);
            elf.sections
                .into_iter()
                .map(|(name, bytes)| (name, bytes.into_owned()))
                .collect()
        };
        let plain = read("pair-x86_64.o");
        assert!(plain.contains_key(".debug_info") && plain.contains_key(".debug_str"));
        assert_eq!(read("compressed-x86_64.o"), plain);
    }

    /// Hash, sections and relocation rows come from one open file: another
    /// file at its path changes none of them, and a write to the file itself
    /// is noticed.
    #[test]
    fn a_replaced_file_is_not_read_and_a_changed_one_is_noticed() {
        let folder = std::env::temp_dir().join(format!("zword-onehandle-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let (path, aside) = (folder.join("object.o"), folder.join("aside.o"));
        let (first, second) = (
            object_fixture("one-x86_64.o"),
            object_fixture("pair-x86_64.o"),
        );
        let sections = |file: &mut fs::File, path: &Path| -> HashMap<&'static str, Vec<u8>> {
            let data = cached(file, path).unwrap();
            let elf = relocated_dwarf(&data, file, None).unwrap();
            elf.sections
                .into_iter()
                .map(|(name, bytes)| (name, bytes.into_owned()))
                .collect()
        };
        fs::copy(&first, &path).unwrap();
        let mut file = open(&path).unwrap();
        let before = stamp(&file).unwrap();
        let whole = sections(&mut file, &path);
        fs::rename(&path, &aside).unwrap();
        fs::copy(&second, &path).unwrap();
        assert_eq!(
            digest_file(&mut file, &path).unwrap().0,
            hex(&Sha256::digest(fs::read(&first).unwrap()))
        );
        assert_eq!(sections(&mut file, &path), whole);
        assert_ne!(sections(&mut open(&path).unwrap(), &path), whole);
        assert_eq!(stamp(&file).unwrap(), before);
        // Written in place, with the same length.
        let writer = fs::OpenOptions::new().write(true).open(&aside).unwrap();
        writer.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        assert_ne!(stamp(&file).unwrap(), before);
        drop((writer, file));
        fs::remove_file(&path).unwrap();
        fs::remove_file(&aside).unwrap();
        fs::remove_dir(&folder).unwrap();
    }

    /// The size a compressed section claims is checked before anything is
    /// reserved for it, and nothing is read from the section.
    #[test]
    fn a_compressed_section_of_an_object_that_claims_too_much_is_not_read() {
        let whole = fs::read(object_fixture("compressed-x86_64.o")).unwrap();
        let range = object::File::parse(&whole[..])
            .unwrap()
            .section_by_name(".debug_info")
            .unwrap()
            .compressed_file_range()
            .unwrap();
        // The compressed bytes follow the header: type, reserved, size, align.
        let size = range.offset as usize - 16;
        let folder = std::env::temp_dir().join(format!("zword-objdwarf-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        for claimed in [MAX_SECTION_BYTES + 1, MAX_SECTION_BYTES] {
            let mut damaged = whole.clone();
            damaged[size..size + 8].copy_from_slice(&claimed.to_le_bytes());
            let path = folder.join(format!("{claimed}.o"));
            fs::write(&path, &damaged).unwrap();
            let mut source = open(&path).unwrap();
            let data = cached(&source, &path).unwrap();
            let elf = relocated_dwarf(&data, &mut source, None).unwrap();
            assert!(!elf.sections.contains_key(".debug_info"));
            assert!(
                elf.problems.iter().any(|text| text.contains(".debug_info")),
                "{:?}",
                elf.problems
            );
            drop(elf);
            drop((data, source));
            fs::remove_file(&path).unwrap();
        }
        fs::remove_dir(&folder).unwrap();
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
            &HashSet::new(),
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
            &HashSet::new(),
        );
        assert_eq!(written(&replaced).len(), 2);
        let matched_import = convert(
            &mut info.clone(),
            &Abi::SYSV_X86_64,
            &other,
            &set,
            false,
            false,
            &HashSet::new(),
        );
        let rows = written(&matched_import);
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|(_, value)| value["forced"].is_null() && value["layout"] == "observed")
        );
    }

    /// The record of an exception filter has no type, and the parameters in
    /// it are those of the function around it.
    #[test]
    fn a_function_without_a_type_is_stored_by_its_name() {
        use crate::types::model::{Abi, Function, Signature, Ty, Variable};
        let int = || Ty::Base {
            name: "int".into(),
            size: 4,
            encoding: crate::types::model::Encoding::Signed,
        };
        let stored = |reason: &str| {
            let variable = |name: &str, offset| Variable {
                name: name.into(),
                ty: int(),
                location: Location::Frame {
                    base: "rsp".into(),
                    offset,
                },
            };
            let mut info = DebugInfo {
                format: "pdb",
                functions: vec![Function {
                    name: "read$filt$0".into(),
                    linkage_name: None,
                    low: 0x1000,
                    high: Some(0x1010),
                    signature: Signature {
                        ret: Some(Ty::Unknown {
                            reason: reason.into(),
                            size: None,
                        }),
                        params: vec![("fd".into(), int())],
                        ..Default::default()
                    },
                    params: vec![variable("fd", 8)],
                    reordered: false,
                    name_only: false,
                    locals: vec![variable("count", 0x20)],
                    external: false,
                    rust: false,
                    c: false,
                    go: false,
                    source_file: None,
                    decl_line: None,
                    compile_unit: None,
                }],
                ..Default::default()
            };
            let import = convert(
                &mut info,
                &Abi::WIN64,
                &"a".repeat(16),
                &annotations::AnnotationSet::default(),
                false,
                false,
                &HashSet::new(),
            );
            let Some(Edit::Set { value, .. }) = import.edits.first() else {
                panic!("nothing was stored");
            };
            store::unpack(value).into_owned()
        };
        let value = stored(NO_FUNCTION_TYPE);
        assert_eq!(value["name"], "read$filt$0");
        assert_eq!(value["name_only"], true, "{value}");
        for key in ["params", "slots", "locals_count", "return"] {
            assert!(value[key].is_null(), "{key}: {value}");
        }
        // The record of a type that is not read has its own variables.
        let value = stored("type 0x1234 is not a procedure type");
        assert_eq!(value["params"][0]["name"], "fd", "{value}");
        assert_eq!(value["locals_count"], 1, "{value}");
    }

    /// A structure whose value fits an entry and whose packed form does not
    /// made the store refuse the whole import (python313.dll has one).
    #[test]
    fn an_entry_is_measured_as_it_is_stored() {
        use crate::types::model::{Abi, DefKind, Encoding, Field, Ty, TypeDef};
        let set = annotations::AnnotationSet::default();
        let int = Ty::Base {
            name: "int".into(),
            size: 4,
            encoding: Encoding::Signed,
        };
        let mut only_unpacked = 0;
        for fields in (300..1500).step_by(20) {
            let mut large = TypeDef::new(DefKind::Struct, "Large");
            large.size = Some(fields * 4);
            large.fields = (0..fields)
                .map(|index| Field {
                    name: format!("member_{index}"),
                    ty: int.clone(),
                    offset: index * 4,
                    bits: None,
                })
                .collect();
            let mut info = DebugInfo {
                types: vec![large, TypeDef::new(DefKind::Struct, "Small")],
                ..Default::default()
            };
            let import = convert(
                &mut info,
                &Abi::SYSV_X86_64,
                &"a".repeat(16),
                &set,
                false,
                false,
                &HashSet::new(),
            );
            let mut total = 0;
            for edit in &import.edits {
                let Edit::Set { key, value, .. } = edit else {
                    unreachable!("an import only sets entries");
                };
                let stored = annotations::json_size(value).unwrap();
                assert!(
                    stored <= annotations::MAX_VALUE_BYTES,
                    "{key} with {fields} fields is stored in {stored} bytes"
                );
                total += stored + key.len();
                let unpacked = annotations::json_size(&*store::unpack(value)).unwrap();
                only_unpacked += usize::from(import.slimmed > 0 && unpacked <= SLIM_VALUE_BYTES);
            }
            assert!(import.bytes >= total, "{} < {total}", import.bytes);
            // The entry beside it is imported whatever becomes of the large one.
            assert!(import.edits.iter().any(|edit| edit.key() == "Small"));
            assert_eq!(import.edits.len() + import.dropped_count, 2);
        }
        assert!(only_unpacked > 0, "no size reached the bound");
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
            again: None,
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
