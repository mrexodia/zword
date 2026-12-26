//! Moving work between zword and IDA or Ghidra (batch 10, item 8).
//!
//! Import reads the documented text interchange formats of the other tools
//! (IDA's IDC and MAP files, Ghidra's XML export, `nm`-style symbol lists,
//! CSV) with bounded readers of this module, places their addresses in the
//! binary's image, checks that the file belongs to the binary, and stores
//! what it read as saved annotations ([`crate::annotations`]) in one atomic
//! revision. A function prototype whose every type is known is also saved
//! as a `type.function_signature` with `source: "imported"` ([`promote`]),
//! so `decompile` applies it at read time and says where it came from; the
//! others stay text and are counted. Export renders the saved annotations as a ready-to-run
//! IDAPython or Ghidra script, a MAP file, a symbol list or CSV. No IDA or
//! Ghidra database is read, nothing read is executed, and zword runs
//! nothing it writes.

#[cfg(feature = "cli")]
pub mod cli;
pub mod export;
pub mod ghidra_xml;
pub mod idc;
pub mod map;
pub mod model;
pub mod promote;
pub mod symbols;
pub mod xml;

#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
    time::SystemTime,
};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use self::{
    model::{Address, Format, Item, Parsed, Place, Skips},
    promote::{FileTypes, Promoter},
};
use crate::{
    annotations::{
        self, ADDRESS_COMMENT, Applied, Edit, FUNCTION_COMMENT, FUNCTION_NAME, GLOBAL_NAME,
        MAX_COMMENT_BYTES, address_key, tools::Writer,
    },
    function_index::{FunctionIndex, NameKind},
    nav_format::{self, Details, Layout, Opened},
    onecall::{Session, hex},
    pe_resource_links, store,
    types::{model::DefKind, store as type_store},
};

/// A function prototype another tool states: `{"c", "from"}`.
pub const PROTOTYPE: &str = "interop.prototype";
/// A type another tool applied to data: `{"c", "from"}`.
pub const DATA_TYPE: &str = "interop.data_type";
/// A structure or union definition, keyed by name.
pub const STRUCT: &str = "interop.struct";
/// A function start another tool declares and zword's index lacks.
pub const FUNCTION: &str = "interop.function";
/// One import: its file, format, address mapping and counts.
pub const ORIGIN: &str = "interop.origin";

/// Bytes of an import file.
pub const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Bytes of inline text an MCP call may pass.
pub const MAX_INLINE_BYTES: usize = 4 * 1024 * 1024;
/// Bytes of a type declaration kept.
const MAX_TYPE_BYTES: usize = 4096;
/// Observed names compared before a disagreement refuses an import.
const MIN_COMPARED_NAMES: u64 = 8;
/// Times a batch is retried without the edits the store refused.
const MAX_APPLY_ROUNDS: usize = 3;
/// Bytes of one path-cache record read to find the input's file name.
const MAX_PATH_RECORD_BYTES: u64 = 16 * 1024;
/// Path-cache records examined for the input's file name.
const MAX_PATH_RECORDS: usize = 65_536;
/// Bytes of path-cache records read for the input's file name.
const MAX_PATH_CACHE_BYTES: u64 = 8 * 1024 * 1024;

/// The binary's image as an import or export places addresses in it.
pub struct ImageFacts {
    pub format: &'static str,
    pub base: u64,
    /// Loaded sections with addresses: (name, address, size), in header
    /// order. Map segment numbers count these from 1.
    pub sections: Vec<(String, u64, u64)>,
    /// The span of every loaded byte, page-rounded.
    pub span: Option<(u64, u64)>,
}

impl ImageFacts {
    pub fn contains(&self, address: u64) -> bool {
        // The span holds zero-fill tails (.bss) the file sections omit.
        self.span
            .is_some_and(|(start, end)| address >= start && address < end)
    }

    /// The section holding `address`, or for a zero-fill address (.bss)
    /// inside the image the nearest section below it: a map offset may run
    /// past a section's file bytes.
    pub fn section_of(&self, address: u64) -> Option<(usize, &(String, u64, u64))> {
        self.sections
            .iter()
            .enumerate()
            .find(|(_, (_, start, size))| address >= *start && address - start < (*size).max(1))
            .or_else(|| {
                self.contains(address)
                    .then(|| {
                        self.sections
                            .iter()
                            .enumerate()
                            .filter(|(_, (_, start, _))| *start <= address)
                            .max_by_key(|(_, (_, start, _))| *start)
                    })
                    .flatten()
            })
    }
}

fn pe_image_base(source: &mut nav_format::Source) -> Result<u64> {
    let header = source.read(0, 0x40)?;
    let pe = u32::from_le_bytes(header[0x3c..0x40].try_into()?) as u64;
    let optional = source.read(pe + 24, 32)?;
    Ok(match u16::from_le_bytes([optional[0], optional[1]]) {
        0x10b => u32::from_le_bytes(optional[28..32].try_into()?) as u64,
        0x20b => u64::from_le_bytes(optional[24..32].try_into()?),
        magic => bail!("unsupported PE optional header magic {magic:#x}"),
    })
}

/// Read the image's base and sections from its headers (bounded readers;
/// the file is not loaded). `Ok(None)` for inputs without a native layout.
pub fn image_facts(
    root: &Path,
    binary_id: &str,
) -> Result<std::result::Result<ImageFacts, String>> {
    let snapshot = store::open_snapshot(root, binary_id)?;
    let mut source = match nav_format::open(root, &snapshot)? {
        Opened::Image(source, _) => source,
        Opened::Unsupported(message) => return Ok(Err(message)),
    };
    let layout: Layout = match nav_format::parse(&mut source) {
        Ok(Some(layout)) => layout,
        Ok(None) => {
            return Ok(Err(
                "the input is not an ELF, PE or thin Mach-O image, so it has no image base or sections"
                    .to_owned(),
            ));
        }
        Err(error) => {
            return Ok(Err(format!(
                "the header tables could not be read: {error:#}"
            )));
        }
    };
    let loaded: Vec<&nav_format::Region> = layout
        .segments
        .iter()
        .chain(layout.sections.iter())
        .filter(|region| region.loaded && region.address.is_some())
        .collect();
    let base = match &layout.details {
        Details::Pe => pe_image_base(&mut source)?,
        Details::Elf(elf) if elf.relocatable => 0,
        Details::Elf(_) => {
            loaded
                .iter()
                .filter_map(|region| region.address)
                .min()
                .unwrap_or(0)
                & !0xfff
        }
        Details::Gba | Details::Dos => loaded
            .iter()
            .filter_map(|region| region.address)
            .min()
            .unwrap_or(0),
        Details::Mach(_) => layout
            .segments
            .iter()
            .find(|segment| segment.name == "__TEXT")
            .and_then(|segment| segment.address)
            .or_else(|| loaded.iter().filter_map(|region| region.address).min())
            .unwrap_or(0),
    };
    let sections = layout
        .sections
        .iter()
        .filter(|section| section.loaded)
        .filter_map(|section| Some((section.name.clone(), section.address?, section.file_size)))
        .take(65_536)
        .collect();
    let start = loaded.iter().filter_map(|region| region.address).min();
    let end = loaded
        .iter()
        .filter_map(|region| region.address?.checked_add(region.file_size))
        .max();
    // Zero-fill tails (.bss, PE virtual size past the raw size) are not in
    // the file regions: allow 16 MiB past the last file-backed byte.
    let span = start
        .zip(end)
        .map(|(start, end)| (start & !0xfff, end.saturating_add(16 << 20)));
    let span = match &layout.details {
        // PE: headers are mapped at the base.
        Details::Pe => span.map(|(start, end)| (start.min(base), end)),
        _ => span,
    };
    Ok(Ok(ImageFacts {
        format: layout.format,
        base,
        sections,
        span,
    }))
}

/// Guess the format from the first bytes of the file.
pub fn detect(head: &[u8]) -> Option<Format> {
    let text = String::from_utf8_lossy(head);
    let text = text.trim_start_matches('\u{feff}').trim_start();
    if text.starts_with("<?xml")
        || text.starts_with("<PROGRAM")
        || text.starts_with("<!DOCTYPE PROGRAM")
    {
        return Some(Format::GhidraXml);
    }
    if text.contains("Publics by Value") || text.contains("Preferred load address is") {
        return Some(Format::Map);
    }
    let idc_markers = [
        "#include <idc.idc>",
        "static main(",
        "set_name",
        "MakeName",
        "set_cmt",
        "MakeComm",
        "add_func",
        "MakeFunction",
        "SetType",
    ];
    if idc_markers.iter().any(|marker| {
        text.contains(&format!("{marker}")) && (text.contains(");") || text.contains("{"))
    }) {
        return Some(Format::Idc);
    }
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .take(32)
        .collect();
    if lines.is_empty() {
        return None;
    }
    if lines[0].to_ascii_lowercase().contains("address")
        || lines[0].to_ascii_lowercase().contains("location")
        || lines.iter().all(|line| line.contains(','))
    {
        return Some(Format::Csv);
    }
    let nm_like = lines.iter().filter(|line| {
        let mut fields = line.split_whitespace();
        match (fields.next(), fields.next(), fields.next()) {
            (Some(address), Some(kind), Some(_)) => {
                model::parse_hex(address).is_some()
                    && (kind.len() == 1 || model::parse_hex(kind).is_some())
            }
            (Some(kind), Some(_), None) => kind.eq_ignore_ascii_case("u"),
            _ => false,
        }
    });
    if nm_like.count() * 2 >= lines.len() {
        return Some(Format::Symbols);
    }
    None
}

/// Read a file of a known format, keeping the program name a Ghidra export
/// states (no other format has one).
fn parse_stating(format: Format, input: impl Read, limit: u64) -> Result<(Parsed, Option<String>)> {
    let mut parsed = Parsed::default();
    let stated_name = match format {
        Format::Idc => {
            idc::read(input, limit, &mut parsed)?;
            None
        }
        Format::Map => {
            map::read(input, limit, &mut parsed)?;
            None
        }
        Format::GhidraXml => ghidra_xml::read_stating(input, limit, &mut parsed)?,
        Format::Symbols => {
            symbols::read_nm(input, limit, &mut parsed)?;
            None
        }
        Format::Csv => {
            symbols::read_csv(input, limit, &mut parsed)?;
            None
        }
        Format::IdaPython | Format::GhidraScript => {
            bail!(
                "{} is an export format; import reads idc, map, ghidra_xml, symbols or csv",
                format.id()
            )
        }
    };
    Ok((parsed, stated_name))
}

/// Read a file of a known format.
pub fn parse(format: Format, input: impl Read, limit: u64) -> Result<Parsed> {
    Ok(parse_stating(format, input, limit)?.0)
}

/// Names another tool makes itself, which zword makes its own way.
pub fn is_generated(name: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sub_",
        "loc_",
        "locret_",
        "byte_",
        "word_",
        "dword_",
        "qword_",
        "xmmword_",
        "ymmword_",
        "tbyte_",
        "off_",
        "unk_",
        "asc_",
        "stru_",
        "algn_",
        "flt_",
        "dbl_",
        "seg_",
        "nullsub_",
        "def_",
        "jpt_",
        "j_sub_",
        "FUN_",
        "DAT_",
        "LAB_",
        "PTR_",
        "SUB_",
        "thunk_FUN_",
        "switchD_",
        "caseD_",
        "s_",
        "u_",
        "BYTE_",
        "WORD_",
        "DWORD_",
        "QWORD_",
        "UNK_",
        "OFF_",
        "EXT_",
        "Ordinal_",
    ];
    let digits = |rest: &str| {
        !rest.is_empty()
            && rest
                .split(['_', '.', '@'])
                .next()
                .is_some_and(|head| !head.is_empty() && head.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    PREFIXES.iter().any(|prefix| {
        name.strip_prefix(prefix).is_some_and(|rest| {
            // Ghidra string labels (`s_Hello_00401000`) end in an address.
            if matches!(*prefix, "s_" | "u_") {
                return rest.rsplit('_').next().is_some_and(|tail| {
                    tail.len() >= 8 && tail.bytes().all(|b| b.is_ascii_hexdigit())
                });
            }
            digits(rest) || *prefix == "Ordinal_"
        })
    })
}

/// Who an import is: format and file.
#[derive(Debug, Clone)]
pub struct Origin {
    pub format: Format,
    pub detected: bool,
    pub file_name: String,
    /// The program name a Ghidra XML export states in its root element.
    pub stated_name: Option<String>,
    pub size: u64,
    pub sha256: String,
}

impl Origin {
    pub fn author(&self) -> String {
        format!("import:{}:{}", self.format.id(), &self.sha256[..16])
    }
}

/// What an import does with the function prototypes it reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TypesMode {
    /// Keep the text and also save every prototype whose types are all
    /// known as a `type.function_signature` with `source: "imported"`.
    #[default]
    Apply,
    /// Keep the text only.
    Text,
}

impl std::str::FromStr for TypesMode {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "apply" => Ok(Self::Apply),
            "text" => Ok(Self::Text),
            _ => bail!("types must be apply or text, not {text}"),
        }
    }
}

/// How an import is done.
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub types: TypesMode,
    pub format: Option<Format>,
    pub dry_run: bool,
    /// The base the file's addresses assume, overriding the file's own.
    pub image_base: Option<u64>,
    pub overwrite: bool,
    pub allow_other_binary: bool,
    /// Keep names equal to the image's own names for that address.
    pub keep_observed: bool,
    pub writer: Writer,
}

/// The source of an import: a file on disk or text.
pub enum Input<'a> {
    File(&'a Path),
    /// Read from a pinned descriptor path while retaining the admitted file's
    /// original name in the durable origin record.
    PinnedFile {
        path: &'a Path,
        file_name: &'a str,
    },
    Text {
        name: &'a str,
        bytes: &'a [u8],
    },
}

fn file_digest(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    file.seek(SeekFrom::Start(0))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    if metadata.len() > MAX_FILE_BYTES {
        bail!(
            "{} holds {} bytes; an import reads at most {MAX_FILE_BYTES}",
            path.display(),
            metadata.len()
        );
    }
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut size = 0u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        size += read as u64;
        if size > MAX_FILE_BYTES {
            bail!(
                "{} grew past {MAX_FILE_BYTES} bytes while it was read",
                path.display()
            );
        }
        hasher.update(&buffer[..read]);
    }
    Ok((size, format!("{:x}", hasher.finalize())))
}

/// Read and parse the input. Returns the origin and what was read.
pub fn read_input(input: &Input<'_>, format: Option<Format>) -> Result<(Origin, Parsed)> {
    match input {
        Input::File(path) | Input::PinnedFile { path, .. } => {
            let (size, sha256) = file_digest(path)?;
            let mut file = File::open(path)?;
            file.seek(SeekFrom::Start(0))?;
            let mut head = vec![0u8; 64 * 1024];
            let mut filled = 0;
            while filled < head.len() {
                let read = file.read(&mut head[filled..])?;
                if read == 0 {
                    break;
                }
                filled += read;
            }
            head.truncate(filled);
            let (format, detected) = match format {
                Some(format) => (format, false),
                None => (
                    detect(&head).context(
                        "the format was not recognized: pass format (idc, map, ghidra_xml, symbols or csv)",
                    )?,
                    true,
                ),
            };
            file.seek(SeekFrom::Start(0))?;
            let (parsed, stated_name) = parse_stating(format, file, size)?;
            let file_name = match input {
                Input::PinnedFile { file_name, .. } => file_name.chars().take(256).collect(),
                _ => path
                    .file_name()
                    .map(|name| name.to_string_lossy().chars().take(256).collect())
                    .unwrap_or_default(),
            };
            Ok((
                Origin {
                    format,
                    detected,
                    file_name,
                    stated_name,
                    size,
                    sha256,
                },
                parsed,
            ))
        }
        Input::Text { name, bytes } => {
            if bytes.len() as u64 > MAX_FILE_BYTES {
                bail!("the text exceeds {MAX_FILE_BYTES} bytes");
            }
            let (format, detected) = match format {
                Some(format) => (format, false),
                None => (
                    detect(&bytes[..bytes.len().min(64 * 1024)]).context(
                        "the format was not recognized: pass format (idc, map, ghidra_xml, symbols or csv)",
                    )?,
                    true,
                ),
            };
            let (parsed, stated_name) = parse_stating(format, *bytes, MAX_FILE_BYTES)?;
            Ok((
                Origin {
                    format,
                    detected,
                    file_name: name.chars().take(256).collect(),
                    stated_name,
                    size: bytes.len() as u64,
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                },
                parsed,
            ))
        }
    }
}

/// Names the image's tables give each address (export, symbol, import).
fn observed_names(index: &FunctionIndex) -> HashMap<u64, Vec<(&str, Option<&str>)>> {
    let mut names: HashMap<u64, Vec<(&str, Option<&str>)>> = HashMap::new();
    for ordinal in 0..index.name_count() {
        let name = index.name(ordinal);
        if name.inferred_from.is_some() {
            continue;
        }
        let detail = (name.kind != NameKind::Import)
            .then_some(name.detail)
            .flatten();
        let list = names.entry(name.address).or_default();
        if list.len() < 8 {
            list.push((name.name, detail));
        }
    }
    names
}

/// Forms of a name compared across tools: as written, without one leading
/// underscore, without a namespace or a `@N` suffix.
fn name_forms(name: &str) -> [String; 3] {
    let plain = name.strip_prefix('_').unwrap_or(name);
    let last = name.rsplit("::").next().unwrap_or(name);
    let last = last.split('@').next().unwrap_or(last);
    [
        name.to_owned(),
        plain.to_owned(),
        last.strip_prefix('_').unwrap_or(last).to_owned(),
    ]
}

fn names_agree(imported: &str, observed: &[(&str, Option<&str>)]) -> bool {
    let wanted = name_forms(imported);
    observed.iter().any(|(name, detail)| {
        let forms = name_forms(name);
        forms.iter().any(|form| wanted.contains(form))
            || detail.is_some_and(|detail| wanted.iter().any(|form| form == detail))
    })
}

/// The form of a program or input file name compared with the other: its
/// last path component, lowercased, without a `.exe`, `.dll` or `.bin`
/// extension. `None` when nothing is left.
fn program_name_form(name: &str) -> Option<String> {
    let name = name.rsplit(['/', '\\']).next().unwrap_or(name).trim();
    let lower = name.to_lowercase();
    let stem = [".exe", ".dll", ".bin"]
        .into_iter()
        .find_map(|extension| lower.strip_suffix(extension))
        .unwrap_or(lower.as_str());
    (!stem.is_empty()).then(|| stem.to_owned())
}

/// Whether a file's stated program name names the same program as the
/// input's file name, or `None` when one of them is empty after
/// normalization.
fn program_names_match(stated: &str, input: &str) -> Option<bool> {
    Some(program_name_form(stated)? == program_name_form(input)?)
}

/// What the one-call path cache records of a local file.
#[derive(serde::Deserialize)]
struct PathRecordName {
    #[serde(default)]
    path: String,
    #[serde(default)]
    binary_id: String,
}

/// What the store records of the names this binary was imported under.
#[derive(Default)]
struct InputNames {
    /// The newest recorded name, for the reply.
    newest: Option<String>,
    /// The first recorded name that names the same program, for the reply.
    matched_name: Option<String>,
    /// A recorded name names the same program as the file states.
    matched: bool,
    /// At least one recorded name could be compared with the stated one.
    comparable: bool,
    /// The scan reached a conclusion: a recorded name matched, or every
    /// record was examined. Only then can a non-match refuse the file.
    complete: bool,
}

/// Compare the stated program name with the names the store ties to this
/// binary: the PE resource link record an image's first import from a path
/// kept, and the path cache's records. A binary imported only by content
/// or by ID has neither, so there is nothing to compare.
fn recorded_input_names(root: &Path, binary_id: &str, stated: &str) -> InputNames {
    let loaded = pe_resource_links::load(root, binary_id);
    let pe_name = match &loaded {
        Ok(Some(record)) => record.file_name.as_deref().filter(|name| !name.is_empty()),
        _ => None,
    };
    // The PE record answers with one small read: a match needs no scan.
    if let Some(name) = pe_name
        && program_names_match(stated, name) == Some(true)
    {
        return InputNames {
            newest: Some(name.chars().take(256).collect()),
            matched_name: Some(name.chars().take(256).collect()),
            matched: true,
            comparable: true,
            complete: true,
        };
    }
    let mut evidence = path_recorded_input_names(root, binary_id, stated);
    if let Some(name) = pe_name {
        if evidence.newest.is_none() {
            evidence.newest = Some(name.chars().take(256).collect());
        }
        match program_names_match(stated, name) {
            Some(true) => {
                evidence.comparable = true;
                evidence.matched = true;
                if evidence.matched_name.is_none() {
                    evidence.matched_name = Some(name.chars().take(256).collect());
                }
            }
            Some(false) => evidence.comparable = true,
            None => {}
        }
    }
    if loaded.is_err() {
        // A record the store will not vouch for adds no evidence either
        // way, and leaves the record set incomplete.
        evidence.complete = false;
    }
    evidence
}

/// The names the store's path cache ties to this binary.
fn path_recorded_input_names(root: &Path, binary_id: &str, stated: &str) -> InputNames {
    let mut evidence = InputNames {
        complete: true,
        ..InputNames::default()
    };
    let directory = root.join("path-cache");
    match std::fs::symlink_metadata(&directory) {
        // A binary imported by content has no path cache: no names.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return evidence,
        Err(_) => {
            evidence.complete = false;
            return evidence;
        }
        Ok(metadata) if !metadata.is_dir() || store::is_redirect(&metadata) => {
            evidence.complete = false;
            return evidence;
        }
        Ok(_) => {}
    }
    // The cache holds paths; only read it when the store vouches for the
    // directory (a local store whose directories are private).
    if store::trust::admit_local_cached_directory(root, &directory).is_err() {
        evidence.complete = false;
        return evidence;
    }
    let Ok(entries) = std::fs::read_dir(&directory) else {
        evidence.complete = false;
        return evidence;
    };
    let mut newest: Option<(SystemTime, String)> = None;
    let mut examined = 0usize;
    let mut bytes_read = 0u64;
    for entry in entries {
        if examined == MAX_PATH_RECORDS {
            // Records this scan did not see could name another program.
            evidence.complete = false;
            break;
        }
        examined += 1;
        let Ok(entry) = entry else {
            evidence.complete = false;
            continue;
        };
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        // A record this scan cannot read could be this binary's.
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            evidence.complete = false;
            continue;
        };
        if !metadata.is_file() || store::is_redirect(&metadata) {
            evidence.complete = false;
            continue;
        }
        if metadata.len() > MAX_PATH_RECORD_BYTES {
            evidence.complete = false;
            continue;
        }
        if bytes_read.saturating_add(metadata.len()) > MAX_PATH_CACHE_BYTES {
            // Records past the read bound could name another program.
            evidence.complete = false;
            break;
        }
        bytes_read += metadata.len();
        let Ok(file) = File::open(&path) else {
            evidence.complete = false;
            continue;
        };
        let mut bytes = Vec::new();
        if file
            .take(MAX_PATH_RECORD_BYTES + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() as u64 > MAX_PATH_RECORD_BYTES
        {
            evidence.complete = false;
            continue;
        }
        let Ok(record) = serde_json::from_slice::<PathRecordName>(&bytes) else {
            evidence.complete = false;
            continue;
        };
        if !record.binary_id.eq_ignore_ascii_case(binary_id) {
            continue;
        }
        let Some(name) = Path::new(&record.path)
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
        else {
            continue;
        };
        let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if newest
            .as_ref()
            .is_none_or(|(newest, _)| modified >= *newest)
        {
            newest = Some((modified, name.chars().take(256).collect()));
        }
        // A copy of the same bytes under another name is the same binary.
        match program_names_match(stated, name) {
            Some(true) => {
                evidence.comparable = true;
                evidence.matched = true;
                evidence.matched_name = Some(name.chars().take(256).collect());
                // The match decides the file: later records do not matter.
                break;
            }
            Some(false) => evidence.comparable = true,
            None => {}
        }
    }
    evidence.newest = newest.map(|(_, name)| name);
    evidence
}

/// Clean a comment for the annotation rules: line ends as `\n`, other
/// control characters as spaces, cut to 4,096 bytes at a character
/// boundary. Returns the text and whether it was cleaned and cut.
pub fn clean_comment(text: &str) -> (String, bool, bool) {
    let mut cleaned = false;
    let mut out = String::with_capacity(text.len().min(MAX_COMMENT_BYTES + 4));
    let text = text.replace("\r\n", "\n");
    for c in text.trim().chars() {
        let c = if c.is_control() && c != '\n' && c != '\t' {
            cleaned = true;
            ' '
        } else {
            c
        };
        if out.len() + c.len_utf8() > MAX_COMMENT_BYTES {
            return (out, cleaned, true);
        }
        out.push(c);
    }
    (out, cleaned, false)
}

fn clean_type(text: &str) -> Option<String> {
    let (text, _, cut) = clean_comment(&text.replace('\n', " "));
    (!text.is_empty() && !cut && text.len() <= MAX_TYPE_BYTES).then_some(text)
}

/// A Ghidra or IDA prototype of a function the tool did not name, whose
/// every type is the tool's placeholder: the tool's guess, not work.
fn is_generated_prototype(text: &str) -> bool {
    let name = text
        .split('(')
        .next()
        .and_then(|head| head.split_whitespace().last())
        .unwrap_or("");
    is_generated(name.trim_start_matches('*')) && text.contains("undefined")
}

/// What placing a file's statements in the image gives.
struct Plan {
    edits: Vec<Edit>,
    /// Per annotation kind: entries that would be written.
    written: BTreeMap<String, u64>,
    created: u64,
    changed: u64,
    unchanged: u64,
    skipped: Skips,
    functions_matched: u64,
    functions_new: u64,
    cleaned: u64,
    cut: u64,
    /// Function prototypes stated, and those also saved as signatures.
    prototypes: u64,
    promoted: u64,
    /// Typedefs of the file written for them.
    typedefs: u64,
    /// Earlier imported signatures still present where a new prototype
    /// could only be kept as text. Count addresses once and bound examples.
    retained_imports: u64,
    retained_addresses: Vec<String>,
    /// Names another address already has, stored with a suffix: address
    /// key, the file's name, the name stored.
    renamed: BTreeMap<String, (String, String)>,
}

/// `name_2`, `name_3`, ...: the first that is not `blocked`.
fn suffixed(name: &str, blocked: impl Fn(&str) -> bool) -> String {
    (2u64..)
        .map(|n| format!("{name}_{n}"))
        .find(|candidate| !blocked(candidate))
        .expect("a free suffix")
}

/// What the file and the binary's earlier imports say about type names.
fn file_types(
    parsed: &Parsed,
    current: &annotations::AnnotationSet,
    overwrite_from: Option<Format>,
) -> (FileTypes, HashSet<String>) {
    let mut file = FileTypes {
        typedefs: parsed.typedefs.clone(),
        ..FileTypes::default()
    };
    // A bare name cannot choose between a struct and a union in different
    // namespaces. Remove conflicts only after both sources have been read,
    // so a later declaration cannot silently restore one of the choices.
    let mut conflicts = HashSet::new();
    let mut aggregate = |name: &str, value: &Value| {
        // Ghidra names a type by its last path component.
        let name = name.rsplit('/').next().unwrap_or(name);
        let kind = if value["kind"] == "union" {
            DefKind::Union
        } else {
            DefKind::Struct
        };
        if !name.is_empty() {
            let known = file.aggregates.entry(name.to_owned()).or_insert(kind);
            if *known != kind {
                conflicts.insert(name.to_owned());
            }
        }
    };
    // A valid replacement of the same qualified key removes that old
    // declaration in this revision. A different namespace, a kept entry
    // or an edit the store will refuse still competes for the bare name.
    let mut replaced = HashSet::new();
    for item in &parsed.items {
        if let Item::Struct { name, value } = item {
            aggregate(name, value);
            if let Some(from) = overwrite_from
                && current
                    .get(STRUCT, name)
                    .is_some_and(|old| old.value["kind"] != value["kind"])
            {
                let mut next = value.clone();
                next["from"] = json!(from.id());
                if annotations::validate_edit(&Edit::set(STRUCT, name.as_str(), next)).is_ok() {
                    replaced.insert(name.as_str());
                }
            }
        }
    }
    for (name, entry) in current.kind(STRUCT) {
        if !replaced.contains(name) {
            aggregate(name, &entry.value);
        }
    }
    for name in &conflicts {
        file.aggregates.remove(name);
    }
    (file, conflicts)
}

struct Placement {
    delta: i128,
    facts: Option<ImageFacts>,
    segments: BTreeMap<u32, String>,
}

impl Placement {
    fn place(&self, address: &Address) -> Option<u64> {
        let stated = match address {
            Address::Absolute(address) => *address,
            Address::Segment {
                index,
                name,
                offset,
            } => {
                let facts = self.facts.as_ref()?;
                let by_name = name
                    .as_deref()
                    .or_else(|| self.segments.get(index).map(String::as_str))
                    .and_then(|name| {
                        facts
                            .sections
                            .iter()
                            .find(|(section, _, _)| section == name)
                    });
                let (_, start, _) =
                    by_name.or_else(|| facts.sections.get((*index as usize).checked_sub(1)?))?;
                // A segment-relative address is already in zword's image.
                return start.checked_add(*offset);
            }
        };
        let placed = stated as i128 + self.delta;
        u64::try_from(placed).ok()
    }

    fn inside(&self, address: u64) -> bool {
        self.facts
            .as_ref()
            .is_none_or(|facts| facts.contains(address))
    }
}

/// Import a file into a binary's annotations. The reply is the tool's.
pub fn import(session: &Session<'_>, input: &Input<'_>, options: &ImportOptions) -> Result<Value> {
    let binary_id = session.binary_id;
    let (origin, parsed) = match read_input(input, options.format) {
        Ok(read) => read,
        Err(error) => {
            return Ok(json!({
                "status": "failed",
                "binary_id": binary_id,
                "message": format!("the file could not be read: {error:#}"),
            }));
        }
    };
    if !origin.format.importable() {
        return Ok(json!({"status": "rejected", "binary_id": binary_id,
            "message": format!("{} is an export format", origin.format.id())}));
    }
    let index = match session.function_index()? {
        Ok(index) => Some(index),
        Err(reply) if reply["status"] == "preparing" => return Ok(reply),
        Err(_) => None,
    };
    let facts = image_facts(session.root, binary_id)?;
    // The ABI is needed only to read prototypes as types.
    let has_types = parsed
        .items
        .iter()
        .any(|item| matches!(item, Item::Type { .. }));
    let target = if options.types == TypesMode::Apply && has_types {
        match crate::types::tools::target(session) {
            Ok(Ok(target)) => Ok(promote::Target {
                abi: target.abi,
                platform: target.platform,
                format: target.format,
                architecture: target.architecture,
            }),
            Ok(Err(answer)) => Err(answer["message"]
                .as_str()
                .unwrap_or("the image has no ABI zword lays types out for")
                .to_owned()),
            Err(error) => Err(format!("the image could not be opened: {error:#}")),
        }
    } else {
        Err(String::new())
    };
    import_parsed(
        session.root,
        binary_id,
        index,
        facts,
        origin,
        parsed,
        options,
        target,
    )
}

/// The part of [`import`] after the file is read: testable without a
/// session. `target` is the image's ABI for reading prototypes as types, or
/// why there is none (empty when none was asked for).
#[allow(clippy::too_many_arguments)]
pub fn import_parsed(
    root: &Path,
    binary_id: &str,
    index: Option<Arc<FunctionIndex>>,
    facts: std::result::Result<ImageFacts, String>,
    origin: Origin,
    mut parsed: Parsed,
    options: &ImportOptions,
    target: std::result::Result<promote::Target, String>,
) -> Result<Value> {
    let binary_id = binary_id.to_ascii_lowercase();
    let format_json = json!({"id": origin.format.id(), "detected": origin.detected});
    let origin_json =
        json!({"file_name": origin.file_name, "size": origin.size, "sha256": origin.sha256});
    let facts = match facts {
        Ok(facts) => Some(facts),
        Err(message) if options.image_base.is_some() && options.allow_other_binary => {
            parsed.warn(format!(
                "the image has no layout ({message}); addresses were not checked"
            ));
            None
        }
        Err(message) => {
            return Ok(json!({
                "status": "unsupported",
                "binary_id": binary_id,
                "format": format_json,
                "message": format!("{message}. Pass image_base and allow_other_binary to import without checks."),
            }));
        }
    };
    // Address mapping.
    let zword_base = facts.as_ref().map_or(0, |facts| facts.base);
    let (stated, base_source) = match (options.image_base, parsed.stated_base) {
        (Some(base), _) => (Some(base), "argument"),
        (None, Some(base)) => (Some(base), "stated"),
        (None, None) => (None, "assumed"),
    };
    let delta = stated.map_or(0i128, |stated| zword_base as i128 - stated as i128);
    let placement = Placement {
        delta,
        facts,
        segments: std::mem::take(&mut parsed.segments),
    };
    let addresses = json!({
        "zword_image_base": hex(zword_base),
        "stated_image_base": parsed.stated_base.map(hex),
        "image_base_argument": options.image_base.map(hex),
        "base": base_source,
        "delta": if delta < 0 { format!("-{:#x}", -delta) } else { format!("{delta:#x}") },
        "rebased": delta != 0,
        "note": match (base_source, delta != 0) {
            (_, true) => "Every address of the file was moved by delta (zword's image base minus the base the file states).",
            ("assumed", false) => "The file states no image base: its addresses were taken as zword's.",
            _ => "The file's image base is zword's: addresses were taken as they are.",
        },
    });
    // Verification.
    let recorded = parsed
        .stated_sha256
        .clone()
        .or_else(|| parsed.stated_binary_id.clone());
    let sha_check = match &recorded {
        None => "absent",
        Some(recorded) if recorded.eq_ignore_ascii_case(&binary_id) => "match",
        Some(_) => "mismatch",
    };
    let observed = index.as_deref().map(observed_names).unwrap_or_default();
    let mut in_image = 0u64;
    let mut outside = 0u64;
    let mut compared = 0u64;
    let mut agree = 0u64;
    let mut disagreements = Vec::new();
    for item in &parsed.items {
        let address = match item {
            Item::Name { address, .. }
            | Item::Comment { address, .. }
            | Item::Function { address, .. }
            | Item::Type { address, .. } => address,
            Item::Struct { .. } => continue,
        };
        let Some(placed) = placement.place(address) else {
            outside += 1;
            continue;
        };
        if placement.inside(placed) {
            in_image += 1;
        } else {
            outside += 1;
        }
        if let Item::Name { name, .. } = item
            && !is_generated(name)
            && let Some(known) = observed.get(&placed)
        {
            compared += 1;
            if names_agree(name, known) {
                agree += 1;
            } else if disagreements.len() < model::MAX_EXAMPLES {
                disagreements.push(json!({"address": hex(placed), "file": name, "image": known.iter().map(|(name, _)| *name).collect::<Vec<_>>()}));
            }
        }
    }
    let mut sections_json = Value::Null;
    if !parsed.sections.is_empty()
        && let Some(facts) = &placement.facts
    {
        let mut matched = 0;
        let mut differ = Vec::new();
        for stated in &parsed.sections {
            let placed = placement.place(&Address::Absolute(stated.address));
            let found = facts
                .sections
                .iter()
                .find(|(name, _, _)| *name == stated.name);
            match (placed, found) {
                (Some(placed), Some((_, address, _))) if placed == *address => matched += 1,
                (_, Some((name, address, size))) if differ.len() < model::MAX_EXAMPLES => differ.push(json!({
                    "name": name, "file_address": placed.map(hex), "image_address": hex(*address), "image_file_size": size,
                })),
                _ => {}
            }
        }
        sections_json =
            json!({"stated": parsed.sections.len(), "matched": matched, "differ": differ});
    }
    let placed_total = in_image + outside;
    let mut reasons = Vec::new();
    if sha_check == "mismatch" {
        reasons.push(format!(
            "the file records the SHA-256 {} and this binary is {binary_id}",
            recorded.as_deref().unwrap_or_default()
        ));
    }
    if placement.facts.is_some() && placed_total > 0 && in_image * 2 < placed_total {
        reasons.push(format!(
            "{outside} of {placed_total} addresses fall outside the image after the address mapping"
        ));
    }
    if compared >= MIN_COMPARED_NAMES && agree * 5 < compared {
        reasons.push(format!(
            "only {agree} of {compared} names agree with the names the image's tables give the same addresses"
        ));
    }
    // The program name a Ghidra export states is the file's own statement
    // of which binary it describes. It decides only a file nothing else
    // decides: no matching hash, not enough agreeing names for
    // same_binary, and no reason above to refuse it. Addresses inside the
    // image alone did not decide the verdict before and do not here.
    let stated_name = origin.stated_name.clone();
    let decided_same = sha_check == "match" || (compared >= MIN_COMPARED_NAMES && placed_total > 0);
    let checked = stated_name.is_some() && reasons.is_empty() && !decided_same;
    let names = if checked {
        recorded_input_names(root, &binary_id, stated_name.as_deref().unwrap_or_default())
    } else {
        InputNames::default()
    };
    // A recorded name that names the same program is evidence of it. A
    // non-match decides only when every record was read; a binary with no
    // recorded name, or a bounded scan, leaves the check unmade.
    let name_match = if names.matched {
        Some(true)
    } else if names.comparable && names.complete {
        Some(false)
    } else {
        None
    };
    let input_name = names.matched_name.or(names.newest);
    if name_match == Some(false) {
        reasons.push(format!(
            "the file states program name {:?} and the input binary's recorded file name is {:?}",
            stated_name.as_deref().unwrap_or_default(),
            input_name.as_deref().unwrap_or_default()
        ));
    }
    let name_note = if !checked {
        stated_name.as_ref().map(
            |_| "Other evidence decided the verdict, so the stated program name was not checked.",
        )
    } else if !names.complete {
        Some(
            "Some of the store's recorded input names could not be examined, so the stated program name does not refuse the file.",
        )
    } else {
        None
    };
    let verdict = if !reasons.is_empty() {
        "wrong_binary"
    } else if sha_check == "match" || (compared >= MIN_COMPARED_NAMES && placed_total > 0) {
        "same_binary"
    } else {
        "unverified"
    };
    let rejection_message = if reasons.is_empty() {
        "The file does not look like it belongs to this binary; nothing was imported. Check the binary and image_base, or pass allow_other_binary to import anyway.".to_owned()
    } else {
        format!(
            "The file does not look like it belongs to this binary: {}. Nothing was imported; check the binary and image_base, or pass allow_other_binary to import anyway.",
            reasons.join("; ")
        )
    };
    let verification = json!({
        "verdict": verdict,
        "recorded_sha256": sha_check,
        "recorded_md5": parsed.stated_md5.as_ref().map(|_| "not_checked"),
        "program_name": {
            "stated": stated_name.as_deref(),
            "input": input_name.as_deref(),
            "match": name_match,
            "checked": checked,
            "complete": checked.then_some(names.complete),
            "note": name_note,
        },
        "addresses_in_image": in_image,
        "addresses_outside_image": outside,
        "observed_names": {"compared": compared, "agree": agree, "disagree": compared - agree, "examples": disagreements},
        "sections": sections_json,
        "reasons": reasons,
    });
    let read_json = json!({
        "counts": parsed.read,
        "items": parsed.items.len(),
        "ignored": parsed.ignored,
        "ignored_other": parsed.ignored_other,
    });
    if verdict == "wrong_binary" && !options.allow_other_binary {
        return Ok(json!({
            "status": "rejected",
            "reason": "wrong_binary",
            "binary_id": binary_id,
            "format": format_json,
            "origin": origin_json,
            "addresses": addresses,
            "verification": verification,
            "read": read_json,
            "message": rejection_message,
        }));
    }
    let current = annotations::load(root, &binary_id)?;
    let (file_types, conflicts) = file_types(
        &parsed,
        &current,
        options.overwrite.then_some(origin.format),
    );
    let promoter = target.as_ref().ok().map(|target| {
        Promoter::new(&current, target, &file_types, origin.format, &origin.sha256)
            .with_tag_conflicts(&conflicts)
    });
    let plan = plan(
        &parsed,
        &placement,
        index.as_deref(),
        &observed,
        &current,
        &origin,
        options,
        promoter.as_ref(),
    );
    let types_json = match (&target, options.types) {
        (_, TypesMode::Text) => json!({
            "mode": "text",
            "note": "Prototypes were kept as text only (types text).",
        }),
        (Err(why), TypesMode::Apply) if why.is_empty() => json!({
            "mode": "apply",
            "prototypes": {"stated": 0, "promoted": 0, "kept_as_text": 0},
        }),
        (Err(why), TypesMode::Apply) => json!({
            "mode": "apply",
            "status": "unsupported",
            "message": format!("Prototypes were kept as text only: {why}"),
        }),
        (Ok(target), TypesMode::Apply) => json!({
            "mode": "apply",
            "abi": target.abi.name,
            "source": type_store::IMPORTED,
            "origin": promoter.as_ref().map(|promoter| promoter.origin().clone()),
            "prototypes": {
                "stated": plan.prototypes,
                "promoted": plan.promoted,
                "kept_as_text": plan.prototypes - plan.promoted,
            },
            "typedefs_from_file": plan.typedefs,
            "note": "A promoted prototype is saved as a type.function_signature with source imported and is applied by decompile at read time. The others stay text (interop.prototype); skipped says why (type_unknown, type_unparsed, type_placeholder, type_no_function, type_kept).",
        }),
    };
    let mut skipped = std::mem::take(&mut parsed.skipped);
    skipped.merge(plan.skipped.clone());
    let mut counts = Map::new();
    counts.insert("read".into(), json!(parsed.read));
    counts.insert("written".into(), json!(plan.written));
    counts.insert("skipped".into(), skipped.counts_json());
    let mut answer = json!({
        "binary_id": binary_id,
        "format": format_json,
        "origin": origin_json,
        "addresses": addresses,
        "verification": verification,
        "read": read_json,
        "functions": {"matched_zword": plan.functions_matched, "new_starts": plan.functions_new},
        "changes": {"created": plan.created, "changed": plan.changed, "unchanged": plan.unchanged},
        "comments": {"cleaned": plan.cleaned, "cut": plan.cut},
        "types": types_json,
        "skipped": skipped.counts_json(),
        "skipped_examples": skipped.examples_json(),
        // Input limits hit: what was read before them is imported.
        "input_complete": parsed.partial.is_empty(),
        "partial": parsed.partial,
        "warnings": parsed.warnings,
        "author": origin.author(),
    });
    if plan.retained_imports > 0 {
        answer["types"]["retained_imported_signatures"] = json!({
            "count": plan.retained_imports,
            "addresses": plan.retained_addresses,
            "note": "Earlier imported signatures remain stored at these addresses. \
                     The new prototypes were considered as text only. Addresses are examples.",
        });
    }
    if !plan.renamed.is_empty() {
        answer["renamed_duplicates"] = renamed_json(&plan.renamed);
    }
    let changing = plan.created + plan.changed;
    if options.dry_run {
        answer["status"] = json!("dry_run");
        answer["would_write"] = json!(plan.written);
        answer["revision"] = json!(current.revision());
        answer["message"] = json!(
            "Nothing was written. Repeat without dry_run to import these entries as one annotation revision."
        );
        return Ok(answer);
    }
    if changing == 0 {
        answer["status"] = json!("unchanged");
        answer["written"] = json!({});
        answer["revision"] = json!(current.revision());
        answer["message"] =
            json!("Every importable entry is already in the annotations; nothing was written.");
        return Ok(answer);
    }
    // The origin record, then one revision; edits the store refuses are
    // dropped and the rest applied again.
    let mut edits = plan.edits;
    // Saved types are laid out for the ABI the set records.
    if (plan.promoted > 0 || plan.typedefs > 0)
        && current
            .get(type_store::CONFIG, type_store::CONFIG_KEY)
            .is_none()
        && let Ok(target) = &target
    {
        edits.push(Edit::set(
            type_store::CONFIG,
            type_store::CONFIG_KEY,
            type_store::config_value(
                &target.abi,
                target.platform,
                &target.format,
                &target.architecture,
            ),
        ));
    }
    edits.push(Edit::set(
        ORIGIN,
        origin.sha256.clone(),
        json!({
            "format": origin.format.id(),
            "file_name": origin.file_name,
            "stated_name": origin.stated_name,
            "size": origin.size,
            "sha256": origin.sha256,
            "stated_image_base": parsed.stated_base.map(hex),
            "image_base": hex(zword_base),
            "delta": answer["addresses"]["delta"],
            "verdict": verdict,
            "counts": Value::Object(counts),
        }),
    ));
    let author = origin.author();
    let options_write = annotations::WriteOptions {
        by: options.writer.by,
        author: Some(&author),
        expected_revision: options.writer.expected_revision,
    };
    let mut refused = Skips::default();
    for _ in 0..MAX_APPLY_ROUNDS {
        match annotations::apply(root, &binary_id, &edits, &options_write)? {
            Applied::Applied { revision, .. } => {
                answer["status"] = json!("applied");
                answer["revision"] = json!(revision);
                answer["written"] = json!(plan.written);
                if refused.total() > 0 {
                    answer["refused_by_store"] = refused.counts_json();
                    answer["refused_examples"] = refused.examples_json();
                }
                answer["message"] = json!(format!(
                    "Imported as annotation revision {revision} with author {author}. Later answers show these names and comments as annotations; `annotations` with query {author} lists them."
                ));
                return Ok(answer);
            }
            Applied::Unchanged { revision, .. } => {
                answer["status"] = json!("unchanged");
                answer["revision"] = json!(revision);
                return Ok(answer);
            }
            Applied::Conflict { revision, expected } => {
                answer["status"] = json!("conflict");
                answer["revision"] = json!(revision);
                answer["expected_revision"] = json!(expected);
                answer["message"] =
                    json!("The annotations are not at expected_revision; nothing was imported.");
                return Ok(answer);
            }
            Applied::Rejected { errors, .. } => {
                let bad: HashSet<usize> = errors.iter().map(|error| error.index).collect();
                for error in &errors {
                    let edit = &edits[error.index];
                    refused.add("store_rule", || {
                        json!({"kind": edit.kind(), "key": edit.key(), "message": error.message})
                    });
                }
                if bad.iter().any(|&index| index + 1 == edits.len()) {
                    bail!(
                        "the import's origin record was refused: {}",
                        errors[0].message
                    );
                }
                edits = edits
                    .into_iter()
                    .enumerate()
                    .filter(|(index, _)| !bad.contains(index))
                    .map(|(_, edit)| edit)
                    .collect();
            }
        }
    }
    answer["status"] = json!("rejected");
    answer["refused_by_store"] = refused.counts_json();
    answer["refused_examples"] = refused.examples_json();
    answer["message"] = json!("The annotation store kept refusing entries; nothing was imported.");
    Ok(answer)
}

/// The names stored with a suffix, as the reply lists them: every one up
/// to a bound, with the count.
fn renamed_json(renamed: &BTreeMap<String, (String, String)>) -> Value {
    const SHOWN: usize = 64;
    let mut rows: Vec<(u64, &str, &str)> = renamed
        .iter()
        .map(|(key, (name, stored))| {
            let address = u64::from_str_radix(key.trim_start_matches("0x"), 16).unwrap_or(0);
            (address, name.as_str(), stored.as_str())
        })
        .collect();
    rows.sort();
    json!({
        "count": rows.len(),
        "complete": rows.len() <= SHOWN,
        "entries": rows
            .iter()
            .take(SHOWN)
            .map(|(address, name, stored)| json!({
                "address": hex(*address),
                "name": name,
                "stored_as": stored,
            }))
            .collect::<Vec<_>>(),
        "note": "Another address already has these names (in the file or the annotations): each is stored with the suffix shown, so every address keeps a name. `annotations` lists them all.",
    })
}

#[allow(clippy::too_many_arguments)]
fn plan(
    parsed: &Parsed,
    placement: &Placement,
    index: Option<&FunctionIndex>,
    observed: &HashMap<u64, Vec<(&str, Option<&str>)>>,
    current: &annotations::AnnotationSet,
    origin: &Origin,
    options: &ImportOptions,
    promoter: Option<&Promoter<'_>>,
) -> Plan {
    let from = origin.format.id();
    let mut skipped = Skips::default();
    let mut placed_items: Vec<(u64, &Item)> = Vec::with_capacity(parsed.items.len());
    let mut structs = Vec::new();
    for item in &parsed.items {
        let address = match item {
            Item::Name { address, .. }
            | Item::Comment { address, .. }
            | Item::Function { address, .. }
            | Item::Type { address, .. } => address,
            Item::Struct { .. } => {
                structs.push(item);
                continue;
            }
        };
        match placement.place(address) {
            Some(placed) if placement.inside(placed) => placed_items.push((placed, item)),
            Some(placed) => skipped.add("outside_image", || json!({"address": hex(placed)})),
            None => skipped.add(
                "outside_image",
                || json!({"address": format!("{address:?}")}),
            ),
        }
    }
    // Functions the file declares.
    let mut file_functions: HashSet<u64> = HashSet::new();
    let mut function_ends: BTreeMap<u64, Option<u64>> = BTreeMap::new();
    for (placed, item) in &placed_items {
        match item {
            Item::Function { end, .. } => {
                file_functions.insert(*placed);
                let end = end.and_then(|end| u64::try_from(end as i128 + placement.delta).ok());
                let slot = function_ends.entry(*placed).or_insert(None);
                if slot.is_none() {
                    *slot = end;
                }
            }
            Item::Name {
                function: Some(true),
                ..
            } => {
                file_functions.insert(*placed);
            }
            _ => {}
        }
    }
    let zword_function =
        |address: u64| index.is_some_and(|index| index.at_entry(address).is_some());
    let is_function = |address: u64| file_functions.contains(&address) || zword_function(address);
    // Desired entries: (kind, key) -> value.
    let mut desired: BTreeMap<(&'static str, String), Value> = BTreeMap::new();
    let mut functions_matched = 0;
    let mut functions_new = 0;
    for (address, end) in &function_ends {
        if zword_function(*address) {
            functions_matched += 1;
        } else {
            functions_new += 1;
            desired.insert(
                (FUNCTION, address_key(*address)),
                json!({"end": end.map(hex), "from": from}),
            );
        }
    }
    // Names: one per address, one address per name. A name the file gives
    // more addresses (C++ overloads) is kept: the lowest address keeps it,
    // the others get a suffix no name in the file has.
    let mut taken_by_file: HashMap<String, u64> = HashMap::new();
    let mut named: HashSet<u64> = HashSet::new();
    let mut renamed: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut name_items: Vec<(u64, &Item)> = placed_items
        .iter()
        .filter(|(_, item)| matches!(item, Item::Name { .. }))
        .copied()
        .collect();
    name_items.sort_by_key(|(address, _)| *address);
    let file_names: HashSet<&str> = name_items
        .iter()
        .filter_map(|(_, item)| match item {
            Item::Name { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    for (address, item) in &name_items {
        let Item::Name {
            name,
            function,
            source,
            ..
        } = item
        else {
            continue;
        };
        let address = *address;
        let example = || json!({"address": hex(address), "name": name});
        if is_generated(name) || source.as_deref() == Some("DEFAULT") {
            skipped.add("generated", example);
            continue;
        }
        if let Err(message) = annotations::validate_name(name) {
            skipped.add(
                "invalid",
                || json!({"address": hex(address), "name": name, "why": message}),
            );
            continue;
        }
        if !options.keep_observed
            && observed
                .get(&address)
                .is_some_and(|known| known.iter().any(|(observed, _)| *observed == name.as_str()))
        {
            skipped.add("same_as_observed", example);
            continue;
        }
        if named.contains(&address) {
            skipped.add("alias", example);
            continue;
        }
        let mut stored = name.clone();
        if let Some(&other) = taken_by_file.get(name.as_str())
            && other != address
        {
            stored = suffixed(name, |candidate| {
                file_names.contains(candidate) || taken_by_file.contains_key(candidate)
            });
            if let Err(message) = annotations::validate_name(&stored) {
                skipped.add(
                    "invalid",
                    || json!({"address": hex(address), "name": stored, "why": message}),
                );
                continue;
            }
            renamed.insert(address_key(address), (name.clone(), stored.clone()));
        }
        let kind = match function {
            Some(true) => FUNCTION_NAME,
            Some(false) if !file_functions.contains(&address) => GLOBAL_NAME,
            _ if is_function(address) => FUNCTION_NAME,
            _ => GLOBAL_NAME,
        };
        named.insert(address);
        taken_by_file.insert(stored.clone(), address);
        desired.insert((kind, address_key(address)), json!(stored));
    }
    // Comments: joined per address in place order.
    let mut comments: BTreeMap<(bool, u64), Vec<(Place, String)>> = BTreeMap::new();
    let mut cleaned = 0;
    let mut cut = 0;
    for (address, item) in &placed_items {
        let Item::Comment { text, place, .. } = item else {
            continue;
        };
        let function = place.is_function() || (*place == Place::Plate && is_function(*address));
        let list = comments.entry((function, *address)).or_default();
        if list.len() < 16 && !list.iter().any(|(_, known)| known == text) {
            list.push((*place, text.clone()));
        }
    }
    for ((function, address), mut parts) in comments {
        parts.sort_by_key(|(place, _)| *place);
        let joined = parts
            .into_iter()
            .map(|(_, text)| text)
            .collect::<Vec<_>>()
            .join("\n");
        let (text, was_cleaned, was_cut) = clean_comment(&joined);
        if text.is_empty() {
            skipped.add("empty", || json!({"address": hex(address)}));
            continue;
        }
        cleaned += u64::from(was_cleaned);
        cut += u64::from(was_cut);
        let kind = if function {
            FUNCTION_COMMENT
        } else {
            ADDRESS_COMMENT
        };
        desired.insert((kind, address_key(address)), json!(text));
    }
    // Types.
    let (mut prototypes, mut promoted, mut typedefs) = (0u64, 0u64, 0u64);
    // A saved type a user, an agent or a debug file stated is never
    // replaced by an import, whatever on_conflict says.
    // A debug file's name without a prototype (`name_only`, a stripped
    // PDB's public symbol) states no types, so another tool's prototype
    // may still be promoted there.
    let stated_here = |kind: &str, key: &str| {
        current.get(kind, key).is_some_and(|entry| {
            entry.value["source"] != type_store::IMPORTED && entry.value["name_only"] != true
        })
    };
    // The last usable row supplies interop.prototype at each address.
    // Select that same row before staging a signature or any of its aliases.
    // Only a repeat needs cleaning here. The normal pass below reports all
    // invalid and generated rows in file order, including the first one.
    let mut last_prototype = HashMap::new();
    if origin.format == Format::GhidraXml && options.types == TypesMode::Apply && promoter.is_some()
    {
        for (slot, (address, item)) in placed_items.iter().enumerate() {
            if let Item::Type { c, .. } = item
                && is_function(*address)
            {
                let last = last_prototype.entry(*address).or_insert(slot);
                if *last != slot
                    && (index.is_none() || zword_function(*address))
                    && !stated_here(type_store::SIGNATURE, &address_key(*address))
                    && clean_type(c).is_some_and(|text| !is_generated_prototype(&text))
                {
                    *last = slot;
                }
            }
        }
    }
    for (slot, (address, item)) in placed_items.iter().enumerate() {
        let Item::Type { c, .. } = item else {
            continue;
        };
        let Some(text) = clean_type(c) else {
            skipped.add("invalid", || json!({"address": hex(*address), "type": c.chars().take(80).collect::<String>(), "why": "empty or longer than 4,096 bytes"}));
            continue;
        };
        if is_function(*address) {
            if is_generated_prototype(&text) {
                skipped.add(
                    "generated",
                    || json!({"address": hex(*address), "prototype": text}),
                );
                continue;
            }
            if last_prototype.get(address).is_some_and(|last| *last > slot) {
                skipped.add("type_duplicate", || {
                    json!({
                        "address": hex(*address),
                        "prototype": text,
                        "why": "a later prototype supplies the text at this address",
                    })
                });
                continue;
            }
            prototypes += 1;
            if let Some(promoter) = promoter {
                let key = address_key(*address);
                if index.is_some() && !zword_function(*address) {
                    // A signature is applied where zword decompiles a
                    // function; the other tool's function starts that
                    // zword's index lacks (interop.function) have none.
                    skipped.add("type_no_function", || {
                        json!({
                            "address": hex(*address),
                            "prototype": text,
                            "why": "zword's function index has no function at this address",
                        })
                    });
                } else if stated_here(type_store::SIGNATURE, &key) {
                    skipped.add("type_kept", || {
                        json!({
                            "address": hex(*address),
                            "prototype": text,
                            "kept_source": current
                                .get(type_store::SIGNATURE, &key)
                                .map(|entry| entry.value["source"].clone()),
                            "why": "the function already has a declared or debug-info signature",
                        })
                    });
                } else {
                    match promoter.promote(&text) {
                        // The raw text and signature can come from different
                        // imports. Check both before staging any new aliases.
                        Ok(_)
                            if !options.overwrite
                                && last_prototype.contains_key(address)
                                && (current
                                    .get(PROTOTYPE, &key)
                                    .is_some_and(|entry| entry.value["c"] != text.as_str())
                                    || current.get(type_store::SIGNATURE, &key).is_some_and(
                                        |entry| {
                                            entry.value["source"] == type_store::IMPORTED
                                                && entry.value["name_only"] != true
                                                && entry.value["stated"] != text.as_str()
                                        },
                                    )) =>
                        {
                            skipped.add("type_kept", || {
                                json!({
                                    "address": hex(*address),
                                    "prototype": text,
                                    "why": "keeping a different saved prototype or signature",
                                })
                            });
                        }
                        Ok(read) => {
                            promoted += 1;
                            for (name, value) in read.typedefs {
                                if !stated_here(type_store::TYPEDEF, &name)
                                    && desired.insert((type_store::TYPEDEF, name), value).is_none()
                                {
                                    typedefs += 1;
                                }
                            }
                            desired.insert((type_store::SIGNATURE, key), read.value);
                        }
                        Err(kept) => skipped.add(kept.reason, || {
                            json!({
                                "address": hex(*address),
                                "prototype": text,
                                "why": kept.message,
                            })
                        }),
                    }
                }
            }
            desired.insert(
                (PROTOTYPE, address_key(*address)),
                json!({"c": text, "from": from}),
            );
        } else {
            desired.insert(
                (DATA_TYPE, address_key(*address)),
                json!({"c": text, "from": from}),
            );
        }
    }
    drop(last_prototype);
    for item in structs {
        let Item::Struct { name, value } = item else {
            continue;
        };
        if name.chars().any(char::is_control) || name.len() > annotations::MAX_KEY_BYTES {
            skipped.add(
                "invalid",
                || json!({"struct": name.chars().take(64).collect::<String>()}),
            );
            continue;
        }
        let mut value = value.clone();
        value["from"] = json!(from);
        if serde_json::to_vec(&value).map_or(usize::MAX, |bytes| bytes.len())
            > annotations::MAX_VALUE_BYTES
        {
            skipped.add(
                "invalid",
                || json!({"struct": name, "why": "definition larger than 64 KiB"}),
            );
            continue;
        }
        desired.insert((STRUCT, name.clone()), value);
    }
    // Against the current set.
    let mut edits = Vec::new();
    let mut written: BTreeMap<String, u64> = BTreeMap::new();
    let (mut created, mut changed, mut unchanged) = (0, 0, 0);
    // Names the set already gives other addresses.
    let mut set_names: HashMap<&str, (&str, &str)> = HashMap::new();
    for kind in [FUNCTION_NAME, GLOBAL_NAME] {
        for (key, entry) in current.kind(kind) {
            if let Some(name) = entry.value.as_str() {
                set_names.insert(name, (kind, key));
            }
        }
    }
    let replaced: HashSet<(&str, &str)> = if options.overwrite {
        desired
            .keys()
            .filter(|(kind, _)| *kind == FUNCTION_NAME || *kind == GLOBAL_NAME)
            .map(|(kind, key)| (*kind, key.as_str()))
            .collect()
    } else {
        HashSet::new()
    };
    // Names the file or this import gives: a suffix chosen below is none of
    // them.
    let mut desired_names: HashMap<String, String> = desired
        .iter()
        .filter(|((kind, _), _)| *kind == FUNCTION_NAME || *kind == GLOBAL_NAME)
        .filter_map(|((_, key), value)| Some((value.as_str()?.to_owned(), key.clone())))
        .collect();
    let file_names: HashSet<&str> = parsed
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Name { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let mut renamed = renamed;
    let mut retained_imports = 0;
    let mut retained_addresses = Vec::new();
    for ((kind, key), value) in &desired {
        if *kind == PROTOTYPE
            && current
                .get(type_store::SIGNATURE, key)
                .is_some_and(|entry| {
                    entry.value["source"] == type_store::IMPORTED
                        && entry.value["name_only"] != true
                })
            && !desired.contains_key(&(type_store::SIGNATURE, key.clone()))
        {
            retained_imports += 1;
            if retained_addresses.len() < model::MAX_EXAMPLES {
                retained_addresses.push(key.clone());
            }
        }
        // A name another address has in the set is stored with a suffix.
        let taken = |name: &str| {
            set_names.get(name).is_some_and(|&(owner_kind, owner_key)| {
                owner_key != key && !replaced.contains(&(owner_kind, owner_key))
            })
        };
        let mut value = value.clone();
        if (*kind == FUNCTION_NAME || *kind == GLOBAL_NAME)
            && let Some(name) = value.as_str()
            && taken(name)
        {
            let original = renamed
                .get(key)
                .map_or(name, |(original, _)| original.as_str())
                .to_owned();
            let stored = suffixed(&original, |candidate| {
                file_names.contains(candidate)
                    || taken(candidate)
                    || desired_names
                        .get(candidate)
                        .is_some_and(|owner| owner != key)
            });
            if let Err(message) = annotations::validate_name(&stored) {
                skipped.add(
                    "invalid",
                    || json!({"key": key, "name": stored, "why": message}),
                );
                renamed.remove(key);
                continue;
            }
            desired_names.insert(stored.clone(), key.clone());
            renamed.insert(key.clone(), (original, stored.clone()));
            value = json!(stored);
        }
        let value = &value;
        // A name may also sit under the other name kind at this address.
        let other_kind = match *kind {
            FUNCTION_NAME => Some(GLOBAL_NAME),
            GLOBAL_NAME => Some(FUNCTION_NAME),
            _ => None,
        };
        let existing = current
            .get(kind, key)
            .or_else(|| other_kind.and_then(|other| current.get(other, key)));
        match existing {
            Some(entry) if &entry.value == value => {
                unchanged += 1;
                continue;
            }
            Some(entry) if !options.overwrite => {
                skipped.add(
                    "conflict",
                    || json!({"kind": kind, "key": key, "kept": entry.value, "file": value}),
                );
                // Nothing is stored under the suffix either.
                renamed.remove(key);
                continue;
            }
            _ => {}
        }
        if existing.is_some() {
            changed += 1;
            if let Some(other) = other_kind
                && current.get(other, key).is_some()
                && current.get(kind, key).is_none()
            {
                edits.push(Edit::remove(other, key.clone()));
            }
        } else {
            created += 1;
        }
        *written.entry((*kind).to_owned()).or_default() += 1;
        edits.push(Edit::set(kind, key.clone(), value.clone()));
    }
    Plan {
        edits,
        written,
        created,
        changed,
        unchanged,
        skipped,
        functions_matched,
        functions_new,
        cleaned,
        cut,
        prototypes,
        promoted,
        typedefs,
        retained_imports,
        retained_addresses,
        renamed,
    }
}
