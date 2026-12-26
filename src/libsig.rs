//! Library function signatures: name the statically linked library code
//! of a stripped binary from signatures built out of the libraries
//! themselves.
//!
//! - [`format`]: the signature set file (`zword-libsig` version 1).
//! - [`generate`]: build sets from static libraries and object files.
//! - [`system`]: the libraries already installed on this machine.
//! - [`matcher`]: match sets against a binary's function starts.
//! - [`stored`]: sets and applied matches in the store.
//! - [`present`]: library names in other answers, at read time.
//! - [`cli`]: the CLI commands.
//!
//! What is observed and what is inferred: the bytes compared at a start,
//! the set's source and digest are observed; that the start *is* the
//! library function, and so its name, is inferred. A name from a
//! signature never replaces a name the image's tables give, and an
//! annotation wins over it.

#[cfg(feature = "cli")]
pub mod cli;
pub mod format;
pub mod generate;
pub mod matcher;
pub mod present;
pub mod stored;
pub mod system;

use std::{
    collections::HashMap,
    path::Path,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use serde_json::{Value, json};

use crate::{
    function_index::evidence,
    image::Image,
    onecall::{Session, hex},
};
use format::Arch;
use matcher::{Index, LoadedSet, MatchRow, Memory};
use stored::{AppliedDoc, SetInfo};

/// Rows of a page by default and at most.
pub const DEFAULT_LIMIT: usize = 32;
pub const MAX_LIMIT: usize = 256;
/// Time one apply call spends matching at most, by default.
pub const DEFAULT_TIME_LIMIT_MS: u64 = 120_000;
/// Largest time limit one apply call honours (10 minutes); a larger request
/// is lowered to this and the answer says so. Without it a huge value would
/// hold a worker indefinitely or overflow `Instant + Duration`.
pub const MAX_TIME_LIMIT_MS: u64 = 600_000;

/// The time limit an apply call uses, and whether the request was lowered.
fn effective_time_limit_ms(requested: Option<u64>) -> (u64, bool) {
    let wanted = requested.unwrap_or(DEFAULT_TIME_LIMIT_MS);
    (wanted.min(MAX_TIME_LIMIT_MS), wanted > MAX_TIME_LIMIT_MS)
}

const NOTE: &str = "A library_signature name is inferred: the bytes at the start equal a library \
                    function's code outside its relocated fields. Tables of the image always win, \
                    and so do annotations. ambiguous rows list every name whose code is identical; \
                    low confidence rows are too short to name anything alone. Neither is shown in \
                    other answers.";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

/// The image's bytes for the matcher.
struct ImageMemory<'a>(&'a Image);

impl Memory for ImageMemory<'_> {
    fn code(&self, address: u64, len: usize) -> Option<Vec<u8>> {
        let len = len.min(matcher::MAX_READ);
        let mut out = Vec::with_capacity(len.min(1 << 16));
        while out.len() < len {
            let at = address.checked_add(out.len() as u64)?;
            let chunk = (len - out.len()).min(64 * 1024);
            match self.0.read_code(at, chunk) {
                Ok(bytes) if !bytes.is_empty() => {
                    let short = bytes.len() < chunk;
                    out.extend_from_slice(&bytes);
                    if short {
                        break;
                    }
                }
                _ => break,
            }
        }
        (!out.is_empty()).then_some(out)
    }

    fn bytes(&self, address: u64, max: usize) -> Option<Vec<u8>> {
        self.0
            .read_mapped_prefix(address, max.min(4096))
            .ok()
            .map(|read| read.bytes)
    }

    fn pe_import(&self, address: u64) -> Option<matcher::PeImport<'_>> {
        let index = self.0.pe_import_index().ok()??;
        index.contains_key(&address).then(|| {
            index
                .name(address)
                .map_or(matcher::PeImport::Nameless, matcher::PeImport::Name)
        })
    }
}

/// What `apply_signatures` does.
#[derive(Debug, Clone, Default)]
pub struct ApplyOptions {
    /// Stored sets by name or id (prefix of at least 8 digits); empty: every
    /// stored set that fits the binary.
    pub sets: Vec<String>,
    /// Set files to use besides stored sets (CLI).
    pub set_files: Vec<std::path::PathBuf>,
    /// Build the system sets first when the store has none.
    pub build_system: bool,
    /// Publish an empty revision: no library names any more.
    pub clear: bool,
    pub limit: usize,
    pub time_limit_ms: Option<u64>,
    pub full: bool,
}

/// What `signature_matches` lists.
#[derive(Debug, Clone, Default)]
pub struct Listing {
    pub offset: usize,
    pub limit: usize,
    pub status: Option<String>,
    pub min_confidence: Option<String>,
    pub name_contains: Option<String>,
    pub address: Option<u64>,
    pub shown_only: bool,
}

fn rank(confidence: &str) -> u8 {
    match confidence {
        "high" => 2,
        "medium" => 1,
        _ => 0,
    }
}

fn row_json(row: &MatchRow, full: bool) -> Value {
    let mut value = serde_json::to_value(row).unwrap_or(Value::Null);
    if !full && let Some(object) = value.as_object_mut() {
        object.remove("set_id");
        object.remove("solid_bytes");
        object.remove("length");
        object.remove("score");
    }
    value["name_inferred_from"] = json!("library_signature");
    value
}

/// Build the sets of the libraries installed on this machine into the
/// store. Returns one row per library.
pub fn build_system_sets(root: &Path) -> Vec<Value> {
    let mut rows = Vec::new();
    for library in system::libraries() {
        let options = generate::BuildOptions {
            name: None,
            version: library.version.clone(),
            generator: generator(),
        };
        let started = Instant::now();
        match generate::build_file(&library.path, &options) {
            Ok((sets, counts)) => {
                for set in sets {
                    let functions = set.signatures.len();
                    if functions == 0 {
                        continue;
                    }
                    match stored::save_set(root, &set) {
                        Ok((id, new)) => rows.push(json!({
                            "source": library.path.display().to_string(),
                            "set": set.header.name,
                            "version": set.header.version,
                            "arch": set.header.arch.map(Arch::as_str),
                            "id": id,
                            "new": new,
                            "functions": functions,
                            "ms": started.elapsed().as_millis() as u64,
                        })),
                        Err(error) => rows.push(json!({
                            "source": library.path.display().to_string(),
                            "status": "failed",
                            "message": format!("{error:#}"),
                        })),
                    }
                }
                let _ = counts;
            }
            Err(error) => rows.push(json!({
                "source": library.path.display().to_string(),
                "status": "failed",
                "message": format!("{error:#}"),
            })),
        }
    }
    rows
}

pub fn generator() -> String {
    format!("zword {}", env!("CARGO_PKG_VERSION"))
}

fn image_arch(image: &Image) -> Option<Arch> {
    Arch::parse(&image.info.architecture)
}

/// The object format family of sets that fit an image format.
fn object_format_of(image: &Image) -> Option<&'static str> {
    match image.info.format.as_str() {
        "elf" => Some("elf"),
        "pe" => Some("coff"),
        _ => None,
    }
}

fn select<'a>(
    sets: &'a [Arc<LoadedSet>],
    selectors: &[String],
) -> (Vec<Arc<LoadedSet>>, Vec<String>) {
    if selectors.is_empty() {
        return (sets.to_vec(), Vec::new());
    }
    let mut chosen: Vec<Arc<LoadedSet>> = Vec::new();
    let mut unknown = Vec::new();
    for selector in selectors {
        let found: Vec<&Arc<LoadedSet>> = sets
            .iter()
            .filter(|loaded| {
                loaded.set.header.name == *selector
                    || (selector.len() >= 8
                        && loaded.id.starts_with(&selector.to_ascii_lowercase()))
            })
            .collect();
        if found.is_empty() {
            unknown.push(selector.clone());
        }
        for loaded in found {
            if !chosen.iter().any(|known| known.id == loaded.id) {
                chosen.push(loaded.clone());
            }
        }
    }
    (chosen, unknown)
}

/// `apply_signatures`: match sets against the binary's function starts and
/// save the result as the binary's current library names.
pub fn apply(session: &Session<'_>, options: &ApplyOptions) -> Result<Value> {
    let started = Instant::now();
    let binary_id = session.binary_id;
    if options.clear {
        let doc = AppliedDoc {
            format: stored::APPLIED_FORMAT.into(),
            version: stored::APPLIED_VERSION,
            binary_id: binary_id.to_owned(),
            revision: 0,
            time_ms: now_ms(),
            sets: Vec::new(),
            function_index: String::new(),
            complete: true,
            counts: matcher::Counts::default(),
            matches: Vec::new(),
        };
        let revision = stored::save(session.root, binary_id, doc)?;
        return Ok(json!({
            "status": "complete",
            "binary_id": binary_id,
            "revision": revision,
            "cleared": true,
            "message": "No library names are shown for this binary any more.",
        }));
    }
    let image = match session.image()? {
        Ok((_, image)) => image.clone(),
        Err(message) => {
            return Ok(
                json!({"status": "unsupported", "binary_id": binary_id, "message": message}),
            );
        }
    };
    let Some(arch) = image_arch(&image) else {
        return Ok(json!({
            "status": "unsupported",
            "binary_id": binary_id,
            "reason": "architecture",
            "message": format!("signatures cover x86_64 and aarch64 code; this image is {}", image.info.architecture),
        }));
    };
    let family = object_format_of(&image);
    let (mut available, damaged) = stored::stored_sets(session.root)?;
    let mut generated = Vec::new();
    let fits = |sets: &[Arc<LoadedSet>]| {
        sets.iter()
            .filter(|loaded| loaded.set.header.arch == Some(arch))
            .count()
    };
    if options.set_files.is_empty()
        && options.sets.is_empty()
        && fits(&available) == 0
        && options.build_system
    {
        generated = build_system_sets(session.root);
        available = stored::stored_sets(session.root)?.0;
    }
    let mut file_errors = Vec::new();
    let mut from_files = Vec::new();
    for path in &options.set_files {
        match stored::read_set_file(path) {
            Ok(loaded) => from_files.push(loaded),
            Err(error) => file_errors.push(format!("{}: {error:#}", path.display())),
        }
    }
    let (mut chosen, unknown) = if options.set_files.is_empty() || !options.sets.is_empty() {
        select(&available, &options.sets)
    } else {
        (Vec::new(), Vec::new())
    };
    chosen.extend(from_files);
    let explicit = !options.sets.is_empty() || !options.set_files.is_empty();
    let skipped_sets: Vec<Value> = chosen
        .iter()
        .filter(|loaded| {
            loaded.set.header.arch != Some(arch)
                || (!explicit
                    && family.is_some_and(|family| loaded.set.header.object_format != family))
        })
        .map(|loaded| {
            json!({"name": loaded.set.header.name, "id": loaded.id,
                   "arch": loaded.set.header.arch.map(Arch::as_str),
                   "object_format": loaded.set.header.object_format})
        })
        .collect();
    chosen.retain(|loaded| {
        loaded.set.header.arch == Some(arch)
            && (explicit || family.is_none_or(|family| loaded.set.header.object_format == family))
    });
    if !unknown.is_empty() || !file_errors.is_empty() {
        return Ok(json!({
            "status": "failed",
            "binary_id": binary_id,
            "unknown_sets": unknown,
            "set_file_errors": file_errors,
            "message": "Some requested sets are not in the store or could not be read. zword libsig-build adds sets; omit sets to use every stored set that fits.",
        }));
    }
    if chosen.is_empty() {
        return Ok(json!({
            "status": "no_sets",
            "binary_id": binary_id,
            "arch": arch.as_str(),
            "stored_sets": available.len(),
            "not_fitting": skipped_sets,
            "generated": generated,
            "damaged_sets": damaged,
            "message": "No signature set fits this binary. Build sets from the libraries it links with `zword libsig-build --store <store> <library.a>...` (or --system for the libraries installed here), then apply again.",
        }));
    }
    let index = match session.function_index()? {
        Ok(index) => index,
        Err(answer) => return Ok(answer),
    };
    let mut candidates: Vec<u64> = (0..index.len())
        .map(|ordinal| index.function(ordinal).address)
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    let mut names: HashMap<u64, Vec<String>> = HashMap::new();
    let mut table: HashMap<u64, Vec<String>> = HashMap::new();
    for ordinal in 0..index.name_count() {
        let name = index.name(ordinal);
        let list = names.entry(name.address).or_default();
        if list.len() < 16 {
            list.push(name.name.to_owned());
        }
        let helper = name
            .function
            .map(|function| index.function(function))
            .is_some_and(|function| function.has_evidence(evidence::HELPER_SIGNATURE));
        if name.inferred_from.is_none() && !helper {
            let list = table.entry(name.address).or_default();
            if list.len() < 16 {
                list.push(name.name.to_owned());
            }
        }
    }
    let matcher_index = Index::new(chosen, arch);
    let (time_limit_ms, time_limit_clamped) = effective_time_limit_ms(options.time_limit_ms);
    let deadline = started + Duration::from_millis(time_limit_ms);
    let memory = ImageMemory(&image);
    let (mut rows, counts, finished) =
        matcher::run(&matcher_index, &memory, &candidates, &names, || {
            Instant::now() < deadline
        });
    // `names` was used to check references; the stored rows say which
    // starts the image's own tables name.
    for row in &mut rows {
        row.table_name = table
            .get(&row.address)
            .and_then(|list| list.first().cloned());
        row.shown = row.status == "matched" && row.confidence != "low" && row.table_name.is_none();
    }
    let mut counts = counts;
    counts.already_named = rows.iter().filter(|row| row.table_name.is_some()).count();
    counts.shown = rows.iter().filter(|row| row.shown).count();
    let doc = AppliedDoc {
        format: stored::APPLIED_FORMAT.into(),
        version: stored::APPLIED_VERSION,
        binary_id: binary_id.to_owned(),
        revision: 0,
        time_ms: now_ms(),
        sets: matcher_index
            .sets()
            .iter()
            .map(|set| SetInfo::of(set))
            .collect(),
        function_index: index.index_id().to_owned(),
        complete: finished,
        counts: counts.clone(),
        matches: rows,
    };
    let revision = stored::save(session.root, binary_id, doc)?;
    let applied = stored::load(session.root, binary_id)?;
    let limit = options.limit.clamp(1, MAX_LIMIT);
    let shown: Vec<Value> = applied
        .iter()
        .flat_map(|applied| applied.doc.matches.iter())
        .filter(|row| row.shown)
        .take(limit)
        .map(|row| row_json(row, options.full))
        .collect();
    let index_partial = !matches!(
        index.header.status,
        crate::function_index::IndexStatus::Complete
    );
    let mut answer = json!({
        "status": if finished && !index_partial { "complete" } else { "partial" },
        "binary_id": binary_id,
        "revision": revision,
        "arch": arch.as_str(),
        "sets": matcher_index.sets().iter().map(|set| {
            let info = SetInfo::of(set);
            json!({"name": info.name, "version": info.version, "id": info.id,
                   "functions": info.functions, "object_format": info.object_format})
        }).collect::<Vec<_>>(),
        "counts": counts,
        "signatures": {
            "indexed": matcher_index.signatures - matcher_index.too_short,
            "too_short": matcher_index.too_short,
            "mask_groups": matcher_index.mask_groups(),
        },
        "shown": shown,
        "shown_total": counts.shown,
        "inferred": ["shown", "counts"],
        "time_ms": started.elapsed().as_millis() as u64,
        "next": "signature_matches lists every row (matched, ambiguous, low confidence) with paging; find_function, decompile, callers, callees and xrefs now show the shown names as library_match.",
        "note": NOTE,
    });
    let mut partial = Vec::new();
    if !finished {
        partial.push("time_limit");
    }
    if index_partial {
        partial.push("function_index");
    }
    if !partial.is_empty() {
        answer["partial"] = json!(partial);
        answer["partial_note"] = json!(
            "Starts discovery did not find, or that the time limit left unchecked, were not matched: a missing name is not evidence that the library function is absent."
        );
    }
    if time_limit_clamped {
        answer["time_limit_ms"] = json!(time_limit_ms);
        answer["time_limit_note"] = json!(format!(
            "time_limit_ms was lowered to the {MAX_TIME_LIMIT_MS} ms maximum"
        ));
    }
    if !generated.is_empty() {
        answer["generated"] = json!(generated);
    }
    if !skipped_sets.is_empty() {
        answer["sets_not_fitting"] = json!(skipped_sets);
    }
    if !damaged.is_empty() {
        answer["damaged_sets"] = json!(damaged);
    }
    if options.full {
        answer["function_index"] = json!({
            "index_id": index.index_id(),
            "functions": index.len(),
            "status": index.header.status,
        });
    }
    Ok(answer)
}

/// `signature_matches`: page the binary's stored matches.
pub fn matches(session: &Session<'_>, listing: &Listing, full: bool) -> Result<Value> {
    let binary_id = session.binary_id;
    let Some(applied) = stored::load(session.root, binary_id)? else {
        return Ok(json!({
            "status": "not_applied",
            "binary_id": binary_id,
            "message": "No signatures were applied to this binary. Call apply_signatures (CLI: zword libsig-apply) first.",
        }));
    };
    let min = listing.min_confidence.as_deref().map_or(0, rank);
    let needle = listing
        .name_contains
        .as_ref()
        .map(|text| text.to_lowercase());
    let rows: Vec<&MatchRow> = applied
        .doc
        .matches
        .iter()
        .filter(|row| {
            listing
                .status
                .as_ref()
                .is_none_or(|status| &row.status == status)
        })
        .filter(|row| rank(&row.confidence) >= min)
        .filter(|row| !listing.shown_only || row.shown)
        .filter(|row| listing.address.is_none_or(|address| row.address == address))
        .filter(|row| {
            needle.as_ref().is_none_or(|needle| {
                row.name
                    .iter()
                    .chain(&row.aliases)
                    .chain(&row.candidates)
                    .any(|name| name.to_lowercase().contains(needle))
            })
        })
        .collect();
    let limit = listing.limit.clamp(1, MAX_LIMIT);
    let total = rows.len();
    let page: Vec<Value> = rows
        .iter()
        .skip(listing.offset)
        .take(limit)
        .map(|row| row_json(row, full))
        .collect();
    let end = listing.offset.saturating_add(page.len());
    let doc = &applied.doc;
    let mut answer = json!({
        "status": if doc.complete { "complete" } else { "partial" },
        "binary_id": binary_id,
        "revision": doc.revision,
        "applied_ms": doc.time_ms,
        "sets": doc.sets.iter().map(|set| json!({"name": set.name, "version": set.version, "id": set.id})).collect::<Vec<_>>(),
        "counts": doc.counts,
        "total": total,
        "offset": listing.offset,
        "rows": page,
        "next_offset": (end < total).then_some(end),
        "inferred": ["rows"],
        "note": NOTE,
    });
    if !doc.complete {
        answer["partial"] = json!(["time_limit"]);
    }
    if full {
        answer["function_index"] = json!(doc.function_index);
        answer["sets"] = json!(doc.sets);
    }
    let _ = hex;
    Ok(answer)
}

#[cfg(test)]
mod time_limit_tests {
    use super::*;

    /// MCP-L3b: a client time limit is capped (and the cap reported), so a
    /// huge value neither holds the worker nor overflows the deadline.
    #[test]
    fn apply_time_limit_is_capped_and_reported() {
        assert_eq!(
            effective_time_limit_ms(None),
            (DEFAULT_TIME_LIMIT_MS, false)
        );
        assert_eq!(effective_time_limit_ms(Some(5)), (5, false));
        assert_eq!(
            effective_time_limit_ms(Some(MAX_TIME_LIMIT_MS)),
            (MAX_TIME_LIMIT_MS, false)
        );
        let (limit, clamped) = effective_time_limit_ms(Some(u64::MAX));
        assert_eq!((limit, clamped), (MAX_TIME_LIMIT_MS, true));
        // The capped deadline is representable.
        let _ = Instant::now() + Duration::from_millis(limit);
    }
}
