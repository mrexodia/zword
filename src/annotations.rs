//! Saved annotations: what a user or an agent stated about one binary.
//!
//! An annotation is never observed (bytes, tables) and never inferred by
//! zword. The set of a binary is keyed by its binary ID, so every import of
//! the same bytes, from any client or process, shares it.
//!
//! # Storage
//!
//! `objects/<aa>/<binary id>/annotations/v1/` holds
//!
//! - `log/<revision, 10 digits>.json`: one immutable file per revision. A
//!   revision is one atomic batch of edits with its author and time.
//! - `snapshot-<revision>.json`: the whole set at a revision. A cache: it is
//!   a function of the log and readers fall back to the log without it.
//! - `tmp/`: staging files.
//!
//! Every file is one JSON object, a newline, and the SHA-256 of the object's
//! bytes in hex. A file is staged, synced, and published with a hard link to
//! its final name, which fails when the name exists. The revision number is
//! therefore the lock: a writer that loaded revision N publishes N+1, and
//! when another writer got there first it loads again and applies its batch
//! to the new state. No update is lost, no batch is half applied, and a
//! crashed writer leaves only an unused staging file.
//!
//! # Kinds
//!
//! An entry is addressed by `(kind, key)`. The kinds of this module are
//! validated strictly ([`FUNCTION_NAME`] and the constants beside it). Any
//! other kind is stored, listed, exported and imported unchanged within the
//! generic bounds, so other modules (types, interchange) add kinds without a
//! format change.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{ErrorKind, Read, Write},
    ops::Bound,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::store;

#[cfg(windows)]
use crate::windows_path_trust::windows_profile;

#[cfg(all(not(target_os = "macos"), not(windows)))]
use std::fs::OpenOptions;

#[cfg(target_os = "macos")]
use crate::macos_path_trust::{self, ObjectKind};
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "macos")]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn annotation_euid() -> u32 {
    // SAFETY: geteuid takes no arguments and always succeeds.
    unsafe { libc::geteuid() }
}

#[cfg(target_os = "macos")]
fn private_annotation_directory(path: &Path) -> Result<File> {
    let file = macos_path_trust::admit_open_path(path, ObjectKind::ContainerForConfidentialFile)
        .with_context(|| macos_path_trust::refusal("annotation directory", path))?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.uid() == annotation_euid() && metadata.mode() & 0o077 == 0,
        "annotation directory {} is not owner-only",
        path.display()
    );
    Ok(file)
}

#[cfg(target_os = "macos")]
fn private_annotation_file(file: &File) -> Result<()> {
    macos_path_trust::admit_fd(file.as_raw_fd(), ObjectKind::ConfidentialFile)
        .context("annotation file failed the macOS path trust check")?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.uid() == annotation_euid() && metadata.mode() & 0o077 == 0,
        "annotation file is not owner-only"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_annotation_directory(path: &Path, held: &File) -> Result<()> {
    macos_path_trust::admit_fd(held.as_raw_fd(), ObjectKind::ContainerForConfidentialFile)
        .with_context(|| macos_path_trust::refusal("annotation directory", path))?;
    let named = fs::symlink_metadata(path)?;
    let opened = held.metadata()?;
    ensure!(
        named.is_dir()
            && !named.file_type().is_symlink()
            && named.dev() == opened.dev()
            && named.ino() == opened.ino(),
        "annotation directory changed before publication"
    );
    ensure!(
        opened.uid() == annotation_euid() && opened.mode() & 0o077 == 0,
        "annotation directory is not owner-only"
    );
    Ok(())
}

#[cfg(feature = "cli")]
pub mod cli;
pub mod present;
pub mod tools;

/// A name for the function that starts at the key's address.
pub const FUNCTION_NAME: &str = "function_name";
/// A comment on the function that starts at the key's address.
pub const FUNCTION_COMMENT: &str = "function_comment";
/// A comment on any address.
pub const ADDRESS_COMMENT: &str = "address_comment";
/// A name for a global or data address.
pub const GLOBAL_NAME: &str = "global_name";
/// A name for a parameter or local variable. Key `0x<entry>/<identifier>`,
/// value `{"name": ..., "pin": <decompilation artifact ID or null>}`.
pub const VARIABLE_NAME: &str = "variable_name";
/// Free-form text about the binary. The key is an identifier of the note.
pub const NOTE: &str = "note";
/// A label on the binary. The key is the label, the value is `true`.
pub const TAG: &str = "tag";
/// A function start the user defined (crate::function_definitions). Key the
/// instruction address, value `{}` or `{"arm_mode": "arm" | "thumb"}`.
/// Written by define-function, which checks the address against the image.
pub const FUNCTION_DEFINITION: &str = "function_definition";

pub const FORMAT_VERSION: u32 = 1;
const REVISION_FORMAT: &str = "zword-annotations-revision";
const SNAPSHOT_FORMAT: &str = "zword-annotations-snapshot";

pub const MAX_ENTRIES: usize = 1_000_000;
/// Bytes of kinds, keys and serialized values one set may hold.
pub const MAX_SET_BYTES: usize = 256 * 1024 * 1024;
/// Bytes of one revision: room for a batch that fills the set, as a
/// snapshot has. A batch is one file, so it is saved whole or not at all.
/// Versions before 0.2.5 read revisions of up to 64 MiB.
pub const MAX_REVISION_BYTES: u64 = MAX_SNAPSHOT_BYTES;
const MAX_SNAPSHOT_BYTES: u64 = 2 * MAX_SET_BYTES as u64;
/// Bytes of a JSON document that is read as a tree in memory.
const MAX_TREE_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_KIND_BYTES: usize = 48;
pub const MAX_KEY_BYTES: usize = 512;
pub const MAX_VALUE_BYTES: usize = 64 * 1024;
pub const MAX_NAME_BYTES: usize = 128;
pub const MAX_COMMENT_BYTES: usize = 4096;
pub const MAX_NOTE_BYTES: usize = 16 * 1024;
pub const MAX_AUTHOR_BYTES: usize = 64;
const MAX_IDENTIFIER_BYTES: usize = 64;
/// A snapshot is written when the revision is a multiple of this.
const SNAPSHOT_INTERVAL: u64 = 32;
/// Times a writer applies its batch again after losing the revision to
/// another writer. Each round one writer wins, so this bounds the number
/// of writers that can overtake one batch.
const MAX_PUBLISH_ATTEMPTS: usize = 1024;
const MAX_CACHED_SETS: usize = 16;
/// Staging files older than this were left by a crashed writer.
const STALE_STAGING_SECONDS: u64 = 3600;

/// Who stated an annotation: a person (the CLI's default) or an agent
/// (the MCP server's default). The caller says which; zword cannot check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Agent,
    User,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
        }
    }
}

impl std::str::FromStr for Source {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "agent" => Ok(Self::Agent),
            "user" => Ok(Self::User),
            _ => bail!("by must be agent or user"),
        }
    }
}

/// One annotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub value: Value,
    /// A user or an agent annotation.
    #[serde(default)]
    pub by: Source,
    /// The label the caller that set the entry gave itself, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// When the entry was set: milliseconds since the Unix epoch.
    pub time_ms: u64,
    /// The revision of the set that last changed the entry.
    pub revision: u64,
}

type Entries = BTreeMap<String, BTreeMap<String, Entry>>;

/// The annotations of one binary at one revision. Immutable.
#[derive(Debug, Clone, Default)]
pub struct AnnotationSet {
    revision: u64,
    entries: Entries,
    count: usize,
    bytes: usize,
    derived: OnceLock<Derived>,
    /// Values other layers derive from this (immutable) set, by key.
    memo: Memo,
    /// The entries [`shown`] left out.
    left_out: usize,
    /// The last values too large for `memo`.
    recent: Recent,
}

/// Bounded store of values derived from a set. A clone starts empty.
#[derive(Default)]
struct Memo(Mutex<HashMap<String, Arc<dyn std::any::Any + Send + Sync>>>);

impl Clone for Memo {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for Memo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Memo")
    }
}

/// The values last asked of [`AnnotationSet::recent`], the newest at the
/// end. A clone starts empty.
#[derive(Default)]
struct Recent(Mutex<Vec<RecentValue>>);

struct RecentValue {
    key: String,
    bytes: usize,
    value: Arc<dyn std::any::Any + Send + Sync>,
}

impl Clone for Recent {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for Recent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Recent")
    }
}

/// Values kept per set by [`AnnotationSet::memo`].
const MAX_MEMO: usize = 4096;

/// Values kept per set by [`AnnotationSet::recent`], so that a few clients
/// can page a function each.
pub(crate) const MAX_RECENT: usize = 4;
/// The bytes all of them may have. The newest is kept whatever its size.
const MAX_RECENT_BYTES: usize = 1 << 20;

/// Lookups by address and by name, built on first use.
#[derive(Debug, Clone, Default)]
struct Derived {
    function_names: HashMap<u64, String>,
    global_names: HashMap<u64, String>,
    /// Annotated name to its address and whether it names a function.
    by_name: HashMap<String, (u64, bool)>,
}

fn entry_bytes(kind: &str, key: &str, value: &Value) -> usize {
    kind.len() + key.len() + json_size(value).unwrap_or(0)
}

impl AnnotationSet {
    /// Builds an immutable in-memory [`AnnotationSet`] directly from
    /// `(kind, key, value)` tuples (without touching disk or revision caps).
    pub fn from_raw_entries(raw: impl IntoIterator<Item = (&'static str, String, Value)>) -> Self {
        let mut entries: Entries = BTreeMap::new();
        let mut count = 0usize;
        for (kind, key, value) in raw {
            let bucket = entries.entry(kind.to_owned()).or_default();
            if bucket
                .insert(
                    key,
                    Entry {
                        value,
                        by: Source::Agent,
                        author: None,
                        time_ms: 0,
                        revision: 1,
                    },
                )
                .is_none()
            {
                count += 1;
            }
        }
        Self {
            revision: 1,
            entries,
            count,
            bytes: 0,
            left_out: 0,
            derived: OnceLock::new(),
            memo: Memo::default(),
            recent: Recent::default(),
        }
    }

    /// The change counter: 0 for a binary without annotations. Every
    /// applied batch adds one.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn len(&self) -> usize {
        self.count
    }

    /// A value derived from this set (which never changes), built once and
    /// kept with the set under `key` (at most [`MAX_MEMO`] keys; beyond
    /// that it is built each time).
    pub fn memo<T: std::any::Any + Send + Sync>(
        &self,
        key: &str,
        build: impl FnOnce() -> T,
    ) -> Arc<T> {
        let Ok(value) = self.try_memo(key, || Ok::<_, std::convert::Infallible>(build()));
        value
    }

    /// [`Self::memo`] of a value that cannot always be built. A failure is
    /// not kept.
    pub fn try_memo<T: std::any::Any + Send + Sync, E>(
        &self,
        key: &str,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<Arc<T>, E> {
        if let Ok(memo) = self.memo.0.lock()
            && let Some(known) = memo.get(key)
            && let Ok(known) = known.clone().downcast::<T>()
        {
            return Ok(known);
        }
        let value = Arc::new(build()?);
        if let Ok(mut memo) = self.memo.0.lock()
            && memo.len() < MAX_MEMO
        {
            memo.insert(key.to_owned(), value.clone());
        }
        Ok(value)
    }

    /// A value derived from this set that is too large to keep for every
    /// key ([`Self::memo`]): the last [`MAX_RECENT`] asked for are kept, in
    /// [`MAX_RECENT_BYTES`] by what `size` says of each.
    pub fn recent<T: std::any::Any + Send + Sync>(
        &self,
        key: &str,
        size: impl FnOnce(&T) -> usize,
        build: impl FnOnce() -> Result<T>,
    ) -> Result<Arc<T>> {
        if let Ok(mut recent) = self.recent.0.lock()
            && let Some(at) = recent.iter().position(|known| known.key == key)
            && let Ok(value) = recent[at].value.clone().downcast::<T>()
        {
            recent[at..].rotate_left(1);
            return Ok(value);
        }
        let value = Arc::new(build()?);
        let bytes = size(&value);
        if let Ok(mut recent) = self.recent.0.lock() {
            recent.retain(|known| known.key != key);
            while recent.len() >= MAX_RECENT
                || !recent.is_empty()
                    && recent
                        .iter()
                        .fold(bytes, |sum, known| sum.saturating_add(known.bytes))
                        > MAX_RECENT_BYTES
            {
                recent.remove(0);
            }
            recent.push(RecentValue {
                key: key.to_owned(),
                bytes,
                value: value.clone(),
            });
        }
        Ok(value)
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Say in `answer`, in its `debug_info` block, that wrong entries were
    /// left out of this set.
    pub fn note_left_out(&self, answer: &mut Value) {
        if self.left_out > 0 && answer.is_object() {
            answer["debug_info"]["left_out"] = json!(format!(
                "{} entries that an earlier version read from the debug information of this relocatable object are not shown: their names or addresses are wrong. The next decompile removes them, and reads the object's own debug information again if it has any.",
                self.left_out
            ));
        }
    }

    pub fn get(&self, kind: &str, key: &str) -> Option<&Entry> {
        self.entries.get(kind)?.get(key)
    }

    /// The entries of one kind, in key order.
    pub fn kind<'a>(&'a self, kind: &str) -> impl Iterator<Item = (&'a str, &'a Entry)> + 'a {
        self.entries
            .get(kind)
            .into_iter()
            .flat_map(|entries| entries.iter().map(|(key, entry)| (key.as_str(), entry)))
    }

    /// The entries of one kind whose key starts with `prefix`, in key order.
    pub fn prefixed<'a>(
        &'a self,
        kind: &str,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a Entry)> + 'a {
        self.entries.get(kind).into_iter().flat_map(move |entries| {
            entries
                .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
                .take_while(move |(key, _)| key.starts_with(prefix))
                .map(|(key, entry)| (key.as_str(), entry))
        })
    }

    /// Every entry whose key starts with `prefix` (compared byte for byte)
    /// as `(kind, key, entry)`, in kind and key order. Reads only the
    /// matching keys of each kind.
    pub fn iter_prefixed<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a str, &'a Entry)> + 'a {
        self.entries.iter().flat_map(move |(kind, entries)| {
            entries
                .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
                .take_while(move |(key, _)| key.starts_with(prefix))
                .map(move |(key, entry)| (kind.as_str(), key.as_str(), entry))
        })
    }

    /// Every entry as `(kind, key, entry)`, in kind and key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str, &Entry)> + '_ {
        self.entries.iter().flat_map(|(kind, entries)| {
            entries
                .iter()
                .map(move |(key, entry)| (kind.as_str(), key.as_str(), entry))
        })
    }

    /// The kinds present, with their entry counts.
    pub fn kinds(&self) -> impl Iterator<Item = (&str, usize)> + '_ {
        self.entries
            .iter()
            .map(|(kind, entries)| (kind.as_str(), entries.len()))
    }

    fn derived(&self) -> &Derived {
        self.derived.get_or_init(|| {
            let mut derived = Derived::default();
            for (kind, function) in [(FUNCTION_NAME, true), (GLOBAL_NAME, false)] {
                for (key, entry) in self.kind(kind) {
                    let (Some(address), Some(name)) =
                        (parse_address_key(key), entry.value.as_str())
                    else {
                        continue;
                    };
                    let names = if function {
                        &mut derived.function_names
                    } else {
                        &mut derived.global_names
                    };
                    names.insert(address, name.to_owned());
                    derived.by_name.insert(name.to_owned(), (address, function));
                }
            }
            derived
        })
    }

    /// The annotated name of the function that starts at `address`.
    pub fn function_name(&self, address: u64) -> Option<&str> {
        self.derived()
            .function_names
            .get(&address)
            .map(String::as_str)
    }

    /// The annotated name of the global or data address.
    pub fn global_name(&self, address: u64) -> Option<&str> {
        self.derived()
            .global_names
            .get(&address)
            .map(String::as_str)
    }

    /// The address an annotated function or global name denotes, and
    /// whether the name is a function's.
    pub fn named(&self, name: &str) -> Option<(u64, bool)> {
        self.derived().by_name.get(name).copied()
    }

    /// Annotated function and global names that match, as
    /// `(address, name, names a function)`, in address order.
    pub fn search_names(
        &self,
        text: &str,
        contains: bool,
        ignore_case: bool,
    ) -> Vec<(u64, &str, bool)> {
        let needle = if ignore_case {
            text.to_lowercase()
        } else {
            text.to_owned()
        };
        let mut found: Vec<(u64, &str, bool)> = self
            .derived()
            .by_name
            .iter()
            .filter(|(name, _)| {
                let folded;
                let name = if ignore_case {
                    folded = name.to_lowercase();
                    folded.as_str()
                } else {
                    name.as_str()
                };
                if contains {
                    name.contains(&needle)
                } else {
                    name == needle
                }
            })
            .map(|(name, &(address, function))| (address, name.as_str(), function))
            .collect();
        found.sort_unstable();
        found
    }

    /// A comment of `kind` ([`FUNCTION_COMMENT`] or [`ADDRESS_COMMENT`]).
    pub fn comment(&self, kind: &str, address: u64) -> Option<&str> {
        // Most sets hold no comment of a kind: skip the key allocation.
        let entries = self.entries.get(kind)?;
        entries.get(&address_key(address))?.value.as_str()
    }

    /// Insert an entry into an in-memory set (tests of other modules). What
    /// was derived from the set without it goes: elsewhere a set that is
    /// shown never changes.
    #[cfg(test)]
    pub(crate) fn insert_for_tests(&mut self, kind: &str, key: &str, entry: Entry) {
        let _ = self.insert(kind, key, entry);
        self.memo = Memo::default();
        self.recent = Recent::default();
    }

    /// Insert or replace an entry. Returns the entry it replaced.
    fn insert(&mut self, kind: &str, key: &str, entry: Entry) -> Option<Entry> {
        let added = entry_bytes(kind, key, &entry.value);
        let kind_entries = match self.entries.get_mut(kind) {
            Some(entries) => entries,
            None => self.entries.entry(kind.to_owned()).or_default(),
        };
        // Replacing keeps the stored key: no allocation.
        let old = match kind_entries.get_mut(key) {
            Some(slot) => Some(std::mem::replace(slot, entry)),
            None => {
                kind_entries.insert(key.to_owned(), entry);
                None
            }
        };
        match &old {
            Some(old) => self.bytes -= entry_bytes(kind, key, &old.value),
            None => self.count += 1,
        }
        self.bytes += added;
        old
    }

    fn remove(&mut self, kind: &str, key: &str) -> Option<Entry> {
        let entries = self.entries.get_mut(kind)?;
        let old = entries.remove(key)?;
        if entries.is_empty() {
            self.entries.remove(kind);
        }
        self.count -= 1;
        self.bytes -= entry_bytes(kind, key, &old.value);
        Some(old)
    }
}

/// The key of an address-keyed kind: `0x` and lowercase hexadecimal digits
/// without leading zeros.
pub fn address_key(address: u64) -> String {
    format!("0x{address:x}")
}

/// The address of a canonical address key.
pub fn parse_address_key(key: &str) -> Option<u64> {
    let digits = key.strip_prefix("0x")?;
    if digits.is_empty()
        || digits.len() > 16
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

/// The key of a [`VARIABLE_NAME`] entry.
pub fn variable_key(function: u64, identifier: &str) -> String {
    format!("0x{function:x}/{identifier}")
}

/// The function entry and identifier of a [`VARIABLE_NAME`] key.
pub fn parse_variable_key(key: &str) -> Option<(u64, &str)> {
    let (address, identifier) = key.split_once('/')?;
    let address = parse_address_key(address)?;
    is_identifier(identifier, MAX_IDENTIFIER_BYTES).then_some((address, identifier))
}

fn is_identifier(text: &str, max: usize) -> bool {
    !text.is_empty()
        && text.len() <= max
        && !text.as_bytes()[0].is_ascii_digit()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// Names the pseudocode printer makes itself. An annotation that used one
/// would read as zword's own statement about another address or variable.
fn is_generated_name(name: &str) -> bool {
    let digits = |text: &str, hex: bool| {
        !text.is_empty()
            && text.bytes().all(|byte| {
                if hex {
                    byte.is_ascii_hexdigit()
                } else {
                    byte.is_ascii_digit()
                }
            })
    };
    name.strip_prefix("sub_")
        .is_some_and(|rest| digits(rest, true))
        || name
            .strip_prefix('v')
            .is_some_and(|rest| digits(rest, false))
        || name
            .strip_prefix("stack_")
            .is_some_and(|rest| digits(rest, true))
        || name.starts_with("unknown_")
        || name.starts_with("undefined_")
        || name.starts_with("__")
}

const RESERVED_WORDS: &[&str] = &[
    "auto",
    "bool",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "false",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "true",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "uint128_t",
    "flags",
];

/// Whether a name is a keyword or type of the pseudocode.
pub(crate) fn is_reserved_word(name: &str) -> bool {
    RESERVED_WORDS.contains(&name)
}

/// Check an annotated function or global name: 1 to 128 bytes of letters,
/// digits and `_ $ . : @ ? ~ < >`, not starting with a digit, and not a
/// name zword generates.
pub fn validate_name(name: &str) -> std::result::Result<(), String> {
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return Err(format!("a name must be 1 to {MAX_NAME_BYTES} bytes"));
    }
    if name
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_digit())
    {
        return Err("a name must not start with a digit".to_owned());
    }
    if let Some(bad) = name
        .chars()
        .find(|&c| !(c.is_alphanumeric() || "_$.:@?~<>".contains(c)))
    {
        return Err(format!(
            "a name holds letters, digits and _ $ . : @ ? ~ < > only, not {bad:?}"
        ));
    }
    if is_generated_name(name) {
        return Err(format!(
            "{name} has the form of a name zword generates (sub_<hex>, v<n>, stack_<hex>, unknown_, undefined_, __)"
        ));
    }
    Ok(())
}

/// Check an annotated variable name: a C identifier of at most 128 bytes
/// that is neither a C keyword, a fixed-width type, nor a generated name.
pub fn validate_variable_name(name: &str) -> std::result::Result<(), String> {
    if !is_identifier(name, MAX_NAME_BYTES) {
        return Err(format!(
            "a variable name is a C identifier of 1 to {MAX_NAME_BYTES} bytes"
        ));
    }
    if RESERVED_WORDS.contains(&name) {
        return Err(format!("{name} is a keyword or a type of the pseudocode"));
    }
    if is_generated_name(name) {
        return Err(format!(
            "{name} has the form of a name zword generates (sub_<hex>, v<n>, stack_<hex>, unknown_, undefined_, __)"
        ));
    }
    Ok(())
}

fn validate_text(text: &str, max: usize, what: &str) -> std::result::Result<(), String> {
    if text.is_empty() || text.len() > max {
        return Err(format!("{what} must be 1 to {max} bytes"));
    }
    if text
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\t')
    {
        return Err(format!(
            "{what} must not hold control characters other than newline and tab"
        ));
    }
    Ok(())
}

fn validate_kind(kind: &str) -> std::result::Result<(), String> {
    if kind.is_empty()
        || kind.len() > MAX_KIND_BYTES
        || !kind.as_bytes()[0].is_ascii_lowercase()
        || !kind
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_.".contains(&byte))
    {
        return Err(format!(
            "kind must be 1 to {MAX_KIND_BYTES} bytes of a-z, 0-9, _ and ., starting with a letter"
        ));
    }
    Ok(())
}

fn validate_key(kind: &str, key: &str) -> std::result::Result<(), String> {
    validate_kind(kind)?;
    if key.is_empty() || key.len() > MAX_KEY_BYTES || key.chars().any(char::is_control) {
        return Err(format!(
            "key must be 1 to {MAX_KEY_BYTES} bytes without control characters"
        ));
    }
    match kind {
        FUNCTION_NAME | FUNCTION_COMMENT | ADDRESS_COMMENT | GLOBAL_NAME | FUNCTION_DEFINITION => {
            if parse_address_key(key).is_none() {
                return Err(format!(
                    "the key of {kind} is an address: 0x and lowercase hexadecimal digits without leading zeros"
                ));
            }
        }
        VARIABLE_NAME => {
            if parse_variable_key(key).is_none() {
                return Err(
                    "the key of variable_name is 0x<function entry>/<identifier in the pseudocode>"
                        .to_owned(),
                );
            }
        }
        NOTE => {
            if key.len() > 64
                || !key
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
            {
                return Err(
                    "the key of a note is 1 to 64 bytes of letters, digits, _ . and -".to_owned(),
                );
            }
        }
        TAG => {
            if key.len() > 64 || key.trim() != key {
                return Err("a tag is 1 to 64 bytes without leading or trailing spaces".to_owned());
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_value(kind: &str, value: &Value) -> std::result::Result<(), String> {
    let size = serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len());
    if size > MAX_VALUE_BYTES {
        return Err(format!(
            "a value must serialize to at most {MAX_VALUE_BYTES} bytes"
        ));
    }
    if value.is_null() {
        return Err("a value must not be null; remove the entry instead".to_owned());
    }
    let text = |what: &str| {
        value
            .as_str()
            .ok_or_else(|| format!("the value of {kind} is {what}, a string"))
    };
    match kind {
        FUNCTION_NAME | GLOBAL_NAME => validate_name(text("a name")?),
        FUNCTION_COMMENT | ADDRESS_COMMENT => {
            validate_text(text("a comment")?, MAX_COMMENT_BYTES, "a comment")
        }
        NOTE => validate_text(text("text")?, MAX_NOTE_BYTES, "a note"),
        TAG => {
            if value == &Value::Bool(true) {
                Ok(())
            } else {
                Err("the value of a tag is true".to_owned())
            }
        }
        FUNCTION_DEFINITION => match value.as_object() {
            Some(object)
                if object.iter().all(|(key, mode)| {
                    key == "arm_mode" && matches!(mode.as_str(), Some("arm" | "thumb"))
                }) =>
            {
                Ok(())
            }
            _ => Err(
                "the value of function_definition is {} or {\"arm_mode\": \"arm\" | \"thumb\"}"
                    .to_owned(),
            ),
        },
        VARIABLE_NAME => {
            let object = value
                .as_object()
                .ok_or("the value of variable_name is an object with name and pin")?;
            if object.keys().any(|key| key != "name" && key != "pin") {
                return Err("a variable_name value holds name and pin only".to_owned());
            }
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .ok_or("a variable_name value needs a name string")?;
            validate_variable_name(name)?;
            match object.get("pin") {
                None | Some(Value::Null) => Ok(()),
                Some(Value::String(pin))
                    if pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit()) =>
                {
                    Ok(())
                }
                Some(_) => Err("pin is a 64-digit decompilation artifact ID or null".to_owned()),
            }
        }
        _ => Ok(()),
    }
}

fn validate_author(author: Option<&str>) -> std::result::Result<(), String> {
    match author {
        Some(author)
            if author.is_empty()
                || author.len() > MAX_AUTHOR_BYTES
                || author.chars().any(char::is_control) =>
        {
            Err(format!(
                "author must be 1 to {MAX_AUTHOR_BYTES} bytes without control characters"
            ))
        }
        _ => Ok(()),
    }
}

/// One change to a set.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// Create or replace the entry. Author and time are the batch's.
    Set {
        kind: String,
        key: String,
        value: Value,
    },
    /// As `Set`, keeping the source, author and time an entry had
    /// elsewhere (an import of an exported set).
    Restore {
        kind: String,
        key: String,
        value: Value,
        by: Option<Source>,
        author: Option<String>,
        time_ms: Option<u64>,
    },
    /// Delete the entry. Removing an absent entry changes nothing.
    Remove { kind: String, key: String },
}

impl Edit {
    pub fn set(kind: &str, key: impl Into<String>, value: impl Into<Value>) -> Self {
        Self::Set {
            kind: kind.to_owned(),
            key: key.into(),
            value: value.into(),
        }
    }

    pub fn remove(kind: &str, key: impl Into<String>) -> Self {
        Self::Remove {
            kind: kind.to_owned(),
            key: key.into(),
        }
    }

    pub fn kind(&self) -> &str {
        match self {
            Self::Set { kind, .. } | Self::Restore { kind, .. } | Self::Remove { kind, .. } => kind,
        }
    }

    pub fn key(&self) -> &str {
        match self {
            Self::Set { key, .. } | Self::Restore { key, .. } | Self::Remove { key, .. } => key,
        }
    }
}

/// Who writes a batch and on which state.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteOptions<'a> {
    /// A user or an agent batch, kept with every entry the batch sets.
    pub by: Source,
    /// A label for the writer, kept with every entry the batch sets.
    pub author: Option<&'a str>,
    /// Apply only when the set is at this revision; otherwise the result is
    /// [`Applied::Conflict`].
    pub expected_revision: Option<u64>,
}

/// What one edit of an applied batch did.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Created,
    /// The entry had this value, author and time before. Boxed: a batch's
    /// outcomes are mostly `Created`, which then take two words each.
    Changed(Box<Entry>),
    /// The entry already had the value.
    Unchanged,
    /// The removed entry.
    Removed(Box<Entry>),
    /// Nothing to remove.
    Absent,
}

impl Outcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Changed(_) => "changed",
            Self::Unchanged => "unchanged",
            Self::Removed(_) => "removed",
            Self::Absent => "absent",
        }
    }

    pub fn previous(&self) -> Option<&Entry> {
        match self {
            Self::Changed(entry) | Self::Removed(entry) => Some(entry.as_ref()),
            _ => None,
        }
    }
}

/// Why an edit was refused. `index` counts the edits of the batch from 0.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditError {
    pub index: usize,
    pub message: String,
}

/// The result of [`apply`].
#[derive(Debug, Clone, PartialEq)]
pub enum Applied {
    /// The batch is revision `revision`. `outcomes` has one item per edit.
    Applied {
        revision: u64,
        outcomes: Vec<Outcome>,
    },
    /// Every edit was already true. No revision was written.
    Unchanged {
        revision: u64,
        outcomes: Vec<Outcome>,
    },
    /// At least one edit is invalid. Nothing was applied.
    Rejected {
        revision: u64,
        errors: Vec<EditError>,
    },
    /// The set is not at the expected revision. Nothing was applied.
    Conflict { revision: u64, expected: u64 },
}

#[derive(Serialize, Deserialize)]
struct StoredEdit {
    op: String,
    kind: String,
    key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    by: Option<Source>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    time_ms: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct StoredRevision {
    format: String,
    version: u32,
    binary_id: String,
    revision: u64,
    time_ms: u64,
    #[serde(default)]
    by: Source,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<String>,
    edits: Vec<StoredEdit>,
}

#[derive(Serialize, Deserialize)]
struct StoredEntry {
    kind: String,
    key: String,
    #[serde(flatten)]
    entry: Entry,
}

#[derive(Serialize, Deserialize)]
struct StoredSnapshot {
    format: String,
    version: u32,
    binary_id: String,
    revision: u64,
    entries: Vec<StoredEntry>,
}

/// One batch of the log, as history shows it.
#[derive(Debug, Clone)]
pub struct Revision {
    pub revision: u64,
    pub time_ms: u64,
    pub by: Source,
    pub author: Option<String>,
    pub edits: Vec<LoggedEdit>,
}

/// One edit of a logged batch.
#[derive(Debug, Clone)]
pub struct LoggedEdit {
    pub kind: String,
    pub key: String,
    /// The value set, or `None` for a removal.
    pub value: Option<Value>,
    pub by: Source,
    pub author: Option<String>,
    pub time_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis() as u64)
}

/// The directory of a binary's annotation set. `Ok(None)` when the set does
/// not exist and `create` is false.
fn set_directory(root: &Path, binary_id: &str, create: bool) -> Result<Option<PathBuf>> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    let names = [
        "objects",
        &binary_id[..2],
        binary_id.as_str(),
        "annotations",
        "v1",
    ];
    let mut requested = root.to_owned();
    for name in names.iter().copied() {
        requested.push(name);
    }
    if !create {
        match fs::symlink_metadata(&requested) {
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).context("opening the annotation set"),
            Ok(_) => {}
        }
        #[cfg(target_os = "macos")]
        macos_path_trust::admit_original_path(
            &requested,
            ObjectKind::ContainerForConfidentialFile,
            false,
        )
        .with_context(|| macos_path_trust::refusal("annotation set directory", &requested))?;
        let directory = store::store_directory(root, &names, false)?;
        #[cfg(windows)]
        {
            store::trust::admit_local_cached_directory(root, &directory)?;
            // Another process may be creating the set, and makes the log after
            // the directory. Nothing was published then. A snapshot is made
            // from a log, so one without a log is no new set.
            let log = directory.join("log");
            if fs::symlink_metadata(&log).is_err_and(|error| error.kind() == ErrorKind::NotFound)
                && !has_snapshot(&directory)?
            {
                return Ok(None);
            }
            store::trust::admit_local_cached_directory(root, &log)?;
        }
        #[cfg(target_os = "macos")]
        let directory = admitted_set_directory(directory)?;
        return Ok(Some(directory));
    }
    #[cfg(target_os = "macos")]
    macos_path_trust::admit_original_path(
        &requested,
        ObjectKind::ContainerForConfidentialFile,
        true,
    )
    .with_context(|| macos_path_trust::refusal("annotation set directory", &requested))?;
    // Annotations belong to a binary of this store.
    let object = store::object_directory(root, &binary_id, false)
        .ok()
        .with_context(|| format!("binary {binary_id} is not in this store: import it first"))?;
    ensure!(object.is_dir(), "binary {binary_id} is not in this store");
    let directory = store::store_directory(root, &names, true)?;
    #[cfg(target_os = "macos")]
    let directory = admitted_set_directory(directory)?;
    #[cfg(target_os = "macos")]
    let _directory_handle = private_annotation_directory(&directory)?;
    for child in ["log", "tmp"] {
        #[cfg(target_os = "macos")]
        let created = store::private_directory_builder(false).create(directory.join(child));
        #[cfg(all(not(target_os = "macos"), not(windows)))]
        let created = fs::create_dir(directory.join(child));
        #[cfg(not(windows))]
        match created {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error).context("creating the annotation set"),
        }
        #[cfg(windows)]
        store::ensure_store_directory(root, &directory.join(child))?;
        #[cfg(target_os = "macos")]
        let _child_handle = private_annotation_directory(&directory.join(child))?;
    }
    Ok(Some(directory))
}

#[cfg(target_os = "macos")]
fn admitted_set_directory(directory: PathBuf) -> Result<PathBuf> {
    let resolved = directory.canonicalize()?;
    macos_path_trust::admit_original_path(
        &resolved,
        ObjectKind::ContainerForConfidentialFile,
        false,
    )
    .with_context(|| macos_path_trust::refusal("annotation set directory", &resolved))?;
    let _held = private_annotation_directory(&resolved)?;
    Ok(resolved)
}

fn log_path(directory: &Path, revision: u64) -> PathBuf {
    directory.join("log").join(format!("{revision:010}.json"))
}

fn snapshot_path(directory: &Path, revision: u64) -> PathBuf {
    directory.join(format!("snapshot-{revision:010}.json"))
}

/// Read a framed file: a JSON object, a newline, the SHA-256 of the object.
/// `Ok(None)` when the file does not exist.
fn read_framed(directory: &Path, path: &Path, max_bytes: u64) -> Result<Option<Vec<u8>>> {
    #[cfg(not(windows))]
    let _ = directory;
    #[cfg(target_os = "macos")]
    let opened = macos_path_trust::admit_open_path(path, ObjectKind::ConfidentialFile);
    #[cfg(not(target_os = "macos"))]
    let opened = File::open(path);
    let file = match opened {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    #[cfg(target_os = "macos")]
    private_annotation_file(&file)?;
    #[cfg(windows)]
    store::trust::admit_local_cached_file(annotation_store_root(directory)?, path, &file)?;
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "{} is not a file", path.display());
    ensure!(
        metadata.len() <= max_bytes + 66,
        "{} exceeds {max_bytes} bytes",
        path.display()
    );
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(max_bytes + 67).read_to_end(&mut bytes)?;
    // body, '\n', 64 hex digits, '\n'
    ensure!(
        bytes.len() >= 66 && bytes.len() as u64 <= max_bytes + 66,
        "{} is truncated",
        path.display()
    );
    let split = bytes.len() - 66;
    let (body, trailer) = bytes.split_at(split);
    ensure!(
        trailer[0] == b'\n' && trailer[65] == b'\n',
        "{} has no digest line",
        path.display()
    );
    let digest = format!("{:x}", Sha256::digest(body));
    ensure!(
        digest.as_bytes() == &trailer[1..65],
        "{} does not match its digest",
        path.display()
    );
    bytes.truncate(split);
    Ok(Some(bytes))
}

#[cfg(windows)]
fn annotation_store_root(directory: &Path) -> Result<&Path> {
    let annotations = directory
        .parent()
        .context("annotation directory has no parent")?;
    let object = annotations
        .parent()
        .context("annotation directory has no object")?;
    let shard = object.parent().context("annotation object has no shard")?;
    let objects = shard
        .parent()
        .context("annotation shard has no objects directory")?;
    let root = objects
        .parent()
        .context("annotation set has no store root")?;
    let binary_id = object
        .file_name()
        .and_then(|name| name.to_str())
        .context("annotation object has no binary ID")?;
    ensure!(
        directory.file_name().and_then(|name| name.to_str()) == Some("v1")
            && annotations.file_name().and_then(|name| name.to_str()) == Some("annotations")
            && objects.file_name().and_then(|name| name.to_str()) == Some("objects")
            && store::validate_binary_id(binary_id).is_ok()
            && shard.file_name().and_then(|name| name.to_str()) == Some(&binary_id[..2]),
        "annotation set is not below a store object"
    );
    Ok(root)
}

/// A writer that counts the bytes it passes on.
struct Counted<W> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.written += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A writer that hashes the bytes it passes on.
struct Hashed<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> Write for Hashed<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.hasher.update(&bytes[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// The length of `value` as JSON, computed without keeping the bytes.
fn json_len(value: &impl Serialize) -> Result<u64> {
    let mut counted = Counted {
        inner: std::io::sink(),
        written: 0,
    };
    serde_json::to_writer(&mut counted, value)?;
    Ok(counted.written)
}

/// The length of `value` as JSON (`serde_json::to_vec(value)?.len()`),
/// counted without building the bytes.
pub(crate) fn json_size(value: &impl Serialize) -> Option<usize> {
    json_len(value).ok().map(|length| length as usize)
}

/// Write `value` as JSON, a newline, the SHA-256 of the JSON in hex, and a
/// newline (the framing [`read_framed`] checks) without building the bytes
/// in memory. Returns the length of the JSON.
fn write_framed(out: &mut dyn Write, value: &impl Serialize) -> Result<u64> {
    let mut hashed = Hashed {
        inner: Counted {
            inner: out,
            written: 0,
        },
        hasher: Sha256::new(),
    };
    let mut buffered = std::io::BufWriter::with_capacity(64 * 1024, &mut hashed);
    serde_json::to_writer(&mut buffered, value)?;
    buffered.flush()?;
    drop(buffered);
    let Hashed { inner, hasher } = hashed;
    let body = inner.written;
    let out = inner.inner;
    let mut trailer = Vec::with_capacity(66);
    trailer.push(b'\n');
    trailer.extend_from_slice(format!("{:x}", hasher.finalize()).as_bytes());
    trailer.push(b'\n');
    out.write_all(&trailer)?;
    Ok(body)
}

/// Write a staging file's bytes with `write` and count them.
fn stage_file(file: &File, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<u64> {
    let mut counted = Counted {
        inner: file,
        written: 0,
    };
    write(&mut counted)?;
    counted.flush()?;
    Ok(counted.written)
}

/// `body` framed as [`write_framed`] frames JSON (tests write damaged files).
#[cfg(test)]
fn framed(body: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(body.len() + 66);
    bytes.extend_from_slice(body);
    bytes.push(b'\n');
    bytes.extend_from_slice(format!("{:x}", Sha256::digest(body)).as_bytes());
    bytes.push(b'\n');
    bytes
}

/// [`publish`] of bytes already in memory.
#[cfg(all(test, any(windows, target_os = "macos")))]
fn publish_bytes(directory: &Path, target: &Path, bytes: &[u8]) -> Result<bool> {
    publish(directory, target, |out| Ok(out.write_all(bytes)?))
}

fn staging_path(directory: &Path) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    directory.join("tmp").join(format!(
        "{}-{nanos}-{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ))
}

/// Stage the bytes `write` writes and publish them under `target`, which
/// must not exist. `Ok(false)` when it exists: another writer published
/// first. `write` streams into the staging file, so a large file is never
/// held in memory.
#[cfg(all(not(target_os = "macos"), not(windows)))]
fn publish(
    directory: &Path,
    target: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<bool> {
    let staged = staging_path(directory);
    let stage = || -> Result<()> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)?;
        stage_file(&file, write)?;
        file.sync_all()?;
        Ok(())
    };
    if let Err(error) = stage() {
        let _ = fs::remove_file(&staged);
        return Err(error).context("staging an annotation file");
    }
    let linked = crate::store::publish_new(&staged, target);
    let _ = fs::remove_file(&staged);
    match linked {
        Ok(()) => {
            if let Some(parent) = target.parent() {
                store::sync_directory(parent)?;
            }
            Ok(true)
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error).with_context(|| {
            format!(
                "publishing {} (the store's file system must support hard links)",
                target.display()
            )
        }),
    }
}

#[cfg(windows)]
fn publish(
    directory: &Path,
    target: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<bool> {
    let temporary_directory = directory.join("tmp");
    let parent = target.parent().context("annotation target has no parent")?;
    for path in [directory, &temporary_directory, parent] {
        windows_profile::verify_confidential_directory(path)?;
    }
    let staged = staging_path(directory);
    let file = windows_profile::create_private_generated_file(&staged)
        .context("creating a private annotation staging file")?;
    let result = (|| -> Result<bool> {
        for path in [directory, &temporary_directory, parent] {
            windows_profile::verify_confidential_directory(path)?;
        }
        let length = stage_file(&file, write)?;
        file.sync_all()?;
        windows_profile::verify_private_file(&file)?;
        ensure!(
            file.metadata()?.len() == length,
            "annotation staging length changed"
        );
        for path in [directory, &temporary_directory, parent] {
            windows_profile::verify_confidential_directory(path)?;
        }
        match fs::hard_link(&staged, target) {
            Ok(()) => {
                let published = File::open(target)?;
                windows_profile::verify_private_file(&published)?;
                ensure!(
                    published.metadata()?.len() == length,
                    "published annotation length changed"
                );
                store::sync_directory(parent)?;
                Ok(true)
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let existing = File::open(target)?;
                windows_profile::verify_private_file(&existing)?;
                Ok(false)
            }
            Err(error) => Err(error).with_context(|| {
                format!(
                    "publishing {} (the store's file system must support hard links)",
                    target.display()
                )
            }),
        }
    })();
    drop(file);
    let _ = fs::remove_file(&staged);
    result
}

#[cfg(target_os = "macos")]
fn publish(
    directory: &Path,
    target: &Path,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<bool> {
    let directory_handle = private_annotation_directory(directory)?;
    let temporary_directory = directory.join("tmp");
    let temporary_handle = private_annotation_directory(&temporary_directory)?;
    let parent = target.parent().context("annotation target has no parent")?;
    let parent_handle = private_annotation_directory(parent)?;
    let staged = staging_path(directory);
    let mut options = store::private_file_options();
    options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    let file = options
        .open(&staged)
        .context("creating a private annotation staging file")?;
    let result = (|| -> Result<bool> {
        private_annotation_file(&file)?;
        verify_annotation_directory(directory, &directory_handle)?;
        verify_annotation_directory(&temporary_directory, &temporary_handle)?;
        verify_annotation_directory(parent, &parent_handle)?;
        let length = stage_file(&file, write)?;
        file.sync_all()?;
        private_annotation_file(&file)?;
        let opened = file.metadata()?;
        ensure!(opened.len() == length, "annotation staging length changed");
        let named = fs::symlink_metadata(&staged)?;
        ensure!(
            named.is_file()
                && !named.file_type().is_symlink()
                && named.dev() == opened.dev()
                && named.ino() == opened.ino(),
            "annotation staging file changed before publication"
        );
        verify_annotation_directory(directory, &directory_handle)?;
        verify_annotation_directory(&temporary_directory, &temporary_handle)?;
        verify_annotation_directory(parent, &parent_handle)?;
        match fs::hard_link(&staged, target) {
            Ok(()) => {
                let published =
                    macos_path_trust::admit_open_path(target, ObjectKind::ConfidentialFile)
                        .with_context(|| {
                            macos_path_trust::refusal("published annotation file", target)
                        })?;
                private_annotation_file(&published)?;
                let metadata = published.metadata()?;
                ensure!(
                    metadata.dev() == opened.dev()
                        && metadata.ino() == opened.ino()
                        && metadata.len() == length,
                    "published annotation is not the staged file"
                );
                store::sync_directory(parent)?;
                Ok(true)
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let existing =
                    macos_path_trust::admit_open_path(target, ObjectKind::ConfidentialFile)
                        .with_context(|| {
                            macos_path_trust::refusal("existing annotation file", target)
                        })?;
                private_annotation_file(&existing)?;
                Ok(false)
            }
            Err(error) => Err(error).with_context(|| {
                format!(
                    "publishing {} (the store's file system must support hard links)",
                    target.display()
                )
            }),
        }
    })();
    drop(file);
    let _ = fs::remove_file(&staged);
    result
}

fn parse_revision(bytes: &[u8], binary_id: &str, revision: u64) -> Result<Revision> {
    let stored: StoredRevision = serde_json::from_slice(bytes)?;
    ensure!(
        stored.format == REVISION_FORMAT && stored.version == FORMAT_VERSION,
        "unknown revision format {} version {}",
        stored.format,
        stored.version
    );
    ensure!(
        stored.binary_id.eq_ignore_ascii_case(binary_id),
        "the revision belongs to another binary"
    );
    ensure!(
        stored.revision == revision,
        "the file holds revision {}",
        stored.revision
    );
    ensure!(
        stored.edits.len() <= MAX_ENTRIES,
        "the revision holds too many edits"
    );
    validate_author(stored.author.as_deref()).map_err(anyhow::Error::msg)?;
    let mut edits = Vec::with_capacity(stored.edits.len());
    for edit in stored.edits {
        // The log is this module's own output, but a damaged or foreign
        // file must not put an unbounded or malformed entry into a set.
        validate_key(&edit.kind, &edit.key).map_err(anyhow::Error::msg)?;
        validate_author(edit.author.as_deref()).map_err(anyhow::Error::msg)?;
        let value = match (edit.op.as_str(), edit.value) {
            ("set", Some(value)) => {
                validate_value(&edit.kind, &value).map_err(anyhow::Error::msg)?;
                Some(value)
            }
            ("remove", None) => None,
            (op, _) => bail!("malformed {op} edit"),
        };
        edits.push(LoggedEdit {
            kind: edit.kind,
            key: edit.key,
            value,
            by: edit.by.unwrap_or(stored.by),
            author: edit.author.or_else(|| stored.author.clone()),
            time_ms: edit.time_ms.unwrap_or(stored.time_ms),
        });
    }
    Ok(Revision {
        revision,
        time_ms: stored.time_ms,
        by: stored.by,
        author: stored.author,
        edits,
    })
}

/// Read one revision of the log. `Ok(None)` when it was never published.
pub fn read_revision(root: &Path, binary_id: &str, revision: u64) -> Result<Option<Revision>> {
    let Some(directory) = set_directory(root, binary_id, false)? else {
        return Ok(None);
    };
    read_log(&directory, binary_id, revision)
}

/// Whether an entry of `kind` that the set does not hold at `revision` was
/// removed: the newest batch of the log with a key that `is` the one asked
/// for decides. Reads back to that batch, or the whole log when there is
/// none; `is` gets only keys the log has.
pub fn was_removed(
    root: &Path,
    binary_id: &str,
    revision: u64,
    kind: &str,
    mut is: impl FnMut(&str) -> Result<bool>,
) -> Result<bool> {
    for revision in (1..=revision).rev() {
        let batch = read_revision(root, binary_id, revision)?
            .with_context(|| format!("annotation revision {revision} is gone"))?;
        for edit in batch.edits.iter().rev().filter(|edit| edit.kind == kind) {
            if is(&edit.key)? {
                return Ok(edit.value.is_none());
            }
        }
    }
    Ok(false)
}

/// The entries removed after `revision` that `set` does not hold again, by
/// kind and key. What the writer `except` removed is left out: an import does
/// not take its own removals for those of a user. A removal without an author
/// counts. The log keeps every batch, so one that is missing is an error and
/// not an empty answer.
pub fn removed_since(
    root: &Path,
    binary_id: &str,
    set: &AnnotationSet,
    revision: u64,
    except: Option<&str>,
) -> Result<HashSet<(String, String)>> {
    let mut removed = HashSet::new();
    for revision in revision.saturating_add(1)..=set.revision() {
        let batch = read_revision(root, binary_id, revision)?
            .with_context(|| format!("annotation revision {revision} is gone"))?;
        let gone = batch
            .edits
            .into_iter()
            .filter(|edit| edit.value.is_none() && set.get(&edit.kind, &edit.key).is_none())
            .filter(|edit| except.is_none() || edit.author.as_deref() != except);
        removed.extend(gone.map(|edit| (edit.kind, edit.key)));
    }
    Ok(removed)
}

fn read_log(directory: &Path, binary_id: &str, revision: u64) -> Result<Option<Revision>> {
    let path = log_path(directory, revision);
    let Some(bytes) = read_framed(directory, &path, MAX_REVISION_BYTES)
        .with_context(|| format!("annotation revision {revision} is damaged"))?
    else {
        return Ok(None);
    };
    parse_revision(&bytes, binary_id, revision)
        .with_context(|| format!("annotation revision {revision} is damaged"))
        .map(Some)
}

fn replay(set: &mut AnnotationSet, revision: Revision) -> Result<()> {
    for edit in revision.edits {
        match edit.value {
            Some(value) => {
                let _ = set.insert(
                    &edit.kind,
                    &edit.key,
                    Entry {
                        value,
                        by: edit.by,
                        author: edit.author,
                        time_ms: edit.time_ms,
                        revision: revision.revision,
                    },
                );
            }
            None => {
                set.remove(&edit.kind, &edit.key);
            }
        }
    }
    ensure!(
        set.count <= MAX_ENTRIES && set.bytes <= MAX_SET_BYTES,
        "the annotation set exceeds its bounds at revision {}",
        revision.revision
    );
    set.revision = revision.revision;
    set.derived = OnceLock::new();
    set.memo = Memo::default();
    Ok(())
}

fn read_snapshot(directory: &Path, binary_id: &str, revision: u64) -> Result<AnnotationSet> {
    let bytes = read_framed(
        directory,
        &snapshot_path(directory, revision),
        MAX_SNAPSHOT_BYTES,
    )?
    .context("the snapshot is gone")?;
    let stored: StoredSnapshot = serde_json::from_slice(&bytes)?;
    ensure!(
        stored.format == SNAPSHOT_FORMAT
            && stored.version == FORMAT_VERSION
            && stored.binary_id.eq_ignore_ascii_case(binary_id)
            && stored.revision == revision
            && stored.entries.len() <= MAX_ENTRIES,
        "the snapshot header does not match"
    );
    let mut set = AnnotationSet::default();
    for stored in stored.entries {
        validate_key(&stored.kind, &stored.key).map_err(anyhow::Error::msg)?;
        validate_value(&stored.kind, &stored.entry.value).map_err(anyhow::Error::msg)?;
        ensure!(
            stored.entry.revision <= revision,
            "an entry is from the future"
        );
        let _ = set.insert(&stored.kind, &stored.key, stored.entry);
    }
    ensure!(
        set.bytes <= MAX_SET_BYTES,
        "the snapshot exceeds the set bound"
    );
    set.revision = revision;
    Ok(set)
}

/// Whether `directory` holds anything named like a snapshot.
#[cfg(windows)]
fn has_snapshot(directory: &Path) -> Result<bool> {
    for entry in fs::read_dir(directory).context("opening the annotation set")? {
        let name = entry.context("opening the annotation set")?.file_name();
        if name.to_string_lossy().starts_with("snapshot-") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Snapshot revisions present, newest first.
fn snapshot_revisions(directory: &Path) -> Vec<u64> {
    let mut revisions: Vec<u64> = fs::read_dir(directory)
        .into_iter()
        .flatten()
        .flatten()
        .take(4096)
        .filter_map(|entry| {
            let name = entry.file_name();
            let digits = name
                .to_str()?
                .strip_prefix("snapshot-")?
                .strip_suffix(".json")?;
            (digits.len() == 10).then(|| digits.parse().ok()).flatten()
        })
        .collect();
    revisions.sort_unstable_by(|left, right| right.cmp(left));
    revisions
}

/// Bring `set` up to the newest published revision.
fn catch_up(directory: &Path, binary_id: &str, set: &mut AnnotationSet) -> Result<()> {
    while let Some(revision) = read_log(directory, binary_id, set.revision + 1)? {
        replay(set, revision)?;
    }
    Ok(())
}

fn load_from_disk(directory: &Path, binary_id: &str) -> Result<AnnotationSet> {
    #[cfg(windows)]
    let mut unsafe_snapshot_revision = 0;
    let mut selected = None;
    for revision in snapshot_revisions(directory) {
        match read_snapshot(directory, binary_id, revision) {
            Ok(set) => {
                selected = Some(set);
                break;
            }
            #[cfg(windows)]
            Err(error)
                if error
                    .downcast_ref::<store::trust::UnsafeLocalCache>()
                    .is_some() =>
            {
                unsafe_snapshot_revision = unsafe_snapshot_revision.max(revision);
            }
            Err(_) => {}
        }
    }
    let mut set = selected.unwrap_or_default();
    catch_up(directory, binary_id, &mut set)?;
    #[cfg(windows)]
    if set.revision < unsafe_snapshot_revision {
        return Err(store::trust::UnsafeLocalCache.into());
    }
    Ok(set)
}

type Cache = Mutex<HashMap<(PathBuf, String), Arc<AnnotationSet>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(Cache::default)
}

fn cached(root: &Path, binary_id: &str) -> Option<Arc<AnnotationSet>> {
    cache()
        .lock()
        .ok()?
        .get(&(root.to_owned(), binary_id.to_owned()))
        .cloned()
}

#[cfg(windows)]
fn admit_cached_set(root: &Path, directory: &Path, revision: u64) -> Result<()> {
    if store::trust::origin(root) != store::trust::Origin::Local {
        return Ok(());
    }
    store::trust::admit_local_cached_directory(root, directory)?;
    store::trust::admit_local_cached_directory(root, &directory.join("log"))?;
    if revision > 0 {
        let path = log_path(directory, revision);
        let file = File::open(&path).map_err(|_| store::trust::UnsafeLocalCache)?;
        store::trust::admit_local_cached_file(root, &path, &file)?;
    }
    Ok(())
}

fn remember(root: &Path, binary_id: &str, set: &Arc<AnnotationSet>) {
    if let Ok(mut map) = cache().lock() {
        let key = (root.to_owned(), binary_id.to_owned());
        // Never put an older state over a newer one a racing thread stored.
        if map
            .get(&key)
            .is_some_and(|known| known.revision >= set.revision)
        {
            return;
        }
        if map.len() >= MAX_CACHED_SETS && !map.contains_key(&key) {
            map.clear();
        }
        map.insert(key, set.clone());
    }
}

/// The current annotation set of a binary, as every answer shows it
/// ([`shown`]).
pub fn load(root: &Path, binary_id: &str) -> Result<Arc<AnnotationSet>> {
    Ok(shown(root, binary_id, load_stored(root, binary_id)?))
}

/// `stored` without the wrong entries an earlier version read from a
/// relocatable object. They stay in the store until it is read again.
pub(crate) fn shown(root: &Path, id: &str, stored: Arc<AnnotationSet>) -> Arc<AnnotationSet> {
    let shown = stored.memo("shown", || {
        let id = id.to_ascii_lowercase();
        let wrong = crate::types::embedded::wrong_entries(root, &id, &stored);
        (!wrong.is_empty()).then(|| {
            let mut shown = (*stored).clone();
            for edit in &wrong {
                shown.remove(edit.kind(), edit.key());
            }
            shown.derived = OnceLock::new();
            shown.left_out = wrong.len();
            Arc::new(shown)
        })
    });
    (*shown).clone().unwrap_or(stored)
}

/// The current annotation set of a binary as it is stored, for a writer. A
/// binary without annotations has an empty set at revision 0. A set this
/// process loaded before is checked with one file lookup and extended by
/// the revisions published since.
pub fn load_stored(root: &Path, binary_id: &str) -> Result<Arc<AnnotationSet>> {
    let binary_id = binary_id.to_ascii_lowercase();
    // A set this process holds is current when its directory is still a
    // directory and the next revision is not published: two lookups. Any
    // other state (and every read of a file) goes through the checked
    // directory walk below.
    if let Some(known) = cached(root, &binary_id) {
        store::validate_binary_id(&binary_id)?;
        let mut path = root.to_owned();
        for name in ["objects", &binary_id[..2], &binary_id, "annotations", "v1"] {
            path.push(name);
        }
        if fs::symlink_metadata(&path)
            .is_ok_and(|metadata| metadata.is_dir() && !store::is_redirect(&metadata))
            && fs::symlink_metadata(log_path(&path, known.revision + 1))
                .is_err_and(|error| error.kind() == ErrorKind::NotFound)
        {
            #[cfg(windows)]
            admit_cached_set(root, &path, known.revision)?;
            return Ok(known);
        }
    }
    let Some(directory) = set_directory(root, &binary_id, false)? else {
        return Ok(empty());
    };
    let set = match cached(root, &binary_id) {
        Some(known) => {
            #[cfg(windows)]
            admit_cached_set(root, &directory, known.revision)?;
            match read_log(&directory, &binary_id, known.revision + 1)? {
                None => return Ok(known),
                Some(revision) => {
                    let mut set = (*known).clone();
                    replay(&mut set, revision)?;
                    catch_up(&directory, &binary_id, &mut set)?;
                    set
                }
            }
        }
        None => load_from_disk(&directory, &binary_id)?,
    };
    let set = Arc::new(set);
    remember(root, &binary_id, &set);
    Ok(set)
}

fn empty() -> Arc<AnnotationSet> {
    static EMPTY: OnceLock<Arc<AnnotationSet>> = OnceLock::new();
    EMPTY.get_or_init(Arc::default).clone()
}

/// The change counter of a binary's annotations: 0 when it has none.
pub fn revision(root: &Path, binary_id: &str) -> Result<u64> {
    Ok(load_stored(root, binary_id)?.revision())
}

/// Whether a key is plain text: letters, digits and printable ASCII other
/// than `\` and `"`. No line end of any kind, no invisible or
/// direction-changing character, no escape another tool could read.
pub fn is_plain_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_KEY_BYTES
        && key.chars().all(|c| match c {
            '\\' | '"' => false,
            ' '..='~' => true,
            c => !c.is_ascii() && c.is_alphanumeric(),
        })
}

/// A rule for new edits only: the key of a kind without a key rule of its
/// own is plain text. Keys of such kinds are printed by exports and shown
/// to agents. The loader does not apply it, so a store written before the
/// rule still opens; the exports encode whatever they find. The types
/// track (`type.*`) is left out: its keys are type names read from debug
/// information, which the exports never print.
fn validate_written_key(kind: &str, key: &str) -> std::result::Result<(), String> {
    match kind {
        FUNCTION_NAME | FUNCTION_COMMENT | ADDRESS_COMMENT | GLOBAL_NAME | VARIABLE_NAME | NOTE
        | TAG => Ok(()),
        kind if kind.starts_with("type.") => Ok(()),
        _ if is_plain_key(key) => Ok(()),
        _ => Err(format!(
            "the key of {kind} is 1 to {MAX_KEY_BYTES} bytes of letters, digits and printable ASCII other than \\ and \""
        )),
    }
}

/// A character that changes how the text around it is shown (bidirectional
/// overrides and isolates, the line and paragraph separators, a byte-order
/// mark) rather than standing for itself. Joiners stay allowed: scripts
/// need them.
fn hides_text(c: char) -> bool {
    matches!(
        c,
        '\u{61c}' | '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}'
    )
}

/// A rule for new edits only: the comment and note texts, and the shape of
/// a structure entry of the
/// interop track, whose fields an export lists.
fn validate_written_value(kind: &str, value: &Value) -> std::result::Result<(), String> {
    if matches!(kind, FUNCTION_COMMENT | ADDRESS_COMMENT | NOTE)
        && let Some(text) = value.as_str()
        && text.chars().any(hides_text)
    {
        return Err(format!(
            "the text of {kind} must not hold direction-changing, line or paragraph separator or byte-order characters (U+061C, U+200E, U+200F, U+2028 to U+202E, U+2066 to U+2069, U+FEFF): they make the text read differently from what it holds"
        ));
    }
    if kind != crate::interop::STRUCT {
        return Ok(());
    }
    let object = value
        .as_object()
        .ok_or("the value of interop.struct is an object with kind, size and members")?;
    match object.get("kind") {
        None => {}
        Some(Value::String(kind)) if ["struct", "union", "enum"].contains(&kind.as_str()) => {}
        Some(_) => {
            return Err("kind of an interop.struct value is struct, union or enum".to_owned());
        }
    }
    match object.get("size") {
        None | Some(Value::Null) => {}
        Some(size) if size.is_u64() => {}
        Some(_) => return Err("size of an interop.struct value is a byte count".to_owned()),
    }
    match object.get("members") {
        None | Some(Value::Array(_)) => Ok(()),
        Some(_) => Err("members of an interop.struct value is an array".to_owned()),
    }
}

/// Check one edit on its own. The state-dependent rules (unique names)
/// are checked on the state after the whole batch.
pub(crate) fn validate_edit(edit: &Edit) -> std::result::Result<(), String> {
    validate_key(edit.kind(), edit.key())?;
    validate_written_key(edit.kind(), edit.key())?;
    if let Edit::Set { kind, value, .. } | Edit::Restore { kind, value, .. } = edit {
        validate_written_value(kind, value)?;
    }
    match edit {
        Edit::Set { kind, value, .. } => validate_value(kind, value),
        Edit::Restore {
            kind,
            value,
            author,
            ..
        } => {
            validate_author(author.as_deref())?;
            validate_value(kind, value)
        }
        Edit::Remove { .. } => Ok(()),
    }
}

struct Staged {
    next: AnnotationSet,
    outcomes: Outcomes,
    /// The edits the revision logs, by index into the batch, in order.
    stored: Vec<u32>,
}

/// A [`StoredEdit`] as written: it borrows the batch's values instead of
/// copying them (the same fields in the same order, so the same bytes).
#[derive(Serialize)]
struct WrittenEdit<'a> {
    op: &'static str,
    kind: &'a str,
    key: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    by: Option<Source>,
    #[serde(skip_serializing_if = "Option::is_none")]
    author: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_ms: Option<u64>,
}

/// A [`StoredRevision`] as written.
#[derive(Serialize)]
struct WrittenRevision<'a> {
    format: &'static str,
    version: u32,
    binary_id: &'a str,
    revision: u64,
    time_ms: u64,
    by: Source,
    #[serde(skip_serializing_if = "Option::is_none")]
    author: Option<&'a str>,
    edits: WrittenEdits<'a>,
}

/// The logged edits of a staged batch, serialized one by one as
/// [`WrittenEdit`]s: a set's value is borrowed from the staged set, where
/// staging moved it, or from `values` (see [`Spare`]) when a later edit
/// of the batch replaced or removed it.
struct WrittenEdits<'a> {
    edits: &'a Batch,
    values: &'a Spare,
    next: &'a AnnotationSet,
    stored: &'a [u32],
}

impl Serialize for WrittenEdits<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeSeq};
        let mut sequence = serializer.serialize_seq(Some(self.stored.len()))?;
        for &index in self.stored {
            let index = index as usize;
            let edit = self.edits.get(index);
            let (kind, key) = (edit.kind(), edit.key());
            let (op, value, (by, author, time_ms)) = if edit.is_remove() {
                ("remove", None, (None, None, None))
            } else {
                let value = match self.values.get(index) {
                    Some(value) => value,
                    None => {
                        &self
                            .next
                            .get(kind, key)
                            .ok_or_else(|| S::Error::custom("a staged value is missing"))?
                            .value
                    }
                };
                ("set", Some(value), edit.own())
            };
            sequence.serialize_element(&WrittenEdit {
                op,
                kind,
                key,
                value,
                by,
                author,
                time_ms,
            })?;
        }
        sequence.end()
    }
}

/// A [`StoredEntry`] as written: borrowed from the set.
#[derive(Serialize)]
struct WrittenEntry<'a> {
    kind: &'a str,
    key: &'a str,
    #[serde(flatten)]
    entry: &'a Entry,
}

/// The entries of a set, serialized as [`WrittenEntry`]s one by one.
struct WrittenEntries<'a>(&'a AnnotationSet);

impl Serialize for WrittenEntries<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|(kind, key, entry)| WrittenEntry {
            kind,
            key,
            entry,
        }))
    }
}

/// A [`StoredSnapshot`] as written: borrowed from the set.
#[derive(Serialize)]
struct WrittenSnapshot<'a> {
    format: &'static str,
    version: u32,
    binary_id: &'a str,
    revision: u64,
    entries: WrittenEntries<'a>,
}

/// A batch while it is staged: its edits without their values (see
/// [`split_batch`]). Keys are kept in one buffer and kinds once each, so a
/// large batch takes a fraction of the memory of its [`Edit`]s.
#[derive(Debug, Default)]
struct Batch {
    kinds: Vec<String>,
    keys: String,
    edits: Vec<Pending>,
}

#[derive(Debug)]
struct Pending {
    /// The key: `keys[key_start..key_start + key_len]`.
    key_start: u32,
    key_len: u32,
    /// Index into `kinds`.
    kind: u32,
    remove: bool,
    /// What a [`Edit::Restore`] keeps of the entry; `None` for a set.
    restore: Option<Box<Restored>>,
}

/// The source, author and time a restored entry keeps.
#[derive(Debug)]
struct Restored {
    by: Option<Source>,
    author: Option<String>,
    time_ms: Option<u64>,
}

/// One edit of a [`Batch`].
#[derive(Clone, Copy)]
struct PendingEdit<'a> {
    kind: &'a str,
    key: &'a str,
    remove: bool,
    restore: Option<&'a Restored>,
}

impl Batch {
    fn len(&self) -> usize {
        self.edits.len()
    }

    fn get(&self, index: usize) -> PendingEdit<'_> {
        let edit = &self.edits[index];
        let start = edit.key_start as usize;
        PendingEdit {
            kind: &self.kinds[edit.kind as usize],
            key: &self.keys[start..start + edit.key_len as usize],
            remove: edit.remove,
            restore: edit.restore.as_deref(),
        }
    }

    fn iter(&self) -> impl Iterator<Item = PendingEdit<'_>> + '_ {
        (0..self.len()).map(|index| self.get(index))
    }
}

impl<'a> PendingEdit<'a> {
    fn kind(&self) -> &'a str {
        self.kind
    }

    fn key(&self) -> &'a str {
        self.key
    }

    fn is_remove(&self) -> bool {
        self.remove
    }

    /// The source, author and time the edit states for its entry.
    fn own(&self) -> (Option<Source>, Option<&'a str>, Option<u64>) {
        match self.restore {
            Some(restored) => (restored.by, restored.author.as_deref(), restored.time_ms),
            None => (None, None, None),
        }
    }
}

/// Split a batch into its edits and their values: slot `i` holds the value
/// of edit `i` (`None` for a removal).
fn split_batch(edits: Vec<Edit>) -> (Batch, Slots) {
    let key_bytes = edits.iter().map(|edit| edit.key().len()).sum();
    let mut batch = Batch {
        kinds: Vec::new(),
        keys: String::with_capacity(key_bytes),
        edits: Vec::with_capacity(edits.len()),
    };
    let mut kinds: HashMap<String, u32> = HashMap::new();
    let mut values = Slots::with_capacity(edits.len());
    for edit in edits {
        let (kind, key, restore, value) = match edit {
            Edit::Set { kind, key, value } => (kind, key, None, Some(value)),
            Edit::Restore {
                kind,
                key,
                value,
                by,
                author,
                time_ms,
            } => (
                kind,
                key,
                Some(Box::new(Restored {
                    by,
                    author,
                    time_ms,
                })),
                Some(value),
            ),
            Edit::Remove { kind, key } => (kind, key, None, None),
        };
        let kind = match kinds.get(&kind) {
            Some(&known) => known,
            None => {
                let index = batch.kinds.len() as u32;
                batch.kinds.push(kind.clone());
                kinds.insert(kind, index);
                index
            }
        };
        // A batch holds at most MAX_ENTRIES keys of MAX_KEY_BYTES each:
        // offsets fit 32 bits.
        let key_start = batch.keys.len() as u32;
        batch.keys.push_str(&key);
        batch.edits.push(Pending {
            key_start,
            key_len: key.len() as u32,
            kind,
            remove: value.is_none(),
            restore,
        });
        values.push(value);
    }
    (batch, values)
}

/// The value slots of a staged batch, in chunks: staging moves the values
/// in batch order, and a chunk whose values all moved is freed at once, so
/// the slots do not stay allocated beside the staged set. A value put back
/// into a freed chunk is kept apart.
#[derive(Debug, Default)]
struct Slots {
    chunks: Vec<Vec<Option<Value>>>,
    apart: HashMap<u32, Value>,
    len: usize,
}

impl Slots {
    const CHUNK: usize = 4096;

    fn with_capacity(capacity: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(capacity.div_ceil(Self::CHUNK)),
            apart: HashMap::new(),
            len: 0,
        }
    }

    fn push(&mut self, value: Option<Value>) {
        if self.len % Self::CHUNK == 0 {
            self.chunks.push(Vec::with_capacity(Self::CHUNK));
        }
        if let Some(chunk) = self.chunks.last_mut() {
            chunk.push(value);
        }
        self.len += 1;
    }

    fn slot(&mut self, index: usize) -> Option<&mut Option<Value>> {
        self.chunks
            .get_mut(index / Self::CHUNK)?
            .get_mut(index % Self::CHUNK)
    }

    fn take(&mut self, index: usize) -> Option<Value> {
        match self.slot(index) {
            Some(slot) => slot.take(),
            None => self.apart.remove(&(index as u32)),
        }
    }

    fn put(&mut self, index: usize, value: Value) {
        match self.slot(index) {
            Some(slot) => *slot = Some(value),
            None => {
                self.apart.insert(index as u32, value);
            }
        }
    }

    fn is_some(&self, index: usize) -> bool {
        match self
            .chunks
            .get(index / Self::CHUNK)
            .and_then(|chunk| chunk.get(index % Self::CHUNK))
        {
            Some(slot) => slot.is_some(),
            None => self.apart.contains_key(&(index as u32)),
        }
    }

    /// Free the chunk before `index` when `index` starts a chunk and every
    /// value of the one before has moved.
    fn release_before(&mut self, index: usize) {
        if index == 0 || index % Self::CHUNK != 0 {
            return;
        }
        if let Some(chunk) = self.chunks.get_mut(index / Self::CHUNK - 1)
            && chunk.iter().all(Option::is_none)
        {
            *chunk = Vec::new();
        }
    }

    /// The values still held, by index, in order.
    fn into_held(self) -> Vec<(u32, Value)> {
        let mut held: Vec<(u32, Value)> = self.apart.into_iter().collect();
        for (number, chunk) in self.chunks.into_iter().enumerate() {
            for (offset, value) in chunk.into_iter().enumerate() {
                if let Some(value) = value {
                    held.push(((number * Self::CHUNK + offset) as u32, value));
                }
            }
        }
        held.sort_unstable_by_key(|(index, _)| *index);
        held
    }

    #[cfg(test)]
    fn into_vec(self) -> Vec<Option<Value>> {
        let len = self.len;
        let mut values: Vec<Option<Value>> = std::iter::repeat_with(|| None).take(len).collect();
        for (index, value) in self.into_held() {
            values[index as usize] = Some(value);
        }
        values
    }
}

/// The values a staging left in the batch's slots (those a later edit
/// replaced or removed, and unchanged ones), by edit index: after staging,
/// almost every value is in the staged set.
struct Spare(Vec<(u32, Value)>);

impl Spare {
    /// Keep the values left in `values` and free its slots.
    fn take(values: Slots) -> Self {
        Self(values.into_held())
    }

    fn get(&self, index: usize) -> Option<&Value> {
        let at = self
            .0
            .binary_search_by_key(&(index as u32), |(slot, _)| *slot)
            .ok()?;
        Some(&self.0[at].1)
    }

    /// The slots back, for a batch of `len` edits.
    fn restore(self, len: usize) -> Slots {
        let mut values = Slots::with_capacity(len);
        let mut held = self.0.into_iter().peekable();
        for index in 0..len {
            let value = held
                .next_if(|(slot, _)| *slot as usize == index)
                .map(|(_, value)| value);
            values.push(value);
        }
        values
    }
}

/// Give the values a staging moved into `next` back to `values`, so the
/// batch can be staged again on another state.
fn unstage(mut next: AnnotationSet, edits: &Batch, values: &mut Slots, stored: &[u32]) {
    for &index in stored {
        let index = index as usize;
        let edit = edits.get(index);
        if edit.is_remove() || values.is_some(index) {
            continue;
        }
        if let Some(entry) = next
            .entries
            .get_mut(edit.kind())
            .and_then(|entries| entries.get_mut(edit.key()))
        {
            values.put(index, std::mem::take(&mut entry.value));
        }
    }
}

/// An entry of a staged set whose revision is the new one was set by an
/// earlier edit of the batch: give its value back to that edit's slot so
/// the revision can still log it. That edit is the last one before
/// `index` that set the key and was stored. `by_key` (the batch's sets in
/// key order, then batch order) is built on the first key a batch sets
/// twice, which most batches never do.
fn give_back(
    by_key: &mut Option<Vec<u32>>,
    edits: &Batch,
    stored: &[u32],
    values: &mut Slots,
    index: usize,
    value: Value,
) -> std::result::Result<u32, Value> {
    let order = |slot: u32| {
        let edit = edits.get(slot as usize);
        (edit.kind(), edit.key(), slot)
    };
    let by_key = by_key.get_or_insert_with(|| {
        let mut sets: Vec<u32> = (0..edits.len() as u32)
            .filter(|&slot| !edits.get(slot as usize).is_remove())
            .collect();
        sets.sort_unstable_by(|&left, &right| order(left).cmp(&order(right)));
        sets
    });
    let edit = edits.get(index);
    let (kind, key) = (edit.kind(), edit.key());
    let end = by_key.partition_point(|&slot| order(slot) < (kind, key, index as u32));
    for &slot in by_key[..end].iter().rev() {
        let earlier = edits.get(slot as usize);
        if (earlier.kind(), earlier.key()) != (kind, key) {
            break;
        }
        if stored.binary_search(&slot).is_ok() {
            values.put(slot as usize, value);
            return Ok(slot);
        }
    }
    Err(value)
}

/// The outcomes of a batch while it is staged: one byte per edit, and the
/// previous entries apart. The [`Vec<Outcome>`] is built when the batch is
/// done, after the staging buffers are freed. A previous entry an earlier
/// edit of the batch set has its value in that edit's slot (the second
/// field) until then, not a copy of it.
struct Outcomes {
    kinds: Vec<u8>,
    previous: Vec<(Box<Entry>, Option<u32>)>,
}

impl Outcomes {
    const CREATED: u8 = 0;
    const CHANGED: u8 = 1;
    const UNCHANGED: u8 = 2;
    const REMOVED: u8 = 3;
    const ABSENT: u8 = 4;

    fn with_capacity(capacity: usize) -> Self {
        Self {
            kinds: Vec::with_capacity(capacity),
            previous: Vec::new(),
        }
    }

    fn push(&mut self, kind: u8) {
        self.kinds.push(kind);
    }

    /// A change or removal of `entry`, whose value is in `slot` when an
    /// earlier edit of the batch set it.
    fn push_previous(&mut self, kind: u8, entry: Entry, slot: Option<u32>) {
        self.previous.push((Box::new(entry), slot));
        self.kinds.push(kind);
    }

    /// The outcomes, with the values kept in slots copied from `spare`.
    fn into_vec(self, spare: &Spare) -> Vec<Outcome> {
        let mut previous = self.previous.into_iter();
        let mut entry = || {
            let (mut entry, slot) = previous.next().expect("one previous entry per change");
            if let Some(value) = slot.and_then(|slot| spare.get(slot as usize)) {
                entry.value = value.clone();
            }
            entry
        };
        self.kinds
            .into_iter()
            .map(|kind| match kind {
                Self::CHANGED => Outcome::Changed(entry()),
                Self::REMOVED => Outcome::Removed(entry()),
                Self::UNCHANGED => Outcome::Unchanged,
                Self::ABSENT => Outcome::Absent,
                _ => Outcome::Created,
            })
            .collect()
    }
}

/// Every edit a batch may not hold, whatever the state it is applied to.
fn invalid_edits(edits: &[Edit]) -> Vec<EditError> {
    edits
        .iter()
        .enumerate()
        .filter_map(|(index, edit)| {
            validate_edit(edit)
                .err()
                .map(|message| EditError { index, message })
        })
        .collect()
}

/// Apply a batch of valid edits to a copy of `current`. Errors list every
/// refused edit.
///
/// The values of the batch are in `values` (see [`split_batch`]). Staging
/// moves each value it stores into the new set instead of copying it: one
/// copy of a large batch is held, not two. A value that a later edit of
/// the same batch replaces or removes goes back to its slot in `values`, so
/// the revision can still log it; [`unstage`] gives the rest back.
fn stage(
    current: &AnnotationSet,
    edits: &Batch,
    values: &mut Slots,
    options: &WriteOptions<'_>,
    time_ms: u64,
) -> std::result::Result<Staged, Vec<EditError>> {
    let mut errors = Vec::new();
    let revision = current.revision + 1;
    let mut next = current.clone();
    next.derived = OnceLock::new();
    let mut outcomes = Outcomes::with_capacity(edits.len());
    let mut stored: Vec<u32> = Vec::new();
    // See `give_back`.
    let mut by_key: Option<Vec<u32>> = None;
    for (index, edit) in edits.iter().enumerate() {
        values.release_before(index);
        let (kind, key) = (edit.kind(), edit.key());
        if edit.is_remove() {
            match next.remove(kind, key) {
                Some(mut old) => {
                    let mut slot = None;
                    if old.revision == revision {
                        let value = std::mem::take(&mut old.value);
                        match give_back(&mut by_key, edits, &stored, values, index, value) {
                            Ok(setter) => slot = Some(setter),
                            Err(value) => old.value = value,
                        }
                    }
                    stored.push(index as u32);
                    outcomes.push_previous(Outcomes::REMOVED, old, slot);
                }
                None => outcomes.push(Outcomes::ABSENT),
            }
        } else {
            let (own_by, own_author, own_time) = edit.own();
            let Some(value) = values.take(index) else {
                continue;
            };
            if next.get(kind, key).is_some_and(|old| old.value == value) {
                values.put(index, value);
                outcomes.push(Outcomes::UNCHANGED);
                continue;
            }
            let old = next.insert(
                kind,
                key,
                Entry {
                    value,
                    by: own_by.unwrap_or(options.by),
                    author: own_author.or(options.author).map(str::to_owned),
                    time_ms: own_time.unwrap_or(time_ms),
                    revision,
                },
            );
            stored.push(index as u32);
            match old {
                Some(mut old) => {
                    let mut slot = None;
                    if old.revision == revision {
                        let value = std::mem::take(&mut old.value);
                        match give_back(&mut by_key, edits, &stored, values, index, value) {
                            Ok(setter) => slot = Some(setter),
                            Err(value) => old.value = value,
                        }
                    }
                    outcomes.push_previous(Outcomes::CHANGED, old, slot);
                }
                None => outcomes.push(Outcomes::CREATED),
            }
        }
    }
    // Rules of the state after the batch, so a batch may swap two names.
    let mut names: HashMap<&str, (&str, &str)> = HashMap::new();
    let mut clashes: HashMap<(String, String), String> = HashMap::new();
    for kind in [FUNCTION_NAME, GLOBAL_NAME] {
        for (key, entry) in next.kind(kind) {
            let Some(name) = entry.value.as_str() else {
                continue;
            };
            if let Some((other_kind, other_key)) = names.insert(name, (kind, key)) {
                let message = |kind: &str, key: &str| {
                    format!(
                        "the name {name} is already the {kind} of {key}: names of functions and globals are unique in a binary"
                    )
                };
                clashes.insert(
                    (kind.to_owned(), key.to_owned()),
                    message(other_kind, other_key),
                );
                clashes.insert(
                    (other_kind.to_owned(), other_key.to_owned()),
                    message(kind, key),
                );
            }
        }
    }
    for (index, edit) in edits.iter().enumerate() {
        if edit.is_remove() {
            continue;
        }
        if !clashes.is_empty()
            && let Some(message) = clashes.get(&(edit.kind().to_owned(), edit.key().to_owned()))
        {
            errors.push(EditError {
                index,
                message: message.clone(),
            });
        }
        if edit.kind() == VARIABLE_NAME
            && let Some((function, identifier)) = parse_variable_key(edit.key())
            && let Some(name) = next
                .get(VARIABLE_NAME, edit.key())
                .and_then(|entry| entry.value["name"].as_str())
        {
            let prefix = format!("0x{function:x}/");
            if let Some((other, _)) = next.prefixed(VARIABLE_NAME, &prefix).find(|(key, entry)| {
                *key != edit.key() && entry.value["name"].as_str() == Some(name)
            }) {
                errors.push(EditError {
                    index,
                    message: format!(
                        "the name {name} is already given to {} in this function ({identifier} would share it)",
                        &other[prefix.len()..]
                    ),
                });
            }
        }
    }
    if next.count > MAX_ENTRIES {
        errors.push(EditError {
            index: edits.len().saturating_sub(1),
            message: format!("the set would exceed {MAX_ENTRIES} entries"),
        });
    }
    if next.bytes > MAX_SET_BYTES {
        errors.push(EditError {
            index: edits.len().saturating_sub(1),
            message: format!("the set would exceed {MAX_SET_BYTES} bytes"),
        });
    }
    if !errors.is_empty() {
        errors.sort_by_key(|error| error.index);
        return Err(errors);
    }
    next.revision = revision;
    Ok(Staged {
        next,
        outcomes,
        stored,
    })
}

/// Write the snapshot of `set` and drop snapshots older than the previous
/// one. A snapshot is a cache: failures are not errors.
fn write_snapshot(directory: &Path, binary_id: &str, set: &AnnotationSet) {
    let stored = WrittenSnapshot {
        format: SNAPSHOT_FORMAT,
        version: FORMAT_VERSION,
        binary_id,
        revision: set.revision,
        entries: WrittenEntries(set),
    };
    // Streamed: the snapshot of a large set is not built in memory.
    if publish(directory, &snapshot_path(directory, set.revision), |out| {
        write_framed(out, &stored).map(drop)
    })
    .is_err()
    {
        return;
    }
    for old in snapshot_revisions(directory)
        .into_iter()
        .filter(|&revision| revision + SNAPSHOT_INTERVAL < set.revision)
    {
        let _ = fs::remove_file(snapshot_path(directory, old));
    }
    // Staging files of writers that died: only regular files named as
    // `staging_path` names them (`<pid>-<nanos>-<sequence>.tmp`); anything
    // else in the directory is left alone.
    let staging_name = |name: &str| {
        name.strip_suffix(".tmp").is_some_and(|stem| {
            let parts: Vec<&str> = stem.split('-').collect();
            parts.len() == 3
                && parts
                    .iter()
                    .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        })
    };
    if let Ok(entries) = fs::read_dir(directory.join("tmp")) {
        for entry in entries.flatten().take(4096) {
            let ours = entry.file_name().to_str().is_some_and(staging_name)
                && entry.file_type().is_ok_and(|kind| kind.is_file());
            let stale = ours
                && entry
                    .metadata()
                    .and_then(|metadata| metadata.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age.as_secs() > STALE_STAGING_SECONDS);
            if stale {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Apply a batch of edits as one revision: all of them or none. Safe to
/// call from several threads and processes on one store at once.
pub fn apply(
    root: &Path,
    binary_id: &str,
    edits: &[Edit],
    options: &WriteOptions<'_>,
) -> Result<Applied> {
    apply_at(root, binary_id, edits, options, now_ms())
}

/// [`apply`] of a batch the caller gives up: its values move into the new
/// set instead of being copied, so a large batch (a debug-file import) is
/// held once while it is written.
pub fn apply_owned(
    root: &Path,
    binary_id: &str,
    edits: Vec<Edit>,
    options: &WriteOptions<'_>,
) -> Result<Applied> {
    apply_owned_at(root, binary_id, edits, options, now_ms())
}

/// [`apply`] with the batch's time given by the caller.
pub fn apply_at(
    root: &Path,
    binary_id: &str,
    edits: &[Edit],
    options: &WriteOptions<'_>,
    time_ms: u64,
) -> Result<Applied> {
    apply_owned_at(root, binary_id, edits.to_vec(), options, time_ms)
}

/// [`apply_owned`] with the batch's time given by the caller.
pub fn apply_owned_at(
    root: &Path,
    binary_id: &str,
    edits: Vec<Edit>,
    options: &WriteOptions<'_>,
    time_ms: u64,
) -> Result<Applied> {
    store::validate_binary_id(binary_id)?;
    let binary_id = binary_id.to_ascii_lowercase();
    validate_author(options.author).map_err(anyhow::Error::msg)?;
    ensure!(
        edits.len() <= MAX_ENTRIES,
        "a batch holds at most {MAX_ENTRIES} edits"
    );
    let mut invalid = Some(invalid_edits(&edits));
    let (edits, mut values) = split_batch(edits);
    let mut directory = None;
    for _ in 0..MAX_PUBLISH_ATTEMPTS {
        let current = load_stored(root, &binary_id)?;
        if let Some(expected) = options.expected_revision
            && expected != current.revision
        {
            return Ok(Applied::Conflict {
                revision: current.revision,
                expected,
            });
        }
        if let Some(errors) = invalid.take()
            && !errors.is_empty()
        {
            return Ok(Applied::Rejected {
                revision: current.revision,
                errors,
            });
        }
        let staged = match stage(&current, &edits, &mut values, options, time_ms) {
            Ok(staged) => staged,
            Err(errors) => {
                return Ok(Applied::Rejected {
                    revision: current.revision,
                    errors,
                });
            }
        };
        if staged.stored.is_empty() {
            return Ok(Applied::Unchanged {
                revision: current.revision,
                outcomes: staged.outcomes.into_vec(&Spare(Vec::new())),
            });
        }
        let revision = staged.next.revision;
        let spare = Spare::take(std::mem::take(&mut values));
        let written = WrittenRevision {
            format: REVISION_FORMAT,
            version: FORMAT_VERSION,
            binary_id: &binary_id,
            revision,
            time_ms,
            by: options.by,
            author: options.author,
            edits: WrittenEdits {
                edits: &edits,
                values: &spare,
                next: &staged.next,
                stored: &staged.stored,
            },
        };
        // The revision is written twice, never held: once to measure it
        // (before the set directory is created), once into the staging
        // file.
        let length = json_len(&written)?;
        ensure!(
            length <= MAX_REVISION_BYTES,
            "the batch serializes to more than {MAX_REVISION_BYTES} bytes"
        );
        let directory = match &directory {
            Some(directory) => directory,
            None => directory.insert(
                set_directory(root, &binary_id, true)?.context("creating the annotation set")?,
            ),
        };
        let published = publish(directory, &log_path(directory, revision), |out| {
            let body = write_framed(out, &written)?;
            ensure!(body == length, "the revision changed while it was written");
            Ok(())
        })?;
        if !published {
            // Another writer published this revision. Apply on its state.
            values = spare.restore(edits.len());
            unstage(staged.next, &edits, &mut values, &staged.stored);
            continue;
        }
        let next = Arc::new(staged.next);
        remember(root, &binary_id, &next);
        if revision % SNAPSHOT_INTERVAL == 0 {
            write_snapshot(directory, &binary_id, &next);
        }
        drop(edits);
        return Ok(Applied::Applied {
            revision,
            outcomes: staged.outcomes.into_vec(&spare),
        });
    }
    bail!("the annotation set changed {MAX_PUBLISH_ATTEMPTS} times while this batch waited")
}

/// The JSON form of an entry in listings and in the interchange document.
pub fn entry_json(kind: &str, key: &str, entry: &Entry) -> Value {
    let mut row = json!({
        "kind": kind,
        "key": key,
        "value": entry.value,
        "by": entry.by,
        "time_ms": entry.time_ms,
        "revision": entry.revision,
    });
    if let Some(author) = &entry.author {
        row["author"] = json!(author);
    }
    row
}

#[cfg(test)]
mod tests;

#[cfg(all(test, windows))]
mod private_windows_output_tests {
    use super::*;

    fn grant_world_read(path: &Path) -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg(if path.is_dir() {
                "*S-1-1-0:(OI)(CI)(R)"
            } else {
                "*S-1-1-0:(R)"
            })
            .output()?;
        ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    fn set(name: &str) -> Result<(PathBuf, String, PathBuf)> {
        let root = store::trust::tests::scratch(name);
        let binary_id = "a".repeat(64);
        store::object_directory(&root, &binary_id, true)?;
        let directory = set_directory(&root, &binary_id, true)?.context("annotation set")?;
        Ok((root, binary_id, directory))
    }

    #[test]
    fn nonempty_public_annotation_tmp_refuses_private_revision_bytes() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-tmp")?;
        let temporary = directory.join("tmp");
        fs::write(temporary.join("existing"), b"fixture")?;
        grant_world_read(&temporary)?;
        assert!(set_directory(&root, &binary_id, false)?.is_some());
        assert!(set_directory(&root, &binary_id, true).is_err());
        let target = log_path(&directory, 1);
        assert!(publish_bytes(&directory, &target, b"private annotation").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(&temporary)?.count(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn nonempty_public_annotation_log_refuses_publication() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-log")?;
        let log = directory.join("log");
        fs::write(log.join("existing"), b"fixture")?;
        grant_world_read(&log)?;
        let error = set_directory(&root, &binary_id, false).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        assert!(set_directory(&root, &binary_id, true).is_err());
        let target = log_path(&directory, 1);
        assert!(publish_bytes(&directory, &target, b"private annotation").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(directory.join("tmp"))?.count(), 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn empty_public_annotation_tmp_is_repaired_before_publication() -> Result<()> {
        let (root, binary_id, directory) = set("windows-empty-public-annotation-tmp")?;
        let temporary = directory.join("tmp");
        grant_world_read(&temporary)?;
        set_directory(&root, &binary_id, true)?;
        windows_profile::verify_confidential_directory(&temporary)?;
        let target = log_path(&directory, 1);
        assert!(publish_bytes(&directory, &target, b"private annotation")?);
        let file = File::open(&target)?;
        windows_profile::verify_private_file(&file)?;
        assert_eq!(fs::read(&target)?, b"private annotation");
        drop(file);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    fn seed_revision(root: &Path, binary_id: &str) -> Result<()> {
        let applied = apply_at(
            root,
            binary_id,
            &[Edit::set(NOTE, "research", "private finding")],
            &WriteOptions::default(),
            1_000,
        )?;
        ensure!(
            matches!(applied, Applied::Applied { revision: 1, .. }),
            "annotation revision was not written"
        );
        Ok(())
    }

    #[test]
    fn cached_local_set_refuses_public_log_directory() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-read-dir")?;
        seed_revision(&root, &binary_id)?;
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        grant_world_read(&directory.join("log"))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn empty_local_set_refuses_public_log_absence_claim() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-empty-annotation-log")?;
        grant_world_read(&directory.join("log"))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn a_set_that_is_being_created_is_empty() -> Result<()> {
        let (root, binary_id, directory) = set("windows-annotation-log-not-made")?;
        fs::remove_dir(directory.join("log"))?;
        assert!(set_directory(&root, &binary_id, false)?.is_none());
        assert_eq!(load(&root, &binary_id)?.revision(), 0);
        assert!(read_revision(&root, &binary_id, 1)?.is_none());
        // The writer goes on, and what it publishes is read.
        seed_revision(&root, &binary_id)?;
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn a_set_that_lost_its_log_is_refused() -> Result<()> {
        let refused = |root: &Path, binary_id: &str| -> Result<()> {
            let error = load(root, binary_id).unwrap_err();
            ensure!(
                error
                    .downcast_ref::<store::trust::UnsafeLocalCache>()
                    .is_some(),
                "unexpected error: {error:#}"
            );
            Ok(())
        };
        // A snapshot says that there was one.
        let (root, binary_id, directory) = set("windows-annotation-log-gone")?;
        fs::remove_dir(directory.join("log"))?;
        fs::write(snapshot_path(&directory, 64), b"fixture")?;
        refused(&root, &binary_id)?;
        fs::remove_dir_all(root)?;
        // A directory that others can write to says nothing of what is absent.
        let (root, binary_id, directory) = set("windows-public-annotation-no-log")?;
        fs::remove_dir(directory.join("log"))?;
        grant_world_read(&directory)?;
        refused(&root, &binary_id)?;
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn cached_local_set_refuses_public_revision_file() -> Result<()> {
        let (root, binary_id, directory) = set("windows-public-annotation-read-file")?;
        seed_revision(&root, &binary_id)?;
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        grant_world_read(&log_path(&directory, 1))?;
        let error = load(&root, &binary_id).unwrap_err();
        ensure!(
            error
                .downcast_ref::<store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected error: {error:#}"
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn received_annotation_set_can_be_read_without_local_acl_attestation() -> Result<()> {
        let (root, binary_id, directory) = set("windows-received-annotation-read")?;
        seed_revision(&root, &binary_id)?;
        grant_world_read(&directory.join("log"))?;
        store::trust::declare_scratch(&root, store::trust::Origin::Received);
        ensure!(
            store::trust::origin(&root) == store::trust::Origin::Received,
            "received store was not marked"
        );
        assert_eq!(load(&root, &binary_id)?.revision(), 1);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
mod private_output_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn publication_is_private_and_refuses_public_existing_file() -> Result<()> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = std::env::temp_dir().join(format!(
            "zword-annotation-private-{}-{stamp}",
            std::process::id()
        ));
        store::private_directory_builder(false).create(&root)?;
        store::private_directory_builder(false).create(root.join("log"))?;
        store::private_directory_builder(false).create(root.join("tmp"))?;
        let target = root.join("log").join("0000000001.json");
        assert!(publish_bytes(&root, &target, b"private annotation")?);
        let file = File::open(&target)?;
        private_annotation_file(&file)?;
        assert_eq!(fs::read(&target)?, b"private annotation");
        assert!(!publish_bytes(&root, &target, b"second writer")?);
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644))?;
        assert!(publish_bytes(&root, &target, b"must not publish").is_err());
        assert_eq!(fs::read(&target)?, b"private annotation");
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn publication_refuses_shared_writable_directory_before_bytes() -> Result<()> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = std::env::temp_dir().join(format!(
            "zword-annotation-shared-{}-{stamp}",
            std::process::id()
        ));
        store::private_directory_builder(false).create(&root)?;
        store::private_directory_builder(false).create(root.join("log"))?;
        store::private_directory_builder(false).create(root.join("tmp"))?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o777))?;
        let target = root.join("log").join("0000000001.json");
        assert!(publish_bytes(&root, &target, b"confidential").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(root.join("tmp"))?.count(), 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
