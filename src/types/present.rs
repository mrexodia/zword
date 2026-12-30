//! Read-time application of types to `decompile` answers.
//!
//! Stored pseudocode is never rewritten. When the binary's annotation set
//! holds types, each returned line is scanned with its tokens and gets a
//! list of edits (byte ranges of the stored text and their replacement),
//! which the annotation layer (`annotations::present`) merges with its own
//! token renames. Lines are never added or removed, so paging keeps its
//! meaning.
//!
//! What is applied, only on an exact match (anything else prints as before):
//!
//! - `*(T*)(p + 0xN)` and `*(T*)p`, where `p` has a known pointer type
//!   (an applied signature's parameter, an applied variable type, or an
//!   earlier access of this kind), becomes `p->field` (`p->a.b[2]`,
//!   `p[1].x`) when a member starts exactly at `N` with exactly
//!   `sizeof(T)` bytes;
//! - `p[k]`, `*p` and `*(T*)(p + k)`, where the stored text declares `p`
//!   as a pointer of known element size and an applied type (a variable
//!   type, or a prototype the header shows for a parameter) makes it a
//!   pointer to a structure or union, becomes `p->field` (or `p[j].field`)
//!   when the byte address `k * sizeof(element)` is a member of exactly the
//!   access width; `p + k` used as a value (an argument, a returned or
//!   assigned value) becomes `&p->field` when a member starts there. Each
//!   use is rewritten on its own: any other use whose meaning depends on
//!   the element size is printed through a cast to the stored pointer type
//!   (`((uint64_t *)p)[1]`), which C reads as before, and is listed in the
//!   reply's `fields_unresolved`. The declaration is printed with the
//!   applied type, and so is the pointer cast its initializer starts with.
//!   This needs every line of the function; a use no cast keeps (`p++`,
//!   `p += 2`, `&p`) leaves the variable as printed. A page of a longer
//!   function therefore takes its lines from the edits of the whole text
//!   ([`PinnedTypes::page`]), so every page shows what the whole answer
//!   shows;
//! - a constant byte step of a typed pointer (`p + 4`) prints in its
//!   elements instead, because C scales it (`p + 1` for a `uint32_t *p`);
//!   a step no whole element reaches is taken through `(char*)p + 5`. A
//!   step that cannot be rewritten (an expression, a pointer kept in the
//!   frame, a pointer with no known element size, a page that does not show
//!   its declaration) is left as printed and listed in the reply's
//!   `pointer_steps`;
//! - `*(T*)(rsp - 0xN)` (a stack slot relative to the stack pointer at
//!   entry) becomes the name of a local or parameter that debug info or an
//!   applied variable type places there with that size;
//! - `*(T*)0xADDR` and `*(T*)(0xADDR + 0xN)` inside a typed global becomes
//!   `g`, `g.field` or `g[i]`;
//! - a signature names the function's parameters (by the ABI's argument
//!   registers, as the pseudocode prints them) and replaces the header
//!   line with the declared prototype. The debug data of the file and a
//!   prototype somebody declared do so whatever number of parameters the
//!   code uses, and the reply's `signature.header_partial` names the
//!   registers of the text that the header does not declare. For another
//!   prototype, such as one from another tool, the parameters both have show
//!   the declared types and names when the counts differ, a parameter
//!   only the code has keeps its inferred type, one only the prototype has
//!   is left out, and `header_partial` says so. A
//!   function the binary names keeps its header then, but for the type of a
//!   parameter whose members the text names.
//!   The parameters a caller passes and the declaration does not state
//!   (`this` in older imports of a PDB, the address of a result returned
//!   through memory) are put where the convention has them. A prototype
//!   that cannot be matched with the registers is withheld. So is one
//!   whose parameter the text reads in a way its type does not have, if
//!   the register may hold another parameter (`only_type_in_doubt`);
//!   otherwise that parameter has its name and the text's type.
//!   In 32-bit x86 code the parameters are named when the registers and
//!   stack words the code takes leave one way to pass the prototype
//!   ([`Context::code_places`]).
//!   In 32-bit ARM code the parameters are in the registers AAPCS32 has for
//!   them ([`Context::arm_registers`]), and one in a single core register is
//!   named. The text takes the words of a number in two out of it
//!   (`words_of_numbers`). That is for prototypes from debug data and from other tools.
//!   Under semantic bit 116, native ARM register names are matched only
//!   for an explicitly declared prototype whose parameters each fit one
//!   AAPCS32 core register and whose result is void or fits one such
//!   register. Only the names change. The return and parameter declarations
//!   must already match to show the full prototype on any page.
//!   An inferred i386 entry stack word has no proven correspondence to
//!   a prototype parameter, so the prototype is withheld;
//! - a debug-info signature's name is shown for function tokens that have
//!   no annotated name;
//! - `p->field_N`, a field of a structure the struct-types layer inferred
//!   (`decompile::struct_types`), where `p` has a known pointer type, is
//!   shown as the known member at `N` on the same rule as `*(T*)(p + N)`,
//!   with the field's width from the definition the text prints above the
//!   function (`uint32_t field_10;`): known types come before inferred
//!   ones.
//!
//! No substitution changes a value: where the declared type of a member, a
//! parameter, a local or a global gives C another value than the stored
//! text states there, the stored type stands before it
//! (`(uint32_t)p->n >> 4`; [`super::values`]). Where the text returns the
//! bits of a declared `double` as a number, it says so (`return
//! zw_as_double(v1);`), and where it returns less than the declared result
//! has, `signature.result_partial` says that ([`super::results`]).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

use serde_json::{Value, json};

use super::{
    builtin::Platform,
    c::{self, Resolver},
    call_arguments::{self, Callee, Moved, Taken},
    layout::{self, PathStep},
    model::{Abi, DefKind, Encoding, NOT_PASSED, Passed, Signature, THIS, Ty, TypeDef},
    results::{self, Results, Returned},
    store::{self, Resolvers},
    stored::{self, Declarations, Spellings},
    values::{self, Declared, Kind, Scope},
    void_returns,
};
use crate::{
    annotations::{self, AnnotationSet},
    decompile::{
        SourceLine, abi,
        tokens::{EntityRef, TokenKind},
    },
};

/// One replacement of a byte range of a stored line.
#[derive(Debug, Clone, PartialEq)]
pub struct LineEdit {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub kind: &'static str,
    /// The stored text replaced (for the reply's substitution list).
    pub was: String,
    /// The declared type of `text`, when it stands for a value the stored
    /// text gives a type of its own ([`Context::keep_values`]).
    pub declared: Option<Ty>,
}

/// What a typed pointer's `± constant` use becomes in the read-time layer.
enum StepAction {
    /// A line edit; the flag says it replaces the pointer's token itself.
    Edit(LineEdit, bool),
    /// The use is a step this layer cannot rewrite; it stays as printed.
    Unresolved(&'static str),
}

/// Substitutions listed one by one in a reply.
pub(super) const MAX_LISTED: usize = 64;
/// Nested dereferences parsed in one expression.
const MAX_EXPR_DEPTH: usize = 16;
/// Globals indexed per set.
const MAX_GLOBALS: usize = 1_000_000;

const NOTE: &str = "Types were applied at read time: field names, parameter and local names \
                    and prototypes come from types and signatures a user or an agent declared \
                    or from a debug file the caller loaded (each listed with its source); zword \
                    did not infer them. Only exact matches are rewritten. Pass types false for \
                    the text without types.";

const FIELDS_KEPT_NOTE: &str = "A use of a struct pointer whose byte offset is no member of exactly the width it reads (no member there, one of another width, a byte inside one, or a dynamic index) is printed through a cast to the pointer type the stored text declared, so C reads the bytes it read before. count is that of the whole function; the uses in the lines of this answer are listed (the first 64). The text names only some of its accesses.";

const VOID_RETURNS_NOTE: &str = "The function is declared void, so what the code leaves in the result register is not shown as a result. A call, a store, a division that can fault or a read of memory in such a value stays as a statement; reads lists the reads.";

const CALLS_SHORT: &str =
    "a call shows fewer arguments than the declaration of the called function has";
const CALLS_UNORDERED: &str = "a call shows its arguments in the order of the registers, which is not the order the called function declares";
const VALUES_UNKNOWN: &str = "the text does not state the stored type of a place, or it holds more bits than the declared one, so its value there may be another";

/// Added to the reply only when something shown has source `imported`, so
/// answers without imported types keep their bytes.
const IMPORTED_NOTE: &str = "Entries with source imported were stated by another tool's export (a Ghidra or IDA interchange file; origin names the format and the file's SHA-256) and read by interop_import. The export does not say whether a person typed a prototype or the other tool's analysis produced it. zword neither observed nor inferred these entries and did not check them against the code.";

/// Does the set hold anything this layer applies?
pub fn has_types(set: &AnnotationSet) -> bool {
    [
        store::SIGNATURE,
        store::VARIABLE,
        store::GLOBAL,
        store::STRUCT,
        store::UNION,
    ]
    .iter()
    .any(|kind| set.kind(kind).next().is_some())
}

/// Whether a stored name matches the query's pre-folded `needle`.
fn name_matches(candidate: &str, needle: &str, contains: bool, ignore_case: bool) -> bool {
    let folded;
    let candidate = if ignore_case {
        folded = candidate.to_lowercase();
        folded.as_str()
    } else {
        candidate
    };
    if contains {
        candidate.contains(needle)
    } else {
        candidate == needle
    }
}

/// Names of a stored kind that match a query, as `(address, name, source)`
/// in address order, at most `limit`.
fn stored_names(
    set: &AnnotationSet,
    kind: &str,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    let needle = if ignore_case {
        text.to_lowercase()
    } else {
        text.to_owned()
    };
    let mut found = Vec::new();
    for (key, entry) in set.kind(kind) {
        let Some(name) = entry.value["name"].as_str() else {
            continue;
        };
        let matched = |candidate: &str| name_matches(candidate, &needle, contains, ignore_case);
        if (matched(name) || entry.value["linkage_name"].as_str().is_some_and(matched))
            && let Some(address) = annotations::parse_address_key(key)
        {
            found.push((
                address,
                name.to_owned(),
                store::provenance(set, &entry.value).to_owned(),
            ));
        }
    }
    found.sort();
    found.truncate(limit);
    found
}

/// Function names of saved signatures that match a query, as
/// `(entry, name, source)` in address order, at most `limit`.
pub fn signature_names(
    set: &AnnotationSet,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    stored_names(set, store::SIGNATURE, text, contains, ignore_case, limit)
}

/// Data names of saved global types (debug info or a declared global) that
/// match a query, as `(address, name, source)` in address order.
pub fn global_names(
    set: &AnnotationSet,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    stored_names(set, store::GLOBAL, text, contains, ignore_case, limit)
}

#[derive(Debug, Clone)]
struct Var {
    name: Option<String>,
    ty: Ty,
    source: String,
    /// The key the variable is stored under (`v3`, `rsp-0x20`). A
    /// signature's parameter is keyed by its argument register.
    key: String,
    /// Stated by an applied variable annotation, not by a signature.
    applied: bool,
}

#[derive(Debug, Clone)]
struct GlobalEntry {
    name: Option<String>,
    ty: Ty,
    size: u64,
}

type GlobalIndex = BTreeMap<u64, GlobalEntry>;

/// Index of typed globals, kept with the (immutable) set it is built from.
fn globals(set: &AnnotationSet, abi: &Abi, resolver: &dyn Resolver) -> Arc<GlobalIndex> {
    set.memo("types.globals", || build_globals(set, abi, resolver))
}

fn build_globals(set: &AnnotationSet, abi: &Abi, resolver: &dyn Resolver) -> GlobalIndex {
    let mut index = GlobalIndex::new();
    for (key, entry) in set.kind(store::GLOBAL).take(MAX_GLOBALS) {
        let value = store::unpack(&entry.value);
        let (Some(address), Ok(ty)) = (
            annotations::parse_address_key(key),
            store::ty_from_json(&value["type"]),
        ) else {
            continue;
        };
        let Some((size, _)) = layout::size_align(&ty, abi, resolver) else {
            continue;
        };
        if size == 0 {
            continue;
        }
        index.insert(
            address,
            GlobalEntry {
                // A name of the debug file or of a caller: printed as code.
                name: entry.value["name"]
                    .as_str()
                    .map(|name| crate::ident::display(name).into_owned()),
                ty,
                size,
            },
        );
    }
    index
}

/// A function's signature and typed variables as [`apply`] reads them
/// from the set.
/// A stored signature the text's field accesses do not fit: its name,
/// parameters, source and the reason it is not shown.
type WithheldSignature = (Option<String>, Signature, String, String);

struct Loaded {
    /// As the code receives it ([`Context::receive`]).
    signature: Option<(Option<String>, Signature, String)>,
    /// As it is declared, where that differs.
    declared: Option<Signature>,
    withheld: Option<WithheldSignature>,
    /// Why the header keeps the parameters of the code.
    header_partial: Option<String>,
    text_typed: BTreeMap<String, TextTyped>,
    cast_reads: BTreeMap<String, TextTyped>,
    silent: BTreeMap<String, Option<String>>,
    left_out: Vec<String>,
    go: bool,
    declaration: Declaration,
    own_copy: bool,
    code_places: CodePlaces,
    code_conflict: Option<String>,
    places: Vec<Option<&'static str>>,
    arm: ArmCode,
    vars: HashMap<String, Var>,
    slots: BTreeMap<i64, Var>,
}

/// A parameter shown with its declared name and the type the text gives it:
/// the text reads it in a way its declared type does not have.
#[derive(Clone)]
struct TextTyped {
    name: String,
    /// Why the declared type does not fit.
    reason: String,
    /// The type the text gives it could not be read from its header, so the
    /// shown header has the declared one.
    unread: bool,
    /// How it is declared, where that contradicts nothing: a pointer that
    /// does not say what it points to, in a register the debug file states.
    /// The type of the code is a pointer as well.
    open: Option<String>,
    /// The class such a pointer names and the debug file does not describe.
    undescribed: Option<String>,
    /// The type the text gives it, where a cast to it at the fields its
    /// declared type does not have is enough.
    cast: Option<String>,
}

impl TextTyped {
    /// What the answer says of a parameter with its declared type that is
    /// read through a cast.
    fn cast_note(&self, declared: &Ty) -> String {
        let Self { name, reason, .. } = self;
        format!(
            "inferred: {name} is declared `{}`, and {reason}; such a use has a cast to the type the code gives it",
            c::render(&safe_ty(declared), "")
        )
    }

    /// What the answer says of a type that adds to the declared one.
    fn note(&self) -> Option<String> {
        let Self { name, open, .. } = self;
        let declared = open.as_ref().filter(|_| !self.unread)?;
        Some(match &self.undescribed {
            Some(class) => format!(
                "inferred: {name} is declared `{declared}`; the debug information does not describe `{class}`, so the header shows the type the code gives {name}, whose fields are named by their offsets"
            ),
            None => format!(
                "inferred: {name} is declared `{declared}`, which does not say what it points to, and the header shows the type the code gives it"
            ),
        })
    }

    fn partial(&self) -> String {
        let Self { name, reason, .. } = self;
        if self.unread {
            format!(
                "the type the code gives {name} could not be read, so the header shows the declared one: {reason}"
            )
        } else {
            format!(
                "{name} is shown with the type the code gives it, not the declared one: {reason}"
            )
        }
    }
}

/// What a page of one function shows of the types.
pub struct Applied {
    /// One list of edits per line, sorted, not overlapping.
    pub edits: Vec<Vec<LineEdit>>,
    /// The arguments that get another place in the list of their call, by the
    /// line and the place.
    moved: Vec<Moved>,
    /// The uses these lines keep through a cast, in their order.
    uses: Vec<KeptUse>,
    /// The reply's `types` object.
    pub summary: Value,
    /// The header is a declaration that has every parameter of the header of
    /// the code, so their order is the declared one.
    pub(crate) ordered: bool,
}

impl Applied {
    /// The arguments of a line that get another place.
    pub(crate) fn moved(&self, line: usize) -> &[Moved] {
        moved_in(&self.moved, line..line + 1)
    }
}

/// Those of `moved` in some lines.
fn moved_in(moved: &[Moved], lines: std::ops::Range<usize>) -> &[Moved] {
    let at = |line: usize| moved.partition_point(|one| (one.line as usize) < line);
    &moved[at(lines.start)..at(lines.end)]
}

/// A use of a struct pointer that no member of the type names: it is printed
/// through a cast to the stored pointer type and listed in the reply's
/// `fields_unresolved`.
#[derive(Debug, Clone, Copy)]
struct KeptUse {
    line: u32,
    /// Where the pointer stands in the line.
    at: u32,
    /// The use as it is listed, with its step or subscript.
    start: u32,
    end: u32,
    reason: KeptReason,
}

#[derive(Debug, Clone, Copy)]
enum KeptReason {
    Said(&'static str),
    /// A value read or stored at a known place behind a pointer whose
    /// declared type is no structure.
    NoStructure,
    /// No member of exactly `width` bytes starts at byte `offset`; of any
    /// width when it is 0, for an address.
    NoMember {
        offset: i64,
        width: u64,
    },
}

impl KeptUse {
    /// Its row in the reply, from its line and that line's edits.
    fn row(&self, line: &SourceLine, edits: &[LineEdit]) -> Value {
        let cast = edits
            .iter()
            .find(|edit| edit.start == self.at as usize && edit.kind == "stored_pointer_cast");
        let was = line.text.get(self.start as usize..self.end as usize);
        json!({
            "variable": cast.map(|edit| &edit.was),
            "was": was,
            "shown": cast.map(|edit| &edit.text),
            "reason": self.reason.to_string(),
        })
    }
}

/// What is kept of a function's [`Applied`] for the pages that follow: the
/// edits alone, none for a line without one, and the summary without what
/// each page lists for its own lines ([`list_changes`]).
struct Kept {
    line_count: usize,
    /// In the order of the lines and of their edits.
    edits: Box<[KeptEdit]>,
    /// `text` and `was` of each edit, one after the other.
    texts: Box<str>,
    moved: Box<[Moved]>,
    uses: Box<[KeptUse]>,
    summary: Value,
    ordered: bool,
}

struct KeptEdit {
    line: u32,
    start: u32,
    end: u32,
    /// Where its `text` and its `was` end in [`Kept::texts`].
    text: u32,
    was: u32,
    kind: &'static str,
}

impl Kept {
    fn new(whole: Applied) -> anyhow::Result<Self> {
        let count = whole.edits.iter().map(Vec::len).sum();
        let mut edits = Vec::with_capacity(count);
        let mut texts = String::with_capacity(
            whole
                .edits
                .iter()
                .flatten()
                .map(|edit| edit.text.len() + edit.was.len())
                .sum(),
        );
        for (line, line_edits) in whole.edits.iter().enumerate() {
            for edit in line_edits {
                texts.push_str(&edit.text);
                let text = texts.len().try_into()?;
                texts.push_str(&edit.was);
                edits.push(KeptEdit {
                    line: line.try_into()?,
                    start: edit.start.try_into()?,
                    end: edit.end.try_into()?,
                    text,
                    was: texts.len().try_into()?,
                    kind: edit.kind,
                });
            }
        }
        let mut summary = whole.summary;
        list_changes(&mut summary, &[], &[], &[]);
        Ok(Self {
            line_count: whole.edits.len(),
            edits: edits.into(),
            texts: texts.into(),
            moved: whole.moved.into(),
            uses: whole.uses.into(),
            summary,
            ordered: whole.ordered,
        })
    }

    /// The bytes it takes, but for what the parts of the summary are in.
    fn bytes(&self) -> usize {
        size_of_val(&*self.edits)
            + size_of_val(&*self.moved)
            + size_of_val(&*self.uses)
            + self.texts.len()
            + annotations::json_size(&self.summary).unwrap_or(0)
    }

    /// The edits and the summary of `lines`, the ones from `offset` on; None
    /// past the end.
    fn page(&self, lines: &[SourceLine], offset: usize) -> Option<Applied> {
        let end = offset.checked_add(lines.len())?;
        if end > self.line_count {
            return None;
        }
        let at = |line: usize| {
            self.edits
                .partition_point(|edit| (edit.line as usize) < line)
        };
        let first = at(offset);
        let mut from = first.checked_sub(1).map_or(0, |last| self.edits[last].was) as usize;
        let mut edits = vec![Vec::new(); lines.len()];
        for edit in &self.edits[first..at(end)] {
            let (text, was) = (edit.text as usize, edit.was as usize);
            edits[edit.line as usize - offset].push(LineEdit {
                start: edit.start as usize,
                end: edit.end as usize,
                text: self.texts[from..text].to_owned(),
                kind: edit.kind,
                was: self.texts[text..was].to_owned(),
                // What it was needed for is decided.
                declared: None,
            });
            from = was;
        }
        let at = |line: usize| {
            self.uses
                .partition_point(|kept| (kept.line as usize) < line)
        };
        let uses: Vec<KeptUse> = self.uses[at(offset)..at(end)]
            .iter()
            .map(|kept| KeptUse {
                line: kept.line - offset as u32,
                ..*kept
            })
            .collect();
        let moved = moved_in(&self.moved, offset..end).iter();
        let moved = moved.map(|one| Moved {
            line: one.line - offset as u32,
            ..*one
        });
        let mut summary = self.summary.clone();
        list_changes(&mut summary, lines, &edits, &uses);
        Some(Applied {
            edits,
            moved: moved.collect(),
            uses,
            summary,
            ordered: self.ordered,
        })
    }
}

/// A native AAPCS32 parameter has a display name but no new type evidence.
/// A live variable annotation is applied to individual tokens by the
/// annotation pass, while a whole-header replacement must include it here.
struct ArmName {
    register: &'static str,
    shown: String,
    annotated: bool,
}

fn render_one_line(text: &str, line_edits: &[LineEdit]) -> String {
    if line_edits.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 32);
    let mut last = 0usize;
    for edit in line_edits {
        if edit.start < last
            || edit.start > edit.end
            || edit.end > text.len()
            || !text.is_char_boundary(edit.start)
            || !text.is_char_boundary(edit.end)
        {
            continue;
        }
        out.push_str(&text[last..edit.start]);
        out.push_str(&crate::ident::display_text(&edit.text));
        last = edit.end;
    }
    out.push_str(&text[last..]);
    out
}

/// Applies non-overlapping [`LineEdit`]s onto `lines`, returning rewritten text.
pub fn render_lines(lines: &[SourceLine], edits: &[Vec<LineEdit>]) -> Vec<String> {
    lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let Some(line_edits) = edits.get(i) else {
                return line.text.clone();
            };
            if line_edits.is_empty() {
                return line.text.clone();
            }
            let mut out = String::with_capacity(line.text.len() + 32);
            let mut last = 0usize;
            for edit in line_edits {
                if edit.start < last
                    || edit.start > edit.end
                    || edit.end > line.text.len()
                    || !line.text.is_char_boundary(edit.start)
                    || !line.text.is_char_boundary(edit.end)
                {
                    continue;
                }
                out.push_str(&line.text[last..edit.start]);
                out.push_str(&crate::ident::display_text(&edit.text));
                last = edit.end;
            }
            out.push_str(&line.text[last..]);
            out
        })
        .collect()
}

/// Pre-indexed, `Sync` context for lock-free parallel type application across
/// tens of thousands of functions (e.g. full-binary source exports).
pub struct BatchContext<'a> {
    set: &'a AnnotationSet,
    abi: Abi,
    platform: Platform,
    globals: Arc<GlobalIndex>,
    tls_symbols: Arc<HashMap<i64, String>>,
    data_symbols: Arc<HashMap<u64, String>>,
    vtable_slots: Arc<HashMap<(String, u64), String>>,
    ro_segments: Arc<Vec<(u64, Vec<u8>)>>,
}

impl<'a> BatchContext<'a> {
    pub fn new(set: &'a AnnotationSet) -> Option<Self> {
        if !has_types(set) {
            return None;
        }
        let (abi, platform) = store::config_of(set).unwrap_or((Abi::SYSV_X86_64, Platform::Posix));
        let resolvers = Resolvers::new(set, &abi, platform);
        let globals = globals(set, &abi, &resolvers);
        Some(Self {
            set,
            abi,
            platform,
            globals,
            tls_symbols: Arc::new(HashMap::new()),
            data_symbols: Arc::new(HashMap::new()),
            vtable_slots: Arc::new(HashMap::new()),
            ro_segments: Arc::new(Vec::new()),
        })
    }

    /// Attaches a map from PowerPC64 / Cell PPU `r13` TLS displacement
    /// (`-0x7000 + st_value`) to demangled `STT_TLS` symbol names.
    pub fn with_tls_symbols(mut self, tls_symbols: HashMap<i64, String>) -> Self {
        self.tls_symbols = Arc::new(tls_symbols);
        self
    }

    /// Attaches a map from static virtual addresses (e.g. C++ vtable pointer
    /// targets `_ZTV* + 8`) to readable C address expressions (`&Class::vftable`).
    pub fn with_data_symbols(mut self, data_symbols: HashMap<u64, String>) -> Self {
        self.data_symbols = Arc::new(data_symbols);
        self
    }

    /// Attaches a map from `(class_name, vptr_byte_offset)` to the demangled
    /// virtual method short name at that vtable slot.
    pub fn with_vtable_slots(mut self, vtable_slots: HashMap<(String, u64), String>) -> Self {
        self.vtable_slots = Arc::new(vtable_slots);
        self
    }

    /// Attaches non-writable image segments `(vaddr, bytes)` so read-only
    /// `*(float*)0xADDR` / `*(double*)0xADDR` literal-pool loads render as
    /// inline C floating-point constants.
    pub fn with_ro_segments(mut self, ro_segments: Vec<(u64, Vec<u8>)>) -> Self {
        self.ro_segments = Arc::new(ro_segments);
        self
    }

    /// Applies saved types (structs, signatures, params, stack slots, globals)
    /// to one function without touching the shared `AnnotationSet` memo lock.
    pub fn apply(
        &self,
        entry: u64,
        lines: &[SourceLine],
        definitions: &[SourceLine],
        whole_function: bool,
    ) -> Option<Applied> {
        self.apply_with_frame(entry, lines, definitions, whole_function, None)
    }

    /// Same as [`Self::apply`], supplying the function's prologue stack-frame
    /// size (in bytes) so post-prologue `r1`/`sp`-based DWARF frame slots
    /// translate cleanly to entry-SP offsets.
    pub fn apply_with_frame(
        &self,
        entry: u64,
        lines: &[SourceLine],
        definitions: &[SourceLine],
        whole_function: bool,
        frame_size: Option<u64>,
    ) -> Option<Applied> {
        let view = PinnedTypes {
            set: self.set,
            entry,
            pins: "".into(),
            native_arm_names: false,
            code: None,
        };
        apply_inner(
            &view,
            self.abi.clone(),
            self.platform,
            Arc::clone(&self.globals),
            Arc::clone(&self.tls_symbols),
            Arc::clone(&self.data_symbols),
            Arc::clone(&self.vtable_slots),
            Arc::clone(&self.ro_segments),
            frame_size,
            lines,
            definitions,
            whole_function,
            true,
            false,
        )
    }
}

struct Context<'a> {
    set: &'a AnnotationSet,
    abi: Abi,
    resolvers: Resolvers<'a>,
    entry: u64,
    pins: annotations::present::Pins<'a>,
    stack_pointer: &'static str,
    frame_size: Option<u64>,
    native_arm_names: bool,
    arm_names: Vec<ArmName>,
    /// The argument registers as the text spells them.
    registers: &'static [&'static str],
    /// The register each parameter of the signature is in, in that spelling.
    places: Vec<Option<&'static str>>,
    arm: ArmCode,
    vars: HashMap<String, Var>,
    /// Local variables whose struct-pointer type was inferred from callee
    /// return types, typed pointer fields/globals, or pointer copies.
    inferred_local_vars: std::collections::HashSet<String>,
    /// Single-variable inline declaration type upgrades (`uint64_t v1 = ...`).
    inferred_decl_edits: HashMap<usize, (String, LineEdit)>,
    /// Inferred locals that actually rewrote at least one field/deref access.
    inferred_local_used: std::collections::HashSet<String>,
    /// Straight-line aliases `vN = <obj>->_vptr$` / `<obj>._vptr$` tracked
    /// across lines within a block for indirect virtual-call folding.
    vptr_aliases: HashMap<String, (String, &'static str)>,
    /// Straight-line aliases `vN = <obj>->_vptr$[slot]` tracked within a block.
    vslot_aliases: HashMap<String, (String, &'static str, u64)>,
    slots: BTreeMap<i64, Var>,
    globals: Arc<GlobalIndex>,
    tls_symbols: Arc<HashMap<i64, String>>,
    data_symbols: Arc<HashMap<u64, String>>,
    vtable_slots: Arc<HashMap<(String, u64), String>>,
    ro_segments: Arc<Vec<(u64, Vec<u8>)>>,
    used_types: BTreeMap<String, String>,
    /// The set names a variable of this function.
    variable_names: bool,
    /// The loop counters the page prints by name (semantic bit 93), with
    /// the generated name each printed as before.
    counters: HashMap<String, String>,
    /// The counter names the set gives another meaning in this function.
    claimed_counters: std::collections::BTreeSet<String>,
    /// The names shown for identifiers of the text that a name of the source
    /// also is ([`Context::separate_names`]).
    moved: HashMap<String, String>,
    /// Names two things of the text have, with what the other one is.
    shared_names: BTreeMap<String, &'static str>,
    /// The stack slots that are a parameter of the header, by the name the
    /// text has for them.
    homes: BTreeMap<String, Home>,
    /// None is looked for.
    no_homes: bool,
    /// Member lookups given up at the layout step budget on this page.
    member_lookups_cut: usize,
    /// The bytes of the frame slots and globals the inferred-types layer
    /// names, from their declarations on the page (`named_widths`).
    named_widths: HashMap<String, u64>,
    /// The element size of each pointer variable the stored text declares
    /// (`uint32_t *v1 = ...`): what a subscript of it counts in. The
    /// declaration is read from the stored text, which read-time edits do
    /// not change.
    printed_pointers: HashMap<String, u64>,
    /// Keys of applied variable entries that produced a read-time edit.
    used_variables: std::collections::BTreeSet<String>,
    /// The objects of the frame the text names where the code has only an
    /// address (`rsp - 0x78`), by name, and those of them a line declares.
    frame_objects: BTreeMap<String, Ty>,
    declared_objects: std::collections::BTreeSet<String>,
    /// Start addresses of typed globals that produced a read-time edit.
    used_globals: std::collections::BTreeSet<u64>,
    /// Applied values that produced no edit, each with the reason (only
    /// when every line of the function was given).
    variables_unresolved: BTreeMap<String, &'static str>,
    /// Constant byte steps of typed pointers printed in elements.
    steps_scaled: usize,
    /// Steps of typed pointers that could not be scaled, by identifier.
    steps_unresolved: BTreeMap<String, &'static str>,
    /// Whether the applied signature's prototype (and so its parameters'
    /// pointer types) is shown on this page.
    signature_shown: bool,
    /// Parameters of the shown prototype that keep the type of the text, by
    /// the register they are in.
    text_typed: BTreeMap<String, TextTyped>,
    /// Those with their declared type, where a few uses have a cast.
    cast_reads: BTreeMap<String, TextTyped>,
    /// [`Context::silent_pointers`].
    silent: BTreeMap<String, Option<String>>,
    /// Those of them that the text reads through a cast, and which leave
    /// nothing else open.
    silent_reads: Vec<String>,
    /// The declared type of the result, when the header shows it.
    shown_result: Option<Ty>,
    /// The stored signature was withheld; its name is not shown.
    signature_withheld: bool,
    /// Whose prototype it is.
    declaration: Declaration,
    /// Argument registers the prototype has no parameter for and the code
    /// only hands on to calls whose arguments are inferred.
    handed_on: std::collections::BTreeSet<String>,
    /// Those of them the header of the code marked as well. Such an argument
    /// is not shown: the declaration says that the register holds nothing at
    /// the entry.
    not_passed: std::collections::BTreeSet<String>,
    /// What the header of 32-bit x86 code has beside the arguments
    /// ([`x86_arguments`]).
    beside: std::collections::BTreeSet<String>,
    /// Whether the declaration describes this very copy of the function, with
    /// every parameter and the result in the place the convention gives it.
    own_copy: bool,
    /// Where 32-bit x86 code has the parameters of the prototype.
    code_places: CodePlaces,
    /// Why they are not named although their places are known.
    code_conflict: Option<String>,
    /// Applied variables whose typed declaration is rewritten on this page.
    /// A step is scaled only under a declaration that shows the type.
    declared_vars: std::collections::BTreeSet<String>,
    /// The argument registers whose declared type the rewritten header
    /// shows (every parameter of the prototype when the counts agree, the
    /// ones it covers when they do not).
    header_registers: std::collections::BTreeSet<String>,
    /// Line index currently being rewritten inside `apply_inner`.
    current_line: usize,
    /// Enclosing `{ ... }` scope-block stack for each line of the function.
    line_scopes: Vec<Vec<usize>>,
    /// Active union arms inferred per `(slot_start_offset, scope_block_id)`.
    slot_union_arms: HashMap<(i64, usize), HashMap<String, String>>,
    /// Active union arms inferred per `(var_ident, scope_block_id)`.
    var_union_arms: HashMap<(String, usize), HashMap<String, String>>,
    /// Per-line active union arm overrides when one block sequentially writes
    /// distinct tags to the same stack slot.
    slot_line_arms: HashMap<(i64, usize), HashMap<String, String>>,
    /// Per-line active union arm overrides (e.g. `switch` `case` arms or
    /// sequential tag writes to a variable).
    var_line_arms: HashMap<(String, usize), HashMap<String, String>>,
    /// Why the rewritten header shows the prototype only in part (its
    /// parameter count differs from the code's).
    header_partial: Option<String>,
    /// Uses of a planned struct pointer that no member maps exactly, kept
    /// through a cast to the pointer type the stored text declared: listed
    /// (at most [`MAX_LISTED`]) and counted.
    fields_kept: Vec<KeptUse>,
    /// The lines the edits are for, and the types they declare.
    lines: &'a [SourceLine],
    declarations: std::cell::OnceCell<Declarations>,
    spellings: Spellings,
    /// Parameters declared narrower than the register the code reads, with
    /// the type the header keeps for them.
    wide: BTreeMap<String, Ty>,
    /// The parameters of the declaration that this copy does not get.
    left_out: Vec<String>,
    /// Go code, which follows no convention of C.
    go: bool,
    /// Places whose stored type is not known: the declared type may give
    /// them another value.
    values_unknown: Vec<Value>,
    values_unknown_count: usize,
    /// The variables among them.
    unsure: std::collections::BTreeSet<String>,
    /// Why the text does not give the declared result, with the first
    /// `return` that does not.
    result_partial: Option<String>,
}

impl Context<'_> {
    /// What the function's signature and variables decided, when they were
    /// read for this answer or an earlier one.
    fn restore(&mut self, loaded: &Loaded) {
        // Without `..`: a new field has to come back as well.
        let Loaded {
            signature: _,
            declared: _,
            withheld: _,
            header_partial,
            text_typed,
            cast_reads,
            silent,
            left_out: _,
            go,
            declaration,
            own_copy,
            code_places,
            code_conflict,
            places,
            arm,
            vars,
            slots,
        } = loaded;
        self.header_partial = header_partial.clone();
        self.text_typed = text_typed.clone();
        self.cast_reads = cast_reads.clone();
        self.silent = silent.clone();
        self.go = *go;
        self.declaration = *declaration;
        self.own_copy = *own_copy;
        self.code_places = code_places.clone();
        self.code_conflict = code_conflict.clone();
        self.places = places.clone();
        self.arm = arm.clone();
        self.vars = vars.clone();
        self.slots = slots.clone();
    }

    /// The first answer of a server reads the signature and the variables, and
    /// all later ones get what [`Loaded`] keeps of that. What the reading sets
    /// in another field would only be in the first answer. Without `..`: a new
    /// field is either kept, or has its first value here.
    fn loaded_nothing_else(&self) {
        let Self {
            // Kept by `Loaded`.
            header_partial: _,
            text_typed: _,
            cast_reads: _,
            silent: _,
            left_out: _,
            go: _,
            declaration: _,
            own_copy: _,
            code_places: _,
            code_conflict: _,
            places: _,
            arm: _,
            vars: _,
            slots: _,
            // Given before the reading, for each answer.
            set: _,
            abi: _,
            resolvers: _,
            entry: _,
            pins: _,
            stack_pointer: _,
            frame_size: _,
            native_arm_names: _,
            registers: _,
            globals: _,
            tls_symbols: _,
            data_symbols: _,
            vtable_slots: _,
            ro_segments: _,
            variable_names: _,
            counters: _,
            claimed_counters: _,
            named_widths: _,
            printed_pointers: _,
            lines: _,
            // Read from the lines when something asks for them.
            declarations: _,
            spellings: _,
            // Set behind the reading.
            arm_names,
            used_types,
            moved,
            shared_names,
            homes,
            no_homes,
            member_lookups_cut,
            used_variables,
            frame_objects,
            declared_objects,
            used_globals,
            variables_unresolved,
            steps_scaled,
            steps_unresolved,
            signature_shown,
            silent_reads,
            shown_result,
            signature_withheld,
            handed_on,
            not_passed,
            beside,
            declared_vars,
            header_registers,
            inferred_local_vars: _,
            inferred_decl_edits: _,
            inferred_local_used: _,
            vptr_aliases: _,
            vslot_aliases: _,
            current_line: _,
            line_scopes: _,
            slot_union_arms: _,
            var_union_arms: _,
            slot_line_arms: _,
            var_line_arms: _,
            fields_kept,
            wide,
            values_unknown,
            values_unknown_count,
            unsure,
            result_partial,
        } = self;
        debug_assert!(arm_names.is_empty() && moved.is_empty() && shared_names.is_empty());
        debug_assert!(used_types.is_empty(), "{used_types:?}");
        debug_assert!(homes.is_empty() && !no_homes && *member_lookups_cut == 0);
        debug_assert!(used_variables.is_empty() && used_globals.is_empty());
        debug_assert!(frame_objects.is_empty() && declared_objects.is_empty());
        debug_assert!(variables_unresolved.is_empty() && steps_unresolved.is_empty());
        debug_assert!(*steps_scaled == 0 && !signature_shown && !signature_withheld);
        debug_assert!(silent_reads.is_empty() && fields_kept.is_empty() && wide.is_empty());
        debug_assert!(shown_result.is_none() && result_partial.is_none());
        debug_assert!(handed_on.is_empty() && not_passed.is_empty() && beside.is_empty());
        debug_assert!(declared_vars.is_empty() && header_registers.is_empty());
        debug_assert!(values_unknown.is_empty() && *values_unknown_count == 0 && unsure.is_empty());
    }
}

/// The types the stored text gives its names, fields and casts.
struct StoredText<'c, 'a>(&'c Context<'a>);

impl Scope for StoredText<'_, '_> {
    fn kind(&self, ty: &Ty) -> Kind {
        Kind::of(ty, &self.0.resolvers)
    }

    fn written(&self, text: &str) -> Option<Ty> {
        self.0.spellings.read(text, &self.0.abi, &self.0.resolvers)
    }

    fn name(&self, name: &str) -> Option<Ty> {
        let declared = self.0.declarations().name(name).cloned();
        // A register or a word of the stack with an argument has its full
        // width where the header of the code leaves it out.
        declared.or_else(|| {
            let place = |place: &Option<&str>| *place == Some(name);
            let entry = self.0.signature_shown
                && (self.0.registers.contains(&name)
                    || name.starts_with("stack_")
                    || self.0.go && self.0.places.iter().any(place))
                && self.0.vars.contains_key(name);
            entry.then(|| Ty::Base {
                size: self.0.abi.pointer_size,
                encoding: Encoding::Unsigned,
                name: format!("uint{}_t", 8 * self.0.abi.pointer_size),
            })
        })
    }

    fn field(&self, of: &Ty, name: &str) -> Option<Ty> {
        self.0.declarations().field(stored::tag(of)?, name).cloned()
    }

    fn pointee(&self, ty: &Ty) -> Option<Ty> {
        self.0.pointee(ty)
    }

    fn size(&self, ty: &Ty) -> Option<u64> {
        self.0.size_of(ty)
    }

    fn result(&self) -> Option<Ty> {
        self.0.shown_result.clone()
    }

    fn parameter(&self, name: &str) -> Option<bool> {
        let vector = number_register(name).is_some();
        let known = vector || self.0.homes.contains_key(name);
        (known && self.0.vars.get(name).is_some_and(|var| !var.applied)).then_some(vector)
    }

    fn argument(&self, head: &str, index: usize) -> Option<Ty> {
        let context = self.0;
        if context.abi.pointer_size != 8 {
            return None;
        }
        let same = |line: &&SourceLine| line.text.starts_with(head);
        let line = context.lines.iter().find(same)?;
        let ends = |token: &&crate::decompile::tokens::Token| {
            token.start as usize + usize::from(token.len) == head.len()
        };
        let token = line.tokens.iter().find(ends)?;
        let Some(EntityRef::Address { address }) = token.entity else {
            return None;
        };
        let name = token_text(&line.text, token)?;
        context
            .taken_by(address, name)
            .filter(|known| known.exact)?;
        let entry = context
            .set
            .get(store::SIGNATURE, &annotations::address_key(address))?;
        let value = store::unpack(&entry.value);
        let declared = store::signature_from_json(&value).ok()?;
        let received = context.receive(&value, &declared, &[], None).ok()?;
        let held = context.held_registers(&received.signature)?;
        // The address of the result in x8 is no parameter.
        let ahead = usize::from(call_arguments::result_ahead(line, head.len()));
        let index = index.checked_sub(ahead)?;
        let register = store::argument_registers(&context.abi).get(index)?;
        let Some(Held::Parameter(index)) = held.get(*register) else {
            return None;
        };
        Some(received.signature.params.get(*index)?.1.clone())
    }
}

/// The registers that floating-point parameters come in, by the names the
/// text has for them.
const NUMBER_REGISTERS: [&str; 40] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "v0", "v1", "v2", "v3", "v4",
    "v5", "v6", "v7", "arm_d0", "arm_d1", "arm_d2", "arm_d3", "arm_d4", "arm_d5", "arm_d6",
    "arm_d7", "arm_s0", "arm_s1", "arm_s2", "arm_s3", "arm_s4", "arm_s5", "arm_s6", "arm_s7",
    "arm_s8", "arm_s9", "arm_s10", "arm_s11", "arm_s12", "arm_s13", "arm_s14", "arm_s15",
];

fn number_register(name: &str) -> Option<&'static str> {
    NUMBER_REGISTERS
        .into_iter()
        .find(|register| *register == name)
}

/// How the stored pseudocode declares an identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoredDecl {
    /// A pointer type the stored text already scales arithmetic for, with
    /// the element size it scales by when the declaration's pointee is
    /// known.
    Pointer { element: Option<u64> },
    /// A non-pointer (an integer holding an address): its `± constant` is
    /// in bytes.
    Base,
}

/// Convert a displayed frame displacement back to the entry stack
/// coordinate used by saved variable placements, including split slots.
fn frame_slot_offset(name: &str) -> Option<i64> {
    let (suffix, base) = match name.strip_prefix("var_") {
        Some(hex) => (hex, -8i64),
        None => (name.strip_prefix("local_")?, 0),
    };
    let hex = suffix.split_once('_').map_or(suffix, |(hex, _)| hex);
    base.checked_sub(i64::from_str_radix(hex, 16).ok()?)
}

/// The bytes of each frame slot and global the inferred-types layer names
/// (`local_<hex>`, `local_<hex>_<bits>`, `g_<hex>`), read from their
/// declarations: `uint32_t local_24, local_c;`, `extern uint64_t g_6b4f0;`,
/// `extern code_ptr_t g_1400353a0;`, or a pointer on a line of its own
/// (`const char *local_30;`). A name two declarations give two widths has
/// none.
fn named_widths<'l>(
    lines: impl Iterator<Item = &'l str>,
    pointer_size: u64,
) -> HashMap<String, u64> {
    let named = |name: &str| {
        let hex =
            |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_hexdigit());
        match name
            .strip_prefix("local_")
            .or_else(|| name.strip_prefix("var_"))
        {
            Some(rest) => match rest.split_once('_') {
                Some((offset, bits)) => {
                    hex(offset) && !bits.is_empty() && bits.bytes().all(|b| b.is_ascii_digit())
                }
                None => hex(rest),
            },
            None => name.strip_prefix("g_").is_some_and(hex),
        }
    };
    let mut widths: HashMap<String, Option<u64>> = HashMap::new();
    for line in lines {
        let Some(declaration) = line.trim().strip_suffix(';') else {
            continue;
        };
        let declaration = declaration.strip_prefix("extern ").unwrap_or(declaration);
        let (bytes, names): (u64, Vec<&str>) = match declaration.split_once(' ') {
            Some(("uint8_t", names)) => (1, names.split(", ").collect()),
            Some(("uint16_t", names)) => (2, names.split(", ").collect()),
            Some(("uint32_t", names)) => (4, names.split(", ").collect()),
            Some(("uint64_t", names)) => (8, names.split(", ").collect()),
            // The use-types layer's code pointers (`extern code_ptr_t g_1400353a0;`).
            Some(("code_ptr_t", names)) => (pointer_size, names.split(", ").collect()),
            _ => match declaration.rsplit_once(" *") {
                Some((_, name)) if !name.contains([' ', ',', '*']) => (pointer_size, vec![name]),
                _ => continue,
            },
        };
        for name in names {
            if !named(name) {
                continue;
            }
            widths
                .entry(name.to_owned())
                .and_modify(|known| {
                    if *known != Some(bytes) {
                        *known = None;
                    }
                })
                .or_insert(Some(bytes));
        }
    }
    widths
        .into_iter()
        .filter_map(|(name, bytes)| Some((name, bytes?)))
        .collect()
}

/// The type a pointer declarator points to: the declaration without one
/// trailing `*` (`char **v` declares a pointer to `char *`), so a
/// multi-level pointer's element is a pointer.
fn pointee_type(declaration: &str) -> &str {
    let trimmed = declaration.trim();
    trimmed
        .strip_suffix('*')
        .map(str::trim_end)
        .unwrap_or(trimmed)
}

/// Whether the value of a return cannot be the address a caller passed: a
/// number, what stands in memory outside the frame, or a value in the register
/// of floating-point results, whose type or name stands in front of it.
fn is_no_address(value: &str) -> bool {
    let label = value
        .strip_prefix("/*")
        .and_then(|rest| rest.split_once("*/"));
    if let Some((label, _)) = label {
        // Any other comment says nothing of the value.
        return matches!(
            label,
            "float" | "double" | "xmm0" | "v0" | "arm_d0" | "f0" | "f1" | "d0"
        );
    }
    let number = value.starts_with(|c: char| c.is_ascii_digit())
        && value.chars().all(|c| c.is_ascii_alphanumeric());
    let word = |text: &str| {
        !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let member = value
        .split_once("->")
        .is_some_and(|(base, field)| word(base) && word(field));
    let own = ["&", "?", "local_", "stack_", "frame"];
    number || (member || value.starts_with("*(")) && !own.iter().any(|own| value.contains(own))
}

/// The tokens of `line` in the order of its text. One copy of the sort: each
/// is several kilobytes of the program.
#[inline(never)]
fn in_order(line: &SourceLine) -> Vec<&crate::decompile::tokens::Token> {
    let mut tokens: Vec<_> = line.tokens.iter().collect();
    tokens.sort_by_key(|token| token.start);
    tokens
}

/// The element size of each pointer-typed variable the text declares
/// (`uint32_t *v1`, `uint64_t *rcx`), read from the type token the emitter
/// attaches to its declarator, or, for the declaration block the emitter
/// prints without a type token, from the text before the name. A type whose
/// size cannot be worked out here (an inferred `struct s_*` that only the
/// text defines) is left out.
fn pointer_declarations<'a>(
    lines: impl Iterator<Item = &'a SourceLine>,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> HashMap<String, u64> {
    let mut widths: HashMap<String, Option<u64>> = HashMap::new();
    for line in lines {
        let tokens = in_order(line);
        for (index, token) in tokens.iter().enumerate() {
            if !matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                continue;
            }
            let start = token.start as usize;
            let end = start + usize::from(token.len);
            let Some(ident) = line.text.get(start..end) else {
                continue;
            };
            let typed = previous_nonempty(&tokens, index).and_then(|previous| {
                if previous.kind != TokenKind::Type {
                    return None;
                }
                let previous_start = previous.start as usize;
                let previous_end = previous_start + usize::from(previous.len);
                if previous_end != start {
                    return None;
                }
                let text = line.text.get(previous_start..previous_end)?;
                (text.ends_with('*') && !text.starts_with('(')).then_some(text)
            });
            // A header's parameter is read from its own segment of the
            // parameter list, never from the text before the list.
            let header = (token.kind == TokenKind::Param)
                .then(|| header_parameter_type(line, start, end))
                .flatten()
                .map(|(_, ty)| ty);
            let Some(declaration) = typed
                .or(header)
                .or_else(|| declaration_prefix(&line.text, start, end))
            else {
                continue;
            };
            let head = pointee_type(declaration);
            let Some(bytes) = element_size(head, abi, resolver) else {
                continue;
            };
            widths
                .entry(ident.to_owned())
                .and_modify(|known| {
                    if *known != Some(bytes) {
                        *known = None;
                    }
                })
                .or_insert(Some(bytes));
        }
    }
    widths
        .into_iter()
        .filter_map(|(name, bytes)| Some((name, bytes?)))
        .collect()
}

/// Whether a use of `base` is the pointer value itself, so `base ± step` is
/// pointer arithmetic on it: the expression starts there rather than being
/// a dereference, a cast to an integer, or the result of another operation.
fn step_context_allows(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
) -> bool {
    let previous = previous_nonempty(tokens, index);
    // Text between the previous token and the base that no token covers
    // (the `(` after a cast-dereference operator `*(uint32_t*)`, or after
    // a callee's name) decides first: its last character is what the base
    // follows.
    let gap_start = previous.map_or(0, |token| token.start as usize + usize::from(token.len));
    let Some(gap) = text.get(gap_start..tokens[index].start as usize) else {
        return false;
    };
    let gap = gap.trim_end();
    if part_of_arithmetic(text, tokens[index].start as usize) {
        return false;
    }
    if !gap.is_empty() {
        let opens = gap.ends_with(['(', ',', '=', ';', '?', ':'])
            && !["==", "!=", "<=", ">="]
                .iter()
                .any(|comparison| gap.ends_with(comparison));
        return opens || gap.ends_with("&&") || gap.ends_with("||");
    }
    let Some(previous) = previous else {
        return true;
    };
    let Some(previous_text) = token_text(text, previous) else {
        return false;
    };
    match previous.kind {
        TokenKind::Keyword => true,
        TokenKind::Operator | TokenKind::Punct => matches!(
            previous_text,
            "(" | "," | "=" | ";" | "?" | ":" | "&&" | "||"
        ),
        _ => false,
    }
}

/// Whether `start` begins a bracket that is an operand itself, as in
/// `a - (p + 8)` and `(p + 8) & 7`: the sum is a number there, no address.
fn part_of_arithmetic(text: &str, start: usize) -> bool {
    let Some(head) = text[..start].strip_suffix('(') else {
        return false;
    };
    let operator = |sign: &str| {
        matches!(
            sign,
            "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
        )
    };
    // The text prints an operator between two operands with spaces.
    let before = head
        .strip_suffix(' ')
        .and_then(|head| head.rsplit(' ').next());
    let after = values::matching(text, head.len())
        .and_then(|end| text[end..].strip_prefix(' '))
        .and_then(|rest| rest.split(' ').next());
    before.is_some_and(operator) || !head.ends_with(')') && after.is_some_and(operator)
}

/// Why a step stays as printed that [`Context::pointer_step`] does not
/// rewrite.
const STEP_IN_BYTES: &str = "only a step of a variable by a constant or by one name is rewritten, so it was left as printed";

/// Whether the address at `start..end` is stepped there: `p + x`, `p - x`,
/// `x + p`, `p += x`, `p++`. Not where an operator or a cast in front takes
/// the address first, as in `*p + x` or `(uint64_t)p + x`.
fn is_stepped(text: &str, start: usize, end: usize) -> bool {
    let (Some(before), Some(after)) = (text.get(..start), text.get(end..)) else {
        return false;
    };
    let (mut before, after) = (before.trim_end(), after.trim_start());
    // `/*?*/ p`
    while let Some(comment) = before.strip_suffix("*/").and_then(|text| text.rfind("/*")) {
        before = before[..comment].trim_end();
    }
    if ["++", "--"]
        .iter()
        .any(|step| before.ends_with(step) || after.starts_with(step))
    {
        return true;
    }
    if after.starts_with("+=") || after.starts_with("-=") {
        return !before.ends_with('*');
    }
    if before.ends_with([')', '*', '/', '%', '!', '~']) {
        return false;
    }
    before.ends_with(['+', '-']) || after.starts_with(['+', '-']) && !after.starts_with("->")
}

/// Whether the text after a step's operand ends that operand: nothing
/// follows on the line, or a token that binds less tightly than `+` and
/// cannot take part in the pointer's arithmetic (`;`, `)`, `,`, `]`, `?`,
/// `:`, a comparison or a logical operator). Anything else (`+`, `*`, a
/// shift, ...) continues the step.
fn ends_step_operand(after: &str) -> bool {
    let after = after.trim_start();
    if after.is_empty() {
        return true;
    }
    if ["==", "!=", "<=", ">=", "&&", "||"]
        .iter()
        .any(|operator| after.starts_with(operator))
    {
        return true;
    }
    let mut chars = after.chars();
    match chars.next() {
        Some(';' | ')' | ',' | ']' | '?' | ':') => true,
        // `<` and `>` compare; `<<` and `>>` shift.
        Some(first @ ('<' | '>')) => chars.next() != Some(first),
        _ => false,
    }
}

/// The pointer type the text before a declarator spells, when the emitter
/// left no type token on the line (its top declaration block). None unless
/// the name ends a declaration (`=`, `;` or `,` follows it).
fn declaration_prefix(text: &str, start: usize, end: usize) -> Option<&str> {
    let prefix = text.get(..start)?.trim();
    if !prefix.ends_with('*') || prefix.starts_with('(') {
        return None;
    }
    let after = text.get(end..)?.trim_start();
    after
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '=' | ';' | ','))
        .then_some(prefix)
}

/// The mark of an argument the callee may not take, and of a parameter of a
/// header the code may not take (`decompile::summary::handed_on`).
const UNCERTAIN: &str = "/*?*/ ";

/// Whether the header `text` marks the parameter whose name is at `start`.
fn is_uncertain(text: &str, start: usize) -> bool {
    text.get(..start).is_some_and(|before| {
        let segment = before
            .rfind(['(', ','])
            .map_or(before, |at| &before[at + 1..]);
        segment.trim_start().starts_with(UNCERTAIN)
    })
}

/// The header `line` without the parameters of `tokens`.
fn without_parameters(line: &SourceLine, tokens: &[&crate::decompile::tokens::Token]) -> String {
    let mut text = line.text.clone();
    for token in tokens.iter().rev() {
        let start = token.start as usize;
        let mut end = start + usize::from(token.len);
        let Some(mut from) = text
            .get(..start)
            .and_then(|before| before.rfind(['(', ',']))
        else {
            continue;
        };
        if text.as_bytes()[from] == b'(' {
            // The first one: the comma behind it goes.
            from += 1;
            end += if text[end..].starts_with(", ") { 2 } else { 0 };
        }
        text.replace_range(from..end, "");
    }
    text
}

/// The marked argument whose name is at `start..end` and those behind it, when
/// all of them are marked and none does more than read a value, with the place
/// where the list ends.
fn marked_tail(text: &str, start: usize, end: usize) -> Option<(Vec<&str>, usize)> {
    if !text.get(..start)?.ends_with(UNCERTAIN) {
        return None;
    }
    let mut found = vec![text.get(start..end)?];
    let mut at = end;
    while !text.get(at..)?.starts_with(')') {
        let next = text[at..].strip_prefix(", ")?.strip_prefix(UNCERTAIN)?;
        let from = text.len() - next.len();
        let argument = &next[..next.find([',', ')', '(', '=', '"', '\''])?];
        found.push(argument);
        at = from + argument.len();
    }
    Some((found, at))
}

/// The pointer type a function header spells for the parameter at
/// `start..end` (`void f(uint64_t *rdi, uint32_t rsi) {`), with the byte
/// where it starts: the text between the `(` or `,` before the name and the
/// name. None unless the line is a header (a function token before the
/// name, `) {` at its end) and a `,` or `)` follows the name.
fn header_parameter_type(line: &SourceLine, start: usize, end: usize) -> Option<(usize, &str)> {
    let text = line.text.as_str();
    if !text.trim_end().ends_with(") {") || text.trim_start().starts_with("//") {
        return None;
    }
    if !line
        .tokens
        .iter()
        .any(|token| token.kind == TokenKind::Function && (token.start as usize) < start)
    {
        return None;
    }
    let after = text.get(end..)?.trim_start();
    if !after.starts_with([',', ')']) {
        return None;
    }
    let before = text.get(..start)?;
    let cut = before.rfind(['(', ','])? + 1;
    let segment = before[cut..].trim_start();
    // A parameter the code may not take: `/*?*/ uint32_t *arm_r1`.
    let segment = segment.strip_prefix(UNCERTAIN).unwrap_or(segment);
    let type_start = start - segment.len();
    let ty = text.get(type_start..start)?;
    (ty.ends_with('*') && !ty.starts_with('(')).then_some((type_start, ty))
}

/// A byte constant as a signed step: `4`, `0xfffffffffffffffc` and `-4` are
/// 4, -4 and -4.
fn step_constant(text: &str) -> Option<i64> {
    let parse = |text: &str| -> Option<u64> {
        match text.strip_prefix("0x") {
            Some(digits) => u64::from_str_radix(digits, 16).ok(),
            None => text.parse().ok(),
        }
    };
    match text.strip_prefix('-') {
        Some(rest) => {
            let magnitude = parse(rest)?;
            (magnitude <= 1u64 << 63).then(|| (magnitude as i64).wrapping_neg())
        }
        None => Some(parse(text)? as i64),
    }
}

/// The bytes of an element type as a declaration spells it
/// (`uint32_t`, `struct node`, `const char`).
fn element_size(text: &str, abi: &Abi, resolver: &dyn Resolver) -> Option<u64> {
    if let Some(bytes) = cast_size(text) {
        return Some(bytes);
    }
    let ty = c::parse_type(text, abi, resolver).ok()?;
    layout::size_align(&ty, abi, resolver).map(|(size, _)| size)
}

/// A subscript index as the array-types layer prints it (`0xe`, `5`,
/// `-0x1`).
fn index_literal(text: &str) -> Option<i64> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text),
    };
    let value = match digits.strip_prefix("0x") {
        Some(digits) => i128::from_str_radix(digits, 16).ok()?,
        None => digits.parse::<i128>().ok()?,
    };
    let value = i64::try_from(value).ok()?;
    Some(if negative { -value } else { value })
}

/// The list of a call or the bracket the value at `start` is in: where it
/// opens, and which of its arguments the value is.
fn argument_of(text: &str, start: usize) -> Option<(usize, usize)> {
    let code = void_returns::mask(text);
    let (mut depth, mut index) = (0usize, 0usize);
    for at in (0..start).rev() {
        match code[at] {
            b')' | b']' | b'}' => depth += 1,
            b'(' if depth == 0 => return Some((at, index)),
            b'[' | b'{' if depth == 0 => return None,
            b'(' | b'[' | b'{' => depth -= 1,
            b',' if depth == 0 => index += 1,
            _ => {}
        }
    }
    None
}

/// Whether the pointer at `start..end` is an argument or compared, also as a
/// whole number.
fn handed_on_or_compared(text: &str, start: usize, end: usize) -> bool {
    let before = values::without_notes(&text[..start]);
    let before = before.strip_suffix("(uint64_t)").unwrap_or(before);
    let before = values::without_notes(before);
    let after = values::behind(&text[end..]);
    let opens = ["(", ",", "==", "!=", "&&", "||", "!"];
    let closes = [")", ",", "==", "!=", "&&", "||", "?"];
    opens.iter().any(|sign| before.ends_with(sign)) && closes.iter().any(|s| after.starts_with(s))
}

/// A use of a typed pointer that does not depend on the size of its
/// elements: assigning it, passing it to a call, comparing it, storing it
/// or returning it. Pointer arithmetic, indexing, dereferencing and taking
/// its address do depend on the declared element type and are not allowed
/// once the declaration is rewritten.
fn safe_value_use(text: &str, start: usize, end: usize) -> bool {
    let before = text.get(..start).unwrap_or("");
    let before = before.strip_suffix(UNCERTAIN).unwrap_or(before).trim_end();
    let after = text.get(end..).unwrap_or("").trim_start();
    let before_char = before.chars().next_back();
    let after_char = after.chars().next();
    let before_two: String = before
        .chars()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let after_two: String = after.chars().take(2).collect();
    // A shift or a compound assignment changes the value through the
    // pointer's arithmetic, and an increment is a step.
    let arithmetic_operator = [
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "++", "--",
    ];
    if arithmetic_operator.contains(&before_two.as_str())
        || arithmetic_operator.contains(&after_two.as_str())
    {
        return false;
    }
    // Logical operators and comparisons read the pointer's value; they do
    // not scale it.
    let value_only = ["&&", "||", "==", "!=", "<=", ">="];
    if value_only.contains(&before_two.as_str()) || value_only.contains(&after_two.as_str()) {
        return true;
    }
    if (before_char == Some('<') && !before.ends_with("<<"))
        || (after_char == Some('<') && !after.starts_with("<<"))
        || (before_char == Some('>') && !before.ends_with(">>"))
        || (after_char == Some('>') && !after.starts_with(">>"))
    {
        return true;
    }
    let arithmetic = |c: char| {
        matches!(
            c,
            '+' | '-' | '*' | '/' | '%' | '&' | '|' | '^' | '~' | '<' | '>'
        )
    };
    !before_char.is_some_and(arithmetic)
        && !after_char.is_some_and(arithmetic)
        && !before_char.is_some_and(|c| c == '[')
        && !after_char.is_some_and(|c| c == '[' || c == ']')
}

/// Type spellings compared without spaces: `uint32_t *` and
/// `(uint32_t *)` name one type.
fn normalized_type(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Whether `cast` is the outermost operation of the initializer of the
/// declarator ending at `declarator_end`: it is the first non-space token
/// after `=` and the operand it casts runs to the end of the initializer.
/// A cast inside arithmetic (`(char *)out + 5`) is not: its type decides
/// that arithmetic, so changing it would change the address.
fn cast_is_outermost(
    text: &str,
    declarator_end: usize,
    cast: &crate::decompile::tokens::Token,
) -> bool {
    let start = cast.start as usize;
    let Some(head) = text.get(declarator_end..start) else {
        return false;
    };
    let Some(equal) = head.rfind('=') else {
        return false;
    };
    if !head[equal + 1..].trim().is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    let Some(mut at) = unary_expression_end(bytes, start + usize::from(cast.len), 0) else {
        return false;
    };
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    matches!(bytes.get(at).copied(), None | Some(b';') | Some(b','))
}

/// The end of the operand expression starting at `at` (a C unary or
/// postfix expression), for telling whether a cast is the outermost
/// operation. Parenthesized expressions, calls, subscripts, member steps and
/// literals are consumed; a binary operator ends the operand.
fn unary_expression_end(bytes: &[u8], at: usize, depth: usize) -> Option<usize> {
    if depth > 16 {
        return None;
    }
    let mut at = at;
    skip_space(bytes, &mut at);
    while matches!(
        bytes.get(at).copied(),
        Some(b'*' | b'&' | b'-' | b'+' | b'!' | b'~')
    ) {
        at += 1;
        skip_space(bytes, &mut at);
    }
    // One primary.
    let parenthesized = match bytes.get(at).copied()? {
        b'(' => {
            at = skip_balanced(bytes, at, b'(', b')')?;
            true
        }
        b'[' => {
            at = skip_balanced(bytes, at, b'[', b']')?;
            true
        }
        b'"' | b'\'' => {
            at = skip_quoted(bytes, at)?;
            false
        }
        byte if byte.is_ascii_alphanumeric() || byte == b'_' => {
            at = identifier_end(bytes, at);
            false
        }
        _ => return None,
    };
    // Postfix calls, subscripts and members.
    loop {
        skip_space(bytes, &mut at);
        match bytes.get(at).copied() {
            Some(b'(') => at = skip_balanced(bytes, at, b'(', b')')?,
            Some(b'[') => at = skip_balanced(bytes, at, b'[', b']')?,
            Some(b'.') => {
                at += 1;
                skip_space(bytes, &mut at);
                at = identifier_end(bytes, at);
            }
            Some(b'-') if bytes.get(at + 1).copied() == Some(b'>') => {
                at += 2;
                skip_space(bytes, &mut at);
                at = identifier_end(bytes, at);
            }
            _ => break,
        }
    }
    skip_space(bytes, &mut at);
    // `(type)name` is a cast whose operand runs on; the type is not known
    // here, but `(expression)name` is not valid C, so a name after a
    // parenthesized group is the operand of a cast.
    if parenthesized
        && bytes
            .get(at)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
    {
        at = unary_expression_end(bytes, at, depth + 1)?;
    }
    Some(at)
}

fn skip_space(bytes: &[u8], at: &mut usize) {
    while bytes
        .get(*at)
        .is_some_and(|byte| byte.is_ascii_whitespace())
    {
        *at += 1;
    }
}

fn identifier_end(bytes: &[u8], at: usize) -> usize {
    let mut at = at;
    while bytes
        .get(at)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'.')
    {
        at += 1;
    }
    at
}

fn skip_quoted(bytes: &[u8], at: usize) -> Option<usize> {
    let quote = *bytes.get(at)?;
    let mut at = at + 1;
    while let Some(&byte) = bytes.get(at) {
        if byte == b'\\' {
            at += 2;
            continue;
        }
        at += 1;
        if byte == quote {
            return Some(at);
        }
    }
    None
}

fn split_call_args(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' | b'\'' => {
                if let Some(next) = skip_quoted(bytes, i) {
                    i = next;
                    continue;
                }
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < inner.len() || !out.is_empty() {
        out.push(&inner[start..]);
    }
    out
}

fn parse_sp_minus_hex(arg: &str, sp: &str) -> Option<i64> {
    let rest = arg.strip_prefix(sp)?.trim_start();
    let hex = rest.strip_prefix("- 0x")?;
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    i64::from_str_radix(hex, 16).ok()?.checked_neg()
}

fn clean_slot_name(param_name: &str, type_name: &str) -> String {
    let valid = |s: &str| {
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !s.as_bytes()[0].is_ascii_digit()
    };
    if valid(param_name) && param_name != "this" {
        return param_name.to_owned();
    }
    let tail = type_name.rsplit("::").next().unwrap_or(type_name);
    let tail = tail.split('#').next().unwrap_or(tail);
    let mut lowered = String::with_capacity(tail.len());
    for ch in tail.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            lowered.push(ch.to_ascii_lowercase());
        }
    }
    if valid(&lowered) {
        lowered
    } else {
        "local".to_owned()
    }
}

fn skip_balanced(bytes: &[u8], at: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut at = at;
    while let Some(&byte) = bytes.get(at) {
        if byte == b'"' || byte == b'\'' {
            at = skip_quoted(bytes, at)?;
            continue;
        }
        if byte == open {
            depth += 1;
        } else if byte == close {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(at + 1);
            }
        }
        at += 1;
    }
    None
}

fn token_text<'a>(text: &'a str, token: &crate::decompile::tokens::Token) -> Option<&'a str> {
    let start = token.start as usize;
    text.get(start..start + usize::from(token.len))
}

#[cfg(test)]
thread_local! {
    /// For tests: the tokens and names this thread looked at to give each
    /// variable a name of its own.
    static NAMES_PASSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Names for the variables that cannot keep theirs: `n_2`, `n_3` and so on.
/// A file can give thousands of variables one name, so the text is read once
/// and no number is looked at twice.
struct FreeNames<'a> {
    set: &'a AnnotationSet,
    lines: &'a [SourceLine],
    /// The texts of the tokens, once a name is asked for.
    words: Option<HashSet<&'a str>>,
    /// The last number looked at, by name.
    last: HashMap<String, u32>,
}

impl<'a> FreeNames<'a> {
    fn new(set: &'a AnnotationSet, lines: &'a [SourceLine]) -> Self {
        Self {
            set,
            lines,
            words: None,
            last: HashMap::new(),
        }
    }

    /// The next `<name>_<number>` that neither `taken` nor the text has and
    /// no function or global is called. It is added to `taken`.
    fn take(&mut self, taken: &mut std::collections::BTreeSet<String>, name: &str) -> String {
        let lines = self.lines;
        let words = self.words.get_or_insert_with(|| {
            let tokens = lines.iter().flat_map(|line| {
                let tokens = line.tokens.iter();
                tokens.filter_map(move |token| token_text(&line.text, token))
            });
            #[cfg(test)]
            let tokens = tokens.inspect(|_| NAMES_PASSED.set(NAMES_PASSED.get() + 1));
            tokens.collect()
        });
        let last = self.last.entry(name.to_owned()).or_insert(1);
        loop {
            *last += 1;
            #[cfg(test)]
            NAMES_PASSED.set(NAMES_PASSED.get() + 1);
            let shown = format!("{name}_{last}");
            if !words.contains(shown.as_str())
                && self.set.named(&shown).is_none()
                && taken.insert(shown.clone())
            {
                return shown;
            }
        }
    }
}

/// The token before `index` that covers bytes; the pipeline puts
/// zero-length type tokens at the start of an operand.
fn previous_nonempty<'a>(
    tokens: &[&'a crate::decompile::tokens::Token],
    index: usize,
) -> Option<&'a crate::decompile::tokens::Token> {
    tokens[..index]
        .iter()
        .rev()
        .copied()
        .find(|token| token.len != 0)
}

/// The index of the first token after `index` that covers bytes.
fn next_nonempty_index(tokens: &[&crate::decompile::tokens::Token], index: usize) -> Option<usize> {
    (index + 1..tokens.len()).find(|&at| tokens[at].len != 0)
}

/// `base[k]` from `tokens[index]` on, with a constant `k` the array-types
/// layer prints for a step of whole elements: the end of the `]` token and
/// `k`. None for any other use of `base`.
fn subscript(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
) -> Option<(usize, i64)> {
    let base = tokens[index];
    let base_end = base.start as usize + usize::from(base.len);
    let literal = tokens[index + 1..]
        .iter()
        .copied()
        .find(|token| token.len != 0)?;
    if literal.kind != TokenKind::Literal {
        return None;
    }
    let literal_start = literal.start as usize;
    let literal_end = literal_start + usize::from(literal.len);
    if literal_start != base_end + 1 || text.as_bytes().get(base_end) != Some(&b'[') {
        return None;
    }
    let close = tokens[index + 1..]
        .iter()
        .copied()
        .find(|token| token.start as usize >= literal_end && token.len != 0)?;
    if close.kind != TokenKind::Operator
        || close.start as usize != literal_end
        || text.get(literal_end..literal_end + usize::from(close.len)) != Some("]")
    {
        return None;
    }
    let end = literal_end + usize::from(close.len);
    Some((end, index_literal(text.get(literal_start..literal_end)?)?))
}

const NO_STRUCTURE: &str = "the declared type is no structure or union, so no member names it; it keeps the stored pointer type";

/// Why a use of a planned struct pointer keeps the stored pointer type:
/// no structure to name a member of, an offset that overflows, or no
/// member at the byte offset (of exactly `width` bytes, or, for an
/// address, `width` 0, one that starts there).
fn no_member_reason(structure: bool, offset: Option<i64>, width: u64) -> KeptReason {
    if !structure {
        return match width {
            0 => KeptReason::Said(NO_STRUCTURE),
            _ => KeptReason::NoStructure,
        };
    }
    offset.map_or(
        KeptReason::Said("its byte offset overflows, so it keeps the stored pointer type"),
        |offset| KeptReason::NoMember { offset, width },
    )
}

impl std::fmt::Display for KeptReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (offset, width) = match *self {
            Self::Said(reason) => return f.write_str(reason),
            Self::NoStructure => return f.write_str(NO_STRUCTURE),
            Self::NoMember { offset, width } => (offset, width),
        };
        let sign = if offset < 0 { "-" } else { "" };
        let at = offset.unsigned_abs();
        if width == 0 {
            return write!(
                f,
                "no member starts at byte {sign}0x{at:x}, so the address keeps the stored pointer type"
            );
        }
        write!(
            f,
            "no member of exactly {width} bytes starts at byte {sign}0x{at:x} (no member there, one of another width, or a byte inside one), so it keeps the stored pointer type"
        )
    }
}

/// `*(T*)(p + k)` around the step of `tokens[index]` that ends at `stop`:
/// the range of the whole dereference and the bytes `T` reads.
fn cast_dereference_around(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
    stop: usize,
) -> Option<(usize, usize, u64)> {
    let previous = previous_nonempty(tokens, index)?;
    if previous.kind != TokenKind::Operator {
        return None;
    }
    let cast = token_text(text, previous)?;
    let inner = cast.strip_prefix("*(")?.strip_suffix("*)")?;
    let width = cast_size(inner.trim())?;
    let previous_end = previous.start as usize + usize::from(previous.len);
    if text.get(previous_end..tokens[index].start as usize)?.trim() != "(" {
        return None;
    }
    let after = text.get(stop..)?;
    let close = stop + (after.len() - after.trim_start().len());
    (text.as_bytes().get(close) == Some(&b')')).then_some((
        previous.start as usize,
        close + 1,
        width,
    ))
}

#[cfg(test)]
thread_local! {
    /// For tests: how many lines this thread read for their calls.
    static CALLS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The arguments of the calls of a line whose arguments are inferred, in
/// order: from behind the parenthesis or the comma to the next one. One pass
/// over the line, which can have thousands of them.
fn inferred_arguments(text: &str) -> Vec<std::ops::Range<usize>> {
    #[cfg(test)]
    CALLS_READ.set(CALLS_READ.get() + 1);
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    // The starts of the arguments at the open parentheses, and at which of
    // them each parenthesis begins.
    let (mut starts, mut open) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            quote @ (b'"' | b'\'') => {
                at += 1;
                while at < bytes.len() && bytes[at] != quote {
                    at += if bytes[at] == b'\\' { 2 } else { 1 };
                }
            }
            b'/' if bytes[at..].starts_with(b"/*") => {
                let Some(length) = text[at..].find("*/") else {
                    break;
                };
                at += length + 1;
            }
            b'(' => {
                open.push(starts.len());
                starts.push(at + 1);
            }
            b',' if !open.is_empty() => starts.push(at + 1),
            b')' => {
                if let Some(first) = open.pop() {
                    let rest = text[at + 1..].trim_start();
                    if rest.starts_with("/* arguments inferred") {
                        let ends = starts[first + 1..].iter().map(|next| next - 1);
                        let ends = ends.chain(std::iter::once(at));
                        found.extend(starts[first..].iter().zip(ends).map(|(from, to)| *from..to));
                    }
                    starts.truncate(first);
                }
            }
            _ => {}
        }
        at += 1;
    }
    found.sort_unstable_by_key(|argument| argument.start);
    found
}

/// Whether the name at `start..end` is all of one of these `arguments`,
/// maybe behind a cast.
fn whole_argument(
    text: &str,
    arguments: &[std::ops::Range<usize>],
    start: usize,
    end: usize,
) -> bool {
    let at = arguments.partition_point(|argument| argument.start <= start);
    let Some(argument) = at.checked_sub(1).map(|at| &arguments[at]) else {
        return false;
    };
    if end > argument.end || !text[end..argument.end].trim().is_empty() {
        return false;
    }
    let before = text[argument.start..start].trim();
    let before = before.strip_prefix("/*?*/").unwrap_or(before).trim();
    let cast = before.strip_suffix(')').unwrap_or_default();
    before.is_empty() || cast.starts_with('(') && !cast.contains(')')
}

/// The variables a line of the function's own declarations has, `uint32_t
/// local_24, *local_c;`: start and end of each with its stars, and its name.
fn declarators(line: &SourceLine) -> Vec<(usize, usize, &str)> {
    let ty = |token: &crate::decompile::tokens::Token| token.kind == TokenKind::Type;
    let list = line.text.strip_prefix("    ").and_then(|text| {
        let text = text.strip_suffix(';')?;
        let first = text.split(", ").next()?;
        (!text.contains(['=', '('])).then_some((text, first.rfind(' ')? + 1))
    });
    let Some((text, first)) = list.filter(|_| line.tokens.iter().any(|t| t.start == 4 && ty(t)))
    else {
        return Vec::new();
    };
    let mut at = 4 + first;
    let parts = text[first..].split(", ").map(|part| {
        let start = at;
        at += part.len() + 2;
        (start, start + part.len(), part.trim_start_matches('*'))
    });
    parts.collect()
}

/// Whether the address `start..stop` (a step of `ident`) is used only as a
/// value whose type does not matter to C's arithmetic: a call argument, a
/// returned value or the value assigned to another variable. Its address
/// may then be printed as `&p->member`.
fn address_value_context(text: &str, start: usize, stop: usize, ident: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let ends_with_word = |head: &str, name: &str| {
        head.strip_suffix(name)
            .is_some_and(|rest| !rest.chars().next_back().is_some_and(word))
    };
    let (Some(before), Some(after)) = (text.get(..start), text.get(stop..)) else {
        return false;
    };
    let before = before.trim_end();
    let next = after.trim_start().chars().next();
    if ends_with_word(before, "return") {
        return next == Some(';');
    }
    match before.chars().next_back() {
        Some(',') => matches!(next, Some(',' | ')')),
        Some('(') => {
            let head = before[..before.len() - 1].trim_end();
            let call = head.chars().next_back().is_some_and(word)
                && !["if", "while", "for", "switch", "return", "sizeof"]
                    .iter()
                    .any(|keyword| ends_with_word(head, keyword));
            call && matches!(next, Some(',' | ')'))
        }
        Some('=') => {
            let head = &before[..before.len() - 1];
            let assignment =
                !head.ends_with(['=', '!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^']);
            assignment && !ends_with_word(head.trim_end(), ident) && next == Some(';')
        }
        _ => false,
    }
}

/// Whether a use changes the pointer itself by its elements (`p++`,
/// `--p`, `p += 2`) or takes its address (`&p`): no cast keeps those.
fn changes_pointer(text: &str, start: usize, end: usize) -> bool {
    let before = text.get(..start).unwrap_or("").trim_end();
    let after = text.get(end..).unwrap_or("").trim_start();
    if before.ends_with("++") || before.ends_with("--") {
        return true;
    }
    if before.ends_with('&') && !before.ends_with("&&") {
        return true;
    }
    if after.starts_with("++") || after.starts_with("--") {
        return true;
    }
    ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
        .iter()
        .any(|operator| after.starts_with(operator))
}

/// Put a cast before a place of the line, whatever edits it has.
fn put_before(text: &str, edits: &mut Vec<LineEdit>, fix: &values::Fix) {
    let whole = edits
        .iter_mut()
        .find(|edit| edit.start == fix.start && edit.end == fix.end);
    if let Some(edit) = whole {
        let (before, star, after) = fix.around(&edit.text);
        edit.text = format!("{before}{}{after}", &edit.text[usize::from(star)..]);
        return;
    }
    // The first and the last part of a place that other edits lie in.
    let (before, star, after) = fix.around(&text[fix.start..fix.end]);
    if let Some(edit) = edits.iter_mut().find(|edit| edit.start == fix.start) {
        edit.text.insert_str(0, &before);
    } else {
        let end = identifier_end(text.as_bytes(), fix.start).clamp(fix.start + 1, fix.end);
        let was = &text[fix.start..end];
        edits.push(LineEdit {
            start: fix.start,
            end,
            text: format!("{before}{}", &was[usize::from(star)..]),
            kind: "value",
            was: was.to_owned(),
            declared: None,
        });
    }
    if after.is_empty() {
        return;
    }
    if let Some(edit) = edits.iter_mut().find(|edit| edit.end == fix.end) {
        edit.text.push_str(after);
    } else {
        let was = &text[fix.end - 1..fix.end];
        edits.push(LineEdit {
            start: fix.end - 1,
            end: fix.end,
            text: format!("{was}{after}"),
            kind: "value",
            was: was.to_owned(),
            declared: None,
        });
    }
}

/// Whether a postfix operator (`[`, `(`, `.`, `->`) follows `end`: a cast
/// of the operand before it needs parentheses.
fn postfix_follows(text: &str, end: usize) -> bool {
    let after = text.get(end..).unwrap_or("").trim_start();
    after.starts_with(['[', '(', '.']) || after.starts_with("->")
}

/// The artifact and the display rules selected for all passes over its
/// page, including a retry after annotation growth.
pub(crate) struct PinnedTypes<'a> {
    set: &'a AnnotationSet,
    entry: u64,
    pins: annotations::present::Pins<'a>,
    native_arm_names: bool,
    /// The store and the binary, to ask what the code of a called function
    /// reads.
    code: Option<(&'a std::path::Path, &'a str)>,
}

const PROFILE_UNAVAILABLE: &str = "the stored ARM32 decompilation profile could not be verified. Retry this page to apply saved types";

impl<'a> PinnedTypes<'a> {
    pub(crate) fn stored(
        root: &'a std::path::Path,
        binary_id: &'a str,
        set: &'a AnnotationSet,
        entry: u64,
        pins: impl Into<annotations::present::Pins<'a>>,
    ) -> Result<Self, &'static str> {
        let pins = pins.into();
        let mut view = Self::select(set, entry, pins, || {
            crate::decomp_store::stored_semantic_profile(root, binary_id, entry, pins.artifact)
        })?;
        view.code = Some((root, binary_id));
        Ok(view)
    }

    /// Only the verified decompilation pin selects bit 116. A readable
    /// older profile keeps its display. A failed read establishes neither
    /// behavior, even when a session still has the original lines.
    fn select(
        set: &'a AnnotationSet,
        entry: u64,
        pins: impl Into<annotations::present::Pins<'a>>,
        read: impl FnOnce() -> anyhow::Result<crate::decompile::profile::ProfileId>,
    ) -> Result<Self, &'static str> {
        use crate::decompile::profile::{
            ARM_CALL_ARGUMENT_OFFSETS, ARM32_CALL_ARGUMENTS_PROFILE_OFFSET, profile,
        };
        let arm = Some((Abi::AAPCS32, Platform::Posix));
        let native_arm_names = store::config_of(set) == arm
            && set
                .get(store::CONFIG, store::CONFIG_KEY)
                .is_some_and(|config| {
                    config.value["format"] == "elf"
                        && config.value["architecture"]
                            .as_str()
                            .is_some_and(|arch| store::abi_for("elf", arch) == arm)
                })
            && set
                .get(store::SIGNATURE, &annotations::address_key(entry))
                // Packed entries keep the source outside the payload.
                // Require an explicit source here because `provenance`
                // defaults older entries without one to `declared`.
                .filter(|entry| entry.value["source"] == store::DECLARED)
                .is_some_and(|entry| {
                    let value = store::unpack(&entry.value);
                    value["name_only"] != true && !value["return"].is_null()
                })
            && {
                let id = read().map_err(|_| PROFILE_UNAVAILABLE)?;
                id & ARM_CALL_ARGUMENT_OFFSETS == ARM32_CALL_ARGUMENTS_PROFILE_OFFSET
                    && profile(id).is_some_and(|profile| !profile.is_legacy())
            };
        Ok(Self {
            set,
            entry,
            pins: pins.into(),
            native_arm_names,
            code: None,
        })
    }

    pub(crate) fn apply(&self, lines: &[SourceLine], whole_function: bool) -> Option<Applied> {
        apply_lines(self, lines, whole_function, true)
    }

    /// The edits for `lines`, which start at line `offset` of a function of
    /// `line_count` lines, and the summary. What a page shows is decided
    /// from every line of the function, so it does not depend on the page or
    /// on which page was asked first. `read` gives all lines: it is called
    /// for a page that is not the whole function, unless the function is one
    /// of the few the set was last asked for. The summary speaks of the
    /// function; its substitutions are those of the page.
    pub(crate) fn page<T: std::ops::Deref<Target = [SourceLine]>>(
        &self,
        lines: &[SourceLine],
        offset: usize,
        line_count: usize,
        read: impl FnOnce() -> anyhow::Result<T>,
    ) -> anyhow::Result<Option<Applied>> {
        if !has_types(self.set) {
            return Ok(None);
        }
        if offset == 0 && lines.len() == line_count {
            return Ok(self.apply(lines, true));
        }
        let key = format!(
            "types.whole/{:x}/{:?}/{}",
            self.entry, self.pins, self.native_arm_names
        );
        let bytes = |whole: &Option<Kept>| whole.as_ref().map_or(0, Kept::bytes);
        let whole = self.set.recent(&key, bytes, || {
            let all = read()?;
            anyhow::ensure!(all.len() == line_count, "the stored pseudocode ended early");
            let whole = self.apply(&all, true);
            drop(all);
            whole.map(Kept::new).transpose()
        })?;
        let Some(whole) = whole.as_ref() else {
            return Ok(None);
        };
        let page = whole.page(lines, offset);
        anyhow::ensure!(
            page.is_some(),
            "the page is not one of the stored pseudocode"
        );
        Ok(page)
    }
}

/// The edits for `lines` (stored lines of the function at `entry`, from
/// decompilation `artifact`). None when the set holds no types.
/// Without the store to verify the artifact's profile, retain the
/// historical behavior.
/// `whole_function` says the lines are every line of the function: only
/// then is a variable's declaration rewritten, because the size of the
/// elements every use steps by must be known for every line that shows it,
/// and only then is what was decided kept with the set.
pub fn apply(
    set: &AnnotationSet,
    binary_id: &str,
    entry: u64,
    artifact: &str,
    lines: &[SourceLine],
    whole_function: bool,
) -> Option<Applied> {
    let _ = binary_id;
    let view = PinnedTypes {
        set,
        entry,
        pins: artifact.into(),
        native_arm_names: false,
        code: None,
    };
    view.apply(lines, whole_function)
}

fn apply_lines(
    view: &PinnedTypes<'_>,
    lines: &[SourceLine],
    whole_function: bool,
    void_returns: bool,
) -> Option<Applied> {
    let set = view.set;
    if !has_types(set) {
        return None;
    }
    let (abi, platform) = store::config_of(set).unwrap_or((Abi::SYSV_X86_64, Platform::Posix));
    let resolvers = Resolvers::new(set, &abi, platform);
    let globals = globals(set, &abi, &resolvers);
    apply_inner(
        view,
        abi,
        platform,
        globals,
        Arc::new(HashMap::new()),
        Arc::new(HashMap::new()),
        Arc::new(HashMap::new()),
        Arc::new(Vec::new()),
        None,
        lines,
        lines,
        whole_function,
        void_returns,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_inner(
    view: &PinnedTypes<'_>,
    abi: Abi,
    platform: Platform,
    globals: Arc<GlobalIndex>,
    tls_symbols: Arc<HashMap<i64, String>>,
    data_symbols: Arc<HashMap<u64, String>>,
    vtable_slots: Arc<HashMap<(String, u64), String>>,
    ro_segments: Arc<Vec<(u64, Vec<u8>)>>,
    frame_size: Option<u64>,
    lines: &[SourceLine],
    definitions: &[SourceLine],
    whole_function: bool,
    void_returns: bool,
    use_memo: bool,
) -> Option<Applied> {
    let &PinnedTypes {
        set,
        entry,
        pins,
        native_arm_names,
        code,
    } = view;
    // Before the context, which reads the lines of them.
    let (void_body, calls);
    let resolvers = Resolvers::new(set, &abi, platform);
    let pointer_size = u64::from(abi.pointer_size);
    // A variable's or a signature parameter's subscripts and steps count
    // in the elements the stored declaration gives it.
    let printed_pointers = if whole_function
        && (set.kind(store::VARIABLE).next().is_some()
            || set
                .get(store::SIGNATURE, &annotations::address_key(entry))
                .is_some())
    {
        pointer_declarations(lines.iter(), &abi, &resolvers)
    } else {
        HashMap::new()
    };
    let stack_pointer = store::stack_pointer(&abi);
    let mut context = Context {
        set,
        abi,
        resolvers,
        entry,
        pins,
        stack_pointer,
        frame_size,
        native_arm_names,
        arm_names: Vec::new(),
        registers: if spells_native_arm(&abi, native_arm_names, lines) {
            crate::decompile::calls::argument_registers(crate::ir::CallConvention::Aapcs32)
        } else {
            store::argument_registers(&abi)
        },
        places: Vec::new(),
        arm: ArmCode {
            file: store::hard_float_of(set),
            ..ArmCode::default()
        },
        vars: HashMap::new(),
        inferred_local_vars: std::collections::HashSet::new(),
        inferred_decl_edits: HashMap::new(),
        inferred_local_used: std::collections::HashSet::new(),
        vptr_aliases: HashMap::new(),
        vslot_aliases: HashMap::new(),
        slots: BTreeMap::new(),
        globals,
        tls_symbols,
        data_symbols,
        vtable_slots,
        ro_segments,
        used_types: BTreeMap::new(),
        variable_names: set
            .prefixed(annotations::VARIABLE_NAME, &format!("0x{entry:x}/"))
            .next()
            .is_some(),
        counters: lines
            .iter()
            .flat_map(|line| {
                line.tokens
                    .iter()
                    .filter(|token| token.kind == TokenKind::Local)
                    .filter_map(|token| {
                        let start = token.start as usize;
                        let text = line.text.get(start..start + usize::from(token.len))?;
                        let generated =
                            annotations::present::counter_generated_name(text, token.entity)?;
                        Some((text.to_owned(), generated))
                    })
            })
            .collect(),
        claimed_counters: annotations::present::claimed_counter_names(set, entry, pins),
        moved: HashMap::new(),
        shared_names: BTreeMap::new(),
        homes: BTreeMap::new(),
        no_homes: false,
        member_lookups_cut: 0,
        named_widths: named_widths(lines.iter().map(|line| line.text.as_str()), pointer_size),
        printed_pointers,
        used_variables: std::collections::BTreeSet::new(),
        frame_objects: BTreeMap::new(),
        declared_objects: std::collections::BTreeSet::new(),
        used_globals: std::collections::BTreeSet::new(),
        variables_unresolved: BTreeMap::new(),
        steps_scaled: 0,
        steps_unresolved: BTreeMap::new(),
        signature_shown: false,
        result_partial: None,
        shown_result: None,
        signature_withheld: false,
        code_places: CodePlaces::default(),
        code_conflict: None,
        declared_vars: std::collections::BTreeSet::new(),
        header_registers: std::collections::BTreeSet::new(),
        current_line: 0,
        line_scopes: Vec::new(),
        slot_union_arms: HashMap::new(),
        var_union_arms: HashMap::new(),
        slot_line_arms: HashMap::new(),
        var_line_arms: HashMap::new(),
        header_partial: None,
        text_typed: BTreeMap::new(),
        cast_reads: BTreeMap::new(),
        silent: BTreeMap::new(),
        silent_reads: Vec::new(),
        left_out: Vec::new(),
        go: false,
        declaration: Declaration::default(),
        handed_on: std::collections::BTreeSet::new(),
        not_passed: std::collections::BTreeSet::new(),
        beside: std::collections::BTreeSet::new(),
        own_copy: false,
        fields_kept: Vec::new(),
        lines,
        declarations: std::cell::OnceCell::new(),
        spellings: Spellings::default(),
        wide: BTreeMap::new(),
        values_unknown: Vec::new(),
        values_unknown_count: 0,
        unsure: std::collections::BTreeSet::new(),
    };
    // The function's signature and typed variables, read once per set
    // revision and decompilation artifact.
    // (The set is immutable: what it says of a function is kept with it.)
    // A part of the text decides nothing for the other parts.
    let mut load = || {
        let (signature, declared, withheld) = context.load_signature(lines);
        context.load_variables();
        let loaded = Loaded {
            signature,
            declared,
            withheld,
            header_partial: context.header_partial.take(),
            text_typed: std::mem::take(&mut context.text_typed),
            cast_reads: std::mem::take(&mut context.cast_reads),
            silent: std::mem::take(&mut context.silent),
            left_out: std::mem::take(&mut context.left_out),
            go: context.go,
            declaration: context.declaration,
            own_copy: context.own_copy,
            code_places: std::mem::take(&mut context.code_places),
            code_conflict: context.code_conflict.take(),
            places: std::mem::take(&mut context.places),
            arm: std::mem::take(&mut context.arm),
            vars: std::mem::take(&mut context.vars),
            slots: std::mem::take(&mut context.slots),
        };
        context.loaded_nothing_else();
        loaded
    };
    let loaded = if whole_function && use_memo {
        let key = format!("types.loaded/{entry:x}/{pins:?}/{native_arm_names}");
        set.memo(&key, load)
    } else {
        std::sync::Arc::new(load())
    };
    context.restore(&loaded);
    // The first page read may contain only a recursive call. Decide the
    // function and register names from the saved signature and annotations
    // alone, without borrowing any type evidence from other pages.
    let signature = loaded.signature.clone();
    let withheld_signature = loaded.withheld.clone();
    let arm_reason = signature
        .as_ref()
        .filter(|_| native_arm_names)
        .and_then(|(name, sig, _)| context.arm_parameters(name.as_deref(), sig));
    if arm_reason.is_some() {
        // The generic loader also populated the older bare rN aliases.
        // A withheld prototype must not rename either spelling.
        context.vars.retain(|_, var| var.applied);
    }
    context.signature_withheld = withheld_signature.is_some() || arm_reason.is_some();
    // Whoever states that this function has no result has read its source. A
    // file of another build and another tool's export may be wrong about it.
    void_body = signature.as_ref().and_then(|(_, sig, source)| {
        let stated = [store::DECLARED, store::DEBUG_INFO].contains(&source.as_str());
        let void = stated && matches!(context.strip(&sig.ret()), Ty::Void);
        (void && void_returns && whole_function && !context.signature_withheld)
            .then(|| void_returns::body(lines))?
    });
    let all_lines = lines;
    let lines = void_body
        .as_ref()
        .map_or(lines, |body| body.lines.as_slice());
    let mut callees = HashMap::new();
    let called = std::cell::OnceCell::new();
    let called = || {
        let new = || code.and_then(|(root, id)| CalledCode::new(set, &abi, root, id));
        called.get_or_init(new).as_ref()
    };
    calls = call_arguments::compare(lines, |address, name| {
        let callee = callees.entry(address).or_insert_with(|| {
            let declared = set.get(store::SIGNATURE, &annotations::address_key(address));
            let address = match declared {
                Some(_) => address,
                None if context.may_be_exported(name) => called()?.definition(address)?,
                None => return None,
            };
            context.taken_by(address, name)
        });
        callee.clone()
    });
    let lines = calls.lines.as_deref().unwrap_or(lines);
    context.lines = lines;
    let declared_names = signature
        .as_ref()
        .filter(|_| whole_function && !context.signature_withheld);
    if whole_function {
        context.separate_names(lines, declared_names.map(|(_, sig, _)| sig));
    }
    if let Some((_, sig, _)) = declared_names {
        // The header is going to have it.
        context.shown_result = sig.ret.clone();
        context.find_wide_parameters();
        context.shown_result = None;
    }
    // The header line the prototype replaces, found before planning: the
    // parameters whose type it shows are planned like applied variables.
    let show_header = |context: &mut Context<'_>| {
        let (name, sig, _) = signature.as_ref()?;
        if context.signature_withheld || context.header_partial.is_some() {
            return None;
        }
        lines.iter().enumerate().find_map(|(index, line)| {
            context
                .header(line, name.as_deref(), sig, loaded.declared.as_ref())
                .map(|edit| (index, edit))
        })
    };
    let mut header = show_header(&mut context);
    if header.is_some() && !context.enter_homes() {
        // The header does not have one of these parameters: its slot is a
        // variable of its own.
        context.slots = loaded.slots.clone();
        context.header_partial = loaded.header_partial.clone();
        context.no_homes = true;
        context.separate_names(lines, declared_names.map(|(_, sig, _)| sig));
        header = show_header(&mut context);
    }
    if header.is_none() && void_body.is_some() {
        // The header of the code stays, and with it what the code returns.
        return apply_inner(
            view,
            abi,
            platform,
            context.globals,
            context.tls_symbols,
            context.data_symbols,
            context.vtable_slots,
            context.ro_segments,
            frame_size,
            all_lines,
            definitions,
            true,
            false,
            use_memo,
        );
    }
    if header.is_none() {
        // It declares the registers.
        context.arm.words.clear();
        // And it has the types of the code.
        for (register, kept) in std::mem::take(&mut context.cast_reads) {
            if let Some(var) = context.vars.get_mut(&register).filter(|var| !var.applied) {
                var.ty = Ty::Void;
            }
            context.text_typed.insert(register, kept);
        }
    }
    if let Some((_, edit)) = &header {
        context.note_undeclared(lines, &edit.text);
    } else if declared_names.is_some() {
        // Only the names the code's own header has are shown then.
        context.slots = loaded.slots.clone();
        context.separate_names(lines, None);
    }
    // A header the prototype does not replace can still show the declared
    // types of the parameters whose members the text names.
    let typed_header = match &header {
        None if whole_function
            && signature.is_some()
            && !context.signature_withheld
            && context.header_partial.is_none() =>
        {
            let types = context.header_types(lines);
            context
                .header_partial
                .get_or_insert_with(|| HEADER_KEPT.to_owned());
            types
        }
        _ => None,
    };
    if whole_function {
        let prev_shown = context.signature_shown;
        context.signature_shown = header.is_some() || typed_header.is_some();
        context.infer_call_slots_and_returns(lines);
        context.infer_active_union_arms(lines);
        context.signature_shown = prev_shown;
    }
    // A variable whose declaration the text prints as a pointer of known
    // element size, and whose uses a rewritten declaration leaves
    // meaningful, is planned across every line before any is edited.
    let mut planned = if whole_function {
        context.plan_struct_pointers(
            lines,
            signature.is_some(),
            header.is_some() || typed_header.is_some(),
        )
    } else {
        vec![Vec::new(); lines.len()]
    };
    for (index, edit) in context.home_edits(lines) {
        planned[index].push(edit);
    }
    if header.is_some() {
        for (index, edit) in context.declared_twice(lines) {
            planned[index].push(edit);
        }
    }
    let void = void_body.iter().flat_map(|body| &body.edits);
    for (index, edit) in void.chain(&calls.edits) {
        planned[*index].push(edit.clone());
    }
    if let Some((index, types)) = typed_header {
        context.signature_shown = true;
        planned[index].extend(types);
    }
    let bitfield_ptrs = context.bitfield_struct_pointers(header.is_some());
    let mut edits = Vec::with_capacity(lines.len());
    let mut header_done = false;
    // The result, while the lines are those of the body.
    let mut results = None;
    for (index, line) in lines.iter().enumerate() {
        context.current_line = index;
        let planned_line = &planned[index];
        let mut line_edits = Vec::new();
        if !header_done
            && let Some((header_index, edit)) = &header
            && *header_index == index
        {
            header_done = true;
            // The prototype replaces the whole header line: a planned
            // declaration edit there would overlap it.
            line_edits.push(edit.clone());
            // Its parameters' types are now shown, so their steps can be
            // printed in elements on the lines that follow.
            context.signature_shown = true;
            results = context.results(line).filter(|_| whole_function);
        } else {
            line_edits.extend(planned_line.iter().cloned());
            context.line(line, &mut line_edits, planned_line);
            let returned = context.keep_values(line, &mut line_edits);
            if let Some(results) = &results {
                context.keep_result(line, &mut line_edits, results, &returned);
            }
            // The exception routines behind the body return for themselves.
            results = results.filter(|_| line.text != "}");
        }
        line_edits.sort_by_key(|edit| edit.start);
        if !bitfield_ptrs.is_empty()
            && !line_edits.iter().any(|e| e.kind == "signature")
            && let Some(bf_edit) =
                context.try_rewrite_bitfield_line(line, &line_edits, &bitfield_ptrs)
        {
            line_edits = vec![bf_edit];
        }
        if whole_function
            && !line_edits.iter().any(|e| e.kind == "signature")
            && let Some(post_edit) = context.post_process_line(line, &line_edits)
        {
            line_edits = vec![post_edit];
        }
        edits.push(line_edits);
    }
    // A step that was left as printed has a cast to the stored type now.
    let mut steps = std::mem::take(&mut context.steps_unresolved);
    steps.retain(|ident, _| !context.shows_declared(ident) || context.unsure.contains(ident));
    context.steps_unresolved = steps;
    if whole_function {
        context.declare_frame_objects(lines, &mut edits);
    }
    // Upgrade inline integer declarations (`uint64_t v1 = ...`) for inferred
    // struct-pointer locals that actually rewrote at least one dereference.
    if whole_function && !context.inferred_decl_edits.is_empty() {
        for (line_idx, (var_name, decl_edit)) in context.inferred_decl_edits.clone() {
            if !context.inferred_local_used.contains(&var_name) {
                continue;
            }
            if let Some(line_edits) = edits.get_mut(line_idx)
                && !line_edits
                    .iter()
                    .any(|e| decl_edit.start < e.end && decl_edit.end > e.start)
            {
                line_edits.push(decl_edit);
                line_edits.sort_by_key(|e| e.start);
            }
        }
    }
    let mut moved = Vec::new();
    let mut unordered = calls.unordered.clone();
    for list in &calls.reordered {
        let edits = &mut edits[list.line];
        if list.fits(edits) {
            if let Some(note) = &list.note {
                let at = edits.partition_point(|edit| edit.start < note.start);
                edits.insert(at, note.clone());
            }
            moved.extend(list.moves());
        } else {
            unordered.push(list.function.clone());
        }
    }
    moved.sort_by_key(|one| (one.line, one.start));
    // After every edit is planned: a variable the older access path used
    // is not also reported as having produced no edit.
    if whole_function {
        context.note_unresolved(lines);
    }
    let mut summary = json!({
        "applied": true,
        "revision": set.revision(),
        "abi": abi.name,
        "substitution_count": 0,
        "substitutions": [],
        "note": NOTE,
    });
    let mut imported = false;
    if let Some((name, sig, source, reason)) = &withheld_signature {
        // The prototype stays stored but is not shown: the body already
        // names fields through a parameter, and the stored text's accesses
        // are not proven to fit the prototype's layout.
        summary["signature"] = json!({
            "decl": c::render_signature_for(name.as_deref().unwrap_or("f"), sig, abi.pointer_size),
            "source": source,
            "withheld": reason,
        });
        summary["partial"] = json!(true);
    }
    if let Some((name, sig, source)) = &signature {
        let sig = loaded.declared.as_ref().unwrap_or(sig);
        summary["signature"] = json!({
            "decl": c::render_signature_for(name.as_deref().unwrap_or("f"), sig, abi.pointer_size),
            "source": source,
        });
        // Report whether the header was rewritten (always for DEBUG_INFO, and
        // on failure for other sources; IMPORTED sets it explicitly below).
        if !header_done || source == store::DEBUG_INFO {
            summary["signature"]["header_rewritten"] = json!(header_done);
        }
        if context.signature_withheld {
            let reason = arm_reason.unwrap_or(
                "the inferred i386 entry stack words cannot be mapped to the saved prototype's parameters"
            );
            summary["signature"]["withheld"] = json!(reason);
            summary["partial"] = json!(true);
        }
        let mut notes = Vec::new();
        if header_done && context.code_places.optimized {
            notes.push(OPTIMIZED_PLACES.to_owned());
        }
        if header_done && !loaded.left_out.is_empty() {
            notes.push(left_out_note(&loaded.left_out));
        }
        // The header shows the parameters the prototype and the code both
        // have; the reply says which are left as inferred or not shown.
        let mut reasons: Vec<String> = context.header_partial.iter().cloned().collect();
        for (register, kept) in &context.cast_reads {
            if let Some(var) = context.vars.get(register) {
                notes.push(kept.cast_note(&var.ty));
            }
        }
        for register in &context.silent_reads {
            notes.extend(context.silent_note(register));
        }
        for typed in context.text_typed.values() {
            match typed.note().filter(|_| header_done) {
                Some(note) => notes.push(note),
                None => reasons.push(typed.partial()),
            }
        }
        if !notes.is_empty() {
            summary["signature"]["application"] = json!(notes.join("; "));
        }
        if !reasons.is_empty() {
            summary["signature"]["header_partial"] = json!(reasons.join("; "));
            summary["partial"] = json!(true);
        }
        if let Some(reason) = &context.result_partial {
            summary["signature"]["result_partial"] = json!(reason);
            summary["partial"] = json!(true);
        }
        if source == store::IMPORTED {
            imported = true;
            summary["signature"]["header_rewritten"] = json!(header_done);
            if let Some(entry) = set.get(store::SIGNATURE, &annotations::address_key(entry)) {
                for key in ["from", "origin"] {
                    if !entry.value[key].is_null() {
                        summary["signature"][key] = entry.value[key].clone();
                    }
                }
            }
        }
    }
    imported |= context
        .used_types
        .values()
        .any(|source| source == store::IMPORTED);
    if !context.used_types.is_empty() {
        summary["types_used"] = json!(
            context
                .used_types
                .iter()
                .map(|(name, source)| json!({"name": name, "source": source}))
                .collect::<Vec<_>>()
        );
    }
    let sources: std::collections::BTreeSet<&str> = context
        .vars
        .values()
        .chain(context.slots.values())
        .map(|var| var.source.as_str())
        .collect();
    imported |= sources.contains(store::IMPORTED);
    if !sources.is_empty() {
        summary["variable_sources"] = json!(sources);
    }
    if imported {
        summary["imported_note"] = json!(IMPORTED_NOTE);
    }
    // Present only when an applied variable actually changed a line, so
    // replies for ordinary types are unchanged. A caller that stored a
    // variable type reads this to tell whether the type changed anything.
    if !context.used_variables.is_empty() {
        summary["variables_used"] = json!(
            context
                .used_variables
                .iter()
                .cloned()
                .collect::<Vec<String>>()
        );
    }
    // Present only when an applied variable or slot produced no edit, so
    // the caller can say why instead of "no access matched".
    if !context.variables_unresolved.is_empty() {
        summary["variables_unresolved"] = json!(
            context
                .variables_unresolved
                .iter()
                .map(|(variable, reason)| json!({"variable": variable, "reason": reason}))
                .collect::<Vec<_>>()
        );
    }
    // Present only when it happened: C reads two different things as one.
    if !context.shared_names.is_empty() {
        summary["names_shared"] = json!(
            context
                .shared_names
                .iter()
                .map(|(name, also)| json!({"name": name, "also": also}))
                .collect::<Vec<_>>()
        );
        summary["partial"] = json!(true);
    }
    if !context.used_globals.is_empty() {
        summary["globals_used"] = json!(
            context
                .used_globals
                .iter()
                .map(|address| format!("0x{address:x}"))
                .collect::<Vec<_>>()
        );
    }
    // A typed pointer's byte steps are printed in elements; any step this
    // layer could not rewrite is listed so the answer says so rather than
    // leaving wrong C silently.
    if context.steps_scaled > 0 || !context.steps_unresolved.is_empty() {
        let mut steps = json!({
            "scaled": context.steps_scaled,
            "note": "A step of a typed pointer prints in its elements because C scales it (out + 1 is the second element of a uint32_t *out); a step no whole element reaches is taken through (char*)out. A step that could not be rewritten is left as printed and listed here.",
        });
        if !context.steps_unresolved.is_empty() {
            steps["status"] = json!("partial");
            steps["unresolved"] = json!(
                context
                    .steps_unresolved
                    .iter()
                    .map(|(variable, reason)| json!({"variable": variable, "reason": reason}))
                    .collect::<Vec<_>>()
            );
        }
        summary["pointer_steps"] = steps;
    }
    // Uses of a struct pointer no member maps exactly: printed through a
    // cast to the stored pointer type, which C reads as before, and listed
    // so the answer says the type names only some of them.
    if !context.fields_kept.is_empty() {
        summary["fields_unresolved"] = json!({
            "status": "partial",
            "count": context.fields_kept.len(),
            "uses": [],
            "note": FIELDS_KEPT_NOTE,
        });
    }
    if let Some(body) = &void_body {
        summary["void_returns"] = json!({
            "count": body.count,
            "reads_kept": body.read_count,
            "reads": body.reads,
            "note": VOID_RETURNS_NOTE,
        });
    }
    if context.values_unknown_count > 0 {
        summary["values_unresolved"] = json!({
            "status": "partial",
            "count": context.values_unknown_count,
            "reason": VALUES_UNKNOWN,
            "uses": context.values_unknown,
        });
        summary["partial"] = json!(true);
    }
    if whole_function && !calls.short.is_empty() {
        let reads = called();
        let mut names = Vec::new();
        let mut count = 0;
        for call in &calls.short {
            if reads
                .and_then(|reads| {
                    let definition = reads.definition(call.address);
                    reads.of(definition.unwrap_or(call.address))
                })
                .is_some_and(|mask| call.unread(mask))
            {
                continue;
            }
            count += 1;
            let name = context
                .function_name(call.address)
                .unwrap_or_else(|| call.name.clone());
            if names.len() < MAX_LISTED && !names.contains(&name) {
                names.push(name);
            }
        }
        if count > 0 {
            summary["calls_short"] = json!({
                "count": count,
                "reason": CALLS_SHORT,
                "functions": names,
            });
            summary["partial"] = json!(true);
        }
    }
    if whole_function && !unordered.is_empty() {
        let mut names = Vec::new();
        for (address, shown) in &unordered {
            let name = context.function_name(*address);
            let name = name.unwrap_or_else(|| shown.clone());
            if names.len() < MAX_LISTED && !names.contains(&name) {
                names.push(name);
            }
        }
        summary["calls_unordered"] = json!({
            "count": unordered.len(),
            "reason": CALLS_UNORDERED,
            "functions": names,
        });
        summary["partial"] = json!(true);
    }
    // Present only when it happened, so replies for ordinary types are
    // unchanged.
    if context.member_lookups_cut > 0 {
        summary["member_lookups_unresolved"] = json!({
            "count": context.member_lookups_cut,
            "reason": format!(
                "a type's members overlap too much to search within {} members a lookup; \
                 those accesses are printed as offsets, which does not mean no member is there",
                layout::MAX_MEMBER_STEPS
            ),
        });
    }
    let ordered = header.is_some_and(|(index, _)| {
        let line = &lines[index];
        let mut params = line
            .tokens
            .iter()
            .filter(|token| token.kind == TokenKind::Param);
        summary["signature"]["header_partial"].is_null()
            && params.all(|token| {
                let var = token_text(&line.text, token).and_then(|name| context.vars.get(name));
                var.is_some_and(|var| !var.applied)
            })
    });
    let mut uses = context.fields_kept;
    uses.sort_by_key(|kept| (kept.line, kept.start));
    list_changes(&mut summary, lines, &edits, &uses);
    Some(Applied {
        edits,
        moved,
        uses,
        summary,
        ordered,
    })
}

/// What the code of a called function reads of its argument registers.
struct CalledCode<'a> {
    set: &'a AnnotationSet,
    convention: crate::ir::CallConvention,
    reads: crate::decompile::callee_reads::StoredReads,
}

impl<'a> CalledCode<'a> {
    fn new(
        set: &'a AnnotationSet,
        abi: &Abi,
        root: &std::path::Path,
        binary_id: &str,
    ) -> Option<Self> {
        use crate::ir::CallConvention::{Aapcs32, Aapcs64, MicrosoftX64, SysvAmd64};
        let convention = match abi.name {
            "sysv-x86_64" => SysvAmd64,
            "win64" => MicrosoftX64,
            "aapcs64" | "apple-arm64" | "win64-arm64" => Aapcs64,
            "aapcs32" => Aapcs32,
            _ => return None,
        };
        // Opens the binary when it is first asked.
        let reads = crate::decompile::callee_reads::StoredReads::new(
            root.to_path_buf(),
            binary_id.to_owned(),
        );
        Some(Self {
            set,
            convention,
            reads,
        })
    }

    /// A bit for each argument register of integers, or None where the code
    /// does not say it. The binary does not change, so it is asked once,
    /// unless it could not be opened.
    fn of(&self, address: u64) -> Option<u32> {
        let read = || self.reads.known_argument_reads(address, self.convention);
        let key = format!("types.reads/{address:x}");
        *self.set.try_memo(&key, read).ok()?
    }

    /// The function of the binary itself that a call of the PLT entry at
    /// `stub` calls by its symbol. Another file may define the symbol as well
    /// and be called instead: the declaration is the same.
    fn definition(&self, stub: u64) -> Option<u64> {
        let read = || self.reads.known_export_definition(stub);
        let key = format!("types.definition/{stub:x}");
        *self.set.try_memo(&key, read).ok()?
    }
}

/// The first typed-pointer step an applied summary lists as unresolved, as
/// `variable: reason`. Such a step is left in its byte form, which C scales
/// by the element size, so text showing the applied type is not exact.
pub fn unresolved_step_reason(summary: &Value) -> Option<String> {
    let row = summary["pointer_steps"]["unresolved"].as_array()?.first()?;
    Some(format!(
        "{}: {}",
        row["variable"].as_str().unwrap_or("?"),
        row["reason"].as_str().unwrap_or("unresolved")
    ))
}

/// Why an applied summary's text shows the applied types only in part,
/// other than a step left in bytes ([`unresolved_step_reason`]): uses of a
/// struct pointer kept through a cast to the stored pointer type, and a
/// header that shows a prototype whose parameter count differs from the
/// code's.
pub fn partial_reason(summary: &Value) -> Option<String> {
    let mut reasons = Vec::new();
    if let Some(reason) = fields_reason(summary) {
        reasons.push(reason);
    }
    if let Some(reason) = summary["values_unresolved"]["reason"].as_str() {
        reasons.push(format!(
            "{reason} (first: {})",
            summary["values_unresolved"]["uses"][0]["was"]
                .as_str()
                .unwrap_or("?")
        ));
    }
    for calls in ["calls_short", "calls_unordered"] {
        if let Some(reason) = summary[calls]["reason"].as_str() {
            reasons.push(format!(
                "{reason} (first: {})",
                summary[calls]["functions"][0].as_str().unwrap_or("?")
            ));
        }
    }
    if let Some(reason) = summary["signature"]["header_partial"].as_str() {
        reasons.push(if reason.starts_with(OTHER_COUNT) {
            format!("the header shows the prototype in part: {reason}")
        } else {
            reason.to_owned()
        });
    }
    if let Some(reason) = summary["signature"]["result_partial"].as_str() {
        reasons.push(reason.to_owned());
    }
    for shared in summary["names_shared"].as_array().into_iter().flatten() {
        reasons.push(format!(
            "`{}` names both a variable of this function and {} it uses",
            shared["name"].as_str().unwrap_or("?"),
            shared["also"].as_str().unwrap_or("something else"),
        ));
    }
    if summary["signature"]["header_rewritten"] == false
        && let Some(reason) = summary["signature"]["withheld"].as_str()
    {
        reasons.push(format!("the saved prototype was withheld because {reason}"));
    }
    (!reasons.is_empty()).then(|| reasons.join("; "))
}

fn fields_reason(summary: &Value) -> Option<String> {
    let kept = &summary["fields_unresolved"];
    let count = kept["count"].as_u64().filter(|count| *count > 0)?;
    // The other pages of the function say it too: its text is one.
    let first = match kept["uses"].get(0) {
        Some(first) => format!(
            "first: {}: {}",
            first["was"].as_str().unwrap_or("?"),
            first["reason"].as_str().unwrap_or("unresolved")
        ),
        None => "none of them in the lines of this answer".to_owned(),
    };
    Some(format!(
        "{count} use{} of a struct pointer {} no member of exactly that offset and width and {} printed through a cast to the stored pointer type ({first})",
        if count == 1 { "" } else { "s" },
        if count == 1 { "has" } else { "have" },
        if count == 1 { "is" } else { "are" },
    ))
}

/// The reply's `types` object with the substitutions of the lines an
/// answer keeps: a substitution on a line cut from the reply is not shown
/// and is not listed.
pub fn summary_kept(applied: &Applied, lines: &[SourceLine], kept: usize) -> Value {
    let mut summary = applied.summary.clone();
    let kept = kept.min(applied.edits.len());
    let uses = applied
        .uses
        .partition_point(|kept_use| (kept_use.line as usize) < kept);
    list_changes(
        &mut summary,
        lines,
        &applied.edits[..kept],
        &applied.uses[..uses],
    );
    summary
}

/// Put into a summary what it says of `lines` alone: the substitutions of
/// their `edits`, one list per line, and the `uses` they keep.
fn list_changes(
    summary: &mut Value,
    lines: &[SourceLine],
    edits: &[Vec<LineEdit>],
    uses: &[KeptUse],
) {
    let mut substitutions = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut count = 0usize;
    for edit in edits.iter().flatten() {
        count += 1;
        if substitutions.len() < MAX_LISTED && seen.insert((&edit.text, &edit.was)) {
            substitutions.push(json!({"shown": edit.text, "was": edit.was, "kind": edit.kind}));
        }
    }
    summary["substitution_count"] = json!(count);
    summary["substitutions"] = json!(substitutions);
    if let Some(fields) = summary.get_mut("fields_unresolved") {
        let rows = uses.iter().take(MAX_LISTED).filter_map(|kept| {
            let line = kept.line as usize;
            Some(kept.row(lines.get(line)?, edits.get(line)?))
        });
        fields["uses"] = rows.collect();
    }
}

/// The argument register of a parameter or the stack word 64-bit code gets it
/// in, `Some(None)` for another one on the stack; None for one that is no
/// integer or that follows one whose place is not known.
type Place = Option<Option<&'static str>>;

/// The words from the stack pointer at the entry on, as the pseudocode names
/// them. A function that takes more keeps the names of its code.
const STACK_PLACES: [&str; 33] = [
    "stack_0", "stack_4", "stack_8", "stack_c", "stack_10", "stack_14", "stack_18", "stack_1c",
    "stack_20", "stack_24", "stack_28", "stack_2c", "stack_30", "stack_34", "stack_38", "stack_3c",
    "stack_40", "stack_44", "stack_48", "stack_4c", "stack_50", "stack_54", "stack_58", "stack_5c",
    "stack_60", "stack_64", "stack_68", "stack_6c", "stack_70", "stack_74", "stack_78", "stack_7c",
    "stack_80",
];

/// Those of 32-bit x86 code, above the return address.
const STACK_WORDS: &[&str] = STACK_PLACES.split_at(1).1;

/// Where 32-bit x86 code has one parameter of its prototype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CodePlace {
    /// The register or the first stack word, as the pseudocode names it;
    /// empty when it is not known.
    first: &'static str,
    /// How many stack words it takes; 1 for a register.
    words: usize,
}

impl CodePlace {
    fn covers(&self, name: &str) -> bool {
        if self.words <= 1 {
            return !name.is_empty() && self.first == name;
        }
        let at = |name: &str| STACK_WORDS.iter().position(|word| *word == name);
        at(self.first)
            .zip(at(name))
            .is_some_and(|(first, at)| (first..first + self.words).contains(&at))
    }
}

/// What is known of the parameters 32-bit x86 code takes.
#[derive(Debug, Clone, Default)]
struct CodePlaces {
    /// One for each parameter of the prototype; empty when they are not known.
    places: Vec<CodePlace>,
    /// They follow from the registers the code takes, not from the declared
    /// convention ([`Context::code_places`]).
    optimized: bool,
    /// Why no register has the name of a parameter although the prototype is
    /// shown: as it is declared, with this reason.
    unsettled: Option<&'static str>,
}

/// Why a prototype cannot be matched: a result of a size that is not known.
const UNSETTLED: &str = "neither it nor the debug information says whether its first register holds the address of its result or its first parameter";

const OTHER_REGISTER: &str =
    "the debug information has a parameter in another register than its prototype leads to";

/// Whose prototype a function has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Declaration {
    /// The debug data of this file describes the function.
    DebugInfo,
    /// Somebody declared it.
    Declared,
    /// Another tool's, a debug file of another build, or one that may only
    /// have a name.
    #[default]
    Other,
}

/// Where the compiler keeps a parameter, `uint32_t local_14;` and
/// `local_14 = rdi;`. The lines are left out of the text.
#[derive(Debug, Clone)]
struct Home {
    register: String,
    /// The index of the line that declares the slot.
    declared: usize,
    /// The index of the line that copies the register there.
    copied: usize,
}

/// What an argument register holds at the entry of a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// The parameter of this index, or a part of it.
    Parameter(usize),
    /// The address of the parameter of this index, which is a class.
    Address(usize),
    /// It depends on what is not known.
    Unknown,
}

/// A core register of 32-bit ARM code with a word of a parameter `n` of eight
/// bytes, or with a `float`.
#[derive(Debug, Clone)]
struct Word {
    /// `(uint32_t)n`, `(uint32_t)(n >> 0x20)` or `zw_bits32(x)`.
    shown: String,
    /// In the lower word of a pair: how the text joins it with the other one,
    /// from behind its own name, and what both are, `(uint64_t)n`.
    whole: Option<(String, String)>,
}

/// What is known of how 32-bit ARM code gets its parameters.
#[derive(Debug, Clone, Default)]
struct ArmCode {
    /// Whether the file says that floating-point parameters have registers of
    /// their own ([`store::hard_float_of`]).
    file: Option<bool>,
    /// The same for this function; None where neither its text nor the file
    /// tells.
    hard: Option<bool>,
    /// Whether the unit is C, by its debug information: every class is passed
    /// by value. None for a prototype somebody declared, which is C as well,
    /// but can name a class of a C++ file ([`Context::by_value`]).
    c: Option<bool>,
    /// What each argument register holds; None where that is not known.
    held: Option<BTreeMap<String, Held>>,
    /// The core registers with a word of a number, and how the text says it.
    words: BTreeMap<String, Word>,
    /// Why some of the parameters are not named.
    reason: Option<String>,
}

/// How AAPCS32 passes a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArmValue {
    words: usize,
    /// It begins at an even register.
    even: bool,
    /// The words of each of its floating-point values, up to four equal ones
    /// and nothing else: those have registers of their own with hard float.
    float: Option<usize>,
}

/// Whether the text has the names of the ARM printer, `arm_r0`. Earlier
/// versions printed `r0`.
fn spells_native_arm(abi: &Abi, matched_apart: bool, lines: &[SourceLine]) -> bool {
    *abi == Abi::AAPCS32
        && !matched_apart
        && lines.iter().any(|line| {
            line.tokens.iter().any(|token| {
                matches!(token.kind, TokenKind::Param | TokenKind::Global)
                    && token_text(&line.text, token).is_some_and(|name| name.starts_with("arm_"))
            })
        })
}

/// How the reason of a header begins that has only some of the parameters.
const OTHER_COUNT: &str = "the applied prototype has ";

/// Why the header stays that of the code where nothing else says it.
const HEADER_KEPT: &str = "the applied prototype does not have the parameters the code uses, so the header keeps the code's";

/// Said once in the answer when [`CodePlaces::optimized`].
const OPTIMIZED_PLACES: &str = "inferred: the code takes ecx or edx as an argument, which its declared calling convention does not use; its parameters are matched as Microsoft's optimizer passes them, the first two of one word in ecx and edx and the others on the stack";

/// The prototype as the code receives it.
#[derive(Debug, Default)]
struct Received {
    signature: Signature,
    places: Vec<Place>,
    code: CodePlaces,
    /// The prototype has no parameter, and its result may have an address,
    /// which the signature then does not have.
    maybe_address: bool,
}

/// The core registers AAPCS32 passes arguments in.
fn arm_core() -> &'static [&'static str] {
    crate::decompile::calls::argument_registers(crate::ir::CallConvention::Aapcs32)
}

/// Whether AAPCS32 passes arguments in `name`, with hard or soft float.
fn arm_argument(name: &str) -> bool {
    let Some(name) = name.strip_prefix("arm_") else {
        return false;
    };
    let end = match name.as_bytes().first() {
        Some(b'r' | b'q') => 4,
        Some(b'd') => 8,
        Some(b's') => 16,
        _ => return false,
    };
    name[1..].parse().is_ok_and(|number: u8| number < end)
}

/// How many of `names`, the parameters of a header of 32-bit x86 code, are
/// arguments. Behind them stand the registers that the function reads beside
/// its arguments: `f(uint32_t stack_4, uint32_t ecx, uint32_t ebx)` has one.
fn x86_arguments(names: &[&str]) -> usize {
    let word = |name: &&str| name.starts_with("stack_");
    let words = names.iter().any(word);
    let mut numbered = names.iter().enumerate();
    let beside = numbered.position(|(index, name)| {
        let register = match *name {
            "ecx" => index == 0,
            // The code may not read the first one.
            "edx" => index == 1 && names[0] == "ecx" || index == 0 && words,
            _ => false,
        };
        // With a stack word behind it, or as the only ones there are.
        !(word(name) || register && (!words || names[index..].iter().any(word)))
    });
    beside.unwrap_or(names.len())
}

/// The register or stack word of 32-bit x86 code a debug file states for a
/// parameter at the entry: ebp + 8, behind a saved ebp, is the first word, as
/// is the canonical frame address. None for a place in the frame.
fn stated_place(location: &Value) -> Option<&'static str> {
    if let Some(register) = location["entry_register"].as_str() {
        return Some(match register {
            "eax" | "ax" | "al" => "eax",
            "ecx" | "cx" | "cl" => "ecx",
            "edx" | "dx" | "dl" => "edx",
            _ => "another register",
        });
    }
    let first = match location["base"].as_str()? {
        "ebp" => 8,
        "cfa" => 0,
        _ => return None,
    };
    let at = usize::try_from(location["offset"].as_i64()?.checked_sub(first)?).ok()?;
    let word = (at % 4 == 0).then(|| STACK_WORDS.get(at / 4)).flatten();
    Some(word.copied().unwrap_or("another word"))
}

/// Why the header of a Rust function shows its parameters by register.
const RUST_PLACES: &str = "Rust states no calling convention, so only the parameters whose register the debug information states, or every convention agrees on, have their names";

/// Why a Go function keeps the header of its code.
const GO_PLACES: &str = "Go passes parameters in its own way: the debug information does not state one register or stack word for each of this function, or the text uses another register";

/// The same for a function whose debug information does not fit the
/// convention.
const STATED_PLACES: &str = "the compiler does not pass this function what its prototype says, or not in its order; only the parameters whose register the debug information states have their names";

/// Why the names of a function are not given in the order of its prototype.
const REORDERED: &str = "the debug information lists its parameters in another order than its declaration and does not state the register of each";

/// Why a register has no name in a function that does not get every parameter
/// of its prototype.
const KNOWN_VALUES: &str = "the debug information says that the compiler does not pass every parameter of the prototype, and does not state what this is";

/// What the answer says of the copy of a function that gets fewer parameters.
fn left_out_note(names: &[String]) -> String {
    let names: Vec<_> = names
        .iter()
        .map(|name| crate::ident::display(name))
        .collect();
    format!(
        "the debug information says that the compiler does not pass {} to this copy of the function",
        names.join(", ")
    )
}

/// The parameter a caller passes for a result returned through memory: the
/// address it goes to. No declaration states it.
const RESULT_ADDRESS: &str = "__return_storage_ptr__";
/// Where AAPCS64 has it.
const RESULT_REGISTER: &str = crate::decompile::result_addresses::REGISTER;

/// Whether a qualified C++ name is that of a constructor (`Box::Box`,
/// `Box<ns::T>::Box`).
fn names_constructor(name: &str) -> bool {
    let mut depth = 0u32;
    let plain: String = name
        .chars()
        .filter(|&c| {
            depth += u32::from(c == '<');
            let outside = depth == 0;
            depth = depth.saturating_sub(u32::from(c == '>'));
            outside
        })
        .collect();
    let mut parts = plain.rsplit("::");
    let leaf = parts.next().unwrap_or_default();
    !leaf.is_empty() && parts.next() == Some(leaf)
}

fn number_type(bits: u32) -> &'static str {
    if bits == 32 { "float" } else { "double" }
}

/// Whether the name says that the compiler made the function from another
/// one, with parameters of its own.
fn changes_parameters(name: &str) -> bool {
    name.split(['.', '_'])
        .any(|part| matches!(part, "constprop" | "isra" | "part" | "cold" | "specialized"))
}

/// Whether the name is one GCC gives a copy that takes a part of what the
/// original takes: without a constant, or only the end of the body.
fn reduces_parameters(name: &str) -> bool {
    name.split(['.', '_'])
        .any(|part| matches!(part, "constprop" | "isra" | "part"))
}

/// Whether the text calls a function by the name of its declaration. Debug
/// information gives the copy of a function the name of the original, and only
/// a symbol, as `f.isra.0`, says that it is one.
fn own_symbol(value: &Value, name: &str) -> bool {
    ["name", "linkage_name"]
        .iter()
        .any(|key| value[key].as_str() == Some(name))
}

/// Whether a linkage name is one of rustc. Names of its newer scheme are
/// not decoded: the path is followed to its crate or to an implementation,
/// which `_RTC_CheckStackVars` and `_RC4_set_key` do not have.
fn names_rust(linkage: &str) -> bool {
    if let Some(name) = linkage.strip_prefix("_R") {
        let mut path = name.trim_start_matches(|c: char| c.is_ascii_digit());
        if !path.starts_with(['N', 'I']) {
            return false;
        }
        loop {
            path = match path.as_bytes() {
                [b'N', b'a'..=b'z' | b'C' | b'K' | b'S', ..] => &path[2..],
                [b'I', ..] => &path[1..],
                [b'M' | b'X' | b'Y', ..] => return true,
                [b'C', ..] => {
                    let name = path[1..]
                        .strip_prefix('s')
                        .and_then(|rest| rest.split_once('_'));
                    let name = name.map_or(&path[1..], |(_, name)| name);
                    return name.starts_with(|c: char| c.is_ascii_digit());
                }
                _ => return false,
            };
        }
    }
    linkage.starts_with("_ZN")
        && linkage.contains("17h")
        && crate::symbols::demangle(linkage).is_some_and(|(_, scheme)| scheme == "rust_legacy")
}

/// Struct, class, or union type (resolving through qualifiers and typedefs).
fn is_aggregate(ty: &Ty, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Named {
            kind: DefKind::Struct | DefKind::Union,
            ..
        } => true,
        Ty::Qualified { ty, .. } => is_aggregate(ty, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| is_aggregate(&target, resolver, depth + 1)),
        _ => false,
    }
}

/// 16-byte AltiVec / VMX vector type (as emitted for `DW_AT_GNU_vector`).
fn is_ppc_vector(ty: &Ty, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Base { name, size: 16, .. } => name.starts_with("__vector"),
        Ty::Qualified { ty, .. } => is_ppc_vector(ty, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| is_ppc_vector(&target, resolver, depth + 1)),
        _ => false,
    }
}

/// PS3 Cell PPU rule: a struct whose sole member is a `float` or `double`
/// passes in an FPR (while consuming one GPR save-area slot).
fn is_single_float_struct(ty: &Ty, abi: &Abi, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Qualified { ty, .. } => is_single_float_struct(ty, abi, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| is_single_float_struct(&target, abi, resolver, depth + 1)),
        Ty::Named {
            kind: DefKind::Struct,
            name,
        } => resolver.lookup(DefKind::Struct, name).is_some_and(|def| {
            def.fields.len() == 1
                && def.fields[0].bits.is_none()
                && float_class(&def.fields[0].ty, abi, resolver, depth + 1)
        }),
        _ => false,
    }
}

/// Floating-point scalar (including typedef'd/qualified float or double).
fn float_class(ty: &Ty, abi: &Abi, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Base { encoding, size, .. } => *encoding == Encoding::Float && *size <= 8,
        Ty::Qualified { ty, .. } => float_class(ty, abi, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| float_class(&target, abi, resolver, depth + 1)),
        _ => false,
    }
}

/// Integer, pointer or enum: passed in an integer argument register.
fn integer_class(ty: &Ty, abi: &Abi, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Base { encoding, size, .. } => {
            !matches!(encoding, Encoding::Float | Encoding::Other) && *size <= 8
        }
        Ty::Pointer { .. } => true,
        Ty::Qualified { ty, .. } => integer_class(ty, abi, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Enum,
            ..
        } => true,
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| integer_class(&target, abi, resolver, depth + 1)),
        _ => false,
    }
}

impl Context<'_> {
    /// The bytes of the struct-types layer's field `name` read through
    /// `ident` (`x0->field_0`): from the structure the text declares `ident`
    /// to point to when it defines that field there, else from the name
    /// when every definition gives it one width. None when neither tells.
    fn inferred_field_width(&self, ident: &str, name: &str) -> Option<u64> {
        let stored = self.declarations();
        let structure = stored.name(ident).and_then(|ty| self.pointee(ty));
        let declared = structure
            .as_ref()
            .and_then(|structure| stored.field(stored::tag(structure)?, name));
        self.size_of(declared.or_else(|| stored.any_field(name))?)
    }

    /// The parameter registers through which the stored text reads a field
    /// that does not fit the signature's pointee type, in the order of the
    /// text, each with the first reason. None for a parameter when every
    /// `param->field_<hex>` is a member of exactly that width at that byte
    /// offset in its type.
    fn signature_body_conflicts(
        &mut self,
        params: &[(String, Ty)],
        lines: &[SourceLine],
    ) -> Vec<(String, String)> {
        let used_types = self.used_types.clone();
        let cut = self.member_lookups_cut;
        let mut conflicts: Vec<(String, String)> = Vec::new();
        for line in lines {
            let tokens = in_order(line);
            for (index, token) in tokens.iter().enumerate() {
                if token.kind != TokenKind::Param {
                    continue;
                }
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                let Some(ident) = line.text.get(start..end) else {
                    continue;
                };
                let Some((_, ty)) = params.iter().find(|(register, _)| register == ident) else {
                    continue;
                };
                if conflicts.iter().any(|(register, _)| register == ident) {
                    continue;
                }
                let mut conflict = |reason| conflicts.push((ident.to_owned(), reason));
                let Some(arrow) = tokens.get(index + 1) else {
                    continue;
                };
                let arrow_start = arrow.start as usize;
                let arrow_end = arrow_start + usize::from(arrow.len);
                if arrow.kind != TokenKind::Operator
                    || arrow_start != end
                    || line.text.get(end..arrow_end) != Some("->")
                {
                    continue;
                }
                let Some(field) = tokens.get(index + 2) else {
                    conflict(format!(
                        "the text reads a field through {ident}, which the prototype does not prove"
                    ));
                    continue;
                };
                if field.kind != TokenKind::Field || field.start as usize != arrow_end {
                    conflict(format!(
                        "the text reads a field through {ident}, which the prototype does not prove"
                    ));
                    continue;
                }
                let field_start = field.start as usize;
                let field_end = field_start + usize::from(field.len);
                let Some(field_name) = line.text.get(field_start..field_end) else {
                    continue;
                };
                let Some(offset) = field_name
                    .strip_prefix("field_")
                    .and_then(|hex| i64::from_str_radix(hex, 16).ok())
                else {
                    conflict(format!(
                        "the text names the field {field_name} through {ident}, and its layout is not known here"
                    ));
                    continue;
                };
                let Some(size) = self.inferred_field_width(ident, field_name) else {
                    conflict(format!(
                        "the text reads {field_name} through {ident}, and its width is not known here"
                    ));
                    continue;
                };
                let pointee = match self.strip(ty) {
                    Ty::Pointer { to, .. } => *to,
                    _ => {
                        conflict(format!(
                            "the text reads a field through {ident}, which the prototype does not make a pointer"
                        ));
                        continue;
                    }
                };
                if self.field_member("p", &pointee, offset, size).is_none() {
                    conflict(format!(
                        "the text reads {field_name} at byte 0x{offset:x} through {ident}, which the prototype's type does not have there"
                    ));
                }
            }
        }
        // The text says which types it uses.
        self.used_types = used_types;
        self.member_lookups_cut = cut;
        conflicts
    }

    /// The parameters that the text reads in a way their type does not have,
    /// by the register they are in, or why one of them may be in another
    /// place. `rows` are those of the stored prototype; `trusted` says that
    /// they are of this very file.
    fn read_otherwise(
        &mut self,
        params: &[(String, Ty)],
        places: &[Place],
        lines: &[SourceLine],
        rows: &[Value],
        trusted: bool,
    ) -> Result<BTreeMap<String, TextTyped>, String> {
        let typed = self.named(params, places);
        let mut found = BTreeMap::new();
        for (register, reason) in self.signature_body_conflicts(&typed, lines) {
            let at = params.iter().zip(places).find_map(|((name, ty), place)| {
                let place = (*place)??;
                (self.spelled(place)? == register).then_some((name, ty, place))
            });
            let Some((name, ty, place)) = at else {
                return Err(reason);
            };
            let stated = trusted
                && rows.iter().any(|row| {
                    row["name"].as_str() == Some(name.as_str())
                        && self.entry_register(&row["location"]) == Some(place)
                });
            if !self.only_type_in_doubt(ty, stated) {
                return Err(reason);
            }
            let open = stated && !name.is_empty() && self.says_nothing(ty);
            let cast = if stated && !name.is_empty() {
                self.cast_for_fields(&register, ty, lines)
            } else {
                None
            };
            let name = if name.is_empty() { &register } else { name };
            let kept = TextTyped {
                name: crate::ident::display(name).into_owned(),
                reason,
                unread: false,
                open: open.then(|| c::render(&safe_ty(ty), "")),
                undescribed: None,
                cast,
            };
            found.insert(register, kept);
        }
        Ok(found)
    }

    /// The type the text gives a parameter of the declared type `ty`, if a
    /// cast to it at the fields that `ty` does not have leaves nothing open:
    /// the text uses other fields that `ty` has, and does no more with the
    /// pointer itself than hand it on or compare it.
    fn cast_for_fields(&mut self, register: &str, ty: &Ty, lines: &[SourceLine]) -> Option<String> {
        let pointee = self.aggregate_pointer(ty)?;
        self.size_of(&pointee)?;
        let read = StoredText(self).name(register)?;
        stored::tag(&self.pointee(&read)?)?;
        let used_types = self.used_types.clone();
        let cut = self.member_lookups_cut;
        let mut fits = Some(false);
        'text: for line in lines {
            if self.is_header(line) {
                continue;
            }
            let tokens = in_order(line);
            for (index, token) in tokens.iter().enumerate() {
                if token.kind != TokenKind::Param || token_text(&line.text, token) != Some(register)
                {
                    continue;
                }
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                if !line.text[end..].starts_with("->") {
                    if !handed_on_or_compared(&line.text, start, end) {
                        fits = None;
                        break 'text;
                    }
                    continue;
                }
                let name = tokens
                    .get(index + 2)
                    .filter(|field| {
                        field.kind == TokenKind::Field && field.start as usize == end + 2
                    })
                    .and_then(|field| token_text(&line.text, field));
                let offset = name
                    .and_then(|name| name.strip_prefix("field_"))
                    .and_then(|hex| i64::from_str_radix(hex, 16).ok());
                let size = name.and_then(|name| self.inferred_field_width(register, name));
                let (Some(offset), Some(size)) = (offset, size) else {
                    fits = None;
                    break 'text;
                };
                if self.field_member("p", &pointee, offset, size).is_some() {
                    fits = Some(true);
                }
            }
        }
        self.used_types = used_types;
        self.member_lookups_cut = cut;
        fits?.then(|| c::render(&read, ""))
    }

    /// Whether `ty` is a pointer that is declared without a word about what it
    /// points to: `void *`, or one to a structure that is only declared. Not
    /// one whose definition is missing here.
    fn says_nothing(&self, ty: &Ty) -> bool {
        let Ty::Pointer { to, .. } = self.strip(ty) else {
            return false;
        };
        match self.strip(&to) {
            Ty::Void => true,
            Ty::Named { kind, name } => self
                .resolvers
                .lookup(kind, &name)
                .is_some_and(|def| def.declaration_only),
            _ => false,
        }
    }

    /// The pointers among the parameters whose types say nothing about what
    /// they point to, by the register or stack word of the text, with the
    /// class such a type names and nothing describes. Only where the place of
    /// the parameter is certain: `rows`, those of the debug file, state it,
    /// the convention of 64-bit Windows has it by position, or the words of
    /// 32-bit x86 code leave one way.
    fn silent_pointers(
        &self,
        received: &Received,
        rows: &[Value],
        public: bool,
    ) -> BTreeMap<String, Option<String>> {
        let matched = !received.code.places.is_empty() || public && self.abi.name == "win64";
        let mut found = BTreeMap::new();
        for ((name, ty), place) in received.signature.params.iter().zip(&received.places) {
            let Some(place) = place.flatten() else {
                continue;
            };
            let Ty::Pointer { to, .. } = self.strip(ty) else {
                continue;
            };
            let class = match self.strip(&to) {
                Ty::Void => None,
                Ty::Named { kind, name } => match self.resolvers.lookup(kind, &name) {
                    // One whose definition is only missing here is another
                    // matter.
                    None if !public => continue,
                    Some(def) if !def.declaration_only => continue,
                    _ => Some(c::render(&safe_ty(&self.strip(&to)), "")),
                },
                _ => continue,
            };
            let stated = |row: &Value| {
                row["name"].as_str() == Some(name.as_str())
                    && self.entry_register(&row["location"]) == Some(place)
            };
            if (matched || !name.is_empty() && rows.iter().any(stated))
                && let Some(register) = self.spelled(place)
            {
                found.insert(register.to_owned(), class);
            }
        }
        found
    }

    /// Whether the uses of the parameter `ident`, one of
    /// [`Context::silent_pointers`], leave nothing open but the type of its
    /// target: `kept`, those printed through a cast, read or store a value at
    /// a known place, and in all others it is compared, or handed on to a
    /// function that is not declared with another type.
    fn only_target_unknown(
        &self,
        ident: &str,
        kept: &[KeptUse],
        lines: &[SourceLine],
        sorted: &[Vec<&crate::decompile::tokens::Token>],
        occurrences: &[(usize, usize)],
    ) -> bool {
        let Some(var) = self.vars.get(ident).filter(|var| !var.applied) else {
            return false;
        };
        let reads = |one: &KeptUse| matches!(one.reason, KeptReason::NoStructure);
        if kept.is_empty() || !self.silent.contains_key(ident) || !kept.iter().all(reads) {
            return false;
        }
        occurrences.iter().all(|&(index, token)| {
            let line = &lines[index];
            let start = sorted[index][token].start as usize;
            let cast = |one: &KeptUse| one.line as usize == index && one.at as usize == start;
            self.is_header(line)
                || kept.iter().any(cast)
                || handed_on_or_compared(&line.text, start, start + ident.len())
                    && !self.handed_to_another_type(line, start, &var.ty)
        })
    }

    /// Whether the pointer at `start`, of the type `ty`, is an argument of a
    /// function whose declaration has another type there, or none that is
    /// certain. A function that takes a `void *` takes every pointer.
    fn handed_to_another_type(&self, line: &SourceLine, start: usize, ty: &Ty) -> bool {
        let Some((open, index)) = argument_of(&line.text, start) else {
            return false;
        };
        let called = line.tokens.iter().find(|token| {
            token.kind == TokenKind::Function
                && token.start as usize + usize::from(token.len) == open
        });
        let Some(EntityRef::Address { address }) = called.and_then(|token| token.entity) else {
            return false;
        };
        let key = annotations::address_key(address);
        let Some(entry) = self.set.get(store::SIGNATURE, &key) else {
            return false;
        };
        let value = store::unpack(&entry.value);
        if value["name_only"] == true {
            return false;
        }
        let taken = if self.abi.pointer_size == 8 {
            StoredText(self).argument(&line.text[..open], index)
        } else {
            let declared = store::signature_from_json(&value).ok();
            let received =
                declared.and_then(|declared| self.receive(&value, &declared, &[], None).ok());
            received.and_then(|received| Some(received.signature.params.get(index)?.1.clone()))
        };
        let target = |ty: &Ty| match self.strip(ty) {
            Ty::Pointer { to, .. } => Some(self.strip(&to)),
            _ => None,
        };
        let taken = taken.as_ref().and_then(target);
        taken != Some(Ty::Void) && taken != target(ty)
    }

    /// What the answer says of a parameter whose declared type says nothing
    /// about its target, once for all reads through it.
    fn silent_note(&self, register: &str) -> Option<String> {
        let name = self.display(register);
        let declared = c::render(&safe_ty(&self.vars.get(register)?.ty), "");
        let why = match self.silent.get(register)? {
            Some(class) => format!("; the debug information does not describe `{class}`"),
            None => ", which does not say what it points to".to_owned(),
        };
        Some(format!(
            "inferred: {name} is declared `{declared}`{why}, so each read or write through it has a cast to the pointer type the code gives it"
        ))
    }

    /// A decorated name has the names of the types and no definition: such a
    /// pointer says nothing about what it points to. The convention of 64-bit
    /// Windows gives each parameter the register of its position.
    fn open_undefined(
        &self,
        kept: &mut BTreeMap<String, TextTyped>,
        params: &[(String, Ty)],
        places: &[Place],
    ) {
        for ((_, ty), place) in params.iter().zip(places) {
            let Some(kept) = place
                .flatten()
                .and_then(|register| self.spelled(register))
                .and_then(|register| kept.get_mut(register))
            else {
                continue;
            };
            let Ty::Pointer { to, .. } = self.strip(ty) else {
                continue;
            };
            if let Ty::Named { kind, name } = self.strip(&to)
                && self.resolvers.lookup(kind, &name).is_none()
            {
                kept.open = Some(c::render(&safe_ty(ty), ""));
                kept.undescribed = Some(c::render(&safe_ty(&self.strip(&to)), ""));
            }
        }
    }

    /// Whether a parameter that the text reads in a way `ty` does not have is
    /// still that parameter, and only its type is in doubt. The debug
    /// information of this very file has to state that the parameter is in
    /// its register at the entry (`stated`), or the type says nothing about
    /// what it points to. Where the register was only counted, such a read
    /// may as well mean that it holds another parameter. A type that is no
    /// pointer is not what the text reads.
    fn only_type_in_doubt(&self, ty: &Ty, stated: bool) -> bool {
        let Ty::Pointer { to, .. } = self.strip(ty) else {
            return false;
        };
        stated
            || match self.strip(&to) {
                Ty::Void | Ty::Unknown { .. } => true,
                Ty::Named { kind, name } => self
                    .resolvers
                    .lookup(kind, &name)
                    .is_none_or(|def| def.declaration_only),
                _ => false,
            }
    }

    /// Where the convention has each parameter.
    fn registers_of(&self, signature: &Signature) -> Vec<Place> {
        let params = &signature.params;
        let registers = store::argument_registers(&self.abi);
        if self.abi == Abi::AAPCS32 {
            let held = self.arm_registers(signature, self.arm.hard);
            let core = arm_core();
            let open = held.values().any(|holds| *holds == Held::Unknown);
            return (0..params.len())
                .map(|index| {
                    let holds =
                        |slot: &usize| held.get(core[*slot]) == Some(&Held::Parameter(index));
                    let mut slots = (0..core.len()).filter(holds);
                    let word = self.arm_word(&params[index].1);
                    match (slots.next(), slots.next()) {
                        (Some(slot), None) if word => Some(Some(registers[slot])),
                        (None, _) if word && !open => Some(None),
                        _ => None,
                    }
                })
                .collect();
        }
        let positional = self.abi.name == "win64";
        let words = self.stack_words(signature);
        let mut next = 0;
        let mut known = true;
        params
            .iter()
            .enumerate()
            .map(|(index, (_, ty))| {
                if known && integer_class(ty, &self.abi, &self.resolvers, 0) {
                    let slot = if positional { index } else { next };
                    next += 1;
                    return Some(registers.get(slot).copied().or(words[index]));
                }
                // Behind a struct passed by value the positions are unknown.
                let floating = matches!(
                    self.strip(ty),
                    Ty::Base {
                        encoding: Encoding::Float,
                        ..
                    }
                );
                known &= positional || floating;
                None
            })
            .collect()
    }

    /// The offset of the first parameter on the stack from the stack pointer
    /// at the entry of 64-bit code, without the room Windows leaves for the
    /// registers.
    fn first_on_stack(&self) -> Option<usize> {
        match self.abi.name {
            "sysv-x86_64" | "win64" => Some(8),
            "aapcs64" => Some(0),
            _ => None,
        }
    }

    /// The word of each integer or pointer 64-bit code gets on the stack, as
    /// the text names it. None for the others, and for all behind one whose
    /// type does not say how it is passed.
    fn stack_words(&self, signature: &Signature) -> Vec<Option<&'static str>> {
        let mut words = vec![None; signature.params.len()];
        let Some(first) = self.first_on_stack() else {
            return words;
        };
        let registers = store::argument_registers(&self.abi).len();
        let integer = |ty: &Ty| integer_class(ty, &self.abi, &self.resolvers, 0);
        let word = |place: usize| STACK_PLACES.get((first + 8 * place) / 4).copied();
        if self.abi.name == "win64" {
            // Each has one place, whatever it is.
            for (index, (_, ty)) in signature.params.iter().enumerate().skip(registers) {
                words[index] = word(index).filter(|_| integer(ty));
            }
            return words;
        }
        const VECTORS: usize = 8;
        let (mut integers, mut floats, mut place) = (0, 0, 0);
        for (index, (_, ty)) in signature.params.iter().enumerate() {
            let float = matches!(
                self.strip(ty),
                Ty::Base {
                    encoding: Encoding::Float,
                    size: ..=8,
                    ..
                }
            );
            let (used, of) = match integer(ty) {
                true => (&mut integers, registers),
                false if float => (&mut floats, VECTORS),
                false => break,
            };
            if *used < of {
                *used += 1;
                continue;
            }
            words[index] = word(place).filter(|_| !float);
            place += 1;
        }
        words
    }

    /// The register `saved` of a stored prototype as the text spells it.
    fn spelled(&self, saved: &'static str) -> Option<&'static str> {
        let registers = store::argument_registers(&self.abi);
        match registers.iter().position(|name| *name == saved) {
            Some(slot) => self.registers.get(slot).copied(),
            None => Some(saved),
        }
    }

    /// The parameters with a register, by the name the text has for it.
    fn named(&self, params: &[(String, Ty)], places: &[Place]) -> Vec<(String, Ty)> {
        let params = params.iter().zip(places);
        params
            .filter_map(|((_, ty), place)| Some((self.spelled((*place)??)?.to_owned(), ty.clone())))
            .collect()
    }

    /// Where the address of the result can stand among the parameters; None
    /// for a result that comes back in registers. `member` says whether the
    /// function has `this`, None that a parameter of this name may be it;
    /// `cpp` that the size of a class alone does not decide, `itanium` that
    /// the names are not MSVC's.
    #[inline(never)]
    fn result_places(
        &self,
        declared: &Signature,
        member: Option<bool>,
        cpp: bool,
        itanium: bool,
    ) -> Vec<Option<usize>> {
        let ret = self.strip(&declared.ret());
        if self.abi == Abi::AAPCS32 {
            return self.arm_result_places(declared, &ret);
        }
        let windows = self.abi.name.starts_with("win");
        let system_v = self.abi.name == "sysv-x86_64";
        let size = self.size_of(&ret);
        let class = self.aggregate(&ret);
        let passed = class.as_ref().and_then(|class| class.passed);
        let undecided = match &ret {
            _ if passed == Some(Passed::Vector) => true,
            Ty::Named {
                kind: DefKind::Struct,
                ..
            } => false,
            // The vector types of the Microsoft headers are unions.
            Ty::Named {
                kind: DefKind::Union,
                name,
            } => windows && name.starts_with("__m"),
            Ty::Unknown { .. } if windows => true,
            // A vector, or a type without a description.
            Ty::Array { .. } | Ty::Unknown { .. } if system_v => !matches!(size, Some(0..=16)),
            _ => return vec![None],
        };
        // The Microsoft C++ convention returns every class of a member
        // function that is not static through memory, whatever its size, and
        // passes `this` before the address; the others after it.
        let member_class = windows && !itanium && member == Some(true);
        let by_address = member_class
            || passed == Some(Passed::Reference)
            || system_v
                && matches!(size, Some(..=16))
                && class.as_ref().is_some_and(|class| self.in_memory(class));
        // C, and imports before 0.2.5, do not say how a class is passed.
        let open = passed == Some(Passed::Unknown) || cpp && class.is_some() && passed.is_none();
        let (direct, memory) = match (self.abi.name, size) {
            // The address is in x8, before every argument.
            ("aapcs64" | "apple-arm64", _) => (true, false),
            _ if undecided => (true, true),
            _ if by_address => (false, true),
            ("win64-arm64", _)
            | ("win64" | "win32-x86", Some(1 | 2 | 4 | 8))
            | ("sysv-x86_64", Some(0..=16)) => (true, open),
            ("win64" | "win32-x86" | "sysv-x86_64", None) => (true, true),
            _ => (false, true),
        };
        let mut places = Vec::new();
        if direct {
            places.push(None);
        }
        if memory {
            match member {
                _ if itanium => places.push(Some(0)),
                Some(member) => places.push(Some(usize::from(member))),
                None => places.extend([Some(0), Some(1)]),
            }
        }
        places
    }

    /// What the code says about the address of a class result where the type
    /// leaves it open (Win64): that the first register has it, when every
    /// return hands that register back as it came and the code reads the one
    /// behind the declared parameters, which no caller sets otherwise; that
    /// there is none, when a return hands back a constant or what it loads
    /// from memory outside the frame. None when it says neither.
    #[inline(never)]
    fn result_in_code(&self, lines: &[SourceLine], declared: &Signature) -> Option<bool> {
        if self.abi.name != "win64" || declared.variadic {
            return None;
        }
        let (at, names) = self.own_parameters(lines, false)?;
        let registers = store::argument_registers(&self.abi);
        let (first, count) = (*registers.first()?, declared.params.len());
        let behind = [
            registers.get(count).map_or_else(
                || format!("stack_{:x}", 0x28 + 8 * (count - registers.len())),
                |name| (*name).to_owned(),
            ),
            format!("xmm{count}"),
        ];
        let is_behind = |name: &str| behind.iter().any(|behind| behind == name);
        let mut read = false;
        let mut returns = Vec::new();
        // The exception routines behind the body return for themselves.
        for line in lines[at + 1..].iter().take_while(|line| line.text != "}") {
            for token in &line.tokens {
                let (Some(name), start) = (token_text(&line.text, token), token.start as usize)
                else {
                    continue;
                };
                let behind = &line.text[start + usize::from(token.len)..];
                match token.kind {
                    // A guessed argument may be what the caller left there.
                    TokenKind::Param if is_behind(name) => {
                        read |= names.contains(&name) && !line.text.contains("inferred */");
                    }
                    TokenKind::Param if name == first => {
                        let next = behind.trim_start();
                        // `*rcx = 0;` and `*(T*)rcx = 0;` write what it
                        // points to.
                        let through =
                            line.text[..start].ends_with('*') || line.text[..start].ends_with("*)");
                        let written = next.starts_with("++")
                            || next.starts_with("--")
                            || !through && next.starts_with('=') && !next.starts_with("==")
                            || !through
                                && next.split_once('=').is_some_and(|(operator, _)| {
                                    matches!(
                                        operator,
                                        "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>"
                                    )
                                });
                        if written || line.text[..start].ends_with(['&', '+', '-']) {
                            return None;
                        }
                    }
                    TokenKind::Keyword if name == "return" => {
                        returns.push(behind.split(';').next().unwrap_or_default().trim());
                    }
                    _ => {}
                }
            }
        }
        if returns.iter().any(|value| is_no_address(value)) {
            return Some(false);
        }
        let handed_back = |value: &&str| {
            let cast = value
                .strip_prefix('(')
                .and_then(|rest| rest.split_once(')'));
            cast.map_or(*value, |(_, rest)| rest) == first
        };
        (read && !returns.is_empty() && returns.iter().all(handed_back)).then_some(true)
    }

    /// Whether System V has the class in memory, however small it is: a
    /// member is not at a multiple of its alignment, or a `long double`
    /// shares its place with something else.
    fn in_memory(&self, class: &TypeDef) -> bool {
        let mut pending = vec![(class.clone(), 0)];
        let mut left = 256;
        let (mut x87, mut others) = (false, false);
        while let Some((class, base)) = pending.pop() {
            for field in class.fields.iter().filter(|field| field.bits.is_none()) {
                if left == 0 {
                    return false;
                }
                left -= 1;
                let at = field.offset.saturating_add(base);
                if let Some(inner) = self.aggregate(&field.ty) {
                    pending.push((inner, at));
                    continue;
                }
                let long =
                    matches!(self.strip(&field.ty), Ty::Base { name, .. } if name == "long double");
                x87 |= long;
                others |= !long;
                if let Some((_, align)) = layout::size_align(&field.ty, &self.abi, &self.resolvers)
                    && align > 0
                    && at % u64::from(align) != 0
                {
                    return true;
                }
            }
        }
        x87 && others
    }

    /// Whether the debug file of an entry was read by this version.
    fn read_by_this_version(&self, value: &Value) -> bool {
        value["debug_file"].as_str().is_some_and(|file| {
            let mut files = self.set.prefixed(store::DEBUG_FILE, file);
            files.any(|(_, entry)| entry.value["reader"] == super::debug::READER)
        })
    }

    /// Whether a PDB states the entry. A Windows file built with MinGW has
    /// DWARF.
    fn from_pdb(&self, value: &Value) -> bool {
        let dwarf = |file| {
            let mut files = self.set.prefixed(store::DEBUG_FILE, file);
            files.any(|(_, entry)| entry.value["format"] == "dwarf")
        };
        self.abi.name.starts_with("win")
            && value["source"] == store::DEBUG_INFO
            && !value["debug_file"].as_str().is_some_and(dwarf)
    }

    /// The registers of a Rust function's parameters. Its convention is
    /// written down nowhere and changes with the compiler: a pair takes two
    /// registers, a result of up to 16 bytes comes back in registers or in
    /// memory, and the optimizer passes fields for a reference. So a register
    /// is the one the debug information states. Only where every parameter
    /// is kept in the frame, as in code that is not optimized, are they
    /// counted, up to the first one that conventions differ on. With them
    /// whether the registers are those of the prototype in its order.
    #[inline(never)]
    fn rust_places(
        &self,
        params: &[Value],
        declared: &Signature,
        name: &str,
    ) -> (Vec<Place>, bool) {
        let in_frame = params.iter().all(|row| row["location"]["offset"].is_i64());
        // The object of a closure is in no record.
        let closure = name.contains("{closure");
        let returned = self
            .aggregate(&declared.ret())
            .and_then(|class| class.passed);
        let result = declared
            .ret
            .as_ref()
            .map_or(Some(0), |ret| self.size_of(ret));
        let first = match result {
            _ if !in_frame || closure || self.abi.pointer_size != 8 => None,
            Some(0..=8) => Some(0),
            // AArch64 has the address of the result in x8.
            _ if !matches!(self.abi.name, "win64" | "sysv-x86_64") => Some(0),
            Some(9..=16) if returned == Some(Passed::Value) => Some(0),
            Some(17..) => Some(1),
            _ => None,
        };
        if declared.params.is_empty() {
            return (Vec::new(), matches!(result, Some(0..=8)));
        }
        self.stated_places(params, declared, first)
    }

    /// Where a Go function has its parameters: each in the one register or
    /// word of the stack the debug information states. Its convention is none
    /// of C and has changed with its versions, a string or a slice takes
    /// several registers, and a wrapper the compiler writes gets a receiver
    /// its record does not list. So one that is not stated, or a register the
    /// text uses beside the stated ones, says that the prototype cannot be
    /// matched.
    #[inline(never)]
    fn go_places(
        &self,
        params: &[Value],
        declared: &Signature,
        lines: &[SourceLine],
    ) -> Result<Vec<Place>, &'static str> {
        let registers = match self.abi.name {
            "sysv-x86_64" | "win64" => abi::GO_INTERNAL_AMD64.int_args,
            _ => abi::GO_INTERNAL_ARM64.int_args,
        };
        let mut places = Vec::with_capacity(declared.params.len());
        let mut stated = Vec::new();
        for (index, (_, ty)) in declared.params.iter().enumerate() {
            let at = params
                .get(index)
                .map_or(&Value::Null, |row| &row["location"]);
            let integer = integer_class(ty, &self.abi, &self.resolvers, 0);
            let stated_in = at["entry_register"].as_str();
            let register = stated_in.or_else(|| at["register"].as_str());
            let of = |names: &'static [&'static str]| {
                names.iter().copied().find(|name| Some(*name) == register)
            };
            let word = at["offset"]
                .as_u64()
                .filter(|_| at["base"] == "cfa")
                .and_then(|offset| usize::try_from(offset).ok())
                .zip(self.first_on_stack())
                .and_then(|(offset, first)| {
                    let at = offset.checked_add(first)?;
                    STACK_PLACES.get(at / 4).filter(|_| at % 4 == 0).copied()
                });
            let place = match (of(registers), register.and_then(number_register), word) {
                (Some(register), _, _) if integer => Some(Some(register)),
                // [`Context::number_places`] names it.
                (_, Some(number), _) if self.number_size(ty).is_some() => {
                    stated.push(number);
                    None
                }
                (_, _, Some(word)) => Some(Some(word).filter(|_| integer)),
                _ => return Err(GO_PLACES),
            };
            stated.extend(place.flatten());
            places.push(place);
        }
        let passes = |name: &&str| registers.contains(name) || number_register(name).is_some();
        let body = lines.iter().filter(|line| !self.is_header(line));
        let mut tokens = body.flat_map(|line| line.tokens.iter().map(move |token| (line, token)));
        let other = tokens.any(|(line, token)| {
            (token.kind == TokenKind::Param
                || token.kind == TokenKind::Global && token.entity.is_none())
                && token_text(&line.text, token)
                    .is_some_and(|name| passes(&name) && !stated.contains(&name))
        });
        if other { Err(GO_PLACES) } else { Ok(places) }
    }

    /// The register the debug information states for each parameter. From
    /// the register `next` on they are counted as well, up to the first one
    /// that may take none or two. With them whether the registers are those
    /// of the prototype in its order.
    #[inline(never)]
    fn stated_places(
        &self,
        params: &[Value],
        declared: &Signature,
        mut next: Option<usize>,
    ) -> (Vec<Place>, bool) {
        let registers = store::argument_registers(&self.abi);
        let windows = self.abi.name == "win64";
        let mut in_order = true;
        let mut places = Vec::with_capacity(declared.params.len());
        for (index, (_, ty)) in declared.params.iter().enumerate() {
            let integer = integer_class(ty, &self.abi, &self.resolvers, 0);
            let stated = params
                .get(index)
                .and_then(|row| self.argument_register(&row["location"]));
            let place = match stated {
                Some(register) => Some(Some(register)),
                None => next.map(|slot| registers.get(slot).copied()),
            };
            in_order &= place == Some(registers.get(index).copied());
            places.push(place.filter(|_| integer));
            let float = matches!(
                self.strip(ty),
                Ty::Base {
                    encoding: Encoding::Float,
                    ..
                }
            );
            if float && !windows {
                continue;
            }
            next = next
                .filter(|_| integer || (windows && matches!(self.size_of(ty), Some(1..=8 | 17..))));
            next = next.map(|slot| slot + 1);
        }
        (places, in_order)
    }

    /// The size of a parameter 32-bit x86 code gets as a value, and whether it
    /// can be in a register. None where that is not known: a vector, or a
    /// C++ class that may be passed by its address.
    fn passed_as(&self, ty: &Ty) -> Option<(usize, bool)> {
        let stripped = self.strip(ty);
        let size = match &stripped {
            Ty::Pointer { size, .. } | Ty::Base { size, .. } => u64::from(*size),
            // MSVC decorates every enumeration alike, and no other size than
            // that of an int is usual.
            Ty::Named {
                kind: DefKind::Enum,
                ..
            } => self.size_of(ty).unwrap_or(4),
            Ty::Named {
                kind: DefKind::Union,
                name,
            } if name.starts_with("__m") => return None,
            Ty::Named { .. } => {
                let passed = self.aggregate(ty)?.passed;
                if self.abi != Abi::WIN32_X86 && passed.is_some_and(|how| how != Passed::Value) {
                    return None;
                }
                self.size_of(ty)?
            }
            _ => return None,
        };
        let float = matches!(
            stripped,
            Ty::Base {
                encoding: Encoding::Float,
                ..
            }
        );
        let limit = match stripped {
            Ty::Named { .. } => 4 * STACK_WORDS.len() as u64,
            Ty::Base { .. } if float => 12,
            _ => 8,
        };
        let integer = integer_class(ty, &self.abi, &self.resolvers, 0);
        (1..=limit)
            .contains(&size)
            .then_some((usize::try_from(size).ok()?, integer))
    }

    /// The ways 32-bit x86 code can have the parameters of `signature` when
    /// its own header has the names `code` for what it takes:
    ///
    /// - as declared: `this` in ecx, for `__fastcall` the first two of one
    ///   word in ecx and edx, the others on the stack from the first word on;
    /// - as Microsoft's optimizer passes them where it sees every caller,
    ///   whatever is declared: like `__fastcall`. In the 32-bit python313.dll
    ///   3.13.1 the PDB states a place for 3,722 functions: 455 are passed
    ///   the first way, 3,263 this way, 4 fit both and none fits neither;
    /// - on System V where the debug file states the place of everything the
    ///   code takes (GCC passes a static function's parameters in registers).
    ///
    /// A way holds each of the names. A callee that removes its arguments
    /// has the last word among them, by the count of its return. On System V
    /// only the last word, or a stated place, shows that GCC has not taken
    /// some of the parameters to registers. None where a way cannot be told,
    /// so that nothing rules it out.
    /// `address` is the index of the address of the result, `from` the row
    /// of each parameter in `rows`, those of the debug file.
    #[inline(never)]
    fn code_places(
        &self,
        signature: &Signature,
        address: Option<usize>,
        from: &[Option<usize>],
        rows: &[Value],
        code: &[&str],
    ) -> Option<Vec<CodePlaces>> {
        const BOTH: &[&str] = &["ecx", "edx"];
        let windows = self.abi == Abi::WIN32_X86;
        if code.is_empty() || !(windows || self.abi == Abi::SYSV_I386) {
            return None;
        }
        let (declared, pops) = match signature.calling_convention.as_deref() {
            None | Some("cdecl") => (&[][..], !windows),
            Some("stdcall") => (&[][..], true),
            Some("thiscall") if self.this_in_ecx(signature) => (&BOTH[..1], true),
            // Nothing tells where the address of a result goes then.
            Some("fastcall") if address.is_none() => (BOTH, true),
            _ => return None,
        };
        let stated: Vec<Option<&'static str>> = from
            .iter()
            .map(|index| stated_place(&rows.get((*index)?)?["location"]))
            .collect();
        let agree = |places: &[CodePlace]| {
            let mut both = places.iter().zip(&stated);
            both.all(|(place, stated)| stated.is_none_or(|stated| stated == place.first))
        };
        // Whether the place of each name is stated; None if one has none.
        let covered = |places: &[CodePlace]| -> Option<bool> {
            let mut known = true;
            for name in code {
                let at = places.iter().position(|place| place.covers(name))?;
                known &= stated.get(at).is_some_and(Option::is_some);
            }
            Some(known)
        };
        let mut found: Vec<CodePlaces> = Vec::new();
        let mut last = false;
        for (optimized, registers) in [(false, declared), (true, BOTH)] {
            if optimized && (!windows || signature.variadic) {
                continue;
            }
            let Some((places, words)) = self.places_in(signature, address, registers) else {
                // The last word of the first way shows that no parameter is
                // in a register it does not have.
                if optimized && last {
                    continue;
                }
                return None;
            };
            last = words == 0 || code.contains(&STACK_WORDS[words - 1]);
            let fits = agree(&places)
                && covered(&places).is_some_and(|known| last || !pops || known && !windows);
            if fits && found.iter().all(|way| way.places != places) {
                found.push(CodePlaces {
                    places,
                    optimized,
                    unsettled: None,
                });
            }
        }
        if found.is_empty() && !windows {
            let sizes = signature.params.iter().map(|(_, ty)| self.passed_as(ty));
            let places: Vec<CodePlace> = sizes
                .zip(&stated)
                .map(|(size, stated)| match (size, stated) {
                    (Some((size, _)), Some(first)) => CodePlace {
                        first,
                        words: size.div_ceil(4),
                    },
                    _ => CodePlace {
                        first: "",
                        words: 1,
                    },
                })
                .collect();
            if covered(&places).is_some() {
                found.push(CodePlaces {
                    places,
                    ..CodePlaces::default()
                });
            }
        }
        Some(found)
    }

    /// Each parameter in the next of `registers` when it is an integer or a
    /// pointer of one word, else at the next stack word; and the number of
    /// stack words. None where a type does not say how it is passed.
    fn places_in(
        &self,
        signature: &Signature,
        address: Option<usize>,
        registers: &'static [&'static str],
    ) -> Option<(Vec<CodePlace>, usize)> {
        let mut registers = registers.iter().copied();
        let mut stack = 0;
        let mut places = Vec::with_capacity(signature.params.len());
        for (index, (_, ty)) in signature.params.iter().enumerate() {
            let (size, integer) = self.passed_as(ty)?;
            // Whether a structure of one word takes a register is not known.
            if size <= 4 && self.aggregate(ty).is_some() && registers.len() > 0 {
                return None;
            }
            let in_register = size <= 4 && integer && address != Some(index);
            if let Some(first) = in_register.then(|| registers.next()).flatten() {
                places.push(CodePlace { first, words: 1 });
                continue;
            }
            let words = size.div_ceil(4);
            let first = STACK_WORDS.get(stack..stack + words)?[0];
            stack += words;
            places.push(CodePlace { first, words });
        }
        Some((places, stack))
    }

    /// The prototype as the code receives it, and the argument register of
    /// each parameter, or why the two cannot be matched. What the entry
    /// states decides; where it does not say whether there is a `this` or
    /// where the result goes, the registers of the debug file have to leave
    /// one order. A register that contradicts the order is never followed.
    /// `in_memory` is what the code says about the result where its type
    /// leaves both ways open (`result_in_code`).
    #[inline(never)]
    fn receive(
        &self,
        value: &Value,
        declared: &Signature,
        code: &[&str],
        in_memory: Option<bool>,
    ) -> Result<Received, &'static str> {
        let windows = self.abi.name.starts_with("win");
        let name = value["name"].as_str().unwrap_or_default();
        let linkage = value["linkage_name"].as_str();
        let params = value["params"].as_array().map_or(&[][..], Vec::as_slice);
        let scoped = name.contains("::");
        let observed = value["source"] == store::DEBUG_INFO;
        // The debug file of MinGW may leave the linkage name out.
        let itanium = !windows
            || linkage.is_some_and(|name| name.starts_with("_Z"))
            || observed && !self.from_pdb(value);
        let cpp =
            scoped || linkage.is_some_and(|name| name.starts_with("_Z") || name.starts_with('?'));
        if declared.calling_convention.as_deref() == Some("nocall") {
            return Err(
                "the debug information says that the compiler changed what this function is passed",
            );
        }
        let listed = declared
            .params
            .first()
            .is_some_and(|(name, _)| name == THIS);
        // Imports of a PDB before 0.2.5 left `this` out. They took the names
        // in the order of the records, which has a parameter without a live
        // range last or not at all.
        let old = value[THIS].is_null() && value["public"].is_null() && self.from_pdb(value);
        if old {
            let places = || {
                declared
                    .params
                    .iter()
                    .zip(params)
                    .map(|(_, row)| &row["location"])
            };
            let live = |at: &Value| at["register"].is_string() || at["complex"].is_string();
            let mixed = places().any(live) && places().any(|at| at.is_null() || at["offset"] == 0);
            if mixed || (listed && scoped) {
                return Err(
                    "the import by an earlier version may have given its parameters each other's names; load the PDB again",
                );
            }
        }
        let pointer = |to: Ty| Ty::Pointer {
            to: Box::new(to),
            size: self.abi.pointer_size,
            reference: false,
        };
        let narrow = self.abi.pointer_size == 4 && self.abi != Abi::AAPCS32;
        let thiscall = declared.calling_convention.as_deref() == Some("thiscall");
        let receivers = if old && scoped {
            let name = linkage.unwrap_or_default();
            match crate::demangle_msvc::receiver(name, self.abi.pointer_size) {
                Some(this) => vec![this],
                None if narrow => vec![thiscall.then(|| pointer(Ty::Void))],
                None => vec![None, Some(pointer(Ty::Void))],
            }
        } else {
            vec![None]
        };
        let mut found = None;
        let mut orders = 0;
        for this in receivers {
            // In a declared C prototype, `this` may be any parameter.
            let member = if listed && !cpp && !observed {
                None
            } else {
                Some(listed && cpp || this.is_some())
            };
            // A 32-bit x86 text calls the parameters by their stack words,
            // which no imported name reaches, and the object in ecx is not
            // moved by the address of the result. So the prototype is shown
            // as it is declared, and where that address may come, or a
            // stated register says that the count is wrong, no name is put
            // on a register. Unless the words its code takes leave one way.
            // Go returns nothing through an address.
            let mut places = if value["language"] == store::GO {
                vec![None]
            } else {
                self.result_places(declared, member, cpp, itanium)
            };
            // Without a parameter there is none to name wrongly.
            let maybe_address =
                declared.params.is_empty() && places.len() > 1 && places.contains(&None);
            if maybe_address {
                places = vec![None];
            }
            if let (Some(in_memory), [None, Some(0)]) = (in_memory, &places[..]) {
                places = vec![in_memory.then_some(0)];
            }
            let received = |place: Option<usize>| {
                let mut shown = declared.clone();
                let mut from: Vec<Option<usize>> = (0..shown.params.len()).map(Some).collect();
                if let Some(this) = &this {
                    shown.params.insert(0, (THIS.to_owned(), this.clone()));
                    from.insert(0, None);
                }
                if let Some(place) = place {
                    let address = pointer(declared.ret());
                    shown
                        .params
                        .insert(place, (RESULT_ADDRESS.to_owned(), address.clone()));
                    from.insert(place, None);
                    shown.ret = Some(address);
                }
                (shown, from)
            };
            let ways: Option<Vec<_>> = places
                .iter()
                .filter(|_| narrow)
                .map(|&place| {
                    let (shown, from) = received(place);
                    let fit = self.code_places(&shown, place, &from, params, code)?;
                    Some(fit.into_iter().map(move |way| (place, way)))
                })
                .collect();
            let mut ways: Vec<_> = ways.into_iter().flatten().flatten().collect();
            // Two ways that fit are no answer, and the second of them needs
            // more than a count: the code has to take a register the declared
            // convention leaves alone.
            let mut way = (ways.len() == 1)
                .then(|| ways.remove(0))
                .filter(|(_, way)| {
                    let unused = |name: &&str| match declared.calling_convention.as_deref() {
                        Some("thiscall") => *name == "edx",
                        _ => matches!(*name, "ecx" | "edx"),
                    };
                    !way.optimized || code.iter().any(unused)
                });
            let mut unnamed = narrow && way.is_none() && places != [None];
            let by_address = places.iter().all(Option::is_some);
            if let Some((place, _)) = &way {
                places = vec![*place];
            } else if unnamed {
                places = vec![None];
            }
            for place in places {
                orders += 1;
                let (mut shown, from) = received(place);
                let mut registers = self.registers_of(&shown);
                let contradicted = from.iter().zip(&registers).any(|(index, place)| {
                    let row = index
                        .filter(|&index| !declared.params[index].0.is_empty())
                        .and_then(|index| params.get(index));
                    let (Some(row), Some(register)) = (row, place) else {
                        return false;
                    };
                    let at = &row["location"];
                    let stated = self.entry_register(at);
                    // What lies above the frame came on the stack. (Windows
                    // has room for the registers there.)
                    let offset = at["offset"]
                        .as_i64()
                        .and_then(|at| usize::try_from(at).ok());
                    let pushed = offset.filter(|_| !windows && at["base"] == "cfa");
                    let word = pushed
                        .zip(self.first_on_stack())
                        .and_then(|(offset, first)| {
                            let at = offset + first;
                            STACK_PLACES.get(at / 4).filter(|_| at % 4 == 0).copied()
                        });
                    stated.is_some() && *register != stated
                        || pushed.is_some() && register.is_some() && *register != word
                });
                if contradicted && !narrow {
                    continue;
                }
                if self.abi == Abi::AAPCS32 {
                    // Behind a type that does not say how it is passed.
                    for ((index, place), (_, ty)) in
                        from.iter().zip(&mut registers).zip(&shown.params)
                    {
                        let row = index.and_then(|index| params.get(index));
                        if place.is_none()
                            && self.arm_word(ty)
                            && let Some(row) = row
                        {
                            *place = self.argument_register(&row["location"]).map(Some);
                        }
                    }
                }
                unnamed |= contradicted && way.is_none();
                if unnamed {
                    registers.fill(None);
                }
                if found.is_some() && !old {
                    return Err(UNSETTLED);
                }
                if found.is_some() {
                    return Err(
                        "neither it nor the debug information says whether its first register holds `this`, the address of its result or its first parameter; an import of the PDB by this version may say it",
                    );
                }
                let code = way.take().map(|(_, way)| way).unwrap_or_default();
                if !code.places.is_empty() {
                    // A name for a part of a parameter would say that the
                    // part is the whole.
                    let named = |place: &CodePlace| (place.words == 1).then_some(place.first);
                    registers = code.places.iter().map(|place| Some(named(place))).collect();
                } else if self.this_in_ecx(&shown) {
                    registers[0] = Some(Some("ecx"));
                    if by_address {
                        shown.ret = Some(pointer(declared.ret()));
                    }
                }
                // MSVC's constructors return the object.
                if windows
                    && !itanium
                    && shown.ret.is_none()
                    && names_constructor(name)
                    && let Some((_, this)) = shown.params.first().filter(|(name, _)| name == THIS)
                {
                    shown.ret = Some(this.clone());
                }
                found = Some(Received {
                    signature: shown,
                    places: registers,
                    code,
                    maybe_address,
                });
            }
        }
        found.ok_or(if orders == 1 {
            OTHER_REGISTER
        } else {
            "the debug information has a parameter in a register no order of its prototype leads to"
        })
    }

    /// Whether `ret` is a result that AArch64 code can return through the
    /// address in x8. AAPCS64 does so for a struct or union of more than 16
    /// bytes, C++ at any size for a class that has a copy constructor or a
    /// destructor of its own, and Rust by rules it does not state. A declaration
    /// tells none of these apart: the code does, which writes through x8.
    fn returned_through_x8(&self, ret: &Ty) -> bool {
        // It may have no description, as `struct three f(long)` alone.
        ["aapcs64", "apple-arm64", "win64-arm64"].contains(&self.abi.name)
            && matches!(
                self.strip(ret),
                Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                }
            )
    }

    /// The size of a `float` or a `double`.
    fn number_size(&self, ty: &Ty) -> Option<u64> {
        match self.strip(ty) {
            Ty::Base {
                encoding: Encoding::Float,
                size: size @ (4 | 8),
                ..
            } => Some(u64::from(size)),
            _ => None,
        }
    }

    /// The floating-point parameters of `signature` that the text names, by
    /// their index, and the register of each: the one the debug information
    /// states for the entry, or the next of its kind where the convention is
    /// followed (`settled`). `rows` are the declared parameters with what is
    /// stored of each. None where the two disagree.
    fn number_places(
        &self,
        signature: &Signature,
        rows: Vec<(&(String, Ty), &Value)>,
        settled: bool,
        lines: &[SourceLine],
    ) -> Option<Vec<(usize, &'static str)>> {
        let mut found = Vec::new();
        let mut rows = rows.into_iter().peekable();
        let mut held = None;
        for (index, (name, ty)) in signature.params.iter().enumerate() {
            // The address of the result and an unlisted `this` have no row.
            let row = rows.next_if(|((other, _), _)| other == name);
            let Some(size) = self.number_size(ty) else {
                continue;
            };
            let held = held.get_or_insert_with(|| {
                let held = settled.then(|| self.held_registers(signature));
                held.flatten().unwrap_or_default()
            });
            let follows = NUMBER_REGISTERS.into_iter().find(|register| {
                held.get(*register) == Some(&Held::Parameter(index))
                    && !register.starts_with(if size == 8 { "arm_s" } else { "arm_d" })
            });
            let stated = row.and_then(|(_, row)| {
                let at = &row["location"];
                let entry = at["entry_register"].as_str();
                let name = entry.or_else(|| at["register"].as_str())?;
                match self.abi == Abi::AAPCS32 {
                    true => number_register(&format!("arm_{name}")),
                    false => number_register(name),
                }
            });
            if follows.is_some() && stated.is_some() && follows != stated {
                return None;
            }
            found.extend(follows.or(stated).map(|register| (index, register)));
        }
        // AArch64 text of an earlier version may call a variable `v1` too.
        found.retain(|(_, register)| {
            let mut used = false;
            let tokens = lines
                .iter()
                .flat_map(|line| line.tokens.iter().map(move |token| (line, token)));
            for (line, token) in tokens {
                if token_text(&line.text, token) == Some(*register) {
                    match token.kind {
                        TokenKind::Param => used = true,
                        TokenKind::Local => return false,
                        _ => {}
                    }
                }
            }
            used
        });
        Some(found)
    }

    /// Whether the x86-32 function gets its object in ecx.
    fn this_in_ecx(&self, signature: &Signature) -> bool {
        self.abi == Abi::WIN32_X86
            && signature.calling_convention.as_deref() == Some("thiscall")
            && signature
                .params
                .first()
                .is_some_and(|(name, _)| name == THIS)
    }

    /// [`Context::entry_register`], when it is one that passes arguments.
    fn argument_register(&self, location: &Value) -> Option<&'static str> {
        let stated = self.entry_register(location)?;
        let mut registers = store::argument_registers(&self.abi).iter().copied();
        registers.find(|name| *name == stated)
    }

    /// The register a debug file states for a parameter at the entry. One
    /// stated for the whole function counts only when it is an argument
    /// register: older records leave out the move into another one.
    fn entry_register<'v>(&self, location: &'v Value) -> Option<&'v str> {
        let entry = location["entry_register"].as_str();
        let stated = entry.or_else(|| location["register"].as_str())?;
        store::argument_registers(&self.abi)
            .iter()
            .find(|register| {
                **register == stated
                    || match **register {
                        "rcx" => matches!(stated, "ecx" | "cx" | "cl"),
                        "rdx" => matches!(stated, "edx" | "dx" | "dl"),
                        full => {
                            let part = stated.strip_prefix(full);
                            matches!(part, Some("d" | "w" | "b"))
                                || (stated.starts_with('w') && stated[1..] == full[1..])
                        }
                    }
            })
            .copied()
            .or(entry)
    }

    /// The stored signature when the text can show it, with the declared one
    /// where that differs, or the signature and the reason it does not fit
    /// the registers or the field accesses.
    #[allow(clippy::type_complexity)]
    fn load_signature(
        &mut self,
        lines: &[SourceLine],
    ) -> (
        Option<(Option<String>, Signature, String)>,
        Option<Signature>,
        Option<WithheldSignature>,
    ) {
        let Some(entry) = self
            .set
            .get(store::SIGNATURE, &annotations::address_key(self.entry))
        else {
            return (None, None, None);
        };
        let mut value = store::unpack(&entry.value);
        // The declaration, where this copy of the function gets less.
        let mut whole = None;
        if let Some((copy, names)) = self.copy_without(&value, lines) {
            whole = store::signature_from_json(&value).ok();
            self.left_out = names;
            value = std::borrow::Cow::Owned(copy);
        }
        let Ok(mut declared) = store::signature_from_json(&value) else {
            return (None, None, None);
        };
        // One name for two parameters says of neither what it is: the first
        // has it, the other the name it has in the code.
        let mut names = HashSet::new();
        for (name, _) in &mut declared.params {
            if !names.insert(name.clone()) {
                name.clear();
            }
        }
        let source = store::provenance(self.set, &entry.value).to_owned();
        let name = entry.value["name"].as_str().map(str::to_owned);
        let described = self.describes(&value, &declared);
        // A decorated C++ name has the types of all parameters.
        let decorated = value["prototype"] == store::PROTOTYPE_DECORATED_NAME;
        self.declaration = match &*source {
            store::DECLARED => Declaration::Declared,
            store::DEBUG_INFO if described || decorated => Declaration::DebugInfo,
            _ => Declaration::Other,
        };
        // Parameters by argument register. Native ARM names are matched by
        // rules of their own (`arm_parameters`).
        let linkage = value["linkage_name"].as_str().unwrap_or_default();
        let rust = value["language"] == "rust"
            || value["source"] == store::DEBUG_INFO && names_rust(linkage);
        self.go = value["language"] == store::GO;
        let params = value["params"].as_array().map_or(&[][..], Vec::as_slice);
        let plain = |places: Vec<Place>| Received {
            signature: declared.clone(),
            places,
            code: CodePlaces::default(),
            maybe_address: false,
        };
        // A debug file loaded against the check of its identity proves
        // nothing about this file.
        let trusted = entry.value["forced"] != true;
        // The text of 32-bit ARM code.
        let arm = self.abi == Abi::AAPCS32 && self.registers == arm_core();
        if arm {
            let names = self.own_parameters(lines, false).unwrap_or_default().1;
            let core = |name: &&str| name.starts_with("arm_r") || name.starts_with("stack_");
            self.arm.hard = if names.iter().all(core) {
                // The helpers of the run-time ABI are called with the core
                // registers in every file.
                let named = name.as_deref().unwrap_or(linkage);
                let file = self.arm.file.filter(|_| !named.starts_with("__aeabi_"));
                file.filter(|&hard| self.arm_code_fits(hard, &declared, &names, lines))
            } else {
                (self.arm.file != Some(false)).then_some(true)
            };
            let cpp = linkage.starts_with("_Z")
                || name.as_deref().is_some_and(|name| name.contains("::"));
            // An import of an earlier version does not have the language.
            let c = value["language"].is_null() && self.read_by_this_version(&value);
            let observed = value["source"] == store::DEBUG_INFO;
            self.arm.c = (observed || cpp).then_some(c && !cpp);
        }
        let ppc64_like =
            self.abi.name.starts_with("cell-ppu") || self.abi.name.starts_with("ppc64");
        let received = if ppc64_like {
            let registers = store::argument_registers(&self.abi);
            let float_registers = store::float_argument_registers(&self.abi);
            let param_regs: Vec<Option<&str>> = value["param_regs"]
                .as_array()
                .map(|arr| arr.iter().map(|v| v.as_str()).collect())
                .unwrap_or_default();
            let cell_ppu = self.abi.name.starts_with("cell-ppu");
            let returns_aggregate = cell_ppu
                && declared
                    .ret
                    .as_ref()
                    .is_some_and(|r| is_aggregate(r, &self.resolvers, 0));
            let first_in_r4 =
                cell_ppu && matches!(param_regs.first().copied().flatten(), Some("ppc_r4"));
            let mut next_float = 0usize;
            let mut ppc_slot: usize = usize::from(returns_aggregate || first_in_r4);
            let mut places: Vec<Place> = Vec::with_capacity(declared.params.len());
            for (index, (_, ty)) in declared.params.iter().enumerate() {
                // When DWARF explicitly recorded an argument register on PS3
                // Cell PPU (e.g. `this` in `ppc_r4` on hidden-return methods,
                // or params after an omitted unnamed param), trust it directly.
                if let Some(explicit_reg) = param_regs.get(index).copied().flatten() {
                    if let Some(n) = explicit_reg
                        .strip_prefix("ppc_r")
                        .and_then(|s| s.parse::<usize>().ok())
                        && (3..=10).contains(&n)
                    {
                        places.push(Some(registers.get(n - 3).copied()));
                        ppc_slot = (n - 3) + 1;
                        continue;
                    }
                    if let Some(n) = explicit_reg
                        .strip_prefix("ppc_f")
                        .and_then(|s| s.parse::<usize>().ok())
                        && (1..=13).contains(&n)
                    {
                        places.push(Some(float_registers.get(n - 1).copied()));
                        next_float = n;
                        ppc_slot += 1;
                        continue;
                    }
                }
                let integer = integer_class(ty, &self.abi, &self.resolvers, 0);
                let floating = !integer && float_class(ty, &self.abi, &self.resolvers, 0);
                if floating {
                    places.push(Some(float_registers.get(next_float).copied()));
                    next_float += 1;
                    ppc_slot += 1;
                    continue;
                }
                if !integer {
                    if is_ppc_vector(ty, &self.resolvers, 0) {
                        ppc_slot = ((ppc_slot + 1) & !1) + 2;
                        places.push(None);
                    } else if cell_ppu && is_single_float_struct(ty, &self.abi, &self.resolvers, 0)
                    {
                        places.push(Some(float_registers.get(next_float).copied()));
                        next_float += 1;
                        ppc_slot += 1;
                    } else if let Some((size, _)) =
                        layout::size_align(ty, &self.abi, &self.resolvers)
                    {
                        ppc_slot += (size.max(1) as usize).div_ceil(8);
                        places.push(None);
                    } else {
                        places.resize(declared.params.len(), None);
                        break;
                    }
                    continue;
                }
                let slot = ppc_slot;
                ppc_slot += 1;
                places.push(Some(registers.get(slot).copied()));
            }
            Ok(plain(places))
        } else if self.native_arm_names {
            Ok(plain(self.registers_of(&declared)))
        } else if self.go && self.abi.pointer_size == 8 {
            self.go_places(params, &declared, lines).map(plain)
        } else if rust {
            let (places, in_order) =
                self.rust_places(params, &declared, name.as_deref().unwrap_or_default());
            self.header_partial = (!in_order).then(|| RUST_PLACES.to_owned());
            Ok(plain(places))
        } else {
            let stated = |row: &Value| self.entry_register(&row["location"]).is_some();
            let mut in_memory = None;
            // A copy GCC made: the others have moved up, or something else
            // takes the place.
            let not_passed = |row: &Value| row["location"]["complex"] == NOT_PASSED;
            let mut received = if value[store::REORDERED] == true && !params.iter().all(stated) {
                Err(REORDERED)
            } else if params.iter().any(not_passed) {
                let (places, _) = self.stated_places(params, &declared, None);
                let words = places.into_iter().zip(&declared.params);
                let mut known = plain(
                    words
                        .map(|(place, (_, ty))| place.filter(|_| !arm || self.arm_word(ty)))
                        .collect(),
                );
                known.code.unsettled = Some(KNOWN_VALUES);
                let gone = params.iter().filter(|row| not_passed(row));
                self.left_out = gone
                    .filter_map(|row| row["name"].as_str().map(str::to_owned))
                    .collect();
                Ok(known)
            } else {
                // On i386 System V a prototype somebody declared is not
                // matched with the words of the code, only one from DWARF.
                let known = self.abi != Abi::SYSV_I386 || value["source"] == store::DEBUG_INFO;
                let code = self.own_parameters(lines, false).filter(|_| known);
                let (at, mut names) = code.unwrap_or_default();
                // What a function reads beside its arguments is no parameter,
                // unless the debug file says so.
                if matches!(self.abi, Abi::WIN32_X86 | Abi::SYSV_I386) {
                    for name in names.split_off(x86_arguments(&names)) {
                        let mut rows = params.iter();
                        if rows.any(|row| stated_place(&row["location"]) == Some(name)) {
                            names.push(name);
                        }
                    }
                }
                // A `push ecx` that makes room for a local can put ecx into
                // the header of the code. The return of a cdecl function
                // does not count its arguments, so nothing contradicts it: a
                // register the body never reads then says nothing.
                if self.abi == Abi::WIN32_X86
                    && matches!(declared.calling_convention.as_deref(), None | Some("cdecl"))
                {
                    names.retain(|name| {
                        !matches!(*name, "ecx" | "edx")
                            || lines[at + 1..].iter().any(|line| {
                                let mut tokens = line.tokens.iter();
                                tokens.any(|token| token_text(&line.text, token) == Some(*name))
                            })
                    });
                }
                in_memory = self.result_in_code(lines, &declared);
                self.receive(&value, &declared, &names, in_memory)
            };
            // A prototype that was shown without the names of its words stays
            // so when a type does not fit what the text reads through one.
            // Where the code alone says where the result goes, no register is
            // certain, and one read that does not fit is enough.
            let conflict = match &received {
                Ok(Received {
                    signature,
                    places,
                    code,
                    ..
                }) if !code.places.is_empty() || in_memory.is_some() => {
                    let shown = &signature.params;
                    match self.read_otherwise(shown, places, lines, params, trusted) {
                        Ok(mut kept) if in_memory.is_some() => {
                            // What is behind a class that nothing describes
                            // contradicts no place.
                            if trusted && value["public"] == true {
                                self.open_undefined(&mut kept, shown, places);
                            }
                            let mut kept = kept.into_values();
                            kept.find(|kept| kept.undescribed.is_none())
                                .map(|kept| kept.reason)
                        }
                        read => read.err(),
                    }
                }
                _ => None,
            };
            if conflict.is_some() {
                received = self.receive(&value, &declared, &[], None);
                self.code_conflict = conflict;
            }
            // What is stated holds, whatever the convention says.
            let dwarf = value["source"] == store::DEBUG_INFO && !self.from_pdb(&value);
            if received.is_err() && dwarf {
                let (mut places, _) = self.stated_places(params, &declared, None);
                if arm {
                    for (place, (_, ty)) in places.iter_mut().zip(&declared.params) {
                        *place = place.filter(|_| self.arm_word(ty));
                    }
                }
                let stated = places.iter().any(|place| matches!(place, Some(Some(_))));
                // The header of ARM code is the declared one in any case.
                let open = matches!(received, Err(UNSETTLED | REORDERED));
                if arm && (stated || !open) {
                    self.arm.reason = Some(STATED_PLACES.to_owned());
                    received = Ok(plain(places));
                } else if stated {
                    self.header_partial = Some(STATED_PLACES.to_owned());
                    received = Ok(plain(places));
                }
            }
            // A PDB gives an exception filter no type, and lists the
            // parameters of its parent: that is no prototype.
            let untyped = self.from_pdb(&value) && matches!(declared.ret(), Ty::Unknown { .. });
            // The prototype itself is known. MSVC passes the object of a
            // member function before the address.
            if let Err(reason @ (UNSETTLED | REORDERED)) = received
                && !untyped
            {
                let member =
                    self.from_pdb(&value) && name.as_ref().is_some_and(|name| name.contains("::"));
                let object = member
                    && declared
                        .params
                        .first()
                        .is_some_and(|(name, _)| name == THIS);
                let mut places = self.registers_of(&declared);
                places
                    .iter_mut()
                    .skip(usize::from(object))
                    .for_each(|place| *place = None);
                let mut unsettled = plain(places);
                unsettled.code.unsettled = Some(if reason == REORDERED {
                    reason
                } else {
                    "it is not known whether the address of the result takes a register before the parameters"
                });
                received = Ok(unsettled);
            }
            received
        };
        let unmatched = received.as_ref().err().copied();
        let mut received = received.unwrap_or_default();
        if arm && unmatched.is_none() {
            if received.code.unsettled.is_none() && self.arm.reason.is_none() && !rust {
                self.arm.held = Some(self.arm_registers(&received.signature, self.arm.hard));
            }
            // The prototype stays without the names when a type does not fit
            // what the text reads through one.
            let shown = &received.signature.params;
            let read = self.read_otherwise(shown, &received.places, lines, params, trusted);
            if let Err(conflict) = read {
                received.places.fill(None);
                self.arm.reason = Some(format!("with the names of the prototype, {conflict}"));
            }
        }
        // The names of the registers do not depend on those of the stack.
        if self.first_on_stack().is_some() {
            let on_stack = |place: &Place| {
                place
                    .flatten()
                    .is_some_and(|name| name.starts_with("stack_"))
            };
            let pushed: Vec<Place> = received
                .places
                .iter()
                .map(|place| place.filter(|_| on_stack(place)))
                .collect();
            let shown = &received.signature.params;
            if self
                .read_otherwise(shown, &pushed, lines, params, trusted)
                .is_err()
            {
                let places = received.places.iter_mut();
                for place in places.filter(|place| on_stack(place)) {
                    *place = Some(None);
                }
            }
        }
        let shown = &received.signature.params;
        let (mut text_typed, conflict) = match unmatched {
            Some(reason) => (BTreeMap::new(), Some(reason.to_owned())),
            None => match self.read_otherwise(shown, &received.places, lines, params, trusted) {
                Ok(mut kept) => {
                    if trusted && value["public"] == true && self.abi.name == "win64" {
                        self.open_undefined(&mut kept, shown, &received.places);
                    }
                    (kept, None)
                }
                Err(conflict) => (BTreeMap::new(), Some(conflict)),
            },
        };
        self.silent = if trusted && source == store::DEBUG_INFO {
            self.silent_pointers(&received, params, value["public"] == true)
        } else {
            BTreeMap::new()
        };
        text_typed.retain(|register, kept| {
            let cast = kept.cast.is_some();
            if cast {
                self.cast_reads.insert(register.clone(), kept.clone());
            }
            !cast
        });
        self.places = received
            .places
            .iter()
            .map(|place| self.spelled((*place)??))
            .collect();
        let Received {
            signature,
            places,
            code,
            ..
        } = received;
        self.code_places = code;
        let mut entries: Vec<(String, Ty, Option<String>)> = signature
            .params
            .iter()
            .zip(places)
            .filter_map(|((param, ty), register)| {
                let name = (!param.is_empty()).then(|| param.clone());
                Some((self.spelled(register??)?.to_owned(), ty.clone(), name))
            })
            .collect();
        // Frame slots a debug file names.
        for slot in value["slots"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let (Some(raw_offset), Some(name), Ok(ty)) = (
                slot["offset"].as_i64(),
                slot["name"].as_str(),
                store::ty_from_json(&slot["type"]),
            ) else {
                continue;
            };
            let base = slot["base"].as_str().unwrap_or("cfa");
            let offset = if base == "sp" {
                let Some(frame) = self.frame_size.and_then(|f| i64::try_from(f).ok()) else {
                    continue;
                };
                let Some(adj) = raw_offset.checked_sub(frame) else {
                    continue;
                };
                adj
            } else {
                raw_offset
            };
            self.slots.insert(
                offset,
                Var {
                    name: Some(name.to_owned()),
                    ty,
                    source: source.clone(),
                    key: offset.to_string(),
                    applied: false,
                },
            );
        }
        if let Some(reason) = conflict {
            let declared = whole.unwrap_or(declared);
            return (None, None, Some((name, declared, source, reason)));
        }
        let scalar = |ty: &Ty| {
            integer_class(ty, &self.abi, &self.resolvers, 0) || self.number_size(ty).is_some()
        };
        let settled = !self.go
            && (!rust || signature.params.iter().all(|(_, ty)| scalar(ty)))
            && value[store::REORDERED] != true
            && self.header_partial.is_none()
            && self.code_places.unsettled.is_none()
            && self.arm.reason.is_none();
        let rows = declared.params.iter().zip(params);
        match self.number_places(&signature, rows.collect(), settled, lines) {
            Some(numbers) => {
                for (index, register) in numbers {
                    let (param, ty) = &signature.params[index];
                    self.places[index] = Some(register);
                    let var = Var {
                        name: (!param.is_empty()).then(|| param.clone()),
                        ty: ty.clone(),
                        source: source.clone(),
                        key: register.to_owned(),
                        applied: false,
                    };
                    self.vars.insert(register.to_owned(), var);
                }
            }
            None => self.header_partial = Some(OTHER_REGISTER.to_owned()),
        }
        if self.arm.reason.is_none() {
            self.arm.words = self.words_of_numbers(&signature, lines);
        }
        self.own_copy = !rust
            && !self.go
            && !declared.variadic
            && value[store::REORDERED] != true
            && self.header_partial.is_none()
            && self.code_places.unsettled.is_none()
            && self.code_conflict.is_none()
            && self.arm.reason.is_none();
        // AArch64 has the address of the result in x8, which moves no
        // parameter. The code shows it only where it uses it (`header`).
        let mut shown = signature.params.iter();
        if !shown.any(|(param, _)| param == RESULT_ADDRESS)
            && !self.go
            && self.returned_through_x8(&declared.ret())
            && self.aggregate(&declared.ret()).is_some()
        {
            let address = Ty::Pointer {
                to: Box::new(declared.ret()),
                size: self.abi.pointer_size,
                reference: false,
            };
            // Where the code uses a field that the declared type does not have,
            // the header keeps the type the code gives it, under the name.
            let mut x8 = [(RESULT_REGISTER.to_owned(), address)];
            if let Some((_, reason)) = self.signature_body_conflicts(&x8, lines).pop() {
                let size = Some(u64::from(self.abi.pointer_size));
                x8[0].1 = Ty::Unknown { reason, size };
            }
            let [(register, address)] = x8;
            entries.push((register, address, Some(RESULT_ADDRESS.to_owned())));
        }
        for (register, ty, param) in entries {
            // No type: nothing is rewritten by it, only the name.
            let ty = if text_typed.contains_key(&register) {
                Ty::Void
            } else {
                ty
            };
            self.vars.insert(
                register.clone(),
                Var {
                    name: param,
                    ty,
                    source: source.clone(),
                    key: register,
                    applied: false,
                },
            );
        }
        self.text_typed = text_typed;
        let differs = signature != declared;
        (
            Some((name, signature, source)),
            whole.or(differs.then_some(declared)),
            None,
        )
    }

    /// The entry `value` of a copy GCC made of a function, without the
    /// parameters that the debug information says the copy does not get, and
    /// the names of these. The parameters behind them have moved up. Each has
    /// to be an integer or a pointer in a stated register, they have to be
    /// the first registers in the order of the declaration, and the code may
    /// take no other: a register between two of them can have a part of what
    /// one that is not passed points to. A slot of the frame with the name of
    /// such a parameter is a use of it.
    fn copy_without(&self, value: &Value, lines: &[SourceLine]) -> Option<(Value, Vec<String>)> {
        if value[store::REORDERED] != true
            || value["source"] != store::DEBUG_INFO
            || value["forced"] == true
            || value["language"] == "rust"
        {
            return None;
        }
        let not_passed = |row: &&Value| row["location"]["complex"] == NOT_PASSED;
        let (gone, rows): (Vec<&Value>, Vec<&Value>) =
            value["params"].as_array()?.iter().partition(not_passed);
        let name = |row: &&Value| Some(row["name"].as_str()?.to_owned()).filter(|n| !n.is_empty());
        let names = gone.iter().map(name).collect::<Option<Vec<_>>>()?;
        let used = value["slots"].as_array().is_some_and(|slots| {
            let mut slots = slots.iter().filter_map(|slot| slot["name"].as_str());
            slots.any(|slot| names.iter().any(|name| name == slot))
        });
        if used || names.is_empty() || rows.is_empty() {
            return None;
        }
        let stated: Vec<Place> = rows
            .iter()
            .map(|row| Some(self.argument_register(&row["location"])).filter(Option::is_some))
            .collect();
        let mut copy = value.clone();
        copy["params"] = rows.into_iter().cloned().collect();
        copy.as_object_mut()?.remove(store::REORDERED);
        let signature = store::signature_from_json(&copy).ok()?;
        if signature.variadic
            || stated.iter().any(Option::is_none)
            || self.registers_of(&signature) != stated
        {
            return None;
        }
        let known: Vec<&str> = stated
            .into_iter()
            .filter_map(|place| self.spelled(place??))
            .collect();
        let (_, mut taken) = self.own_parameters(lines, false)?;
        taken.extend(self.own_parameters(lines, true)?.1);
        let settled = taken.iter().all(|register| known.contains(register));
        settled.then_some((copy, names))
    }

    /// The native ARM printer spells the ABI's `r0` as `arm_r0`. Decide the
    /// names from the saved signature and annotations, independently of
    /// which lines are visible. A wide or floating argument or an indirect
    /// result could place the next argument in a different register.
    fn arm_parameters(&mut self, name: Option<&str>, sig: &Signature) -> Option<&'static str> {
        let registers =
            crate::decompile::calls::argument_registers(crate::ir::CallConvention::Aapcs32);
        use Encoding::{Bool, Signed, SignedChar, Unsigned, UnsignedChar};
        let word = |ty: &Ty| {
            matches!(
                self.strip(ty),
                Ty::Pointer { size: 4, .. }
                    | Ty::Base {
                        size: 1 | 2 | 4,
                        encoding: Bool | Signed | Unsigned | SignedChar | UnsignedChar,
                        ..
                    }
            )
        };
        if sig.variadic
            || sig.calling_convention.is_some()
            || sig.params.len() > registers.len()
            || sig.ret.as_ref().is_some_and(|ty| !word(ty))
            || sig.params.iter().any(|(_, ty)| !word(ty))
        {
            return Some(
                "the prototype does not establish one AAPCS32 core register per parameter",
            );
        }
        let entry = self
            .set
            .get(store::SIGNATURE, &annotations::address_key(self.entry))?;
        let value = store::unpack(&entry.value);
        let saved = store::argument_registers(&self.abi);
        let stated = |slot: usize| {
            let location = &value["params"][slot]["location"];
            let entry = location["entry_register"].as_str();
            entry.or_else(|| location["register"].as_str())
        };
        if value["abi"]
            .as_str()
            .is_some_and(|abi| abi != self.abi.name)
            || (0..sig.params.len()).any(|slot| {
                stated(slot).is_some_and(|reg| reg != saved[slot] && reg != registers[slot])
            })
        {
            return Some("the saved ABI or register locations disagree with AAPCS32");
        }
        if value[store::REORDERED] == true
            && (0..sig.params.len()).any(|slot| stated(slot).is_none())
        {
            return Some(REORDERED);
        }
        // Reserve all four spellings, including unnamed and omitted
        // arguments. A pin on one slot can hide another slot's name.
        const COLLISION: &str =
            "an AAPCS32 parameter name conflicts with another name in the function";
        let mut names = Vec::<ArmName>::with_capacity(registers.len());
        for (slot, &register) in registers.iter().enumerate() {
            if slot < sig.params.len()
                && (self.vars.contains_key(register)
                    || self.vars.get(saved[slot]).is_none_or(|var| var.applied))
            {
                return Some(
                    "an applied variable type prevents matching the AAPCS32 parameter names",
                );
            }
            let annotation = self.variable_name(register);
            let raw = annotation
                .or_else(|| sig.params.get(slot).map(|(param, _)| param.as_str()))
                .filter(|param| !param.is_empty())
                .unwrap_or(register);
            let shown = crate::ident::display(raw).into_owned();
            if names.iter().any(|prior| prior.shown == shown)
                || self.set.function_name(self.entry).or(name) == Some(raw)
                || (raw != register
                    && (raw.starts_with("arm_")
                        || raw.starts_with("local_")
                        || raw.starts_with("var_")
                        || raw.starts_with("buf_")
                        || raw
                            .strip_prefix("g_")
                            .is_some_and(|hex| u64::from_str_radix(hex, 16).is_ok())
                        || (raw.is_ascii() && annotations::validate_variable_name(raw).is_err())
                        || self.set.named(raw).is_some()))
            {
                return Some(COLLISION);
            }
            names.push(ArmName {
                register,
                shown,
                annotated: annotation.is_some(),
            });
        }
        let conflicts = |name: &str| names.iter().any(|param| param.shown == name);
        let prefix = format!("0x{:x}/", self.entry);
        if self
            .set
            .prefixed(annotations::VARIABLE_NAME, &prefix)
            .any(|(key, entry)| {
                !registers.contains(&&key[prefix.len()..])
                    && self.pins.apply_to(&key[prefix.len()..], entry)
                    && entry.value["name"].as_str().is_some_and(conflicts)
            })
            || self
                .vars
                .values()
                .filter(|var| var.applied)
                .chain(self.slots.values())
                .any(|var| var.name.as_deref().is_some_and(conflicts))
        {
            return Some(COLLISION);
        }
        names.truncate(sig.params.len());
        self.arm_names = names;
        None
    }

    fn load_variables(&mut self) {
        let prefix = format!("0x{:x}/", self.entry);
        for (key, entry) in self.set.prefixed(store::VARIABLE, &prefix) {
            let variable = &key[prefix.len()..];
            if !self.pins.apply_to(variable, entry) {
                continue;
            }
            let Ok(ty) = store::ty_from_json(&entry.value["type"]) else {
                continue;
            };
            let var = Var {
                // Printed as code in place of an identifier: see crate::ident.
                name: entry.value["name"]
                    .as_str()
                    .map(|name| crate::ident::display(name).into_owned()),
                ty,
                source: store::provenance(self.set, &entry.value).to_owned(),
                key: variable.to_owned(),
                applied: true,
            };
            if let Some(offset) = store::stack_slot(variable, self.stack_pointer) {
                self.slots.insert(offset, var);
            } else {
                self.vars.insert(variable.to_owned(), var);
            }
        }
    }

    fn variable_name(&self, ident: &str) -> Option<&str> {
        if !self.variable_names {
            return None;
        }
        // A loop counter's annotation may be keyed by the name it printed
        // as before it was named (semantic bit 93).
        annotations::present::variable_annotation(
            self.set,
            self.entry,
            self.pins,
            ident,
            self.counters.get(ident).map(String::as_str),
        )
    }

    /// The name shown for an identifier: the one that keeps it apart from
    /// another variable, else an annotated variable name, else a typed
    /// variable's name, else the identifier.
    fn display(&self, ident: &str) -> String {
        if let Some(name) = self.moved.get(ident) {
            return name.clone();
        }
        if let Some(word) = self.arm.words.get(ident) {
            return word.shown.clone();
        }
        if let Some(name) = self.variable_name(ident) {
            return crate::ident::display(name).into_owned();
        }
        if let Some(name) = self.vars.get(ident).and_then(|var| var.name.clone()) {
            return name;
        }
        // A counter whose name the set gives something else prints as its
        // generated name, as the annotation layer prints its other uses.
        match self.counters.get(ident) {
            Some(generated) if self.claimed_counters.contains(ident) => generated.clone(),
            _ => ident.to_owned(),
        }
    }

    /// Give each variable of the function a name of its own. The source may
    /// call a parameter `v1`, as this program calls the first local it finds
    /// (`intarith(..., lua_Integer v1, lua_Integer v2)` in Lua), and may have
    /// a `retVal` in each of two blocks. The names of the prototype `sig`,
    /// when the header shows it, and of the debug file stay. The name this
    /// program made up moves, and of two variables of the source the later
    /// one: `v1_2`, or for a loop counter the number it has. So does a name
    /// somebody gave a local that the source gives a parameter. A name that a
    /// function or a global of the text has as well is noted instead.
    fn separate_names(&mut self, lines: &[SourceLine], sig: Option<&Signature>) {
        self.moved.clear();
        self.shared_names.clear();
        self.homes.clear();
        let every_token = || {
            lines.iter().flat_map(|line| {
                line.tokens.iter().filter_map(|token| {
                    let text = token_text(&line.text, token)?;
                    let local = matches!(token.kind, TokenKind::Param | TokenKind::Local);
                    // A register of the entry that is no parameter.
                    let entry = token.kind == TokenKind::Global && token.entity.is_none();
                    let text = text.strip_prefix('&').unwrap_or(text);
                    (local || entry).then_some(text)
                })
            })
        };
        // What the header and the text show of the source's own names, and of
        // those somebody gave. The registers of the parameters show the
        // names of the header.
        let mut taken: std::collections::BTreeSet<String> = sig
            .iter()
            .flat_map(|sig| &sig.params)
            .filter(|(name, _)| !name.is_empty())
            .map(|(name, _)| {
                let mut registers = self.vars.iter().filter(|(_, var)| !var.applied);
                registers
                    .find(|(_, var)| var.name.as_ref() == Some(name))
                    .map_or_else(
                        || crate::ident::display(name).into_owned(),
                        |(register, _)| self.display(register),
                    )
            })
            .collect();
        let mut again = Vec::new();
        if self.variable_names || self.vars.values().any(|var| var.name.is_some()) {
            let mut seen = std::collections::BTreeSet::new();
            for ident in every_token() {
                let var = self.vars.get(ident).filter(|var| var.name.is_some());
                let given = var.is_some_and(|var| var.applied);
                let given = given || var.is_none() && self.variable_name(ident).is_some();
                if (given || var.is_some()) && seen.insert(ident) {
                    let shown = self.display(ident);
                    if !taken.insert(shown.clone()) && given {
                        again.push((ident, shown));
                    }
                }
            }
        }
        if taken.is_empty() && self.slots.values().all(|slot| slot.name.is_none()) {
            return;
        }
        let mut free = FreeNames::new(self.set, lines);
        let mut copies = HashMap::new();
        let mut renamed = Vec::new();
        let mut homes = BTreeMap::new();
        let places = match self.slots.is_empty() {
            true => std::collections::BTreeSet::new(),
            false => self.slots_in_text(lines),
        };
        // The slot nearest to the entry first.
        for (&offset, slot) in self.slots.iter().rev() {
            let Some(name) = slot.name.as_ref() else {
                continue;
            };
            let size = self.size_of(&slot.ty).unwrap_or(1).max(1);
            let end = offset.saturating_add(i64::try_from(size).unwrap_or(i64::MAX));
            if places.range(offset..end).next().is_none() {
                continue;
            }
            if !taken.contains(name) {
                taken.insert(name.clone());
                continue;
            }
            let copy = copies
                .entry(name)
                .or_insert_with(|| self.used_once(name, lines));
            let home = copy
                .filter(|_| sig.is_some() && !self.no_homes)
                .and_then(|copy| self.home_slot(offset, slot, copy, lines));
            match home {
                Some((ident, home)) => {
                    homes.insert(ident, home);
                }
                None => renamed.push((offset, free.take(&mut taken, name))),
            }
        }
        let mut moved = HashMap::new();
        // Somebody gave a local the name the source has for a parameter.
        for (ident, name) in again {
            moved.insert(ident.to_owned(), free.take(&mut taken, &name));
        }
        for ident in every_token() {
            if moved.contains_key(ident)
                || self.vars.get(ident).is_some_and(|var| var.name.is_some())
                || self.variable_name(ident).is_some()
                || self.slot_named(ident)
            {
                continue;
            }
            let counter = self.counters.get(ident);
            let claimed = counter.filter(|_| self.claimed_counters.contains(ident));
            if !taken.contains(claimed.map_or(ident, String::as_str)) {
                continue;
            }
            let number = counter.filter(|number| taken.insert((*number).clone()));
            let shown = match number {
                Some(number) => number.clone(),
                None => free.take(&mut taken, ident),
            };
            moved.insert(ident.to_owned(), shown);
        }
        // The header names the function itself, which C keeps apart.
        for line in lines.iter().filter(|line| line.text.starts_with(' ')) {
            for token in &line.tokens {
                let Some(EntityRef::Address { address }) = token.entity else {
                    continue;
                };
                let also = match token.kind {
                    TokenKind::Function | TokenKind::Import => "a function",
                    TokenKind::Global => "a global",
                    _ => continue,
                };
                let text = token_text(&line.text, token).unwrap_or_default();
                let known = self.set.function_name(address).map(str::to_owned);
                let known = known.or_else(|| self.shown_place(address, also));
                let shown = known.unwrap_or_else(|| text.trim_start_matches('&').to_owned());
                if taken.contains(&shown) {
                    self.shared_names.insert(shown, also);
                }
            }
        }
        self.moved = moved;
        self.homes = homes;
        for (offset, shown) in renamed {
            if let Some(slot) = self.slots.get_mut(&offset) {
                slot.name = Some(shown);
            }
        }
    }

    /// The name shown for the function or the global at `address`.
    fn shown_place(&self, address: u64, kind: &str) -> Option<String> {
        if kind == "a function" {
            return self.function_name(address);
        }
        let named = self.set.global_name(address).map(str::to_owned);
        named.or_else(|| self.globals.get(&address)?.name.clone())
    }

    /// Whether `ident` is a frame slot (`local_24`) that a debug file names.
    fn slot_named(&self, ident: &str) -> bool {
        let slot = frame_slot_offset(ident).and_then(|offset| self.slots.get(&offset));
        slot.is_some_and(|slot| {
            slot.name.is_some() && self.size_of(&slot.ty) == self.named_widths.get(ident).copied()
        })
    }

    /// The offset of the stack slot `text` starts with, `local_24` or
    /// `rsp - 0x24`.
    fn slot_at(&self, text: &str) -> Option<i64> {
        let word = |c: char| !c.is_ascii_alphanumeric() && c != '_';
        if let Some(step) = text.strip_prefix(self.stack_pointer) {
            let (sign, step) = match step.strip_prefix(" - 0x") {
                Some(step) => (-1, step),
                None => (1, step.strip_prefix(" + 0x")?),
            };
            return Some(sign * i64::from_str_radix(step.split(word).next()?, 16).ok()?);
        }
        frame_slot_offset(text.split(word).next()?)
    }

    /// The stack slots `text` names, each with its offset: `local_24`, or
    /// the stack pointer for `rsp - 0x24`.
    fn slot_words<'l>(&'l self, text: &'l str) -> impl Iterator<Item = (i64, &'l str)> + 'l {
        [self.stack_pointer, "local_", "var_"]
            .into_iter()
            .flat_map(move |start| text.match_indices(start))
            .filter_map(move |(at, start)| {
                let word = match start == self.stack_pointer {
                    true => start,
                    false => &text[at..identifier_end(text.as_bytes(), at)],
                };
                Some((self.slot_at(&text[at..])?, word))
            })
    }

    /// The offsets of the stack slots the text has.
    fn slots_in_text(&self, lines: &[SourceLine]) -> std::collections::BTreeSet<i64> {
        lines
            .iter()
            .flat_map(|line| self.slot_words(&line.text).map(|(offset, _)| offset))
            .collect()
    }

    /// The one place in the body where the text has the register of the
    /// parameter `name`: the line and the token. None when it has more.
    fn used_once<'l>(
        &self,
        name: &str,
        lines: &'l [SourceLine],
    ) -> Option<(usize, &'l crate::decompile::tokens::Token)> {
        let named = |var: &Var| var.name.as_deref() == Some(name);
        if !self.vars.values().any(named) {
            return None;
        }
        let mut found = None;
        for (index, line) in lines.iter().enumerate() {
            if !line.text.starts_with(' ') {
                continue;
            }
            for token in &line.tokens {
                #[cfg(test)]
                NAMES_PASSED.set(NAMES_PASSED.get() + 1);
                let text = token_text(&line.text, token).unwrap_or_default();
                if self.vars.get(text).is_some_and(named) && found.replace((index, token)).is_some()
                {
                    return None;
                }
            }
        }
        found
    }

    /// The slot at `offset`, if it is where the code keeps the parameter of
    /// the same name: the register the parameter came in is copied there,
    /// `local_24 = rdi;`, and used for nothing else (`token` in line
    /// `copied`, [`Self::used_once`]). Slot and parameter are one variable
    /// then, provided that nothing uses the slot before, that the copy is
    /// made once and whole, and that no other name of the text has a part of
    /// the slot.
    fn home_slot(
        &self,
        offset: i64,
        slot: &Var,
        (copied, token): (usize, &crate::decompile::tokens::Token),
        lines: &[SourceLine],
    ) -> Option<(String, Home)> {
        let size = self.size_of(&slot.ty)?;
        let register = token_text(&lines[copied].text, token)?;
        let var = &self.vars[register];
        if var.applied || slot.applied || c::render(&var.ty, "") != c::render(&slot.ty, "") {
            return None;
        }
        // A statement of the body itself, not of a block in it.
        let copy = lines[copied].text.strip_prefix("    ")?;
        let (ident, value) = copy.strip_suffix(';')?.split_once(" = ")?;
        let cast = value.strip_suffix(register)?;
        let whole = |part: &str| self.stored_size(part).is_some_and(|stored| stored >= size);
        if usize::from(token.len) != register.len()
            || !(cast.is_empty() || cast.starts_with('(') && cast.find(')') == Some(cast.len() - 1))
            || !whole(value)
            || !whole(register)
            || self.named_widths.get(ident) != Some(&size)
            || frame_slot_offset(ident) != Some(offset)
            || self.vars.contains_key(ident)
            || self.variable_name(ident).is_some()
            || self.variable_name(register).is_some()
        {
            return None;
        }
        let declared = lines[..copied].iter().position(|line| {
            let mut names = declarators(line).into_iter();
            names.any(|(_, _, name)| name == ident)
        })?;
        let place = offset..offset.checked_add(i64::try_from(size).ok()?)?;
        for (index, line) in lines.iter().enumerate() {
            let mut words = self.slot_words(&line.text);
            // A label may be jumped to from below, and the copy made again.
            if index < copied && index != declared {
                let label = line.text.trim_end().ends_with(':');
                if label || words.any(|(at, _)| place.contains(&at)) {
                    return None;
                }
            } else if words.any(|(at, word)| {
                place.contains(&at) && word != ident && (word != self.stack_pointer || at != offset)
            }) {
                return None;
            }
        }
        let home = Home {
            register: register.to_owned(),
            declared,
            copied,
        };
        Some((ident.to_owned(), home))
    }

    /// Whether the header shows every parameter that has a slot in `homes`.
    /// The slots are parameters of the header then.
    fn enter_homes(&mut self) -> bool {
        let shown = |home: &Home| self.header_registers.contains(&home.register);
        if !self.homes.values().all(shown) {
            return false;
        }
        for (ident, home) in &self.homes {
            let var = self.vars[&home.register].clone();
            self.vars.insert(ident.clone(), var);
            self.header_registers.insert(ident.clone());
        }
        true
    }

    /// The edits that leave out the declarations of the slots in `homes` and
    /// the copies made there. The lines stay, empty, and keep their numbers.
    fn home_edits(&self, lines: &[SourceLine]) -> Vec<(usize, LineEdit)> {
        let cut = |index: usize, start: usize, end: usize| {
            let was = lines[index].text[start..end].trim();
            let edit = LineEdit {
                start,
                end,
                text: String::new(),
                kind: "home",
                was: was.to_owned(),
                declared: None,
            };
            (index, edit)
        };
        let mut edits = Vec::new();
        let mut declared = std::collections::BTreeSet::new();
        for home in self.homes.values() {
            edits.push(cut(home.copied, 0, lines[home.copied].text.len()));
            declared.insert(home.declared);
        }
        for index in declared {
            let names = declarators(&lines[index]);
            let gone = |name: &str| self.homes.contains_key(name);
            let Some(last) = names.iter().rposition(|(_, _, name)| !gone(name)) else {
                edits.push(cut(index, 0, lines[index].text.len()));
                continue;
            };
            for (at, &(start, end, name)) in names.iter().enumerate() {
                if at < last && gone(name) {
                    edits.push(cut(index, start, names[at + 1].0));
                } else if at == last && at + 1 < names.len() {
                    edits.push(cut(index, end, names[names.len() - 1].1));
                }
            }
        }
        edits
    }

    /// The edits that leave out `uint32_t ecx;` where the header shown has a
    /// parameter in this register. The text has the line where its own header
    /// does not take the register and a `push` shows it.
    fn declared_twice(&self, lines: &[SourceLine]) -> Vec<(usize, LineEdit)> {
        const LINE_END: &str = "; /* value at entry, no parameter */";
        let numbered = lines.iter().enumerate();
        let twice = numbered.filter(|(_, line)| {
            let declaration = line.text.strip_suffix(LINE_END);
            let name = declaration.and_then(|text| text.rsplit(' ').next());
            name.is_some_and(|name| self.header_registers.contains(name))
        });
        let edits = twice.map(|(index, line)| {
            let edit = LineEdit {
                start: 0,
                end: line.text.len(),
                text: String::new(),
                kind: "home",
                was: line.text.trim().to_owned(),
                declared: None,
            };
            (index, edit)
        });
        edits.collect()
    }

    /// Note that an applied variable's type produced an edit, so the caller
    /// can tell whether storing it changed anything.
    fn note_used(&mut self, ident: &str) {
        if let Some(var) = self.vars.get(ident)
            && var.applied
        {
            self.used_variables.insert(var.key.clone());
        }
    }

    fn note_frame_object(&mut self, var: &Var) {
        if let Some(name) = &var.name
            && !matches!(var.ty, Ty::Unknown { .. })
        {
            self.frame_objects.insert(name.clone(), var.ty.clone());
        }
    }

    /// Declare the objects of the frame the text names and no line declares:
    /// `lua_Debug ar;` where `&ar` stands for `rsp - 0x78`. The declarations
    /// are in front of the first line of the body, so every line keeps its
    /// number.
    fn declare_frame_objects(&self, lines: &[SourceLine], edits: &mut [Vec<LineEdit>]) {
        if self.frame_objects.is_empty() {
            return;
        }
        let Some((at, _)) = self.own_parameters(lines, false) else {
            return;
        };
        let Some(first) = lines.get(at + 1).filter(|line| line.text.starts_with(' ')) else {
            return;
        };
        let word = |c: char| !c.is_ascii_alphanumeric() && c != '_';
        let names = |text: &str, name: &str| text.split(word).any(|part| part == name);
        // A parameter and the slot the code keeps it in are one variable.
        let header = &edits[at];
        let in_header = |name: &str| match header.is_empty() {
            true => names(&lines[at].text, name),
            false => header.iter().any(|edit| names(&edit.text, name)),
        };
        let mut declared = String::new();
        for (name, ty) in &self.frame_objects {
            let shown = || {
                let mut body = edits[at + 1..].iter().flatten();
                body.any(|edit| names(&edit.text, name))
            };
            if !self.declared_objects.contains(name) && !in_header(name) && shown() {
                declared.push_str(&c::render_for(ty, name, self.abi.pointer_size));
                declared.push_str("; ");
            }
        }
        if !declared.is_empty() {
            let mut start = first.text.len() - first.text.trim_start().len();
            // The word `return` that goes ([`void_returns`]) is blank already.
            let mut gone = edits[at + 1].iter();
            if let Some(edit) = gone.find(|edit| edit.kind == "void_return") {
                start = start.min(edit.start);
            }
            // A line that is left out ([`Context::home_edits`]) has room.
            // Never overwrite non-empty whole-line `"post"` rewrites that start at column 0.
            if let Some(edit) = edits[at + 1]
                .iter_mut()
                .find(|edit| edit.start < start && edit.kind == "home")
            {
                edit.text = format!("{}{}", &first.text[..start], declared.trim_end());
                return;
            }
            edits[at + 1].insert(
                0,
                LineEdit {
                    start,
                    end: start,
                    text: declared,
                    kind: "declaration",
                    was: String::new(),
                    declared: None,
                },
            );
        }
    }

    fn note_used_var(&mut self, var: &Var) {
        if var.applied {
            self.used_variables.insert(var.key.clone());
        }
    }

    fn function_name(&self, address: u64) -> Option<String> {
        if address == self.entry && self.signature_withheld {
            // The stored signature is not shown: its name must not rename
            // the header either, unless a matched debug file gives it. Such
            // a name is a symbol of the binary, evidence of its own that
            // the prototype's types not fitting the text does not weaken
            // (a stripped PDB names a function whose struct layouts it
            // does not have).
            let observed = self
                .set
                .get(store::SIGNATURE, &annotations::address_key(address))
                .is_some_and(|entry| {
                    store::provenance(self.set, &entry.value) == store::DEBUG_INFO
                });
            if !observed {
                return None;
            }
        }
        if self.set.function_name(address).is_some() {
            return None;
        }
        // Names of saved signatures by entry, kept with the set.
        let names = self.set.memo("types.signature_names", || {
            self.set
                .kind(store::SIGNATURE)
                .filter_map(|(key, entry)| {
                    let address = annotations::parse_address_key(key)?;
                    (annotations::address_key(address) == key)
                        .then(|| Some((address, entry.value["name"].as_str()?.to_owned())))
                        .flatten()
                })
                .collect::<HashMap<u64, String>>()
        });
        // Replaces a call-site token: one identifier, never other code.
        names
            .get(&address)
            .map(|name| crate::ident::display(name).into_owned())
    }

    fn note_type(&mut self, ty: &Ty) {
        let mut ty = ty;
        for _ in 0..8 {
            match ty {
                Ty::Pointer { to, .. } => ty = to,
                Ty::Qualified { ty: inner, .. } => ty = inner,
                Ty::Array { of, .. } => ty = of,
                _ => break,
            }
        }
        if let Ty::Named { kind, name } = ty
            && self.used_types.len() < MAX_LISTED
        {
            let source = self
                .resolvers
                .source(*kind, name)
                .unwrap_or_else(|| "undefined".to_owned());
            self.used_types
                .insert(format!("{} {name}", kind.keyword()), source);
        }
    }

    /// The prototype in place of the header line. When its parameter count
    /// agrees with the code's, or the function's own declaration decides
    /// ([`Context::own_declaration`]), the whole prototype is shown. When
    /// not, the parameters both have (the code names its parameters by
    /// argument register, in order) are shown with the declared types and
    /// names, a parameter only the code has keeps its inferred type, and
    /// a parameter only the prototype has is left out; the reply says the
    /// header shows the prototype in part. A function the binary names
    /// (`sub_<entry>` is the name of one it does not) keeps its header
    /// when the counts differ ([`Context::header_types`]).
    fn header(
        &mut self,
        line: &SourceLine,
        name: Option<&str>,
        sig: &Signature,
        declared: Option<&Signature>,
    ) -> Option<LineEdit> {
        let function = line.tokens.iter().find(|token| {
            token.kind == TokenKind::Function
                && token.entity
                    == Some(EntityRef::Address {
                        address: self.entry,
                    })
        })?;
        let mut params = in_order(line);
        params.retain(|token| token.kind == TokenKind::Param);
        let end = line.text.rfind(") {").map(|at| at + 1)?;
        if matches!(self.abi, Abi::WIN32_X86 | Abi::SYSV_I386) {
            self.beside = self.leave_out_beside(line, &mut params, sig);
        }
        // Of the parameters the code may not take, the prototype settles as
        // many as it has more than the code is proven to take.
        let places = &self.code_places.places;
        let mut missing = sig.params.len().saturating_sub(
            params
                .iter()
                .filter(|token| !is_uncertain(&line.text, token.start as usize))
                .count(),
        );
        let mut uncertain = Vec::new();
        params.retain(|token| {
            if !is_uncertain(&line.text, token.start as usize) {
                return true;
            }
            let name = token_text(&line.text, token);
            let settled = if places.is_empty() {
                let open = missing > 0;
                missing = missing.saturating_sub(1);
                open
            } else {
                places.iter().any(|place| Some(place.first) == name)
            };
            if !settled {
                uncertain.push(*token);
            }
            settled
        });
        // `    if (sub_1000(rdi)) {` is a call of the function by itself.
        if line.text.starts_with([' ', '\t'])
            || line.text.starts_with("//")
            || (function.start as usize) > end
        {
            return None;
        }
        // AArch64: the address of the result stands in front of the
        // parameters (`decompile::result_addresses`), and a declaration does
        // not state it. If the declared result is no struct, the inferred header
        // stays: equal counts would be an accident, and every name one register
        // off.
        let mut address = None;
        let mut inferred = None;
        let mut beside = None;
        if params
            .first()
            .and_then(|first| token_text(&line.text, first))
            == Some(RESULT_REGISTER)
        {
            let x8 = self.vars.get(RESULT_REGISTER);
            let x8 = x8.filter(|x8| !x8.applied && x8.name.as_deref() == Some(RESULT_ADDRESS))?;
            if let Ty::Unknown { reason, .. } = &x8.ty {
                let start = params[0].start as usize;
                let open = line.text.get(..start)?.rfind('(')?;
                let ty = line.text.get(open + 1..start)?.to_owned();
                inferred = Some((ty, reason.clone()));
            }
            // The body can return what X0 holds as well.
            let result = line.text.get(..function.start as usize)?.trim_start();
            beside = (result.trim_end() != "void").then(|| result.to_owned());
            address = Some(x8.ty.clone());
            params.remove(0);
        }
        let with_address = address.is_some();
        let declared_address = with_address && inferred.is_none();
        // Only the i386 ELF entry-word layer marks the first stack word
        // with both an assumed type and an assumed parameter token. Check
        // the stored header here, since load_signature can be memoized on
        // a page with no header. Even equal counts do not map these words
        // to parameters, and a prototype would leave the body names unbound.
        use crate::decompile::origin::{Basis, EMPTY_ORIGIN};
        // (Of the debug data [`Context::note_undeclared`] says it.)
        if self.abi == Abi::SYSV_I386
            && self.declaration != Declaration::DebugInfo
            && self.code_places.places.is_empty()
            && let Some(first) = params.first()
            && first.basis == Basis::Assumed
            && first.origin == EMPTY_ORIGIN
            && token_text(&line.text, first) == Some("stack_4")
            && line.tokens.iter().any(|ty| {
                ty.kind == TokenKind::Type
                    && ty.basis == Basis::Assumed
                    && ty.origin == EMPTY_ORIGIN
                    && ty.start.checked_add(u32::from(ty.len) + 1) == Some(first.start)
                    && token_text(&line.text, ty) == Some("uint32_t")
            })
        {
            self.signature_withheld = true;
            return None;
        }
        if self.native_arm_names
            && (function.origin != EMPTY_ORIGIN
                || line.text.get(..function.start as usize)?.contains('('))
        {
            // A condition containing a recursive call can also end in `) {`.
            return None;
        }
        let original = token_text(&line.text, function)?;
        let shown = self
            .set
            .function_name(self.entry)
            .or(name)
            .map(|name| crate::ident::display(name).into_owned())
            .unwrap_or_else(|| original.to_owned());
        let registers = self.registers;
        if self.native_arm_names
            && (params.is_empty()
                || params.iter().any(|token| {
                    token_text(&line.text, token).is_none_or(|name| !registers.contains(&name))
                }))
        {
            // A page containing only the header cannot prove the width
            // of a later access. Compare the complete declaration using
            // the stored names before replacing any of them.
            let start = line.text.len() - line.text.trim_start().len();
            let was = line.text.get(start..end)?;
            let settled = without_parameters(line, &uncertain).replace(UNCERTAIN, "");
            let mut expected = safe_signature(sig);
            for ((param, _), binding) in expected.params.iter_mut().zip(&self.arm_names) {
                *param = binding.register.to_owned();
            }
            if params.len() != self.arm_names.len()
                || params
                    .iter()
                    .zip(&self.arm_names)
                    .any(|(token, binding)| token_text(&line.text, token) != Some(binding.register))
                || Some(c::render_signature(original, &expected).as_str())
                    != settled
                        .get(start..)
                        .and_then(|text| text.strip_suffix(" {"))
            {
                self.header_partial = Some(
                    "the stored AAPCS32 return type, parameters or register order differ from the prototype, so only matching names are shown".into()
                );
                return None;
            }
            for ((param, _), binding) in expected.params.iter_mut().zip(&self.arm_names) {
                param.clone_from(&binding.shown);
            }
            if !uncertain.is_empty() {
                self.own_declaration(line, &uncertain, sig, true);
            }
            return Some(LineEdit {
                start,
                end,
                text: c::render_signature(&shown, &expected),
                kind: "signature",
                was: was.to_owned(),
                declared: None,
            });
        }
        let mut covered = params.len().min(sig.params.len());
        let mut counts_agree = params.len() == sig.params.len();
        let mut registers = registers;
        let mut in_registers = params.len();
        let matched: Vec<&str> = self
            .code_places
            .places
            .iter()
            .map(|place| place.first)
            .collect();
        if !matched.is_empty() {
            registers = &matched;
            in_registers = matched.len();
            covered = matched.len();
            counts_agree = true;
        } else if self.code_places.unsettled.is_some() {
            // [`Context::note_undeclared`] says what is missing.
            covered = sig.params.len();
            counts_agree = true;
        } else if self.this_in_ecx(sig) {
            // The body names the others by their place on the stack. With as
            // many of them as the prototype has, the header is still the
            // prototype, and [`Context::note_undeclared`] says which names
            // of the body it does not declare.
            registers = &["ecx"];
            in_registers = params.len().min(1);
            covered = in_registers;
        }
        if counts_agree {
            // A marked register the prototype has a parameter in is that one.
            uncertain.retain(|token| {
                token_text(&line.text, token).is_none_or(|name| !self.vars.contains_key(name))
            });
        }
        // The debug data of the file and a prototype somebody declared settle
        // the other marked ones; one of another tool leaves them here.
        let settles = self.declaration != Declaration::Other;
        let mut checked = Vec::new();
        // 32-bit x86 code: [`Context::note_undeclared`].
        if !counts_agree || self.abi == Abi::AAPCS32 || self.abi.pointer_size == 8 {
            checked.clone_from(&params);
        }
        if settles {
            checked.extend(&uncertain);
        }
        // Where the place of the result is not known,
        // [`Context::note_undeclared`] names them.
        if counts_agree && self.code_places.unsettled.is_some()
            || self.own_declaration(line, &checked, sig, counts_agree)
        {
            covered = sig.params.len();
            counts_agree = true;
            if settles {
                uncertain.clear();
            }
        }
        if !counts_agree {
            // The k-th parameter the code shows is the k-th argument
            // register, and the k-th parameter of the prototype is passed
            // there only when every one before it is an integer one.
            let in_order = params[..in_registers]
                .iter()
                .enumerate()
                .all(|(index, token)| {
                    registers.get(index).is_some_and(|register| {
                        token_text(&line.text, token) == Some(*register)
                            && (index >= covered || self.vars.contains_key(*register))
                            && (token.start as usize) < end
                    })
                });
            let integers = sig.params[..covered]
                .iter()
                .all(|(_, ty)| integer_class(ty, &self.abi, &self.resolvers, 0));
            let returns_function = sig.ret.as_ref().is_some_and(|ret| {
                matches!(self.strip(ret), Ty::Pointer { ref to, .. } if matches!(self.strip(to), Ty::Function(_)))
            });
            // A function the binary names keeps its header unless the
            // prototype itself comes from observed debug info (DWARF/PDB)
            // of this binary: inferred extra registers are trimmed cleanly.
            let unnamed = token_text(&line.text, function)
                .is_some_and(|text| text == format!("sub_{:x}", self.entry));
            let debug_info = self.declaration == Declaration::DebugInfo;
            if !in_order
                || !integers
                || sig.variadic
                || returns_function
                || (!unnamed && !debug_info)
            {
                return None;
            }
        }
        // Parameter names as the body shows them. A parameter the
        // prototype leaves unnamed (a decorated C++ name states no names)
        // is printed as the body refers to it, its register.
        let mut shown_sig = sig.clone();
        // An address the caller passed is not always returned as well.
        if declared.is_some_and(|declared| declared.ret != sig.ret)
            && line.text.get(..function.start as usize)?.trim() == "void"
        {
            shown_sig.ret = None;
        }
        if !counts_agree {
            shown_sig.params.truncate(covered);
        } else if let Some(declared) = declared
            && declared.ret.is_some()
            && !sig.params.iter().any(|(param, _)| param == RESULT_ADDRESS)
        {
            // The address of the result is a parameter of the code that this
            // header does not have.
            shown_sig.ret.clone_from(&declared.ret);
        }
        let mut wide = Vec::new();
        for (index, (param, ty)) in shown_sig.params.iter_mut().enumerate() {
            if let Some(&Some(register)) = self.places.get(index)
                && self.vars.get(register).is_some_and(|var| {
                    var.name.as_deref() == Some(param.as_str())
                        || (param.is_empty() && var.name.is_none())
                })
            {
                *param = self.display(register);
                if let Some(stored) = self.wide.get(register) {
                    wide.push(format!(
                        "{param} is declared `{}`, and the code uses more of its register, so the header shows `{}`",
                        c::render(&safe_ty(ty), ""),
                        c::render(stored, "")
                    ));
                    *ty = stored.clone();
                } else if self.text_typed.contains_key(register) {
                    // `uint32_t rdi[4]`: not all of it stands before the name.
                    let stored = StoredText(self)
                        .name(register)
                        .filter(|ty| !matches!(ty, Ty::Array { .. }));
                    if let Some(stored) = stored {
                        if let Some(kept) = self.text_typed.get_mut(register) {
                            let size = self.abi.pointer_size;
                            let pointer =
                                matches!(&stored, Ty::Pointer { size: s, .. } if *s == size);
                            kept.open = kept.open.take().filter(|_| pointer);
                        }
                        *ty = stored;
                        continue;
                    }
                    if let Some(kept) = self.text_typed.get_mut(register) {
                        kept.unread = true;
                    }
                }
            }
            self.note_type(ty);
        }
        let result_name = self.display(RESULT_REGISTER);
        if let Some(ty) = address {
            self.note_type(&ty);
            shown_sig.ret = None;
            if inferred.is_none() {
                shown_sig.params.insert(0, (result_name.clone(), ty));
            }
        }
        // Every name in the prototype is printed as code.
        let shown_sig = safe_signature(&shown_sig);
        let mut text = c::render_signature_for(&shown, &shown_sig, self.abi.pointer_size);
        let own: &[_] = if counts_agree {
            &[]
        } else {
            &params[covered..]
        };
        if !counts_agree || (!uncertain.is_empty() && !sig.variadic) {
            // The parameters only the code has, as it prints them.
            let mut extra = Vec::new();
            for token in own.iter().chain(&uncertain) {
                let start = token.start as usize;
                let token_end = start + usize::from(token.len);
                let register = token_text(&line.text, token)?;
                let before = line.text.get(..start)?;
                let cut = before.rfind(['(', ','])? + 1;
                let ty = line.text.get(cut..start)?.trim();
                if ty.is_empty() || token_end > end {
                    return None;
                }
                let separator = if ty.ends_with('*') { "" } else { " " };
                extra.push(format!("{ty}{separator}{}", self.display(register)));
            }
            let open = text.rfind('(')?;
            if !text.ends_with(')') {
                return None;
            }
            let mut list: Vec<String> = Vec::new();
            if covered > 0 || declared_address {
                list.push(text[open + 1..text.len() - 1].to_owned());
            }
            list.extend(extra);
            text = format!("{}({})", &text[..open], list.join(", "));
        }
        if !counts_agree {
            let missing: Vec<String> = sig.params[covered..]
                .iter()
                .enumerate()
                .map(|(index, (param, _))| {
                    if param.is_empty() {
                        format!("#{}", covered + index + 1)
                    } else {
                        crate::ident::display(param).into_owned()
                    }
                })
                .collect();
            let mut reason = format!(
                "the applied prototype has {} parameter{}, the code uses {}",
                sig.params.len(),
                if sig.params.len() == 1 { "" } else { "s" },
                params.len()
            );
            if params.len() > covered {
                reason.push_str(&format!(
                    "; the header shows the declared types of the first {covered} and the inferred types of the rest"
                ));
            } else {
                reason.push_str(&format!(
                    "; the header shows the {covered} the code uses, and {} {} not shown",
                    missing.join(", "),
                    if missing.len() == 1 { "is" } else { "are" }
                ));
            }
            wide.insert(0, reason);
        }
        if !wide.is_empty() {
            // [`Context::own_declaration`] may have said something already.
            let before = self.header_partial.take();
            wide.splice(..0, before);
            self.header_partial = Some(wide.join("; "));
        }
        let mut also = Vec::new();
        if let Some((ty, reason)) = inferred {
            let open = text.find(&format!("{shown}("))? + shown.len() + 1;
            let rest = match text.get(open..text.len() - 1)? {
                "" | "void" => String::new(),
                rest => format!(", {rest}"),
            };
            text = format!("{}{ty}{result_name}{rest})", &text[..open]);
            also.push(format!(
                "the header shows the inferred type of {result_name}: {reason}"
            ));
        }
        if let Some(result) = beside {
            text = format!("{result}{}", text.strip_prefix("void ")?);
            also.push("the code returns a value beside the result in memory, which the prototype does not have, and the header shows its inferred type".to_owned());
        }
        if !also.is_empty() {
            also.splice(0..0, self.header_partial.take());
            self.header_partial = Some(also.join("; "));
        }
        self.shown_result = shown_sig.ret.clone();
        // With all of the prototype, the header has those on the stack too.
        let (passed, on_stack) = match counts_agree {
            true => (registers.len(), self.places.as_slice()),
            false => (covered, &[][..]),
        };
        self.header_registers = registers
            .iter()
            .take(passed)
            .chain(on_stack.iter().flatten())
            .chain(declared_address.then_some(&RESULT_REGISTER))
            .filter(|register| self.vars.get(**register).is_some_and(|var| !var.applied))
            .filter(|register| {
                !self.wide.contains_key(**register) && !self.text_typed.contains_key(**register)
            })
            .map(|register| (*register).to_owned())
            .collect();
        let start = line.text.len() - line.text.trim_start().len();
        Some(LineEdit {
            start,
            end,
            text,
            kind: "signature",
            was: line.text[start..end].to_owned(),
            declared: None,
        })
    }

    /// Take the registers a function of 32-bit x86 code reads beside its
    /// arguments out of `params`, those of its own header, and return their
    /// names. In ecx and edx alone the code does not say which they are: they
    /// are none where the declared convention passes nothing there and the
    /// others are as many as `sig` has.
    fn leave_out_beside(
        &self,
        line: &SourceLine,
        params: &mut Vec<&crate::decompile::tokens::Token>,
        sig: &Signature,
    ) -> std::collections::BTreeSet<String> {
        let name = |token: &&crate::decompile::tokens::Token| {
            token_text(&line.text, token).unwrap_or_default()
        };
        let names: Vec<&str> = params.iter().map(name).collect();
        let mut beside = params.split_off(x86_arguments(&names));
        if self.code_places.places.is_empty() && self.code_places.unsettled.is_none() {
            let registers = params
                .iter()
                .take_while(|token| !name(token).starts_with("stack_"))
                .count();
            let passed = match sig.calling_convention.as_deref() {
                Some("fastcall") => 2,
                _ => usize::from(self.this_in_ecx(sig)),
            };
            if registers > passed && params.len() == sig.params.len() + registers - passed {
                beside.extend(params.drain(passed..registers));
            }
        }
        beside.iter().map(|token| name(token).to_owned()).collect()
    }

    /// Whether `line` is the header of the function itself. A call of itself
    /// in a condition also ends in `) {`.
    fn is_header(&self, line: &SourceLine) -> bool {
        // `/*double*/ uint64_t f(` is a header as well.
        line.text.trim_end().ends_with(") {")
            && !line.text.starts_with(' ')
            && !line.text.starts_with("//")
            && line.tokens.iter().any(|token| {
                token.kind == TokenKind::Function
                    && token.entity
                        == Some(EntityRef::Address {
                            address: self.entry,
                        })
            })
    }

    /// Whether `sig` is the header of a function whose code takes another
    /// number of parameters, `params` of `header`. C allows a parameter that
    /// the code does not use. A register it uses beside those of the
    /// prototype is most often one a call with inferred arguments would get.
    /// So the debug data of the file decides, and a prototype somebody
    /// declared unless the code does more with such a register, or
    /// `decided`: the numbers agree. The reply names them, in 32-bit ARM code
    /// also where the numbers agree: a parameter that is no integer of one
    /// register keeps their names. An argument the text marks, and whose
    /// register the header of the code marks too, is left out instead: after
    /// the declaration the register holds nothing at the entry.
    fn own_declaration(
        &mut self,
        header: &SourceLine,
        params: &[&crate::decompile::tokens::Token],
        sig: &Signature,
        decided: bool,
    ) -> bool {
        if !decided && self.declaration == Declaration::Other {
            return false;
        }
        let mut names: Vec<&str> = params
            .iter()
            .filter_map(|token| token_text(&header.text, token))
            .collect();
        names.retain(|name| !self.arm.words.contains_key(*name));
        let named = names.iter().all(|name| self.vars.contains_key(*name));
        if decided && named && self.arm.reason.is_none() {
            return true;
        }
        let known = self.held_registers(sig).filter(|_| !self.go);
        let not_passed = self.not_passed(header, params, known.as_ref());
        // By register: handed on at most, for a parameter whose name the
        // body does not have, and all others.
        let (mut handed_on, mut passed) = (Vec::new(), Vec::new());
        let (mut used, mut unknown) = (Vec::new(), Vec::new());
        // How often the body has each, and whether it only hands it on.
        let mut uses: HashMap<&str, (usize, bool)> = names
            .iter()
            .filter(|name| !self.vars.contains_key(**name) && !not_passed.contains(**name))
            .map(|name| (*name, (0, true)))
            .collect();
        for line in self.lines.iter().filter(|line| line.text != header.text) {
            let mut arguments = None;
            for token in line.tokens.iter().filter(|t| t.kind == TokenKind::Param) {
                let name = token_text(&line.text, token).unwrap_or_default();
                let Some((count, handed_on)) = uses.get_mut(name) else {
                    continue;
                };
                *count += 1;
                if *handed_on {
                    let arguments = arguments.get_or_insert_with(|| inferred_arguments(&line.text));
                    let start = token.start as usize;
                    *handed_on = whole_argument(&line.text, arguments, start, start + name.len());
                }
            }
        }
        for name in &names {
            let Some(&(uses, only_handed_on)) = uses.get(name) else {
                continue;
            };
            let mut place = known.as_ref().and_then(|known| known.get(*name));
            if place.is_none() && name.starts_with("stack_") {
                place = Some(&Held::Unknown);
            }
            let shown = self.display(name);
            match (uses, place) {
                (0, _) => {}
                (_, Some(&(Held::Parameter(index) | Held::Address(index)))) => {
                    let what = match place {
                        Some(Held::Address(_)) => "the address of ",
                        _ => "",
                    };
                    let (param, _) = &sig.params[index];
                    if param.is_empty() {
                        passed.push(format!("{shown} for {what}parameter {}", index + 1));
                    } else {
                        passed.push(format!(
                            "{shown} for {what}{}",
                            crate::ident::display(param)
                        ));
                    }
                }
                (_, Some(Held::Unknown)) => unknown.push(shown),
                (_, None) if known.is_none() => unknown.push(shown),
                (_, None) if only_handed_on => handed_on.push(*name),
                (_, None) => used.push(shown),
            }
        }
        if !decided
            && self.declaration == Declaration::Declared
            && !(used.is_empty() && unknown.is_empty())
        {
            return false;
        }
        self.not_passed = not_passed;
        // [`Context::note_undeclared`] names the ones of 32-bit x86 code.
        if matches!(self.abi, Abi::WIN32_X86 | Abi::SYSV_I386) {
            return true;
        }
        let mut reasons = Vec::new();
        for (names, place) in [
            (used, "the prototype has no parameter there"),
            (
                unknown,
                "which parameter of the prototype each one is, is not known",
            ),
        ] {
            if !names.is_empty() {
                reasons.push(format!(
                    "the text uses {}, which the header does not declare: {place}",
                    names.join(", ")
                ));
            }
        }
        if !passed.is_empty() {
            let pushed = passed.iter().all(|name| name.starts_with("stack_"));
            reasons.push(format!(
                "the text uses {}, and the header does not declare the {}",
                passed.join(", "),
                if pushed { "stack word" } else { "register" }
            ));
        }
        if !handed_on.is_empty() {
            let them = if handed_on.len() == 1 { "it" } else { "them" };
            let shown: Vec<String> = handed_on.iter().map(|name| self.display(name)).collect();
            reasons.push(format!(
                "the text hands on {} to calls whose arguments are inferred; the prototype has no parameter there, and the calls may not take {them}",
                shown.join(", "),
            ));
        }
        reasons.extend(self.arm.reason.clone());
        // What was found with the prototype still holds.
        let before = self.header_partial.take();
        reasons.splice(..0, before);
        self.header_partial = (!reasons.is_empty()).then(|| reasons.join("; "));
        self.handed_on = handed_on.into_iter().map(str::to_owned).collect();
        true
    }

    /// Of the parameters `params` of `header` those the header marks, `known`
    /// has no parameter for, and the text only has as marked arguments at the
    /// end of a list. In front of an argument that stays, one stays too: it
    /// keeps the position. On System V x86-64 a call that is not passed a
    /// register is passed none of those behind it either. None where the
    /// declaration may be that of another copy of the function
    /// ([`Context::own_copy`]), as one made for some of its calls.
    fn not_passed(
        &self,
        header: &SourceLine,
        params: &[&crate::decompile::tokens::Token],
        known: Option<&BTreeMap<String, Held>>,
    ) -> std::collections::BTreeSet<String> {
        let changed = header
            .tokens
            .iter()
            .find(|token| token.kind == TokenKind::Function)
            .and_then(|token| token_text(&header.text, token))
            .is_none_or(changes_parameters);
        if changed || !self.own_copy {
            return std::collections::BTreeSet::new();
        }
        let mut found: std::collections::BTreeSet<String> = params
            .iter()
            .filter(|token| is_uncertain(&header.text, token.start as usize))
            .filter_map(|token| token_text(&header.text, token))
            .filter(|name| known.is_some_and(|known| !known.contains_key(*name)))
            .filter(|name| !self.vars.contains_key(*name))
            .map(str::to_owned)
            .collect();
        // One that stays keeps those in front of it.
        while !found.is_empty() {
            let kept = self.lines.iter().find_map(|line| {
                let mut arguments = None;
                line.tokens.iter().find_map(|token| {
                    let name = token_text(&line.text, token)?;
                    if line.text == header.text
                        || token.kind != TokenKind::Param
                        || !found.contains(name)
                    {
                        return None;
                    }
                    let start = token.start as usize;
                    let end = start + name.len();
                    let arguments = arguments.get_or_insert_with(|| inferred_arguments(&line.text));
                    let removed = whole_argument(&line.text, arguments, start, end)
                        && marked_tail(&line.text, start, end).is_some_and(|(tail, _)| {
                            self.abi == Abi::SYSV_X86_64
                                || tail.iter().all(|name| found.contains(*name))
                        });
                    (!removed).then(|| name.to_owned())
                })
            });
            match kept {
                Some(name) => found.remove(&name),
                None => break,
            };
        }
        found
    }

    /// Whether a declaration of a function has this name. A call of a
    /// function without a declaration can be one of an exported function of
    /// the same file then, and the binary is asked. The names are kept as
    /// hashes: where two are the same, it is asked for nothing.
    fn may_be_exported(&self, name: &str) -> bool {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
        let hash = |name: &str| BuildHasherDefault::<DefaultHasher>::default().hash_one(name);
        if self.abi.name.starts_with("win") {
            return false;
        }
        let names = self.set.memo("types.declared_names", || {
            let mut names = std::collections::HashSet::new();
            for (_, entry) in self.set.kind(store::SIGNATURE) {
                for key in ["name", "linkage_name"] {
                    if let Some(name) = entry.value[key].as_str() {
                        names.insert(hash(&crate::ident::display(name)));
                    }
                }
            }
            names
        });
        names.contains(&hash(name))
    }

    /// What the function at `address` takes, when somebody who has read its
    /// source states a prototype and every parameter of it has a register of
    /// its own. `name` is the one the text has for it.
    #[inline(never)]
    fn taken_by(&self, address: u64, name: &str) -> Option<Callee> {
        let copy = changes_parameters(name);
        if address == self.entry && self.signature_withheld || copy && !reduces_parameters(name) {
            return None;
        }
        let key = annotations::address_key(address);
        let entry = self.set.get(store::SIGNATURE, &key)?;
        let value = store::unpack(&entry.value);
        let declared = store::signature_from_json(&value).ok()?;
        let source = store::provenance(self.set, &entry.value);
        let linkage = value["linkage_name"].as_str().unwrap_or_default();
        let rows = value["params"].as_array().map_or(&[][..], Vec::as_slice);
        let changed = |row: &Value| row["location"]["complex"] == NOT_PASSED;
        // The decorated name of this very address, and of every other name
        // the linker has for it.
        let decorated = self.abi.name == "win64"
            && value["public"] == true
            && value["prototype"] == store::PROTOTYPE_DECORATED_NAME;
        let described = || decorated || self.describes(&value, &declared);
        if !(source == store::DECLARED || source == store::DEBUG_INFO && described())
            || declared.variadic
            || value["language"] == "rust"
            || value["language"] == store::GO
            || source == store::DEBUG_INFO && names_rust(linkage)
            || value[store::REORDERED] == true
            || self.from_pdb(&value) && matches!(declared.ret(), Ty::Unknown { .. })
            || rows.iter().any(changed)
        {
            return None;
        }
        let placed = |row: &Value| {
            let at = &row["location"];
            self.entry_register(at).is_some() || at["offset"].is_i64()
        };
        // The code can be a copy that is passed less.
        let copied = source == store::DEBUG_INFO
            && !decorated
            && !own_symbol(&value, name)
            && !rows.iter().all(placed);
        // GCC leaves parameters out of a copy, or passes what one points to
        // instead of it. Neither has happened where each one of the original
        // is in a register at the entry.
        let received = |row: &Value| self.entry_register(&row["location"]).is_some();
        let reduced = copy && !(source == store::DEBUG_INFO && rows.iter().all(received));
        if reduced && name.split(['.', '_']).any(|part| part == "isra") {
            return None;
        }
        let received = self.receive(&value, &declared, &[], None).ok()?;
        // The helpers of the run-time ABI are called with the core registers
        // in every file.
        let arm = self.abi == Abi::AAPCS32;
        if received.code.unsettled.is_some()
            || received.maybe_address
            || arm && name.starts_with("__aeabi_")
        {
            return None;
        }
        let unplaced = |whole| self.unplaced(&received.signature, whole);
        if copied || reduced {
            return unplaced(false);
        }
        let mut held = if arm {
            self.arm_registers(&received.signature, self.arm.file)
        } else {
            match self.held_registers(&received.signature) {
                Some(held) => held,
                None => return unplaced(true),
            }
        };
        let integers = if arm {
            arm_core()
        } else {
            store::argument_registers(&self.abi)
        };
        if arm {
            // One register has several names there.
            held.retain(|name, _| name.starts_with("arm_r") || name.starts_with("arm_s"));
        }
        let of = |index| {
            let one = [Held::Parameter(index), Held::Address(index)];
            held.values().any(|holds| one.contains(holds))
        };
        let on_stack = |name: &String| name.starts_with("stack_");
        if held.values().any(|holds| *holds == Held::Unknown) {
            return None;
        }
        if held.keys().any(on_stack) || !(0..received.signature.params.len()).all(of) {
            return unplaced(true);
        }
        let count = received.signature.params.len();
        // How many registers of integers and of numbers each parameter has.
        let has = |index: usize| {
            let of_it = held
                .iter()
                .filter(|(_, holds)| **holds == Held::Parameter(index));
            let (integer, number): (Vec<_>, Vec<_>) =
                of_it.partition(|(name, _)| integers.contains(&name.as_str()));
            (integer.len(), number.len())
        };
        let each: Vec<_> = (0..count).map(has).collect();
        // Neither the address of the result nor an object is added.
        let as_written = count == declared.params.len();
        let through_x8 = self.returned_through_x8(&declared.ret());
        if self.abi.name == "win64" {
            let (mut numbers, mut wide) = (0, 0);
            for (index, (_, number)) in each.iter().enumerate() {
                let size = self.number_size(&received.signature.params[index].1);
                numbers |= u32::from(*number > 0) << index;
                wide |= u32::from(size == Some(8)) << index;
            }
            return Some(Callee {
                taken: Taken::Positions { count, numbers },
                exact: as_written && !each.contains(&(0, 0)),
                order: Vec::new(),
                wide,
                through_x8,
                second_empty: Some(false),
            });
        }
        // An argument of eight bytes can leave a register of ARM code out.
        let last = integers.iter().rposition(|name| held.contains_key(*name));
        let taken = last.map_or(0, |last| last + 1);
        // Behind the last register the rest of a structure is on the stack.
        let split = |index: usize| {
            let words = each[index].0;
            let value = self.arm_value(&received.signature.params[index].1);
            words > 0 && value.is_none_or(|value| value.words != words)
        };
        if arm && taken == integers.len() && (0..count).any(split) {
            return unplaced(true);
        }
        let numbers: std::collections::BTreeSet<usize> = held
            .iter()
            .filter(|(name, _)| !integers.contains(&name.as_str()))
            .filter_map(|(_, holds)| match holds {
                Held::Parameter(index) | Held::Address(index) => Some(*index),
                Held::Unknown => None,
            })
            .collect();
        // The text lists the integers first, then the numbers by register.
        let place = |index: usize| match each[index] {
            (1, 0) => Some((0, index as u32)),
            (0, 1..) => {
                self.number_size(&received.signature.params[index].1)?;
                let of_it = held
                    .iter()
                    .filter(|(_, holds)| **holds == Held::Parameter(index));
                let registers = of_it.filter_map(|(name, _)| {
                    let digits = name.trim_start_matches(|c: char| !c.is_ascii_digit());
                    digits.parse::<u32>().ok()
                });
                Some((1, registers.min()?))
            }
            _ => None,
        };
        let places: Option<Vec<_>> = (0..count).map(place).collect();
        let places = places.filter(|_| as_written);
        let exact = places.is_some() && each.iter().filter(|one| one.0 == 1).count() == taken;
        let (mut order, mut wide) = (Vec::new(), 0);
        if let Some(places) = places.filter(|_| exact) {
            let mut list: Vec<usize> = (0..count).collect();
            list.sort_by_key(|&index| places[index]);
            for (at, &index) in list[taken..].iter().enumerate() {
                let size = self.number_size(&received.signature.params[index].1);
                wide |= u32::from(size == Some(8)) << at;
            }
            if !list.is_sorted() {
                order = vec![0; count];
                for (at, index) in list.into_iter().enumerate() {
                    order[index] = at as u8;
                }
            }
        }
        let second_empty = arm && taken > 2 && !held.contains_key(integers[1]);
        // Only a file of version 5 of the EABI says how it passes numbers.
        let second_empty = (!second_empty || self.arm.file.is_some()).then_some(second_empty);
        Some(Callee {
            taken: Taken::Registers {
                integers: taken,
                numbers: numbers.len(),
                // One can be in what an earlier one left free.
                in_order: !arm,
            },
            exact,
            order,
            wide,
            through_x8,
            second_empty,
        })
    }

    /// What a declaration still says where not each argument has a certain
    /// place in the list: which of the first ones are numbers. None where
    /// numbers have no registers of their own, and where there is none.
    fn unplaced(&self, signature: &Signature, whole: bool) -> Option<Callee> {
        let sysv = match self.abi.name {
            "sysv-x86_64" => true,
            "aapcs64" | "apple-arm64" | "win64-arm64" => false,
            "aapcs32" if self.arm.file == Some(true) => false,
            _ => return None,
        };
        // How many arguments of the text a parameter is, and of which kind.
        let kind = |ty: &Ty| {
            let ty = self.strip(ty);
            let word = u64::from(self.abi.pointer_size);
            match ty {
                Ty::Pointer { .. } | Ty::Array { .. } | Ty::Function(_) => Some((0, 1)),
                Ty::Base {
                    encoding: Encoding::Other,
                    ..
                }
                | Ty::Unknown { .. } => None,
                Ty::Base {
                    encoding: Encoding::Float,
                    ..
                }
                | Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                } => {
                    let (count, words) = self.equal_floats(&ty, 0)??;
                    // Two of four bytes share one register there.
                    let halves = if sysv { count * words } else { 2 * count };
                    let most = if sysv { 4 } else { 8 };
                    (halves <= most).then_some((1, halves.div_ceil(2)))
                }
                _ => (self.size_of(&ty)? <= word).then_some((0, 1)),
            }
        };
        let mut order = Vec::new();
        for (_, ty) in &signature.params {
            match kind(ty) {
                Some((kind, count)) => order.extend((0..count).map(|_| kind)),
                None if !whole => return None,
                None => break,
            }
        }
        order.contains(&1).then_some(Callee {
            taken: Taken::Unplaced { whole },
            exact: false,
            order,
            wide: 0,
            through_x8: false,
            second_empty: Some(false),
        })
    }

    /// Whether an entry of a debug file states a prototype. A public symbol
    /// of a PDB has only a mangled name. And an import of an earlier version
    /// stored `void f(void)` also for a function of a DWARF unit that
    /// describes no types.
    fn describes(&self, value: &Value, declared: &Signature) -> bool {
        value["public"].is_null()
            && (declared.ret.is_some()
                || !declared.params.is_empty()
                || value[store::DESCRIBED] == true
                || self.from_pdb(value))
    }

    /// The registers the calling convention passes the parameters of `sig`
    /// in, as the text names them. None where the type of a parameter leaves
    /// its register open.
    fn held_registers(&self, sig: &Signature) -> Option<BTreeMap<String, Held>> {
        let positional = self.abi.name == "win64";
        let (integers, vectors) = match self.abi.name {
            "aapcs32" => return self.arm.held.clone(),
            "sysv-x86_64" | "aapcs64" | "apple-arm64" | "win64-arm64" => {
                (store::argument_registers(&self.abi), 8)
            }
            "win64" => (store::argument_registers(&self.abi), 0),
            _ => return None,
        };
        let vector_name = if integers[0] == "x0" { "v" } else { "xmm" };
        let mut passed = BTreeMap::new();
        let (mut next, mut vector) = (0usize, 0usize);
        for (index, (_, ty)) in sig.params.iter().enumerate() {
            let ty = self.strip(ty);
            let float = matches!(
                ty,
                Ty::Base {
                    encoding: Encoding::Float,
                    ..
                }
            );
            if positional {
                // One place for each, also for the address of a larger one.
                if let Some(name) = integers.get(index) {
                    if float || sig.variadic {
                        passed.insert(format!("xmm{index}"), Held::Parameter(index));
                    }
                    if !float || sig.variadic {
                        passed.insert((*name).to_owned(), Held::Parameter(index));
                    }
                }
                continue;
            }
            let size = match ty {
                Ty::Pointer { .. } | Ty::Array { .. } | Ty::Function(_) => {
                    u64::from(self.abi.pointer_size)
                }
                Ty::Base {
                    encoding: Encoding::Other,
                    ..
                } => return None,
                Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                } => {
                    // AArch64 passes one of more than 16 bytes by its
                    // address, but for up to four equal floating-point ones.
                    let large = vector_name == "v" && self.size_of(&ty)? > 16;
                    let floats = self.equal_floats(&ty, 0)?;
                    if !large || floats.is_some_and(|(count, _)| count <= 4) {
                        return None;
                    }
                    if let Some(name) = integers.get(next) {
                        passed.insert((*name).to_owned(), Held::Address(index));
                    }
                    next += 1;
                    continue;
                }
                _ => self.size_of(&ty)?,
            };
            if float && size > 8 && vector_name == "xmm" {
                // An 80-bit `long double` comes on the stack.
                continue;
            }
            if float {
                if vector < vectors {
                    passed.insert(format!("{vector_name}{vector}"), Held::Parameter(index));
                }
                vector += 1;
                continue;
            }
            if size > u64::from(self.abi.pointer_size) {
                return None;
            }
            if let Some(name) = integers.get(next) {
                passed.insert((*name).to_owned(), Held::Parameter(index));
            }
            next += 1;
        }
        for (index, word) in self.stack_words(sig).into_iter().enumerate() {
            if let Some(word) = word {
                passed.insert(word.to_owned(), Held::Parameter(index));
            }
        }
        Some(passed)
    }

    /// What the argument registers of 32-bit ARM code hold for `signature`,
    /// by its procedure call standard (AAPCS32). `hard` says whether
    /// floating-point values have registers of their own; where that is not
    /// known, only what is the same both ways.
    #[inline(never)]
    fn arm_registers(&self, signature: &Signature, hard: Option<bool>) -> BTreeMap<String, Held> {
        let core = arm_core();
        // A variadic function gets them like integers in either case.
        let Some(hard) = hard.map(|hard| hard && !signature.variadic) else {
            let soft = self.arm_registers(signature, Some(false));
            let mut held = self.arm_registers(signature, Some(true));
            for name in core {
                if held.get(*name) != soft.get(*name) {
                    held.insert((*name).to_owned(), Held::Unknown);
                }
            }
            return held;
        };
        let mut held = BTreeMap::new();
        let mut put = |name: String, holds: Held| {
            let at = held.entry(name).or_insert(holds);
            if *at != holds {
                *at = Held::Unknown;
            }
        };
        let float_names = |single: usize| {
            [("s", 1), ("d", 2), ("q", 4)]
                .map(|(name, words)| format!("arm_{name}{}", single / words))
        };
        // The next core register, and the single ones that are taken. Behind
        // the first value on the stack none is split between the two.
        let (mut next, mut pushed) = (0, false);
        let mut singles = [false; 16];
        for (index, (_, ty)) in signature.params.iter().enumerate() {
            let holds = match self.aggregate(ty).map(|class| self.arm_passed(&class)) {
                Some(Passed::Reference) => Held::Address(index),
                _ => Held::Parameter(index),
            };
            let Some(value) = self.arm_value(ty) else {
                for name in &core[next..] {
                    put((*name).to_owned(), Held::Unknown);
                }
                for single in (0..singles.len()).filter(|&single| hard && !singles[single]) {
                    for name in float_names(single) {
                        put(name, Held::Unknown);
                    }
                }
                break;
            };
            if let Some(step) = value.float.filter(|_| hard) {
                let mut starts = (0..=singles.len() - value.words).step_by(step);
                match starts.find(|&at| !singles[at..at + value.words].contains(&true)) {
                    Some(at) => {
                        for single in at..at + value.words {
                            singles[single] = true;
                            for name in float_names(single) {
                                put(name, holds);
                            }
                        }
                    }
                    // None is filled in behind the first one on the stack.
                    None => (singles, pushed) = ([true; 16], true),
                }
                continue;
            }
            if value.even {
                next = next.next_multiple_of(2);
            }
            let left = core.len() - next;
            if value.words <= left || !pushed {
                for name in &core[next..next + value.words.min(left)] {
                    put((*name).to_owned(), holds);
                }
            }
            pushed |= value.words > left;
            next = (next + value.words).min(core.len());
        }
        held
    }

    /// How the text says the words of the integers of eight bytes, and the
    /// bits of the floating-point numbers, that 32-bit ARM code gets in core
    /// registers. The lower word is in the first register. One that the text
    /// uses as anything but a whole number of 32 bits keeps its own name.
    fn words_of_numbers(
        &self,
        signature: &Signature,
        lines: &[SourceLine],
    ) -> BTreeMap<String, Word> {
        let mut words = BTreeMap::new();
        let Some(held) = &self.arm.held else {
            return words;
        };
        for (index, (name, ty)) in signature.params.iter().enumerate() {
            let Ty::Base { size, encoding, .. } = self.strip(ty) else {
                continue;
            };
            let number = encoding == Encoding::Float;
            let whole = matches!(encoding, Encoding::Signed | Encoding::Unsigned);
            let pair = size == 8 && (number || whole);
            if name.is_empty() || !pair && !(number && size == 4) {
                continue;
            }
            let registers: Vec<&str> = arm_core()
                .iter()
                .copied()
                .filter(|register| held.get(*register) == Some(&Held::Parameter(index)))
                .collect();
            if registers.len() != usize::from(pair) + 1 {
                continue;
            }
            let read_as = |register: &&str| {
                let free =
                    !self.vars.contains_key(*register) && self.variable_name(register).is_none();
                free.then(|| self.read_as_word(register, lines)).flatten()
            };
            let Some(types) = registers.iter().map(read_as).collect::<Option<Vec<_>>>() else {
                continue;
            };
            let name = crate::ident::display(name);
            if let ([low, high], [low_type, high_type]) = (&registers[..], &types[..]) {
                let bits = if number {
                    format!("zw_bits64({name})")
                } else {
                    name.clone().into_owned()
                };
                let all = match (number, encoding) {
                    (true, _) | (_, Encoding::Unsigned) => bits.clone(),
                    _ => format!("(uint64_t){name}"),
                };
                let joined = format!(" | ((uint64_t){high} << 0x20)");
                let unsigned = types == ["uint32_t"; 2];
                let low_word = Word {
                    shown: format!("({low_type}){bits}"),
                    whole: unsigned.then_some((joined, all)),
                };
                let high_word = Word {
                    shown: format!("({high_type})({bits} >> 0x20)"),
                    whole: None,
                };
                words.insert((*low).to_owned(), low_word);
                words.insert((*high).to_owned(), high_word);
            } else {
                let sign = if types == ["int32_t"] {
                    "(int32_t)"
                } else {
                    ""
                };
                let word = Word {
                    shown: format!("{sign}zw_bits32({name})"),
                    whole: None,
                };
                words.insert(registers[0].to_owned(), word);
            }
        }
        words
    }

    /// The type of the parameter `register` in the header of the code, if it
    /// is a whole number of 32 bits and every other line only reads its value.
    fn read_as_word(&self, register: &str, lines: &[SourceLine]) -> Option<&'static str> {
        let mut found = "uint32_t";
        let read = lines.iter().all(|line| {
            let text = line.text.as_str();
            let mut tokens = line.tokens.iter().filter(|token| {
                token.kind == TokenKind::Param && token_text(text, token) == Some(register)
            });
            tokens.all(|token| {
                let start = token.start as usize;
                let (before, after) = (&text[..start], &text[start + register.len()..]);
                if self.is_header(line) {
                    let from = before.rfind(['(', ',']).map_or(0, |at| at + 1);
                    let ty = before[from..].trim_start();
                    let ty = ty.strip_prefix(UNCERTAIN).unwrap_or(ty).trim_end();
                    let known = ["uint32_t", "int32_t"].into_iter().find(|name| *name == ty);
                    found = known.unwrap_or(found);
                    return known.is_some();
                }
                let after = after.trim_start();
                let written = after.starts_with('=') && !after.starts_with("==")
                    || after.split_once('=').is_some_and(|(sign, _)| {
                        ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"].contains(&sign)
                    });
                !written
                    && !["[", "(", ".", "->", "++", "--"]
                        .iter()
                        .any(|sign| after.starts_with(sign))
                    && !["&", "*", "++", "--"]
                        .iter()
                        .any(|sign| before.ends_with(sign))
            })
        });
        read.then_some(found)
    }

    /// The edit for the word of a number at `start`, or for the two that the
    /// text joins there.
    fn word_of_number(&self, text: &str, start: usize, register: &str) -> Option<LineEdit> {
        let word = self.arm.words.get(register)?;
        let mut end = start + register.len();
        let mut shown = word.shown.as_str();
        if let Some((joined, whole)) = &word.whole
            && text[end..].starts_with(joined.as_str())
            && ["(", ", ", "= ", "return "]
                .iter()
                .any(|sign| text[..start].ends_with(sign))
            && text[end + joined.len()..].starts_with([')', ',', ';'])
        {
            end += joined.len();
            shown = whole;
            if let Some(number) = whole.strip_prefix("(uint64_t)")
                && values::takes_every_bit(text, start..end, &StoredText(self))
            {
                shown = number;
            }
        }
        Some(LineEdit {
            start,
            end,
            text: shown.to_owned(),
            kind: "parameter",
            was: text[start..end].to_owned(),
            declared: None,
        })
    }

    /// Whether nothing in the code speaks against what the file says of all
    /// its functions; an attribute in the source can give one the other
    /// convention. `names` are the parameters of the code, all in core
    /// registers or on the stack.
    fn arm_code_fits(
        &self,
        hard: bool,
        signature: &Signature,
        names: &[&str],
        lines: &[SourceLine],
    ) -> bool {
        if !hard {
            return !lines.iter().any(|line| {
                line.tokens.iter().any(|token| {
                    matches!(token.kind, TokenKind::Param | TokenKind::Global)
                        && token_text(&line.text, token)
                            .is_some_and(|name| arm_argument(name) && !name.starts_with("arm_r"))
                })
            });
        }
        // A parameter passed as soft float code does takes core registers
        // which the prototype has nothing for. The address of a result is one.
        let taken = |has: &dyn Fn(&str) -> bool| {
            let last = arm_core().iter().rposition(|name| has(name));
            last.map_or(0, |last| last + 1)
        };
        let held = self.arm_registers(signature, Some(true));
        let result = usize::from(self.aggregate(&signature.ret()).is_some());
        taken(&|name| names.contains(&name)) <= taken(&|name| held.contains_key(name)) + result
    }

    /// How AAPCS32 passes a value of this type; None where the type does not
    /// say it.
    fn arm_value(&self, ty: &Ty) -> Option<ArmValue> {
        let ty = self.strip(ty);
        let word = ArmValue {
            words: 1,
            even: false,
            float: None,
        };
        let mut float = None;
        match &ty {
            Ty::Pointer { .. } | Ty::Function(_) => return Some(word),
            // In a debug file this is a vector.
            Ty::Array { .. } if self.declaration != Declaration::DebugInfo => return Some(word),
            Ty::Base {
                encoding: Encoding::Float,
                size: 4 | 8,
                ..
            } => float = Some((1, u64::from(self.size_of(&ty)? == 8) + 1)),
            Ty::Base {
                encoding: Encoding::Float | Encoding::Other,
                ..
            } => return None,
            Ty::Base { size: 1..=8, .. }
            | Ty::Named {
                kind: DefKind::Enum,
                ..
            } => {}
            Ty::Named {
                kind: DefKind::Struct | DefKind::Union,
                ..
            } => {
                let class = self.aggregate(&ty)?;
                match self.arm_passed(&class) {
                    Passed::Reference => return Some(word),
                    Passed::Value => {}
                    _ => return None,
                }
                // Compilers differ on an empty one.
                if class.fields.is_empty() {
                    return None;
                }
                float = self.equal_floats(&ty, 0)?.filter(|(count, _)| *count <= 4);
            }
            _ => return None,
        }
        let (size, align) = layout::size_align(&ty, &self.abi, &self.resolvers)?;
        Some(ArmValue {
            words: usize::try_from(size.max(1).div_ceil(4)).ok()?,
            even: align >= 8,
            float: float.map(|(_, words)| words as usize),
        })
    }

    /// How 32-bit ARM code gets a class. One of four `double`s has registers
    /// of its own with hard float, or comes by its address when it is a C++
    /// class with a destructor.
    fn arm_passed(&self, class: &TypeDef) -> Passed {
        match (class.passed, self.arm.c) {
            (Some(Passed::Vector), _) => Passed::Vector,
            (_, Some(true)) => Passed::Value,
            (Some(passed), _) => passed,
            (None, None) if self.by_value(class, &mut 256) => Passed::Value,
            (None, _) => Passed::Unknown,
        }
    }

    /// Whether a class in a declared prototype is known to be passed by
    /// value: somebody declared it, or this version read it from a file that
    /// does not say otherwise, and the same is true of what it holds. `left`
    /// bounds the classes looked at.
    fn by_value(&self, class: &TypeDef, left: &mut usize) -> bool {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let entry = self
            .set
            .get(store::def_kind_name(class.kind), &class.name)
            .map(|entry| &entry.value);
        let known = entry.is_none_or(|value| match store::provenance(self.set, value) {
            store::DECLARED => true,
            store::DEBUG_INFO | store::DEBUG_INFO_FORCED => self.read_by_this_version(value),
            _ => false,
        });
        known
            && matches!(class.passed, None | Some(Passed::Value))
            && class.fields.iter().all(|field| {
                let mut ty = self.strip(&field.ty);
                while let Ty::Array { of, .. } = ty {
                    ty = self.strip(&of);
                }
                self.aggregate(&ty)
                    .is_none_or(|held| self.by_value(&held, left))
            })
    }

    /// How many floating-point values a type has, and the words of each,
    /// when they are equal and it has nothing else. The outer None: a member
    /// does not say it.
    fn equal_floats(&self, ty: &Ty, depth: usize) -> Option<Option<(u64, u64)>> {
        match self.strip(ty) {
            Ty::Base {
                encoding: Encoding::Float,
                size: size @ (4 | 8),
                ..
            } => Some(Some((1, u64::from(size) / 4))),
            Ty::Base {
                encoding: Encoding::Float | Encoding::Other,
                ..
            }
            | Ty::Unknown { .. } => None,
            Ty::Array { of, .. } => {
                let of = self.equal_floats(&of, depth)?;
                let size = self.size_of(ty)?;
                Some(of.map(|(_, words)| (size / (4 * words), words)))
            }
            Ty::Named {
                kind: kind @ (DefKind::Struct | DefKind::Union),
                ..
            } => {
                let class = self.aggregate(ty).filter(|_| depth < 8)?;
                let mut all: Option<(u64, u64)> = None;
                for field in &class.fields {
                    let Some((count, words)) = self.equal_floats(&field.ty, depth + 1)? else {
                        return Some(None);
                    };
                    let (before, same) = all.unwrap_or((0, words));
                    if words != same {
                        return Some(None);
                    }
                    let count = match kind {
                        DefKind::Union => count.max(before),
                        _ => count.saturating_add(before),
                    };
                    all = Some((count, words));
                }
                // What is not in the list, such as a base class.
                let (count, words) = all?;
                (self.size_of(ty)? == count.saturating_mul(4 * words)).then_some(all)
            }
            _ => Some(None),
        }
    }

    /// Whether 32-bit ARM code gets an integer or a pointer of this type in
    /// one register.
    fn arm_word(&self, ty: &Ty) -> bool {
        integer_class(ty, &self.abi, &self.resolvers, 0) && matches!(self.size_of(ty), Some(1..=4))
    }

    /// [`Context::result_places`] of 32-bit ARM code: a class of more than
    /// one word is returned through the address in r0, but for up to four
    /// equal floating-point values with hard float.
    fn arm_result_places(&self, declared: &Signature, ret: &Ty) -> Vec<Option<usize>> {
        let reference = self
            .aggregate(ret)
            .is_some_and(|class| self.arm_passed(&class) == Passed::Reference);
        let by_address = match ret {
            Ty::Void | Ty::Pointer { .. } | Ty::Function(_) => Some(false),
            Ty::Named {
                kind: DefKind::Struct | DefKind::Union,
                ..
            } => match self.arm_value(ret) {
                _ if reference => Some(true),
                Some(value) if value.words == 1 => Some(false),
                Some(value) if value.float.is_some() && !declared.variadic => {
                    self.arm.hard.map(|hard| !hard)
                }
                Some(_) => Some(true),
                None => None,
            },
            Ty::Base {
                encoding: Encoding::Other,
                ..
            }
            | Ty::Array { .. }
            | Ty::Unknown { .. } => None,
            _ => Some(false),
        };
        match by_address {
            Some(true) => vec![Some(0)],
            None => vec![None, Some(0)],
            Some(false) => vec![None],
        }
    }

    /// The header line of the text and the names it gives the parameters: the
    /// settled ones, or those it marks as ones the code may not take.
    fn own_parameters<'l>(
        &self,
        lines: &'l [SourceLine],
        marked: bool,
    ) -> Option<(usize, Vec<&'l str>)> {
        let mut numbered = lines.iter().enumerate();
        let (index, line) = numbered.find(|(_, line)| self.is_header(line))?;
        let mut params = in_order(line);
        params.retain(|token| {
            token.kind == TokenKind::Param
                && is_uncertain(&line.text, token.start as usize) == marked
        });
        let names = params.iter().map(|token| token_text(&line.text, token));
        Some((index, names.collect::<Option<_>>()?))
    }

    /// The names of the code's own parameters which the body still has and
    /// the shown header, `header`, does not declare, in 32-bit x86 code and
    /// where the place of the result is not known. In 32-bit code also the
    /// argument registers the code's own header leaves out.
    fn note_undeclared(&mut self, lines: &[SourceLine], header: &str) {
        let unsettled = self.code_places.unsettled;
        let x86 = matches!(self.abi, Abi::WIN32_X86 | Abi::SYSV_I386);
        if unsettled.is_none() && !x86 && self.abi != Abi::AAPCS32 {
            return;
        }
        let Some((at, mut names)) = self.own_parameters(lines, false) else {
            return;
        };
        let (_, marked) = self.own_parameters(lines, true).unwrap_or_default();
        names.extend(
            marked
                .iter()
                .filter(|name| !self.not_passed.contains(**name)),
        );
        let word = |c: char| !c.is_ascii_alphanumeric() && c != '_';
        let mut beside = Vec::new();
        names.retain(|name| {
            let own = !self.beside.contains(*name);
            if !own {
                beside.push(*name);
            }
            own
        });
        beside.retain(|name| {
            !self.vars.contains_key(*name)
                && lines[at + 1..].iter().any(|line| {
                    line.tokens.iter().any(|token| {
                        matches!(token.kind, TokenKind::Param | TokenKind::Global)
                            && token_text(&line.text, token) == Some(*name)
                    })
                })
        });
        names.retain(|name| {
            (x86 || unsettled.is_some())
                && !self.vars.contains_key(*name)
                && (self.moved.contains_key(*name) || header.split(word).all(|part| part != *name))
                && lines[at + 1..].iter().any(|line| {
                    line.tokens.iter().any(|token| {
                        token.kind == TokenKind::Param
                            && token_text(&line.text, token) == Some(*name)
                    })
                })
        });
        // A register the code reads before it writes it, although its own
        // header does not have it.
        let mut read = std::collections::BTreeSet::new();
        for line in &lines[at + 1..] {
            read.extend(line.tokens.iter().filter_map(|token| {
                let name = token_text(&line.text, token)?;
                let entry = token.kind == TokenKind::Global && token.entity.is_none();
                (entry
                    && self.abi.pointer_size == 4
                    && (matches!(name, "eax" | "ecx" | "edx") || arm_argument(name))
                    && !self.vars.contains_key(name)
                    && !beside.contains(&name)
                    && (self.moved.contains_key(name)
                        || header.split(word).all(|part| part != name)))
                .then_some(name)
            }));
        }
        let mut reasons = Vec::new();
        if !read.is_empty() {
            let read: Vec<String> = read.into_iter().map(|name| self.display(name)).collect();
            reasons.push(format!(
                "the text uses {}, which neither the header nor the code's own parameters declare: the value it has at the entry",
                read.join(", ")
            ));
        }
        if !beside.is_empty() {
            let shown: Vec<String> = beside.iter().map(|name| self.display(name)).collect();
            reasons.push(format!(
                "the text uses {}, which the prototype does not pass: {} at the entry",
                shown.join(", "),
                match shown.len() {
                    1 => "the value it has",
                    _ => "the values they have",
                }
            ));
        }
        let why = if names.is_empty() {
            // The copy of a function GCC made may not get all of them.
            reasons.extend((unsettled == Some(REORDERED)).then(|| REORDERED.to_owned()));
            None
        } else if let Some(conflict) = &self.code_conflict {
            Some(format!("with the names of the prototype, {conflict}"))
        } else if let Some(reason) = unsettled {
            Some(reason.to_owned())
        } else if self.code_places.places.is_empty() {
            Some("which parameter of the prototype each one is, is not known".to_owned())
        } else {
            Some("each one is a word of a parameter that takes more than one".to_owned())
        };
        if let Some(why) = why {
            let names: Vec<String> = names.into_iter().map(|name| self.display(name)).collect();
            reasons.push(format!(
                "the text uses {}, which the header does not declare: {why}",
                names.join(", ")
            ));
        }
        if !reasons.is_empty() {
            let before = self.header_partial.take();
            reasons.splice(..0, before);
            self.header_partial = Some(reasons.join("; "));
        }
    }

    /// The declared types in a header that keeps the parameters, the name
    /// and the result of the code, as (line, edits): those of the parameters
    /// through which the text shows members. The text says `L->ci`, and
    /// `struct s_1000_1 *L` has no such member.
    fn header_types(&mut self, lines: &[SourceLine]) -> Option<(usize, Vec<LineEdit>)> {
        let mut numbered = lines.iter().enumerate();
        let (index, line) = numbered.find(|(_, line)| self.is_header(line))?;
        let bases = self.member_bases(lines);
        let mut edits = Vec::new();
        let mut names = Vec::new();
        for token in &line.tokens {
            let start = token.start as usize;
            let end = start + usize::from(token.len);
            let Some(register) = token_text(&line.text, token) else {
                continue;
            };
            if token.kind != TokenKind::Param || !bases.contains(register) {
                continue;
            }
            let (type_start, _) = header_parameter_type(line, start, end)?;
            let ty = self.vars.get(register)?.ty.clone();
            let name = self.display(register);
            self.note_type(&ty);
            edits.push(LineEdit {
                start: type_start,
                end,
                text: c::render(&safe_ty(&ty), &name),
                kind: "signature",
                was: line.text.get(type_start..end)?.to_owned(),
                declared: None,
            });
            self.header_registers.insert(register.to_owned());
            names.push(name);
        }
        if edits.is_empty() {
            return None;
        }
        self.header_partial = Some(format!(
            "the applied prototype does not have the parameters the code uses, so the header keeps the code's; only {} {} the declared type, whose members the text names",
            names.join(", "),
            if names.len() == 1 { "has" } else { "have" }
        ));
        Some((index, edits))
    }

    /// The parameters through which the text shows members of their declared
    /// types, by register.
    fn member_bases(&mut self, lines: &[SourceLine]) -> std::collections::BTreeSet<String> {
        let mut bases = std::collections::BTreeSet::new();
        let cut = self.member_lookups_cut;
        for line in lines {
            let text = line.text.as_str();
            let tokens = in_order(line);
            for (index, token) in tokens.iter().enumerate() {
                let base = match token.kind {
                    TokenKind::Param => self
                        .inferred_field(text, &tokens, index)
                        .and_then(|_| token_text(text, token)),
                    TokenKind::Operator => {
                        let Some((_, node)) = Parser::new(text, token.start as usize).deref(0)
                        else {
                            continue;
                        };
                        let Some(ident) = node.base() else {
                            continue;
                        };
                        if self.vars.contains_key(ident)
                            && self.eval(&node, 0).is_some_and(|shown| shown.rewritten)
                        {
                            bases.insert(ident.to_owned());
                        }
                        continue;
                    }
                    _ => None,
                };
                bases.extend(base.map(str::to_owned));
            }
        }
        self.member_lookups_cut = cut;
        bases.retain(|register| self.vars.get(register).is_some_and(|var| !var.applied));
        bases
    }

    fn declarations(&self) -> &Declarations {
        self.declarations.get_or_init(|| {
            let mut found = Declarations::default();
            for line in self.lines {
                found.line(&line.text, |text| {
                    self.spellings.read(text, &self.abi, &self.resolvers)
                });
            }
            found
        })
    }

    /// How the text declares `ident`; None where it does not, or in two
    /// ways.
    fn stored_decl(&self, ident: &str) -> Option<StoredDecl> {
        let ty = self.declarations().name(ident)?;
        Some(match self.pointee(ty) {
            Some(element) => StoredDecl::Pointer {
                element: self.size_of(&element),
            },
            None => StoredDecl::Base,
        })
    }

    /// What a pointer or an array points to.
    fn pointee(&self, ty: &Ty) -> Option<Ty> {
        match self.strip(ty) {
            Ty::Pointer { to, .. } => Some(*to),
            Ty::Array { of, .. } => Some(*of),
            _ => None,
        }
    }

    /// The bytes of an expression of the stored text.
    fn stored_size(&self, part: &str) -> Option<u64> {
        let scope = StoredText(self);
        scope.size(&values::stored(part, &scope)?)
    }

    /// Whether the text declares `ident` with the type of the annotation
    /// set: an applied variable whose declaration is rewritten, or a
    /// parameter of the header that is shown.
    fn shows_declared(&self, ident: &str) -> bool {
        self.declared_vars.contains(ident)
            || self.signature_shown
                && self.header_registers.contains(ident)
                && self.vars.get(ident).is_some_and(|var| !var.applied)
    }

    /// The parameters whose upper half the code uses though their type ends
    /// below it. An `int` says nothing of the upper half of its register,
    /// so a value that is only handed on, or cut to the declared width, is
    /// no such use.
    fn find_wide_parameters(&mut self) {
        let pointer = u64::from(self.abi.pointer_size);
        let mut wide = BTreeMap::new();
        for (register, var) in self.vars.iter().filter(|(_, var)| !var.applied) {
            let vector = number_register(register).is_some();
            let size = self.size_of(&var.ty);
            let Some(size) = size.filter(|size| vector || *size < pointer) else {
                continue;
            };
            let scope = StoredText(self);
            let Some(stored) = scope.name(register) else {
                continue;
            };
            if scope.size(&stored).is_none_or(|stored| stored <= size) {
                continue;
            }
            let used = self.lines.iter().any(|line| {
                line.tokens.iter().any(|token| {
                    if token.kind != TokenKind::Param
                        || token_text(&line.text, token) != Some(register.as_str())
                        || self.is_header(line)
                    {
                        return false;
                    }
                    let start = token.start as usize;
                    let place = Declared {
                        start,
                        end: start + usize::from(token.len),
                        ty: var.ty.clone(),
                    };
                    let settled = values::settle(&line.text, &[place], &scope);
                    !settled.wider.is_empty()
                })
            });
            if used {
                wide.insert(register.clone(), stored);
            }
        }
        self.wide = wide;
    }

    /// Put the stored type before every place of the line that a declared
    /// type would give another value ([`values::settle`]).
    ///
    /// Gives the places that are all of a result and have its type.
    fn keep_values(&mut self, line: &SourceLine, edits: &mut Vec<LineEdit>) -> Vec<usize> {
        let text = line.text.as_str();
        let mut places: Vec<Declared> = edits
            .iter()
            .filter_map(|edit| {
                Some(Declared {
                    start: edit.start,
                    end: edit.end,
                    ty: edit.declared.clone()?,
                })
            })
            .collect();
        let mut names = Vec::new();
        let mut type_end = None;
        for token in &line.tokens {
            let (start, end) = (
                token.start as usize,
                token.start as usize + usize::from(token.len),
            );
            // `uint32_t *v1 = x`: the name is no value there. A cast and the
            // empty token of a conversion the text leaves out declare nothing.
            let declarator = type_end
                .and_then(|at: usize| text.get(at..start))
                .is_some_and(|between| between.trim().is_empty());
            if token.kind == TokenKind::Type
                && token_text(text, token).is_some_and(|ty| !ty.is_empty() && !ty.ends_with(')'))
            {
                type_end = Some(end);
            }
            let value = matches!(token.kind, TokenKind::Param | TokenKind::Local)
                || token.kind == TokenKind::Global && token.entity.is_none();
            if declarator || !value {
                continue;
            }
            let Some(ident) = token_text(text, token).filter(|ident| self.shows_declared(ident))
            else {
                continue;
            };
            // Another edit has decided this use.
            let decided = edits.iter().any(|edit| {
                !matches!(edit.kind, "parameter" | "generated_name")
                    && edit.start < end
                    && start < edit.end
                    || edit.kind == "declaration" && edit.end == start
                    || edit.kind == "step"
                        && text
                            .get(end..edit.start)
                            .is_some_and(|between| between.trim().is_empty())
            });
            if decided {
                continue;
            }
            names.push((start, end));
            places.push(Declared {
                start,
                end,
                ty: self.vars[ident].ty.clone(),
            });
        }
        if places.is_empty() {
            return Vec::new();
        }
        let mut steps = Vec::new();
        places.retain(|place| match self.whole_step(text, place) {
            Some(edit) => {
                steps.extend(edit);
                false
            }
            None => true,
        });
        self.steps_scaled += steps.len();
        edits.extend(steps);
        places.sort_by_key(|place| place.start);
        let settled = values::settle(text, &places, &StoredText(self));
        for mut fix in settled.fixes {
            if fix.cut > 0 {
                let from = fix.start - fix.cut;
                if edits
                    .iter()
                    .any(|edit| edit.start < fix.start && from < edit.end)
                {
                    // Another edit has the cast: the bits stay behind it.
                    if let values::Form::Plain(bits) = fix.form {
                        fix.form = values::Form::Bits(bits);
                    }
                } else {
                    edits.push(LineEdit {
                        start: from,
                        end: fix.start,
                        text: String::new(),
                        kind: "value",
                        was: text[from..fix.start].to_owned(),
                        declared: None,
                    });
                }
            }
            put_before(text, edits, &fix);
        }
        for start in settled.wider.into_iter().chain(settled.unknown) {
            self.values_unknown_count += 1;
            if self.values_unknown.len() < MAX_LISTED
                && let Some(place) = places.iter().find(|place| place.start == start)
            {
                self.values_unknown.push(json!({
                    "was": text[place.start..place.end],
                    "type": c::render(&safe_ty(&place.ty), ""),
                }));
            }
            self.unsure.extend(
                names
                    .iter()
                    .filter(|(at, _)| *at == start)
                    .map(|&(start, end)| text[start..end].to_owned()),
            );
        }
        settled.returned
    }

    /// The result by the declaration that is shown and by `header`, the one
    /// of the code.
    fn results(&self, header: &SourceLine) -> Option<Results> {
        let scope = StoredText(self);
        let function = header
            .tokens
            .iter()
            .find(|token| token.kind == TokenKind::Function)?;
        let mut stored = header.text.get(..function.start as usize)?.trim();
        // `/*double*/ uint64_t f(`
        if let Some(rest) = stored.strip_prefix("/*") {
            stored = rest.split_once("*/")?.1.trim();
        }
        let kind = |text| scope.written(text).map(|ty| scope.kind(&ty));
        Some(Results {
            declared: scope.kind(self.shown_result.as_ref()?),
            stored: (stored != "void").then(|| kind(stored).unwrap_or(Kind::Unknown)),
            core: match self.abi.name {
                "aapcs32" => self.arm.file.map(|hard| !hard),
                _ => Some(false),
            },
            register: 8 * self.abi.pointer_size,
            said: self.lines.iter().any(|line| {
                line.text.starts_with("// assumes:") && line.text.contains(results::SAID)
            }),
            members: self
                .shown_result
                .as_ref()
                .is_some_and(|result| self.has_members(result)),
        })
    }

    /// `return zw_as_double(v1);` where the text returns the bits of the
    /// declared result as a number. The places in `typed` have its type.
    fn keep_result(
        &mut self,
        line: &SourceLine,
        edits: &mut Vec<LineEdit>,
        results: &Results,
        typed: &[usize],
    ) {
        for one in results::returns(line) {
            let bits = match results.of(&one) {
                Returned::Bits(bits) if !typed.contains(&one.start) => bits,
                Returned::Called(bits) => {
                    if let Some((start, end)) = one.through {
                        edits.push(LineEdit {
                            start,
                            end,
                            text: number_type(bits).to_owned(),
                            kind: "value",
                            was: line.text[start..end].to_owned(),
                            declared: None,
                        });
                    }
                    continue;
                }
                Returned::Missing(reason) => {
                    let text: String = line.text[one.word..one.end].chars().take(80).collect();
                    self.result_partial
                        .get_or_insert_with(|| match one.closing {
                            true => reason.to_owned(),
                            false => format!("{reason} (`return{text}`)"),
                        });
                    continue;
                }
                Returned::Same | Returned::Bits(_) => continue,
            };
            let ty = number_type(bits);
            let mut edit = |start: usize, end: usize, text: String| {
                edits.push(LineEdit {
                    start,
                    end,
                    text,
                    kind: "value",
                    was: line.text[start..end].to_owned(),
                    declared: None,
                });
            };
            edit(one.word, one.start, format!(" zw_as_{ty}("));
            edit(one.end, one.end + 1, ");".to_owned());
        }
    }

    /// `p->next + 1` for the 56 bytes of a structure: a step of the declared
    /// pointer `place` by a constant that makes whole elements, or by
    /// anything where C counts what the text does (`Some(None)`). None for
    /// one that needs a cast.
    fn whole_step(&self, text: &str, place: &Declared) -> Option<Option<LineEdit>> {
        let step = values::step(text, place, &StoredText(self))?;
        let element = self.size_of(&step.element).filter(|size| *size > 0)?;
        if element == step.unit {
            return Some(None);
        }
        let rest = &text[step.end..];
        let sign = rest.trim_start();
        let sign = ["+= ", "-= ", "+ ", "- "]
            .iter()
            .find(|mark| sign.starts_with(**mark))?;
        let start = step.end + (rest.len() - rest.trim_start().len()) + sign.len();
        let end = identifier_end(text.as_bytes(), start);
        let count = u64::try_from(step_constant(text.get(start..end)?)?).ok()?;
        let bytes = count.checked_mul(step.unit)?;
        if bytes % element != 0 || !ends_step_operand(&text[end..]) {
            return None;
        }
        let count = bytes / element;
        Some(Some(LineEdit {
            start,
            end,
            text: if count < 10 {
                count.to_string()
            } else {
                format!("0x{count:x}")
            },
            kind: "step",
            was: text[start..end].to_owned(),
            declared: None,
        }))
    }

    /// The edits of one line, after the [`Context::plan_struct_pointers`]
    /// edits planned for it: a token inside a planned edit is left to it.
    fn line(&mut self, line: &SourceLine, edits: &mut Vec<LineEdit>, planned: &[LineEdit]) {
        let text = line.text.as_str();
        let tokens = in_order(line);
        let mut covered = 0usize;
        for (index, token) in tokens.iter().enumerate() {
            let start = token.start as usize;
            if start < covered {
                continue;
            }
            let end = start + usize::from(token.len);
            if let Some(edit) = planned
                .iter()
                .find(|edit| start < edit.end && end > edit.start)
            {
                covered = edit.end;
                continue;
            }
            let Some(original) = text.get(start..start + usize::from(token.len)) else {
                continue;
            };
            // One the declaration says is not passed.
            if token.kind == TokenKind::Param
                && self.not_passed.contains(original)
                && let Some((_, stop)) = marked_tail(text, start, end)
            {
                let before = &text[..start - UNCERTAIN.len()];
                let from = before.strip_suffix(", ").unwrap_or(before).len();
                edits.push(LineEdit {
                    start: from,
                    end: stop,
                    text: String::new(),
                    kind: "argument",
                    was: text[from..stop].to_owned(),
                    declared: None,
                });
                covered = stop;
                continue;
            }
            if token.kind == TokenKind::Param
                && let Some(edit) = self.word_of_number(text, start, original)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // An argument register the code hands on at most is no parameter
            // of its own header: `/*?*/ x1`.
            let entry_value = token.kind == TokenKind::Global
                && token.entity.is_none()
                && self.signature_shown
                && self.vars.get(original).is_none_or(|var| !var.applied);
            if token.kind == TokenKind::Param && self.handed_on.contains(original) {
                if !text[..start].ends_with("/*?*/ ") {
                    edits.push(LineEdit {
                        start,
                        end,
                        text: format!("/*?*/ {}", self.display(original)),
                        kind: "parameter",
                        was: original.to_owned(),
                        declared: None,
                    });
                    continue;
                }
                if !self.moved.contains_key(original) {
                    continue;
                }
            }
            if (token.kind == TokenKind::Param || entry_value)
                && let Some(binding) = self
                    .arm_names
                    .iter()
                    .find(|binding| binding.register == original)
            {
                if !binding.annotated && binding.shown != original {
                    edits.push(LineEdit {
                        start,
                        end,
                        text: binding.shown.clone(),
                        kind: "parameter",
                        was: original.to_owned(),
                        declared: None,
                    });
                }
                continue;
            }
            // A constant byte step of a typed pointer, printed in elements
            // because C scales it.
            if entry_value {
                self.note_variable_step(text, start, end);
            }
            if matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                match self.pointer_step(text, &tokens, index) {
                    Some(StepAction::Edit(edit, true)) => {
                        covered = edit.end;
                        edits.push(edit);
                        continue;
                    }
                    Some(StepAction::Edit(edit, false)) => {
                        edits.push(edit);
                    }
                    Some(StepAction::Unresolved(reason)) => {
                        self.note_step_unresolved(original, reason);
                    }
                    None => {
                        if let Some(reason) = self.pointer_rhs_step(text, &tokens, index) {
                            self.note_step_unresolved(original, reason);
                        } else {
                            self.note_variable_step(text, start, end);
                        }
                    }
                }
            }
            // A field of an inferred structure through a typed pointer.
            if matches!(token.kind, TokenKind::Param | TokenKind::Local)
                && let Some(edit) = self.inferred_field(text, &tokens, index)
            {
                let edit = self.member_at_step(text, &edit).unwrap_or(edit);
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // A field the declared type does not have.
            if token.kind == TokenKind::Param
                && text[end..].starts_with("->")
                && let Some(TextTyped {
                    cast: Some(cast), ..
                }) = self.cast_reads.get(original)
            {
                edits.push(LineEdit {
                    start,
                    end,
                    text: format!("(({cast}){})", self.display(original)),
                    kind: "value",
                    was: original.to_owned(),
                    declared: None,
                });
                self.note_used(original);
                continue;
            }
            // A frame slot or a global the inferred-types layer names.
            if matches!(token.kind, TokenKind::Local | TokenKind::Global)
                && let Some(edit) = self.named_place(original, start, token.kind)
            {
                // The text declares the slot as the number it steps, so C
                // counts the bytes.
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // The address of a frame slot a debug file names.
            if original == self.stack_pointer
                && let Some(edit) = self.slot_address(text, start)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // The address of a PowerPC64 / Cell PPU `r13` TLS variable (`PT_TLS`).
            if original == "ppc_r13"
                && !self.tls_symbols.is_empty()
                && let Some(edit) = self.tls_address(text, start)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            if token.kind == TokenKind::Operator && original.starts_with("*(") {
                // Nothing typed: no access can be rewritten.
                if self.vars.is_empty()
                    && self.slots.is_empty()
                    && self.globals.is_empty()
                    && self.tls_symbols.is_empty()
                {
                    continue;
                }
                // A dereference around a planned edit (a step of a planned
                // pointer kept through a cast) is left to the plan.
                if let Some((end, node)) = Parser::new(text, start).deref(0)
                    && !planned
                        .iter()
                        .any(|edit| start < edit.end && end > edit.start)
                    && let Some(value) = self.eval(&node, 0)
                    && value.rewritten
                {
                    let own = value.kind == "local" && self.is_declared_slot(&node);
                    let value_ty = value.ty.clone();
                    let edit = LineEdit {
                        start,
                        end,
                        text: value.text,
                        kind: value.kind,
                        was: text[start..end].to_owned(),
                        declared: value.ty.filter(|_| !own),
                    };
                    let edit = self.member_at_step(text, &edit).unwrap_or(edit);
                    let edit_end = edit.end;
                    covered = edit_end;
                    edits.push(edit);
                    if let Some(ty) = value_ty
                        && let Some(enum_edit) =
                            self.enum_rhs_literal_edit(text, edit_end, &ty, planned)
                    {
                        covered = enum_edit.end;
                        edits.push(enum_edit);
                    }
                }
                continue;
            }
            // A name of the source is another variable: this one moves.
            let taken = matches!(token.kind, TokenKind::Param | TokenKind::Local)
                || token.kind == TokenKind::Global && token.entity.is_none();
            let (address, ident) = match original.strip_prefix('&') {
                Some(ident) => ("&", ident),
                None => ("", original),
            };
            if taken && self.moved.contains_key(ident) {
                edits.push(LineEdit {
                    start,
                    end,
                    text: format!("{address}{}", self.display(ident)),
                    kind: "generated_name",
                    was: original.to_owned(),
                    declared: None,
                });
                continue;
            }
            match (token.kind, token.entity) {
                // Only a typed variable gets a name here.
                (TokenKind::Param | TokenKind::Local | TokenKind::Global, _)
                    if self.vars.contains_key(original)
                        && (token.kind != TokenKind::Global || entry_value) =>
                {
                    let shown = self.display(original);
                    if shown != original
                        && self
                            .vars
                            .get(original)
                            .is_some_and(|var| var.name.is_some())
                        && self.variable_name(original).is_none()
                    {
                        self.note_used(original);
                        edits.push(LineEdit {
                            start,
                            end: start + original.len(),
                            text: shown,
                            kind: "parameter",
                            was: original.to_owned(),
                            declared: None,
                        });
                    }
                }
                (TokenKind::Function | TokenKind::Import, Some(EntityRef::Address { address })) => {
                    if let Some(name) = self.function_name(address)
                        && name != original
                    {
                        edits.push(LineEdit {
                            start,
                            end: start + original.len(),
                            text: name,
                            kind: "function_name",
                            was: original.to_owned(),
                            declared: None,
                        });
                    }
                }
                _ => {}
            }
        }
    }
}

impl Context<'_> {
    /// `local_<hex>`, `&local_<hex>` or `g_<hex>`: a frame slot or a global
    /// the inferred-types layer names in place of `*(T*)(rsp - 0xN)` or
    /// `*(T*)0xADDR`, rewritten on the same rule as that access when its
    /// declaration on the page gives its width: the local or parameter
    /// placed at the slot with that size, the global (or its member)
    /// at the address with that size.
    fn named_place(&mut self, original: &str, start: usize, kind: TokenKind) -> Option<LineEdit> {
        let (taken, name) = match original.strip_prefix('&') {
            Some(name) => (true, name),
            None => (false, original),
        };
        // A parameter of the header is one of the variables.
        if !taken && self.homes.contains_key(name) {
            return None;
        }
        let size = *self.named_widths.get(name)?;
        let mut typed = None;
        let (text, kind) = match kind {
            TokenKind::Local => {
                let offset = frame_slot_offset(name)?;
                let var = self.slots.get(&offset)?.clone();
                if self.size_of(&var.ty) != Some(size) {
                    return None;
                }
                self.note_type(&var.ty);
                typed = Some(var.clone());
                (var.name?, "local")
            }
            TokenKind::Global if !taken => {
                if self.globals.is_empty() {
                    return None;
                }
                let address = u64::from_str_radix(name.strip_prefix("g_")?, 16).ok()?;
                (self.global(address, size)?.0, "global")
            }
            _ => return None,
        };
        let text = if taken { format!("&{text}") } else { text };
        if text == original {
            return None;
        }
        if let Some(var) = typed {
            self.declared_objects.extend(var.name.clone());
            self.note_used_var(&var);
        }
        Some(LineEdit {
            start,
            end: start + original.len(),
            text,
            kind,
            was: original.to_owned(),
            declared: None,
        })
    }

    /// Whether the text declares the frame slot `node` reads, as in
    /// `uint64_t local_20;` for `*(uint64_t*)(rsp - 0x20)`. The name of the
    /// source stands in that declaration too, with the type of the text.
    fn is_declared_slot(&self, node: &Node) -> bool {
        let Node::Deref { size, operand } = node else {
            return false;
        };
        let offset = match operand.as_ref() {
            Node::Offset(_, offset) => *offset,
            _ => 0,
        };
        self.named_widths
            .iter()
            .any(|(name, width)| width == size && frame_slot_offset(name) == Some(offset))
    }

    /// `p->field_N` from `tokens[index]` on, where `p` has a known pointer
    /// type and `field_N` is a field of the struct-types layer whose width
    /// the definitions give: the known member at `N` of that size.
    fn inferred_field(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<LineEdit> {
        let base = tokens[index];
        let start = base.start as usize;
        let arrow_at = start + usize::from(base.len);
        let ident = text.get(start..arrow_at)?;
        if !self.vars.contains_key(ident) {
            return None;
        }
        let (arrow, field) = (tokens.get(index + 1)?, tokens.get(index + 2)?);
        let field_at = arrow_at + 2;
        if arrow.kind != TokenKind::Operator
            || arrow.start as usize != arrow_at
            || text.get(arrow_at..field_at)? != "->"
            || field.kind != TokenKind::Field
            || field.start as usize != field_at
        {
            return None;
        }
        let end = field_at + usize::from(field.len);
        let name = text.get(field_at..end)?;
        let size = self.inferred_field_width(ident, name)?;
        let ty = self.vars.get(ident)?.ty.clone();
        let shown = self.display(ident);
        let active = self.active_arms_for_var(ident);
        let (mut member, mut ty) = self.field_at_with_arms(&shown, &ty, name, size, &active)?;
        // `p->field_8->field_10`: on through the pointer the member is.
        let (mut end, mut next) = (end, index + 3);
        while let (Some(arrow), Some(field)) = (tokens.get(next), tokens.get(next + 1))
            && arrow.kind == TokenKind::Operator
            && arrow.start as usize == end
            && token_text(text, arrow) == Some("->")
            && field.kind == TokenKind::Field
            && field.start as usize == end + 2
            && let Some(name) = token_text(text, field)
            && let Some(size) = self.stored_size(&text[start..end + 2 + name.len()])
            && let Some(found) = self.field_at(&member, &ty, name, size)
        {
            (member, ty) = found;
            end += 2 + name.len();
            next += 2;
        }
        self.note_used(ident);
        Some(LineEdit {
            start,
            end,
            text: member,
            kind: "field",
            was: text[start..end].to_owned(),
            declared: Some(ty),
        })
    }

    /// The member at `field_N` of `size` bytes behind `shown`, a pointer of
    /// type `ty`.
    fn field_at(&mut self, shown: &str, ty: &Ty, name: &str, size: u64) -> Option<(String, Ty)> {
        self.field_at_with_arms(shown, ty, name, size, &HashMap::new())
    }

    fn field_at_with_arms(
        &mut self,
        shown: &str,
        ty: &Ty,
        name: &str,
        size: u64,
        active: &HashMap<String, String>,
    ) -> Option<(String, Ty)> {
        let offset = i64::from_str_radix(name.strip_prefix("field_")?, 16).ok()?;
        let Ty::Pointer { to, .. } = self.strip(ty) else {
            return None;
        };
        let base_text = if shown.contains(' ') {
            format!("({shown})")
        } else {
            shown.to_owned()
        };
        let (member, ty) = self.member_with_arms(&base_text, &to, offset, size, active)?;
        // What follows the field binds closer than a `*` before it.
        let member = match member.strip_prefix('*') {
            Some(first) => format!("{first}[0]"),
            None => member,
        };
        Some((member, ty))
    }

    /// `&p->next->count` for `p->next + 8`, where `edit` shows `p->next`: the
    /// stored text steps bytes from the address the member holds, and a
    /// member of what it points to starts there. Whole elements are left to
    /// [`Context::whole_step`].
    fn member_at_step(&mut self, text: &str, edit: &LineEdit) -> Option<LineEdit> {
        let pointee = self.aggregate_pointer(edit.declared.as_ref()?)?;
        let mut parser = Parser::new(text, edit.end);
        if !parser.eat(" + ") {
            return None;
        }
        let Node::Number(count) = parser.atom(0)? else {
            return None;
        };
        let stop = parser.at;
        if !ends_step_operand(&text[stop..]) || !address_value_context(text, edit.start, stop, " ")
        {
            return None;
        }
        let scope = StoredText(self);
        let stored = values::stored(&edit.was, &scope)?;
        let bytes = match scope.pointee(&stored) {
            Some(element) => count.checked_mul(scope.size(&element)?)?,
            None => count,
        };
        let element = self.size_of(&pointee).filter(|size| *size > 0)?;
        if bytes % element == 0 {
            return None;
        }
        let def = self.aggregate(&pointee)?;
        let member = self.member_start(&edit.text, &pointee, &def, element, bytes)?;
        Some(LineEdit {
            start: edit.start,
            end: stop,
            text: member,
            kind: "field_address",
            was: text[edit.start..stop].to_owned(),
            declared: None,
        })
    }
}

/// A parsed memory access.
#[derive(Debug)]
enum Node {
    Ident(String),
    Number(u64),
    Offset(Box<Node>, i64),
    Deref {
        size: u64,
        operand: Box<Node>,
    },
    /// `p->field_8` of a guessed structure, with its text.
    Field {
        of: Box<Node>,
        text: String,
    },
}

impl Node {
    /// The variable whose value the access starts from.
    fn base(&self) -> Option<&str> {
        match self {
            Node::Ident(ident) => Some(ident),
            Node::Number(_) => None,
            Node::Offset(base, _)
            | Node::Deref { operand: base, .. }
            | Node::Field { of: base, .. } => base.base(),
        }
    }
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

fn cast_size(name: &str) -> Option<u64> {
    Some(match name {
        "int8_t" | "uint8_t" | "char" | "bool" => 1,
        "int16_t" | "uint16_t" => 2,
        "int32_t" | "uint32_t" | "float" => 4,
        "int64_t" | "uint64_t" | "double" => 8,
        "int128_t" | "uint128_t" => 16,
        _ => return None,
    })
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, at: usize) -> Self {
        Self {
            text: text.as_bytes(),
            at,
        }
    }

    fn eat(&mut self, literal: &str) -> bool {
        if self.text[self.at.min(self.text.len())..].starts_with(literal.as_bytes()) {
            self.at += literal.len();
            true
        } else {
            false
        }
    }

    fn spaces(&mut self) {
        while self.text.get(self.at) == Some(&b' ') {
            self.at += 1;
        }
    }

    fn word(&mut self) -> Option<&'a str> {
        let start = self.at;
        while self
            .text
            .get(self.at)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        {
            self.at += 1;
        }
        (self.at > start)
            .then(|| std::str::from_utf8(&self.text[start..self.at]).ok())
            .flatten()
    }

    /// `*(T*)operand`; returns the end offset and the node.
    fn deref(&mut self, depth: usize) -> Option<(usize, Node)> {
        if depth > MAX_EXPR_DEPTH || !self.eat("*(") {
            return None;
        }
        let size = cast_size(self.word()?)?;
        if !self.eat("*)") {
            return None;
        }
        let operand = self.operand(depth + 1)?;
        Some((
            self.at,
            Node::Deref {
                size,
                operand: Box::new(operand),
            },
        ))
    }

    fn atom(&mut self, depth: usize) -> Option<Node> {
        // Unwrap integer widening/narrowing casts like `(uint64_t)v3` inside
        // pointer arithmetic (`*(uint8_t*)((uint64_t)v3 + 0x2e28)`).
        if depth <= MAX_EXPR_DEPTH && self.text.get(self.at) == Some(&b'(') {
            let saved = self.at;
            self.at += 1;
            self.spaces();
            if let Some(ty_word) = self.word()
                && matches!(
                    ty_word,
                    "uint64_t" | "int64_t" | "uintptr_t" | "intptr_t" | "uint32_t" | "int32_t"
                )
            {
                self.spaces();
                if self.eat(")") {
                    self.spaces();
                    if let Some(inner) = self.operand(depth + 1) {
                        return Some(inner);
                    }
                }
            }
            self.at = saved;
        }
        match self.text.get(self.at)? {
            b'*' => self.deref(depth).map(|(_, node)| node),
            // A constant address the constant-literal pass printed as the
            // named data it points at, with the address in a comment after
            // it (`&g_counter /* 0x4010 */`): the address, as printed
            // before that pass.
            b'&' => {
                self.at += 1;
                self.word()?;
                self.spaces();
                if !self.eat("/* 0x") {
                    return None;
                }
                let value = u64::from_str_radix(self.word()?, 16).ok()?;
                self.spaces();
                self.eat("*/").then_some(Node::Number(value))
            }
            b'0' if self.text.get(self.at + 1) == Some(&b'x') => {
                self.at += 2;
                let digits = self.word()?;
                u64::from_str_radix(digits, 16).ok().map(Node::Number)
            }
            byte if byte.is_ascii_alphabetic() || *byte == b'_' => {
                let start = self.at;
                let mut node = Node::Ident(self.word()?.to_owned());
                for _ in depth..MAX_EXPR_DEPTH {
                    if !self.eat("->field_") {
                        break;
                    }
                    self.word()?;
                    let text = std::str::from_utf8(&self.text[start..self.at]).ok()?;
                    node = Node::Field {
                        of: Box::new(node),
                        text: text.to_owned(),
                    };
                }
                // A call or an index is not a plain operand.
                if matches!(self.text.get(self.at), Some(b'(' | b'[' | b'-' | b'.')) {
                    return None;
                }
                Some(node)
            }
            byte if byte.is_ascii_digit() => {
                let digits = self.word()?;
                digits.parse().ok().map(Node::Number)
            }
            _ => None,
        }
    }

    fn operand(&mut self, depth: usize) -> Option<Node> {
        if !self.eat("(") {
            return self.atom(depth);
        }
        let base = self.atom(depth)?;
        self.spaces();
        let node = if self.eat(")") {
            return Some(base);
        } else if self.eat("+") || self.text.get(self.at) == Some(&b'-') {
            let negative = self.eat("-");
            self.spaces();
            let Node::Number(value) = self.atom(depth)? else {
                return None;
            };
            let value = i64::try_from(value).ok()?;
            Node::Offset(Box::new(base), if negative { -value } else { value })
        } else {
            return None;
        };
        self.spaces();
        self.eat(")").then_some(node)
    }
}

/// The value of a node: its text, its type when known, and whether this
/// layer changed it.
struct Shown {
    text: String,
    ty: Option<Ty>,
    rewritten: bool,
    kind: &'static str,
    /// The node is an address (a number), not a value.
    address: Option<u64>,
}

/// A base-type name as code: `unsigned long long` is words of letters,
/// digits and _, one space; anything else is escaped by [`crate::ident`].
fn safe_base_name(name: &str) -> String {
    let words = !name.is_empty()
        && !name.starts_with(' ')
        && !name.ends_with(' ')
        && !name.contains("  ")
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b' ');
    if words {
        name.to_owned()
    } else {
        crate::ident::display(name).into_owned()
    }
}

/// A type as the text prints it: every name a debug file or a caller chose
/// printable as code (see [`crate::ident`]), and a C++ reference as the
/// pointer it is passed and stored as, because the text reads through it
/// with `p->n`, `p + 8` and `f(p)`. What `types` lists and the signature of
/// an answer keep the reference.
fn safe_ty(ty: &Ty) -> Ty {
    match ty {
        Ty::Base {
            name,
            size,
            encoding,
        } => Ty::Base {
            name: safe_base_name(name),
            size: *size,
            encoding: *encoding,
        },
        Ty::Named { kind, name } => Ty::Named {
            kind: *kind,
            name: crate::ident::display(name).into_owned(),
        },
        Ty::Pointer { to, size, .. } => Ty::Pointer {
            to: Box::new(safe_ty(to)),
            size: *size,
            reference: false,
        },
        Ty::Array { of, count } => Ty::Array {
            of: Box::new(safe_ty(of)),
            count: *count,
        },
        Ty::Function(sig) => Ty::Function(Box::new(safe_signature(sig))),
        Ty::Qualified {
            ty,
            is_const,
            is_volatile,
        } => Ty::Qualified {
            ty: Box::new(safe_ty(ty)),
            is_const: *is_const,
            is_volatile: *is_volatile,
        },
        Ty::Unknown { reason, size } => Ty::Unknown {
            reason: crate::ident::display_text(reason).into_owned(),
            size: *size,
        },
        Ty::Void => Ty::Void,
    }
}

/// A signature as the text prints it ([`safe_ty`]), with its parameter names
/// and its calling convention made printable as code too.
pub(crate) fn safe_signature(sig: &Signature) -> Signature {
    let mut safe = sig.clone();
    safe.ret = sig.ret.as_ref().map(safe_ty);
    for (name, ty) in &mut safe.params {
        if !name.is_empty() {
            *name = crate::ident::display(name).into_owned();
        }
        *ty = safe_ty(ty);
    }
    safe.calling_convention = sig
        .calling_convention
        .as_deref()
        .map(|convention| crate::ident::display(convention).into_owned());
    safe
}

fn path_text(base: &str, path: &[PathStep], arrow: bool) -> String {
    let mut out = base.to_owned();
    let mut first = true;
    for (idx, step) in path.iter().enumerate() {
        match step {
            PathStep::Field(name) => {
                // Flatten primary single-inheritance `__base_0` wrappers when a
                // concrete member follows (`this->m_field` instead of
                // `this->__base_0.__base_0.m_field`).
                if name == "__base_0"
                    && path[idx + 1..]
                        .iter()
                        .any(|next| matches!(next, PathStep::Field(_)))
                {
                    continue;
                }
                out.push_str(if first && arrow { "->" } else { "." });
                // A member name of a type definition: one identifier.
                out.push_str(&crate::ident::display(name));
            }
            PathStep::Index(index) => {
                if first && arrow {
                    out = format!("{out}[0]");
                }
                out.push_str(&format!("[{index}]"));
            }
        }
        first = false;
    }
    out
}

impl Context<'_> {
    /// Follow typedefs and qualifiers to the type itself.
    fn strip(&self, ty: &Ty) -> Ty {
        let mut ty = ty.clone();
        for _ in 0..32 {
            ty = match ty {
                Ty::Qualified { ty, .. } => *ty,
                Ty::Named {
                    kind: DefKind::Typedef,
                    ref name,
                } => match self
                    .resolvers
                    .lookup(DefKind::Typedef, name)
                    .and_then(|def| def.target)
                {
                    Some(target) => target,
                    None => return ty,
                },
                other => return other,
            };
        }
        ty
    }

    fn aggregate(&self, ty: &Ty) -> Option<TypeDef> {
        match self.strip(ty) {
            Ty::Named {
                kind: kind @ (DefKind::Struct | DefKind::Union),
                name,
            } => self.resolvers.lookup(kind, &name),
            _ => None,
        }
    }

    /// Whether a value of `ty` has anything in it: an empty class of C++, and
    /// one made of such classes alone, has not. Of a class that is only
    /// declared nothing is known, and the answer is no.
    fn has_members(&self, ty: &Ty) -> bool {
        const MOST: usize = 64;
        let mut work = vec![ty.clone()];
        for _ in 0..MOST {
            let Some(ty) = work.pop() else {
                return false;
            };
            if !matches!(
                self.strip(&ty),
                Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                }
            ) {
                return true;
            }
            if let Some(class) = self.aggregate(&ty) {
                work.extend(class.fields.into_iter().take(MOST).map(|field| field.ty));
            }
        }
        true
    }

    /// The pointee of a pointer to a structure or union, after typedefs and
    /// qualifiers; None for anything else.
    fn aggregate_pointer(&self, ty: &Ty) -> Option<Ty> {
        let stripped = self.strip(ty);
        let Ty::Pointer { to, .. } = stripped else {
            return None;
        };
        self.aggregate(&to)?;
        Some(*to)
    }

    /// `base` points to `pointee`: the member at `offset` reached by an
    /// access of `size` bytes, as `p->field` or `p[k].field`, or one whole
    /// element of a pointer to scalars or pointers, as `p[k]`. None when no
    /// field or element of exactly `size` bytes starts there.
    fn field_member(
        &mut self,
        base: &str,
        pointee: &Ty,
        offset: i64,
        size: u64,
    ) -> Option<(String, Ty)> {
        u64::try_from(offset).ok()?;
        if self.is_scalar(pointee) {
            return self.member_with_arms(base, pointee, offset, size, &HashMap::new());
        }
        let element = self.size_of(pointee).filter(|size| *size > 0)?;
        let def = self.aggregate(pointee)?;
        self.member_in(None, base, pointee, &def, element, offset, size)
    }

    /// Whether a value of the type is one number or address. The bits of a
    /// `double` or `float` are copied: `*(uint64_t *)&args[1]`.
    fn is_scalar(&self, ty: &Ty) -> bool {
        match self.strip(ty) {
            Ty::Base {
                encoding: Encoding::Float,
                size,
                ..
            } => matches!(size, 4 | 8),
            Ty::Base { encoding, .. } => encoding != Encoding::Other,
            Ty::Pointer { .. }
            | Ty::Named {
                kind: DefKind::Enum,
                ..
            } => true,
            _ => false,
        }
    }

    /// [`Context::field_member`] with the aggregate and its size already
    /// resolved (a plan resolves them once for every use).
    fn member_in(
        &mut self,
        ident: Option<&str>,
        base: &str,
        pointee: &Ty,
        def: &TypeDef,
        element: u64,
        offset: i64,
        size: u64,
    ) -> Option<(String, Ty)> {
        let offset = u64::try_from(offset).ok()?;
        let index = offset / element;
        let within = offset % element;
        let active = ident
            .map(|id| self.active_arms_for_var(id))
            .unwrap_or_default();
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        if let Some((path, ty)) = self.member_lookup_with_arms(def, within, size, &active) {
            if path.is_empty() {
                return None;
            }
            if self
                .ambiguous_union_prefix(pointee, within, size, &path, &active)
                .is_some()
            {
                return None;
            }
            return Some((path_text(&base, &path, index == 0), ty));
        }
        if !active.is_empty()
            && let Some((path, field_ty, byte_rem)) = layout::member_containing_with_arms(
                def,
                within,
                size,
                &self.abi,
                &self.resolvers,
                &active,
            )
        {
            let (expr, access_ty) = format_widened_member_access(
                &path_text(&base, &path, index == 0),
                matches!(self.strip(&field_ty), Ty::Array { .. }),
                size,
                byte_rem,
            )?;
            return Some((expr, access_ty));
        }
        None
    }

    /// The address of the member that starts at `offset`, as `&p->field`:
    /// the member of exactly `size` bytes there (the width the stored
    /// pointer's elements have), else the outermost named member that
    /// starts there. None when no member starts at `offset`.
    fn member_address(
        &mut self,
        base: &str,
        pointee: &Ty,
        def: &TypeDef,
        element: u64,
        offset: i64,
        size: u64,
    ) -> Option<String> {
        if let Some((member, _)) = self.member_in(None, base, pointee, def, element, offset, size) {
            return Some(format!("&{member}"));
        }
        self.member_start(base, pointee, def, element, u64::try_from(offset).ok()?)
    }

    /// The outermost named member that starts at `offset`, as `&p->field`.
    fn member_start(
        &mut self,
        base: &str,
        pointee: &Ty,
        def: &TypeDef,
        element: u64,
        offset: u64,
    ) -> Option<String> {
        let index = offset / element;
        let within = offset % element;
        let field = def.fields.iter().find(|field| {
            field.bits.is_none() && !field.name.is_empty() && field.offset == within
        })?;
        let path = [PathStep::Field(field.name.clone())];
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        Some(format!("&{}", path_text(&base, &path, index == 0)))
    }

    /// Active struct-pointer variables eligible for bitfield read/write synthesis.
    fn bitfield_struct_pointers(&self, header_shown: bool) -> Vec<super::bitfield::StructPtr> {
        let mut out = Vec::new();
        for (ident, var) in &self.vars {
            let active = var.applied || (header_shown && self.header_registers.contains(ident));
            if !active {
                continue;
            }
            let Some(pointee) = self.aggregate_pointer(&var.ty) else {
                continue;
            };
            let Some(def) = self.aggregate(&pointee) else {
                continue;
            };
            let Some(element) = self.size_of(&pointee).filter(|s| *s > 0) else {
                continue;
            };
            out.push(super::bitfield::StructPtr {
                shown: self.display(ident),
                pointee,
                def,
                element,
            });
        }
        out
    }

    /// Synthesizes bitfield reads/writes on a line after its struct-pointer
    /// and variable edits have been planned.
    fn try_rewrite_bitfield_line(
        &mut self,
        line: &SourceLine,
        line_edits: &[LineEdit],
        ptrs: &[super::bitfield::StructPtr],
    ) -> Option<LineEdit> {
        // Fast skip: bitfield accesses require a raw pointer dereference `*(...*)`.
        if !line.text.contains("*(") {
            return None;
        }
        let rendered = render_one_line(&line.text, line_edits);
        let indent = rendered.len() - rendered.trim_start().len();
        let (rewritten, used_types) =
            super::bitfield::rewrite_line(&rendered[indent..], ptrs, &self.abi, &self.resolvers)?;
        for ty in &used_types {
            self.note_type(ty);
        }
        let orig_indent = line.text.len() - line.text.trim_start().len();
        Some(LineEdit {
            start: orig_indent,
            end: line.text.len(),
            text: rewritten,
            kind: "bitfield",
            was: line.text[orig_indent..].to_owned(),
            declared: None,
        })
    }

    /// The edits a pointer variable's applied or declared type allows once
    /// it points to a structure: the declaration, the first pointer cast
    /// after its declarator, and every use whose meaning depends on its
    /// elements. A subscript, dereference or cast-dereference whose byte
    /// offset is a member of exactly the access width becomes the member;
    /// an address step to where a member starts becomes `&p->member`; any
    /// other such use is printed through a cast to the pointer type the
    /// stored text declared, so C reads the bytes it read before, and is
    /// listed in the reply's `fields_unresolved`.
    ///
    /// The candidates are the applied variables and, when the prototype
    /// replaces the header, the parameters whose type it shows. A variable
    /// that has a use no cast can keep (an increment, a compound
    /// assignment, its address) is left as it is. Every line is scanned
    /// once for the uses of all candidates.
    fn plan_struct_pointers(
        &mut self,
        lines: &[SourceLine],
        prototype_rewrites_header: bool,
        header_shown: bool,
    ) -> Vec<Vec<LineEdit>> {
        let mut planned: Vec<Vec<LineEdit>> = vec![Vec::new(); lines.len()];
        let mut candidates: Vec<(String, bool)> = self
            .vars
            .iter()
            .filter_map(|(ident, var)| {
                if var.applied {
                    Some((ident.clone(), false))
                } else if header_shown
                    && self.header_registers.contains(ident)
                    && self.printed_pointers.contains_key(ident)
                {
                    Some((ident.clone(), true))
                } else {
                    None
                }
            })
            .collect();
        if candidates.is_empty() {
            return planned;
        }
        candidates.sort();
        let sorted: Vec<Vec<&crate::decompile::tokens::Token>> =
            lines.iter().map(in_order).collect();
        let mut uses: HashMap<String, Vec<(usize, usize)>> = candidates
            .iter()
            .map(|(ident, _)| (ident.clone(), Vec::new()))
            .collect();
        for (line_index, tokens) in sorted.iter().enumerate() {
            for (index, token) in tokens.iter().enumerate() {
                if !matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                    continue;
                }
                if let Some(ident) = token_text(&lines[line_index].text, token)
                    && let Some(list) = uses.get_mut(ident)
                    && self
                        .homes
                        .get(ident)
                        .is_none_or(|home| home.declared != line_index && home.copied != line_index)
                {
                    list.push((line_index, index));
                }
            }
        }
        for (ident, parameter) in candidates {
            let occurrences = uses.remove(&ident).unwrap_or_default();
            match self.plan_one(
                &ident,
                parameter,
                lines,
                &sorted,
                &occurrences,
                prototype_rewrites_header,
            ) {
                Ok(None) => {}
                Ok(Some((edits, kept))) => {
                    self.note_used(&ident);
                    if !parameter {
                        self.declared_vars.insert(ident.clone());
                    }
                    for (line_index, edit) in edits {
                        planned[line_index].push(edit);
                    }
                    if parameter
                        && self.only_target_unknown(&ident, &kept, lines, &sorted, &occurrences)
                    {
                        self.silent_reads.push(ident);
                    } else {
                        self.fields_kept.extend(kept);
                    }
                }
                Err(reason) if parameter => {
                    // The header shows the declared type, and a use of the
                    // parameter that steps by the stored elements stays as
                    // printed: the answer must say so.
                    self.note_step_unresolved(&ident, reason);
                }
                Err(reason) => {
                    self.variables_unresolved.insert(ident, reason);
                }
            }
        }
        planned
    }

    /// The edits one candidate allows (see
    /// [`Context::plan_struct_pointers`]) with a row for each use kept
    /// through a cast, None when its declared type needs none, or why it
    /// allows none. `occurrences` are its tokens as (line, index into that
    /// line's sorted tokens).
    #[allow(clippy::type_complexity)]
    fn plan_one(
        &mut self,
        ident: &str,
        parameter: bool,
        lines: &[SourceLine],
        sorted: &[Vec<&crate::decompile::tokens::Token>],
        occurrences: &[(usize, usize)],
        prototype_rewrites_header: bool,
    ) -> Result<Option<(Vec<(usize, LineEdit)>, Vec<KeptUse>)>, &'static str> {
        let var = self
            .vars
            .get(ident)
            .cloned()
            .ok_or("the saved variable is not a parameter or local of this text")?;
        let pointee = self.aggregate_pointer(&var.ty);
        if pointee.is_none() && !parameter {
            return Err("the applied type is not a pointer to a declared struct or union");
        }
        if lines.iter().all(|line| line.tokens.is_empty()) {
            return Err("the stored pseudocode has no tokens, so its declaration cannot be read");
        }
        let element = *self.printed_pointers.get(ident).ok_or(
            "the stored text does not declare it as a pointer whose element type is known",
        )?;
        // A parameter whose declared pointer steps by the elements the
        // stored text counts in keeps every use as printed.
        if parameter && pointee.is_none() && self.pointer_element_size(&var.ty) == Some(element) {
            return Ok(None);
        }
        let rendered = c::render(&safe_ty(&var.ty), "");
        if !parameter && (rendered.is_empty() || rendered.chars().any(crate::ident::hides_text)) {
            return Err("the applied type cannot be written as a C declaration");
        }
        // A pointer spelling ends in `*` and sits next to the name; a
        // typedef to one needs the space between it and the name.
        let declaration_text = if rendered.ends_with('*') {
            rendered.clone()
        } else {
            format!("{rendered} ")
        };
        let element_i64 = i64::try_from(element).map_err(|_| "its element size is not usable")?;
        // The structure, resolved once for every use.
        let layout = match &pointee {
            Some(pointee) => {
                let size = self.size_of(pointee).filter(|size| *size > 0);
                match (self.aggregate(pointee), size) {
                    (Some(def), Some(size)) => Some((pointee.clone(), def, size)),
                    _ => None,
                }
            }
            None => None,
        };
        let shown = self.display(ident);
        // A rejected plan must not leave the types it looked at in the
        // reply's `types_used`, nor count its unresolved lookups.
        let used_types = self.used_types.clone();
        let member_lookups_cut = self.member_lookups_cut;
        let outcome = (|| -> Result<(Vec<(usize, LineEdit)>, Vec<KeptUse>), &'static str> {
            let mut edits: Vec<(usize, LineEdit)> = Vec::new();
            let mut declarations: Vec<(usize, Option<LineEdit>, String)> = Vec::new();
            // Uses kept through a cast: line, token range, whether a postfix
            // operator follows, the range of the use and why.
            type Held = (usize, Range<usize>, bool, Range<usize>, KeptReason);
            let mut kept: Vec<Held> = Vec::new();
            let field = |this: &mut Self, offset: Option<i64>, size: u64| {
                let (pointee, def, element) = layout.as_ref()?;
                this.member_in(Some(ident), &shown, pointee, def, *element, offset?, size)
            };
            for &(line_index, index) in occurrences {
                self.current_line = line_index;
                let line = &lines[line_index];
                let text = line.text.as_str();
                let tokens = &sorted[line_index];
                let token = tokens[index];
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                // A declarator, with or without a type token.
                if let Some((type_start, type_end, declaration)) =
                    self.declaration_at(line, tokens, index, element)
                {
                    let header = line.tokens.iter().any(|token| {
                        token.kind == TokenKind::Function
                            && token.entity
                                == Some(EntityRef::Address {
                                    address: self.entry,
                                })
                    });
                    if parameter {
                        // The prototype that replaces the header declares
                        // it; a second declaration would keep the stored
                        // type where it is.
                        if !header {
                            return Err(
                                "it is declared again in the body, where the prototype's type does not hold",
                            );
                        }
                        declarations.push((line_index, None, declaration));
                        continue;
                    }
                    // A prototype replaces the header line, including a
                    // declaration edit planned on it: leave the variable
                    // alone rather than change its uses and not its
                    // declaration.
                    if header && prototype_rewrites_header {
                        return Err(
                            "a prototype replaces the header line, so its declaration cannot change",
                        );
                    }
                    declarations.push((
                        line_index,
                        Some(LineEdit {
                            start: type_start,
                            end: type_end,
                            text: declaration_text.clone(),
                            kind: "declaration",
                            was: declaration.clone(),
                            declared: None,
                        }),
                        declaration,
                    ));
                    continue;
                }
                // `p[k]` with a constant k in elements of the stored type.
                if let Some((close, elements)) = subscript(text, tokens, index) {
                    let offset = elements.checked_mul(element_i64);
                    match field(self, offset, element) {
                        Some((member, ty)) => edits.push((
                            line_index,
                            LineEdit {
                                start,
                                end: close,
                                text: member,
                                kind: "field",
                                was: text[start..close].to_owned(),
                                declared: Some(ty),
                            },
                        )),
                        None => kept.push((
                            line_index,
                            start..end,
                            true,
                            start..close,
                            no_member_reason(layout.is_some(), offset, element),
                        )),
                    }
                    continue;
                }
                // `*p`: the value at offset 0.
                if let Some(previous) = previous_nonempty(tokens, index)
                    && previous.kind == TokenKind::Operator
                    && text.get(previous.start as usize..start) == Some("*")
                {
                    match field(self, Some(0), element) {
                        Some((member, ty)) => edits.push((
                            line_index,
                            LineEdit {
                                start: previous.start as usize,
                                end,
                                text: member,
                                kind: "field",
                                was: text[previous.start as usize..end].to_owned(),
                                declared: Some(ty),
                            },
                        )),
                        None => kept.push((
                            line_index,
                            start..end,
                            false,
                            previous.start as usize..end,
                            no_member_reason(layout.is_some(), Some(0), element),
                        )),
                    }
                    continue;
                }
                // `p + k` (with the bytes in a comment): an address k
                // elements on, read through a cast-dereference or used as a
                // value.
                if let Some((elements, stop)) = self.element_step(text, tokens, index) {
                    let offset = elements.checked_mul(element_i64);
                    if let Some((deref_start, deref_end, width)) =
                        cast_dereference_around(text, tokens, index, stop)
                    {
                        match field(self, offset, width) {
                            Some((member, ty)) => edits.push((
                                line_index,
                                LineEdit {
                                    start: deref_start,
                                    end: deref_end,
                                    text: member,
                                    kind: "field",
                                    was: text[deref_start..deref_end].to_owned(),
                                    declared: Some(ty),
                                },
                            )),
                            None => kept.push((
                                line_index,
                                start..end,
                                false,
                                deref_start..deref_end,
                                no_member_reason(layout.is_some(), offset, width),
                            )),
                        }
                        continue;
                    }
                    let address = if address_value_context(text, start, stop, ident) {
                        match (&layout, offset) {
                            (Some((pointee, def, size)), Some(offset)) => {
                                self.member_address(&shown, pointee, def, *size, offset, element)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    match address {
                        Some(member) => edits.push((
                            line_index,
                            LineEdit {
                                start,
                                end: stop,
                                text: member,
                                kind: "field_address",
                                was: text[start..stop].to_owned(),
                                declared: None,
                            },
                        )),
                        None => {
                            let reason = if address_value_context(text, start, stop, ident) {
                                no_member_reason(layout.is_some(), offset, 0)
                            } else {
                                KeptReason::Said(
                                    "the address it steps to takes part in more arithmetic, a comparison or its own assignment, so it keeps the stored pointer type",
                                )
                            };
                            kept.push((line_index, start..end, false, start..stop, reason));
                        }
                    }
                    continue;
                }
                // A use that does not depend on the element size.
                if safe_value_use(text, start, end) {
                    continue;
                }
                if changes_pointer(text, start, end) {
                    return Err(
                        "a use of it steps it by elements in place or takes its address, which no cast can keep",
                    );
                }
                // The use as listed: with the subscript that follows it.
                let bracket = end + (text[end..].len() - text[end..].trim_start().len());
                let use_end = if text.as_bytes().get(bracket) == Some(&b'[') {
                    skip_balanced(text.as_bytes(), bracket, b'[', b']').unwrap_or(end)
                } else {
                    end
                };
                kept.push((
                    line_index,
                    start..end,
                    postfix_follows(text, end),
                    start..use_end,
                    KeptReason::Said(
                        "a use of it depends on its element type (a dynamic index or other arithmetic)",
                    ),
                ));
            }
            if occurrences.is_empty() {
                return Err(if lines.iter().all(|line| line.tokens.is_empty()) {
                    "the stored pseudocode has no tokens, so its declaration cannot be read"
                } else {
                    "the stored pseudocode has no token for it"
                });
            }
            if declarations.is_empty() {
                return Err(
                    "no declaration of it with a known element type was found in the stored text",
                );
            }
            // Every declaration spells the same old type.
            let old = normalized_type(declarations[0].2.trim());
            if declarations
                .iter()
                .any(|(_, _, declaration)| normalized_type(declaration.trim()) != old)
            {
                return Err("its declarations spell different pointer types");
            }
            let old_spelling = declarations[0].2.trim().to_owned();
            if old_spelling.chars().any(crate::ident::hides_text) {
                return Err("the stored pointer type cannot be written as a cast");
            }
            for (line_index, declaration, _) in declarations {
                let Some(declaration) = declaration else {
                    continue;
                };
                let line = &lines[line_index];
                let ident_end = declaration.end + ident.len();
                edits.push((line_index, declaration));
                // Only an initializer cast that is the outermost value it
                // starts with may change with the declaration. One inside
                // arithmetic is left as it is: its operand's type decides
                // the arithmetic.
                let cast = line
                    .tokens
                    .iter()
                    .filter(|token| token.kind == TokenKind::Type)
                    .filter(|token| token.start as usize >= ident_end)
                    .filter_map(|token| {
                        let text = token_text(&line.text, token)?;
                        let inner = text.strip_prefix('(').and_then(|c| c.strip_suffix(')'))?;
                        inner.contains('*').then_some((token, inner))
                    })
                    .min_by_key(|(token, _)| token.start);
                if let Some((token, inner)) = cast
                    && cast_is_outermost(&line.text, ident_end, token)
                    && normalized_type(inner) == old
                {
                    edits.push((
                        line_index,
                        LineEdit {
                            start: token.start as usize,
                            end: token.start as usize + usize::from(token.len),
                            text: format!("({rendered})"),
                            kind: "declaration_cast",
                            was: token_text(&line.text, token).unwrap_or_default().to_owned(),
                            declared: None,
                        },
                    ));
                }
            }
            // Under the new declaration a raw step of it would count in
            // the structure's size: each kept use reads through the stored
            // pointer type instead.
            let mut rows = Vec::with_capacity(kept.len());
            let small = |at: usize| u32::try_from(at).map_err(|_| "the function is too large");
            for (line_index, Range { start, end }, postfix, shown_use, reason) in kept {
                let text = if postfix {
                    format!("(({old_spelling}){shown})")
                } else {
                    format!("({old_spelling}){shown}")
                };
                rows.push(KeptUse {
                    line: small(line_index)?,
                    at: small(start)?,
                    start: small(shown_use.start)?,
                    end: small(shown_use.end)?,
                    reason,
                });
                edits.push((
                    line_index,
                    LineEdit {
                        start,
                        end,
                        text,
                        kind: "stored_pointer_cast",
                        was: lines[line_index].text[start..end].to_owned(),
                        declared: None,
                    },
                ));
            }
            Ok((edits, rows))
        })();
        if outcome.is_err() {
            self.used_types = used_types;
            self.member_lookups_cut = member_lookups_cut;
        }
        outcome.map(Some)
    }

    /// `p + k` or `p - k` from `tokens[index]` on, with a constant `k` in
    /// the stored pointer's elements and, optionally, the bytes it makes in
    /// a comment after it (`p + 0xa62b /* 0x53158 bytes */`): the signed
    /// element count and the end of the step. None unless the step is the
    /// whole operand (nothing that continues the arithmetic follows).
    fn element_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<(i64, usize)> {
        let base = tokens[index];
        let end = base.start as usize + usize::from(base.len);
        let op_index = next_nonempty_index(tokens, index)?;
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator || !text.get(end..op_start)?.trim().is_empty() {
            return None;
        }
        let negative = match text.get(op_start..op_end)? {
            "+" => false,
            "-" => true,
            _ => return None,
        };
        if !step_context_allows(text, tokens, index) {
            return None;
        }
        let operand = next_nonempty_index(tokens, op_index)?;
        if !text
            .get(op_end..tokens[operand].start as usize)?
            .trim()
            .is_empty()
        {
            return None;
        }
        let (value, mut stop) = self.step_operand(text, tokens, operand).ok()?;
        let rest = text.get(stop..)?;
        let trimmed = rest.trim_start();
        if trimmed.starts_with("/*") {
            let close = trimmed.find("*/")?;
            stop += rest.len() - trimmed.len() + close + 2;
        }
        if !ends_step_operand(text.get(stop..)?) {
            return None;
        }
        let elements = if negative {
            value.checked_neg()?
        } else {
            value
        };
        Some((elements, stop))
    }

    /// The declaration type range and text at `tokens[index]`, when that
    /// token declares `ident` as a pointer: the adjacent type token, or,
    /// where the emitter left no type token (its top declaration block and
    /// the function's header), the type text before the name.
    fn declaration_at(
        &self,
        line: &SourceLine,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
        element: u64,
    ) -> Option<(usize, usize, String)> {
        let token = tokens[index];
        let start = token.start as usize;
        if let Some(previous) = previous_nonempty(tokens, index)
            && previous.kind == TokenKind::Type
        {
            let previous_start = previous.start as usize;
            let previous_end = previous_start + usize::from(previous.len);
            if previous_end == start
                && let Some(text) = line.text.get(previous_start..start)
                && text.ends_with('*')
                && !text.starts_with('(')
            {
                return Some((previous_start, start, text.to_owned()));
            }
        }
        let end = start + usize::from(token.len);
        if token.kind == TokenKind::Param
            && let Some((type_start, ty)) = header_parameter_type(line, start, end)
        {
            return (element_size(pointee_type(ty), &self.abi, &self.resolvers) == Some(element))
                .then(|| (type_start, start, ty.to_owned()));
        }
        let raw = line.text.get(..start)?;
        let prefix = raw.trim();
        let after = line.text.get(end..)?.trim_start();
        if !prefix.ends_with('*')
            || prefix.starts_with('(')
            || !after
                .chars()
                .next()
                .is_some_and(|c| matches!(c, '=' | ';' | ','))
        {
            return None;
        }
        let head = pointee_type(prefix);
        if element_size(head, &self.abi, &self.resolvers) != Some(element) {
            return None;
        }
        let type_start = raw.len() - raw.trim_start().len();
        Some((type_start, start, raw.get(type_start..)?.to_owned()))
    }

    /// Note the applied variables and slots that produced no edit and why.
    fn note_unresolved(&mut self, lines: &[SourceLine]) {
        let no_tokens = lines.iter().all(|line| line.tokens.is_empty());
        let has_token = |ident: &str| {
            lines.iter().any(|line| {
                line.tokens.iter().any(|token| {
                    matches!(token.kind, TokenKind::Param | TokenKind::Local)
                        && token_text(&line.text, token) == Some(ident)
                })
            })
        };
        for (ident, var) in &self.vars {
            if !var.applied
                || self.used_variables.contains(ident)
                || self.variables_unresolved.contains_key(ident)
            {
                continue;
            }
            let reason = if no_tokens {
                "the stored pseudocode has no tokens, so its declaration cannot be read"
            } else if !has_token(ident) {
                "the stored pseudocode has no token for it"
            } else {
                "no declaration of it with a known element type was found in the stored text"
            };
            self.variables_unresolved.insert(ident.clone(), reason);
        }
        for var in self.slots.values() {
            if !var.applied
                || self.used_variables.contains(&var.key)
                || self.variables_unresolved.contains_key(&var.key)
            {
                continue;
            }
            self.variables_unresolved.insert(
                var.key.clone(),
                "the stored pseudocode has no access through the stack slot",
            );
        }
    }

    /// Whether the type is a pointer or array, following typedefs.
    fn pointer_like(&self, ty: &Ty) -> bool {
        matches!(self.strip(ty), Ty::Pointer { .. } | Ty::Array { .. })
    }

    /// The bytes one element of a pointer (or array) type takes, from the
    /// declared layout.
    fn pointer_element_size(&self, ty: &Ty) -> Option<u64> {
        match self.strip(ty) {
            Ty::Pointer { to, .. } => self.size_of(&to).filter(|size| *size > 0),
            Ty::Array { of, .. } => self.size_of(&of).filter(|size| *size > 0),
            _ => None,
        }
    }

    fn note_step_unresolved(&mut self, ident: &str, reason: &'static str) {
        self.steps_unresolved
            .entry(ident.to_owned())
            .or_insert(reason);
    }

    /// Whether C adds the bytes the text says to an address of type `ty`:
    /// one that is no pointer, or points to single bytes or to `void`, which
    /// the compilers that accept such a step count in bytes.
    fn steps_by_bytes(&self, ty: &Ty) -> bool {
        self.pointee(ty).is_none_or(|element| {
            matches!(self.strip(&element), Ty::Void) || self.size_of(&element) == Some(1)
        })
    }

    /// Note the variable at `start..end` if the text steps it in bytes and
    /// shows it with a type whose elements C counts instead.
    fn note_variable_step(&mut self, text: &str, start: usize, end: usize) {
        if !is_stepped(text, start, end) {
            return;
        }
        let ident = &text[start..end];
        let Some(var) = self.vars.get(ident) else {
            return;
        };
        let in_bytes = match self.stored_decl(ident) {
            // The stored text counts in elements itself.
            Some(StoredDecl::Pointer { element: stored }) => {
                let shown = self.pointer_element_size(&var.ty);
                stored.is_some() && shown.is_some() && stored != shown
            }
            // Under the integer it is declared as, C adds bytes too.
            Some(StoredDecl::Base) => {
                self.declared_vars.contains(ident)
                    || !var.applied && self.header_registers.contains(ident)
            }
            None => self.signature_shown || var.applied,
        };
        if in_bytes && !self.steps_by_bytes(&var.ty) {
            self.note_step_unresolved(ident, STEP_IN_BYTES);
        }
    }

    /// A typed pointer used as the right operand of `+`/`-`: C scales the
    /// other operand by the element size, but the stored text added bytes.
    fn pointer_rhs_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<&'static str> {
        let base = tokens[index];
        let start = base.start as usize;
        let end = start + usize::from(base.len);
        let ident = text.get(start..end)?;
        let var = self.vars.get(ident)?;
        if !self.pointer_like(&var.ty) || !matches!(self.stored_decl(ident), Some(StoredDecl::Base))
        {
            return None;
        }
        let previous = previous_nonempty(tokens, index)?;
        if previous.kind == TokenKind::Operator
            && matches!(token_text(text, previous), Some("+" | "-"))
        {
            return Some("a step of it is added to another value, so it was left as printed");
        }
        None
    }

    /// A constant byte step of a typed pointer, `p ± constant`, printed in
    /// the pointer's elements (`p + 1` for four bytes of a `uint32_t *`), or
    /// through `(char*)` when the step is no whole element. None when this
    /// is not a step of the typed pointer itself.
    fn pointer_step(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<StepAction> {
        let base = tokens[index];
        let start = base.start as usize;
        let end = start + usize::from(base.len);
        let ident = text.get(start..end)?;
        let var = self.vars.get(ident)?;
        let ty = var.ty.clone();
        if !self.pointer_like(&ty) {
            return None;
        }
        // The step may change only where the text shows the declaration
        // with the applied pointer type: an integer declaration plus
        // element-scaled steps would mean other bytes in C. Applied
        // variables get a rewritten declaration (the planner records it);
        // a signature's parameters get the rewritten prototype.
        let declared = self.declared_vars.contains(ident)
            || (!var.applied && self.signature_shown && self.header_registers.contains(ident));
        if !declared {
            return self.detect_step(text, tokens, index).then_some(
                StepAction::Unresolved(
                    "its declaration does not show the applied pointer type on this page, so a step of it was left as printed",
                ),
            );
        }
        // The stored text already scales a pointer it declares as one.
        match self.stored_decl(ident) {
            Some(StoredDecl::Pointer { element }) => {
                // A stored step is scaled for the stored pointee; the
                // applied type must not change it under the same step. A
                // use that is no step is left to the other paths.
                if self.detect_step(text, tokens, index)
                    && let (Some(stored), Some(applied)) = (element, self.pointer_element_size(&ty))
                    && stored != applied
                {
                    return Some(StepAction::Unresolved(
                        "its element size changed with the applied type, so a step printed for the stored type was left as printed",
                    ));
                }
                return None;
            }
            Some(StoredDecl::Base) => {}
            None => {
                return self.detect_step(text, tokens, index).then_some(
                    StepAction::Unresolved(
                        "its declaration is not on this page or is inconsistent, so a step of it was left as printed",
                    ),
                );
            }
        }
        let op_index = next_nonempty_index(tokens, index)?;
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator {
            return None;
        }
        let sign = match text.get(op_start..op_end)? {
            "+" => 1i128,
            "-" => -1i128,
            _ => return None,
        };
        if !text.get(end..op_start)?.chars().all(char::is_whitespace) {
            return None;
        }
        // Only arithmetic on the pointer value itself: not on a dereference,
        // a cast to an integer or the result of another operation.
        if !step_context_allows(text, tokens, index) {
            return None;
        }
        let lit_index = next_nonempty_index(tokens, op_index)?;
        let literal = tokens[lit_index];
        let lit_start = literal.start as usize;
        if !text
            .get(op_end..lit_start)?
            .chars()
            .all(char::is_whitespace)
        {
            return None;
        }
        let (constant, lit_end) = match self.step_operand(text, tokens, lit_index) {
            Ok(found) => found,
            Err(reason) => {
                return self
                    .dynamic_step(text, tokens, start, sign, lit_index, ident)
                    .or(Some(StepAction::Unresolved(reason)));
            }
        };
        // The constant must be the whole step. `p + 4 + i` scaled to
        // `p + 1 + i` would make C scale `i` too, and `p + 8 * i` is a step
        // of `8 * i`, not of 8.
        if !ends_step_operand(text.get(lit_end..)?) {
            return Some(StepAction::Unresolved(
                "a step of it continues past its constant, so it was left as printed",
            ));
        }
        let Some(element) = self.pointer_element_size(&ty) else {
            return Some(StepAction::Unresolved(
                "a step of it is through a pointer with no known element size, so it was left as printed",
            ));
        };
        let delta = sign * i128::from(constant);
        if delta == 0 {
            return None;
        }
        let element = i128::from(element);
        if delta % element == 0 {
            let count = delta / element;
            let (mark, magnitude) = if count < 0 {
                ('-', count.unsigned_abs())
            } else {
                ('+', count as u128)
            };
            let number = if magnitude < 10 {
                magnitude.to_string()
            } else {
                format!("0x{magnitude:x}")
            };
            let replacement = format!("{mark} {number}");
            if replacement == text[op_start..lit_end] {
                return None;
            }
            self.steps_scaled += 1;
            self.note_used(ident);
            self.variables_unresolved.remove(ident);
            return Some(StepAction::Edit(
                LineEdit {
                    start: op_start,
                    end: lit_end,
                    text: replacement,
                    kind: "step",
                    was: text[op_start..lit_end].to_owned(),
                    declared: None,
                },
                false,
            ));
        }
        let (mark, magnitude) = if delta < 0 {
            ('-', delta.unsigned_abs())
        } else {
            ('+', delta as u128)
        };
        let number = if magnitude < 10 {
            magnitude.to_string()
        } else {
            format!("0x{magnitude:x}")
        };
        let shown = self.display(ident);
        self.steps_scaled += 1;
        self.note_used(ident);
        self.variables_unresolved.remove(ident);
        if let (Ok(bytes), Ok(element)) = (u64::try_from(delta), u64::try_from(element))
            && address_value_context(text, start, lit_end, ident)
            && let Some(pointee) = self.aggregate_pointer(&ty)
            && let Some(def) = self.aggregate(&pointee)
            && let Some(member) = self.member_start(&shown, &pointee, &def, element, bytes)
        {
            return Some(StepAction::Edit(
                LineEdit {
                    start,
                    end: lit_end,
                    text: member,
                    kind: "field_address",
                    was: text[start..lit_end].to_owned(),
                    declared: None,
                },
                true,
            ));
        }
        Some(StepAction::Edit(
            LineEdit {
                start,
                end: lit_end,
                text: format!("(char*){shown} {mark} {number}"),
                kind: "step",
                was: text[start..lit_end].to_owned(),
                declared: None,
            },
            true,
        ))
    }

    /// A non-constant byte step of a typed pointer: C scales `base + n`, so
    /// the step is printed through `(char*)`, and a pointer-typed step is
    /// printed as an address. Only a step of one further token is
    /// rewritten; a larger expression stays as printed and is reported.
    fn dynamic_step(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        start: usize,
        sign: i128,
        operand_index: usize,
        ident: &str,
    ) -> Option<StepAction> {
        let operand = tokens[operand_index];
        let operand_start = operand.start as usize;
        let operand_end = operand_start + usize::from(operand.len);
        if !matches!(
            operand.kind,
            TokenKind::Param | TokenKind::Local | TokenKind::Global
        ) {
            return None;
        }
        // The operand must be the whole step: nothing that continues an
        // expression may follow it.
        if let Some(next) = next_nonempty_index(tokens, operand_index) {
            let following = tokens[next];
            if !matches!(token_text(text, following), Some(";" | ")" | "," | "]")) {
                return None;
            }
        }
        let rhs = text.get(operand_start..operand_end)?;
        // A frame slot and a global have their names by their place.
        let named = self.named_place(rhs, operand_start, operand.kind);
        let shown_rhs = named.map_or_else(|| self.display(rhs), |edit| edit.text);
        let rhs = if self
            .vars
            .get(rhs)
            .is_some_and(|var| self.pointer_like(&var.ty))
        {
            format!("(uintptr_t){shown_rhs}")
        } else {
            shown_rhs
        };
        let mark = if sign < 0 { '-' } else { '+' };
        let replacement = format!("(char*){} {mark} {rhs}", self.display(ident));
        let was = text.get(start..operand_end)?.to_owned();
        if replacement == was {
            return None;
        }
        self.steps_scaled += 1;
        self.note_used(ident);
        self.variables_unresolved.remove(ident);
        Some(StepAction::Edit(
            LineEdit {
                start,
                end: operand_end,
                text: replacement,
                kind: "step",
                was,
                declared: None,
            },
            true,
        ))
    }

    /// Whether the tokens after a typed pointer name are `±` and a constant:
    /// a step this layer must rewrite or report, rather than an unrelated
    /// expression.
    fn detect_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> bool {
        let base = tokens[index];
        let end = base.start as usize + usize::from(base.len);
        let Some(op_index) = next_nonempty_index(tokens, index) else {
            return false;
        };
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator
            || !matches!(text.get(op_start..op_end), Some("+" | "-"))
            || !text
                .get(end..op_start)
                .is_some_and(|gap| gap.trim().is_empty())
            || !step_context_allows(text, tokens, index)
        {
            return false;
        }
        next_nonempty_index(tokens, op_index).is_some()
    }

    /// The constant operand at `index`: a literal, or a `-` operator before
    /// one. The end offset of the operand is returned with its value.
    fn step_operand(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Result<(i64, usize), &'static str> {
        let token = tokens[index];
        let start = token.start as usize;
        let end = start + usize::from(token.len);
        let Some(text_at) = text.get(start..end) else {
            return Err("a step of it is not a constant byte offset, so it was left as printed");
        };
        if token.kind == TokenKind::Literal {
            return step_constant(text_at)
                .map(|value| (value, end))
                .ok_or("a step of it is not a constant byte offset, so it was left as printed");
        }
        if token.kind == TokenKind::Operator && text_at == "-" {
            let Some(inner_index) = next_nonempty_index(tokens, index) else {
                return Err(
                    "a step of it is not a constant byte offset, so it was left as printed",
                );
            };
            let inner = tokens[inner_index];
            let inner_start = inner.start as usize;
            let inner_end = inner_start + usize::from(inner.len);
            if inner.kind != TokenKind::Literal
                || !text
                    .get(end..inner_start)
                    .is_some_and(|gap| gap.trim().is_empty())
            {
                return Err(
                    "a step of it is not a constant byte offset, so it was left as printed",
                );
            }
            let value = text
                .get(inner_start..inner_end)
                .and_then(step_constant)
                .ok_or("a step of it is not a constant byte offset, so it was left as printed")?;
            let negated = -i128::from(value);
            let negated = i64::try_from(negated).map_err(
                |_| "a step of it is not a constant byte offset, so it was left as printed",
            )?;
            return Ok((negated, inner_end));
        }
        Err("a step of it is not a constant byte offset, so it was left as printed")
    }

    fn size_of(&self, ty: &Ty) -> Option<u64> {
        layout::size_align(ty, &self.abi, &self.resolvers).map(|(size, _)| size)
    }

    /// `base` points to `pointee`: the member at `offset` of `size` bytes,
    /// using any inferred active union arms (`union_def_name -> arm_name`).
    fn member_with_arms(
        &mut self,
        base: &str,
        pointee: &Ty,
        offset: i64,
        size: u64,
        active: &HashMap<String, String>,
    ) -> Option<(String, Ty)> {
        let offset = u64::try_from(offset).ok()?;
        let element = self.size_of(pointee).filter(|size| *size > 0)?;
        let index = offset / element;
        let within = offset % element;
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        if let Some(def) = self.aggregate(pointee) {
            if let Some((path, ty)) = self.member_lookup_with_arms(&def, within, size, active) {
                if path.is_empty() {
                    return (within == 0 && element == size).then(|| {
                        (
                            if index > 0 { base } else { format!("*{base}") },
                            pointee.clone(),
                        )
                    });
                }
                if self
                    .ambiguous_union_prefix(pointee, within, size, &path, active)
                    .is_some()
                {
                    return None;
                }
                return Some((path_text(&base, &path, index == 0), ty));
            }
            if !active.is_empty()
                && let Some((path, field_ty, byte_rem)) = layout::member_containing_with_arms(
                    &def,
                    within,
                    size,
                    &self.abi,
                    &self.resolvers,
                    active,
                )
            {
                let (expr, access_ty) = format_widened_member_access(
                    &path_text(&base, &path, index == 0),
                    matches!(self.strip(&field_ty), Ty::Array { .. }),
                    size,
                    byte_rem,
                )?;
                return Some((expr, access_ty));
            }
            return None;
        }
        (within == 0 && element == size).then(|| {
            (
                if index > 0 { base } else { format!("*{base}") },
                pointee.clone(),
            )
        })
    }

    fn global(&mut self, address: u64, size: u64) -> Option<(String, Ty)> {
        let (&start, global) = self.globals.range(..=address).next_back()?;
        let offset = address - start;
        if offset >= global.size {
            return None;
        }
        let global = global.clone();
        let name = self
            .set
            .global_name(start)
            .map(str::to_owned)
            .or(global.name.clone())
            .unwrap_or_else(|| format!("g_{start:x}"));
        self.note_type(&global.ty);
        if offset == 0 && size == global.size {
            self.used_globals.insert(start);
            return Some((name, global.ty));
        }
        // The global as the only, unnamed member of a wrapper, so arrays,
        // structs and their nesting are searched alike (`g[2][4]`, `g.a.b`).
        let mut wrapper = TypeDef::new(DefKind::Struct, "");
        wrapper.size = Some(global.size);
        wrapper.fields.push(super::model::Field {
            name: String::new(),
            ty: global.ty.clone(),
            offset: 0,
            bits: None,
        });
        let (path, ty) = self.member_lookup(&wrapper, offset, size)?;
        if path.is_empty() {
            return None;
        }
        self.used_globals.insert(start);
        Some((path_text(&name, &path, false), ty))
    }

    /// The member of `def` at `offset` with `size` bytes. A lookup given up
    /// because the type's members overlap too much to search
    /// ([`layout::MAX_MEMBER_STEPS`]) leaves the access as printed, like no
    /// member, and is counted so the reply says some accesses were not
    /// resolved rather than that they have no member.
    fn member_lookup(
        &mut self,
        def: &TypeDef,
        offset: u64,
        size: u64,
    ) -> Option<(Vec<layout::PathStep>, Ty)> {
        match layout::member_at_checked(def, offset, size, &self.abi, &self.resolvers) {
            Ok(found) => found,
            Err(layout::MemberLookupCut) => {
                self.member_lookups_cut += 1;
                None
            }
        }
    }

    fn member_lookup_with_arms(
        &mut self,
        def: &TypeDef,
        offset: u64,
        size: u64,
        active: &HashMap<String, String>,
    ) -> Option<(Vec<layout::PathStep>, Ty)> {
        match layout::member_at_with_arms(def, offset, size, &self.abi, &self.resolvers, active) {
            Ok(found) => found,
            Err(layout::MemberLookupCut) => {
                self.member_lookups_cut += 1;
                None
            }
        }
    }

    /// The array slot holding `offset` whole elements of `size` bytes
    /// past its start, and the element's index.
    fn array_slot_element(&self, offset: i64, size: u64) -> Option<(Var, Option<u64>)> {
        let (start, var) = self.slots.range(..offset).next_back()?;
        let Ty::Array {
            count: Some(count), ..
        } = self.strip(&var.ty)
        else {
            return None;
        };
        let element = self.pointer_element_size(&var.ty)?;
        let step = u64::try_from(offset - start).ok()?;
        (element == size && step % element == 0 && step / element < count)
            .then(|| (var.clone(), Some(step / element)))
    }

    /// `rsp - 0xN` used as a value (an argument, an assigned value) where a
    /// debug file names the slot: `name` for an array (it decays to the
    /// address of its first element), `&name[i]` for a whole element of
    /// one, `&name` otherwise. Left alone inside a larger expression,
    /// where C would scale the pointer.
    fn slot_address(&mut self, text: &str, start: usize) -> Option<LineEdit> {
        let before = text.get(..start)?.trim_end();
        let opener = before.chars().next_back()?;
        let ok_before = match opener {
            ',' => true,
            '(' => !before[..before.len() - 1].trim_end().ends_with("*)"),
            '=' => !before[..before.len() - 1].ends_with(['=', '!', '<', '>']),
            _ => false,
        };
        if !ok_before {
            return None;
        }
        let mut parser = Parser::new(text, start + self.stack_pointer.len());
        parser.spaces();
        if !parser.eat("- 0x") {
            return None;
        }
        let offset = i64::from_str_radix(parser.word()?, 16)
            .ok()?
            .checked_neg()?;
        let end = parser.at;
        if !matches!(
            text[end..].trim_start().chars().next(),
            Some(')' | ',' | ';')
        ) {
            return None;
        }
        let (var, shown) = match self.slots.get(&offset) {
            Some(var) if matches!(self.strip(&var.ty), Ty::Array { .. }) => {
                (var.clone(), var.name.clone()?)
            }
            Some(var) => (var.clone(), format!("&{}", var.name.clone()?)),
            None => {
                if let Some((_, below)) = self.slots.range(..offset).next_back()
                    && let Some(element) = self.pointer_element_size(&below.ty)
                    && let Some((var, Some(index))) = self.array_slot_element(offset, element)
                {
                    let shown = format!("&{}[{index}]", var.name.clone()?);
                    (var, shown)
                } else {
                    let (var, path_str, field_ty) = self.struct_slot_member_start(offset)?;
                    let shown = if matches!(self.strip(&field_ty), Ty::Array { .. }) {
                        path_str
                    } else {
                        format!("&{path_str}")
                    };
                    (var, shown)
                }
            }
        };
        self.note_type(&var.ty);
        self.note_used_var(&var);
        self.note_frame_object(&var);
        Some(LineEdit {
            start,
            end,
            text: shown,
            kind: "local",
            was: text[start..end].to_owned(),
            declared: None,
        })
    }

    /// Resolves `ppc_r13 - 0xN` used as an address (not dereferenced) against
    /// `STT_TLS` symbols (`PT_TLS` offsets `-0x7000 + st_value`).
    fn tls_address(&self, text: &str, start: usize) -> Option<LineEdit> {
        let before = text.get(..start)?.trim_end();
        if before.ends_with("*)") {
            return None;
        }
        let mut parser = Parser::new(text, start + "ppc_r13".len());
        parser.spaces();
        let neg = if parser.eat("- 0x") {
            true
        } else if parser.eat("+ 0x") {
            false
        } else {
            return None;
        };
        let mag = i64::from_str_radix(parser.word()?, 16).ok()?;
        let offset = if neg { mag.checked_neg()? } else { mag };
        let end = parser.at;
        let tls_name = self.tls_symbols.get(&offset)?;
        Some(LineEdit {
            start,
            end,
            text: format!("&{tls_name}"),
            kind: "global",
            was: text[start..end].to_owned(),
            declared: None,
        })
    }

    /// Active union arms for stack slot `start` on `self.current_line`.
    fn active_arms_for_slot(&self, start: i64) -> HashMap<String, String> {
        if self.slot_union_arms.is_empty() && self.slot_line_arms.is_empty() {
            return HashMap::new();
        }
        let mut out = HashMap::new();
        if let Some(scopes) = self.line_scopes.get(self.current_line) {
            for &block_id in scopes {
                if let Some(arms) = self.slot_union_arms.get(&(start, block_id)) {
                    for (k, v) in arms {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        if let Some(arms) = self.slot_line_arms.get(&(start, self.current_line)) {
            for (k, v) in arms {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }

    /// Active union arms for pointer variable `ident` on `self.current_line`.
    fn active_arms_for_var(&self, ident: &str) -> HashMap<String, String> {
        if self.var_union_arms.is_empty() && self.var_line_arms.is_empty() {
            return HashMap::new();
        }
        let mut out = HashMap::new();
        if let Some(scopes) = self.line_scopes.get(self.current_line) {
            for &block_id in scopes {
                if let Some(arms) = self.var_union_arms.get(&(ident.to_owned(), block_id)) {
                    for (k, v) in arms {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        if let Some(arms) = self
            .var_line_arms
            .get(&(ident.to_owned(), self.current_line))
        {
            for (k, v) in arms {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }

    /// Resolves an access of `size` bytes at `offset` inside a struct, union,
    /// or nested aggregate stack slot (`self.slots`).
    fn struct_slot_member(&mut self, offset: i64, size: u64) -> Option<(Var, String, Ty)> {
        let (&start, var) = self.slots.range(..=offset).next_back()?;
        let var = var.clone();
        let var_size = self.size_of(&var.ty)?;
        let rel = u64::try_from(offset - start).ok()?;
        if rel >= var_size {
            return None;
        }
        let name = var.name.clone()?;
        if rel == 0 && size == var_size {
            return Some((var.clone(), name, var.ty));
        }
        let mut wrapper = TypeDef::new(DefKind::Struct, "");
        wrapper.size = Some(var_size);
        wrapper.fields.push(super::model::Field {
            name: String::new(),
            ty: var.ty.clone(),
            offset: 0,
            bits: None,
        });
        let active = self.active_arms_for_slot(start);
        if let Some((path, ty)) = self.member_lookup_with_arms(&wrapper, rel, size, &active) {
            if path.is_empty() {
                return None;
            }
            if let Some((prefix, rem)) =
                self.ambiguous_union_prefix(&var.ty, rel, size, &path, &active)
            {
                let base = if prefix.is_empty() {
                    name
                } else {
                    path_text(&name, &prefix, false)
                };
                let cast = match size {
                    1 => "uint8_t",
                    2 => "uint16_t",
                    4 => "uint32_t",
                    8 => "uint64_t",
                    _ => return None,
                };
                let expr = if rem == 0 {
                    format!("*({cast}*)&{base}")
                } else {
                    format!("*({cast}*)((char*)&{base} + 0x{rem:x})")
                };
                return Some((var, expr, ty));
            }
            return Some((var, path_text(&name, &path, false), ty));
        }
        // Fallback when an active tagged-union arm is known and the compiler
        // emitted a widened load/store (e.g. `uint64_t` into `char[32]`).
        if !active.is_empty()
            && let Some((path, field_ty, byte_rem)) = layout::member_containing_with_arms(
                &wrapper,
                rel,
                size,
                &self.abi,
                &self.resolvers,
                &active,
            )
        {
            let (expr, access_ty) = format_widened_member_access(
                &path_text(&name, &path, false),
                matches!(self.strip(&field_ty), Ty::Array { .. }),
                size,
                byte_rem,
            )?;
            return Some((var, expr, access_ty));
        }
        None
    }

    /// Checks whether `path` inside `root_ty` descends into an ambiguous union
    /// (a union not pinned in `active` where at least two distinct arms match
    /// `(rem_offset, size)`). When ambiguous, returns
    /// `Some((prefix_before_union_arm, rem_offset))` so callers do not
    /// fabricate an arbitrary wrong union arm name.
    fn ambiguous_union_prefix(
        &mut self,
        root_ty: &Ty,
        mut rem: u64,
        size: u64,
        path: &[layout::PathStep],
        active: &HashMap<String, String>,
    ) -> Option<(Vec<layout::PathStep>, u64)> {
        let mut cur = self.strip(root_ty);
        for (idx, step) in path.iter().enumerate() {
            match step {
                layout::PathStep::Field(fname) => {
                    let Ty::Named {
                        kind: kind @ (DefKind::Struct | DefKind::Union),
                        name,
                    } = cur
                    else {
                        return None;
                    };
                    let def = self.resolvers.lookup(kind, &name)?;
                    if kind == DefKind::Union && def.fields.len() > 1 && !active.contains_key(&name)
                    {
                        let mut matching_arms = 0usize;
                        for arm in &def.fields {
                            if arm.bits.is_some() || rem < arm.offset {
                                continue;
                            }
                            let arm_rel = rem - arm.offset;
                            let Some(arm_size) = self.size_of(&arm.ty) else {
                                continue;
                            };
                            if arm_rel >= arm_size {
                                continue;
                            }
                            let mut probe = TypeDef::new(DefKind::Struct, "");
                            probe.size = Some(arm_size);
                            probe.fields.push(super::model::Field {
                                name: String::new(),
                                ty: arm.ty.clone(),
                                offset: 0,
                                bits: None,
                            });
                            if self.member_lookup(&probe, arm_rel, size).is_some() {
                                matching_arms += 1;
                                if matching_arms >= 2 {
                                    return Some((path[..idx].to_vec(), rem));
                                }
                            }
                        }
                    }
                    let field = def.fields.iter().find(|f| f.name == *fname)?;
                    rem = rem.checked_sub(field.offset)?;
                    cur = self.strip(&field.ty);
                }
                layout::PathStep::Index(k) => {
                    let Ty::Array { of, .. } = cur else {
                        return None;
                    };
                    let elem_size = self.size_of(&of)?;
                    rem = rem.checked_sub(k.checked_mul(elem_size)?)?;
                    cur = self.strip(&of);
                }
            }
        }
        None
    }

    /// Resolves the address of a member starting strictly inside a struct or
    /// union stack slot (`ppc_r1 - 0xN` -> `&slot.field`).
    fn struct_slot_member_start(&mut self, offset: i64) -> Option<(Var, String, Ty)> {
        let (&start, var) = self.slots.range(..offset).next_back()?;
        let var = var.clone();
        let var_size = self.size_of(&var.ty)?;
        let rel = u64::try_from(offset - start).ok()?;
        if rel == 0 || rel >= var_size {
            return None;
        }
        let name = var.name.clone()?;
        let mut wrapper = TypeDef::new(DefKind::Struct, "");
        wrapper.size = Some(var_size);
        wrapper.fields.push(super::model::Field {
            name: String::new(),
            ty: var.ty.clone(),
            offset: 0,
            bits: None,
        });
        let active = self.active_arms_for_slot(start);
        let (path, ty) = self.member_lookup_with_arms(&wrapper, rel, 0, &active)?;
        if path.is_empty() {
            return None;
        }
        if self
            .ambiguous_union_prefix(&var.ty, rel, 0, &path, &active)
            .is_some()
        {
            return None;
        }
        Some((var, path_text(&name, &path, false), ty))
    }

    /// When a rewritten expression has an `enum` type and is immediately
    /// assigned or compared against an integer literal (`= 0x1d7;`,
    /// `== 471`), substitutes the unique matching DWARF enumerator name.
    fn enum_rhs_literal_edit(
        &mut self,
        text: &str,
        expr_end: usize,
        ty: &Ty,
        planned: &[LineEdit],
    ) -> Option<LineEdit> {
        let Ty::Named {
            kind: DefKind::Enum,
            name: enum_name,
        } = self.strip(ty)
        else {
            return None;
        };
        let rest = text.get(expr_end..)?;
        let ws1 = rest.len() - rest.trim_start().len();
        let after_ws1 = &rest[ws1..];
        let op_len = if after_ws1.starts_with("==") || after_ws1.starts_with("!=") {
            2
        } else if after_ws1.starts_with('=') && !after_ws1.starts_with("==") {
            1
        } else {
            return None;
        };
        let after_op = &after_ws1[op_len..];
        let ws2 = after_op.len() - after_op.trim_start().len();
        let lit_start = expr_end + ws1 + op_len + ws2;
        let (value, lit_len) = parse_c_int_literal(text.get(lit_start..)?)?;
        let lit_end = lit_start + lit_len;
        // Require clean delimiter so we never rewrite `0x1d7 + x`.
        let tail = text.get(lit_end..)?.trim_start();
        let ok_tail = tail.is_empty()
            || tail.starts_with([';', ')', ',', ':'])
            || tail.starts_with("&&")
            || tail.starts_with("||");
        if !ok_tail {
            return None;
        }
        if planned
            .iter()
            .any(|edit| lit_start < edit.end && lit_end > edit.start)
        {
            return None;
        }
        let enum_def = self.resolvers.lookup(DefKind::Enum, &enum_name)?;
        let variant_name = unique_enum_variant_name(&enum_def, value)?;
        self.note_type(&Ty::Named {
            kind: DefKind::Enum,
            name: enum_name,
        });
        Some(LineEdit {
            start: lit_start,
            end: lit_end,
            text: variant_name,
            kind: "enum",
            was: text[lit_start..lit_end].to_owned(),
            declared: None,
        })
    }

    /// Collects all `(tag_offset, tag_size, enum_name, union_name)` tagged-union
    /// descriptors embedded inside `ty` (recursing through base/nested structs).
    fn collect_tagged_unions(&self, ty: &Ty) -> Vec<TaggedUnionSpec> {
        let mut out = Vec::new();
        self.collect_tagged_unions_inner(ty, 0, 0, &mut out);
        out
    }

    fn collect_tagged_unions_inner(
        &self,
        ty: &Ty,
        base_offset: u64,
        depth: usize,
        out: &mut Vec<TaggedUnionSpec>,
    ) {
        if depth > 8 {
            return;
        }
        let Ty::Named {
            kind: DefKind::Struct,
            name,
        } = self.strip(ty)
        else {
            return;
        };
        let Some(def) = self
            .resolvers
            .lookup(DefKind::Struct, &name)
            .filter(|d| !d.declaration_only)
        else {
            return;
        };
        let mut enum_fields: Vec<(u64, u64, String)> = Vec::new();
        let mut union_names: Vec<String> = Vec::new();
        for f in &def.fields {
            if f.bits.is_some() {
                continue;
            }
            match self.strip(&f.ty) {
                Ty::Named {
                    kind: DefKind::Enum,
                    name: ename,
                } => {
                    if let Some(sz) = self.size_of(&f.ty) {
                        enum_fields.push((base_offset + f.offset, sz, ename));
                    }
                }
                Ty::Named {
                    kind: DefKind::Union,
                    name: uname,
                } => {
                    if self
                        .resolvers
                        .lookup(DefKind::Union, &uname)
                        .is_some_and(|u| !u.declaration_only && u.fields.len() > 1)
                    {
                        union_names.push(uname);
                    }
                }
                Ty::Named {
                    kind: DefKind::Struct,
                    ..
                } => {
                    self.collect_tagged_unions_inner(&f.ty, base_offset + f.offset, depth + 1, out);
                }
                _ => {}
            }
        }
        for (tag_offset, tag_size, enum_name) in enum_fields {
            for union_name in &union_names {
                out.push(TaggedUnionSpec {
                    tag_offset,
                    tag_size,
                    enum_name: enum_name.clone(),
                    union_name: union_name.clone(),
                });
            }
        }
    }

    /// Discovers active tagged-union arms from enum discriminant writes
    /// (`slot.tag = C`, `ptr->tag = C`) and guards (`if (ptr->tag == C)`,
    /// `switch (ptr->tag) { case C: ... }`), scoped per braced block.
    fn infer_active_union_arms(&mut self, lines: &[SourceLine]) {
        // Fast path: skip functions with no tagged-union stack slots or pointer vars.
        let mut slot_specs: BTreeMap<i64, Vec<TaggedUnionSpec>> = BTreeMap::new();
        for (&start, var) in &self.slots {
            let specs = self.collect_tagged_unions(&var.ty);
            if !specs.is_empty() {
                slot_specs.insert(start, specs);
            }
        }
        let mut var_specs: HashMap<String, Vec<TaggedUnionSpec>> = HashMap::new();
        for (ident, var) in &self.vars {
            let pointee = match self.strip(&var.ty) {
                Ty::Pointer { to, .. } => *to,
                _ => continue,
            };
            let specs = self.collect_tagged_unions(&pointee);
            if !specs.is_empty() {
                var_specs.insert(ident.clone(), specs);
            }
        }
        if slot_specs.is_empty() && var_specs.is_empty() {
            return;
        }

        // Compute brace-block scopes for every line.
        let (line_scopes, line_opens_block) = compute_line_scopes(lines);
        self.line_scopes = line_scopes;

        // Track block-level writes deterministically: (slot_start, block_id, union_name) -> Vec<(line_idx, arm_name)>
        let mut slot_writes: std::collections::BTreeMap<
            (i64, usize, String),
            Vec<(usize, String)>,
        > = std::collections::BTreeMap::new();
        let mut var_writes: std::collections::BTreeMap<
            (String, usize, String),
            Vec<(usize, String)>,
        > = std::collections::BTreeMap::new();
        // Active `switch` tracking: switch_block_id -> (var_ident, Vec<TaggedUnionSpec>)
        let mut switch_targets: HashMap<usize, (String, Vec<TaggedUnionSpec>)> = HashMap::new();
        // Active `case` arm per switch_block_id: (var_ident, HashMap<union_name, arm_name>)
        let mut active_case: HashMap<usize, (String, HashMap<String, String>)> = HashMap::new();

        for (line_idx, line) in lines.iter().enumerate() {
            let text = line.text.as_str();
            let scopes = &self.line_scopes[line_idx];
            let block_id = *scopes.last().unwrap_or(&0);
            let trimmed = text.trim();

            // Check `case <lit>:` / `default:` inside an active tagged-union `switch`.
            if let Some((sw_var, sw_specs)) = switch_targets.get(&block_id).cloned() {
                if let Some(after_case) = trimmed.strip_prefix("case ") {
                    let after_ws = after_case.trim_start();
                    if let Some((val, len)) = parse_c_int_literal(after_ws)
                        && after_ws[len..].trim_start().starts_with(':')
                    {
                        let mut arms = HashMap::new();
                        for spec in &sw_specs {
                            if let Some(arm) = self.resolve_tagged_arm(spec, val) {
                                arms.insert(spec.union_name.clone(), arm);
                            }
                        }
                        if arms.is_empty() {
                            active_case.remove(&block_id);
                        } else {
                            active_case.insert(block_id, (sw_var, arms));
                        }
                    }
                } else if trimmed.starts_with("default:") {
                    active_case.remove(&block_id);
                } else if trimmed == "}" {
                    active_case.remove(&block_id);
                }
            }
            // Apply any enclosing active `case` arm to this line.
            for &b in scopes {
                if let Some((var_ident, arms)) = active_case.get(&b) {
                    let entry = self
                        .var_line_arms
                        .entry((var_ident.clone(), line_idx))
                        .or_default();
                    for (u, a) in arms {
                        entry.insert(u.clone(), a.clone());
                    }
                }
            }

            // Detect `switch (*(uintN_t*)(var + off))` opening a switch block.
            if let Some(sw_block) = line_opens_block[line_idx]
                && trimmed.starts_with("switch (")
                && let Some((ident, offset, size)) = parse_var_deref_in_expr(trimmed)
                && let Some(specs) = var_specs.get(&ident)
            {
                let matching: Vec<TaggedUnionSpec> = specs
                    .iter()
                    .filter(|s| s.tag_offset == offset && s.tag_size == size)
                    .cloned()
                    .collect();
                if !matching.is_empty() {
                    switch_targets.insert(sw_block, (ident, matching));
                }
            }

            // Detect `if (... *(uintN_t*)(var + off) == C ...)` opening an if-body block.
            if let Some(if_block) = line_opens_block[line_idx]
                && trimmed.starts_with("if (")
                && !trimmed.contains("||")
                && let Some((ident, offset, size, val)) = parse_var_tag_eq_guard(trimmed)
                && let Some(specs) = var_specs.get(&ident)
            {
                for spec in specs {
                    if spec.tag_offset == offset
                        && spec.tag_size == size
                        && let Some(arm) = self.resolve_tagged_arm(spec, val)
                    {
                        self.var_union_arms
                            .entry((ident.clone(), if_block))
                            .or_default()
                            .insert(spec.union_name.clone(), arm);
                    }
                }
            }

            // Detect direct assignment `*(uintN_t*)(...) = <int_lit>;`.
            if !trimmed.starts_with("*(") {
                continue;
            }
            let Some((end, node)) = Parser::new(trimmed, 0).deref(0) else {
                continue;
            };
            let rest = trimmed[end..].trim_start();
            let Some(after_eq) = rest.strip_prefix('=') else {
                continue;
            };
            if after_eq.starts_with('=') {
                continue;
            }
            let rhs = after_eq.trim_start();
            let Some((val, len)) = parse_c_int_literal(rhs) else {
                continue;
            };
            if !rhs[len..].trim_start().starts_with(';') {
                continue;
            }
            let Node::Deref { size, operand } = node else {
                continue;
            };
            let (base, offset) = match operand.as_ref() {
                Node::Offset(b, off) => (b.as_ref(), *off),
                other => (other, 0),
            };
            let Node::Ident(ident) = base else {
                continue;
            };

            if ident == self.stack_pointer {
                if let Some((&slot_start, specs)) = slot_specs.range(..=offset).next_back()
                    && let Ok(rel) = u64::try_from(offset - slot_start)
                {
                    for spec in specs {
                        if spec.tag_offset == rel
                            && spec.tag_size == size
                            && let Some(arm) = self.resolve_tagged_arm(spec, val)
                        {
                            slot_writes
                                .entry((slot_start, block_id, spec.union_name.clone()))
                                .or_default()
                                .push((line_idx, arm));
                        }
                    }
                }
            } else if let Some(specs) = var_specs.get(ident.as_str())
                && let Ok(rel) = u64::try_from(offset)
            {
                for spec in specs {
                    if spec.tag_offset == rel
                        && spec.tag_size == size
                        && let Some(arm) = self.resolve_tagged_arm(spec, val)
                    {
                        var_writes
                            .entry((ident.clone(), block_id, spec.union_name.clone()))
                            .or_default()
                            .push((line_idx, arm));
                    }
                }
            }
        }

        // Materialize block-level (or sequential per-line) active arms.
        for ((slot_start, block_id, union_name), writes) in slot_writes {
            let unique_arm = writes.first().map(|(_, a)| a.as_str());
            let all_same = writes.iter().all(|(_, a)| Some(a.as_str()) == unique_arm);
            if all_same && let Some(arm) = unique_arm {
                self.slot_union_arms
                    .entry((slot_start, block_id))
                    .or_default()
                    .insert(union_name, arm.to_owned());
            } else {
                // Multiple distinct tags written sequentially to the same slot
                // inside one block: assign each line its dominating write.
                for (line_idx, scopes) in self.line_scopes.iter().enumerate() {
                    if !scopes.contains(&block_id) {
                        continue;
                    }
                    let arm = writes
                        .iter()
                        .rev()
                        .find(|(w_line, _)| *w_line <= line_idx)
                        .or_else(|| writes.first())
                        .map(|(_, a)| a.clone());
                    if let Some(arm) = arm {
                        self.slot_line_arms
                            .entry((slot_start, line_idx))
                            .or_default()
                            .insert(union_name.clone(), arm);
                    }
                }
            }
        }
        for ((var_ident, block_id, union_name), writes) in var_writes {
            let unique_arm = writes.first().map(|(_, a)| a.as_str());
            let all_same = writes.iter().all(|(_, a)| Some(a.as_str()) == unique_arm);
            if all_same && let Some(arm) = unique_arm {
                self.var_union_arms
                    .entry((var_ident, block_id))
                    .or_default()
                    .insert(union_name, arm.to_owned());
            } else {
                for (line_idx, scopes) in self.line_scopes.iter().enumerate() {
                    if !scopes.contains(&block_id) {
                        continue;
                    }
                    let arm = writes
                        .iter()
                        .rev()
                        .find(|(w_line, _)| *w_line <= line_idx)
                        .or_else(|| writes.first())
                        .map(|(_, a)| a.clone());
                    if let Some(arm) = arm {
                        self.var_line_arms
                            .entry((var_ident.clone(), line_idx))
                            .or_default()
                            .insert(union_name.clone(), arm);
                    }
                }
            }
        }
    }

    fn resolve_tagged_arm(&self, spec: &TaggedUnionSpec, value: i64) -> Option<String> {
        let enum_def = self.resolvers.lookup(DefKind::Enum, &spec.enum_name)?;
        let union_def = self.resolvers.lookup(DefKind::Union, &spec.union_name)?;
        match_enum_to_union_arm(&enum_def, &union_def, value)
    }

    /// Propagates callee parameter pointer/reference struct types onto
    /// stack-address call arguments (`ppc_r1 - 0xN`) and callee pointer return
    /// types onto untyped local declarations (`uint64_t vN = Callee(...)`).
    fn infer_call_slots_and_returns(&mut self, lines: &[SourceLine]) {
        let ppc_hidden_ret =
            self.abi.name.starts_with("cell-ppu") || self.abi.name.starts_with("ppc64");
        let mut used_names: std::collections::HashSet<String> = self
            .slots
            .values()
            .filter_map(|v| v.name.clone())
            .chain(self.vars.keys().cloned())
            .chain(self.vars.values().filter_map(|v| v.name.clone()))
            .collect();

        // Collect candidate stack slots first so repeated param names (e.g.
        // 8 branches all passing a packet to `SendGamePacket(..., &up, ...)`)
        // are cleanly numbered or kept bare when unique.
        let mut inferred_slots: BTreeMap<i64, (Ty, String, u64)> = BTreeMap::new();
        let mut inferred_returns: Vec<(String, Ty)> = Vec::new();

        for (line_idx, line) in lines.iter().enumerate() {
            // Skip the function header line.
            if line_idx == 0 && line.text.trim_end().ends_with('{') {
                continue;
            }
            let text = line.text.as_str();
            let bytes = text.as_bytes();
            for token in &line.tokens {
                if token.kind != TokenKind::Function {
                    continue;
                }
                let Some(EntityRef::Address { address }) = token.entity else {
                    continue;
                };
                if address == self.entry && line.text.trim_end().ends_with('{') {
                    continue;
                }
                let tok_start = token.start as usize;
                let tok_end = tok_start + usize::from(token.len);
                if bytes.get(tok_end) != Some(&b'(') {
                    continue;
                }
                let Some(close) = skip_balanced(bytes, tok_end, b'(', b')') else {
                    continue;
                };
                let Some(sig_entry) = self
                    .set
                    .get(store::SIGNATURE, &annotations::address_key(address))
                else {
                    continue;
                };
                let sig_val = store::unpack(&sig_entry.value);
                let Ok(sig) = store::signature_from_json(&sig_val) else {
                    continue;
                };

                // 1. Callee return-type -> local struct-pointer propagation:
                //    `uint64_t v4 = Callee(...);`
                if let Some(ret_ty) = &sig.ret
                    && let Ty::Pointer { to, .. } = self.strip(ret_ty)
                    && matches!(
                        self.strip(&to),
                        Ty::Named {
                            kind: DefKind::Struct | DefKind::Union,
                            ..
                        }
                    )
                    && self.size_of(&to).is_some_and(|s| s > 0)
                {
                    let before = text[..tok_start].trim_end();
                    if let Some(lhs) = before.strip_suffix('=') {
                        let lhs = lhs.trim();
                        if let Some((decl_ty, var_name)) = lhs.rsplit_once(' ')
                            && matches!(
                                decl_ty.trim(),
                                "uint64_t" | "int64_t" | "uint32_t" | "int32_t"
                            )
                            && !self.vars.contains_key(var_name)
                            && line.tokens.iter().any(|t| {
                                t.kind == TokenKind::Local && token_text(text, t) == Some(var_name)
                            })
                        {
                            inferred_returns.push((var_name.to_owned(), ret_ty.clone()));
                        }
                    }
                }

                // 2. Callee parameter -> stack-slot struct propagation:
                //    `Callee(..., ppc_r1 - 0x6130, ...)`
                let args = split_call_args(&text[tok_end + 1..close - 1]);
                let has_hidden_ret = ppc_hidden_ret
                    && sig.ret.as_ref().is_some_and(|r| {
                        matches!(
                            self.strip(r),
                            Ty::Named {
                                kind: DefKind::Struct | DefKind::Union,
                                ..
                            }
                        )
                    });
                for (arg_idx, raw_arg) in args.iter().enumerate() {
                    let Some(offset) = parse_sp_minus_hex(raw_arg.trim(), self.stack_pointer)
                    else {
                        continue;
                    };
                    if self.slots.contains_key(&offset) || inferred_slots.contains_key(&offset) {
                        continue;
                    }
                    let (pointee, raw_name) = if has_hidden_ret && arg_idx == 0 {
                        let Some(ret_ty) = &sig.ret else {
                            continue;
                        };
                        (ret_ty.clone(), "ret".to_owned())
                    } else {
                        let param_idx = if has_hidden_ret { arg_idx - 1 } else { arg_idx };
                        let Some((param_name, param_ty)) = sig.params.get(param_idx) else {
                            continue;
                        };
                        let Ty::Pointer { to, .. } = self.strip(param_ty) else {
                            continue;
                        };
                        ((*to).clone(), param_name.clone())
                    };
                    let stripped = self.strip(&pointee);
                    let Ty::Named {
                        kind: DefKind::Struct | DefKind::Union,
                        name: type_name,
                    } = stripped
                    else {
                        continue;
                    };
                    let Some(size) = self.size_of(&pointee).filter(|&s| s > 0) else {
                        continue;
                    };
                    // Ensure no existing DWARF slot overlaps `[offset, offset + size)`.
                    let slot_end = offset.saturating_add(i64::try_from(size).unwrap_or(i64::MAX));
                    let overlaps_existing = self.slots.iter().any(|(&k, v)| {
                        let vs = self
                            .size_of(&v.ty)
                            .and_then(|s| i64::try_from(s).ok())
                            .unwrap_or(1)
                            .max(1);
                        k < slot_end && k.saturating_add(vs) > offset
                    });
                    if overlaps_existing {
                        continue;
                    }
                    let base_name = clean_slot_name(&raw_name, &type_name);
                    inferred_slots.insert(offset, (pointee, base_name, size));
                }
            }
        }

        // Reject overlapping inferred slots (keep the earlier/smaller-offset
        // non-overlapping set), then assign clean unique names.
        let mut accepted: Vec<(i64, Ty, String, u64)> = Vec::new();
        let mut name_counts: HashMap<String, usize> = HashMap::new();
        for (offset, (ty, base_name, size)) in inferred_slots {
            let slot_end = offset.saturating_add(i64::try_from(size).unwrap_or(i64::MAX));
            if accepted.iter().any(|(k, _, _, s)| {
                let ke = k.saturating_add(i64::try_from(*s).unwrap_or(i64::MAX));
                *k < slot_end && ke > offset
            }) {
                continue;
            }
            *name_counts.entry(base_name.clone()).or_default() += 1;
            accepted.push((offset, ty, base_name, size));
        }
        for (offset, ty, base_name, _) in accepted {
            let needs_suffix = name_counts.get(&base_name).copied().unwrap_or(0) > 1
                || used_names.contains(&base_name);
            let mut chosen = if needs_suffix {
                format!("{base_name}_{:x}", offset.unsigned_abs())
            } else {
                base_name
            };
            while used_names.contains(&chosen) {
                chosen.push('_');
            }
            used_names.insert(chosen.clone());
            self.slots.insert(
                offset,
                Var {
                    name: Some(chosen),
                    ty,
                    source: store::DEBUG_INFO.to_owned(),
                    key: offset.to_string(),
                    applied: false,
                },
            );
        }

        // Apply unambiguous inferred return-pointer types for local variables.
        let mut ret_counts: HashMap<String, usize> = HashMap::new();
        for (v, _) in &inferred_returns {
            *ret_counts.entry(v.clone()).or_default() += 1;
        }
        for (var_name, ret_ty) in inferred_returns {
            if ret_counts.get(&var_name).copied().unwrap_or(0) == 1
                && !self.vars.contains_key(&var_name)
            {
                self.inferred_local_vars.insert(var_name.clone());
                self.vars.insert(
                    var_name.clone(),
                    Var {
                        name: None,
                        ty: ret_ty,
                        source: store::DEBUG_INFO.to_owned(),
                        key: var_name,
                        applied: true,
                    },
                );
            }
        }

        // Fixed-point local struct-pointer propagation from typed pointer
        // fields/globals (`uint32_t v3 = *(uint32_t*)...`,
        // `uint64_t v1 = (uint64_t)*(uint32_t*)...`) and pointer copies
        // (`v2 = v1;`, `uint64_t v2 = (uint64_t)v1;`).
        for _pass in 0..5 {
            let mut candidates: HashMap<String, Option<Ty>> = HashMap::new();
            for line in lines {
                let text = line.text.as_str();
                let trimmed = text.trim();
                if trimmed.is_empty() || trimmed.starts_with("//") {
                    continue;
                }
                let Some((lhs_var, rhs)) = parse_simple_local_assign(trimmed) else {
                    continue;
                };
                if !is_generated_local(lhs_var) || self.vars.contains_key(lhs_var) {
                    continue;
                }
                let rhs = strip_int_cast(rhs.trim().trim_end_matches(';').trim());
                let rhs_ty = if rhs.starts_with("*(") {
                    Parser::new(rhs, 0)
                        .deref(0)
                        .filter(|(end, _)| *end == rhs.len())
                        .and_then(|(_, node)| self.eval(&node, 0))
                        .and_then(|shown| shown.ty)
                } else {
                    self.vars.get(rhs).map(|v| v.ty.clone())
                };
                let struct_ptr = rhs_ty.filter(|ty| {
                    matches!(self.strip(ty), Ty::Pointer { to, .. }
                        if matches!(self.strip(&to), Ty::Named { kind: DefKind::Struct | DefKind::Union, .. })
                            && self.size_of(&to).is_some_and(|s| s > 0))
                });
                match candidates.entry(lhs_var.to_owned()) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(struct_ptr);
                    }
                    std::collections::hash_map::Entry::Occupied(mut slot) => {
                        if slot.get().as_ref() != struct_ptr.as_ref() {
                            slot.insert(None);
                        }
                    }
                }
            }
            let mut added = false;
            for (var_name, ty_opt) in candidates {
                if let Some(ty) = ty_opt
                    && !self.vars.contains_key(&var_name)
                {
                    self.inferred_local_vars.insert(var_name.clone());
                    self.vars.insert(
                        var_name.clone(),
                        Var {
                            name: None,
                            ty,
                            source: store::DEBUG_INFO.to_owned(),
                            key: var_name,
                            applied: true,
                        },
                    );
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        // Record single-variable inline declaration type upgrades for inferred
        // struct-pointer locals (`uint64_t v1 = ...` -> `T *v1 = ...`).
        if !self.inferred_local_vars.is_empty() {
            for (line_idx, line) in lines.iter().enumerate() {
                let text = line.text.as_str();
                if let Some((ty_start, ty_end, var_name)) = parse_inline_scalar_decl(text)
                    && self.inferred_local_vars.contains(var_name)
                    && let Some(var) = self.vars.get(var_name)
                {
                    let rendered = c::render(&safe_ty(&var.ty), "");
                    if !rendered.is_empty() && !rendered.chars().any(crate::ident::hides_text) {
                        let repl = if rendered.ends_with('*') {
                            rendered
                        } else {
                            format!("{rendered} ")
                        };
                        let name_start = text[ty_end..]
                            .find(var_name)
                            .map(|rel| ty_end + rel)
                            .unwrap_or(ty_end);
                        self.inferred_decl_edits.insert(
                            line_idx,
                            (
                                var_name.to_owned(),
                                LineEdit {
                                    start: ty_start,
                                    end: name_start,
                                    text: repl,
                                    kind: "local",
                                    was: text[ty_start..name_start].to_owned(),
                                    declared: None,
                                },
                            ),
                        );
                    }
                }
            }
        }

        // Synthesize clean `stack_<hex>` scalar slots for untyped negative
        // `ppc_r1 - 0xNN` stack accesses that are not covered by any DWARF or
        // call-inferred slot and use one consistent scalar width.
        if self.stack_pointer == "ppc_r1" {
            self.synthesize_untyped_stack_slots(lines, &mut used_names);
        }
    }

    fn synthesize_untyped_stack_slots(
        &mut self,
        lines: &[SourceLine],
        used_names: &mut std::collections::HashSet<String>,
    ) {
        let mut widths: BTreeMap<i64, Option<u64>> = BTreeMap::new();
        for line in lines {
            let text = line.text.as_str();
            let mut pos = 0;
            while let Some(rel) = text[pos..].find("*(") {
                let start = pos + rel;
                pos = start + 2;
                if let Some((_, Node::Deref { size, operand })) = Parser::new(text, start).deref(0)
                    && let Node::Offset(base, offset) = operand.as_ref()
                    && matches!(base.as_ref(), Node::Ident(id) if id == self.stack_pointer)
                    && *offset < 0
                    && matches!(size, 1 | 2 | 4 | 8)
                {
                    match widths.entry(*offset) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert(Some(size));
                        }
                        std::collections::btree_map::Entry::Occupied(mut slot) => {
                            if *slot.get() != Some(size) {
                                slot.insert(None);
                            }
                        }
                    }
                }
            }
        }
        let existing_ranges: Vec<(i64, i64)> = self
            .slots
            .iter()
            .filter_map(|(&start, var)| {
                let sz = i64::try_from(self.size_of(&var.ty)?).ok()?.max(1);
                Some((start, start.saturating_add(sz)))
            })
            .collect();
        let mut added_ranges: Vec<(i64, i64)> = Vec::new();
        for (offset, size_opt) in widths {
            let Some(size) = size_opt else {
                continue;
            };
            let end = offset.saturating_add(size as i64);
            let overlaps = existing_ranges
                .iter()
                .chain(&added_ranges)
                .any(|&(s, e)| offset < e && s < end);
            if overlaps {
                continue;
            }
            let mag = offset.unsigned_abs();
            let mut name = format!("stack_{mag:x}");
            if used_names.contains(&name) {
                let mut n = 2usize;
                while used_names.contains(&format!("stack_{mag:x}_{n}")) {
                    n += 1;
                }
                name = format!("stack_{mag:x}_{n}");
            }
            used_names.insert(name.clone());
            let (ty_name, enc) = match size {
                1 => ("uint8_t", Encoding::Unsigned),
                2 => ("uint16_t", Encoding::Unsigned),
                4 => ("uint32_t", Encoding::Unsigned),
                _ => ("uint64_t", Encoding::Unsigned),
            };
            added_ranges.push((offset, end));
            self.slots.insert(
                offset,
                Var {
                    name: Some(name),
                    ty: Ty::Base {
                        name: ty_name.to_owned(),
                        size: size as u32,
                        encoding: enc,
                    },
                    source: store::DEBUG_INFO.to_owned(),
                    key: offset.to_string(),
                    applied: false,
                },
            );
        }
    }

    /// Post-edit cleanup on a rendered line:
    /// 1. Resolve bare static data/vtable RHS addresses (`= 0x19bc028;` -> `= &Class::vftable;`)
    /// 2. Collapse Cell PPU `.opd` double-deref virtual calls (`this->_vptr$[174 /* Method */](this)`)
    /// 3. Substitute DWARF enum constants on enum-typed call arguments
    /// 4. Trim bogus trailing inferred arguments past variadic format-string `%` specifiers
    fn post_process_line(
        &mut self,
        line: &SourceLine,
        line_edits: &[LineEdit],
    ) -> Option<LineEdit> {
        let orig = line.text.as_str();
        let trimmed = orig.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            return None;
        }
        let mut text = apply_line_edits_str(orig, line_edits);
        let before = text.clone();

        // 0. Read-only literal-pool float/double loads (`*(float*)0xADDR`).
        if !self.ro_segments.is_empty()
            && (text.contains("*(float*)0x") || text.contains("*(double*)0x"))
        {
            text = replace_ro_float_literals(&text, &self.ro_segments, self.abi.big_endian);
        }

        // 1. Bare vtable / data symbol RHS addresses (`= 0x19bc028;`).
        if !self.data_symbols.is_empty() && text.contains("0x") {
            text = replace_bare_data_symbols(&text, &self.data_symbols);
        }

        // 2. Cell PPU `.opd` indirect / virtual call collapsing.
        if self.abi.name.starts_with("cell-ppu") {
            let cur_trimmed = text.trim();
            if cur_trimmed.ends_with(':')
                || cur_trimmed.starts_with('}')
                || cur_trimmed.starts_with("else")
                || cur_trimmed.starts_with("case ")
                || cur_trimmed.starts_with("default:")
            {
                self.vptr_aliases.clear();
                self.vslot_aliases.clear();
            }
            if text.contains("(*)())") {
                text = fold_cell_ppu_opd_calls(
                    &text,
                    &self.vars,
                    &self.vtable_slots,
                    &self.resolvers,
                    &self.vptr_aliases,
                    &self.vslot_aliases,
                );
            }
            // Update straight-line vptr / vslot local aliases from the
            // rendered line (`uint64_t v2 = (uint64_t)this->_vptr$;` or
            // `uint64_t v24 = (uint64_t)(uint32_t)this->_vptr$[3];`).
            let post_trimmed = text.trim();
            if let Some((lhs_var, rhs)) = parse_simple_local_assign(post_trimmed) {
                let lhs_owned = lhs_var.to_owned();
                let rhs_clean = strip_int_cast(rhs.trim().trim_end_matches(';').trim());
                self.vptr_aliases.remove(&lhs_owned);
                self.vslot_aliases.remove(&lhs_owned);
                self.vptr_aliases.retain(|_, (obj, _)| {
                    obj != lhs_var
                        && !obj.starts_with(&format!("{lhs_var}->"))
                        && !obj.starts_with(&format!("{lhs_var}."))
                });
                self.vslot_aliases.retain(|_, (obj, _, _)| {
                    obj != lhs_var
                        && !obj.starts_with(&format!("{lhs_var}->"))
                        && !obj.starts_with(&format!("{lhs_var}."))
                });
                if let Some((obj, sep, slot)) = parse_vptr_slot_expr(rhs_clean) {
                    self.vslot_aliases
                        .insert(lhs_owned, (obj.to_owned(), sep, slot));
                } else if let Some((obj, sep)) = parse_vptr_base_expr(rhs_clean) {
                    self.vptr_aliases.insert(lhs_owned, (obj.to_owned(), sep));
                }
            }
            if post_trimmed.ends_with('{') {
                self.vptr_aliases.clear();
                self.vslot_aliases.clear();
            }
        }

        // 3 & 4. Direct-callee DWARF signature enum args & variadic format capping.
        let mut fn_addrs: Vec<u64> = Vec::new();
        for tok in &line.tokens {
            if tok.kind == TokenKind::Function
                && let Some(EntityRef::Address { address }) = tok.entity
                && !fn_addrs.contains(&address)
            {
                fn_addrs.push(address);
            }
        }
        if !fn_addrs.is_empty() {
            let ppc_hidden_ret =
                self.abi.name.starts_with("cell-ppu") || self.abi.name.starts_with("ppc64");
            for addr in fn_addrs {
                let key = annotations::address_key(addr);
                let Some(entry) = self.set.get(store::SIGNATURE, &key) else {
                    continue;
                };
                let sig_val = store::unpack(&entry.value);
                let Some(callee_name) = sig_val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| self.set.function_name(addr))
                else {
                    continue;
                };
                let Ok(sig) = store::signature_from_json(&sig_val) else {
                    continue;
                };
                let display_callee = crate::ident::display(callee_name);
                text = rewrite_call_args_with_sig(
                    &text,
                    display_callee.as_ref(),
                    &sig,
                    ppc_hidden_ret,
                    &self.resolvers,
                );
            }
        }

        if text == before {
            return None;
        }
        Some(LineEdit {
            start: 0,
            end: orig.len(),
            text,
            kind: "post",
            was: orig.to_owned(),
            declared: None,
        })
    }

    fn eval(&mut self, node: &Node, depth: usize) -> Option<Shown> {
        if depth > MAX_EXPR_DEPTH {
            return None;
        }
        match node {
            Node::Ident(ident) => {
                let ty = self.vars.get(ident).map(|var| var.ty.clone());
                Some(Shown {
                    text: self.display(ident),
                    ty,
                    rewritten: false,
                    kind: "variable",
                    address: None,
                })
            }
            Node::Number(number) => Some(Shown {
                text: format!("0x{number:x}"),
                ty: None,
                rewritten: false,
                kind: "number",
                address: Some(*number),
            }),
            Node::Offset(..) => None,
            Node::Field { of, text } => {
                let ident = of.base()?;
                if !self.vars.contains_key(ident) {
                    return None;
                }
                let name = text.rsplit("->").next()?;
                let size = match of.as_ref() {
                    Node::Ident(ident) => self.inferred_field_width(ident, name)?,
                    _ => self.stored_size(text)?,
                };
                let inner = self.eval(of, depth + 1)?;
                let (shown, ty) = self.field_at(&inner.text, inner.ty.as_ref()?, name, size)?;
                self.note_used(ident);
                Some(Shown {
                    text: shown,
                    ty: Some(ty),
                    rewritten: true,
                    kind: "field",
                    address: None,
                })
            }
            Node::Deref { size, operand } => {
                let (base, offset) = match operand.as_ref() {
                    Node::Offset(base, offset) => (base.as_ref(), *offset),
                    other => (other, 0),
                };
                // A PowerPC64 / Cell PPU `r13` TLS variable (`PT_TLS`).
                if let Node::Ident(ident) = base
                    && ident == "ppc_r13"
                    && let Some(tls_name) = self.tls_symbols.get(&offset).cloned()
                {
                    return Some(Shown {
                        text: tls_name,
                        ty: None,
                        rewritten: true,
                        kind: "global",
                        address: None,
                    });
                }
                // A stack slot (scalar, array element, or struct/union member).
                if let Node::Ident(ident) = base
                    && ident == self.stack_pointer
                {
                    if let Some(var) = self.slots.get(&offset).cloned()
                        && self.size_of(&var.ty) == Some(*size)
                    {
                        self.note_type(&var.ty);
                        let text = var.name.clone()?;
                        self.note_used_var(&var);
                        self.note_frame_object(&var);
                        return Some(Shown {
                            text,
                            ty: Some(var.ty),
                            rewritten: true,
                            kind: "local",
                            address: None,
                        });
                    }
                    if let Some((var, Some(index))) = self.array_slot_element(offset, *size) {
                        self.note_type(&var.ty);
                        let (text, ty) = match self.strip(&var.ty) {
                            Ty::Array { of, .. } => {
                                (format!("{}[{index}]", var.name.clone()?), *of)
                            }
                            _ => (format!("{}[{index}]", var.name.clone()?), var.ty.clone()),
                        };
                        self.note_used_var(&var);
                        self.note_frame_object(&var);
                        return Some(Shown {
                            text,
                            ty: Some(ty),
                            rewritten: true,
                            kind: "local",
                            address: None,
                        });
                    }
                    let (var, text, field_ty) = self.struct_slot_member(offset, *size)?;
                    self.note_type(&var.ty);
                    self.note_type(&field_ty);
                    self.note_used_var(&var);
                    self.note_frame_object(&var);
                    return Some(Shown {
                        text,
                        ty: Some(field_ty),
                        rewritten: true,
                        kind: "local",
                        address: None,
                    });
                }
                // Only a typed variable or a typed global can be rewritten:
                // anything else is left as printed, without building its
                // text.
                match base {
                    Node::Ident(ident) if !self.vars.contains_key(ident) => return None,
                    Node::Number(_) if self.globals.is_empty() => return None,
                    _ => {}
                }
                // The text declares this variable as an integer: a field
                // access through the applied pointer type would use a type
                // its declaration does not give it. A parameter whose type
                // the rewritten header shows has that type's declaration, and
                // inferred local struct pointers upgrade their declaration.
                if let Node::Ident(ident) = base
                    && matches!(self.stored_decl(ident), Some(StoredDecl::Base))
                    && !self.inferred_local_vars.contains(ident)
                    && !(self.signature_shown
                        && self.header_registers.contains(ident)
                        && self.vars.get(ident).is_some_and(|var| !var.applied))
                {
                    return None;
                }
                let inner = self.eval(base, depth + 1)?;
                if let Some(address) = inner.address {
                    let address = address.checked_add_signed(offset)?;
                    let (text, ty) = self.global(address, *size)?;
                    return Some(Shown {
                        text,
                        ty: Some(ty),
                        rewritten: true,
                        kind: "global",
                        address: None,
                    });
                }
                let pointee = match self.strip(inner.ty.as_ref()?) {
                    Ty::Pointer { to, .. } => *to,
                    Ty::Array { of, .. } => *of,
                    _ => return None,
                };
                let base_text = if inner.text.contains(' ') {
                    format!("({})", inner.text)
                } else {
                    inner.text
                };
                let active = if let Node::Ident(ident) = base {
                    self.active_arms_for_var(ident)
                } else {
                    HashMap::new()
                };
                let (text, ty) =
                    self.member_with_arms(&base_text, &pointee, offset, *size, &active)?;
                if let Node::Ident(ident) = base {
                    self.note_used(ident);
                    if self.inferred_local_vars.contains(ident) {
                        self.inferred_local_used.insert(ident.clone());
                    }
                }
                Some(Shown {
                    text,
                    ty: Some(ty),
                    rewritten: true,
                    kind: "field",
                    address: None,
                })
            }
        }
    }
}

/// A tagged-union relationship discovered inside a struct: an enum discriminant
/// field at `(tag_offset, tag_size)` paired with a sibling multi-arm union.
#[derive(Clone, Debug)]
struct TaggedUnionSpec {
    tag_offset: u64,
    tag_size: u64,
    enum_name: String,
    union_name: String,
}

/// Formats a compiler-widened access (e.g. `uint64_t` store into `char[32]`)
/// targeting a resolved leaf member inside an active union arm.
fn format_widened_member_access(
    member_expr: &str,
    is_array: bool,
    size: u64,
    byte_rem: u64,
) -> Option<(String, Ty)> {
    let cast = match size {
        1 => "uint8_t",
        2 => "uint16_t",
        4 => "uint32_t",
        8 => "uint64_t",
        _ => return None,
    };
    let addr = if is_array {
        member_expr.to_owned()
    } else {
        format!("&{member_expr}")
    };
    let expr = if byte_rem == 0 {
        format!("*({cast}*){addr}")
    } else {
        format!("*({cast}*)((char*){addr} + 0x{byte_rem:x})")
    };
    let ty = Ty::Base {
        name: cast.to_owned(),
        encoding: Encoding::Unsigned,
        size: size as u32,
    };
    Some((expr, ty))
}

/// Parses a C decimal or hexadecimal integer literal (with optional leading `-`)
/// at the start of `s`, returning `(value, byte_len)`.
fn parse_c_int_literal(s: &str) -> Option<(i64, usize)> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let (neg, start) = if bytes[0] == b'-' {
        (true, 1)
    } else {
        (false, 0)
    };
    let rest = s.get(start..)?;
    if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        let digits = hex.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
        if digits == 0 {
            return None;
        }
        let raw = u64::from_str_radix(&hex[..digits], 16).ok()?;
        let val = if neg { -(raw as i64) } else { raw as i64 };
        return Some((val, start + 2 + digits));
    }
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let raw = rest[..digits].parse::<u64>().ok()?;
    let val = if neg { -(raw as i64) } else { raw as i64 };
    Some((val, start + digits))
}

/// Returns the unique enumerator name in `enum_def` matching `value` (trying
/// exact `i64` equality and width-masked equality for 1/2/4-byte enums).
fn is_generated_local(name: &str) -> bool {
    name.strip_prefix('v')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn strip_int_cast(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        if cur.starts_with('(') && find_matching_paren(cur, 0) == Some(cur.len() - 1) {
            cur = cur[1..cur.len() - 1].trim();
            continue;
        }
        if let Some(rest) = cur.strip_prefix('(')
            && let Some(close) = rest.find(')')
        {
            let ty = rest[..close].trim();
            if matches!(
                ty,
                "uint64_t" | "int64_t" | "uintptr_t" | "intptr_t" | "uint32_t" | "int32_t"
            ) {
                cur = rest[close + 1..].trim();
                continue;
            }
        }
        return cur;
    }
}

/// Parses `vN = rhs;` or `uint64_t vN = rhs;` into `(var_name, rhs)`.
fn parse_simple_local_assign(trimmed: &str) -> Option<(&str, &str)> {
    let eq = trimmed.find(" = ")?;
    let lhs = trimmed[..eq].trim();
    let rhs = trimmed[eq + 3..].trim();
    if let Some((ty, var)) = lhs.rsplit_once(' ') {
        if matches!(
            ty.trim(),
            "uint64_t" | "int64_t" | "uint32_t" | "int32_t" | "uintptr_t"
        ) && var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Some((var, rhs));
        }
        return None;
    }
    if lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Some((lhs, rhs));
    }
    None
}

/// Parses an inline single-variable scalar declaration `    uint64_t v1 = ...;`
/// returning `(type_start, type_end, var_name)`.
fn parse_inline_scalar_decl(line: &str) -> Option<(usize, usize, &str)> {
    let indent = line.len() - line.trim_start().len();
    let rest = &line[indent..];
    for ty in ["uint64_t ", "int64_t ", "uint32_t ", "int32_t "] {
        if let Some(after) = rest.strip_prefix(ty) {
            let name_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                .count();
            if name_len == 0 {
                continue;
            }
            let var = &after[..name_len];
            if after[name_len..].starts_with(" = ") {
                return Some((indent, indent + ty.len() - 1, var));
            }
        }
    }
    None
}

fn apply_line_edits_str(orig: &str, edits: &[LineEdit]) -> String {
    if edits.is_empty() {
        return orig.to_owned();
    }
    let mut out = String::with_capacity(orig.len() + 32);
    let mut cursor = 0;
    for edit in edits {
        if edit.start < cursor || edit.end > orig.len() || edit.start > edit.end {
            continue;
        }
        out.push_str(&orig[cursor..edit.start]);
        out.push_str(&edit.text);
        cursor = edit.end;
    }
    out.push_str(&orig[cursor..]);
    out
}

/// Replaces bare static symbol/vtable addresses on RHS of `=` (`= 0x19bc028;`)
/// with their named expression (`= &Class::vftable;`).
fn read_ro_bytes<'a>(ro_segments: &'a [(u64, Vec<u8>)], addr: u64, len: usize) -> Option<&'a [u8]> {
    for (base, bytes) in ro_segments {
        if addr >= *base
            && addr.saturating_add(len as u64) <= base.saturating_add(bytes.len() as u64)
        {
            let off = usize::try_from(addr - *base).ok()?;
            return bytes.get(off..off + len);
        }
    }
    None
}

/// Replaces read-only literal-pool `*(float*)0xADDR` and `*(double*)0xADDR`
/// with exact C floating-point literals (e.g. `0.5f`, `1.0`).
fn replace_ro_float_literals(
    text: &str,
    ro_segments: &[(u64, Vec<u8>)],
    big_endian: bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let matched = if text[i..].starts_with("*(float*)0x") {
            Some(("*(float*)0x".len(), 4usize))
        } else if text[i..].starts_with("*(double*)0x") {
            Some(("*(double*)0x".len(), 8usize))
        } else {
            None
        };
        if let Some((prefix_len, width)) = matched {
            let hex_start = i + prefix_len;
            let mut end = hex_start;
            while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                end += 1;
            }
            if end > hex_start
                && let Ok(addr) = u64::from_str_radix(&text[hex_start..end], 16)
                && let Some(raw) = read_ro_bytes(ro_segments, addr, width)
            {
                let lit = if width == 4 {
                    let bits = if big_endian {
                        u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])
                    } else {
                        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                    };
                    let f = f32::from_bits(bits);
                    if !f.is_finite() {
                        None
                    } else if bits == 0 {
                        Some("0.0f".to_owned())
                    } else if bits == 0x8000_0000 {
                        Some("-0.0f".to_owned())
                    } else {
                        let s = format!("{f}");
                        if s.contains('.') || s.contains('e') || s.contains('E') {
                            Some(format!("{s}f"))
                        } else {
                            Some(format!("{s}.0f"))
                        }
                    }
                } else {
                    let bits = if big_endian {
                        u64::from_be_bytes([
                            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                        ])
                    } else {
                        u64::from_le_bytes([
                            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                        ])
                    };
                    let d = f64::from_bits(bits);
                    if !d.is_finite() {
                        None
                    } else if bits == 0 {
                        Some("0.0".to_owned())
                    } else if bits == 0x8000_0000_0000_0000 {
                        Some("-0.0".to_owned())
                    } else {
                        let s = format!("{d}");
                        if s.contains('.') || s.contains('e') || s.contains('E') {
                            Some(s)
                        } else {
                            Some(format!("{s}.0"))
                        }
                    }
                };
                if let Some(lit) = lit {
                    out.push_str(&text[cursor..i]);
                    out.push_str(&lit);
                    cursor = end;
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    if cursor == 0 {
        return text.to_owned();
    }
    out.push_str(&text[cursor..]);
    out
}
fn replace_bare_data_symbols(text: &str, symbols: &HashMap<u64, String>) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut cursor = 0;
    let mut i = 0;
    while i + 4 < bytes.len() {
        if bytes[i] == b'='
            && (i == 0 || !matches!(bytes[i - 1], b'=' | b'!' | b'<' | b'>'))
            && bytes.get(i + 1) == Some(&b' ')
            && bytes.get(i + 2) == Some(&b'0')
            && bytes.get(i + 3) == Some(&b'x')
        {
            let num_start = i + 2;
            let mut end = i + 4;
            while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                end += 1;
            }
            if end > i + 4
                && matches!(bytes.get(end), None | Some(b';' | b')' | b','))
                && let Ok(addr) = u64::from_str_radix(&text[i + 4..end], 16)
                && let Some(sym) = symbols.get(&addr)
            {
                out.push_str(&text[cursor..num_start]);
                out.push_str(sym);
                cursor = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }
    if cursor == 0 {
        return text.to_owned();
    }
    out.push_str(&text[cursor..]);
    out
}

/// Finds the matching `)` for an opening `(` at `open_idx`.
fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(open_idx) {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Finds the next function-pointer cast prefix `((<ret_ty> (*)())` in `s`,
/// returning `(start_of_outer_paren, end_of_cast_prefix)`.
fn find_fn_ptr_cast(s: &str) -> Option<(usize, usize)> {
    const MARKER: &str = "(*)())";
    let mut search = 0;
    while let Some(rel) = s[search..].find(MARKER) {
        let marker_at = search + rel;
        let prefix_end = marker_at + MARKER.len();
        // Walk back from `marker_at` across `<ret_ty> ` to `((`.
        let before = &s[..marker_at];
        if let Some(open) = before.rfind("((") {
            let ret_ty = before[open + 2..].trim();
            if !ret_ty.is_empty()
                && ret_ty
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b' ' | b'*'))
            {
                return Some((open, prefix_end));
            }
        }
        search = prefix_end;
    }
    None
}

/// Parses `<obj>->_vptr$[<slot>]`, `<obj>._vptr$[<slot>]`, `*<obj>->_vptr$`,
/// or `*<obj>._vptr$` (after stripping integer casts / outer parens).
fn parse_vptr_slot_expr(expr: &str) -> Option<(&str, &'static str, u64)> {
    let cur = strip_int_cast(expr);
    if let Some(deref) = cur.strip_prefix('*') {
        let (obj, sep) = parse_vptr_base_expr(deref)?;
        return Some((obj, sep, 0));
    }
    for (pat, sep) in [("->_vptr$[", "->"), ("._vptr$[", ".")] {
        if let Some(vp_pos) = cur.find(pat) {
            let idx_start = vp_pos + pat.len();
            if let Some(close_br) = cur[idx_start..].find(']')
                && idx_start + close_br + 1 == cur.len()
                && let Ok(slot) = cur[idx_start..idx_start + close_br].parse::<u64>()
            {
                let obj = strip_int_cast(&cur[..vp_pos]);
                if !obj.is_empty() {
                    return Some((obj, sep, slot));
                }
            }
        }
    }
    None
}

/// Parses `<obj>->_vptr$` or `<obj>._vptr$`.
fn parse_vptr_base_expr(expr: &str) -> Option<(&str, &'static str)> {
    let cur = strip_int_cast(expr);
    if let Some(obj) = cur.strip_suffix("->_vptr$") {
        let clean = strip_int_cast(obj);
        if !clean.is_empty() {
            return Some((clean, "->"));
        }
    }
    if let Some(obj) = cur.strip_suffix("._vptr$") {
        let clean = strip_int_cast(obj);
        if !clean.is_empty() {
            return Some((clean, "."));
        }
    }
    None
}

/// Collapses PS3 Cell PPU `.opd` double-dereference indirect/virtual calls:
/// `((<ret> (*)())(uint64_t)*(uint32_t*)((uint64_t)*(uint32_t*)(<inner>)))`
/// into readable `this->_vptr$->Method`, `this->m_Sub._vptr$->Method`,
/// `this->_vptr$[idx]`, or `(*(void (***)())obj)[idx]`.
fn fold_cell_ppu_opd_calls(
    text: &str,
    vars: &HashMap<String, Var>,
    vtable_slots: &HashMap<(String, u64), String>,
    resolvers: &Resolvers<'_>,
    vptr_aliases: &HashMap<String, (String, &'static str)>,
    vslot_aliases: &HashMap<String, (String, &'static str, u64)>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some((rel_start, rel_prefix_end)) = find_fn_ptr_cast(&text[cursor..]) {
        let start = cursor + rel_start;
        let prefix_end = cursor + rel_prefix_end;
        let Some(outer_close) = find_matching_paren(text, start) else {
            break;
        };
        let body = text[prefix_end..outer_close].trim();
        let after_cast = strip_int_cast(body);

        // Case 0: direct single-deref vtable slot already typed by `eval`:
        // `((void (*)())(uint32_t)this->m_Allocator._vptr$[5])` or `((void (*)())*v12->_vptr$)`.
        if let Some((obj, sep, slot)) = parse_vptr_slot_expr(after_cast) {
            let method_note = lookup_vtable_method(obj, slot * 4, vars, vtable_slots, resolvers);
            let folded = format_vtable_call(obj, sep, slot, method_note.as_deref());
            out.push_str(&text[cursor..start]);
            out.push_str(&folded);
            cursor = outer_close + 1;
            continue;
        }

        // Case 1+: `.opd` descriptor dereference `*(uint32_t*)(<opd_inner>)` or `*(uint32_t*)<var>`.
        if let Some(opd_ptr_expr) = after_cast.strip_prefix("*(uint32_t*)") {
            let opd_ptr_expr = opd_ptr_expr.trim();
            let opd_inner = strip_int_cast(opd_ptr_expr);

            // Case A: `Context::eval` already rewrote the inner vtable load to
            // `<obj>->_vptr$[<slot>]`, `<obj>._vptr$[<slot>]`, or `*<obj>->_vptr$`.
            if let Some((obj, sep, slot)) = parse_vptr_slot_expr(opd_inner) {
                let method_note =
                    lookup_vtable_method(obj, slot * 4, vars, vtable_slots, resolvers);
                let folded = format_vtable_call(obj, sep, slot, method_note.as_deref());
                out.push_str(&text[cursor..start]);
                out.push_str(&folded);
                cursor = outer_close + 1;
                continue;
            }

            // Case A2: hoisted vtable slot alias (`v24 = this->_vptr$[3]; ((void (*)())*(uint32_t*)v24)(...)`).
            if let Some((obj, sep, slot)) = vslot_aliases.get(opd_inner) {
                let method_note =
                    lookup_vtable_method(obj, slot * 4, vars, vtable_slots, resolvers);
                let folded = format_vtable_call(obj, sep, *slot, method_note.as_deref());
                out.push_str(&text[cursor..start]);
                out.push_str(&folded);
                cursor = outer_close + 1;
                continue;
            }

            // Case B: raw double-deref `*(uint32_t*)(<base> + <off>)`.
            if let Some(vslot_expr) = opd_inner.strip_prefix("*(uint32_t*)") {
                let vslot_trimmed = strip_int_cast(vslot_expr.trim());
                let (base_part, byte_off) = split_trailing_add_const(vslot_trimmed);
                let base_clean = strip_int_cast(base_part);
                let folded = if let Some((obj, sep)) = parse_vptr_base_expr(base_clean)
                    && byte_off % 4 == 0
                {
                    let slot = byte_off / 4;
                    let method_note =
                        lookup_vtable_method(obj, byte_off, vars, vtable_slots, resolvers);
                    format_vtable_call(obj, sep, slot, method_note.as_deref())
                } else if let Some((obj, sep)) = vptr_aliases.get(base_clean)
                    && byte_off % 4 == 0
                {
                    let slot = byte_off / 4;
                    let method_note =
                        lookup_vtable_method(obj, byte_off, vars, vtable_slots, resolvers);
                    format_vtable_call(obj, sep, slot, method_note.as_deref())
                } else if let Some(deref_vptr) = base_clean.strip_prefix("*(uint32_t*)")
                    && byte_off % 4 == 0
                {
                    let obj = strip_int_cast(deref_vptr.trim());
                    let slot = byte_off / 4;
                    if let Some(m) =
                        lookup_vtable_method(obj, byte_off, vars, vtable_slots, resolvers)
                    {
                        format_vtable_call(obj, "->", slot, Some(&m))
                    } else {
                        format!("(*(void (***)()){obj})[{slot}]")
                    }
                } else {
                    format!("((void (*)()){opd_inner})")
                };
                out.push_str(&text[cursor..start]);
                out.push_str(&folded);
                cursor = outer_close + 1;
                continue;
            }

            // Case B2: single-deref hoisted vtable pointer (`v2 = this->_vptr$; ((void (*)())*(uint32_t*)(v2 + 0x48))(...)`).
            let (base_part, byte_off) = split_trailing_add_const(opd_inner);
            let base_clean = strip_int_cast(base_part);
            if byte_off % 4 == 0 {
                if let Some((obj, sep)) = vptr_aliases.get(base_clean) {
                    let slot = byte_off / 4;
                    let method_note =
                        lookup_vtable_method(obj, byte_off, vars, vtable_slots, resolvers);
                    let folded = format_vtable_call(obj, sep, slot, method_note.as_deref());
                    out.push_str(&text[cursor..start]);
                    out.push_str(&folded);
                    cursor = outer_close + 1;
                    continue;
                }
                if let Some((obj, sep)) = parse_vptr_base_expr(base_clean) {
                    let slot = byte_off / 4;
                    let method_note =
                        lookup_vtable_method(obj, byte_off, vars, vtable_slots, resolvers);
                    let folded = format_vtable_call(obj, sep, slot, method_note.as_deref());
                    out.push_str(&text[cursor..start]);
                    out.push_str(&folded);
                    cursor = outer_close + 1;
                    continue;
                }
            }

            // Case C: general `.opd` function pointer dereference `((void (*)())opd_inner)`.
            if !opd_inner.is_empty() && !opd_inner.contains("/*") {
                let folded = format!("((void (*)()){opd_inner})");
                out.push_str(&text[cursor..start]);
                out.push_str(&folded);
                cursor = outer_close + 1;
                continue;
            }
        }
        out.push_str(&text[cursor..prefix_end]);
        cursor = prefix_end;
    }
    if cursor == 0 {
        return text.to_owned();
    }
    out.push_str(&text[cursor..]);
    out
}

fn split_trailing_add_const(s: &str) -> (&str, u64) {
    if let Some(pos) = s.rfind(" + ") {
        let rhs = s[pos + 3..].trim();
        let parsed = if let Some(hex) = rhs.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).ok()
        } else {
            rhs.parse::<u64>().ok()
        };
        if let Some(val) = parsed {
            return (s[..pos].trim(), val);
        }
    }
    (s, 0)
}

fn format_vtable_call(obj: &str, sep: &str, slot: u64, method: Option<&str>) -> String {
    match method {
        Some("__cxa_pure_virtual") => format!("{obj}{sep}_vptr$[{slot} /* pure_virtual */]"),
        Some(m) if !m.is_empty() => format!("{obj}{sep}_vptr$->{m}"),
        _ => format!("{obj}{sep}_vptr$[{slot}]"),
    }
}

fn unwrap_class_name(mut ty: Ty, resolvers: &Resolvers<'_>) -> Option<String> {
    for _ in 0..8 {
        ty = match ty {
            Ty::Qualified { ty, .. } => *ty,
            Ty::Pointer { to, .. } => *to,
            Ty::Named {
                kind: DefKind::Typedef,
                ref name,
            } => resolvers
                .lookup(DefKind::Typedef, name)
                .and_then(|d| d.target)?,
            Ty::Named {
                kind: DefKind::Struct,
                name,
            } => return Some(name),
            _ => return None,
        };
    }
    None
}

fn resolve_expr_ty(
    expr: &str,
    vars: &HashMap<String, Var>,
    resolvers: &Resolvers<'_>,
) -> Option<Ty> {
    let trimmed = strip_int_cast(expr).trim();
    if let Some(var) = vars
        .get(trimmed)
        .or_else(|| vars.values().find(|v| v.name.as_deref() == Some(trimmed)))
    {
        return Some(var.ty.clone());
    }
    // Walk member access chains (`this->m_pMgr`, `v1->m_sub.m_handler`,
    // `this->m_Work.m_RelatedBases.m_Allocator`).
    let mut parts: Vec<&str> = Vec::new();
    let mut rest = trimmed;
    loop {
        let next_sep = match (rest.find("->"), rest.find('.')) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(idx) = next_sep {
            let sep_len = if rest[idx..].starts_with("->") { 2 } else { 1 };
            parts.push(rest[..idx].trim());
            rest = rest[idx + sep_len..].trim();
        } else {
            parts.push(rest);
            break;
        }
    }
    if parts.len() < 2 {
        return None;
    }
    let root = vars
        .get(parts[0])
        .or_else(|| vars.values().find(|v| v.name.as_deref() == Some(parts[0])))?;
    let mut cur_ty = root.ty.clone();
    for &field_raw in &parts[1..] {
        let field_name = field_raw.split('[').next().unwrap_or(field_raw).trim();
        let class_name = unwrap_class_name(cur_ty, resolvers)?;
        let mut found = None;
        let mut queue = std::collections::VecDeque::from([class_name]);
        let mut seen = std::collections::HashSet::new();
        while let Some(search_class) = queue.pop_front() {
            if seen.len() >= 32 || !seen.insert(search_class.clone()) {
                continue;
            }
            let Some(def) = resolvers.lookup(DefKind::Struct, &search_class) else {
                continue;
            };
            if let Some(f) = def.fields.iter().find(|f| f.name == field_name) {
                found = Some(f.ty.clone());
                break;
            }
            for base in def.fields.iter().filter(|f| f.name.starts_with("__base_")) {
                if let Some(bn) = unwrap_class_name(base.ty.clone(), resolvers) {
                    queue.push_back(bn);
                }
            }
        }
        cur_ty = found?;
        if field_raw.contains('[')
            && let Ty::Array { of, .. } = cur_ty
        {
            cur_ty = *of;
        }
    }
    Some(cur_ty)
}

fn lookup_vtable_method(
    obj_expr: &str,
    byte_off: u64,
    vars: &HashMap<String, Var>,
    vtable_slots: &HashMap<(String, u64), String>,
    resolvers: &Resolvers<'_>,
) -> Option<String> {
    if vtable_slots.is_empty() {
        return None;
    }
    let ty = resolve_expr_ty(obj_expr, vars, resolvers)?;
    let class_name = unwrap_class_name(ty, resolvers)?;
    if let Some(m) = vtable_slots.get(&(class_name.clone(), byte_off))
        && m != "__cxa_pure_virtual"
    {
        return Some(m.clone());
    }
    // Walk primary `__base_0` inheritance chain if the derived class omits its own vtable symbol
    // or leaves a pure-virtual entry.
    let mut cur = class_name.clone();
    for _ in 0..8 {
        let Some(def) = resolvers.lookup(DefKind::Struct, &cur) else {
            break;
        };
        let Some(base_field) = def.fields.iter().find(|f| f.name == "__base_0") else {
            break;
        };
        let Some(base_name) = unwrap_class_name(base_field.ty.clone(), resolvers) else {
            break;
        };
        if let Some(m) = vtable_slots.get(&(base_name.clone(), byte_off))
            && m != "__cxa_pure_virtual"
        {
            return Some(m.clone());
        }
        cur = base_name;
    }
    vtable_slots.get(&(class_name, byte_off)).cloned()
}

/// Counts `%` conversion specifiers in a C string literal (`"..."`), ignoring
/// `%%` and counting dynamic width/precision `*` specifiers.
fn count_printf_specifiers(arg: &str) -> Option<usize> {
    let start = arg.find('"')?;
    let bytes = arg.as_bytes();
    let mut i = start + 1;
    let mut count = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 2;
            continue;
        }
        if b == b'"' {
            return Some(count);
        }
        if b == b'%' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            if bytes[i] == b'%' {
                i += 1;
                continue;
            }
            // Flags: -, +, space, #, 0
            while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
                i += 1;
            }
            // Width: digits or '*'
            if i < bytes.len() && bytes[i] == b'*' {
                count += 1;
                i += 1;
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            // Precision: '.' followed by digits or '*'
            if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                if i < bytes.len() && bytes[i] == b'*' {
                    count += 1;
                    i += 1;
                } else {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            // Length modifiers: hh, h, ll, l, j, z, t, L
            while i < bytes.len() && matches!(bytes[i], b'h' | b'l' | b'j' | b'z' | b't' | b'L') {
                i += 1;
            }
            // Conversion specifier
            if i < bytes.len()
                && matches!(
                    bytes[i],
                    b'd' | b'i'
                        | b'u'
                        | b'o'
                        | b'x'
                        | b'X'
                        | b'f'
                        | b'F'
                        | b'e'
                        | b'E'
                        | b'g'
                        | b'G'
                        | b'a'
                        | b'A'
                        | b'c'
                        | b's'
                        | b'p'
                        | b'n'
                )
            {
                count += 1;
                i += 1;
                continue;
            }
        }
        i += 1;
    }
    None
}

/// Rewrites integer literals on enum-typed arguments and trims spurious
/// trailing inferred arguments past variadic format-string `%` specifiers.
fn rewrite_call_args_with_sig(
    text: &str,
    callee_name: &str,
    sig: &Signature,
    ppc_hidden_ret: bool,
    resolvers: &Resolvers<'_>,
) -> String {
    let needle = format!("{callee_name}(");
    if !text.contains(&needle) {
        return text.to_owned();
    }
    let has_hidden_ret = ppc_hidden_ret
        && sig.ret.as_ref().is_some_and(|r| {
            let mut cur = r;
            while let Ty::Qualified { ty, .. } = cur {
                cur = ty;
            }
            matches!(
                cur,
                Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                }
            )
        });
    let mut out = String::with_capacity(text.len() + 16);
    let mut cursor = 0;
    while let Some(rel) = text[cursor..].find(&needle) {
        let name_start = cursor + rel;
        // Ensure we matched a whole identifier (not a suffix of another name).
        if name_start > 0 {
            let prev = text.as_bytes()[name_start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b':' {
                out.push_str(&text[cursor..name_start + needle.len()]);
                cursor = name_start + needle.len();
                continue;
            }
        }
        let open = name_start + callee_name.len();
        let Some(close) = find_matching_paren(text, open) else {
            break;
        };
        let raw_args = split_call_args(&text[open + 1..close]);
        if raw_args.is_empty() {
            out.push_str(&text[cursor..close + 1]);
            cursor = close + 1;
            continue;
        }
        let mut new_args: Vec<String> = raw_args.iter().map(|s| s.trim().to_owned()).collect();
        let mut changed = false;

        // 1. Enum constant substitution on matching fixed parameters.
        for (idx, arg) in new_args.iter_mut().enumerate() {
            let param_idx = if has_hidden_ret {
                if idx == 0 {
                    continue;
                }
                idx - 1
            } else {
                idx
            };
            let Some((_, param_ty)) = sig.params.get(param_idx) else {
                break;
            };
            let mut cur = param_ty.clone();
            for _ in 0..8 {
                cur = match cur {
                    Ty::Qualified { ty, .. } => *ty,
                    Ty::Named {
                        kind: DefKind::Typedef,
                        ref name,
                    } => match resolvers
                        .lookup(DefKind::Typedef, name)
                        .and_then(|d| d.target)
                    {
                        Some(t) => t,
                        None => break,
                    },
                    other => other,
                };
            }
            if let Ty::Named {
                kind: DefKind::Enum,
                name: enum_name,
            } = cur
                && let Some((val, len)) = parse_c_int_literal(arg)
                && len == arg.len()
                && let Some(enum_def) = resolvers.lookup(DefKind::Enum, &enum_name)
                && let Some(variant) = unique_enum_variant_name(&enum_def, val)
            {
                *arg = variant;
                changed = true;
            }
        }

        // 2. Variadic format-string argument capping only for known format-like
        // functions or prototypes whose last fixed parameter is a format string
        // (never cap non-format variadics like `open("/dev/x", flags, mode)` or `execl`).
        let is_format_variadic = {
            let lower = callee_name
                .rsplit("::")
                .next()
                .unwrap_or(callee_name)
                .trim_start_matches('_')
                .to_ascii_lowercase();
            let name_is_fmt = lower.contains("printf")
                || lower.contains("scanf")
                || lower.contains("print")
                || lower.contains("format")
                || lower == "syslog";
            let last_param_is_fmt = sig.params.last().is_some_and(|(pname, _)| {
                let p = pname.trim_start_matches('_').to_ascii_lowercase();
                p == "fmt" || p == "format" || p.ends_with("fmt") || p.ends_with("format")
            });
            name_is_fmt || last_param_is_fmt
        };
        let inferred_after = text[close + 1..]
            .trim_start()
            .starts_with("/* arguments inferred */");
        if sig.variadic && is_format_variadic && inferred_after && !sig.params.is_empty() {
            let fixed_count = sig.params.len() + usize::from(has_hidden_ret);
            if new_args.len() > fixed_count {
                // Find the last fixed string literal parameter (typically the format string).
                let fmt_pos = (0..fixed_count.min(new_args.len()))
                    .rev()
                    .find(|&idx| new_args[idx].starts_with('"'));
                if let Some(fmt_idx) = fmt_pos
                    && let Some(spec_count) = count_printf_specifiers(&new_args[fmt_idx])
                {
                    let expected = (fmt_idx + 1 + spec_count).max(fixed_count);
                    if expected < new_args.len() {
                        new_args.truncate(expected);
                        changed = true;
                    }
                }
            }
        }

        if changed {
            out.push_str(&text[cursor..open + 1]);
            out.push_str(&new_args.join(", "));
            out.push(')');
        } else {
            out.push_str(&text[cursor..close + 1]);
        }
        cursor = close + 1;
    }
    if cursor == 0 {
        return text.to_owned();
    }
    out.push_str(&text[cursor..]);
    out
}
fn unique_enum_variant_name(enum_def: &TypeDef, value: i64) -> Option<String> {
    if enum_def.kind != DefKind::Enum || enum_def.enumerators.is_empty() {
        return None;
    }
    let mask = match enum_def.size {
        Some(1) => 0xffu64,
        Some(2) => 0xffffu64,
        Some(4) => 0xffff_ffffu64,
        _ => u64::MAX,
    };
    let target = (value as u64) & mask;
    let mut matched: Option<&str> = None;
    for (name, v) in &enum_def.enumerators {
        if name.is_empty() {
            continue;
        }
        if (*v == value) || (((*v as u64) & mask) == target) {
            if let Some(prev) = matched {
                if prev != name {
                    return None;
                }
            } else {
                matched = Some(name.as_str());
            }
        }
    }
    matched.map(str::to_owned)
}

/// Finds the longest shared identifier prefix (ending at `_` or a
/// `lower -> Upper` boundary) present in at least `min_ratio` (`num / den`) of
/// `names`.
fn majority_prefix<'a>(names: &[&'a str], num: usize, den: usize) -> &'a str {
    if names.len() < 2 {
        return "";
    }
    let mut candidates: Vec<&'a str> = Vec::new();
    for &name in names {
        let bytes = name.as_bytes();
        for i in 1..bytes.len() {
            if bytes[i - 1] == b'_'
                || (bytes[i - 1].is_ascii_lowercase() && bytes[i].is_ascii_uppercase())
            {
                candidates.push(&name[..i]);
            }
        }
    }
    candidates.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    candidates.dedup();
    for cand in candidates {
        let count = names.iter().filter(|n| n.starts_with(cand)).count();
        if count >= 2 && count * den >= names.len() * num {
            return cand;
        }
    }
    ""
}

/// Finds the longest shared identifier suffix (starting at `_` or a
/// `lower -> Upper` boundary) present in at least `num / den` of `names`.
fn majority_suffix<'a>(names: &[&'a str], num: usize, den: usize) -> &'a str {
    if names.len() < 2 {
        return "";
    }
    let mut candidates: Vec<&'a str> = Vec::new();
    for &name in names {
        let bytes = name.as_bytes();
        for i in 1..bytes.len() {
            if bytes[i] == b'_'
                || (bytes[i - 1].is_ascii_lowercase() && bytes[i].is_ascii_uppercase())
            {
                candidates.push(&name[i..]);
            }
        }
    }
    candidates.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    candidates.dedup();
    for cand in candidates {
        let count = names.iter().filter(|n| n.ends_with(cand)).count();
        if count >= 2 && count * den >= names.len() * num {
            return cand;
        }
    }
    ""
}

fn normalize_ident_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch != '_' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn strip_hungarian_pointer_prefix(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0] == b'p' && bytes[1].is_ascii_uppercase() {
        &s[1..]
    } else {
        s
    }
}

/// Matches an enum discriminant value `value` in `enum_def` to a unique union
/// arm field name in `union_def` via common prefix/suffix stripping and
/// case/underscore-insensitive identifier normalization.
fn match_enum_to_union_arm(enum_def: &TypeDef, union_def: &TypeDef, value: i64) -> Option<String> {
    if enum_def.kind != DefKind::Enum
        || union_def.kind != DefKind::Union
        || enum_def.enumerators.is_empty()
        || union_def.fields.len() < 2
    {
        return None;
    }
    let mask = match enum_def.size {
        Some(1) => 0xffu64,
        Some(2) => 0xffffu64,
        Some(4) => 0xffff_ffffu64,
        _ => u64::MAX,
    };
    let target = (value as u64) & mask;
    let matching_enum_names: Vec<&str> = enum_def
        .enumerators
        .iter()
        .filter(|(n, v)| !n.is_empty() && (*v == value || ((*v as u64) & mask) == target))
        .map(|(n, _)| n.as_str())
        .collect();
    if matching_enum_names.is_empty() {
        return None;
    }

    let all_enum_names: Vec<&str> = enum_def
        .enumerators
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| !n.is_empty())
        .collect();
    let all_union_names: Vec<&str> = union_def
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .filter(|n| !n.is_empty())
        .collect();
    if all_union_names.len() < 2 {
        return None;
    }

    // Prefer a high-agreement prefix (>= 80%), falling back to >= 50%.
    let enum_prefix = {
        let p = majority_prefix(&all_enum_names, 4, 5);
        if p.is_empty() {
            majority_prefix(&all_enum_names, 1, 2)
        } else {
            p
        }
    };
    let union_prefix = {
        let p = majority_prefix(&all_union_names, 4, 5);
        if p.is_empty() {
            majority_prefix(&all_union_names, 1, 2)
        } else {
            p
        }
    };
    let union_suffix = {
        let s = majority_suffix(&all_union_names, 4, 5);
        if s.is_empty() {
            majority_suffix(&all_union_names, 1, 2)
        } else {
            s
        }
    };

    let mut arm_by_key: HashMap<String, Vec<&str>> = HashMap::new();
    for &arm in &all_union_names {
        let mut core = if !union_prefix.is_empty() {
            arm.strip_prefix(union_prefix).unwrap_or(arm)
        } else {
            arm
        };
        if !union_suffix.is_empty() {
            core = core.strip_suffix(union_suffix).unwrap_or(core);
        }
        core = strip_hungarian_pointer_prefix(core);
        let key = normalize_ident_key(core);
        if !key.is_empty() {
            arm_by_key.entry(key).or_default().push(arm);
        }
    }

    let mut found: Option<&str> = None;
    for ename in matching_enum_names {
        let core = if !enum_prefix.is_empty() {
            ename.strip_prefix(enum_prefix).unwrap_or(ename)
        } else {
            ename
        };
        let key = normalize_ident_key(core);
        if let Some(arms) = arm_by_key.get(&key)
            && arms.len() == 1
        {
            if let Some(prev) = found {
                if prev != arms[0] {
                    return None;
                }
            } else {
                found = Some(arms[0]);
            }
        }
    }
    found.map(str::to_owned)
}

/// Computes brace-block scope stacks for every line of `lines`, plus the child
/// block ID opened by a line ending with `{` (if any).
fn compute_line_scopes(lines: &[SourceLine]) -> (Vec<Vec<usize>>, Vec<Option<usize>>) {
    let mut scopes_out = Vec::with_capacity(lines.len());
    let mut opens_out = Vec::with_capacity(lines.len());
    let mut stack: Vec<usize> = vec![0];
    let mut next_block_id: usize = 1;
    for line in lines {
        let text = line.text.as_str();
        // Leading `}` closes the previous block before recording this line's scope.
        let trimmed = text.trim_start();
        if trimmed.starts_with('}') && stack.len() > 1 {
            stack.pop();
        }
        scopes_out.push(stack.clone());
        let mut opened = None;
        let mut in_str = false;
        let mut in_char = false;
        let mut escape = false;
        let bytes = text.as_bytes();
        let mut i = if trimmed.starts_with('}') {
            (text.len() - trimmed.len()) + 1
        } else {
            0
        };
        while i < bytes.len() {
            let b = bytes[i];
            if escape {
                escape = false;
                i += 1;
                continue;
            }
            if b == b'\\' && (in_str || in_char) {
                escape = true;
                i += 1;
                continue;
            }
            if !in_char && b == b'"' {
                in_str = !in_str;
            } else if !in_str && b == b'\'' {
                in_char = !in_char;
            } else if !in_str && !in_char {
                if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    break;
                }
                if b == b'{' {
                    let id = next_block_id;
                    next_block_id += 1;
                    stack.push(id);
                    opened = Some(id);
                } else if b == b'}' && stack.len() > 1 {
                    stack.pop();
                }
            }
            i += 1;
        }
        opens_out.push(opened);
    }
    (scopes_out, opens_out)
}

/// Parses the first `*(uintN_t*)(ident [+ off])` inside a `switch (...)` line.
fn parse_var_deref_in_expr(line: &str) -> Option<(String, u64, u64)> {
    let pos = line.find("*(")?;
    let (_, node) = Parser::new(line, pos).deref(0)?;
    let Node::Deref { size, operand } = node else {
        return None;
    };
    let (base, offset) = match operand.as_ref() {
        Node::Offset(b, off) => (b.as_ref(), *off),
        other => (other, 0),
    };
    let Node::Ident(ident) = base else {
        return None;
    };
    Some((ident.clone(), u64::try_from(offset).ok()?, size))
}

/// Parses an equality guard `*(uintN_t*)(ident [+ off]) == CONST` inside an
/// `if (...)` header line.
fn parse_var_tag_eq_guard(line: &str) -> Option<(String, u64, u64, i64)> {
    let pos = line.find("*(")?;
    let (end, node) = Parser::new(line, pos).deref(0)?;
    let rest = line.get(end..)?.trim_start();
    let after_eq = rest.strip_prefix("==")?.trim_start();
    let (val, len) = parse_c_int_literal(after_eq)?;
    let tail = after_eq[len..].trim_start();
    if !(tail.starts_with(')') || tail.starts_with("&&")) {
        return None;
    }
    let Node::Deref { size, operand } = node else {
        return None;
    };
    let (base, offset) = match operand.as_ref() {
        Node::Offset(b, off) => (b.as_ref(), *off),
        other => (other, 0),
    };
    let Node::Ident(ident) = base else {
        return None;
    };
    Some((ident.clone(), u64::try_from(offset).ok()?, size, val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_pointer_names_retain_entry_stack_placements() {
        let widths = named_widths(
            ["uint32_t var_c, local_c;", "uint64_t var_8_64;"].into_iter(),
            8,
        );
        assert_eq!(widths["var_c"], 4);
        assert_eq!(widths["var_8_64"], 8);
        assert_eq!(frame_slot_offset("var_c"), Some(-20));
        assert_eq!(frame_slot_offset("local_c"), Some(-12));
        assert_eq!(frame_slot_offset("var_8_64"), Some(-16));
        assert_eq!(frame_slot_offset("var_7fffffffffffffff"), None);
    }
    use crate::{
        annotations::{Entry, Source},
        decompile::{origin::Basis, tokens::Token},
        types::c::ParseOptions,
    };

    fn token(start: u32, len: u16, kind: TokenKind, entity: Option<EntityRef>) -> Token {
        Token {
            start,
            len,
            kind,
            origin: 0,
            basis: Basis::Derived,
            origin_truncated: false,
            entity,
            assumption: None,
        }
    }

    fn entry(value: Value) -> Entry {
        Entry {
            value,
            by: Source::Agent,
            author: None,
            time_ms: 0,
            revision: 1,
        }
    }

    /// Tokens as the native pipeline gives them for a simple line.
    fn line(text: &str) -> SourceLine {
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            if text[at..].starts_with("*(")
                && let Some(end) = text[at..].find("*)")
            {
                tokens.push(token(
                    at as u32,
                    (end + 2) as u16,
                    TokenKind::Operator,
                    None,
                ));
                at += end + 2;
                continue;
            }
            if text[at..].starts_with("->") {
                tokens.push(token(at as u32, 2, TokenKind::Operator, None));
                at += 2;
                continue;
            }
            if bytes[at].is_ascii_alphabetic() {
                let start = at;
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
                let word = &text[start..at];
                let kind = if word.starts_with("sub_") {
                    TokenKind::Function
                } else if text[..start].ends_with("->") {
                    TokenKind::Field
                } else if ["rdi", "rsi", "rdx", "rcx"].contains(&word) {
                    TokenKind::Param
                } else if word == "rsp" {
                    TokenKind::Global
                } else {
                    TokenKind::Local
                };
                let entity = (kind == TokenKind::Function).then(|| EntityRef::Address {
                    address: u64::from_str_radix(&word[4..], 16).unwrap_or(0),
                });
                tokens.push(token(start as u32, (at - start) as u16, kind, entity));
                continue;
            }
            at += 1;
        }
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens,
        }
    }

    fn set() -> AnnotationSet {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(
            "struct inner { short a; short b[4]; };\
             struct conn { int fd; int state; struct conn *next; struct inner in; \
             unsigned flags : 3; long total; };",
            &abi,
            &c::NoTypes,
            ParseOptions::default(),
        )
        .unwrap();
        let mut set = AnnotationSet::default();
        let local = store::SetResolver::new(&set);
        let _ = &local;
        let values: Vec<(String, Value)> = parsed
            .types
            .iter()
            .map(|def| {
                (
                    def.name.clone(),
                    store::def_to_json(def, store::DECLARED, &abi, &c::NoTypes, None),
                )
            })
            .collect();
        for (name, value) in values {
            set.insert_for_tests(store::STRUCT, &name, entry(value));
        }
        let (name, sig) = c::parse_prototype(
            "long handle(struct conn *c, int n)",
            &abi,
            &crate::types::store::SetResolver::new(&set),
        )
        .unwrap();
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::signature_to_json(Some(&name), &sig, store::DECLARED)),
        );
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let array = c::parse_type("struct conn [4]", &abi, &store::SetResolver::new(&set)).unwrap();
        set.insert_for_tests(
            store::GLOBAL,
            "0x5000",
            entry(
                json!({"source": "declared", "name": "g_conns", "type": store::ty_to_json(&array)}),
            ),
        );
        set.insert_for_tests(
            store::VARIABLE,
            "0x1000/rsp-0x20",
            entry(json!({"source": "debug_info", "name": "count", "type": store::ty_to_json(&Ty::Base{name: "int".into(), size: 4, encoding: Encoding::Signed})})),
        );
        set
    }

    fn shown(set: &AnnotationSet, text: &str) -> String {
        let lines = [line(text)];
        let applied = apply(set, &"a".repeat(64), 0x1000, &"b".repeat(64), &lines, true).unwrap();
        let mut out = String::new();
        let mut last = 0;
        for edit in &applied.edits[0] {
            out.push_str(&text[last..edit.start]);
            out.push_str(&edit.text);
            last = edit.end;
        }
        out.push_str(&text[last..]);
        out
    }

    #[test]
    fn exact_members_are_named_and_the_rest_is_left_alone() {
        let set = set();
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + 0x4);"),
            "    v1 = (uint32_t)c->state;"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)rdi;"),
            "    v1 = (uint32_t)c->fd;"
        );
        assert_eq!(
            shown(
                &set,
                "    v1 = *(uint32_t*)(*(uint64_t*)(rdi + 0x8) + 0x4);"
            ),
            "    v1 = (uint32_t)c->next->state;"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint16_t*)(rdi + 0x14);"),
            "    v1 = (uint16_t)c->in.b[1];"
        );
        // Inside a member, a size that differs, a bitfield: unchanged.
        assert_eq!(
            shown(&set, "    v1 = *(uint16_t*)(rdi + 0x5);"),
            "    v1 = *(uint16_t*)(c + 0x5);"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint64_t*)(rdi + 0x4);"),
            "    v1 = *(uint64_t*)(c + 0x4);"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + 0x20);"),
            "    v1 = *(uint32_t*)(c + 0x20);"
        );
        // An untyped register is left alone, a parameter is renamed.
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdx + 0x4) + rsi;"),
            "    v1 = *(uint32_t*)(rdx + 0x4) + n;"
        );
        // A typed global array and a stack slot.
        assert_eq!(
            shown(&set, "    *(uint64_t*)0x5058 = 1;"),
            "    g_conns[2].next = 1;"
        );
        assert_eq!(
            shown(&set, "    *(uint32_t*)(rsp - 0x20) = 1;"),
            "    count = 1;"
        );
        assert_eq!(
            shown(&set, "    *(uint64_t*)(rsp - 0x20) = 1;"),
            "    *(uint64_t*)(rsp - 0x20) = 1;"
        );
        // Index expressions are not guessed.
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + rsi * 8 + 0x4);"),
            "    v1 = *(uint32_t*)(c + n * 8 + 0x4);"
        );
    }

    /// The struct-types layer's fields through a pointer of a known type
    /// are shown as its members when the width agrees with the definitions
    /// before the function.
    #[test]
    fn inferred_fields_through_a_known_pointer_are_its_members() {
        let set = set();
        let definitions: Vec<SourceLine> = [
            "struct s_1000_1 {",
            "    uint32_t field_0;",
            "    uint32_t field_4;",
            "    uint64_t field_8;",
            "    uint64_t field_10;",
            "    uint64_t field_20;",
            "};",
        ]
        .into_iter()
        .map(line)
        .collect();
        let shown_with = |text: &str| {
            let mut lines = definitions.clone();
            lines.push(line(text));
            shown_lines(&set, &lines, true).0.pop().unwrap()
        };
        assert_eq!(shown_with("    v1 = rdi->field_4;"), "    v1 = c->state;");
        assert_eq!(shown_with("    v1 = rdi->field_0;"), "    v1 = c->fd;");
        assert_eq!(shown_with("    rdi->field_8 = 0;"), "    c->next = 0;");
        assert_eq!(shown_with("    v1 = rdi->field_20;"), "    v1 = c->total;");
        // No member of 8 bytes at 0x10 (`in` is 10), or an untyped base:
        // unchanged but for the parameter's name.
        assert_eq!(
            shown_with("    v1 = rdi->field_10;"),
            "    v1 = c->field_10;"
        );
        assert_eq!(
            shown_with("    v1 = rdx->field_4;"),
            "    v1 = rdx->field_4;"
        );
        // Without the definitions the width is not known: unchanged.
        assert_eq!(
            shown(&set, "    v1 = rdi->field_4;"),
            "    v1 = c->field_4;"
        );
    }

    #[test]
    fn the_header_shows_the_prototype() {
        let set = set();
        let header = "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {";
        assert_eq!(shown(&set, header), "long handle(struct conn *c, int n) {");
        // C allows a parameter the function does not use.
        let other = "uint64_t sub_1000(uint64_t rdi) {";
        assert_eq!(shown(&set, other), "long handle(struct conn *c, int n) {");
        // Also one before those it uses.
        let other = "uint64_t sub_1000(uint64_t rsi) {";
        assert_eq!(shown(&set, other), "long handle(struct conn *c, int n) {");
    }

    /// `T &` is shown as the pointer the text uses it as; the answer's
    /// signature keeps what the debug file states.
    #[test]
    fn a_reference_is_shown_as_a_pointer() {
        let set = set();
        let resolver = store::SetResolver::new(&set);
        let ty = |text| c::parse_type(text, &Abi::SYSV_X86_64, &resolver).unwrap();
        let reference = |to: Ty| Ty::Pointer {
            to: Box::new(to),
            size: 8,
            reference: true,
        };
        for (declared, stated, printed) in [
            (
                "const struct conn",
                "const struct conn &p",
                "const struct conn *p",
            ),
            ("struct conn *", "struct conn *&p", "struct conn **p"),
            ("int [4]", "int (&p)[4]", "int (*p)[4]"),
            ("char", "char &p", "char *p"),
        ] {
            let mut set = self::set();
            let signature = Signature {
                ret: Some(reference(ty("struct conn"))),
                params: vec![("p".to_owned(), reference(ty(declared)))],
                ..Default::default()
            };
            set.insert_for_tests(
                store::SIGNATURE,
                "0x1000",
                entry(store::signature_to_json(
                    Some("pick"),
                    &signature,
                    store::DEBUG_INFO,
                )),
            );
            let lines = [line("uint64_t sub_1000(uint64_t rdi) {")];
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("struct conn *pick({printed}) {{"));
            assert_eq!(
                summary["signature"]["decl"],
                format!("struct conn &pick({stated})")
            );
        }
        // One to a function, and one inside another type.
        let call = Signature {
            ret: Some(ty("int")),
            params: vec![(String::new(), reference(ty("struct conn")))],
            ..Default::default()
        };
        let call = Ty::Function(Box::new(call));
        for (ty, printed) in [
            (reference(call.clone()), "int (*f)(struct conn *)"),
            (
                Ty::Array {
                    of: Box::new(Ty::Pointer {
                        to: Box::new(call),
                        size: 8,
                        reference: false,
                    }),
                    count: Some(2),
                },
                "int (*f[2])(struct conn *)",
            ),
        ] {
            assert_eq!(c::render(&safe_ty(&ty), "f"), printed);
        }
    }

    #[test]
    fn hostile_lines_do_not_panic() {
        let set = set();
        for text in [
            "*(",
            "*(uint32_t*)",
            "*(uint32_t*)(",
            "*(uint32_t*)(rdi +",
            "*(uint32_t*)(rdi + 0x)",
            "*(uint32_t*)(rdi - 0xffffffffffffffff)",
            "*(uint32_t*)0xffffffffffffffff",
            "*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)rdi",
        ] {
            let _ = shown(&set, text);
        }
    }

    /// A line with the byte spans the native pipeline's tokens cover.
    fn tokened(text: &str, spans: &[(usize, usize, TokenKind)]) -> SourceLine {
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: spans
                .iter()
                .map(|&(start, len, kind)| token(start as u32, len as u16, kind, None))
                .collect(),
        }
    }

    /// A set that declares `declarations`, configures the ABI and applies
    /// `ty` to the variable `variable` of the function at 0x1000.
    fn pointer_set(declarations: &str, variable: &str, ty: &str) -> AnnotationSet {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(declarations, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let resolver = store::SetResolver::new(&set);
        let ty = c::parse_type(ty, &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::VARIABLE,
            &format!("0x1000/{variable}"),
            entry(json!({
                "source": "declared",
                "type": store::ty_to_json(&ty),
                "c": c::render(&ty, ""),
                "pin": "b".repeat(64),
            })),
        );
        set
    }

    /// The lines as the answer shows them, and the reply's types object.
    fn shown_lines(set: &AnnotationSet, lines: &[SourceLine], whole: bool) -> (Vec<String>, Value) {
        let applied = applied_lines(set, lines, whole);
        (printed(lines, &applied), applied.summary)
    }

    /// The lines with their edits.
    fn printed(lines: &[SourceLine], applied: &Applied) -> Vec<String> {
        let mut shown = Vec::new();
        for (index, (line, edits)) in lines.iter().zip(&applied.edits).enumerate() {
            let mut text = String::new();
            for part in call_arguments::Part::line(line.text.len()).split(applied.moved(index)) {
                let mut last = part.range.start;
                for edit in edits.iter().filter(|edit| part.has(edit.start, edit.end)) {
                    text.push_str(&line.text[last..edit.start]);
                    text.push_str(&edit.text);
                    last = edit.end;
                }
                text.push_str(&line.text[last..part.range.end]);
            }
            shown.push(text);
        }
        shown
    }

    fn applied_lines(set: &AnnotationSet, lines: &[SourceLine], whole: bool) -> Applied {
        let artifact = "b".repeat(64);
        PinnedTypes::select(set, 0x1000, &artifact, || {
            Ok(crate::decompile::profile::before_aarch64_call_arguments().id)
        })
        .unwrap()
        .apply(lines, whole)
        .unwrap()
    }

    fn declaration_line(
        text: &str,
        ty_len: usize,
        var_start: usize,
        cast_start: usize,
        cast_len: usize,
    ) -> SourceLine {
        tokened(
            text,
            &[
                (4, ty_len, TokenKind::Type),
                (var_start, 2, TokenKind::Local),
                (cast_start, cast_len, TokenKind::Type),
            ],
        )
    }

    /// A variable the text declares `uint32_t *` and applies as a struct
    /// pointer: its constant subscripts are the struct's fields, and the
    /// declaration and the cast of the old type change with it.
    #[test]
    fn an_applied_struct_pointer_renders_subscripts_as_fields() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; unsigned other; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe] + v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
                (19, 1, TokenKind::Operator),
                (21, 2, TokenKind::Local),
                (24, 3, TokenKind::Literal),
                (27, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct account *v1 = (struct account *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return v1->balance + v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
        assert!(
            summary["substitutions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["kind"] == "field" && row["shown"] == "v1->balance"),
            "{summary}"
        );
    }

    /// An applied typedef to a struct pointer is printed as the typedef,
    /// with the space its spelling needs before the declarator.
    #[test]
    fn an_applied_typedef_to_a_struct_pointer_keeps_its_spelling() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; }; typedef struct account *account_p;",
            "v1",
            "account_p",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, _) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    account_p v1 = (account_p)sub_2000(?);");
        assert_eq!(shown[1], "    return v1->balance;");
    }

    /// A type given to a local of an earlier decompilation applies to the
    /// ones with the same text, like a name.
    #[test]
    fn a_typed_local_follows_the_same_text() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; }; typedef struct account *account_p;",
            "v1",
            "account_p",
        );
        let line = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let artifact = "c".repeat(64);
        for (same, shown) in [(vec![], false), (vec!["b".repeat(64)], true)] {
            let pins = annotations::present::Pins {
                artifact: &artifact,
                same: &same,
                left_out: None,
            };
            let applied = PinnedTypes::select(&set, 0x1000, pins, || {
                Ok(crate::decompile::profile::before_aarch64_call_arguments().id)
            })
            .unwrap()
            .apply(std::slice::from_ref(&line), true)
            .unwrap();
            assert_eq!(!applied.edits[0].is_empty(), shown);
        }
    }

    /// A use the new type cannot name (a subscript whose byte offset is
    /// padding, no member) no longer keeps the whole variable as printed:
    /// the declaration takes the applied type, and that use reads through
    /// the stored pointer type, so C still counts it in 4-byte elements.
    /// The answer lists it as unresolved.
    #[test]
    fn a_use_the_new_type_cannot_render_reads_through_the_stored_type() {
        let set = pointer_set(
            "struct hole { unsigned a; unsigned long long b; };",
            "v1",
            "struct hole *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0x1];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct hole *v1 = (struct hole *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return ((uint32_t *)v1)[0x1];");
        assert_eq!(summary["variables_used"], json!(["v1"]));
        assert_eq!(summary["fields_unresolved"]["status"], "partial");
        assert_eq!(summary["fields_unresolved"]["count"], 1);
        assert_eq!(summary["fields_unresolved"]["uses"][0]["was"], "v1[0x1]");
    }

    /// `*p` of an applied struct pointer is its first field.
    #[test]
    fn an_applied_struct_pointer_renders_a_dereference_as_its_first_field() {
        let set = pointer_set(
            "struct point { unsigned x; unsigned y; };",
            "v2",
            "struct point *",
        );
        let declaration = declaration_line(
            "    uint32_t *v2 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return *v2;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Operator),
                (12, 2, TokenKind::Local),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct point *v2 = (struct point *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return v2->x;");
        assert_eq!(summary["variables_used"], json!(["v2"]));
    }

    /// A page that is not the whole function keeps the declaration and the
    /// subscripts: a later page's uses are not here to be rewritten too.
    #[test]
    fn a_partial_page_leaves_declarations_and_subscripts_alone() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; unsigned other; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], false);
        assert_eq!(shown[0], "    uint32_t *v1 = (uint32_t *)sub_2000(?);");
        assert_eq!(shown[1], "    return v1[0xe];");
        assert!(summary["variables_used"].is_null(), "{summary}");
    }

    /// A pointer to an integer is no structure: the inferred pointer text
    /// stays as printed.
    #[test]
    fn a_pointer_to_an_integer_leaves_the_inferred_pointer_text_alone() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "unsigned int *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    uint32_t *v1 = (uint32_t *)sub_2000(?);");
        assert_eq!(shown[1], "    return v1[0xe];");
        assert_eq!(summary["substitution_count"], 0);
    }

    /// The dereference form the older emitter prints, through an applied
    /// struct pointer, still becomes the field.
    #[test]
    fn an_applied_struct_pointer_renders_a_cast_dereference_as_a_field() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let (shown, summary) =
            shown_lines(&set, &[line("    v1 = *(uint32_t*)(v1 + 0x38);")], true);
        assert_eq!(shown[0], "    v1 = v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// The emitter's top declaration block prints the type without a token;
    /// the text before the name still gives the element size and is
    /// rewritten with the applied type.
    #[test]
    fn a_top_declaration_without_a_type_token_is_rewritten() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let declaration = tokened("    uint32_t *v1;", &[(14, 2, TokenKind::Local)]);
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    struct account *v1;");
        assert_eq!(shown[1], "    return v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// A cast that is not the initializer's outermost value is left alone:
    /// its operand's type decides the arithmetic, so changing it would move
    /// the address.
    #[test]
    fn a_cast_inside_an_initializer_arithmetic_is_left_alone() {
        let set = pointer_set(
            "struct bytefield { unsigned char pad[0xe]; unsigned char b; };",
            "v1",
            "struct bytefield *",
        );
        let declaration = tokened(
            "    char *v1 = (char*)out + 5;",
            &[
                (4, 6, TokenKind::Type),
                (10, 2, TokenKind::Local),
                (15, 7, TokenKind::Type),
                (22, 3, TokenKind::Local),
            ],
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, _) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    struct bytefield *v1 = (char*)out + 5;");
        assert_eq!(shown[1], "    return (char)v1->b;");
    }

    /// The lines and the summaries of pages of `size` lines, in the order of
    /// the pages but asked from the first or from the last one, of a set that
    /// has not been asked before. The whole text is read once.
    fn paged_lines(
        set: &AnnotationSet,
        lines: &[SourceLine],
        size: usize,
        last_first: bool,
    ) -> (Vec<String>, Vec<Value>) {
        let artifact = "b".repeat(64);
        let pinned = PinnedTypes::select(set, 0x1000, &artifact, || {
            Ok(crate::decompile::profile::before_aarch64_call_arguments().id)
        })
        .unwrap();
        let mut offsets: Vec<usize> = (0..lines.len()).step_by(size).collect();
        if last_first {
            offsets.reverse();
        }
        let mut reads = 0;
        let mut shown = vec![String::new(); lines.len()];
        let mut summaries = Vec::new();
        for offset in offsets {
            let page = &lines[offset..(offset + size).min(lines.len())];
            let applied = pinned
                .page(page, offset, lines.len(), || {
                    reads += 1;
                    Ok(lines.to_vec())
                })
                .unwrap()
                .unwrap();
            assert_eq!(applied.edits.len(), page.len());
            let count: usize = applied.edits.iter().map(Vec::len).sum();
            assert_eq!(applied.summary["substitution_count"], count);
            for (at, text) in printed(page, &applied).into_iter().enumerate() {
                shown[offset + at] = text;
            }
            summaries.push(applied.summary);
        }
        assert_eq!(reads, 1);
        if last_first {
            summaries.reverse();
        }
        (shown, summaries)
    }

    fn assert_pages_show_the_whole(declarations: &str, prototype: &str, texts: &[&str]) {
        let lines = lexed_lines(texts);
        let (whole, summary) = shown_lines(&signature_set(declarations, prototype), &lines, true);
        for size in 1..lines.len() {
            for last_first in [false, true] {
                let set = signature_set(declarations, prototype);
                let (paged, summaries) = paged_lines(&set, &lines, size, last_first);
                assert_eq!(paged, whole, "{size} lines, last first: {last_first}");
                for page in summaries {
                    assert_eq!(page["signature"], summary["signature"]);
                }
            }
        }
    }

    /// What a page shows does not depend on the page: a header, a rewritten
    /// declaration and the uses of both are the same in pages of any size,
    /// asked in any order.
    #[test]
    fn pages_show_the_header_and_the_uses_of_the_whole_answer() {
        assert_pages_show_the_whole(
            "struct Item { uint8_t pad[0x10]; uint64_t id; uint64_t code; };",
            "uint64_t find(struct Item *item, uint64_t key)",
            &[
                "uint64_t sub_1000(uint64_t *rdi, uint64_t rsi) {",
                "    sub_1180(rdi + 2);",
                "    sub_1180(rdi[2]);",
                "    if (rdi[3] == rsi) {",
                "        return rdi[1];",
                "    }",
                "    return rdi[2];",
                "}",
            ],
        );
    }

    /// One access of the last page that the prototype does not explain
    /// withholds it on every page, not from that page on.
    #[test]
    fn a_use_on_the_last_page_withholds_a_prototype_on_every_page() {
        let declarations = "struct Item { uint64_t id; uint64_t code; };";
        let prototype = "uint64_t find(struct Item *item)";
        let texts = [
            "struct s_1000_1 {",
            "    uint64_t field_0;",
            "    uint8_t pad_8[0x3c];",
            "    uint32_t field_44;",
            "};",
            "uint64_t sub_1000(struct s_1000_1 *rdi) {",
            "    sub_1180(rdi->field_0);",
            "    return rdi->field_44;",
            "}",
        ];
        assert_pages_show_the_whole(declarations, prototype, &texts);
        let set = signature_set(declarations, prototype);
        let (shown, summaries) = paged_lines(&set, &lexed_lines(&texts), 3, false);
        assert_eq!(shown, texts);
        for page in summaries {
            let reason = page["signature"]["withheld"].as_str().unwrap();
            assert!(reason.contains("field_44"), "{reason}");
        }
    }

    /// A name somebody gave a parameter in another text is not applied, and
    /// does not keep the declared one out of the body.
    #[test]
    fn a_name_for_another_text_leaves_a_parameter_its_declared_name() {
        let mut set = signature_set(
            "struct Item { uint64_t id; };",
            "uint64_t find(struct Item *item)",
        );
        let texts = [
            "uint64_t sub_1000(uint64_t *rdi) {",
            "    return sub_1180(rdi, rdi[0]);",
            "}",
        ];
        let expected = [
            "uint64_t find(struct Item *item) {",
            "    return sub_1180(item, item->id);",
            "}",
        ];
        assert_eq!(shown_lines(&set, &lexed_lines(&texts), true).0, expected);
        set.insert_for_tests(
            annotations::VARIABLE_NAME,
            &annotations::variable_key(0x1000, "rdi"),
            entry(json!({"name": "thing", "pin": "c".repeat(64)})),
        );
        assert_eq!(shown_lines(&set, &lexed_lines(&texts), true).0, expected);
    }

    /// Clients that page a function each, in turn: the text of a function is
    /// read and decided once, not for every page.
    #[test]
    fn functions_paged_in_turn_are_read_once_each() {
        let set = signature_set(
            "struct Item { uint64_t id; uint64_t code; };",
            "uint64_t find(struct Item *item)",
        );
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t *rdi) {",
            "    sub_1180(rdi[1]);",
            "    return rdi[0];",
            "}",
        ]);
        let artifact = "b".repeat(64);
        let reads = std::cell::Cell::new(0);
        let ask = |entry: usize, offset: usize| {
            let entry = 0x1000 + entry as u64 * 0x100;
            let shown = PinnedTypes::select(&set, entry, &artifact, || {
                Ok(crate::decompile::profile::before_aarch64_call_arguments().id)
            })
            .unwrap()
            .page(&lines[offset..offset + 1], offset, lines.len(), || {
                reads.set(reads.get() + 1);
                Ok(lines.to_vec())
            })
            .unwrap();
            // The first line has the name of the function at 0x1000.
            assert_eq!(
                shown.is_some_and(|page| !page.edits[0].is_empty()),
                offset == 0 || entry == 0x1000 && offset < 3
            );
        };
        let few = annotations::MAX_RECENT;
        for offset in 0..lines.len() {
            for entry in 0..few {
                ask(entry, offset);
            }
        }
        assert_eq!(reads.get(), few);
        // One more takes the place of the one asked longest ago.
        ask(0, 0);
        ask(few, 0);
        ask(0, 1);
        assert_eq!(reads.get(), few + 1);
        ask(1, 0);
        assert_eq!(reads.get(), few + 2);
    }

    /// The reply's substitutions are only those of the lines it keeps.
    #[test]
    fn an_answer_lists_the_substitutions_of_the_lines_it_keeps() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let lines = [declaration, body];
        let applied = applied_lines(&set, &lines, true);
        let kept = summary_kept(&applied, &lines, 1);
        assert_eq!(kept["substitution_count"], 2);
        assert!(
            !kept["substitutions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["kind"] == "field"),
            "{kept}"
        );
    }

    /// A typed global that an access names is recorded, so a caller can
    /// tell whether storing it changed the text.
    #[test]
    fn a_typed_global_access_is_recorded_as_used() {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(
            "struct account { unsigned balance; unsigned other; };",
            &abi,
            &c::NoTypes,
            ParseOptions::default(),
        )
        .unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let resolver = store::SetResolver::new(&set);
        let ty = c::parse_type("struct account", &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::GLOBAL,
            "0x3000",
            entry(json!({
                "source": "declared",
                "name": "g_account",
                "type": store::ty_to_json(&ty),
            })),
        );
        let lines = [line("    return *(uint32_t*)0x3000;")];
        let applied = applied_lines(&set, &lines, true);
        let mut shown = String::new();
        let mut last = 0;
        let text = &lines[0].text;
        for edit in &applied.edits[0] {
            shown.push_str(&text[last..edit.start]);
            shown.push_str(&edit.text);
            last = edit.end;
        }
        shown.push_str(&text[last..]);
        assert_eq!(shown, "    return g_account.balance;");
        assert_eq!(applied.summary["globals_used"], json!(["0x3000"]));
    }

    /// A variable in a pseudocode page without token spans is reported with
    /// that cause, not "no access matched".
    #[test]
    fn a_variable_without_tokens_is_unresolved_with_its_cause() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let lines = [SourceLine {
            text: "    return v1[0xe];".to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        }];
        let applied = applied_lines(&set, &lines, true);
        let rows = applied.summary["variables_unresolved"].as_array().unwrap();
        let row = rows.iter().find(|row| row["variable"] == "v1").unwrap();
        assert!(
            row["reason"].as_str().unwrap().contains("no tokens"),
            "{row}"
        );
        assert!(applied.summary["variables_used"].is_null());
    }

    /// The stored header the signature rewrite replaces; its parameters
    /// carry no type tokens, as the emitter prints them.
    fn h3_header() -> SourceLine {
        let mut line = tokened(
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
                (41, 3, TokenKind::Param),
            ],
        );
        line.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        line
    }

    fn signature_set(declarations: &str, prototype: &str) -> AnnotationSet {
        elf_signature_set(Abi::SYSV_X86_64, "x86_64", declarations, prototype)
    }

    fn elf_signature_set(
        abi: Abi,
        architecture: &str,
        declarations: &str,
        prototype: &str,
    ) -> AnnotationSet {
        let parsed = c::parse(declarations, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(
                &abi,
                Platform::Posix,
                "elf",
                architecture,
            )),
        );
        let resolver = store::SetResolver::new(&set);
        let (name, sig) = c::parse_prototype(prototype, &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::signature_to_json(Some(&name), &sig, store::DECLARED)),
        );
        set
    }

    fn i386_signature(format: &str, prototype: &str) -> AnnotationSet {
        target_signature(format, "i386", prototype)
    }

    fn target_signature(format: &str, architecture: &str, prototype: &str) -> AnnotationSet {
        let (abi, platform) = store::abi_for(format, architecture).unwrap();
        let mut set = AnnotationSet::default();
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, platform, format, architecture)),
        );
        let (name, sig) = c::parse_prototype(prototype, &abi, &c::NoTypes).unwrap();
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::signature_to_json(Some(&name), &sig, store::DECLARED)),
        );
        set
    }

    /// `void f(uint64_t rdi)` for code that leaves a value in the register of
    /// a result.
    #[test]
    fn a_declared_void_leaves_no_value_to_return() {
        let header = tokened(
            "uint64_t sub_1000(uint64_t rdi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (18, 8, TokenKind::Type),
                (27, 3, TokenKind::Param),
            ],
        );
        let mut lines = vec![header];
        lines[0].tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        lines.extend(
            [
                "    if (rdi == 0) return rdi + 1;",
                "    return sub_2000(rdi);",
                "}",
            ]
            .map(line),
        );
        let mut set = target_signature("elf", "x86_64", "void f(uint64_t n)");
        let (shown, summary) = shown_lines(&set, &lines, true);
        let expected = [
            "void f(uint64_t n) {",
            "    if (n == 0) return;",
            "    sub_2000(n);",
            "}",
        ];
        assert_eq!(shown, expected);
        assert_eq!(summary["void_returns"]["count"], 2, "{summary}");
        assert_eq!(summary["void_returns"]["reads_kept"], 0);
        assert!(summary.get("partial").is_none(), "{summary}");

        // Another tool's export, or the file of another build, may be wrong
        // about the result.
        let mut imported = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
        imported["source"] = json!(store::IMPORTED);
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(imported));
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], expected[0]);
        assert_eq!(shown[2], "    return sub_2000(n);");
        assert!(summary.get("void_returns").is_none());

        // A declared result stays.
        let result = target_signature("elf", "x86_64", "long f(uint64_t n)");
        let (shown, _) = shown_lines(&result, &lines, true);
        assert_eq!(shown[2], "    return sub_2000(n);");
    }

    #[test]
    fn aapcs32_prototype_names_the_parameter_in_the_header_and_store() {
        let set = target_signature("elf", "arm", "void f(uint16_t *out)");
        let mut header = tokened(
            "void sub_1000(uint16_t *arm_r0) {",
            &[
                (0, 4, TokenKind::Type),
                (5, 8, TokenKind::Function),
                (24, 6, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        let store = tokened(
            "    *arm_r0 = 7;",
            &[
                (4, 1, TokenKind::Operator),
                (5, 6, TokenKind::Param),
                (12, 1, TokenKind::Operator),
                (14, 1, TokenKind::Literal),
            ],
        );
        let lines = [header, store];
        let (before, _) = shown_lines(&set, &lines[1..], false);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void f(uint16_t *out) {");
        assert_eq!(shown[1], "    *out = 7;");
        assert_eq!(summary["substitution_count"], 2);
        assert_eq!(before, shown[1..]);
        assert_eq!(shown_lines(&set, &lines[..1], false).0, shown[..1]);
        assert_eq!(shown_lines(&set, &lines[1..], false).0, before);
        assert_eq!(lines[0].text, "void sub_1000(uint16_t *arm_r0) {");
        assert_eq!(lines[1].text, "    *arm_r0 = 7;");
    }

    #[test]
    fn aapcs32_requires_a_known_arm32_only_argument_profile() {
        use crate::decompile::profile::{
            self, AARCH64_CALL_ARGUMENTS_PROFILE_OFFSET as A64,
            ARM32_CALL_ARGUMENTS_PROFILE_OFFSET as A32,
        };
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
        let lines = arm_word("arm_r0");
        let artifact = "b".repeat(64);
        let legacy = apply(&set, &"a".repeat(64), 0x1000, &artifact, &lines, true).unwrap();
        assert_eq!(legacy.edits[0][0].text, "uint32_t f(uint32_t n)");
        assert_eq!(legacy.edits[1][0].text, "n");
        let old = profile::before_arm32_call_arguments().id;
        assert_eq!(old & (A32 | A64), 0);
        let failed = PinnedTypes::select(&set, 0x1000, &artifact, || anyhow::bail!("read failed"));
        assert_eq!(failed.err(), Some(PROFILE_UNAVAILABLE));
        for id in [
            old,
            old | A64,
            old | A32 | A64,
            profile::ProfileId::MAX & !A64,
        ] {
            let pinned = PinnedTypes::select(&set, 0x1000, &artifact, || Ok(id)).unwrap();
            let applied = pinned.apply(&lines, true).unwrap();
            assert_eq!(applied.edits, legacy.edits, "{id:?}");
            assert_eq!(applied.summary, legacy.summary, "{id:?}");
        }
        let mut reads = 0;
        let pinned = PinnedTypes::select(&set, 0x1000, &artifact, || {
            reads += 1;
            Ok(old | A32)
        })
        .unwrap();
        for whole in [true, false] {
            let applied = pinned.apply(&lines, whole).unwrap();
            assert_eq!(applied.edits[1][0].text, "n");
        }
        assert_eq!(reads, 1);
    }

    #[test]
    fn only_an_arm_elf_signature_needs_the_stored_profile() {
        let artifact = "b".repeat(64);
        let no_read = || -> anyhow::Result<crate::decompile::profile::ProfileId> {
            panic!("unrelated display opened the manifest")
        };
        let mut set = target_signature("elf", "arm", "int f(int n)");
        assert!(
            !PinnedTypes::select(&set, 0x2000, &artifact, no_read)
                .unwrap()
                .native_arm_names
        );
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::pack(json!({"name": "f", "name_only": true}))),
        );
        assert!(
            !PinnedTypes::select(&set, 0x1000, &artifact, no_read)
                .unwrap()
                .native_arm_names
        );
        let x86 = target_signature("elf", "x86_64", "int f(int n)");
        assert!(
            !PinnedTypes::select(&x86, 0x1000, &artifact, no_read)
                .unwrap()
                .native_arm_names
        );
        for (format, arch) in [
            ("raw_firmware", "arm"),
            ("macho", "arm"),
            ("elf", "aarch64"),
        ] {
            let mut set = target_signature("elf", "arm", "int f(int n)");
            set.insert_for_tests(
                store::CONFIG,
                store::CONFIG_KEY,
                entry(store::config_value(
                    &Abi::AAPCS32,
                    Platform::Posix,
                    format,
                    arch,
                )),
            );
            assert!(
                !PinnedTypes::select(&set, 0x1000, &artifact, no_read)
                    .unwrap()
                    .native_arm_names
            );
        }
    }

    fn arm_word(register: &str) -> [SourceLine; 2] {
        let mut header = tokened(
            &format!("uint32_t sub_1000(uint32_t {register}) {{"),
            &[
                (9, 8, TokenKind::Function),
                (27, register.len(), TokenKind::Param),
            ],
        );
        header.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        let body = tokened(
            &format!("    return {register};"),
            &[(11, register.len(), TokenKind::Param)],
        );
        [header, body]
    }

    #[test]
    fn aapcs32_uses_exact_register_tokens_on_each_page() {
        let set = target_signature("elf", "thumb", "uint32_t f(int a, int b, int c, int d)");
        let mut body = tokened(
            "    return arm_r0 + arm_r1 + arm_r2 + arm_r3;",
            &[
                (11, 6, TokenKind::Param),
                (20, 6, TokenKind::Param),
                (29, 6, TokenKind::Param),
                (38, 6, TokenKind::Param),
            ],
        );
        let blank = tokened("}", &[]);
        assert!(applied_lines(&set, &[blank], false).edits[0].is_empty());
        assert_eq!(
            shown_lines(&set, std::slice::from_ref(&body), false).0[0],
            "    return a + b + c + d;"
        );
        body.tokens[0].kind = TokenKind::Local;
        body.tokens[1].kind = TokenKind::Global;
        assert_eq!(
            shown_lines(&set, &[body], false).0[0],
            "    return arm_r0 + arm_r1 + c + d;"
        );
        let mixed = tokened(
            "    return arm_r0 + arm_r0;",
            &[(11, 6, TokenKind::Param), (20, 6, TokenKind::Local)],
        );
        assert_eq!(
            shown_lines(&set, &[mixed], false).0[0],
            "    return a + arm_r0;"
        );
        for register in ["arm_r4", "arm_r10", "stack_0"] {
            let lines = arm_word(register);
            assert!(applied_lines(&set, &lines[1..], false).edits[0].is_empty());
        }
        let x86 = target_signature("elf", "x86_64", "int f(int a)");
        assert!(applied_lines(&x86, &arm_word("arm_r0")[1..], false).edits[0].is_empty());
    }

    #[test]
    fn aapcs32_keeps_unnamed_parameters_and_legacy_spellings() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t)");
        for register in ["arm_r0", "r0"] {
            let lines = arm_word(register);
            let (shown, _) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("uint32_t f(uint32_t {register}) {{"));
            assert_eq!(shown[1], lines[1].text);
        }
    }

    #[test]
    fn aapcs32_uses_only_a_current_variable_name_pin() {
        let lines = arm_word("arm_r0");
        for (pin, name) in [("b", "chosen"), ("c", "value")] {
            let mut set = target_signature("elf", "arm", "uint32_t f(uint32_t value)");
            set.insert_for_tests(
                annotations::VARIABLE_NAME,
                &annotations::variable_key(0x1000, "arm_r0"),
                entry(json!({"name":"chosen", "pin":pin.repeat(64)})),
            );
            let (shown, _) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("uint32_t f(uint32_t {name}) {{"));
            // A live variable name is left to annotations::present. A
            // stale one must not block the saved parameter name.
            assert_eq!(
                shown[1],
                if pin == "b" {
                    "    return arm_r0;"
                } else {
                    "    return value;"
                }
            );
        }
    }

    #[test]
    fn aapcs32_withholds_uncertain_register_assignments() {
        for prototype in [
            "uint32_t f(uint64_t wide, int n)",
            "uint32_t f(float first, int n)",
            "struct large f(int n)",
            "uint32_t f(int n, ...)",
            "uint32_t f(int a, int b, int c, int d, int e)",
        ] {
            let set = target_signature("elf", "arm", prototype);
            let lines = arm_word("arm_r0");
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], lines[0].text, "{prototype}");
            assert_eq!(shown[1], lines[1].text, "{prototype}");
            assert_eq!(summary["signature"]["header_rewritten"], false);
            assert_eq!(summary["partial"], true);
            assert!(partial_reason(&summary).unwrap().contains("AAPCS32"));
            assert!(applied_lines(&set, &lines[1..], false).edits[0].is_empty());
        }
    }

    #[test]
    fn aapcs32_a_missing_first_register_never_shifts_the_second() {
        for register in ["arm_r1", "arm_r4", "arm_d0", "stack_0"] {
            let set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
            let lines = arm_word(register);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("uint32_t f(uint32_t {register}) {{"));
            assert_eq!(shown[1], lines[1].text);
            assert_eq!(summary["signature"]["header_rewritten"], false);
            assert_eq!(summary["partial"], true);
            assert!(partial_reason(&summary).unwrap().contains("AAPCS32"));
            assert!(applied_lines(&set, &lines[1..], false).edits[0].is_empty());
        }
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t n, uint32_t m)");
        let lines = arm_word("arm_r1");
        let (body, _) = shown_lines(&set, &lines[1..], false);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "uint32_t f(uint32_t m) {");
        assert_eq!(shown[1], "    return m;");
        assert_eq!(body, shown[1..]);
        assert_eq!(summary["signature"]["header_rewritten"], false);
        assert!(partial_reason(&summary).unwrap().contains("AAPCS32"));
    }

    #[test]
    fn aapcs32_does_not_overwrite_a_variable_type() {
        let mut set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
        let ty = c::parse_type("uint32_t", &Abi::AAPCS32, &c::NoTypes).unwrap();
        set.insert_for_tests(
            store::VARIABLE,
            "0x1000/arm_r0",
            entry(json!({
                "name": "chosen",
                "type": store::ty_to_json(&ty),
                "source": store::DECLARED,
                "pin": "b".repeat(64),
            })),
        );
        let (shown, summary) = shown_lines(&set, &arm_word("arm_r0"), true);
        assert_eq!(shown[0], "uint32_t sub_1000(uint32_t chosen) {");
        assert_eq!(shown[1], "    return chosen;");
        assert!(partial_reason(&summary).unwrap().contains("variable type"));
    }

    #[test]
    fn aapcs32_checks_native_field_conflicts_after_a_header_only_page() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t *p)");
        let mut lines = arm_word("arm_r0");
        lines[0] = tokened(
            "uint32_t sub_1000(struct s_1000_1 *arm_r0) {",
            &[(9, 8, TokenKind::Function), (35, 6, TokenKind::Param)],
        );
        lines[0].tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        lines[1] = tokened(
            "    return arm_r0->field_0;",
            &[
                (11, 6, TokenKind::Param),
                (17, 2, TokenKind::Operator),
                (19, 7, TokenKind::Field),
            ],
        );
        let (header, first) = shown_lines(&set, &lines[..1], false);
        assert_eq!(header[0], "uint32_t f(struct s_1000_1 *p) {");
        assert!(partial_reason(&first).is_some());
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], header[0]);
        assert_eq!(shown[1], "    return p->field_0;");
        assert_eq!(shown_lines(&set, &lines[1..], false).0, shown[1..]);
        assert_eq!(partial_reason(&summary), partial_reason(&first));
    }

    #[test]
    fn aapcs32_conflicting_field_pages_concatenate_to_the_whole_answer() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t *p)");
        let mut lines = arm_word("arm_r0");
        lines[1] = tokened(
            "    return arm_r0->field_0;",
            &[
                (11, 6, TokenKind::Param),
                (17, 2, TokenKind::Operator),
                (19, 7, TokenKind::Field),
            ],
        );
        let (body, _) = shown_lines(&set, &lines[1..], false);
        let (header, _) = shown_lines(&set, &lines[..1], false);
        let (whole, summary) = shown_lines(&set, &lines, true);
        assert_eq!([header, body].concat(), whole);
        assert_eq!(whole[0], "uint32_t f(uint32_t p) {");
        assert_eq!(whole[1], "    return p->field_0;");
        assert!(partial_reason(&summary).is_some());
    }

    #[test]
    fn aapcs32_keeps_the_width_of_a_stored_pointer_on_every_page() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t *p)");
        let mut header = tokened(
            "uint32_t sub_1000(uint8_t *arm_r0) {",
            &[(9, 8, TokenKind::Function), (27, 6, TokenKind::Param)],
        );
        header.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        let body = tokened(
            "    return *arm_r0 + arm_r0[1];",
            &[(12, 6, TokenKind::Param), (21, 6, TokenKind::Param)],
        );
        let lines = [header, body];
        let (whole, summary) = shown_lines(&set, &lines, true);
        assert_eq!(whole[0], "uint32_t f(uint8_t *p) {");
        assert_eq!(whole[1], "    return *p + p[1];");
        assert!(partial_reason(&summary).is_some());
        assert_eq!(shown_lines(&set, &lines[..1], false).0, whole[..1]);
        assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
    }

    #[test]
    fn aapcs32_escapes_a_saved_name_once_in_the_header_and_body() {
        let mut set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
        let mut value = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
        value["params"][0]["name"] = json!("größe");
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
        let lines = arm_word("arm_r0");
        let (whole, _) = shown_lines(&set, &lines, true);
        assert_eq!(whole[0], r"uint32_t f(uint32_t gr\u{f6}\u{df}e) {");
        assert_eq!(whole[1], r"    return gr\u{f6}\u{df}e;");
        assert_eq!(shown_lines(&set, &lines[..1], false).0, whole[..1]);
        assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
    }

    #[test]
    fn aapcs32_recursive_pages_use_the_same_name_and_keep_the_stored_return() {
        for (prototype, name, param, partial) in [
            ("uint32_t f(uint32_t n)", "f", "n", false),
            ("void f(uint32_t n)", "f", "n", true),
            ("void f(double n)", "sub_1000", "arm_r0", true),
        ] {
            let set = target_signature("elf", "arm", prototype);
            let [header, _] = arm_word("arm_r0");
            let mut condition = tokened(
                "    if (sub_1000(arm_r0)) {",
                &[(8, 8, TokenKind::Function), (17, 6, TokenKind::Param)],
            );
            let mut call = tokened("    return sub_1000(7);", &[(11, 8, TokenKind::Function)]);
            for line in [&mut condition, &mut call] {
                line.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
            }
            call.tokens[0].origin = 1;
            let lines = [header, condition, call];
            let (isolated, _) = shown_lines(&set, &lines[2..], false);
            let (whole, summary) = shown_lines(&set, &lines, true);
            assert_eq!(whole[0], format!("uint32_t {name}(uint32_t {param}) {{"));
            assert_eq!(whole[1], format!("    if ({name}({param})) {{"));
            assert_eq!(whole[2], format!("    return {name}(7);"));
            assert_eq!(isolated, whole[2..]);
            assert_eq!(partial_reason(&summary).is_some(), partial);
            assert_eq!(shown_lines(&set, &lines[..1], false).0, whole[..1]);
            let (branch, info) = shown_lines(&set, &lines[1..2], false);
            assert_eq!(branch, whole[1..2]);
            assert!(info["signature"]["header_partial"].is_null());
        }
    }

    #[test]
    fn aapcs32_never_scales_an_integer_as_a_declared_pointer() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t *p)");
        let [header, _] = arm_word("arm_r0");
        let body = tokened(
            "    return arm_r0 + 4;",
            &[
                (11, 6, TokenKind::Param),
                (18, 1, TokenKind::Operator),
                (20, 1, TokenKind::Literal),
            ],
        );
        let lines = [header, body];
        let (whole, summary) = shown_lines(&set, &lines, true);
        assert_eq!(whole[0], "uint32_t f(uint32_t p) {");
        assert_eq!(whole[1], "    return p + 4;");
        assert!(partial_reason(&summary).is_some());
        assert!(summary["pointer_steps"].is_null());
        assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
    }

    #[test]
    fn aapcs32_rejects_collisions_even_on_pages_missing_the_other_name() {
        let mut header = tokened(
            "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r1) {",
            &[
                (9, 8, TokenKind::Function),
                (27, 6, TokenKind::Param),
                (44, 6, TokenKind::Param),
            ],
        );
        header.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        let body = tokened(
            "    return arm_r0 - arm_r1;",
            &[(11, 6, TokenKind::Param), (20, 6, TokenKind::Param)],
        );
        let lines = [header, body];
        for (first, second, pin) in [
            ("x", "y", "arm_r0"),
            ("x", "y", "v1"),
            ("arm_r1", "", ""),
            ("v1", "y", ""),
            ("local_10_32", "y", ""),
            ("g_1234", "y", ""),
        ] {
            let prototype = format!("uint32_t f(uint32_t {first}, uint32_t {second})");
            let mut set = target_signature("elf", "arm", &prototype);
            if !pin.is_empty() {
                set.insert_for_tests(
                    annotations::VARIABLE_NAME,
                    &annotations::variable_key(0x1000, pin),
                    entry(json!({"name": "y", "pin": "b".repeat(64)})),
                );
            }
            let (one, _) = shown_lines(&set, &arm_word("arm_r1")[1..], false);
            assert_eq!(one[0], "    return arm_r1;");
            let applied = applied_lines(&set, &lines, true);
            assert_eq!(applied.summary["substitution_count"], 0, "{prototype}");
            assert!(
                partial_reason(&applied.summary)
                    .unwrap()
                    .contains("conflicts")
            );
        }
    }

    #[test]
    fn aapcs32_checks_the_saved_abi_and_direct_register_location() {
        for (abi, register, matched) in [
            ("aapcs32", "r0", true),
            ("aapcs32", "r1", false),
            ("sysv-i386", "r0", false),
        ] {
            let mut set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
            let mut value = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
            value["abi"] = json!(abi);
            value["params"][0]["location"] = json!({"register": register});
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
            let lines = arm_word("arm_r0");
            let (whole, summary) = shown_lines(&set, &lines, true);
            if matched {
                assert_eq!(whole[0], "uint32_t f(uint32_t n) {");
                assert_eq!(whole[1], "    return n;");
                assert!(partial_reason(&summary).is_none());
            } else {
                assert_eq!(whole[0], lines[0].text);
                assert_eq!(whole[1], lines[1].text);
                assert!(partial_reason(&summary).unwrap().contains("disagree"));
            }
            assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
        }
    }

    /// In another order than the declaration's every register has to be
    /// stated.
    #[test]
    fn aapcs32_a_reordered_list_needs_every_register() {
        for (location, matched) in [
            (json!({"entry_register": "r0"}), true),
            (json!({"entry_register": "r1"}), false),
            (json!(null), false),
        ] {
            let mut set = target_signature("elf", "arm", "uint32_t f(uint32_t n)");
            let mut value = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
            value[store::REORDERED] = json!(true);
            value["params"][0]["location"] = location;
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
            let lines = arm_word("arm_r0");
            let (shown, summary) = shown_lines(&set, &lines, true);
            let name = if matched { "n" } else { "arm_r0" };
            assert_eq!(shown[1], format!("    return {name};"), "{summary}");
            assert_eq!(partial_reason(&summary).is_none(), matched, "{summary}");
        }
    }

    fn arm_debug_signature(prototype: &str, matched: bool, packed: bool) -> AnnotationSet {
        let abi = Abi::AAPCS32;
        let (name, sig) = c::parse_prototype(prototype, &abi, &c::NoTypes).unwrap();
        let mut value = store::signature_to_json(Some(&name), &sig, store::DEBUG_INFO);
        let sha = "0123456789abcdef".repeat(4);
        value["debug_file"] = json!(store::debug_ref(&sha));
        let mut set = AnnotationSet::default();
        if matched {
            let file = json!({"sha256": sha, "reader": crate::types::debug::READER});
            set.insert_for_tests(store::DEBUG_FILE, &sha, entry(file));
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "arm")),
        );
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(if packed { store::pack(value) } else { value }),
        );
        set
    }

    #[test]
    fn aapcs32_a_declared_and_an_imported_prototype_name_the_text() {
        let prototype = "uint32_t f(uint32_t n)";
        let lines = arm_word("arm_r0");
        for packed in [false, true] {
            for declared in [false, true] {
                let mut set = arm_debug_signature(prototype, true, packed);
                if declared {
                    // apply_type replaces the signature at this address.
                    // The matched debug file is still in the same set.
                    let abi = Abi::AAPCS32;
                    let (name, sig) = c::parse_prototype(prototype, &abi, &c::NoTypes).unwrap();
                    let mut value = store::signature_to_json(Some(&name), &sig, store::DECLARED);
                    value["abi"] = json!(abi.name);
                    set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
                }
                let (whole, summary) = shown_lines(&set, &lines, true);
                assert_eq!(whole[0], "uint32_t f(uint32_t n) {");
                assert_eq!(whole[1], "    return n;");
                let source = if declared {
                    store::DECLARED
                } else {
                    store::DEBUG_INFO
                };
                assert_eq!(summary["signature"]["source"], source);
                assert!(partial_reason(&summary).is_none());
                assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
            }
        }
    }

    /// The storeless API has always used the original display. Compare
    /// every substitution and diagnostic, including pages without a header.
    fn assert_historical_arm_display(set: &AnnotationSet, lines: &[SourceLine]) {
        let artifact = "b".repeat(64);
        let pinned = PinnedTypes::select(set, 0x1000, &artifact, || {
            panic!("an undeclared signature tried to open the manifest")
        })
        .unwrap();
        assert!(!pinned.native_arm_names);
        for (page, whole) in [(&lines[1..], false), (&lines[..1], false), (lines, true)] {
            let expected = apply(set, &"a".repeat(64), 0x1000, &artifact, page, whole).unwrap();
            let actual = pinned.apply(page, whole).unwrap();
            assert_eq!(actual.edits, expected.edits);
            assert_eq!(actual.summary, expected.summary);
        }
    }

    #[test]
    fn aapcs32_debug_prototypes_keep_their_historical_text_and_diagnostics() {
        for matched in [false, true] {
            for packed in [false, true] {
                for prototype in [
                    "uint32_t f(float n, uint32_t m)",
                    "uint32_t f(uint32_t *p)",
                    "uint32_t f(uint32_t v1)",
                ] {
                    for register in ["arm_r0", "r0"] {
                        let set = arm_debug_signature(prototype, matched, packed);
                        let [header, body] = arm_word(register);
                        let mut call =
                            tokened("    return sub_1000(7);", &[(11, 8, TokenKind::Function)]);
                        call.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
                        let lines = [header, body, call];
                        assert_historical_arm_display(&set, &lines);
                        let (whole, summary) = shown_lines(&set, &lines, true);
                        assert_eq!(
                            summary["signature"]["source"],
                            if matched {
                                store::DEBUG_INFO
                            } else {
                                store::UNVERIFIED
                            }
                        );
                        assert_eq!(whole[2], "    return f(7);");
                        assert_eq!(shown_lines(&set, &lines[2..], false).0, whole[2..]);
                    }
                }
            }
        }
    }

    #[test]
    fn aapcs32_other_signature_sources_do_not_opt_in_by_abi() {
        for source in [
            Some(store::IMPORTED),
            Some(store::DEBUG_INFO),
            Some("unknown"),
            None,
        ] {
            for packed in [false, true] {
                let mut set = arm_debug_signature("uint32_t f(uint32_t size)", true, false);
                let mut value = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
                value["abi"] = json!(Abi::AAPCS32.name);
                value["params"][0]["location"] = json!({"register": "r1"});
                if source == Some(store::DEBUG_INFO) {
                    value["forced"] = json!(true);
                } else {
                    value.as_object_mut().unwrap().remove("debug_file");
                }
                match source {
                    Some(source) => value["source"] = json!(source),
                    None => {
                        value.as_object_mut().unwrap().remove("source");
                    }
                }
                set.insert_for_tests(
                    store::SIGNATURE,
                    "0x1000",
                    entry(if packed { store::pack(value) } else { value }),
                );
                assert_historical_arm_display(&set, &arm_word("arm_r0"));
            }
        }
    }

    #[test]
    fn aapcs32_a_declared_float_does_not_shift_the_next_word() {
        let set = target_signature("elf", "arm", "uint32_t f(float n, uint32_t m)");
        for register in ["arm_r0", "r0"] {
            let lines = arm_word(register);
            let (whole, summary) = shown_lines(&set, &lines, true);
            assert_eq!(whole[0], lines[0].text);
            assert_eq!(whole[1], lines[1].text);
            assert!(partial_reason(&summary).unwrap().contains("AAPCS32"));
            assert_eq!(shown_lines(&set, &lines[1..], false).0, whole[1..]);
        }
    }

    #[test]
    fn aapcs32_withheld_prototypes_keep_independent_debug_names() {
        for matched in [false, true] {
            let name = if matched { "f" } else { "sub_1000" };
            for packed in [false, true] {
                // The original display withholds a prototype when the
                // layout of a field read through its register is unknown.
                let set = arm_debug_signature("uint32_t f(uint32_t *p)", matched, packed);
                let [header, _] = arm_word("r0");
                let body = tokened(
                    "    return r0->field_0;",
                    &[
                        (11, 2, TokenKind::Param),
                        (13, 2, TokenKind::Operator),
                        (15, 7, TokenKind::Field),
                    ],
                );
                let mut call = tokened("    return sub_1000(7);", &[(11, 8, TokenKind::Function)]);
                call.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
                let lines = [header, body, call];
                let (whole, summary) = shown_lines(&set, &lines, true);
                assert_eq!(whole[0], format!("uint32_t {name}(uint32_t r0) {{"));
                assert_eq!(whole[1], lines[1].text);
                assert_eq!(whole[2], format!("    return {name}(7);"));
                assert_eq!(summary["partial"], true);
                assert!(
                    summary["signature"]["withheld"]
                        .as_str()
                        .unwrap()
                        .contains("field_0")
                );
                assert_historical_arm_display(&set, &lines);
                for size in 1..=2 {
                    for last_first in [false, true] {
                        let set = arm_debug_signature("uint32_t f(uint32_t *p)", matched, packed);
                        assert_eq!(paged_lines(&set, &lines, size, last_first).0, whole);
                    }
                }
            }
        }
    }

    fn entry_word_header() -> SourceLine {
        let mut header = tokened(
            "uint64_t probe(uint32_t stack_4) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 5, TokenKind::Function),
                (15, 8, TokenKind::Type),
                (24, 7, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        header.tokens[2].basis = Basis::Assumed;
        header.tokens[3].basis = Basis::Assumed;
        header
    }

    #[test]
    fn i386_entry_words_withhold_prototypes_even_after_a_body_only_page() {
        let mut body = tokened(
            "    return stack_4 + 4;",
            &[
                (11, 7, TokenKind::Param),
                (19, 1, TokenKind::Operator),
                (21, 1, TokenKind::Literal),
            ],
        );
        body.tokens[0].basis = Basis::Assumed;
        body.tokens[0].origin = 1;
        let lines = [entry_word_header(), body];
        for prototype in [
            "uint32_t *saved(uint32_t *p)",
            "uint32_t saved(uint32_t n)",
            "uint32_t saved(uint32_t n, uint32_t m)",
        ] {
            let set = i386_signature("elf", prototype);
            let (shown, before) = shown_lines(&set, &lines[1..], false);
            assert_eq!(shown[0], lines[1].text);
            assert!(before["signature"]["withheld"].is_null());
            for (page, whole) in [(&lines[..1], false), (&lines[..], true)] {
                let (shown, summary) = shown_lines(&set, page, whole);
                assert_eq!(shown[0], lines[0].text);
                assert_eq!(summary["substitution_count"], 0);
                assert_eq!(summary["signature"]["header_rewritten"], false);
                assert!(summary["signature"]["withheld"].is_string());
                assert_eq!(summary["partial"], true);
                assert!(
                    partial_reason(&summary)
                        .unwrap()
                        .contains("entry stack words")
                );
                if whole {
                    assert_eq!(shown[1], lines[1].text);
                    assert!(summary["pointer_steps"].is_null());
                }
            }
            let (_, after) = shown_lines(&set, &lines[1..], false);
            assert_eq!(before, after);
        }
    }

    #[test]
    fn only_the_i386_elf_entry_word_tokens_block_a_matching_prototype() {
        let mut plain = entry_word_header();
        plain.tokens.remove(2);
        let mut derived = entry_word_header();
        derived.tokens[2].basis = Basis::Derived;
        for (format, header) in [
            ("elf", plain),
            ("elf", derived),
            ("pe", entry_word_header()),
        ] {
            let set = i386_signature(format, "uint32_t saved(uint32_t n)");
            let (shown, summary) = shown_lines(&set, &[header], true);
            assert_eq!(shown[0], "uint32_t saved(uint32_t n) {");
            assert!(summary["signature"]["withheld"].is_null());
            assert!(partial_reason(&summary).is_none());
        }
    }

    /// The address of a result in X8 is the first parameter the code of an
    /// AArch64 function shows, and its declaration does not name it. If the
    /// declared result is no struct the inferred header stays, whether the
    /// declaration has one parameter fewer or, by accident, as many: no name
    /// stands one register off.
    #[test]
    fn a_header_that_begins_with_a_result_address_stays_as_it_is() {
        let text = "void make(uint64_t x8, uint64_t x0) {";
        let mut header = tokened(
            text,
            &[
                (0, 4, TokenKind::Type),
                (5, 4, TokenKind::Function),
                (19, 2, TokenKind::Param),
                (32, 2, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        for prototype in [
            "long make(unsigned long count)",
            "long make(unsigned long count, unsigned long more)",
        ] {
            let set = elf_signature_set(Abi::AAPCS64, "aarch64", "", prototype);
            let (shown, _) = shown_lines(&set, std::slice::from_ref(&header), true);
            assert!(
                shown[0].starts_with("void make(uint64_t x8, uint64_t "),
                "{}",
                shown[0]
            );
            assert!(!shown[0].contains("more"), "{}", shown[0]);
        }
    }

    /// A typed `uint32_t *out` stepped by four bytes prints `out + 1`,
    /// because C scales the step.
    #[test]
    fn a_typed_pointer_step_is_printed_in_elements() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[0], "uint32_t *next(const char *s, uint32_t *out) {");
        assert_eq!(shown[1], "    return out + 1;");
        assert_eq!(summary["pointer_steps"]["scaled"], 1);
        assert!(summary["pointer_steps"]["unresolved"].is_null());
    }

    /// A step that is no whole element is taken through `(char*)`.
    #[test]
    fn a_step_no_element_reaches_is_taken_through_char_pointer() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + 5;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + 5;");
    }

    /// A step of a pointer to a struct with no definition (a stripped PDB
    /// names the class but not its layout) cannot be printed in elements:
    /// it is one of bytes, as in the text.
    #[test]
    fn a_step_of_an_undefined_pointee_is_one_of_bytes() {
        let set = signature_set("", "long add(const char *s, struct opaque *self)");
        let body = tokened(
            "    return rsi + 0x198;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 5, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)self + 0x198;");
        assert_eq!(unresolved_step_reason(&summary), None);
    }

    /// A prototype parameter without a name (a decorated C++ name states
    /// none) is printed as the body refers to it.
    #[test]
    fn an_unnamed_prototype_parameter_keeps_its_register_name() {
        let set = signature_set("", "long add(const char *, int)");
        let body = tokened(
            "    return rsi;",
            &[(4, 6, TokenKind::Keyword), (11, 3, TokenKind::Param)],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[0], "long add(const char *rdi, int rsi) {");
        assert_eq!(shown[1], "    return rsi;");
    }

    /// `Add` of a wrapped negative constant is a negative step, and
    /// `Subtract` of one is a positive step.
    #[test]
    fn wrapped_negative_constants_scale_with_their_sign() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let add = tokened(
            "    return rsi + 0xfffffffffffffffc;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 18, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), add], true);
        assert_eq!(shown[1], "    return out - 1;");

        let subtract = tokened(
            "    return rsi - 0xfffffffffffffffc;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 18, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), subtract], true);
        assert_eq!(shown[1], "    return out + 1;");
    }

    /// A pointer declarator's element is its pointee: `char **v1` points to
    /// a `char *`, so its element size is a pointer's, not a `char`'s.
    #[test]
    fn a_multi_level_pointer_declaration_has_a_pointer_element() {
        let header = tokened(
            "char **v1;",
            &[(0, 7, TokenKind::Type), (7, 2, TokenKind::Local)],
        );
        let widths = pointer_declarations(std::iter::once(&header), &Abi::SYSV_X86_64, &c::NoTypes);
        assert_eq!(widths.get("v1"), Some(&8), "{widths:?}");
    }

    /// A pointer to a struct or union (or a typedef of one) takes its
    /// element size from the declared layout.
    #[test]
    fn a_struct_pointer_step_uses_the_declared_layout() {
        let set = signature_set(
            "struct pair { unsigned a; unsigned b; };",
            "struct pair *next(const char *s, struct pair *out)",
        );
        let body = tokened(
            "    return rsi + 8;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return out + 1;");

        let set = signature_set(
            "union pair { unsigned a; unsigned long long b; }; typedef union pair pair_t;",
            "pair_t *next(const char *s, pair_t *out)",
        );
        let body = tokened(
            "    return rsi + 8;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return out + 1;");
    }

    /// A dynamic step cannot be printed in elements: it is printed through
    /// `(char*)`, with a pointer-typed step as an address, so C adds the
    /// bytes the IR adds.
    #[test]
    fn a_dynamic_step_prints_through_a_char_pointer() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + (uintptr_t)s;");
        assert_eq!(summary["pointer_steps"]["scaled"], 1, "{summary}");
        assert!(
            summary["pointer_steps"]["unresolved"].is_null(),
            "{summary}"
        );
    }

    /// Whether the summary lists a step of `variable` as unresolved.
    fn step_unresolved(summary: &Value, variable: &str) -> bool {
        summary["pointer_steps"]["unresolved"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["variable"] == variable))
    }

    /// `p + 4 + i` is not a step of 4 alone: scaling the constant to
    /// `p + 1 + i` would make C scale `i` by the element size too.
    #[test]
    fn a_constant_followed_by_more_arithmetic_is_not_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return rsi + 4 + rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
                (19, 1, TokenKind::Operator),
                (21, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + 4 + n;");
        assert!(!step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// `p + 8 * i` is a step of `8 * i`: the literal is a factor, not the
    /// step, and must not be divided by the element size.
    #[test]
    fn a_constant_factor_of_a_step_is_not_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return rsi + 8 * rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
                (19, 1, TokenKind::Operator),
                (21, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + 8 * n;");
        assert!(!step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// A step inside a cast-dereference, `*(uint32_t*)(rsi + rdi * 4)`, is
    /// pointer arithmetic on the parameter too: `out + n * 4` would count in
    /// elements.
    #[test]
    fn a_step_inside_a_cast_dereference_is_one_of_bytes() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return *(uint32_t*)(rsi + rdi * 4);",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 12, TokenKind::Operator),
                (24, 3, TokenKind::Param),
                (28, 1, TokenKind::Operator),
                (30, 3, TokenKind::Param),
                (34, 1, TokenKind::Operator),
                (36, 1, TokenKind::Literal),
            ],
        );
        // The printer leaves an empty token where C converts by itself.
        let mut cited = body.clone();
        cited.tokens.push(token(24, 0, TokenKind::Type, None));
        cited.tokens.sort_by_key(|token| (token.start, token.len));
        for body in [body, cited] {
            let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
            assert_eq!(shown[1], "    return *(uint32_t*)((char*)out + n * 4);");
            assert_eq!(unresolved_step_reason(&summary), None);
        }
    }

    /// A constant step that a comparison or a closing bracket ends is still
    /// the whole step and prints in elements.
    #[test]
    fn a_constant_step_ended_by_a_comparison_is_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return (rsi + 8 < rdi);",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Punct),
                (12, 3, TokenKind::Param),
                (16, 1, TokenKind::Operator),
                (18, 1, TokenKind::Literal),
                (20, 1, TokenKind::Operator),
                (22, 3, TokenKind::Param),
                (25, 1, TokenKind::Punct),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert!(shown[1].contains("(out + 2 < "), "{}", shown[1]);
        assert!(!step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// The variables whose step the answer names, for one line of a function
    /// whose prototype is `uint32_t *next(const char *s, uint32_t *out)`: `s`
    /// is in rdi and `out` in rsi.
    fn steps_named(body: &str) -> Vec<String> {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        steps_named_in(
            &set,
            &["uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {", body, "}"],
        )
    }

    fn steps_named_in(set: &AnnotationSet, texts: &[&str]) -> Vec<String> {
        let (_, summary) = shown_lines(set, &lexed_lines(texts), true);
        let rows = summary["pointer_steps"]["unresolved"].as_array();
        assert_eq!(rows.is_some(), unresolved_step_reason(&summary).is_some());
        let name = |row: &Value| row["variable"].as_str().unwrap().to_owned();
        rows.into_iter().flatten().map(name).collect()
    }

    /// `line`, the last one of `texts` but for the brace, as it is shown. The
    /// answer has nothing to say about it.
    fn stepped_in(set: &AnnotationSet, texts: &[&str]) -> String {
        let (shown, summary) = shown_lines(set, &lexed_lines(texts), true);
        assert_eq!(partial_reason(&summary), None, "{texts:?}: {summary}");
        assert!(
            summary["pointer_steps"]["unresolved"].is_null(),
            "{summary}"
        );
        shown[shown.len() - 2].trim().to_owned()
    }

    /// Each line of [`steps_named`]'s function, and how it is shown.
    fn assert_steps(lines: &[(&str, &str)]) {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let header = "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {";
        for (stored, wanted) in lines {
            let stored = format!("    {stored}");
            assert_eq!(&stepped_in(&set, &[header, &stored, "}"]), wanted);
        }
    }

    #[test]
    fn a_step_by_a_shifted_index_is_one_of_bytes() {
        assert_steps(&[
            ("return rsi + (v1 << 2);", "return (char*)out + (v1 << 2);"),
            ("return rsi - (v1 << 2);", "return (char*)out - (v1 << 2);"),
            (
                "return *(uint32_t*)(rsi + (v1 << 2));",
                "return *(uint32_t*)((char*)out + (v1 << 2));",
            ),
        ]);
    }

    #[test]
    fn a_step_by_a_product_in_parentheses_is_one_of_bytes() {
        assert_steps(&[
            ("return rsi + (v1 * 4);", "return (char*)out + (v1 * 4);"),
            ("return rsi - (v1 * 4);", "return (char*)out - (v1 * 4);"),
        ]);
    }

    #[test]
    fn a_step_by_a_cast_value_is_one_of_bytes() {
        assert_steps(&[
            (
                "return rsi + (uint64_t)v1 * 4;",
                "return (char*)out + (uint64_t)v1 * 4;",
            ),
            (
                "return rsi - (uint64_t)v1;",
                "return (char*)out - (uint64_t)v1;",
            ),
        ]);
    }

    #[test]
    fn a_step_by_the_result_of_a_call_is_one_of_bytes() {
        assert_steps(&[
            (
                "return rsi + sub_2000(v1);",
                "return (char*)out + sub_2000(v1);",
            ),
            (
                "return rsi - (sub_2000(v1) << 2);",
                "return (char*)out - (sub_2000(v1) << 2);",
            ),
        ]);
    }

    #[test]
    fn a_step_in_nested_parentheses_is_one_of_bytes() {
        assert_steps(&[
            (
                "return rsi + (((v1 ^ 8) - 8) << 2) + 4;",
                "return (char*)out + (((v1 ^ 8) - 8) << 2) + 4;",
            ),
            (
                "return rsi - ((v1 + 1) * 4);",
                "return (char*)out - ((v1 + 1) * 4);",
            ),
        ]);
    }

    #[test]
    fn a_step_behind_a_comparison_has_the_bytes_of_the_text() {
        assert_steps(&[
            (
                "if (v1 == rsi + 8) return 0;",
                "if (v1 == out + 2) return 0;",
            ),
            (
                "if (v1 == rsi + 6) return 0;",
                "if (v1 == (char*)out + 6) return 0;",
            ),
            (
                "if (v1 < rsi - (v2 << 2)) return 0;",
                "if (v1 < (char*)out - (v2 << 2)) return 0;",
            ),
        ]);
    }

    #[test]
    fn a_step_in_place_has_the_bytes_of_the_text() {
        assert_steps(&[
            ("rsi += 4;", "out += 1;"),
            ("if (v1 == 0) rsi -= 0x40;", "if (v1 == 0) out -= 0x10;"),
            ("rsi += 6;", "*(uint64_t *)&out += 6;"),
            ("rsi += v1;", "*(uint64_t *)&out += v1;"),
            ("rsi++;", "(*(uint64_t *)&out)++;"),
        ]);
    }

    #[test]
    fn a_step_in_front_of_the_pointer_is_a_sum() {
        assert_steps(&[(
            "return (v1 << 2) + rsi;",
            "return (v1 << 2) + (uint64_t)out;",
        )]);
    }

    /// C counts single bytes itself.
    #[test]
    fn a_step_of_a_pointer_to_bytes_needs_no_cast() {
        assert_steps(&[
            ("return rdi + (v1 << 2);", "return s + (v1 << 2);"),
            (
                "return *(uint32_t*)(rdi + v1 * 4);",
                "return *(uint32_t*)(s + v1 * 4);",
            ),
            ("rdi += v1;", "s += v1;"),
        ]);
    }

    /// A pointer kept in the frame, as code without optimization has them.
    #[test]
    fn a_step_of_a_pointer_in_the_frame_has_the_bytes_of_the_text() {
        let mut set = signature_set("", "int f(int n)");
        let resolver = store::SetResolver::new(&set);
        let of = |ty: &str| {
            let ty = c::parse_type(ty, &Abi::SYSV_X86_64, &resolver).unwrap();
            json!({"source": "debug_info", "name": "at", "type": store::ty_to_json(&ty)})
        };
        let (words, bytes) = (of("uint32_t *"), of("char *"));
        let slot = "    uint64_t local_20;";
        let shown = |set: &AnnotationSet, body: &str| {
            let header = "uint64_t sub_1000(uint32_t rdi) {";
            let text = stepped_in(set, &[header, &format!("    {body}"), "}"]);
            // The slot is declared in front of the first line.
            let (declaration, text) = text.split_once("; ").unwrap();
            assert!(declaration.ends_with(" *at"), "{declaration}");
            text.to_owned()
        };
        let declared = |set: &AnnotationSet, body: &str| {
            let header = "uint64_t sub_1000(uint32_t rdi) {";
            stepped_in(set, &[header, slot, &format!("    {body}"), "}"])
        };
        let steps = [
            (
                "return *(uint64_t*)(rsp - 0x20) + (v1 << 2);",
                "return (char*)at + (v1 << 2);",
                "return at + (v1 << 2);",
            ),
            (
                "return *(uint64_t*)(rsp - 0x20) - 8;",
                "return at - 2;",
                "return at - 8;",
            ),
            (
                "return *(uint32_t*)(*(uint64_t*)(rsp - 0x20) + (v1 << 2));",
                "return *(uint32_t*)((char*)at + (v1 << 2));",
                "return *(uint32_t*)(at + (v1 << 2));",
            ),
        ];
        set.insert_for_tests(store::VARIABLE, "0x1000/rsp-0x20", entry(words.clone()));
        for (stored, words, _) in steps {
            assert_eq!(shown(&set, stored), words);
        }
        // The text declares this one, `uint64_t at;`: C adds the bytes.
        for (stored, wanted) in [
            ("return local_20 + (v1 << 2);", "return at + (v1 << 2);"),
            ("return local_20 - 8;", "return at - 8;"),
            ("return *(uint64_t*)(rsp - 0x20) - 8;", "return at - 8;"),
        ] {
            assert_eq!(declared(&set, stored), wanted);
        }
        // The header declares another `at`: the slot has a name of its own.
        let mut both = signature_set("", "int f(uint32_t *at)");
        both.insert_for_tests(store::VARIABLE, "0x1000/rsp-0x20", entry(words));
        let header = "uint64_t sub_1000(uint64_t rdi) {";
        let own = "    return local_20 + (v1 << 2);";
        assert_eq!(
            stepped_in(&both, &[header, slot, own, "}"]),
            "return at_2 + (v1 << 2);"
        );
        assert_eq!(
            stepped_in(&both, &[header, slot, "    return rdi + local_20;", "}"]),
            "return (char*)at + at_2;"
        );
        set.insert_for_tests(store::VARIABLE, "0x1000/rsp-0x20", entry(bytes));
        for (stored, _, bytes) in steps {
            assert_eq!(shown(&set, stored), bytes);
        }
    }

    /// Where somebody declares the prototype of 32-bit ARM code, the header
    /// keeps the types of the text: a step counts what it says there.
    #[test]
    fn a_step_of_a_named_arm_parameter_is_right() {
        let set = target_signature("elf", "arm", "uint32_t f(uint32_t *p)");
        for (header, shown_header) in [
            (
                "uint32_t sub_1000(uint32_t arm_r0) {",
                "uint32_t f(uint32_t p) {",
            ),
            (
                "uint32_t sub_1000(uint32_t *arm_r0) {",
                "uint32_t f(uint32_t *p) {",
            ),
        ] {
            for (body, shown_body) in [
                (
                    "    return arm_r0 + (v1 << 2);",
                    "    return p + (v1 << 2);",
                ),
                ("    return arm_r0 - 4;", "    return p - 4;"),
            ] {
                let texts = [header, body, "}"];
                assert!(steps_named_in(&set, &texts).is_empty(), "{texts:?}");
                let (shown, _) = shown_lines(&set, &lexed_lines(&texts), true);
                assert_eq!(shown[..2], [shown_header, shown_body]);
            }
        }
        // `int32_t n` is not in the header either.
        let set = target_signature("elf", "arm", "uint32_t f(int32_t n)");
        let texts = [
            "uint32_t sub_1000(uint32_t arm_r0) {",
            "    return arm_r0 >> 4;",
            "}",
        ];
        let (shown, _) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(
            shown[..2],
            ["uint32_t f(uint32_t n) {", "    return n >> 4;"]
        );
    }

    /// A step of a member: whole elements, the member that starts there, or
    /// bytes. As `L->top.p - 0x10` and `L->l_G + 0x38` in Lua.
    #[test]
    fn a_step_of_a_member_is_one_of_elements_a_member_or_bytes() {
        let types = "struct Value { uint64_t v; uint64_t tt; }; \
             struct Global { uint64_t a[7]; uint64_t gc; struct Value nil; }; \
             struct State { struct Value *top; struct Global *l_G; char *name; };";
        let set = signature_set(types, "uint64_t f(struct State *L)");
        let header = "uint64_t sub_1000(uint64_t rdi) {";
        for (stored, wanted) in [
            ("return *(uint64_t*)rdi - 0x10;", "return L->top - 1;"),
            ("return *(uint64_t*)rdi + 0x30;", "return L->top + 3;"),
            ("return *(uint64_t*)rdi + 8;", "return &L->top->tt;"),
            ("return *(uint64_t*)rdi - 8;", "return (char*)L->top - 8;"),
            (
                "return *(uint64_t*)(rdi + 8) + 0x38;",
                "return &L->l_G->gc;",
            ),
            (
                "return *(uint64_t*)(rdi + 8) + 0x40;",
                "return &L->l_G->nil;",
            ),
            (
                "return *(uint64_t*)(rdi + 8) + 0x3c;",
                "return (char*)L->l_G + 0x3c;",
            ),
            (
                "return *(uint64_t*)rdi + (v1 << 4);",
                "return (char*)L->top + (v1 << 4);",
            ),
            (
                "return *(uint32_t*)(*(uint64_t*)rdi + (v1 << 4));",
                "return *(uint32_t*)((char*)L->top + (v1 << 4));",
            ),
            (
                "if (v1 < *(uint64_t*)rdi - 0x10) return 0;",
                "if (v1 < L->top - 1) return 0;",
            ),
            ("*(uint64_t*)rdi += 0x20;", "L->top += 2;"),
            ("*(uint64_t*)rdi += 8;", "*(uint64_t *)&L->top += 8;"),
            (
                "return (*(uint64_t*)rdi - 0x10) & 0xff0;",
                "return ((uint64_t)L->top - 0x10) & 0xff0;",
            ),
            (
                "return *(uint64_t*)(rdi + 0x10) + v1;",
                "return L->name + v1;",
            ),
            // An argument nothing proves has its mark before the member.
            (
                "sub_2000(/*?*/ *(uint64_t*)(rdi + 0x10)) /* arguments inferred */;",
                "sub_2000(/*?*/ L->name) /* arguments inferred */;",
            ),
        ] {
            let stored = format!("    {stored}");
            assert_eq!(stepped_in(&set, &[header, &stored, "}"]), wanted);
        }
    }

    /// Steps C counts as the code does: of a pointer to bytes or to `void`,
    /// of a pointer the stored text declares, whose steps it prints in
    /// elements, and of a value cast to an integer or to a pointer to bytes.
    #[test]
    fn a_step_that_is_right_in_c_is_not_named() {
        for body in [
            "    return rdi + (v1 << 2);",
            "    rdi += 4;",
            "    return (uint64_t)rsi + (v1 << 2);",
            "    return (uint8_t *)rsi + (v1 << 2);",
            "    return *(uint32_t*)rsi + (v1 << 2);",
            "    return *(uint32_t*)(rsi + 8) + (v1 << 2);",
            "    *(uint32_t*)rsi += 4;",
        ] {
            assert!(steps_named(body).is_empty(), "{body}");
        }
        let set = signature_set("", "uint32_t *next(void *s, uint32_t *out)");
        let bytes = "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {";
        let body = "    return rdi + (v1 << 2);";
        assert!(steps_named_in(&set, &[bytes, body, "}"]).is_empty());
        let elements = "uint64_t sub_1000(uint64_t rdi, uint32_t *rsi) {";
        let body = "    return rsi + (v1 & 7);";
        assert!(steps_named_in(&set, &[elements, body, "}"]).is_empty());
        // The step counts elements of the stored type, and the text says so.
        let other = "uint64_t sub_1000(uint64_t rdi, uint64_t *rsi) {";
        let texts = [other, body, "}"];
        assert!(steps_named_in(&set, &texts).is_empty());
        let (shown, _) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(shown[1], "    return (uint64_t *)out + (v1 & 7);");
        let body = "    return rsi + 1;";
        let (shown, _) = shown_lines(&set, &lexed_lines(&[other, body, "}"]), true);
        assert_eq!(shown[1], "    return (uint64_t *)out + 1;");
    }

    /// A step on the loaded value (`*p + 4`) is not pointer arithmetic and
    /// is left alone without a partial report.
    #[test]
    fn an_addition_on_a_dereferenced_value_is_not_a_pointer_step() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return *rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Operator),
                (12, 3, TokenKind::Param),
                (16, 1, TokenKind::Operator),
                (18, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(
            &set,
            &[
                lexed("uint64_t sub_1000(uint64_t rdi, uint32_t *rsi) {"),
                body,
            ],
            true,
        );
        assert_eq!(shown[1], "    return *out + 4;");
        assert!(summary["pointer_steps"].is_null(), "{summary}");
    }

    /// An applied variable whose declaration the types layer does not
    /// rewrite keeps its byte steps: printing `rsi + 1` under the stored
    /// integer declaration would mean one byte, not four.
    #[test]
    fn a_step_without_a_shown_declaration_is_left_and_reported() {
        let set = pointer_set("", "rsi", "uint32_t *");
        let mut header = tokened(
            "uint64_t sub_1000(uint64_t rsi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        let body = tokened(
            "    return rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[header, body], true);
        assert_eq!(shown[1], "    return rsi + 4;");
        assert_eq!(summary["pointer_steps"]["status"], "partial");
        let rows = summary["pointer_steps"]["unresolved"].as_array().unwrap();
        assert!(
            rows.iter().any(|row| row["variable"] == "rsi"
                && row["reason"].as_str().is_some_and(
                    |reason| reason.contains("does not show the applied pointer type")
                )),
            "{summary}"
        );
    }
    /// An applied struct pointer whose stored declaration is not a pointer
    /// has no plan: the cast-dereference keeps its text rather than naming a
    /// member through a type the header does not declare.
    #[test]
    fn a_refused_plan_keeps_the_cast_dereference_as_printed() {
        let set = pointer_set(
            "struct account { unsigned char pad[4]; unsigned balance; };",
            "rdi",
            "struct account *",
        );
        let body = tokened(
            "    return *(uint32_t*)(rdi + 4);",
            &[(4, 6, TokenKind::Keyword), (11, 2, TokenKind::Operator)],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return *(uint32_t*)(rdi + 4);");
        assert!(summary["variables_used"].is_null(), "{summary}");
        let rows = summary["variables_unresolved"].as_array().unwrap();
        assert!(rows.iter().any(|row| row["variable"] == "rdi"), "{summary}");
    }
    /// A prototype whose pointee has no member at the byte offset the body
    /// already names is stored but not shown: the header and the field
    /// access stay as the text printed them, and the answer says the
    /// prototype was withheld.
    #[test]
    fn a_prototype_whose_layout_contradicts_the_body_is_withheld() {
        let set = signature_set(
            "struct other { unsigned short pad[2]; unsigned long long field_4; };",
            "struct other *f(struct other *rdi)",
        );
        let defined = tokened("struct s_1000_1 {", &[]);
        let field = tokened("    uint64_t field_4;", &[]);
        let close = tokened("};", &[]);
        let body = tokened(
            "    return rdi->field_4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (14, 2, TokenKind::Operator),
                (16, 7, TokenKind::Field),
            ],
        );
        let mut header = tokened(
            "uint64_t sub_1000(uint64_t rdi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        let (shown, summary) = shown_lines(&set, &[defined, field, close, header, body], true);
        assert_eq!(shown[3], "uint64_t sub_1000(uint64_t rdi) {");
        assert_eq!(shown[4], "    return rdi->field_4;");
        assert!(summary["signature"]["withheld"].is_string(), "{summary}");
        assert_eq!(summary["partial"], true, "{summary}");
    }

    /// One class as a debug file describes it: its first eight bytes are
    /// not (the table of virtual functions, in imports before 0.2.5).
    fn shape_set(row: Value) -> AnnotationSet {
        let mut set = elf_set(row);
        let (abi, _) = store::abi_for("elf", "x86_64").unwrap();
        let text = "struct Shape { void *table; long long side; };";
        let parsed = c::parse(text, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut class = parsed.types[0].clone();
        class.fields.remove(0);
        let value = store::def_to_json(&class, store::DEBUG_INFO, &abi, &c::NoTypes, None);
        set.insert_for_tests(store::STRUCT, "Shape", entry(value));
        set
    }

    fn reads_fields() -> Vec<SourceLine> {
        lexed_lines(&[
            "struct s_1000_1 {",
            "    uint64_t field_0;",
            "    uint64_t field_8;",
            "};",
            "uint64_t sub_1000(struct s_1000_1 *rdi, uint64_t rsi) {",
            "    sub_2000(rdi->field_0);",
            "    return rdi->field_8 * rsi;",
            "}",
        ])
    }

    /// `void *` and a type without a definition do not contradict any read.
    #[test]
    fn a_pointer_to_nothing_known_keeps_its_name_and_the_texts_type() {
        for (declared, ty) in [
            ("struct unused { int a; };", "void *"),
            ("typedef void handle;", "handle *"),
            ("struct hidden;", "struct hidden *"),
        ] {
            let set = signature_set(declared, &format!("long long f({ty}data, long long n)"));
            let (shown, summary) = shown_lines(&set, &reads_fields(), true);
            assert_eq!(
                shown[4..7],
                [
                    "long long f(struct s_1000_1 *data, long long n) {",
                    "    sub_2000(data->field_0);",
                    "    return data->field_8 * (uint64_t)n;",
                ],
                "{ty}"
            );
            let signature = &summary["signature"];
            assert!(signature["withheld"].is_null(), "{summary}");
            let declared = signature["decl"].as_str().unwrap();
            assert!(declared.contains(&format!("{ty}data")), "{declared}");
            let partial = signature["header_partial"].as_str().unwrap();
            assert!(partial.starts_with("data is shown with"), "{partial}");
            assert_eq!(summary["partial"], true, "{summary}");
        }
    }

    /// The text gives the parameter a type that does not all stand before
    /// its name. The header stays the declared one, and the reply says why.
    #[test]
    fn a_type_of_the_text_that_does_not_read_keeps_the_declared_header() {
        let types = "struct unused { int a; };";
        let set = signature_set(types, "long long f(void *data, long long n)");
        for parameter in [
            "uint32_t rdi[4]",
            "uint32_t (*rdi)[4]",
            "void (*rdi)(uint64_t)",
        ] {
            let mut lines = reads_fields();
            let header = format!("uint64_t sub_1000({parameter}, uint64_t rsi) {{");
            lines[4] = lexed_lines(&[header.as_str()]).remove(0);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(
                shown[4..7],
                [
                    "long long f(void *data, long long n) {",
                    "    sub_2000(data->field_0);",
                    "    return data->field_8 * (uint64_t)n;",
                ],
                "{parameter}"
            );
            let signature = &summary["signature"];
            assert!(signature["withheld"].is_null(), "{summary}");
            let partial = signature["header_partial"].as_str().unwrap();
            assert!(
                partial.starts_with("the type the code gives data could not be read"),
                "{partial}"
            );
            assert_eq!(summary["partial"], true, "{summary}");
        }
    }

    /// A class whose first bytes the debug file does not describe: `this`
    /// keeps its name where the debug file states its register, and the read
    /// of these bytes has the type of the code.
    #[test]
    fn a_read_the_declared_class_does_not_have_leaves_the_names() {
        let at = |register: &str| json!({"entry_register": register});
        let params = [("this", at("rdi")), ("n", at("rsi"))];
        let mut row = pdb_row("Shape::area", "_ZN5Shape4areaEx", INT64, &params);
        row["params"][0]["type"] = json!({"ptr": "struct Shape", "size": 8});
        let (shown, summary) = shown_lines(&shape_set(row.clone()), &reads_fields(), true);
        assert_eq!(
            shown[4..7],
            [
                "long long Shape::area(struct Shape *this, long long n) {",
                "    sub_2000(((struct s_1000_1 *)this)->field_0);",
                "    return (uint64_t)this->side * (uint64_t)n;",
            ]
        );
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        let note = summary["signature"]["application"].as_str().unwrap();
        assert!(note.contains("field_0 at byte 0x0 through rdi"), "{note}");
        assert_eq!(partial_reason(&summary), None, "{summary}");

        // The type is shown where every read fits it.
        let fits = lexed_lines(&[
            "struct s_1000_1 {",
            "    uint64_t field_8;",
            "};",
            "uint64_t sub_1000(struct s_1000_1 *rdi, uint64_t rsi) {",
            "    return rdi->field_8 * rsi;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&shape_set(row), &fits, true);
        assert_eq!(shown[4], "    return (uint64_t)this->side * (uint64_t)n;");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// `void *` says nothing that the text could contradict. Where the debug
    /// file states the register, the type of the code adds to the declared
    /// one: a note, and no reason for `partial`. A structure with a layout
    /// that does not have the read is contradicted, and one whose definition
    /// is missing may be.
    #[test]
    fn a_type_that_adds_to_void_is_a_note() {
        let at = |register: &str| json!({"entry_register": register});
        let shown = |ty: &str, location: Value, lines: &[SourceLine]| {
            let params = [("data", location), ("n", at("rsi"))];
            let mut row = pdb_row("f", "", INT64, &params);
            row["params"][0]["type"] = json!({"ptr": ty, "size": 8});
            let mut set = elf_set(row);
            set_class(&mut set, "struct token { int id; }; struct opaque;", None);
            shown_lines(&set, lines, true)
        };
        for (ty, declared) in [("void", "void *"), ("struct opaque", "struct opaque *")] {
            let (lines, summary) = shown(ty, at("rdi"), &reads_fields());
            assert_eq!(
                lines[4..7],
                [
                    "long long f(struct s_1000_1 *data, long long n) {",
                    "    sub_2000(data->field_0);",
                    "    return data->field_8 * (uint64_t)n;",
                ]
            );
            let signature = &summary["signature"];
            assert!(signature["header_partial"].is_null(), "{summary}");
            assert_eq!(
                signature["application"],
                format!(
                    "inferred: data is declared `{declared}`, which does not say what it points to, and the header shows the type the code gives it"
                )
            );
            assert_eq!(
                signature["decl"],
                format!("long long f({declared}data, long long n)")
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }

        // The register is counted, not stated; the layout has no such field;
        // the definition is not in the set.
        for (ty, location) in [
            ("void", json!(null)),
            ("struct token", at("rdi")),
            ("struct missing", at("rdi")),
        ] {
            let (_, summary) = shown(ty, location, &reads_fields());
            let signature = &summary["signature"];
            let reason = signature["header_partial"].as_str().unwrap();
            assert!(reason.starts_with("data is shown with"), "{ty}: {reason}");
            assert!(signature["application"].is_null(), "{summary}");
            assert_eq!(summary["partial"], true);
        }

        // The type of the code cannot be read from its header.
        let mut lines = reads_fields();
        let header = "uint64_t sub_1000(uint32_t rdi[4], uint64_t rsi) {";
        lines[4] = lexed_lines(&[header]).remove(0);
        let (shown, summary) = shown("void", at("rdi"), &lines);
        assert_eq!(shown[4], "long long f(void *data, long long n) {");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.contains("could not be read"), "{reason}");
        assert!(summary["signature"]["application"].is_null(), "{summary}");
    }

    /// A server reads the signature once and answers from what it kept. Both
    /// answers list the same types, notes and reasons.
    #[test]
    fn the_second_answer_is_the_first() {
        let at = |register: &str| json!({"entry_register": register});
        for (ty, second) in [
            ("struct pair", "rsi"),
            ("struct one", "rsi"),
            ("struct gone", "rsi"),
            ("void", "rsi"),
            // The debug file names a register the text does not have.
            ("struct pair", "rcx"),
        ] {
            let params = [("data", at("rdi")), ("n", at(second))];
            let mut row = pdb_row("f", "", INT64, &params);
            row["params"][0]["type"] = json!({"ptr": ty, "size": 8});
            let mut set = elf_set(row);
            let types =
                "struct pair { long long first; long long second; }; struct one { int a; };";
            set_class(&mut set, types, None);
            let first = shown_lines(&set, &reads_fields(), true);
            assert_eq!(first, shown_lines(&set, &reads_fields(), true), "{ty}");
        }
    }

    /// The PDB of a system file has the name of the class and not what is in
    /// it. A PDB with types that lacks this one may contradict the text.
    #[test]
    fn a_class_known_by_its_name_alone_is_a_note() {
        for public in [true, false] {
            let mut row = pdb_row("bag::get", "?get@bag@@QEAA_JXZ", INT64, &[]);
            row["params"] = json!([{"name": THIS, "type": {"ptr": "struct bag", "size": 8}}]);
            row[THIS] = json!(true);
            if public {
                row["public"] = json!(true);
            }
            let mut lines = reads_fields();
            let body = lexed_lines(&[
                "uint64_t sub_1000(struct s_1000_1 *rcx) {",
                "    return rcx->field_8;",
                "}",
            ]);
            lines.splice(4.., body);
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
            assert!(shown[4].contains("(struct s_1000_1 *this)"), "{shown:?}");
            assert_eq!(shown[5], "    return this->field_8;");
            assert_eq!(summary["partial"].is_null(), public, "{summary}");
            let signature = &summary["signature"];
            assert_eq!(signature["header_partial"].is_null(), public, "{summary}");
            let note = "inferred: this is declared `struct bag *`; the debug information does not describe `struct bag`, so the header shows the type the code gives this, whose fields are named by their offsets";
            assert_eq!(signature["application"] == note, public, "{summary}");
        }
    }

    /// A pointer whose type says nothing about its target is read through a
    /// cast to the type of the code. That is no contradiction, as long as it
    /// is certain which parameter it is and nothing else depends on the type.
    #[test]
    fn reads_through_a_pointer_that_says_nothing_are_a_note() {
        let casts =
            "so each read or write through it has a cast to the pointer type the code gives it";
        let settled = |(shown, summary): (Vec<String>, Value), lines: &[&str], notes: &[&str]| {
            assert_eq!(shown[..lines.len()], *lines, "{summary}");
            let notes: Vec<String> = notes
                .iter()
                .map(|note| format!("inferred: {note}, {casts}"))
                .collect();
            assert_eq!(summary["signature"]["application"], notes.join("; "));
            assert_eq!(partial_reason(&summary), None, "{summary}");
            assert!(summary["fields_unresolved"].is_null(), "{summary}");
        };
        // Two reads, one note.
        for public in [true, false] {
            let mut row = pdb_row("bag::get", "?get@bag@@QEAA_JXZ", INT64, &[]);
            row["params"] = json!([{"name": THIS, "type": {"ptr": "struct bag", "size": 8}}]);
            row[THIS] = json!(true);
            if public {
                row["public"] = json!(true);
            }
            let lines = lexed_lines(&[
                "uint64_t sub_1000(uint64_t *rcx) {",
                "    if (rcx[0x2] != 0) return rcx[0x3];",
                "    return 0;",
                "}",
            ]);
            let answer = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
            let text = [
                "long long __cdecl bag::get(struct bag *this) {",
                "    if (((uint64_t *)this)[0x2] != 0) return ((uint64_t *)this)[0x3];",
            ];
            if public {
                let note = "this is declared `struct bag *`; the debug information does not describe `struct bag`";
                settled(answer, &text, &[note]);
            } else {
                // Only its definition is missing here.
                assert_eq!(answer.0[1], text[1]);
                assert_eq!(answer.1["fields_unresolved"]["count"], 2);
            }
        }
        // The words of 32-bit code leave one way.
        let none = || json!(null);
        let two = [("a", "void *", none()), ("b", "void *", none())];
        let mut row = words_row("compare", "cdecl", &two);
        row["return"] = json!(INT32);
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t *stack_4, uint32_t *stack_8) {",
            "    if (*stack_4 != stack_8[0x2]) return 1;",
            "    return 0;",
            "}",
        ]);
        settled(
            shown_lines(&pdb_set("pe", "i386", row), &lines, true),
            &[
                "int __cdecl compare(void *a, void *b) {",
                "    if (*(uint32_t *)a != ((uint32_t *)b)[0x2]) return 1;",
            ],
            &[
                "a is declared `void *`, which does not say what it points to",
                "b is declared `void *`, which does not say what it points to",
            ],
        );

        let at = |register: &str| json!({"entry_register": register});
        let shown = |location: Value, callee: Option<(&str, Value)>, more: &str| {
            let row = |name: &str, ty: &str, location: Value| {
                let mut row = pdb_row(name, "", INT64, &[("data", location)]);
                row["params"][0]["type"] = json!({"ptr": ty, "size": 8});
                row
            };
            let mut set = elf_set(row("f", "void", location));
            if let Some((ty, location)) = callee {
                let mut callee = row("g", ty, location);
                callee["calling_convention"] = json!(null);
                set.insert_for_tests(store::SIGNATURE, "0x2000", entry(store::pack(callee)));
            }
            let lines = lexed_lines(&[
                "uint64_t sub_1000(uint64_t *rdi) {",
                more,
                "    return rdi[0x1];",
                "}",
            ]);
            shown_lines(&set, &lines, true)
        };
        let handed = "    sub_2000(rdi);";
        let note = "data is declared `void *`, which does not say what it points to";
        for (callee, more, text) in [
            (
                None,
                "    if (rdi == 0) return 0;",
                "    if (data == 0) return 0;",
            ),
            (None, handed, "    sub_2000(data);"),
            (Some(("void", at("rdi"))), handed, "    g(data);"),
        ] {
            let text = [
                "long long f(void *data) {",
                text,
                "    return ((uint64_t *)data)[0x1];",
            ];
            settled(shown(at("rdi"), callee, more), &text, &[note]);
        }
        for (location, callee, more) in [
            // Which register it is in is counted, not stated.
            (none(), None, "    if (rdi == 0) return 0;"),
            // The other function takes something else, or that is not certain.
            (at("rdi"), Some(("struct vec3", at("rdi"))), handed),
            (at("rdi"), Some(("void", at("rsi"))), handed),
            // It is stored, or steps by a number that is not known.
            (at("rdi"), None, "    *(uint64_t*)rsp = (uint64_t)rdi;"),
            (at("rdi"), None, "    sub_2000(rdi + 0x2 /* 0x10 bytes */);"),
            (at("rdi"), None, "    sub_2000(rdi[v1]);"),
        ] {
            let (lines, summary) = shown(location, callee, more);
            assert_eq!(lines[2], "    return ((uint64_t *)data)[0x1];");
            let reason = partial_reason(&summary).unwrap_or_else(|| panic!("{more}: {summary}"));
            assert!(reason.contains("through a cast to the stored"), "{reason}");
            assert_eq!(summary["fields_unresolved"]["status"], "partial", "{more}");
            assert!(summary["signature"]["application"].is_null(), "{summary}");
        }

        for (text, expected) in [
            ("    f(a, g(1, 2), p);", Some((5, 2))),
            ("    f(/*, (*/ p);", Some((5, 0))),
            ("    if (p == 0) {", Some((7, 0))),
            ("    v1[p] = 0;", None),
            ("    return p;", None),
        ] {
            let start = text.find('p').unwrap();
            assert_eq!(argument_of(text, start), expected, "{text}");
        }
    }

    /// One field of the text is no member of the declared structure: that use
    /// has the type of the code, and the rest is shown as declared.
    #[test]
    fn a_field_the_declared_type_does_not_have_gets_a_cast() {
        let at = |register: &str| json!({"entry_register": register});
        let shown = |ty: &str, location: Value, more: &str| {
            let params = [("data", location), ("n", at("rsi"))];
            let mut row = pdb_row("f", "", INT64, &params);
            row["params"][0]["type"] = json!({"ptr": ty, "size": 8});
            let mut set = elf_set(row);
            let types = "struct pair { long long first; int left, right; }; struct one { int a; };";
            set_class(&mut set, types, None);
            let mut lines = reads_fields();
            if !more.is_empty() {
                lines.splice(6..6, lexed_lines(&[more]));
            }
            shown_lines(&set, &lines, true)
        };
        let (lines, summary) = shown("struct pair", at("rdi"), "");
        assert_eq!(
            lines[4..7],
            [
                "long long f(struct pair *data, long long n) {",
                "    sub_2000(data->first);",
                "    return ((struct s_1000_1 *)data)->field_8 * (uint64_t)n;",
            ]
        );
        let signature = &summary["signature"];
        assert_eq!(
            signature["application"],
            "inferred: data is declared `struct pair *`, and the text reads field_8 at byte 0x8 through rdi, which the prototype's type does not have there; such a use has a cast to the type the code gives it"
        );
        assert_eq!(partial_reason(&summary), None, "{summary}");

        // Handed on and compared, the pointer is the same.
        for more in [
            "    sub_3000(rsi, rdi);",
            "    if ((uint64_t)rdi == rsi) return 0;",
        ] {
            let (lines, summary) = shown("struct pair", at("rdi"), more);
            assert!(
                lines[7].contains("((struct s_1000_1 *)data)->field_8"),
                "{lines:?}"
            );
            assert_eq!(partial_reason(&summary), None, "{summary}");
        }

        // It is stepped or stored whole, or no field fits.
        for (ty, location, more) in [
            ("struct pair", at("rdi"), "    sub_3000(rdi + 1);"),
            ("struct pair", at("rdi"), "    *(uint64_t*)rsi = rdi;"),
            ("struct one", at("rdi"), ""),
        ] {
            let (_, summary) = shown(ty, location, more);
            assert!(partial_reason(&summary).is_some(), "{ty} {more}: {summary}");
            assert!(summary["signature"]["application"].is_null(), "{summary}");
        }
        // The register is counted, not stated: it may hold something else.
        let (_, summary) = shown("struct pair", json!(null), "");
        assert!(!summary["signature"]["withheld"].is_null(), "{summary}");
    }

    /// `p->field_8` in the text is `p[1]` where the prototype points to
    /// elements of eight bytes: nothing is in doubt, and nothing is partial.
    #[test]
    fn a_read_of_one_element_fits_a_pointer_to_scalars() {
        let types = "struct obj { int a; }; enum kind { one, two }; typedef struct obj *ref;";
        let lines = lexed_lines(&[
            "struct s_1000_1 {",
            "    uint64_t field_0;",
            "    uint64_t field_8;",
            "    uint32_t field_10;",
            "    uint32_t field_14;",
            "    struct s_1000_1 *field_18;",
            "};",
            "uint64_t sub_1000(struct s_1000_1 *rdi, uint64_t rsi) {",
            "    sub_2000(rdi->field_0, rdi->field_8);",
            "    return rdi->field_18->field_8 * rsi;",
            "}",
        ]);
        let handed = "    sub_2000(args[0], args[1]);";
        for ty in ["struct obj *const *", "ref *", "const long long *"] {
            let set = signature_set(types, &format!("long long f({ty}args, long long nargs)"));
            let (shown, summary) = shown_lines(&set, &lines, true);
            let header = format!("long long f({ty}args, long long nargs) {{");
            assert_eq!(shown[7], header, "{summary}");
            assert_eq!(shown[8], handed);
            // The element is read as the text's structure: the declared one
            // may have no such member.
            let product = "    return ((struct s_1000_1 *)args[3])->field_8 * (uint64_t)nargs;";
            assert_eq!(shown[9], product);
            assert!(summary["signature"]["withheld"].is_null(), "{summary}");
            assert!(
                summary["signature"]["header_partial"].is_null(),
                "{summary}"
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }

        // Not one whole element: the prototype may be of something else.
        for (ty, field, width) in [
            ("struct obj **", "field_10", "uint32_t"),
            ("int *", "field_8", "uint64_t"),
            ("enum kind *", "field_8", "uint64_t"),
            ("struct obj **", "field_c", "uint64_t"),
            ("struct obj **", "field_fffffffffffffff8", "uint64_t"),
            ("struct obj *", "field_8", "uint64_t"),
            ("long double *", "field_10", "uint64_t"),
            ("int (*)[2]", "field_8", "uint64_t"),
        ] {
            let declared = match ty.strip_suffix(")[2]") {
                Some(ty) => format!("{ty}args)[2]"),
                None => format!("{ty}args"),
            };
            let set = signature_set(types, &format!("long long f({declared})"));
            let defined = format!("    {width} {field};");
            let body = format!("    return rdi->{field};");
            let lines = lexed_lines(&[
                "struct s_1000_1 {",
                &defined,
                "};",
                "uint64_t sub_1000(struct s_1000_1 *rdi) {",
                &body,
                "}",
            ]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[4], body, "{ty}");
            let withheld = &summary["signature"]["withheld"];
            assert!(withheld.is_string(), "{ty} {field}: {summary}");
        }
        for (ty, field, width, element) in [
            ("int *", "field_8", "uint32_t", "(uint32_t)args[2]"),
            ("enum kind *", "field_0", "uint32_t", "(uint32_t)args[0]"),
            ("char *", "field_3", "uint8_t", "(uint8_t)args[3]"),
            ("double *", "field_8", "uint64_t", "*(uint64_t *)&args[1]"),
        ] {
            let set = signature_set(types, &format!("long long f({ty}args)"));
            let defined = format!("    {width} {field};");
            let body = format!("    return rdi->{field};");
            let lines = lexed_lines(&[
                "struct s_1000_1 {",
                &defined,
                "};",
                "uint64_t sub_1000(struct s_1000_1 *rdi) {",
                &body,
                "}",
            ]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[4], format!("    return {element};"), "{summary}");
        }
    }

    /// The other side: the register may hold another parameter than the one
    /// the prototype has there, so only the function's own name is shown.
    #[test]
    fn a_read_that_may_be_of_another_parameter_withholds_the_prototype() {
        let none = || json!(null);
        let at = |register: &str| json!({"entry_register": register});
        let home = json!({"base": "cfa", "offset": -24});
        let shape = json!({"ptr": "struct Shape", "size": 8});
        let nothing = json!({"ptr": "void", "size": 8});
        let whole = json!(INT64);
        for (case, first, a, second, b, forced) in [
            ("counted", &shape, none(), &whole, at("rsi"), false),
            ("in the frame", &shape, home, &whole, none(), false),
            (
                "of another file",
                &shape,
                at("rdi"),
                &whole,
                at("rsi"),
                true,
            ),
            ("no pointer", &whole, at("rdi"), &whole, at("rsi"), false),
            ("one of two", &nothing, none(), &shape, none(), false),
        ] {
            let mut row = pdb_row("f", "", INT64, &[("a", a), ("b", b)]);
            row["params"][0]["type"] = first.clone();
            row["params"][1]["type"] = second.clone();
            row["forced"] = json!(forced);
            let mut lines = reads_fields();
            if case == "one of two" {
                lines[4] = lexed("uint64_t sub_1000(struct s_1000_1 *rdi, struct s_1000_1 *rsi) {");
                lines[6] = lexed("    return rdi->field_8 * rsi->field_0;");
            }
            let (shown, summary) = shown_lines(&shape_set(row), &lines, true);
            // The name stays, except one from a file of another build.
            let name = if forced { "sub_1000" } else { "f" };
            let printed: Vec<String> = lines
                .iter()
                .map(|line| line.text.replace("sub_1000", name))
                .collect();
            assert_eq!(shown, printed, "{case}");
            let reason = summary["signature"]["withheld"].as_str();
            assert!(
                reason.is_some_and(|r| r.contains("the text reads")),
                "{case}"
            );
        }

        // `GetRangeOfTrysToCheck` of Microsoft's runtime: the result goes
        // through memory, the text writes it, and the PDB states no register
        // for the first parameter.
        let mut row = pdb_row("range", "", "struct vec3", &[("map", none())]);
        row["params"][0]["type"] = json!({"ptr": "struct Box", "size": 8});
        let lines = lexed_lines(&[
            "struct s_1000_1 {",
            "    uint32_t field_8;",
            "    uint32_t field_c;",
            "};",
            "struct s_1000_1 *sub_1000(struct s_1000_1 *rcx, uint64_t *rdx) {",
            "    rcx->field_c = 0;",
            "    return rcx;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
        assert_eq!(shown[4], lines[4].text.replace("sub_1000", "range"));
        assert_eq!(shown[5], lines[5].text);
        assert!(summary["signature"]["withheld"].is_string(), "{summary}");
    }

    /// The PDB lists the parameters of a function for its exception filter
    /// too, and gives the filter no type: its registers hold other things.
    #[test]
    fn a_filter_without_a_type_has_no_names_of_its_parent() {
        let mut row = pdb_row("find$filt$0", "", INT64, &[("self", json!(null))]);
        row["return"] = json!({"unknown": "no type"});
        for (this, again) in [(json!(false), false), (json!(null), true)] {
            row["this"] = this;
            let lines = lexed_lines(&[
                "uint64_t sub_1000(uint64_t *rcx) {",
                "    return *rcx;",
                "}",
            ]);
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row.clone()), &lines, true);
            assert_eq!(shown[1], lines[1].text, "{summary}");
            let reason = summary["signature"]["withheld"].as_str().unwrap();
            assert!(reason.contains("the address of its result"), "{reason}");
            assert_eq!(reason.contains("import of the PDB"), again, "{reason}");
        }
    }

    /// Two guessed structures that give one field name two widths (issue
    /// #66): the header says which one each parameter points to, so a
    /// prototype whose types match is shown with its members, and one whose
    /// types do not is still withheld.
    #[test]
    fn a_field_name_two_guessed_structures_share_takes_the_declared_ones_width() {
        let declarations = "struct A { unsigned long long first; unsigned long long second; };\
             struct B { unsigned int first; unsigned int second; };";
        let lines = || -> Vec<SourceLine> {
            [
                "struct s_1000_1 {",
                "    uint64_t field_0;",
                "    uint64_t field_8;",
                "};",
                "struct s_1000_2 {",
                "    uint32_t field_0;",
                "    uint32_t field_4;",
                "};",
                "uint64_t sub_1000(struct s_1000_1 *rdi, struct s_1000_2 *rsi) {",
                "    return rdi->field_8 + rdi->field_0 + (rsi->field_0 + (uint64_t)rsi->field_4);",
                "}",
            ]
            .into_iter()
            .map(lexed)
            .collect()
        };
        let set = signature_set(
            declarations,
            "unsigned long long mix(struct A *a, struct B *b)",
        );
        let (shown, summary) = shown_lines(&set, &lines(), true);
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        assert_eq!(
            shown[8],
            "unsigned long long mix(struct A *a, struct B *b) {"
        );
        assert_eq!(
            shown[9],
            "    return a->second + a->first + (b->first + (uint64_t)b->second);"
        );

        // The structures swapped: `a->first` would be 4 bytes where the
        // text reads 8, so the prototype is withheld as before.
        let set = signature_set(
            declarations,
            "unsigned long long mix(struct B *a, struct A *b)",
        );
        let (shown, summary) = shown_lines(&set, &lines(), true);
        assert!(summary["signature"]["withheld"].is_string(), "{summary}");
        assert_eq!(summary["partial"], true, "{summary}");
        assert_eq!(
            shown[8],
            "uint64_t sub_1000(struct s_1000_1 *rdi, struct s_1000_2 *rsi) {"
        );

        // Without a declaration that names the structure, the name alone
        // gives no width: withheld, as before.
        let mut undeclared = lines();
        undeclared[8] = lexed("uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {");
        let set = signature_set(
            declarations,
            "unsigned long long mix(struct A *a, struct B *b)",
        );
        let (_, summary) = shown_lines(&set, &undeclared, true);
        assert!(summary["signature"]["withheld"].is_string(), "{summary}");
    }

    /// A typed local's inferred field takes the width of the guessed
    /// structure its declaration names when another one gives the same
    /// field name another width.
    #[test]
    fn a_typed_locals_shared_field_name_takes_its_structures_width() {
        let set = pointer_set(
            "struct A { unsigned long long first; unsigned long long second; };\
             struct B { unsigned int first; unsigned int second; };",
            "v1",
            "struct B *",
        );
        let lines: Vec<SourceLine> = [
            "struct s_1000_1 {",
            "    uint64_t field_0;",
            "};",
            "struct s_1000_2 {",
            "    uint32_t field_0;",
            "    uint32_t field_4;",
            "};",
            "uint64_t sub_1000(uint64_t rdi) {",
            "    struct s_1000_2 *v1 = rdi;",
            "    return v1->field_0 + v1->field_4;",
            "}",
        ]
        .into_iter()
        .map(lexed)
        .collect();
        let (shown, _) = shown_lines(&set, &lines, true);
        assert_eq!(shown[9], "    return v1->first + v1->second;");
    }

    /// Tokens as the native emitter gives them: a type token before a body
    /// declarator and on a cast, names by kind, literals and operators. A
    /// header's parameter types, parentheses, commas, semicolons, `[` and
    /// comments carry none.
    fn lexed(text: &str) -> SourceLine {
        const TYPES: [&str; 8] = [
            "uint8_t",
            "uint16_t",
            "uint32_t",
            "uint64_t",
            "uint128_t",
            "int32_t",
            "char",
            "void",
        ];
        let header = text.ends_with(") {") && text.contains("sub_");
        let bytes = text.as_bytes();
        let mut tokens = Vec::new();
        let mut at = 0;
        let word_end = |from: usize| {
            let mut end = from;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            end
        };
        while at < bytes.len() {
            let rest = &text[at..];
            if rest.starts_with("/*") {
                at += rest.find("*/").map_or(rest.len(), |end| end + 2);
                continue;
            }
            if let Some(inner) = rest.strip_prefix("*(")
                && let Some(close) = inner.find("*)")
                && TYPES.contains(&&inner[..close])
            {
                tokens.push(token(
                    at as u32,
                    (close + 4) as u16,
                    TokenKind::Operator,
                    None,
                ));
                at += close + 4;
                continue;
            }
            if let Some(inner) = rest.strip_prefix('(')
                && let Some(close) = inner.find(')')
                && TYPES.iter().any(|ty| inner[..close].starts_with(ty))
                && inner[..close].ends_with('*')
            {
                tokens.push(token(at as u32, (close + 2) as u16, TokenKind::Type, None));
                at += close + 2;
                continue;
            }
            if bytes[at].is_ascii_alphabetic() || bytes[at] == b'_' {
                let end = word_end(at);
                let word = &text[at..end];
                if TYPES.contains(&word) || word == "struct" {
                    // The type up to the declarator it stands before.
                    let mut type_end = if word == "struct" {
                        word_end(end + 1)
                    } else {
                        end
                    };
                    while type_end < bytes.len() && matches!(bytes[type_end], b' ' | b'*') {
                        type_end += 1;
                    }
                    let declarator = type_end < bytes.len()
                        && (bytes[type_end].is_ascii_alphabetic() || bytes[type_end] == b'_');
                    if !header && declarator && at > 0 {
                        tokens.push(token(
                            at as u32,
                            (type_end - at) as u16,
                            TokenKind::Type,
                            None,
                        ));
                    }
                    at = type_end;
                    continue;
                }
                let kind = if word.starts_with("sub_") {
                    TokenKind::Function
                } else if text[..at].ends_with("->") || text[..at].ends_with('.') {
                    TokenKind::Field
                } else if [
                    "rdi", "rsi", "rdx", "rcx", "r8", "r9", "ecx", "x0", "x1", "x2", "x3", "x4",
                    "x5", "x6", "x7", "x8",
                ]
                .contains(&word)
                    || word.starts_with("xmm")
                    || ["r0", "r1", "r2", "arm_r3"].contains(&word)
                    || ["arm_r0", "arm_r1", "arm_r2"].contains(&word)
                    || word.starts_with("arm_d")
                    || word.starts_with("arm_s")
                    || word.starts_with("stack_")
                {
                    TokenKind::Param
                } else if word.starts_with("g_") {
                    TokenKind::Global
                } else if ["return", "if", "while"].contains(&word) {
                    TokenKind::Keyword
                } else {
                    TokenKind::Local
                };
                let entity = (kind == TokenKind::Function).then(|| EntityRef::Address {
                    address: word[4..]
                        .split('_')
                        .next()
                        .and_then(|digits| u64::from_str_radix(digits, 16).ok())
                        .unwrap_or(0),
                });
                tokens.push(token(at as u32, (end - at) as u16, kind, entity));
                at = end;
                continue;
            }
            if bytes[at].is_ascii_digit() {
                let end = word_end(at);
                tokens.push(token(
                    at as u32,
                    (end - at) as u16,
                    TokenKind::Literal,
                    None,
                ));
                at = end;
                continue;
            }
            let operator = [
                "->", "++", "--", "+=", "-=", "==", "!=", "<=", ">=", "&&", "||",
            ]
            .into_iter()
            .find(|operator| rest.starts_with(operator))
            .map(str::len)
            .or_else(|| "+-*/&|^~!<>=?:]".contains(bytes[at] as char).then_some(1));
            if let Some(len) = operator {
                tokens.push(token(at as u32, len as u16, TokenKind::Operator, None));
                at += len;
                continue;
            }
            at += 1;
        }
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens,
        }
    }

    fn lexed_lines(texts: &[&str]) -> Vec<SourceLine> {
        texts.iter().map(|text| lexed(text)).collect()
    }

    /// The reporter's structure: `x` at 0x195f8, `y` at 0x53158.
    const BIG: &str =
        "struct P { uint8_t a[0x195f8]; uint64_t x; uint8_t b[0x39b58]; uint32_t *y; };";

    /// Every use of `name` in `shown` is a member access (`name->`,
    /// `&name->`), a read through the stored pointer type `(cast)name`, the
    /// declarator after `declared`, or a value use (an argument, an
    /// assigned or compared value): never a raw subscript, step or
    /// dereference, which C would count in the structure's size.
    fn assert_no_raw_use(shown: &[String], name: &str, cast: &str, declared: &str) {
        for line in shown {
            let bytes = line.as_bytes();
            let mut from = 0;
            while let Some(found) = line[from..].find(name) {
                let start = from + found;
                let end = start + name.len();
                from = end;
                let word =
                    |at: Option<&u8>| at.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
                if word(start.checked_sub(1).and_then(|at| bytes.get(at))) || word(bytes.get(end)) {
                    continue;
                }
                let before = line[..start].trim_end();
                let after = line[end..].trim_start();
                let member = after.starts_with("->") || after.starts_with('.');
                let cast_read = line[..start].ends_with(cast);
                let declarator = line[..start].ends_with(declared);
                let value = before.ends_with(['(', ',', '='])
                    && !before.ends_with("==")
                    && after.starts_with([',', ')', ';']);
                assert!(
                    member || cast_read || declarator || value,
                    "a raw use of {name} remains in {line:?}"
                );
            }
        }
    }

    fn fields_kept(summary: &Value) -> Vec<String> {
        summary["fields_unresolved"]["uses"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .map(|row| row["was"].as_str().unwrap_or("").to_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The reporter's first form: a constant subscript of a `uint64_t *`
    /// whose byte offset (0x32bf * 8 = 0x195f8) is an 8-byte member.
    #[test]
    fn an_index_whose_offset_is_a_member_prints_the_member() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&["    uint64_t *v1 = g_4040;", "    sub_112e(v1[0x32bf]);"]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1->x);");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// The reporter's second form: a step whose bytes (in the comment) are
    /// where a member starts is that member's address.
    #[test]
    fn an_address_step_to_a_member_prints_its_address() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_1129(v1 + 0xa62b /* 0x53158 bytes */);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_1129(&v1->y);");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    /// One variable with both forms (the reporter's function), and uses no
    /// member maps: each use is rewritten on its own, the unmapped ones
    /// read through the stored pointer type, and the answer is partial.
    #[test]
    fn mapped_uses_are_named_when_another_use_of_the_variable_is_not() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x32bf]);",
            "    sub_112e(v1[0x1]);",
            "    sub_1129(v1 + 0xa62b /* 0x53158 bytes */);",
            "    sub_1129(v1 + 0x2 /* 0x10 bytes */);",
            "    sub_112e(v1[v2]);",
            "    v3 = *(uint32_t*)(v1 + 0x1 /* 0x8 bytes */);",
            "    v4 = v1 + 0xa62b /* 0x53158 bytes */ + v3;",
            "    sub_112e(*v1);",
            "    sub_1129(v1);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1->x);");
        assert_eq!(shown[2], "    sub_112e(((uint64_t *)v1)[0x1]);");
        assert_eq!(shown[3], "    sub_1129(&v1->y);");
        assert_eq!(
            shown[4],
            "    sub_1129((uint64_t *)v1 + 0x2 /* 0x10 bytes */);"
        );
        assert_eq!(shown[5], "    sub_112e(((uint64_t *)v1)[v2]);");
        assert_eq!(
            shown[6],
            "    v3 = *(uint32_t*)((uint64_t *)v1 + 0x1 /* 0x8 bytes */);"
        );
        assert_eq!(
            shown[7],
            "    v4 = (uint64_t *)v1 + 0xa62b /* 0x53158 bytes */ + v3;"
        );
        assert_eq!(shown[8], "    sub_112e(*(uint64_t *)v1);");
        assert_eq!(shown[9], "    sub_1129(v1);");
        assert_no_raw_use(&shown, "v1", "(uint64_t *)", "struct P *");
        assert_eq!(
            summary["fields_unresolved"]["status"], "partial",
            "{summary}"
        );
        assert_eq!(summary["fields_unresolved"]["count"], 6, "{summary}");
        assert_eq!(
            fields_kept(&summary),
            [
                "v1[0x1]",
                "v1 + 0x2 /* 0x10 bytes */",
                "v1[v2]",
                "*(uint32_t*)(v1 + 0x1 /* 0x8 bytes */)",
                "v1",
                "*v1",
            ]
        );
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// Every page says how many uses of the function no member names, and
    /// lists those of its own lines: all of them would take the room of the
    /// text on every page.
    #[test]
    fn a_page_lists_the_uses_of_its_own_lines() {
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x1]);",
            "    sub_112e(v1[0x32bf]);",
            "    sub_112e(v1[v2] + *v1);",
            "    sub_1129(v1 + 0x2 /* 0x10 bytes */);",
        ]);
        let set = || pointer_set(BIG, "v1", "struct P *");
        let (whole, summary) = shown_lines(&set(), &lines, true);
        let expected = ["v1[0x1]", "v1[v2]", "*v1", "v1 + 0x2 /* 0x10 bytes */"];
        assert_eq!(fields_kept(&summary), expected);
        for size in 1..lines.len() {
            for last_first in [false, true] {
                let (paged, summaries) = paged_lines(&set(), &lines, size, last_first);
                assert_eq!(paged, whole);
                let mut uses = Vec::new();
                for page in &summaries {
                    let fields = &page["fields_unresolved"];
                    assert_eq!(fields["count"], 4, "{page}");
                    let rows = fields["uses"].as_array().unwrap();
                    let reason = partial_reason(page).unwrap();
                    assert!(reason.starts_with("4 uses of a struct pointer"));
                    let none = "none of them in the lines of this answer";
                    assert_eq!(reason.contains(none), rows.is_empty(), "{reason}");
                    uses.extend(rows.iter().cloned());
                }
                assert_eq!(json!(uses), summary["fields_unresolved"]["uses"]);
            }
        }
        // As few lines of a page as an answer has room for.
        let applied = applied_lines(&set(), &lines, true);
        let kept = summary_kept(&applied, &lines, 3);
        assert_eq!(fields_kept(&kept), expected[..1]);
        assert_eq!(kept["fields_unresolved"]["count"], 4);
    }

    /// An offset whose member has another width is no member access: the
    /// 8-byte read at 0 of a structure that starts with a 4-byte member.
    #[test]
    fn a_member_of_another_width_is_not_named() {
        let set = pointer_set(
            "struct W { uint32_t lo; uint32_t hi; uint64_t whole; };",
            "v1",
            "struct W *",
        );
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x0]);",
            "    sub_112e(v1[0x1]);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct W *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(((uint64_t *)v1)[0x0]);");
        assert_eq!(shown[2], "    sub_112e(v1->whole);");
        assert_eq!(fields_kept(&summary), ["v1[0x0]"]);
        assert_eq!(summary["fields_unresolved"]["status"], "partial");
    }

    /// An offset inside a member (byte 4 of an 8-byte member) is no member
    /// access either.
    #[test]
    fn an_offset_inside_a_member_is_not_named() {
        let set = pointer_set(
            "struct I { uint64_t wide; uint32_t next; };",
            "v1",
            "struct I *",
        );
        let lines = lexed_lines(&[
            "    uint32_t *v1 = g_4040;",
            "    sub_112e(v1[0x1]);",
            "    sub_112e(v1[0x2]);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[1], "    sub_112e(((uint32_t *)v1)[0x1]);");
        assert_eq!(shown[2], "    sub_112e(v1->next);");
        assert_eq!(fields_kept(&summary), ["v1[0x1]"]);
        let reason = summary["fields_unresolved"]["uses"][0]["reason"]
            .as_str()
            .unwrap();
        assert!(reason.contains("byte 0x4"), "{reason}");
    }

    /// A member of a nested structure is named by its path; an address
    /// where a nested structure starts is that structure's address.
    #[test]
    fn a_nested_member_is_named_by_its_path() {
        let set = pointer_set(
            "struct In { uint32_t a; uint64_t b; }; struct O { uint64_t h; struct In in; };",
            "v1",
            "struct O *",
        );
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x2]);",
            "    sub_1129(v1 + 0x1 /* 0x8 bytes */);",
            "    v2 = *(uint32_t*)(v1 + 0x1 /* 0x8 bytes */);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[1], "    sub_112e(v1->in.b);");
        assert_eq!(shown[2], "    sub_1129(&v1->in);");
        assert_eq!(shown[3], "    v2 = v1->in.a;");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    /// A pointer the function changes in place by its elements cannot keep
    /// its stored meaning through a cast: the variable is left as printed.
    #[test]
    fn a_pointer_stepped_in_place_is_left_as_printed() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x32bf]);",
            "    v1++;",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    uint64_t *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1[0x32bf]);");
        assert_eq!(shown[2], "    v1++;");
        assert!(summary["variables_used"].is_null(), "{summary}");
        assert!(
            summary["variables_unresolved"]
                .as_array()
                .is_some_and(|rows| rows.iter().any(|row| row["variable"] == "v1")),
            "{summary}"
        );
    }

    /// A parameter typed by an applied prototype: the header shows the
    /// prototype, so its subscripts and steps are planned like a local's,
    /// without a declaration of their own.
    #[test]
    fn a_parameter_typed_by_a_prototype_names_its_members() {
        let set = signature_set(BIG, "void prm(struct P *p)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi) {",
            "    sub_112e(rdi[0x32bf]);",
            "    sub_1129(rdi + 0xa62b /* 0x53158 bytes */);",
            "    sub_112e(rdi[0x1]);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void prm(struct P *p) {");
        assert_eq!(shown[1], "    sub_112e(p->x);");
        assert_eq!(shown[2], "    sub_1129(&p->y);");
        assert_eq!(shown[3], "    sub_112e(((uint64_t *)p)[0x1]);");
        assert_no_raw_use(&shown, "p", "(uint64_t *)", "struct P *");
        assert_eq!(fields_kept(&summary), ["rdi[0x1]"]);
        assert!(
            summary["pointer_steps"]["unresolved"].is_null(),
            "{summary}"
        );
    }

    /// A parameter typed by an applied variable type: its declaration in
    /// the header is rewritten with the type.
    #[test]
    fn a_parameter_typed_by_a_variable_type_is_declared_in_the_header() {
        let set = pointer_set(BIG, "rdi", "struct P *");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi, uint64_t rsi) {",
            "    sub_112e(rdi[0x32bf]);",
            "    sub_1129(rdi + 0xa62b /* 0x53158 bytes */);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void sub_1000(struct P *rdi, uint64_t rsi) {");
        assert_eq!(shown[1], "    sub_112e(rdi->x);");
        assert_eq!(shown[2], "    sub_1129(&rdi->y);");
        assert_eq!(summary["variables_used"], json!(["rdi"]));
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    const INPUT: &str = "struct Input { uint8_t pad[0x90]; uint64_t client; uint32_t code; };";

    /// A prototype with fewer parameters than the code uses: the ones it
    /// covers show its types and names, the rest keep their inferred
    /// types, and the reply says the header is the prototype in part.
    #[test]
    fn a_prototype_with_fewer_parameters_types_the_ones_it_covers() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi, uint32_t rsi, uint64_t rdx) {",
            "    sub_1180(rdi[0x12]);",
            "    sub_1180(rsi + rdx);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "void OnKeyDown(struct Input *this, int32_t keycode, uint64_t rdx) {"
        );
        assert_eq!(shown[1], "    sub_1180(this->client);");
        assert_eq!(shown[2], "    sub_1180((uint32_t)keycode + rdx);");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.contains("the applied prototype has 2 parameters, the code uses 3"),
            "{reason}"
        );
        assert_eq!(summary["partial"], true, "{summary}");
        assert!(
            summary["signature"]["header_rewritten"].is_null(),
            "{summary}"
        );
    }

    /// A prototype with more parameters than the code uses: the ones the
    /// code has are shown, and the rest are named as not shown.
    #[test]
    fn a_prototype_with_more_parameters_shows_the_ones_the_code_uses() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi) {",
            "    sub_1180(rdi[0x12]);",
            "}",
        ]);
        let empty = lexed_lines(&["void sub_1000() {", "}"]);
        for (source, one, none) in [
            (
                store::IMPORTED,
                "void OnKeyDown(struct Input *this) {",
                // An empty list rather than `(void)`.
                "void OnKeyDown() {",
            ),
            (store::DECLARED, WHOLE_KEY, WHOLE_KEY),
        ] {
            let set = from_source(&set, source);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], one);
            assert_eq!(shown[1], "    sub_1180(this->client);");
            let (shown, without) = shown_lines(&set, &empty, true);
            assert_eq!(shown[0], none);
            if source == store::DECLARED {
                // C allows a parameter the code does not use.
                for summary in [&summary, &without] {
                    assert!(summary["signature"]["header_partial"].is_null());
                    assert!(summary["partial"].is_null(), "{summary}");
                }
                continue;
            }
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(
                reason.contains("the applied prototype has 2 parameters, the code uses 1"),
                "{reason}"
            );
            assert!(reason.contains("keycode is not shown"), "{reason}");
            let reason = without["signature"]["header_partial"].as_str().unwrap();
            assert!(reason.contains("this, keycode are not shown"), "{reason}");
        }
    }

    const WHOLE_KEY: &str = "void OnKeyDown(struct Input *this, int32_t keycode) {";

    /// The same set with the prototype of 0x1000 from another source.
    fn from_source(set: &AnnotationSet, source: &str) -> AnnotationSet {
        let mut set = set.clone();
        let (_, signature) = set.prefixed(store::SIGNATURE, "0x1000").next().unwrap();
        let mut value = signature.value.clone();
        value["source"] = json!(source);
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
        set
    }

    /// The code's parameters must be the argument registers in order for
    /// the k-th to be the prototype's k-th: otherwise the header stays, and
    /// the reply says so.
    #[test]
    fn parameters_out_of_register_order_keep_the_header() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&["void sub_1000(uint64_t rsi) {", "}"]);
        let (shown, summary) = shown_lines(&from_source(&set, store::IMPORTED), &lines, true);
        assert_eq!(shown[0], "void OnKeyDown(uint64_t keycode) {");
        assert_eq!(summary["signature"]["header_rewritten"], false);
        assert_eq!(summary["signature"]["header_partial"], HEADER_KEPT);
        assert_eq!(summary["partial"], true);
        // A declaration does not depend on what the code uses.
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], WHOLE_KEY);
        assert!(summary["signature"]["header_partial"].is_null());
    }

    /// Each way a prototype that is not the function's own declaration can
    /// miss the header has the reason in the reply.
    #[test]
    fn a_header_that_stays_has_a_reason() {
        for (prototype, header) in [
            // A floating-point parameter among those the code has.
            (
                "void key(double at, int32_t code, int32_t more)",
                "void sub_1000(uint64_t rdi, uint64_t rsi) {",
            ),
            (
                "int key(const char *format, ...)",
                "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            ),
            (
                "void (*key(int32_t code))(int32_t)",
                "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            ),
            // More than the argument registers in order.
            (
                "void key(int32_t code)",
                "void sub_1000(uint64_t rdi, uint64_t rdx) {",
            ),
        ] {
            let set = from_source(&signature_set("", prototype), store::IMPORTED);
            let (shown, summary) = shown_lines(&set, &lexed_lines(&[header, "}"]), true);
            assert!(shown[0].contains(" key(uint64_t "), "{}", shown[0]);
            assert_eq!(
                summary["signature"]["header_partial"], HEADER_KEPT,
                "{prototype}"
            );
            assert_eq!(summary["partial"], true);
        }
    }

    /// A function the binary names keeps its header when the counts
    /// differ: its symbol may state the parameters the prototype
    /// contradicts.
    #[test]
    fn a_named_function_keeps_its_header_when_the_counts_differ() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let set = from_source(&set, store::IMPORTED);
        let mut header = tokened(
            "void on_key(uint64_t *rdi) {",
            &[(5, 6, TokenKind::Function), (22, 3, TokenKind::Param)],
        );
        header.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        let (shown, summary) = shown_lines(&set, &[header], true);
        // The prototype's name and the parameter's name are shown by token,
        // as for any header the prototype does not replace.
        assert_eq!(shown[0], "void OnKeyDown(uint64_t *this) {");
        assert_eq!(summary["signature"]["header_rewritten"], false);
        assert_eq!(summary["signature"]["header_partial"], HEADER_KEPT);
    }

    /// `f` with `params` as the DWARF of a file states it, the code's text,
    /// and whether the binary has the name.
    fn described(
        architecture: &str,
        params: &[(&str, &str)],
        texts: &[&str],
    ) -> (Vec<String>, Value) {
        described_as(architecture, DOUBLE, params, texts)
    }

    fn described_as(
        architecture: &str,
        result: &str,
        params: &[(&str, &str)],
        texts: &[&str],
    ) -> (Vec<String>, Value) {
        let params: Vec<Value> = params
            .iter()
            .map(|(name, ty)| json!({"name": name, "type": stored_type(ty), "location": null}))
            .collect();
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": result, "params": params,
        });
        let mut lines = lexed_lines(texts);
        let at = texts[0].find("sub_1000").unwrap() as u32;
        for line in &mut lines[1..] {
            // A register its own header leaves out is no parameter token.
            for (start, _) in line.text.clone().match_indices("/*?*/ ") {
                for token in &mut line.tokens {
                    if token.start as usize == start + 6
                        && token.kind == TokenKind::Param
                        && !texts[0].contains(token_text(&line.text, token).unwrap())
                    {
                        token.kind = TokenKind::Global;
                    }
                }
            }
        }
        assert!(at > 0);
        shown_lines(&pdb_set("elf", architecture, row), &lines, true)
    }

    /// `prototype` from the DWARF of a 32-bit ARM file, over a text that adds
    /// up the values of `registers`, which are the parameters of its header:
    /// the header, the sum and what the header does not say.
    fn arm_sum(declarations: &str, prototype: &str, registers: &str) -> (String, String, String) {
        arm_sum_in(&arm_set(declarations, prototype), registers)
    }

    /// An import of `prototype` with the types `declarations`.
    fn arm_set(declarations: &str, prototype: &str) -> AnnotationSet {
        let abi = Abi::AAPCS32;
        let mut set = arm_debug_signature("int f(void)", true, false);
        let parsed = c::parse(declarations, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        let resolver = store::SetResolver::new(&set);
        let (name, sig) = c::parse_prototype(prototype, &abi, &resolver).unwrap();
        let mut value = set.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
        let row = store::signature_to_json(Some(&name), &sig, store::DEBUG_INFO);
        for (key, new) in row.as_object().unwrap() {
            value[key] = new.clone();
        }
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
        set
    }

    /// [`arm_sum`] with the entries of an import.
    fn arm_sum_in(set: &AnnotationSet, registers: &str) -> (String, String, String) {
        let names: Vec<String> = registers
            .split(' ')
            .map(|name| format!("arm_{name}"))
            .collect();
        let params = names.iter().map(|name| {
            let bits = if name.starts_with("arm_d") { 64 } else { 32 };
            format!("uint{bits}_t {name}")
        });
        let lines = lexed_lines(&[
            &format!(
                "uint32_t sub_1000({}) {{",
                params.collect::<Vec<_>>().join(", ")
            ),
            &format!("    return {};", names.join(" + ")),
            "}",
        ]);
        // A text of an earlier version, which a prototype somebody declares
        // is matched with as one of the debug information is.
        let artifact = "b".repeat(64);
        let applied = PinnedTypes::select(set, 0x1000, &artifact, || {
            Ok(crate::decompile::profile::before_arm32_call_arguments().id)
        });
        let applied = applied.unwrap().apply(&lines, true).unwrap();
        let (shown, summary) = (printed(&lines, &applied), applied.summary);
        let reason = summary["signature"]["header_partial"].as_str();
        // These texts return the sum in one register, whatever is declared.
        let result = summary["signature"]["result_partial"].is_string();
        let partial = reason.is_some() || result;
        assert_eq!(partial, summary["partial"] == true, "{summary}");
        let sum = shown[1].strip_prefix("    return ").unwrap();
        (
            shown[0].strip_suffix(" {").unwrap().to_owned(),
            self::names(sum.strip_suffix(';').unwrap()).replace("arm_", ""),
            reason.unwrap_or_default().replace("arm_", ""),
        )
    }

    /// `vcvt.f64.s32 d7, d7, #31` behind `vmov s14, r3` keeps the upper half
    /// of d7, so the text of `rand_get_double` in the soft-float GSL reads a
    /// register that no header has.
    #[test]
    fn aapcs32_a_register_the_code_header_leaves_out_is_said() {
        let set = arm_debug_signature("double f(uint32_t state)", true, false);
        let shown = |register: &str| {
            let mut lines = lexed_lines(&[
                "uint32_t sub_1000(uint32_t arm_r0) {",
                &format!("    return arm_r0 + {register};"),
                "}",
            ]);
            let line = &mut lines[1];
            for token in &mut line.tokens {
                if token_text(&line.text, token) == Some(register) {
                    token.kind = TokenKind::Global;
                }
            }
            shown_lines(&set, &lines, true)
        };
        for register in ["arm_d7", "arm_s15", "arm_r3"] {
            let (text, summary) = shown(register);
            assert!(text[0].contains("uint32_t state"), "{text:?}");
            assert_eq!(text[1], format!("    return state + {register};"));
            assert_eq!(
                summary["signature"]["header_partial"],
                format!(
                    "the text uses {register}, which neither the header nor the code's own parameters declare: the value it has at the entry"
                )
            );
            assert_eq!(summary["partial"], true, "{summary}");
        }
        // The callee keeps these for its caller, they carry no argument.
        for register in ["arm_d8", "arm_s16", "arm_r4"] {
            let (_, summary) = shown(register);
            let reason = &summary["signature"]["header_partial"];
            assert!(reason.is_null(), "{register}: {reason}");
        }
    }

    /// The register of each parameter by AAPCS32. A name stands for the
    /// whole parameter: the text takes the words of a number in two registers
    /// out of it, and a structure has no name in the text. Of one in a
    /// floating-point register the text has the bits.
    #[test]
    fn aapcs32_parameters_of_the_debug_data_have_their_names_in_the_text() {
        let types = "struct pair { double x; double y; };
            struct three { int a; int b; int c; };
            struct five { int a[5]; };
            struct wide { long long a; };
            struct small { short a; short b; };
            enum mode { OFF, ON };";
        let rest = ", and the header does not declare the register";
        for (prototype, registers, sum, reason) in [
            (
                "int f(int a, char *b, enum mode c)",
                "r0 r1 r2",
                "a + b + c",
                "",
            ),
            (
                "int f(int a, int b, int c, int d, int e)",
                "r0 r1 r2 r3",
                "a + b + c + d",
                "",
            ),
            // Eight bytes begin at an even register, and the one it leaves
            // out stays free.
            (
                "int f(int a, long long b)",
                "r0 r2 r3",
                "a + b + (b >> 0x20)",
                "",
            ),
            (
                "int f(int a, long long b, int c)",
                "r0 r2 r3",
                "a + b + (b >> 0x20)",
                "",
            ),
            (
                "int f(long long a, int b, int c)",
                "r0 r1 r2 r3",
                "a + (a >> 0x20) + b + c",
                "",
            ),
            // Hard float: the number of an integer parameter does not count
            // the floating-point ones, and a float fills the gap a double
            // leaves.
            (
                "int f(int a, double x, int b)",
                "r0 r1 d0",
                "a + b + zw_bits64(x)",
                "",
            ),
            (
                "int f(float x, double y, float z, int a)",
                "r0 s0 s1 d1",
                "a + zw_bits32(x) + zw_bits32(z) + zw_bits64(y)",
                "",
            ),
            (
                "int f(struct pair p, int a)",
                "r0 d0 d1",
                "a + d0 + d1",
                "d0 for p, d1 for p",
            ),
            // Structures by value.
            (
                "int f(struct three s, int a)",
                "r0 r1 r2 r3",
                "r0 + r1 + r2 + a",
                "r0 for s, r1 for s, r2 for s",
            ),
            (
                "int f(int a, struct wide s, int b)",
                "r0 r2 r3",
                "a + r2 + r3",
                "r2 for s, r3 for s",
            ),
            (
                "int f(int a, struct five s, int b)",
                "r0 r1 r2 r3",
                "a + r1 + r2 + r3",
                "r1 for s, r2 for s, r3 for s",
            ),
            ("struct small f(int a)", "r0", "a", ""),
        ] {
            let (header, shown, said) = arm_sum(types, prototype, registers);
            assert_eq!(header, prototype);
            assert_eq!(shown, sum, "{prototype}");
            let expected = match reason {
                "" => String::new(),
                reason => format!("the text uses {reason}{rest}"),
            };
            assert_eq!(said, expected, "{prototype}");
        }
    }

    /// The address of a result in memory comes in r0, before the parameters.
    /// With hard float, up to four equal floating-point values come back in
    /// registers.
    #[test]
    fn aapcs32_the_address_of_a_result_moves_the_parameters() {
        let types = "struct three { int a; int b; int c; };
            struct pair { double x; double y; };";
        let (header, sum, reason) = arm_sum(types, "struct three f(int a, int b)", "r0 r1 r2");
        assert_eq!(
            header,
            format!("struct three *f(struct three *{RESULT_ADDRESS}, int a, int b)")
        );
        assert_eq!(sum, format!("(char*){RESULT_ADDRESS} + a + b"));
        assert_eq!(reason, "");
        let prototype = "struct pair f(int a, double x)";
        let (header, sum, reason) = arm_sum(types, prototype, "r0 d0");
        assert_eq!(header, prototype);
        assert_eq!(sum, "a + zw_bits64(x)");
        assert_eq!(reason, "");
        // No floating-point register: either of the two.
        let prototype = "struct pair f(int a)";
        let (header, sum, reason) = arm_sum(types, prototype, "r0 r1");
        assert_eq!(header, prototype);
        assert_eq!(sum, "r0 + r1");
        assert!(reason.contains("the address of the result"), "{reason}");
    }

    /// A class of four `double`s with a destructor comes by its address, and
    /// `n` is in r1; a C structure has registers of its own, and `n` is in r0.
    /// The name of an `extern "C"` function does not say which of the two it
    /// takes, only the language of its unit. Where that is not stated, or an
    /// earlier version read the file, both can be.
    #[test]
    fn aapcs32_only_a_function_of_a_c_unit_gets_every_class_by_value() {
        use crate::types::{debug, dwarf::tests::four_doubles};
        let sha = "0123456789abcdef".repeat(4);
        let shown = |language: u64, result: bool, reader: Value, registers: &str| {
            let mut set = arm_debug_signature("int f(void)", true, false);
            let mut info = four_doubles(language, result);
            let file = store::debug_ref(&sha);
            for (kind, key, value) in debug::entries(&mut info, &Abi::AAPCS32, &file) {
                set.insert_for_tests(&kind, &key, entry(value));
            }
            let file = json!({"sha256": sha, "reader": reader});
            set.insert_for_tests(store::DEBUG_FILE, &sha, entry(file));
            arm_sum_in(&set, registers)
        };
        let (c, cpp, none, now) = (0x0c, 0x21, 0, json!(debug::READER));
        let open = "which parameter of the prototype each one is, is not known";
        let taken = "int f(struct four q, int n, double x)";
        let returned = "struct four f(int n, double x)";

        let (header, sum, _) = shown(c, false, now.clone(), "r0 d0 d1 d2 d3 d4");
        assert_eq!(header, taken);
        assert_eq!(sum, "n + d0 + d1 + d2 + d3 + zw_bits64(x)");
        let (header, sum, _) = shown(c, true, now.clone(), "r0 d0");
        assert_eq!(header, returned);
        assert_eq!(sum, "n + zw_bits64(x)");
        for (language, reader) in [(cpp, now.clone()), (none, now), (c, Value::Null)] {
            let (header, sum, reason) = shown(language, false, reader.clone(), "r0 r1 d0");
            assert_eq!(header, taken);
            assert_eq!(sum, "r0 + r1 + d0", "{language:#x}");
            assert!(reason.ends_with(open), "{reason}");
            let (header, sum, reason) = shown(language, true, reader, "r0 r1 d0");
            assert_eq!(header, returned);
            assert_eq!(sum, "r0 + r1 + d0", "{language:#x}");
            assert!(reason.contains("the address of the result"), "{reason}");
        }
    }

    /// Somebody declares a prototype for a text of an earlier version. It
    /// names a class, and only what the class comes from can say whether it
    /// is passed by value: a C++ file does not, nor does an import of an
    /// earlier version.
    #[test]
    fn aapcs32_a_declared_prototype_does_not_decide_how_a_class_is_passed() {
        use crate::types::{debug, dwarf::tests::four_doubles};
        let sha = "0123456789abcdef".repeat(4);
        let abi = Abi::AAPCS32;
        // The language of the file and who read it, or a class somebody
        // declared, and the type of the first parameter.
        let shown = |import: Option<(u64, Value)>, declared: &str, ty: &str, registers: &str| {
            let mut set = arm_debug_signature("int f(void)", true, false);
            if let Some((language, reader)) = import {
                let mut info = four_doubles(language, false);
                for (kind, key, value) in debug::entries(&mut info, &abi, &store::debug_ref(&sha)) {
                    set.insert_for_tests(&kind, &key, entry(value));
                }
                let file = json!({"sha256": sha, "reader": reader});
                set.insert_for_tests(store::DEBUG_FILE, &sha, entry(file));
            }
            let resolver = store::SetResolver::new(&set);
            let parsed = c::parse(declared, &abi, &resolver, ParseOptions::default()).unwrap();
            let rows: Vec<_> = parsed
                .types
                .iter()
                .map(|def| {
                    let value = store::def_to_json(def, store::DECLARED, &abi, &resolver, None);
                    (def.name.clone(), value)
                })
                .collect();
            for (name, value) in rows {
                set.insert_for_tests(store::STRUCT, &name, entry(value));
            }
            let prototype = format!("int f(struct {ty} q, int n, double x)");
            let resolver = store::SetResolver::new(&set);
            let (name, sig) = c::parse_prototype(&prototype, &abi, &resolver).unwrap();
            let mut value = store::signature_to_json(Some(&name), &sig, store::DECLARED);
            value["abi"] = json!(abi.name);
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(value));
            // For a text of this version one register for each parameter is
            // asked for.
            let lines = lexed_lines(&["uint32_t sub_1000(uint32_t arm_r0) {", "}"]);
            let (_, summary) = shown_lines(&set, &lines, true);
            let withheld = summary["signature"]["withheld"].as_str().unwrap();
            assert!(withheld.contains("one AAPCS32 core register"), "{withheld}");
            let (header, sum, reason) = arm_sum_in(&set, registers);
            assert_eq!(header, prototype);
            (sum, reason)
        };
        let (c, cpp, now) = (0x0c, 0x21, json!(debug::READER));
        let mine = "struct mine { double a; double b; double c; double d; };";
        let holds = "struct holds { struct four q; };";

        let own = "r0 d0 d1 d2 d3 d4";
        for (import, declared, ty) in [
            (None, mine, "mine"),
            (Some((c, now.clone())), "", "four"),
            (Some((c, now.clone())), holds, "holds"),
        ] {
            let (sum, _) = shown(import, declared, ty, own);
            assert_eq!(sum, "n + d0 + d1 + d2 + d3 + zw_bits64(x)", "{ty}");
        }
        for (language, reader, declared, ty) in [
            (cpp, now.clone(), "", "four"),
            (0, now.clone(), "", "four"),
            (c, Value::Null, "", "four"),
            (cpp, now, holds, "holds"),
        ] {
            let import = Some((language, reader));
            let (sum, reason) = shown(import, declared, ty, "r0 r1 d0");
            assert_eq!(sum, "r0 + r1 + d0", "{language:#x} {ty}");
            let open = "which parameter of the prototype each one is, is not known";
            assert!(reason.ends_with(open), "{reason}");
        }
    }

    /// Without a floating-point register in the text the code may pass a
    /// double in the core registers. Then only what is the same with hard
    /// and soft float has a name. A variadic function has no choice.
    #[test]
    fn aapcs32_without_a_floating_point_register_both_ways_have_to_agree() {
        let open = |names: &str| {
            format!(
                "the text uses {names}, which the header does not declare: which parameter of the prototype each one is, is not known"
            )
        };
        for (prototype, registers, sum, reason) in [
            (
                "int f(int a, double x)",
                "r0 r2 r3",
                "a + r2 + r3",
                open("r2, r3"),
            ),
            (
                "int f(double x, int a)",
                "r0 r1 r2",
                "r0 + r1 + r2",
                open("r0, r1, r2"),
            ),
            (
                "int f(double x, int a, ...)",
                "r0 r1 r2",
                "zw_bits64(x) + (zw_bits64(x) >> 0x20) + a",
                String::new(),
            ),
        ] {
            let (header, shown, said) = arm_sum("", prototype, registers);
            assert_eq!(header, prototype);
            assert_eq!(shown, sum, "{prototype}");
            assert_eq!(said, reason, "{prototype}");
        }
    }

    /// [`arm_sum`] in a file that says `float_abi` of its functions: the sum
    /// and the reason.
    fn arm_sum_with(float_abi: &str, prototype: &str, registers: &str) -> (String, String) {
        let (_, sum, reason) = arm_sum_in(&arm_set_with(float_abi, prototype), registers);
        (sum, reason)
    }

    fn arm_set_with(float_abi: &str, prototype: &str) -> AnnotationSet {
        let mut set = arm_set("struct pair { double x; double y; };", prototype);
        let config = set.get(store::CONFIG, store::CONFIG_KEY).unwrap();
        let mut config = config.value.clone();
        config[store::FLOAT_ABI] = json!(float_abi);
        set.insert_for_tests(store::CONFIG, store::CONFIG_KEY, entry(config));
        set
    }

    const HALVES: &str = "zw_bits64(x) + (zw_bits64(x) >> 0x20) + a";

    fn not_known(names: &str) -> String {
        format!(
            "the text uses {names}, which the header does not declare: which parameter of the prototype each one is, is not known"
        )
    }

    /// In a hard float file a `double` takes no core register, also when the
    /// code has no use for it.
    #[test]
    fn aapcs32_names_of_a_hard_float_file() {
        let shown = |prototype, registers| arm_sum_with("hard", prototype, registers);
        let named = |sum: &str| (sum.to_owned(), String::new());
        assert_eq!(shown("int f(double x, int a)", "r0"), named("a"));
        let prototype = "int f(int a, double x, int b)";
        assert_eq!(shown(prototype, "r0 r1"), named("a + b"));
        // Its two `double`s come back in d0 and d1.
        assert_eq!(shown("struct pair f(int a)", "r0"), named("a"));
    }

    #[test]
    fn aapcs32_names_of_a_soft_float_file() {
        let shown = |prototype, registers| arm_sum_with("soft", prototype, registers);
        let (sum, reason) = shown("int f(double x, int a)", "r0 r1 r2");
        assert_eq!((&*sum, &*reason), (HALVES, ""));
        let (sum, reason) = shown("int f(float x, int a)", "r1");
        assert_eq!((&*sum, &*reason), ("a", ""));
        let (sum, reason) = shown("int f(float x, int a)", "r0 r1");
        assert_eq!((&*sum, &*reason), ("zw_bits32(x) + a", ""));
        // The address of the result is in r0.
        let (sum, reason) = shown("struct pair f(int a)", "r0 r1");
        assert_eq!(sum, format!("(char*){RESULT_ADDRESS} + a"));
        assert_eq!(reason, "");
    }

    /// Neither a file that says nothing (`arm_sum`) nor one with a word this
    /// version does not know.
    #[test]
    fn aapcs32_names_of_a_file_that_does_not_say_its_float_abi() {
        let prototype = "int f(double x, int a)";
        let (_, sum, reason) = arm_sum("", prototype, "r0");
        assert_eq!((sum, reason), ("r0".to_owned(), not_known("r0")));
        let (sum, reason) = arm_sum_with("other", prototype, "r0");
        assert_eq!((sum, reason), ("r0".to_owned(), not_known("r0")));
    }

    /// What 0.2.4 stored for every ARM file has no word about it. That is not
    /// known, and never soft float.
    #[test]
    fn aapcs32_a_store_of_0_2_4_does_not_say_the_float_abi() {
        let prototype = "int f(double x, int a)";
        let mut set = arm_set("", prototype);
        let stored = json!({
            "abi": "aapcs32",
            "architecture": "arm",
            "format": "elf",
            "platform": "posix",
        });
        set.insert_for_tests(store::CONFIG, store::CONFIG_KEY, entry(stored));
        assert_eq!(store::hard_float_of(&set), None);
        let (_, sum, reason) = arm_sum_in(&set, "r0");
        assert_eq!((sum, reason), ("r0".to_owned(), not_known("r0")));
        let (_, soft) = arm_sum_with("soft", prototype, "r0");
        assert_ne!(soft, not_known("r0"));
    }

    /// A variadic function gets a `double` in core registers in every file.
    #[test]
    fn aapcs32_names_of_a_variadic_function_by_file() {
        for float_abi in ["hard", "soft"] {
            let prototype = "int f(double x, int a, ...)";
            let (sum, reason) = arm_sum_with(float_abi, prototype, "r0 r1 r2");
            assert_eq!((&*sum, &*reason), (HALVES, ""), "{float_abi}");
        }
    }

    /// An attribute in the source can give one function the other
    /// convention. Where its registers show that, both can be, as in a file
    /// that says nothing.
    #[test]
    fn aapcs32_code_that_does_not_fit_what_its_file_says() {
        let prototype = "int f(double x, int a)";
        let (sum, reason) = arm_sum_with("hard", prototype, "r0 r1 r2");
        assert_eq!(sum, "r0 + r1 + r2");
        assert_eq!(reason, not_known("r0, r1, r2"));
        let (sum, reason) = arm_sum_with("soft", prototype, "r0 d0");
        assert_eq!(sum, "r0 + zw_bits64(x)");
        assert_eq!(reason, not_known("r0"));
        // The helpers of the run-time ABI get theirs in core registers in
        // every file.
        let prototype = "int __aeabi_f(double x, int a)";
        let (sum, reason) = arm_sum_with("hard", prototype, "r0");
        assert_eq!((sum, reason), ("r0".to_owned(), not_known("r0")));
    }

    /// An import stores what the file says.
    #[test]
    fn aapcs32_the_float_abi_of_the_file_is_stored() {
        for hard_float in [Some(true), Some(false), None] {
            let target = crate::types::tools::Target {
                format: "elf".to_owned(),
                architecture: "arm".to_owned(),
                abi: Abi::AAPCS32,
                platform: Platform::Posix,
                hard_float,
                path: std::path::PathBuf::new(),
                layout: None,
            };
            let mut set = AnnotationSet::default();
            set.insert_for_tests(store::CONFIG, store::CONFIG_KEY, entry(target.config()));
            assert_eq!(store::hard_float_of(&set), hard_float);
            assert!(store::config_of(&set).is_some());
        }
    }

    /// The register a debug file states at the entry decides, also behind a
    /// type that does not say how it is passed. One that contradicts the
    /// order leaves the names of the stated ones, and the reply says so.
    #[test]
    fn aapcs32_a_stated_register_comes_before_the_order() {
        let int = "base 4 signed int";
        let place =
            |register: Option<&str>| register.map_or(Value::Null, |r| json!({"entry_register": r}));
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r1, uint32_t arm_r2) {",
            "    return arm_r0 + arm_r1 + arm_r2;",
            "}",
        ]);
        let shown = |params: [(&str, &str, Option<&str>); 3]| {
            let params = params.map(|(name, ty, register)| {
                json!({"name": name, "type": ty, "location": place(register)})
            });
            let row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": int, "params": params,
            });
            let (shown, summary) = shown_lines(&pdb_set("elf", "arm", row), &lines, true);
            assert!(shown[0].starts_with("int f("), "{}", shown[0]);
            let reason = summary["signature"]["header_partial"].as_str();
            (
                names(shown[1].trim()),
                reason.unwrap_or_default().to_owned(),
            )
        };
        let (sum, reason) = shown([
            ("a", int, Some("r0")),
            ("b", int, None),
            ("c", int, Some("r2")),
        ]);
        assert_eq!(sum, "return a + b + c;");
        assert_eq!(reason, "");
        // Nothing is known of `odd`; `c` is where the file states it.
        let (sum, reason) = shown([
            ("a", int, None),
            ("odd", "struct odd", None),
            ("c", int, Some("r2")),
        ]);
        assert_eq!(sum, "return a + arm_r1 + c;");
        assert!(
            reason.starts_with("the text uses arm_r1, which the header does not declare"),
            "{reason}"
        );
        let (sum, reason) = shown([("a", int, Some("r1")), ("b", int, None), ("c", int, None)]);
        assert_eq!(sum, "return arm_r0 + a + arm_r2;");
        assert!(reason.ends_with(STATED_PLACES), "{reason}");
    }

    /// The halves of eight bytes in two core registers, and the bits of a
    /// `float` in one, have the name of the parameter wherever the text reads
    /// them.
    #[test]
    fn aapcs32_the_text_takes_the_words_out_of_a_number() {
        let pair = "arm_r2 | ((uint64_t)arm_r3 << 0x20)";
        let shown = |ty: &str, statement: &str| {
            let lines = lexed_lines(&[
                "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r2, uint32_t arm_r3) {",
                &format!("    {statement}"),
                "    return arm_r0;",
                "}",
            ]);
            let set = arm_set_with("soft", &format!("int f(int a, {ty} n)"));
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("int f(int a, {ty} n) {{"));
            let reason = &summary["signature"]["header_partial"];
            assert!(reason.is_null(), "{statement}: {reason}");
            shown[1].trim().to_owned()
        };
        for (ty, statement, expected) in [
            (
                "long long",
                "sub_2000(arm_r3, arm_r2);".to_owned(),
                "sub_2000((uint32_t)(n >> 0x20), (uint32_t)n);",
            ),
            (
                "double",
                "sub_2000(arm_r2, arm_r3);".to_owned(),
                "sub_2000((uint32_t)zw_bits64(n), (uint32_t)(zw_bits64(n) >> 0x20));",
            ),
            // Both together are the number.
            (
                "long long",
                format!("uint64_t v1 = {pair};"),
                "uint64_t v1 = n;",
            ),
            (
                "long long",
                format!("if ({pair}) return 1;"),
                "if ((uint64_t)n) return 1;",
            ),
            (
                "unsigned long long",
                format!("uint64_t v1 = {pair};"),
                "uint64_t v1 = n;",
            ),
            (
                "double",
                format!("uint64_t v1 = {pair};"),
                "uint64_t v1 = zw_bits64(n);",
            ),
            (
                "double",
                format!("sub_2000(1, {pair}, 2);"),
                "sub_2000(1, zw_bits64(n), 2);",
            ),
            // Not where another operator takes one of them.
            (
                "long long",
                format!("uint64_t v1 = {pair} + 1;"),
                "uint64_t v1 = (uint32_t)n | ((uint64_t)(uint32_t)(n >> 0x20) << 0x20) + 1;",
            ),
            (
                "long long",
                format!("uint64_t v1 = 1 + {pair};"),
                "uint64_t v1 = 1 + (uint32_t)n | ((uint64_t)(uint32_t)(n >> 0x20) << 0x20);",
            ),
        ] {
            assert_eq!(shown(ty, &statement), expected, "{ty}");
        }
    }

    /// A register that the text writes, takes the address of or reads
    /// through is no half of a number any more, and one that has a name of
    /// its own keeps it: then neither half gets one, and the answer says so.
    #[test]
    fn aapcs32_a_word_that_is_more_than_read_keeps_its_register() {
        let shown = |second: &str, statement: &str| {
            let header = format!("uint32_t sub_1000(uint32_t arm_r0, {second} arm_r1) {{");
            let body = format!("    {statement}");
            let texts = [header.as_str(), &body, "    return arm_r0;", "}"];
            described_as("arm", INT32, &[("n", INT64)], &texts)
        };
        for (second, statement) in [
            ("uint32_t", "arm_r1 = arm_r0;"),
            ("uint32_t", "arm_r1 += arm_r0;"),
            ("uint32_t", "arm_r1 <<= 2;"),
            ("uint32_t", "arm_r1++;"),
            ("uint32_t", "sub_2000(&arm_r1);"),
            ("uint32_t *", "*arm_r1 = arm_r0;"),
            ("uint32_t *", "arm_r1[2] = arm_r0;"),
            ("uint8_t", "sub_2000(arm_r1);"),
        ] {
            let (lines, summary) = shown(second, statement);
            assert_eq!(names(lines[1].trim()), statement);
            assert_eq!(lines[2], "    return arm_r0;");
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            let expected = "the text uses arm_r0 for n, arm_r1 for n, and the header does not declare the register";
            assert_eq!(reason, expected, "{statement}");
            assert_eq!(summary["partial"], true);
        }
        for (second, statement, expected) in [
            // A comparison writes nothing.
            (
                "uint32_t",
                "if (arm_r1 == arm_r0) return 1;",
                "if ((uint32_t)(n >> 0x20) == (uint32_t)n) return 1;",
            ),
            (
                "uint32_t",
                "if (arm_r1 <= arm_r0) return 1;",
                "if ((uint32_t)(n >> 0x20) <= (uint32_t)n) return 1;",
            ),
            // The code takes the upper half for a signed number.
            (
                "int32_t",
                "if (arm_r1 < 0) return 1;",
                "if ((int32_t)(n >> 0x20) < 0) return 1;",
            ),
        ] {
            let (lines, summary) = shown(second, statement);
            assert_eq!(lines[1].trim(), expected);
            assert_eq!(lines[2], "    return (uint32_t)n;");
            assert!(summary["partial"].is_null(), "{summary}");
        }
    }

    /// The words have their names on a page of one line as in the whole
    /// text, and in an index the declared type rewrites.
    #[test]
    fn aapcs32_the_words_of_a_number_are_the_same_on_every_page() {
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t *arm_r0, uint32_t arm_r2, uint32_t arm_r3) {",
            "    *(uint32_t*)(arm_r0 + arm_r2) = arm_r3;",
            "    uint64_t v1 = arm_r2 | ((uint64_t)arm_r3 << 0x20);",
            "    return arm_r3;",
            "}",
        ]);
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": INT32,
            "params": [
                {"name": "to", "type": {"ptr": INT32, "size": 4}, "location": null},
                {"name": "n", "type": INT64, "location": null},
            ],
        });
        let set = || pdb_set("elf", "arm", row.clone());
        let (whole, summary) = shown_lines(&set(), &lines, true);
        assert_eq!(whole[0], "int f(int *to, long long n) {");
        assert!(whole[1].contains("(uint32_t)n"), "{}", whole[1]);
        assert!(whole[1].contains("(uint32_t)(n >> 0x20)"), "{}", whole[1]);
        assert!(whole.iter().all(|line| !line.contains("arm_")), "{whole:?}");
        assert!(summary["partial"].is_null(), "{summary}");
        for size in 1..lines.len() {
            for last_first in [false, true] {
                let (paged, _) = paged_lines(&set(), &lines, size, last_first);
                assert_eq!(paged, whole, "{size} lines, last first: {last_first}");
            }
        }
    }

    /// Without the prototype, or without a name in it, the text keeps the
    /// registers.
    #[test]
    fn aapcs32_words_have_no_name_where_the_parameter_has_none() {
        let texts = [
            "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r1) {",
            "    return arm_r0 + arm_r1;",
            "}",
        ];
        let (shown, summary) = described("arm", &[("", INT64)], &texts);
        assert_eq!(names(&shown[1]), "    return arm_r0 + arm_r1;");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.contains("arm_r0 for parameter 1"), "{reason}");

        // A name somebody gave the register comes first.
        let mut set = arm_set("", "int f(long long n)");
        let lines = lexed_lines(&texts);
        set.insert_for_tests(
            annotations::VARIABLE_NAME,
            &annotations::variable_key(0x1000, "arm_r0"),
            entry(json!({"name": "low"})),
        );
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert!(!shown[1].contains("(uint32_t)n"), "{}", shown[1]);
        assert_eq!(summary["partial"], true, "{shown:?}");
    }

    /// The text reads a field through `arm_r0`, and the prototype has a
    /// number there: the header stays, without a name in the text.
    #[test]
    fn aapcs32_a_type_that_does_not_fit_the_text_gives_no_names() {
        let mut set = arm_debug_signature("uint32_t f(uint32_t n)", true, false);
        let [header, _] = arm_word("arm_r0");
        let body = tokened(
            "    return arm_r0->field_0;",
            &[
                (11, 6, TokenKind::Param),
                (17, 2, TokenKind::Operator),
                (19, 7, TokenKind::Field),
            ],
        );
        let lines = [header, body];
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "uint32_t f(uint32_t n) {");
        assert_eq!(shown[1], lines[1].text);
        let reason = partial_reason(&summary).unwrap();
        assert!(reason.contains("the text uses arm_r0 for n,"), "{reason}");
        assert!(
            reason.contains("with the names of the prototype, the text reads field_0"),
            "{reason}"
        );
        // The prototype of a C++ function without its classes.
        let row = json!({
            "name": "N::f", "source": store::DEBUG_INFO, "return": "base 4 signed int",
            "params": [
                {"name": "by", "type": "struct vec3", "location": null},
                {"name": "n", "type": "base 4 signed int", "location": null},
            ],
        });
        set = pdb_set("elf", "arm", row);
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r1) {",
            "    return arm_r0 + arm_r1;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[1], lines[1].text);
        let reason = partial_reason(&summary).unwrap();
        assert!(
            reason.contains("arm_r0, arm_r1, which the header does not declare"),
            "{reason}"
        );
    }

    /// A name somebody gave to the register of the second parameter, which is
    /// the first integer: the header and the text have it.
    #[test]
    fn a_saved_name_behind_a_floating_point_parameter_is_in_the_header() {
        let mut set = signature_set("", "double f(double x, int n)");
        set.insert_for_tests(
            annotations::VARIABLE_NAME,
            &annotations::variable_key(0x1000, "rdi"),
            entry(json!({"name": "count"})),
        );
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi, uint64_t xmm0) {",
            "    return rdi + xmm0;",
            "}",
        ]);
        let (shown, _) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "double f(double x, uint64_t count) {");
    }

    /// The code uses fewer registers than the declaration of the function
    /// has parameters. `x1` is only handed on, behind a mark, and is no
    /// parameter of the code's header; the name still reaches it.
    #[test]
    fn a_declaration_with_unused_parameters_is_the_header() {
        let params = ["r", "seed", "more"].map(|name| (name, INT64));
        for (architecture, first, second) in [("aarch64", "x0", "x1"), ("x86_64", "rdi", "rsi")] {
            let header = format!("uint64_t sub_1000(uint64_t {first}) {{");
            let body =
                format!("    return sub_2000({first}, /*?*/ {second}) /* arguments inferred */;");
            let (shown, summary) = described(architecture, &params, &[&header, &body, "}"]);
            assert_eq!(
                shown[0],
                "double f(long long r, long long seed, long long more) {"
            );
            assert_eq!(
                names(&shown[1]),
                "    return sub_2000(r, /*?*/ seed) /* arguments inferred */;"
            );
            assert!(
                summary["signature"]["header_partial"].is_null(),
                "{summary}"
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }
    }

    /// The code takes registers the declaration has no parameter for. One it
    /// only hands on to calls with inferred arguments gets the mark; one it
    /// computes with contradicts the declaration, and the reply says so.
    #[test]
    fn a_declaration_with_fewer_parameters_than_the_code_uses_is_the_header() {
        let landau = [("x", DOUBLE)];
        let header = "uint64_t sub_1000(uint32_t arm_r0, uint32_t arm_r1, uint64_t arm_d0) {";
        let (shown, summary) = described(
            "arm",
            &landau,
            &[
                header,
                "    sub_2000(arm_r0, /*?*/ arm_r1, arm_d0) /* arguments inferred */;",
                "}",
            ],
        );
        assert_eq!(shown[0], "double f(double x) {");
        assert_eq!(
            shown[1],
            "    sub_2000(/*?*/ arm_r0, /*?*/ arm_r1, x) /* arguments inferred */;"
        );
        assert_eq!(
            summary["signature"]["header_partial"],
            "the text hands on arm_r0, arm_r1 to calls whose arguments are inferred; the prototype has no parameter there, and the calls may not take them"
        );
        assert_eq!(summary["partial"], true);

        // Without a floating-point register in the text, `x` can also be in
        // r0 and r1.
        let texts = [
            "uint64_t sub_1000(uint32_t arm_r0, uint32_t arm_r2) {",
            "    sub_2000(arm_r0, arm_r2) /* arguments inferred */;",
            "}",
        ];
        let (shown, summary) = described("arm", &landau, &texts);
        assert_eq!(
            shown[1],
            "    sub_2000(arm_r0, /*?*/ arm_r2) /* arguments inferred */;"
        );
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.starts_with("the text uses arm_r0, which the header does not declare: which parameter of the prototype each one is, is not known; the text hands on arm_r2 to"),
            "{reason}"
        );

        let texts = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t rdx) {",
            "    sub_2000(rsi, rdx) /* arguments inferred */;",
            "    return rdi + rsi;",
            "}",
        ];
        let (shown, summary) = described("x86_64", &[("n", INT64)], &texts);
        assert_eq!(shown[0], "double f(long long n) {");
        assert_eq!(
            shown[1],
            "    sub_2000(rsi, /*?*/ rdx) /* arguments inferred */;"
        );
        assert_eq!(names(&shown[2]), "    return n + rsi;");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.starts_with("the text uses rsi, which the header does not declare: the prototype has no parameter there; the text hands on rdx to calls"),
            "{reason}"
        );
        // One that somebody declared may not fit the function.
        let set = signature_set("", "uint64_t f(uint64_t n)");
        let (shown, _) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(
            shown[0],
            "uint64_t f(uint64_t n, uint64_t rsi, uint64_t rdx) {"
        );
    }

    /// The code's header marks a register the text only hands on. The
    /// declaration settles it: a parameter it has gets its name, and what is
    /// handed on beyond its parameters is no argument.
    #[test]
    fn a_declaration_decides_over_an_uncertain_parameter() {
        let header = "uint64_t sub_1000(uint64_t rdi, /*?*/ uint64_t rsi) {";
        let call = |rest: &str| {
            format!("    return sub_2000(rdi, /*?*/ rsi{rest}) /* arguments inferred */;")
        };
        let reason = |summary: &Value| summary["signature"]["header_partial"].clone();
        let both = [("a", INT64), ("b", INT64)];
        let (shown, summary) = described("x86_64", &both, &[header, &call(""), "}"]);
        assert_eq!(shown[0], "double f(long long a, long long b) {");
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a, /*?*/ b) /* arguments inferred */;"
        );
        assert!(reason(&summary).is_null(), "{summary}");

        // One behind it is none either: the registers follow each other.
        for rest in ["", ", /*?*/ v1", ", /*?*/ rsp - 0x18, /*?*/ 5"] {
            let (shown, summary) = described("x86_64", &both[..1], &[header, &call(rest), "}"]);
            assert_eq!(shown[0], "double f(long long a) {");
            assert_eq!(
                names(&shown[1]),
                "    return sub_2000(a) /* arguments inferred */;"
            );
            assert!(reason(&summary).is_null(), "{summary}");
            assert!(summary["partial"].is_null(), "{summary}");
            let removed = json!({
                "shown": "", "was": format!(", /*?*/ rsi{rest}"), "kind": "argument",
            });
            let rows = summary["substitutions"].as_array().unwrap();
            assert!(rows.contains(&removed), "{summary}");
        }
        // What does something stays, and so does an argument that is settled:
        // the reply says what the text hands on.
        for rest in [", /*?*/ sub_3000(1)", ", v1"] {
            let (shown, summary) = described("x86_64", &both[..1], &[header, &call(rest), "}"]);
            assert_eq!(
                names(&shown[1]),
                format!("    return sub_2000(a, /*?*/ rsi{rest}) /* arguments inferred */;")
            );
            let reason = reason(&summary);
            let reason = reason.as_str().unwrap_or_default();
            assert!(
                reason.contains("the text hands on rsi to calls"),
                "{summary}"
            );
        }
        // The copy GCC makes for some of the calls may have another parameter
        // there, and so may a function whose parameters it reordered.
        let copy = header.replace("sub_1000", "sub_1000_constprop_0");
        let mut line = lexed_lines(&[&copy, &call(""), "}"]);
        for token in &mut line[0].tokens {
            if token.kind == TokenKind::Function {
                token.entity = Some(EntityRef::Address { address: 0x1000 });
            }
        }
        let row = |reordered: bool| {
            let mut row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
                "params": [{"name": "a", "type": INT64, "location": {"entry_register": "rdi"}}],
            });
            if reordered {
                row[store::REORDERED] = json!(true);
            }
            pdb_set("elf", "x86_64", row)
        };
        let plain = lexed_lines(&[header, &call(""), "}"]);
        for (set, lines) in [(row(false), &line), (row(true), &plain)] {
            let (shown, summary) = shown_lines(&set, lines, true);
            assert!(shown[1].contains(", /*?*/ rsi)"), "{shown:?}");
            assert!(!reason(&summary).is_null(), "{shown:?} {summary}");
        }
        // A server answers the second question from what it has read.
        let set = row(false);
        for _ in 0..2 {
            let (shown, _) = shown_lines(&set, &plain, true);
            assert!(names(&shown[1]).contains("sub_2000(a)"), "{shown:?}");
        }

        // In 32-bit ARM code R1 can be a gap in front of eight bytes in R2
        // and R3.
        let texts = [
            "uint32_t sub_1000(uint32_t arm_r0, /*?*/ uint32_t arm_r1) {",
            "    return sub_2000(arm_r0, /*?*/ arm_r1, /*?*/ v1) /* arguments inferred */;",
            "}",
        ];
        let (shown, _) = described("arm", &[("a", "base 4 signed int")], &texts);
        assert!(shown[1].contains("/*?*/ arm_r1, /*?*/ v1)"), "{}", shown[1]);

        // A prototype of another tool leaves the mark in the header.
        let set = from_source(
            &signature_set("", "uint64_t f(uint64_t a)"),
            store::IMPORTED,
        );
        let (shown, _) = shown_lines(&set, &lexed_lines(&[header, &call(""), "}"]), true);
        assert_eq!(shown[0], "uint64_t f(uint64_t a, /*?*/ uint64_t rsi) {");
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a, /*?*/ rsi) /* arguments inferred */;"
        );
        // One that somebody declared decides as the debug information does.
        let set = signature_set("", "uint64_t f(uint64_t a)");
        let (shown, _) = shown_lines(&set, &lexed_lines(&[header, &call(""), "}"]), true);
        assert_eq!(shown[0], "uint64_t f(uint64_t a) {");
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a) /* arguments inferred */;"
        );
    }

    /// In 32-bit ARM code the calling standard says which register a
    /// parameter has, not the number of the parameters: a `long long` takes
    /// two.
    #[test]
    fn aapcs32_a_marked_parameter_is_what_its_register_holds() {
        let int = "base 4 signed int";
        let arm = |names: &str, body: &str, params: &[(&str, &str)]| {
            let header = format!("uint32_t sub_1000({names}) {{");
            let body = format!("    return {body};");
            let (shown, summary) = described("arm", params, &[&header, &body, "}"]);
            let reason = summary["signature"]["header_partial"].as_str();
            assert_eq!(reason.is_some(), summary["partial"] == true, "{summary}");
            (shown, reason.unwrap_or_default().to_owned())
        };
        let three = "uint32_t arm_r0, uint32_t arm_r1, /*?*/ uint32_t arm_r2";
        let call = "sub_2000(arm_r0, arm_r1, /*?*/ arm_r2) /* arguments inferred */";
        // The third register has the second parameter, and is not shown twice.
        let wide = [("a", INT64), ("b", int)];
        let (shown, reason) = arm(three, call, &wide);
        assert_eq!(shown[0], "double f(long long a, int b) {");
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a, (a >> 0x20), /*?*/ b) /* arguments inferred */;"
        );
        assert_eq!(reason, "");
        // One behind them all is no argument, and nothing is left open.
        let (shown, reason) = arm(three, call, &[("a", int), ("b", int)]);
        assert_eq!(shown[0], "double f(int a, int b) {");
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a, b) /* arguments inferred */;"
        );
        assert_eq!(reason, "");
        // The half of a parameter stays.
        let two = "uint32_t arm_r0, /*?*/ uint32_t arm_r1";
        let call = "sub_2000(arm_r0, /*?*/ arm_r1) /* arguments inferred */";
        let (shown, reason) = arm(two, call, &wide[..1]);
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(a, /*?*/ (a >> 0x20)) /* arguments inferred */;"
        );
        assert_eq!(reason, "");
        // The prototype does not fit what the text reads, so it may be that
        // of another function: it takes no argument away either.
        let (shown, reason) = arm(
            two,
            "arm_r0->field_0 + sub_2000(arm_r0, /*?*/ arm_r1) /* arguments inferred */",
            &[("a", int)],
        );
        assert!(shown[1].contains("(arm_r0, /*?*/ arm_r1)"), "{}", shown[1]);
        assert!(reason.contains("the text reads field_0"), "{reason}");
    }

    #[test]
    fn a_header_is_read_with_its_marks() {
        let line = tokened(
            "void f(/*?*/ uint32_t *a, uint64_t b, /*?*/ uint64_t c) {",
            &[
                (5, 1, TokenKind::Function),
                (23, 1, TokenKind::Param),
                (35, 1, TokenKind::Param),
                (53, 1, TokenKind::Param),
            ],
        );
        assert_eq!(
            header_parameter_type(&line, 23, 24),
            Some((13, "uint32_t *"))
        );
        let marked: Vec<bool> = line.tokens[1..]
            .iter()
            .map(|token| is_uncertain(&line.text, token.start as usize))
            .collect();
        assert_eq!(marked, [true, false, true]);
        let [_, a, b, c] = line.tokens.as_slice() else {
            unreachable!()
        };
        assert_eq!(without_parameters(&line, &[a, c]), "void f(uint64_t b) {");
        assert_eq!(without_parameters(&line, &[a, b, c]), "void f() {");
    }

    /// `f(void)` of an older import may stand for a function without a
    /// description, and a public symbol of a PDB is only a name.
    #[test]
    fn a_name_alone_does_not_decide_the_header() {
        let texts = [
            "uint64_t sub_1000(uint64_t rdi) {",
            "    *(uint64_t*)rdi = 1;",
            "    return rdi;",
            "}",
        ];
        let lines = lexed_lines(&texts);
        let row = |described: bool| {
            let mut row =
                json!({"name": "f", "source": store::DEBUG_INFO, "return": "void", "params": []});
            if described {
                row[store::DESCRIBED] = json!(true);
            }
            row
        };
        let show = |row| shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
        // The parameter only the code has stays, as before.
        let (shown, summary) = show(row(false));
        assert_eq!(shown[0], "void f(uint64_t rdi) {");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.contains("has 0 parameters"), "{reason}");
        let (shown, summary) = show(row(true));
        assert_eq!(shown[0], "void f(void) {");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.contains("the text uses rdi"), "{reason}");

        let mut public = pdb_row("f", "?f@@YAX_J@Z", "void", &[("", json!(null))]);
        public["public"] = json!(true);
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rcx, uint64_t rdx) {",
            "    return rcx + rdx;",
            "}",
        ]);
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", public), &lines, true);
        assert!(shown[0].ends_with("uint64_t rdx) {"), "{}", shown[0]);
    }

    /// A parameter that is called like something this program names itself:
    /// a local, a register, a loop counter. What the source says stays.
    #[test]
    fn a_name_of_the_source_moves_the_same_generated_one() {
        let params = [("op", INT64), ("v1", INT64), ("v2", INT64)];
        let texts = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t rdx) {",
            "    uint64_t v1 = rsi + rdi;",
            "    uint64_t v3 = v1;",
            "    return sub_2000(v1, rsi, rdx);",
            "}",
        ];
        let (shown, summary) = described("x86_64", &params, &texts);
        assert_eq!(
            shown.iter().map(|line| names(line)).collect::<Vec<_>>(),
            [
                "double f(long long op, long long v1, long long v2) {",
                "    uint64_t v1_2 = v1 + op;",
                "    uint64_t v3 = v1_2;",
                "    return sub_2000(v1_2, v1, v2);",
                "}",
            ]
        );
        let moved = json!({"shown": "v1_2", "was": "v1", "kind": "generated_name"});
        let rows = summary["substitutions"].as_array().unwrap();
        assert!(rows.contains(&moved), "{summary}");
        assert!(summary["partial"].is_null(), "{summary}");
        // The new name is one the text does not have.
        let mut more = texts;
        more[2] = "    uint64_t v1_2 = v1;";
        let (shown, _) = described("x86_64", &params, &more);
        assert_eq!(shown[2], "    uint64_t v1_2 = v1_3;");

        // `x2` of the code is the third argument, not the parameter `x2`.
        let (shown, _) = described(
            "aarch64",
            &[("x2", INT64), ("n", INT64)],
            &[
                "uint64_t sub_1000(uint64_t x0, uint64_t x1) {",
                "    return sub_2000(x0, x1, /*?*/ x2) /* arguments inferred */;",
                "}",
            ],
        );
        assert_eq!(
            names(&shown[1]),
            "    return sub_2000(x2, n, /*?*/ x2_2) /* arguments inferred */;"
        );

        // A loop counter has a number it can go back to.
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
            "params": [{"name": "i", "type": INT64, "location": null}],
        });
        let mut lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi) {",
            "    for (uint32_t i = 0; i < 4; i++) sub_2000(i, rdi);",
            "}",
        ]);
        let line = &mut lines[1];
        for token in &mut line.tokens {
            if token_text(&line.text, token) == Some("i") {
                token.entity = Some(EntityRef::Variable { id: 4 });
            }
        }
        let (shown, _) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
        assert_eq!(
            names(&shown[1]),
            "    for (uint32_t v4 = 0; v4 < 4; v4++) sub_2000(v4, i);"
        );
    }

    /// Somebody called a local `len`, and the source has a parameter `len`.
    /// The local gives way, unless the parameter was given another name.
    #[test]
    fn a_name_given_to_a_local_does_not_hide_a_parameter() {
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
            "params": [
                {"name": "buf", "type": INT64, "location": null},
                {"name": "len", "type": INT64, "location": null},
            ],
        });
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            "    uint64_t v1 = rsi + rdi;",
            "    return v1;",
            "}",
        ]);
        let mut set = pdb_set("elf", "x86_64", row);
        let mut name = |variable: &str, name: &str| {
            set.insert_for_tests(
                annotations::VARIABLE_NAME,
                &annotations::variable_key(0x1000, variable),
                entry(json!({"name": name, "pin": "b".repeat(64)})),
            );
            shown_lines(&set, &lines, true).0
        };
        let shown = name("v1", "len");
        assert_eq!(shown[0], "double f(long long buf, long long len) {");
        assert_eq!(names(&shown[1]), "    uint64_t len_2 = len + buf;");
        assert_eq!(shown[2], "    return len_2;");
        // The annotation layer prints the names nothing else has.
        let shown = name("rsi", "count");
        assert_eq!(shown[0], "double f(long long buf, long long count) {");
        assert_eq!(shown[2], "    return v1;");
    }

    /// The debug file names two stack slots alike: variables of two blocks,
    /// or a parameter and the slot the compiler keeps it in.
    #[test]
    fn two_stack_slots_never_share_a_name() {
        let show = |body: &[&str]| {
            let slot =
                |offset: i64, name: &str| json!({"offset": offset, "name": name, "type": INT32});
            let row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
                "params": [{"name": "n", "type": INT32, "location": null}],
                "slots": [slot(-0x1c, "retVal"), slot(-0x18, "retVal"), slot(-0x14, "n"), slot(-0x30, "n")],
            });
            let mut texts = vec!["uint64_t sub_1000(uint32_t rdi) {"];
            texts.extend(body);
            texts.push("}");
            let lines = lexed_lines(&texts);
            let (shown, summary) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
            assert!(summary["partial"].is_null(), "{summary}");
            shown[1..=body.len()].to_vec()
        };
        let shown = show(&[
            "    uint32_t local_18;",
            "    uint32_t local_1c;",
            "    local_18 = 1;",
            "    local_1c = local_18;",
        ]);
        assert_eq!(
            shown,
            [
                "    uint32_t retVal;",
                "    uint32_t retVal_2;",
                "    retVal = 1;",
                "    retVal_2 = retVal;",
            ]
        );
        // One of them alone keeps its name.
        let shown = show(&["    uint32_t local_1c;", "    local_1c = 1;"]);
        assert_eq!(shown[1], "    retVal = 1;");

        // The slot of the parameter is the parameter while the register is
        // used for nothing else.
        let copy = [
            "    uint32_t local_14;",
            "    local_14 = rdi;",
            "    local_14 = local_14 + 1;",
        ];
        let shown = show(&copy);
        assert_eq!(shown[..2], ["", ""]);
        assert_eq!(names(&shown[2]), "    n = n + 1;");
        let shown = show(&[copy[0], copy[1], copy[2], "    sub_2000(rdi, local_14);"]);
        assert_eq!(names(&shown[1]), "    n_2 = n;");
        assert_eq!(names(&shown[3]), "    sub_2000(n, n_2);");
        // A variable of an inner block, although called like the parameter.
        let shown = show(&[
            "    uint32_t local_30;",
            "    local_30 = 7;",
            "    sub_2000(local_30, rdi);",
        ]);
        assert_eq!(shown[1], "    n_2 = 7;");
        assert_eq!(names(&shown[2]), "    sub_2000(n_2, n);");
    }

    /// The code has only the address of an object the source declares. Its
    /// declaration stands in front of the first line, whose number stays.
    #[test]
    fn an_object_of_the_frame_the_text_names_is_declared() {
        let slot =
            |offset: i64, name: &str, ty: &str| json!({"offset": offset, "name": name, "type": ty});
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": INT32,
            "params": [{"name": "n", "type": INT32, "location": null}],
            "slots": [
                slot(-0x48, "ar", "struct vec3"), slot(-0x14, "n", INT32),
                slot(-0x1c, "count", INT32), slot(-0x28, "unused", INT32),
            ],
        });
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t rdi) {",
            "    uint32_t local_1c;",
            "    if (sub_2000(rdi, rsp - 0x48, rsp - 0x14) == 0) {",
            "        return 0;",
            "    }",
            "    local_1c = 1;",
            "    return sub_3000(rsp - 0x48, rsp - 0x1c);",
            "}",
        ]);
        let (shown, _) = shown_lines(&pdb_set("elf", "x86_64", row.clone()), &lines, true);
        assert_eq!(
            shown,
            [
                "int f(int n) {",
                "    struct vec3 ar; int n_2; uint32_t count;",
                "    if (sub_2000((uint32_t)n, &ar, &n_2) == 0) {",
                "        return 0;",
                "    }",
                "    count = 1;",
                "    return sub_3000(&ar, &count);",
                "}",
            ]
        );
        // The first line is left out: the slot is the parameter.
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t rdi) {",
            "    uint32_t local_14;",
            "    local_14 = rdi;",
            "    return sub_3000(rsp - 0x48, local_14);",
            "}",
        ]);
        let (shown, _) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
        assert_eq!(
            shown[1..4],
            [
                "    struct vec3 ar;",
                "",
                "    return sub_3000(&ar, (uint32_t)n);"
            ]
        );
    }

    /// The declaration and the value that goes are on one line.
    #[test]
    fn an_object_is_declared_in_front_of_a_return_without_its_value() {
        let set = pdb_set(
            "elf",
            "x86_64",
            json!({
                "name": "f", "source": store::DEBUG_INFO, "return": "void",
                "params": [{"name": "n", "type": INT32, "location": null}],
                "slots": [{"offset": -0x48, "name": "ar", "type": "struct vec3"}],
            }),
        );
        for (text, expected) in [
            (
                "    return sub_3000(rsp - 0x48);",
                "    struct vec3 ar; sub_3000(&ar);",
            ),
            (
                "    return (uint64_t)sub_3000(rsp - 0x48) + 1;",
                "    struct vec3 ar; sub_3000(&ar);",
            ),
        ] {
            let lines = lexed_lines(&["uint64_t sub_1000(uint32_t rdi) {", text, "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown, ["void f(int n) {", expected, "}"], "{summary}");
            assert_eq!(summary["void_returns"]["count"], 1, "{summary}");
        }
    }

    /// Code without optimization copies a parameter to a slot of the stack
    /// first. The two are one variable where the text proves it.
    #[test]
    fn a_parameter_and_the_slot_it_is_kept_in_are_one_variable() {
        let slot = |offset: i64, name: &str, ty: &Value| json!({"offset": offset, "name": name, "type": ty});
        let shown_as = |header: &str, params: &[(&str, Value)], slots: Value, body: &[&str]| {
            let params = params.iter();
            let params: Vec<Value> = params
                .map(|(name, ty)| json!({"name": name, "type": ty, "location": null}))
                .collect();
            let row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
                "params": params, "slots": slots,
            });
            let mut texts = vec![header];
            texts.extend(body);
            texts.push("}");
            shown_lines(&pdb_set("elf", "x86_64", row), &lexed_lines(&texts), true)
        };
        let int = json!(INT32);
        let one = |body: &[&str]| {
            let slots = json!([slot(-0x14, "n", &int), slot(-0x18, "sum", &int)]);
            let header = "uint64_t sub_1000(uint32_t rdi) {";
            let (shown, summary) = shown_as(header, &[("n", int.clone())], slots, body);
            assert_eq!(shown[0], "double f(int n) {");
            assert_eq!(shown.len(), body.len() + 2);
            assert!(summary["partial"].is_null(), "{summary}");
            shown[1..=body.len()].to_vec()
        };
        // The other variable of the declaration stays, before and behind.
        for (declared, left) in [
            ("    uint32_t local_14, local_18;", "    uint32_t sum;"),
            ("    uint32_t local_18, local_14;", "    uint32_t sum;"),
        ] {
            let shown = one(&[
                declared,
                "    local_14 = rdi;",
                "    local_18 = local_14 >> 1;",
                "    if (local_14 > 5) local_14 = local_18;",
                "    return sub_2000(&local_14, rsp - 0x14);",
            ]);
            assert_eq!(
                shown,
                [
                    left,
                    "",
                    // The header says `int`, the code shifts without sign.
                    "    sum = (uint32_t)n >> 1;",
                    "    if ((uint32_t)n > 5) n = sum;",
                    "    return sub_2000(&n, &n);",
                ]
            );
        }

        // Two variables wherever the text does not prove that it is one.
        let copy = "    local_14 = rdi;";
        let declared = "    uint32_t local_14;";
        let two: [&[&str]; 7] = [
            // Used before.
            &[declared, "    sub_2000(local_14);", copy],
            // The copy can be made again.
            &[
                declared,
                "L1:",
                copy,
                "    local_14 = local_14 + 1;",
                "    goto L1;",
            ],
            // Made on one path only.
            &[
                declared,
                "    if (sub_3000()) {",
                "        local_14 = rdi;",
                "    }",
            ],
            // Not the whole value.
            &[declared, "    local_14 = (uint8_t)rdi;"],
            &[declared, "    local_14 = rdi + 1;"],
            // Another name for a part of it.
            &[declared, "    uint8_t local_12;", copy, "    local_12 = 0;"],
            // The register is used once more.
            &[declared, copy, "    sub_2000(rdi);"],
        ];
        for body in two {
            let shown = one(body).join("\n");
            assert!(shown.starts_with("    uint32_t n_2;"), "{shown}");
            assert!(shown.contains(" n_2 = "), "{shown}");
        }

        // A pointer: the text has the members of the declared type.
        let object = json!({"ptr": "struct Box", "size": 8});
        let (shown, summary) = shown_as(
            "uint64_t sub_1000(uint64_t rdi, uint32_t rsi) {",
            &[("box", object.clone()), ("n", int.clone())],
            json!([slot(-0x20, "box", &object), slot(-0x24, "n", &int)]),
            &[
                "    uint64_t local_20;",
                "    uint32_t local_24;",
                "    local_20 = rdi;",
                "    local_24 = rsi;",
                // The code has the result in xmm0.
                "    return /*double*/ *(uint64_t*)(local_20 + 8);",
            ],
        );
        assert_eq!(shown[0], "double f(struct Box *box, int n) {");
        assert_eq!(shown[1..5], ["", "", "", ""]);
        assert_eq!(names(&shown[5]), "    return zw_as_double(box->depth);");
        assert!(summary["partial"].is_null(), "{summary}");
        let row = json!({"shown": "", "was": "local_20 = rdi;", "kind": "home"});
        let rows = summary["substitutions"].as_array().unwrap();
        assert!(rows.contains(&row), "{summary}");
    }

    /// The header of another tool's prototype that does not show a
    /// parameter: its slot is a variable of its own.
    #[test]
    fn a_slot_is_no_parameter_of_a_header_without_it() {
        let texts = [
            "uint64_t sub_1000(uint32_t rdi, uint64_t rdx) {",
            "    uint32_t local_14;",
            "    local_14 = rdi;",
            "    return local_14 + rdx;",
            "}",
        ];
        let show = |source: &str| {
            let row = json!({
                "name": "f", "source": source, "return": DOUBLE,
                "params": [{"name": "n", "type": INT32, "location": null}],
                "slots": [{"offset": -0x14, "name": "n", "type": INT32}],
            });
            shown_lines(&pdb_set("elf", "x86_64", row), &lexed_lines(&texts), true).0
        };
        let shown = show(store::IMPORTED);
        assert_eq!(shown[0], "uint64_t f(uint32_t n, uint64_t rdx) {");
        assert_eq!(shown[1..3], ["    uint32_t n_2;", "    n_2 = n;"]);
        assert_eq!(shown[3], "    return n_2 + rdx;");
        let shown = show(store::DEBUG_INFO);
        assert_eq!(shown[0], "double f(int n) {");
        assert_eq!(shown[1..3], ["", ""]);
        assert_eq!(names(&shown[3]), "    return n + rdx;");
    }

    /// A file can say that thousands of slots have one name. The text is read
    /// once for the parameter's own slot and once for the names it has, and
    /// each number is looked at once.
    #[test]
    fn many_slots_with_one_name_are_looked_at_once() {
        const COUNT: usize = 3000;
        let slots: Vec<Value> = (1..=COUNT)
            .map(|n| json!({"offset": n as i64 * -8, "name": "n", "type": INT32}))
            .collect();
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
            "params": [{"name": "n", "type": INT32, "location": null}], "slots": slots,
        });
        let mut texts = vec!["uint64_t sub_1000(uint32_t rdi) {".to_owned()];
        for n in 1..=COUNT {
            texts.push(format!("    uint32_t local_{:x};", n * 8));
            texts.push(format!("    local_{:x} = rdi;", n * 8));
        }
        // One of the new names is there already.
        texts.extend(["    uint32_t n_7 = 0;".to_owned(), "}".to_owned()]);
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let lines = lexed_lines(&texts);
        let tokens = |lines: &[SourceLine]| -> usize { lines.iter().map(|l| l.tokens.len()).sum() };
        let (all, body) = (tokens(&lines), tokens(&lines[1..]));
        NAMES_PASSED.set(0);
        let (shown, _) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
        let passed = NAMES_PASSED.get();
        assert!(
            passed <= all + body + COUNT + 1,
            "{passed} for {all} tokens"
        );
        assert!(passed > COUNT, "{passed}");
        assert_eq!(shown[1], "    uint32_t n_2;");
        assert_eq!(names(&shown[2]), "    n_2 = n;");
        assert_eq!(names(&shown[12]), "    n_8 = n;");
        assert_eq!(
            names(&shown[2 * COUNT]),
            format!("    n_{} = n;", COUNT + 2)
        );
    }

    /// Neither name is this program's own, so both stay, and the reply says
    /// that they are two.
    #[test]
    fn a_parameter_called_like_a_function_the_text_calls_is_reported() {
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE,
            "params": [{"name": "read", "type": INT64, "location": null}],
        });
        let called = |name: &str| {
            json!({
                "name": name, "source": store::DEBUG_INFO, "return": DOUBLE,
                "params": [{"name": "n", "type": INT64, "location": null}],
            })
        };
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi) {",
            "    return sub_2000(rdi);",
            "}",
        ]);
        for (name, shared) in [("read", true), ("write", false)] {
            let mut set = pdb_set("elf", "x86_64", row.clone());
            let called = store::pack(called(name));
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(called));
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(names(&shown[1]), format!("    return {name}(read);"));
            assert_eq!(summary["partial"] == true, shared, "{summary}");
            let reason = partial_reason(&summary);
            assert_eq!(reason.is_some(), shared, "{reason:?}");
            if let Some(reason) = reason {
                assert_eq!(
                    reason,
                    "`read` names both a variable of this function and a function it uses"
                );
            }
        }
    }

    /// `if (f(n)) {` ends like a header, and is a call.
    #[test]
    fn a_call_of_itself_is_no_header() {
        let set = signature_set("", "uint64_t f(uint64_t n)");
        let lines = lexed_lines(&["    if (sub_1000(rdi)) {", "    }"]);
        for whole in [false, true] {
            let (shown, _) = shown_lines(&set, &lines, whole);
            assert_eq!(shown[0], "    if (f(n)) {");
        }
    }

    /// Only an argument of a call whose arguments are inferred is handed on.
    #[test]
    fn a_register_is_handed_on_only_as_an_inferred_argument() {
        for (text, handed_on) in [
            ("v1 = f(rsi) /* arguments inferred */;", true),
            ("v1 = f(1, /*?*/ rsi, 2) /* arguments inferred */;", true),
            ("v1 = f((uint32_t)rsi) /* arguments inferred */;", true),
            ("v1 = f(g(\"),\"), rsi) /* arguments inferred */;", true),
            ("v1 = f(rsi);", false),
            ("v1 = f(rsi + 1) /* arguments inferred */;", false),
            ("v1 = f(-rsi) /* arguments inferred */;", false),
            ("v1 = f(g(rsi)) /* arguments inferred */;", false),
            (
                "v1 = f(g(1) /* arguments inferred */, rsi) /* arguments inferred */;",
                true,
            ),
            (
                "v1 = f(rsi, g(1) /* arguments inferred */) /* arguments inferred */;",
                true,
            ),
            (
                "v1 = f(g(1) /* arguments inferred */ + rsi) /* arguments inferred */;",
                false,
            ),
            ("v1 = f((rsi)) /* arguments inferred */;", false),
            ("v1 = f((int)(rsi)) /* arguments inferred */;", false),
            ("v1 = f(rsi) /* arguments inferred */ /* open", true),
            ("v1 = f(1) /* open, rsi) /* arguments inferred", false),
            (")), rsi) /* arguments inferred */;", false),
            ("v1 = rsi + f(1) /* arguments inferred */;", false),
            ("*(uint64_t*)rsi = f(1) /* arguments inferred */;", false),
        ] {
            let start = text.find("rsi").unwrap();
            assert_eq!(
                whole_argument(text, &inferred_arguments(text), start, start + 3),
                handed_on,
                "{text}"
            );
        }
    }

    /// The prototype `params` (a type and the place the debug file states) of
    /// a function whose code has the parameters `code` and adds them up: the
    /// sum, and what the header does not say.
    fn sum_of(
        format: &str,
        architecture: &str,
        params: &[(&str, Value)],
        code: &[&str],
    ) -> (String, String) {
        let params: Vec<Value> = params
            .iter()
            .enumerate()
            .map(|(index, (ty, at))| json!({"name": format!("p{index}"), "type": ty, "location": at}))
            .collect();
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": INT64, "params": params,
        });
        let declared: Vec<String> = code.iter().map(|name| format!("uint64_t {name}")).collect();
        let lines = lexed_lines(&[
            &format!("uint64_t sub_1000({}) {{", declared.join(", ")),
            &format!("    return {};", code.join(" + ")),
            "}",
        ]);
        let set = pdb_set(format, architecture, row);
        let (shown, summary) = shown_lines(&set, &lines, true);
        let names: Vec<&str> = shown[0].split("p0").collect();
        assert_eq!(names.len(), 2, "{}", shown[0]);
        let sum = shown[1]
            .trim_start_matches("    return ")
            .trim_end_matches(';');
        let partial = &summary["signature"]["header_partial"];
        (
            self::names(sum),
            partial.as_str().unwrap_or_default().to_owned(),
        )
    }

    /// The seventh integer of a System V function, the ninth on AArch64 and
    /// the fifth parameter on Windows come on the stack. 0.2.4 marks zlib's
    /// `deflateInit2_` on x86-64 `complete` with `stack_8` for `version` and
    /// `stack_10` for `stream_size`, which nothing declares.
    #[test]
    fn a_parameter_on_the_stack_has_its_name_in_the_text() {
        const SYSV: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
        const ARM64: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
        const WINDOWS: [&str; 4] = ["rcx", "rdx", "r8", "r9"];
        let cfa = |offset: i64| json!({"base": "cfa", "offset": offset});
        let none = || Value::Null;
        let integers = |count: usize| vec![(INT64, none()); count];
        let named = |count: usize| {
            let names: Vec<String> = (0..count).map(|index| format!("p{index}")).collect();
            names.join(" + ")
        };
        let code = |registers: &[&'static str], words: &[&'static str]| [registers, words].concat();
        for (format, architecture, params, code, sum) in [
            (
                "elf",
                "x86_64",
                integers(8),
                code(&SYSV, &["stack_8", "stack_10"]),
                named(8),
            ),
            (
                "elf",
                "aarch64",
                integers(10),
                code(&ARM64, &["stack_0", "stack_8"]),
                named(10),
            ),
            (
                "pe",
                "x86_64",
                integers(6),
                code(&WINDOWS, &["stack_28", "stack_30"]),
                named(6),
            ),
            // A floating-point parameter takes a word only behind eight, and
            // on Windows always.
            (
                "elf",
                "x86_64",
                [integers(6), vec![(DOUBLE, none())], integers(1)].concat(),
                code(&SYSV, &["stack_8"]),
                "p0 + p1 + p2 + p3 + p4 + p5 + p7".to_owned(),
            ),
            (
                "pe",
                "x86_64",
                [integers(4), vec![(DOUBLE, none())], integers(1)].concat(),
                code(&WINDOWS, &["stack_30"]),
                "p0 + p1 + p2 + p3 + p5".to_owned(),
            ),
            // The debug file states the same places.
            (
                "elf",
                "x86_64",
                [integers(6), vec![(INT64, cfa(0)), (INT64, cfa(8))]].concat(),
                code(&SYSV, &["stack_8", "stack_10"]),
                named(8),
            ),
        ] {
            let shown = sum_of(format, architecture, &params, &code);
            assert_eq!(shown, (sum, String::new()), "{format} {architecture}");
        }
    }

    /// What the header does not declare is said, and no name is a guess.
    #[test]
    fn a_stack_word_without_a_name_is_said() {
        const SYSV: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
        let none = || Value::Null;
        let integers = |count: usize| vec![(INT64, none()); count];
        let nine = |ty| [vec![(DOUBLE, none()); 8], vec![(ty, none())]].concat();
        // The ninth floating-point parameter is on the stack.
        let floats = [integers(6), nine(DOUBLE), integers(1)].concat();
        let mut code = SYSV.to_vec();
        code.extend([
            "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
        ]);
        code.extend(["stack_8", "stack_10"]);
        let (sum, partial) = sum_of("elf", "x86_64", &floats, &code);
        // The others have a name, and the sum takes their bits.
        let bits: String = (6..14).map(|n| format!(" + zw_bits64(p{n})")).collect();
        let end = format!("+ p5{bits} + stack_8 + p15");
        assert!(sum.ends_with(&end), "{sum}");
        assert_eq!(
            partial,
            "the text uses stack_8, which the header does not declare: which parameter of the prototype each one is, is not known"
        );
        // Nobody knows where a class by value leaves the ones behind it.
        let classes = [integers(5), vec![("struct Box", none())], integers(2)].concat();
        let code = [&SYSV[..], &["stack_8", "stack_10"]].concat();
        let (sum, partial) = sum_of("elf", "x86_64", &classes, &code);
        assert!(sum.ends_with("p4 + r9 + stack_8 + stack_10"), "{sum}");
        assert!(
            partial.contains("uses r9, stack_8, stack_10, which"),
            "{partial}"
        );
        // So does a `long double`, which 0.2.5 does not place.
        let long = [vec![("base 16 float long double", none())], integers(7)].concat();
        let (_, partial) = sum_of("elf", "x86_64", &long, &code);
        assert!(partial.contains("is not known"), "{partial}");
    }

    /// A header with as many parameters as the code takes can still leave a
    /// register of the text undeclared, on every architecture. 0.2.4 marks
    /// `gzvprintf` of zlib on AArch64 `complete`, with `x2` for `va`.
    #[test]
    fn a_register_without_a_name_is_said_where_the_numbers_agree() {
        let params = [(INT64, Value::Null), ("struct vec3", Value::Null)];
        let (sum, partial) = sum_of("elf", "aarch64", &params, &["x0", "x1"]);
        assert_eq!(sum, "p0 + x1");
        assert_eq!(
            partial,
            "the text uses x1 for the address of p1, and the header does not declare the register"
        );
    }

    /// `float _Complex` comes in a vector register, so the integer behind it
    /// is the first one.
    #[test]
    fn a_complex_number_is_no_integer() {
        const COMPLEX: &str = "base 8 other complex float";
        let params = [(COMPLEX, Value::Null), (INT64, Value::Null)];
        let (sum, _) = sum_of("elf", "x86_64", &params, &["xmm0", "rdi"]);
        assert!(!sum.contains("p0"), "{sum}");
    }

    /// A line can hand on thousands of registers. It is read once for all of
    /// them, not once for each.
    #[test]
    fn a_line_is_read_once_for_the_registers_it_hands_on() {
        const COUNT: usize = 1000;
        let calls = "f(rsi, rdx) /* arguments inferred */ + ".repeat(COUNT);
        let body = format!("    return {calls}rdi;");
        let lines = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t rdx) {",
            &body,
            "}",
        ];
        CALLS_READ.set(0);
        let (shown, summary) = described("x86_64", &[("n", INT64)], &lines);
        assert_eq!(CALLS_READ.get(), 1);
        let marked = "f(/*?*/ rsi, /*?*/ rdx) /* arguments inferred */";
        assert_eq!(shown[1].matches(marked).count(), COUNT);
        assert!(partial_reason(&summary).is_some());
    }

    /// The header a named function keeps shows the declared type of a
    /// parameter whose members the text names: with the guessed structure
    /// beside them the text would contradict itself. A parameter without
    /// such a use keeps its type.
    #[test]
    fn a_kept_header_has_the_types_whose_members_the_text_names() {
        let set = signature_set(
            "struct State { uint64_t top; uint64_t ci; }; struct Load { uint64_t size; uint32_t kind; };",
            "void push(struct State *L, struct Load *from, struct State *other)",
        );
        let texts = [
            "struct s_1000_1 {",
            "    uint64_t field_0;",
            "    uint64_t field_8;",
            "};",
            "uint64_t push(struct s_1000_1 *rdi, uint32_t *rsi, uint64_t *rdx, uint64_t rcx) {",
            "    rdi->field_0 = rdi->field_8 + rcx;",
            "    sub_1180(*(uint64_t*)rsi);",
            "    sub_1180(rdx[1]);",
            "    return rsi[2];",
            "}",
        ];
        let mut lines = lexed_lines(&texts);
        let name = texts[4].find("push").unwrap() as u32;
        lines[4].tokens = vec![token(
            name,
            4,
            TokenKind::Function,
            Some(EntityRef::Address { address: 0x1000 }),
        )];
        for param in ["rdi", "rsi", "rdx", "rcx"] {
            let start = texts[4].find(param).unwrap() as u32;
            lines[4]
                .tokens
                .push(token(start, 3, TokenKind::Param, None));
        }
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[4],
            "uint64_t push(struct State *L, struct Load *from, uint64_t *other, uint64_t rcx) {"
        );
        assert_eq!(shown[5], "    L->top = L->ci + rcx;");
        assert_eq!(shown[6], "    sub_1180(from->size);");
        assert_eq!(shown[7], "    sub_1180(other[1]);");
        assert_eq!(shown[8], "    return from->kind;");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.contains("only L, from have the declared type"),
            "{reason}"
        );
        assert_eq!(summary["partial"], true);
    }

    const NODE: &str = "struct Node { int n; double d; struct Node *next; };";

    /// Every value is the one the stored text states, whatever the declared
    /// type makes of it in C, and on every page.
    #[test]
    fn a_declared_type_keeps_the_values_of_the_text() {
        let prototype = "uint64_t f(int n, unsigned m, struct Node *p)";
        let texts = [
            "struct s_1000_1 {",
            "    uint32_t field_0;",
            "    uint8_t pad_4[4];",
            "    uint64_t field_8;",
            "    uint64_t field_10;",
            "};",
            "uint64_t sub_1000(uint32_t rdi, uint32_t rsi, struct s_1000_1 *rdx) {",
            "    if (rdi < rsi) {",
            "        return rdi >> 4;",
            "    }",
            "    if (rdx->field_0 > 7) {",
            "        return rdx->field_8;",
            "    }",
            "    rdx->field_8 = 0;",
            "    sub_1180(rdx->field_10 + 8);",
            "    sub_1180(rdx->field_10 + 4);",
            "    rdx->field_0 = rsi >> 1;",
            "    return (int32_t)rdx->field_0;",
            "}",
        ];
        let (shown, summary) =
            shown_lines(&signature_set(NODE, prototype), &lexed_lines(&texts), true);
        assert_eq!(
            shown[6..],
            [
                "uint64_t f(int n, unsigned int m, struct Node *p) {",
                "    if ((uint32_t)n < m) {",
                "        return (uint32_t)n >> 4;",
                "    }",
                "    if ((uint32_t)p->n > 7) {",
                "        return *(uint64_t *)&p->d;",
                "    }",
                "    *(uint64_t *)&p->d = 0;",
                "    sub_1180(&p->next->d);",
                "    sub_1180((char*)p->next + 4);",
                "    p->n = m >> 1;",
                "    return (int32_t)p->n;",
                "}",
            ]
        );
        assert_eq!(partial_reason(&summary), None);
        assert_pages_show_the_whole(NODE, prototype, &texts);
    }

    /// A structure is copied as one number of its size, an address in
    /// arithmetic is a number, and a double leaves the function as it is.
    #[test]
    fn a_structure_an_address_and_a_double_keep_their_bytes() {
        let types = "struct Pair { double a, b; }; struct Two { struct Pair x, y; };";
        let texts = [
            "/*double*/ uint64_t sub_1000(uint64_t rdi) {",
            "    uint128_t v1 = *(uint128_t*)(rdi + 0x10);",
            "    *(uint128_t*)rdi = 0;",
            "    if (((rdi + 0x40 - (rdi + 8)) & 4) == 0) {",
            "        sub_1180((rdi + 8) & 0xfff0);",
            "    }",
            "    return /*double*/ *(uint64_t*)(rdi + 8);",
            "}",
        ];
        let prototype = "double f(struct Two *p)";
        let set = signature_set(types, prototype);
        let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(
            shown,
            [
                "double f(struct Two *p) {",
                "    uint128_t v1 = *(uint128_t *)&p->y;",
                "    *(uint128_t *)&p->x = 0;",
                "    if ((((uint64_t)p + 0x40 - ((uint64_t)p + 8)) & 4) == 0) {",
                "        sub_1180(((uint64_t)p + 8) & 0xfff0);",
                "    }",
                "    return /*double*/ p->x.b;",
                "}",
            ]
        );
        assert_eq!(partial_reason(&summary), None);
        assert_pages_show_the_whole(types, prototype, &texts);
    }

    /// The text returns the low part of a floating-point register as a whole
    /// number, which a declared `float` or `double` would convert.
    #[test]
    fn a_declared_floating_point_result_keeps_its_bits() {
        let types = "struct rec { double d; int n; };";
        let body = |header: &str, value: &str| {
            [
                format!("{header} sub_1000(uint64_t rdi) {{"),
                "    uint64_t v1 = sub_1180(rdi);".to_owned(),
                "    if (v1 == 0) return /*xmm0*/ 0;".to_owned(),
                format!("    return {value};"),
                "}".to_owned(),
            ]
        };
        for (header, value, prototype, expected) in [
            (
                "/*float*/ uint32_t",
                "/*float*/ *(uint32_t*)(rdi + 8)",
                "float f(struct rec *p)",
                "    return zw_as_float((uint32_t)p->n);",
            ),
            (
                "/*double*/ uint64_t",
                "/*double*/ v1",
                "double f(struct rec *p)",
                "    return zw_as_double(v1);",
            ),
            (
                "/*double*/ uint64_t",
                "/*double*/ *(uint64_t*)rdi",
                "double f(struct rec *p)",
                "    return /*double*/ p->d;",
            ),
        ] {
            let set = signature_set(types, prototype);
            let texts = body(header, value);
            let texts = texts.each_ref().map(String::as_str);
            let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
            assert_eq!(shown[0], format!("{prototype} {{"));
            assert_eq!(shown[2], "    if (v1 == 0) return /*xmm0*/ 0;");
            assert_eq!(shown[3], expected, "{summary}");
            assert_eq!(partial_reason(&summary), None);
            assert_pages_show_the_whole(types, prototype, &texts);
        }
        // What the text returns is in `rax`, the result in `xmm0`.
        let set = signature_set(types, "double f(struct rec *p)");
        let texts = body("uint64_t", "v1");
        let texts = texts.each_ref().map(String::as_str);
        let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(shown[3], "    return v1;");
        assert!(summary["partial"].as_bool().unwrap(), "{summary}");
        let reason = partial_reason(&summary).unwrap();
        assert!(reason.contains("not known to hold it"), "{reason}");
    }

    /// `ptr 8 T` for a pointer, which the store writes as an object.
    fn stored_type(text: &str) -> Value {
        match text.strip_prefix("ptr 8 ") {
            Some(to) => json!({"ptr": stored_type(to), "size": 8}),
            None => json!(text),
        }
    }

    const HERMITE: [(&str, &str); 3] = [
        ("nmax", "base 4 signed int"),
        ("x", DOUBLE),
        ("result_array", "ptr 8 base 8 float double"),
    ];

    /// The parameters of each kind are counted apart. The number is shown
    /// where the text copies it, and its bits where it works with them.
    #[test]
    fn a_floating_point_parameter_has_the_name_of_its_kind() {
        let texts = [
            "/*double*/ uint64_t sub_1000(uint32_t rdi, uint64_t *rsi, uint128_t xmm0) {",
            "    rsi[1] = (uint64_t)xmm0;",
            "    uint128_t v1 = xmm0 & v2;",
            "    if (rdi == 0) return /*double*/ (uint64_t)xmm0;",
            "    return sub_2000(rdi, rsi, /*double*/ (uint64_t)xmm0) /* arguments inferred */;",
            "}",
        ];
        let (shown, summary) = described("x86_64", &HERMITE, &texts);
        let shown: Vec<String> = shown.iter().map(|line| names(line)).collect();
        assert_eq!(
            shown,
            [
                "double f(int nmax, double x, double *result_array) {",
                "    result_array[1] = x;",
                "    uint128_t v1 = zw_bits64(x) & v2;",
                "    if (nmax == 0) return /*double*/ x;",
                "    return sub_2000(nmax, result_array, /*double*/ x) /* arguments inferred */;",
                "}",
            ],
            "{summary}"
        );
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// `sub_1000(rdi, xmm0, rsi)` calls `sub_2000`, which `callee` describes.
    fn calls_declared(texts: &[&str], callee: Value) -> (Vec<String>, Value) {
        let same = |ty: &str| json!({"qual": stored_type(ty), "const": true});
        let params = HERMITE.map(|(name, ty)| json!({"name": name, "type": same(ty)}));
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": INT32, "params": params,
        });
        let mut set = pdb_set("elf", "x86_64", row);
        let file = set.prefixed(store::DEBUG_FILE, "").next().unwrap().0[..16].to_owned();
        let mut callee = callee;
        callee["debug_file"] = json!(file);
        set.insert_for_tests(store::SIGNATURE, "0x2000", entry(store::pack(callee)));
        let (shown, summary) = shown_lines(&set, &lexed_lines(texts), true);
        (shown.iter().map(|line| names(line)).collect(), summary)
    }

    fn callee() -> Value {
        let at = |register: &str| json!({"entry_register": register});
        json!({
            "name": "g", "source": store::DEBUG_INFO, "return": INT32,
            "params": [
                {"name": "nmax", "type": INT32, "location": at("rdi")},
                {"name": "x", "type": DOUBLE, "location": at("xmm0")},
                {"name": "result", "type": stored_type(HERMITE[2].1), "location": at("rsi")},
            ],
        })
    }

    /// The code writes one byte of the register and passes all of it on:
    /// what the called function declares says how much of it counts.
    #[test]
    fn a_narrow_parameter_stays_one_where_the_rest_is_not_used() {
        let texts = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t *rsi, uint128_t xmm0) {",
            "    return sub_2000((rdi & 0xffffffffffffff00) | 1, rsi, /*double*/ (uint64_t)xmm0) /* arguments inferred */;",
            "}",
        ];
        for (ty, header) in [
            ("base 1 bool _Bool", "const int nmax"),
            (INT32, "const int nmax"),
            (INT64, "uint64_t nmax"),
        ] {
            let mut callee = callee();
            callee["params"][0]["type"] = json!(ty);
            let (shown, summary) = calls_declared(&texts, callee);
            let header = format!("int f({header}, const double x, double *const result_array) {{");
            assert_eq!(shown[0], header, "{ty}: {summary}");
            assert_eq!(summary["partial"].is_null(), ty != INT64, "{summary}");
        }
        // Nobody says what the called function takes.
        let texts = texts.map(|line| line.replace("sub_2000", "sub_3000"));
        let (shown, summary) = calls_declared(&texts.each_ref().map(String::as_str), callee());
        let header = "int f(const int nmax, const double x, double *const result_array) {";
        assert_eq!(shown[0], header, "{summary}");

        // The declared result cuts the rest off as well.
        for (result, header) in [
            (
                "base 2 unsigned unsigned short",
                "unsigned short f(unsigned short c) {",
            ),
            (INT32, "int f(uint64_t c) {"),
        ] {
            for statement in [
                "return (*(uint32_t*)0x5000 << 8) | rdi;",
                "return rdi | (*(uint32_t*)0x5000 << 8);",
                "if (*(uint32_t*)0x5004 != 0) return (*(uint32_t*)0x5000 << 8) | rdi;",
            ] {
                let row = json!({
                    "name": "f", "source": store::DEBUG_INFO, "return": result,
                    "params": [{"name": "c", "type": "base 2 unsigned unsigned short"}],
                });
                let texts = [
                    "uint64_t sub_1000(uint64_t rdi) {",
                    &format!("    {statement}"),
                    "}",
                ];
                let (shown, summary) =
                    shown_lines(&pdb_set("elf", "x86_64", row), &lexed_lines(&texts), true);
                assert_eq!(shown[0], header, "{statement}: {summary}");
            }
        }
    }

    const PASSED: [&str; 3] = [
        "uint64_t sub_1000(uint32_t rdi, uint64_t *rsi, /*?*/ uint64_t rdx, uint128_t xmm0) {",
        "    return sub_2000(rdi, rsi, /*?*/ rdx, /*double*/ (uint64_t)xmm0) /* arguments inferred */;",
        "}",
    ];

    /// The register behind the parameters is what an earlier caller left
    /// there: the prototype of the called function ends the list.
    #[test]
    fn a_call_passes_what_the_declaration_of_its_function_takes() {
        let (shown, summary) = calls_declared(&PASSED, callee());
        assert_eq!(
            shown,
            [
                "int f(const int nmax, const double x, double *const result_array) {",
                "    return g(nmax, /*double*/ x, result_array);",
                "}",
            ],
            "{summary}"
        );
        assert!(summary["partial"].is_null(), "{summary}");

        // The text has the number behind the integers, as this declaration.
        let mut row = callee();
        row["params"].as_array_mut().unwrap().swap(1, 2);
        let (shown, summary) = calls_declared(&PASSED, row);
        assert_eq!(
            shown[1], "    return g(nmax, result_array, /*double*/ x);",
            "{summary}"
        );

        // A header without the register, and a call for its effect alone.
        let texts = [
            "uint64_t sub_1000(uint32_t rdi, uint64_t *rsi) {",
            "    sub_2000(5, rsi, (uint64_t)rdi + 1, /*?*/ rcx, 7) /* arguments inferred */;",
            "    return sub_3000(rdi, /*?*/ rcx) /* arguments inferred */;",
            "}",
        ];
        let (shown, summary) = calls_declared(&texts, callee());
        assert_eq!(shown[1], "    g(5, result_array) /* arguments inferred */;");
        assert_eq!(
            shown[2], "    return sub_3000(nmax, /*?*/ rcx) /* arguments inferred */;",
            "{summary}"
        );
    }

    /// The registers do not say how the integers and the numbers follow each
    /// other. The declaration does, by the rules of each convention.
    #[test]
    fn a_call_has_its_arguments_in_the_declared_order() {
        const FLOAT: &str = "base 4 float float";
        let mixed = &[INT32, DOUBLE, INT32][..];
        let (list, declared) = (
            "v11, v12, /*double*/ v13",
            "sub_2000(v11, /*double*/ v13, v12);",
        );
        let same = |list: &str| format!("sub_2000({list}) /* arguments inferred */;");
        for (format, machine, float_abi, params, list, expected) in [
            ("elf", "x86_64", "", mixed, list, declared.to_owned()),
            ("macho", "x86_64", "", mixed, list, declared.to_owned()),
            ("elf", "aarch64", "", mixed, list, declared.to_owned()),
            ("macho", "aarch64", "", mixed, list, declared.to_owned()),
            ("pe", "aarch64", "", mixed, list, declared.to_owned()),
            // The place alone says which one it is: nothing moves.
            (
                "pe",
                "x86_64",
                "",
                mixed,
                "v11, /*double*/ v13, v12",
                declared.to_owned(),
            ),
            // The last `float` is in the half of d0 the first one left free.
            (
                "elf",
                "arm",
                "hard",
                &[FLOAT, INT32, DOUBLE, FLOAT][..],
                "v11, /*float*/ v12, /*float*/ v13, /*double*/ v14",
                "sub_2000(/*float*/ v12, v11, /*double*/ v14, /*float*/ v13);".to_owned(),
            ),
            // `gsl_interp_eval`: all four registers of the integers, and nothing
            // on the stack.
            (
                "elf",
                "arm",
                "hard",
                &[INT32, INT32, INT32, DOUBLE, INT32][..],
                "v11, v12, v13, v14, /*double*/ v16",
                "sub_2000(v11, v12, v13, /*double*/ v16, v14);".to_owned(),
            ),
            // Two words for the `double`.
            (
                "elf",
                "arm",
                "soft",
                &[DOUBLE, INT32][..],
                "v11, v12, v13",
                same("v11, v12, v13"),
            ),
            // All on the stack.
            (
                "elf",
                "i386",
                "",
                &[DOUBLE, INT32][..],
                "v11, v12, v13",
                same("v11, v12, v13"),
            ),
        ] {
            let row = |name: &str, params: &[&str]| {
                let params = params.iter().enumerate().map(|(index, ty)| {
                    let name = ["a", "b", "c", "d", "e"][index];
                    json!({"name": name, "type": ty, "location": null})
                });
                json!({
                    "name": name, "source": store::DECLARED, "return": INT32,
                    "params": params.collect::<Vec<_>>(), "described": true,
                })
            };
            // A new one for each way to ask: what a set has read, it keeps.
            let set = || {
                let mut set = pdb_set(format, machine, row("f", &[]));
                let config = set.get(store::CONFIG, store::CONFIG_KEY).unwrap();
                let mut config = config.value.clone();
                config[store::FLOAT_ABI] = json!(float_abi);
                set.insert_for_tests(store::CONFIG, store::CONFIG_KEY, entry(config));
                let callee = entry(store::pack(row("g", params)));
                set.insert_for_tests(store::SIGNATURE, "0x2000", callee);
                set
            };
            let call = format!("    v15 = {}", same(list));
            let lines = lexed_lines(&["uint32_t sub_1000() {", &call, "    return 0;", "}"]);
            let (shown, summary) = shown_lines(&set(), &lines, true);
            let expected = format!("    v15 = {}", expected.replace("sub_2000", "g"));
            assert_eq!(shown[1], expected, "{format} {machine} {summary}");
            for size in 1..4 {
                let (paged, _) = paged_lines(&set(), &lines, size, size == 2);
                assert_eq!(paged, shown, "{format} {machine}, {size} lines");
            }
        }
    }

    /// `gsl_sf_bessel_I1_scaled_e(&local_28)` where the declaration has a
    /// `double` as well: the text leaves out what the call passes.
    #[test]
    fn a_call_that_shows_less_than_its_function_takes_is_partial() {
        let texts = [
            "uint64_t sub_1000(uint32_t rdi, uint64_t *rsi) {",
            "    sub_2000(rdi, rsi) /* arguments inferred */;",
            "    sub_2000(5) /* arguments inferred */;",
            "    return sub_2000(5, rsi, /*double*/ v1) /* arguments inferred */;",
            "}",
        ];
        let (shown, summary) = calls_declared(&texts, callee());
        assert_eq!(
            shown[1..3],
            [
                "    g(nmax, result_array) /* arguments inferred */;",
                "    g(5) /* arguments inferred */;",
            ]
        );
        assert_eq!(summary["partial"], true);
        assert_eq!(summary["calls_short"]["count"], 2);
        assert_eq!(summary["calls_short"]["functions"], json!(["g"]));
        let reason = partial_reason(&summary).unwrap();
        assert_eq!(reason, format!("{CALLS_SHORT} (first: g)"));

        let texts = [texts[0], texts[3], texts[4]];
        let (_, summary) = calls_declared(&texts, callee());
        assert!(summary["calls_short"].is_null(), "{summary}");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// The decorated name of a C++ function has the types of its parameters.
    /// Two functions with other parameters that the linker folded into one
    /// have no prototype, and neither has a C name.
    #[test]
    fn a_decorated_name_states_what_a_call_passes() {
        let row = |name: &str, count: usize, decorated: bool| {
            let params = vec![("", json!(null)); count];
            let mut row = pdb_row(name, &format!("?{name}@@YA"), INT64, &params);
            row["public"] = json!(true);
            if decorated {
                row["prototype"] = json!(store::PROTOTYPE_DECORATED_NAME);
            }
            row
        };
        let shown = |callee: Value| {
            let mut set = pdb_set("pe", "x86_64", row("f", 2, true));
            let file = set.prefixed(store::DEBUG_FILE, "").next().unwrap().0[..16].to_owned();
            let mut callee = callee;
            callee["debug_file"] = json!(file);
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(store::pack(callee)));
            let lines = lexed_lines(&[
                "uint64_t sub_1000(uint64_t rcx, uint64_t rdx) {",
                "    return sub_2000(rcx, rdx, v1) /* arguments inferred */;",
                "}",
            ]);
            shown_lines(&set, &lines, true)
        };
        let (lines, summary) = shown(row("g", 2, true));
        assert_eq!(names(&lines[1]), "    return g(rcx, rdx);", "{summary}");
        assert!(summary["partial"].is_null(), "{summary}");
        let (lines, _) = shown(row("g", 2, false));
        let kept = "    return g(rcx, rdx, v1) /* arguments inferred */;";
        assert_eq!(names(&lines[1]), kept);
        // `struct DName UnDecorator::getScope(void)` gets the address of its
        // result in rcx.
        let mut class = row("g", 0, true);
        class["return"] = json!("struct DName");
        let (lines, _) = shown(class);
        assert_eq!(names(&lines[1]), kept);
        // The text passes three of four.
        let (lines, summary) = shown(row("g", 4, true));
        assert_eq!(names(&lines[1]), kept);
        assert_eq!(
            summary["calls_short"]["functions"],
            json!(["g"]),
            "{summary}"
        );
        assert_eq!(summary["partial"], true);
    }

    /// The declaration has another order than the registers. What the function
    /// does not take stands behind, and the remark stays.
    #[test]
    fn an_argument_too_many_stands_behind_the_declared_ones() {
        let texts = [
            "uint64_t sub_1000(uint32_t rdi, uint64_t *rsi) {",
            "    return sub_2000(rdi, rsi, sub_4000(), /*double*/ v1) /* arguments inferred */;",
            "}",
        ];
        let (shown, summary) = calls_declared(&texts, callee());
        assert_eq!(
            shown[1],
            "    return g(nmax, /*double*/ v1, result_array, /*?*/ sub_4000()) /* arguments inferred */;",
            "{summary}"
        );
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// `gsl_interp2d_eval_e`: one of the parameters comes on the stack, so the
    /// list cannot be written in the declared order. A structure hides the
    /// places, too.
    #[test]
    fn a_call_that_keeps_the_order_of_the_registers_is_partial() {
        const TWO: &str = "struct two { double re; double im; }; struct one { int a; };";
        let shown = |abi: &Abi, machine: &str, prototype: &str, list: &str| {
            let mut set = elf_signature_set(abi.clone(), machine, TWO, "int f(int a)");
            let resolver = store::SetResolver::new(&set);
            let (name, sig) = c::parse_prototype(prototype, abi, &resolver).unwrap();
            let value = store::signature_to_json(Some(&name), &sig, store::DECLARED);
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(value));
            let call = format!("    sub_2000({list}) /* arguments inferred */;");
            let lines = lexed_lines(&["uint32_t sub_1000() {", &call, "    return 0;", "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[1], call.replace("sub_2000", "g"), "{summary}");
            summary
        };
        let sysv =
            |prototype: &str, list: &str| shown(&Abi::SYSV_X86_64, "x86_64", prototype, list);
        const STACK: &str = "v1, v2, v3, v4, v5, v6, /*double*/ v7, /*?*/ v8";
        for (prototype, list) in [
            (
                "int g(int a, double x, int b, int c, int d, int e, int h, int i)",
                STACK,
            ),
            // The seventh integer comes behind the number.
            (
                "int g(int a, int b, int c, int d, int e, int h, int i, double x)",
                STACK,
            ),
            (
                "int g(struct two z, int a)",
                "v1, /*double*/ v2, /*double*/ v3",
            ),
        ] {
            let summary = sysv(prototype, list);
            assert_eq!(summary["partial"], true, "{prototype}: {summary}");
            assert_eq!(summary["calls_unordered"]["count"], 1, "{summary}");
            let functions = &summary["calls_unordered"]["functions"];
            assert_eq!(*functions, json!(["g"]), "{summary}");
            let reason = partial_reason(&summary).unwrap();
            assert_eq!(reason, format!("{CALLS_UNORDERED} (first: g)"));
        }
        for (prototype, list) in [
            // The list has the declared order.
            (
                "int g(int a, int b, int c, int d, int e, int h, double x, int i)",
                STACK,
            ),
            (
                "int g(int a, struct two z)",
                "v1, /*double*/ v2, /*double*/ v3",
            ),
            // What the text does not know, it says itself.
            (
                "int g(struct two z, int a)",
                "?, /*double*/ v2, /*double*/ v3",
            ),
            // Not known what comes first.
            (
                "int g(struct one s, double x, int a)",
                "v1, v2, /*double*/ v3",
            ),
        ] {
            let summary = sysv(prototype, list);
            assert!(summary["partial"].is_null(), "{prototype}: {summary}");
        }
        // The place decides on Windows.
        let summary = shown(
            &Abi::WIN64,
            "x86_64",
            "int g(double x, int a, int b, int c, int d)",
            "/*double*/ v1, v2, v3, v4",
        );
        assert!(summary["calls_unordered"].is_null(), "{summary}");
    }

    /// The function whose code never reads the register is passed nothing the
    /// text leaves out.
    #[test]
    fn a_call_that_leaves_out_what_the_code_does_not_read_is_whole() {
        use crate::strings::fixtures;

        let root = fixtures::Scratch::new("called-code");
        let mut text = [0xcc; 0x40];
        // Two functions: `lea eax, [rcx + 1]` and `lea eax, [rcx + rdx]`.
        text[0x20..0x24].copy_from_slice(&[0x8d, 0x41, 0x01, 0xc3]);
        text[0x30..0x34].copy_from_slice(&[0x8d, 0x04, 0x11, 0xc3]);
        let path = fixtures::write(&root.0, &fixtures::pe64_sections(&text, &[0; 16]));
        let snapshot = crate::store::snapshot_input(&path, &root.0, 4096).unwrap();

        let row = |name: &str| {
            let at = |register: &str| json!({"entry_register": register});
            json!({
                "name": name, "source": store::DEBUG_INFO, "return": INT32,
                "params": [
                    {"name": "a", "type": INT32, "location": at("rcx")},
                    {"name": "b", "type": INT32, "location": at("rdx")},
                ],
            })
        };
        let mut set = pdb_set("pe", "x86_64", row("f"));
        let file = set.prefixed(store::DEBUG_FILE, "").next().unwrap().0[..16].to_owned();
        for (name, address) in [("unread", "0x140001020"), ("read", "0x140001030")] {
            let mut row = row(name);
            row["debug_file"] = json!(file);
            set.insert_for_tests(store::SIGNATURE, address, entry(store::pack(row)));
        }
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t rcx, uint32_t rdx) {",
            "    sub_140001020(rcx) /* arguments inferred */;",
            "    return sub_140001030(rdx) /* arguments inferred */;",
            "}",
        ]);
        let artifact = "b".repeat(64);
        let functions = |id: &str| {
            let view = PinnedTypes {
                set: &set,
                entry: 0x1000,
                pins: (&artifact).into(),
                native_arm_names: false,
                code: Some((&root.0, id)),
            };
            view.apply(&lines, true).unwrap().summary["calls_short"].clone()
        };
        // Without the binary nothing is known, and that is not kept.
        assert_eq!(functions("nothing")["count"], 2);
        let short = functions(&snapshot.binary_id);
        assert_eq!(short["count"], 1, "{short}");
        assert_eq!(short["functions"], json!(["read"]));
    }

    /// Of 32-bit ARM code: what is behind the last word of the parameters,
    /// and only where no parameter can reach the stack.
    #[test]
    fn a_call_of_arm_code_passes_what_is_declared() {
        let texts = [
            "uint32_t sub_1000(uint32_t arm_r0, uint32_t arm_r1) {",
            "    sub_2000(arm_r1, 5, 6, arm_r0) /* arguments inferred */;",
            "    return arm_r0;",
            "}",
        ];
        const ALL: &str = "g(b, 5, 6, a) /* arguments inferred */";
        for (params, expected) in [
            (vec![], "g()"),
            (vec![INT32], "g(b)"),
            (vec![INT32; 3], "g(b, 5, 6)"),
            // It has the last two registers.
            (vec![INT32, INT64], ALL),
            // Where a `double` is depends on the file.
            (vec![DOUBLE], ALL),
        ] {
            let row = |name: &str, params: &[&str]| {
                let params = params.iter().enumerate().map(|(index, ty)| {
                    let at = json!({"entry_register": format!("r{index}")});
                    let name = ["a", "b", "c"][index];
                    json!({"name": name, "type": ty, "location": at})
                });
                json!({
                    "name": name, "source": store::DEBUG_INFO, "return": INT32,
                    "params": params.collect::<Vec<_>>(), "described": true,
                })
            };
            let mut set = pdb_set("elf", "arm", row("f", &[INT32, INT32]));
            let file = set.prefixed(store::DEBUG_FILE, "").next().unwrap().0[..16].to_owned();
            let mut callee = row("g", &params);
            if expected == ALL {
                // Somebody who declares a function names no registers.
                callee["source"] = json!(store::DECLARED);
                for param in callee["params"].as_array_mut().unwrap() {
                    param["location"] = json!(null);
                }
            }
            callee["debug_file"] = json!(file);
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(store::pack(callee)));
            let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
            // `(uint32_t)b`: what the text passes, for the declared `int`.
            assert_eq!(names(&shown[1]), format!("    {expected};"), "{summary}");
        }
    }

    /// An argument of eight bytes behind one word is in R2 and R3. A list that
    /// leaves R1 out has a sign at its comma; one without it ends at R2.
    #[test]
    fn three_words_are_a_whole_list_where_the_second_register_is_empty() {
        const PAIR: &str = "int g(int a, long long b)";
        const THREE: &str = "int g(int a, int b, long long c)";
        const STACK: &str = "int g(int a, int b, int c, long long d)";
        let cases = [
            (PAIR, "7, v1, v2", true, "7, v1, v2", false),
            (PAIR, "7, v1, v2", false, "7, v2", true),
            (PAIR, "7, v9, v1, v2", false, "7, v1, v2", false),
            (PAIR, "7, /*?*/ v9, v1, v2", false, "7, v1, v2", false),
            (PAIR, "7, /*?*/ v9, v1", false, "7, v1", true),
            (THREE, "7, v1, v2", true, "7, v1, v2", true),
            (THREE, "7, v1, v2", false, "7, v1, v2", true),
            (THREE, "7, v9, v1, v2", false, "7, v9, v1, v2", false),
            // Not each argument has a register: nothing is counted.
            (STACK, "7, v1, v2", true, "7, v1, v2", false),
            (STACK, "7, v1, v2", false, "7, v1, v2", false),
        ];
        // An old file may pass the argument in R1 and R2: nothing goes there.
        let old = [
            (PAIR, "7, v1, v2", true, "7, v1, v2", false),
            (PAIR, "7, v1, v2", false, "7, v1, v2", true),
            (PAIR, "7, v9, v1, v2", false, "7, v9, v1, v2", false),
        ];
        let cases = ["hard", "soft"].map(|file| cases.map(|case| (file, case)));
        let cases = cases
            .into_iter()
            .flatten()
            .chain(old.map(|case| ("", case)));
        for (file, (prototype, list, second_out, wanted, short)) in cases {
            let mut set = arm_set_with(file, "int f(int a)");
            let resolver = store::SetResolver::new(&set);
            let (name, sig) = c::parse_prototype(prototype, &Abi::AAPCS32, &resolver).unwrap();
            let value = store::signature_to_json(Some(&name), &sig, store::DECLARED);
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(value));
            let call = |list: &str| format!("({list}) /* arguments inferred */;");
            let text = format!("    sub_2000{}", call(list));
            let mut lines = lexed_lines(&["uint32_t sub_1000(uint32_t arm_r0) {", &text, "}"]);
            if second_out {
                let name = lines[1].tokens[0].clone();
                lines[1].tokens.push(Token {
                    start: text.find(',').unwrap() as u32,
                    len: 1,
                    kind: TokenKind::Punct,
                    entity: Some(EntityRef::Value { id: 7 }),
                    ..name
                });
            }
            let (shown, summary) = shown_lines(&set, &lines, true);
            let case = format!("{file} {prototype} ({list}) {second_out}: {summary}");
            assert!(shown[1].ends_with(&call(wanted)), "{case}: {}", shown[1]);
            assert_eq!(!summary["calls_short"].is_null(), short, "{case}");
        }
    }

    /// Four registers of integers and no number: what stands behind them goes,
    /// unless the rest of a structure can be on the stack.
    #[test]
    fn a_full_list_of_arm_code_ends_where_nothing_is_split() {
        const TWO: &str = "struct two { int a; int b; };";
        let call = |behind: &str| {
            format!("    sub_2000(arm_r0, 5, 6, 7{behind}) /* arguments inferred */;")
        };
        for (prototype, gone) in [
            ("int g(int a, int b, struct two c)", true),
            ("int g(int a, int b, int c, struct two d)", false),
        ] {
            let mut set = elf_signature_set(Abi::AAPCS32, "arm", TWO, "int f(int a)");
            let resolver = store::SetResolver::new(&set);
            let (name, sig) = c::parse_prototype(prototype, &Abi::AAPCS32, &resolver).unwrap();
            let value = store::signature_to_json(Some(&name), &sig, store::DECLARED);
            set.insert_for_tests(store::SIGNATURE, "0x2000", entry(value));
            let shown = |behind: &str| {
                let call = call(behind);
                let texts = ["uint32_t sub_1000(uint32_t arm_r0) {", &call, "}"];
                shown_lines(&set, &lexed_lines(&texts), true).0.remove(1)
            };
            let (with, without) = (shown(", /*double*/ v1"), shown(""));
            assert_eq!(with == without, gone, "{prototype}: {with}");
        }
    }

    /// `double gsl_rng_uniform(const gsl_rng *r)`: the text without types
    /// says that the function behind the pointer returns a whole number.
    #[test]
    fn a_tail_call_through_a_pointer_returns_the_declared_number() {
        for note in ["", "/*double*/ "] {
            let call = |result: &str, state: &str| {
                format!(
                    "    return {note}((({result} (*)())*(uint64_t*)({state} + 0x30))({state})); /* tail call */"
                )
            };
            let text = call("uint64_t", "rdi");
            let texts = ["uint64_t sub_1000(uint64_t rdi) {", &text, "}"];
            let (shown, summary) = described("x86_64", &[("state", INT64)], &texts);
            assert_eq!(names(&shown[1]), call("double", "state"));
            assert!(summary["partial"].is_null(), "{summary}");
        }
    }

    /// Nothing is taken away where the prototype does not say what the code
    /// of the function takes.
    #[test]
    fn a_call_keeps_its_arguments_without_a_certain_declaration() {
        let changed = |change: &dyn Fn(&mut Value)| {
            let mut row = callee();
            change(&mut row);
            row
        };
        for (what, row) in [
            ("variadic", changed(&|row| row["variadic"] = json!(true))),
            (
                "reordered",
                changed(&|row| row[store::REORDERED] = json!(true)),
            ),
            (
                "nocall",
                changed(&|row| row["calling_convention"] = json!("nocall")),
            ),
            ("rust", changed(&|row| row["language"] = json!("rust"))),
            ("go", changed(&|row| row["language"] = json!(store::GO))),
            ("forced", changed(&|row| row["forced"] = json!(true))),
            (
                "imported",
                changed(&|row| row["source"] = json!(store::IMPORTED)),
            ),
            (
                "not passed",
                changed(&|row| row["params"][0]["location"] = json!({"complex": NOT_PASSED})),
            ),
            (
                "another register",
                changed(&|row| {
                    row["params"][2]["location"] = json!({"entry_register": "rdx"});
                }),
            ),
            (
                "no symbol and no place",
                changed(&|row| row["params"][2]["location"] = json!(null)),
            ),
            (
                "a structure in registers",
                changed(&|row| row["params"][0]["type"] = json!("struct pair")),
            ),
        ] {
            let (shown, summary) = calls_declared(&PASSED, row);
            assert!(shown[1].contains("/*?*/ rdx"), "{what}: {}", shown[1]);
            assert_eq!(summary["partial"], true, "{what}: {summary}");
        }
        // A structure whose size nobody knows may be returned in memory, and
        // its address then takes the first register. That one is stated for a
        // parameter here.
        let row = changed(&|row| row["return"] = json!("struct unknown"));
        let (shown, summary) = calls_declared(&PASSED, row);
        assert_eq!(
            shown[1], "    return g(nmax, /*double*/ x, result_array);",
            "{summary}"
        );
        // Counted, the registers do not say whether it is there.
        for (result, settled) in [("struct unknown", false), (INT32, true)] {
            let row = changed(&|row| {
                row["return"] = json!(result);
                row["linkage_name"] = json!("sub_2000");
                for param in row["params"].as_array_mut().unwrap() {
                    param["location"] = json!(null);
                }
            });
            let (shown, summary) = calls_declared(&PASSED, row);
            assert_eq!(shown[1].contains("/*?*/ rdx"), !settled, "{shown:?}");
            assert_eq!(summary["partial"].is_null(), settled, "{summary}");
        }
        // Without a parameter the address is all that the call passes.
        for (result, called) in [
            ("struct unknown", "g(rsi) /* arguments inferred */;"),
            (INT32, "g();"),
        ] {
            let row = changed(&|row| {
                row["return"] = json!(result);
                row["params"] = json!([]);
                row["described"] = json!(true);
            });
            let texts = [
                "uint64_t sub_1000(uint32_t rdi, uint64_t *rsi) {",
                "    return sub_2000(rsi) /* arguments inferred */;",
                "}",
            ];
            let (shown, summary) = calls_declared(&texts, row);
            let called = called.replace("rsi", "result_array");
            assert_eq!(shown[1], format!("    return {called}"), "{summary}");
        }
        // `gz_skip.constprop.0` of zlib gets all that `gz_skip` declares: the
        // constant is in a function it has inlined.
        for (name, missing, settled) in [
            ("sub_2000_constprop_0", false, true),
            ("sub_2000_isra_0", false, true),
            ("sub_2000_part_0", false, true),
            ("sub_2000_isra_0", true, false),
            ("sub_2000_cold", false, false),
        ] {
            let row = changed(&|row| {
                if missing {
                    row["params"][2]["location"] = json!(null);
                }
            });
            let call = PASSED[1].replace("sub_2000", name);
            let (shown, summary) = calls_declared(&[PASSED[0], &call, PASSED[2]], row);
            assert_eq!(shown[1].contains("/*?*/ rdx"), !settled, "{shown:?}");
            assert_eq!(summary["partial"].is_null(), settled, "{name}: {summary}");
        }
        // GCC may leave some out of `g.constprop.0`. Those the copy takes stand
        // in the declared order, or the call is said to have another.
        for (name, order, unordered) in [
            ("sub_2000_constprop_0", &[0, 1, 2][..], true),
            ("sub_2000_constprop_0", &[0, 2, 1], false),
            // The one too many is no reason.
            ("sub_2000_constprop_0", &[0, 1], false),
            ("sub_2000_constprop_0", &[1, 0], true),
            ("sub_2000_isra_0", &[0, 1, 2], false),
        ] {
            let row = changed(&|row| {
                let declared = row["params"].clone();
                let mut params: Vec<Value> = order.iter().map(|&at| declared[at].clone()).collect();
                params.last_mut().unwrap()["location"] = json!(null);
                row["params"] = json!(params);
            });
            let call = PASSED[1].replace("sub_2000", name);
            let (_, summary) = calls_declared(&[PASSED[0], &call, PASSED[2]], row);
            let found = &summary["calls_unordered"];
            assert_eq!(found.is_object(), unordered, "{name}: {summary}");
            assert!(!unordered || summary["partial"] == true, "{summary}");
        }
        // Without a symbol of its own, any function may be a copy.
        let row = json!({"name": "g", "linkage_name": "_Z1gi"});
        for (name, own) in [
            ("g", true),
            ("_Z1gi", true),
            ("sub_2000", false),
            ("g.isra.0", false),
            ("h", false),
        ] {
            assert_eq!(own_symbol(&row, name), own, "{name}");
        }
        // The copy of a function has parameters of its own.
        for name in ["f_isra_0", "f.constprop.1", "g_part_0", "walk.cold"] {
            assert!(changes_parameters(name), "{name}");
        }
        for name in ["f", "sub_2000", "partial", "f_parts", "cold_start_"] {
            assert_eq!(changes_parameters(name), name == "cold_start_", "{name}");
        }
    }

    /// AArch64 calls its floating-point registers `v0` to `v7`. A text of an
    /// earlier version may have a variable of such a name.
    #[test]
    fn a_variable_called_like_a_register_is_no_parameter() {
        let texts = [
            "uint64_t sub_1000(uint64_t x0, uint128_t v0) {",
            "    uint64_t v1 = (uint64_t)v0 + x0;",
            "    return v1;",
            "}",
        ];
        let shown = |own: bool| {
            let mut lines = lexed_lines(&texts);
            for line in &mut lines {
                for token in &mut line.tokens {
                    let name = token_text(&line.text, token).unwrap();
                    if name == "v0" || !own && name == "v1" {
                        token.kind = TokenKind::Param;
                    }
                }
            }
            let params = [("a", DOUBLE), ("b", DOUBLE), ("n", INT64)];
            let params = params.map(|(name, ty)| json!({"name": name, "type": ty}));
            let row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": INT64, "params": params,
            });
            let (shown, _) = shown_lines(&pdb_set("elf", "aarch64", row), &lines, true);
            names(&shown[1])
        };
        assert_eq!(shown(true), "    uint64_t v1 = zw_bits64(a) + n;");
        assert_eq!(shown(false), "    uint64_t b = zw_bits64(a) + n;");
    }

    /// Only the value at the entry is the parameter: the text has another
    /// name for what the code writes to the register later. A register the
    /// prototype does not explain makes the answer partial, as one whose
    /// upper part the text reads does.
    #[test]
    fn a_floating_point_register_without_a_parameter_is_told() {
        let show = |params: &[(&str, &str)], header: &str, body: &str| {
            let (shown, summary) = described(
                "x86_64",
                params,
                &[&format!("uint64_t sub_1000({header}) {{"), body, "}"],
            );
            let reason = summary["signature"]["header_partial"].as_str();
            (shown, reason.unwrap_or_default().to_owned())
        };
        let one = [("x", DOUBLE)];
        let (shown, reason) = show(
            &one,
            "uint128_t xmm0",
            "    sub_2000(/*double*/ (uint64_t)xmm0, /*double*/ (uint64_t)v1, xmm0_2);",
        );
        assert_eq!(
            shown[1],
            "    sub_2000(/*double*/ x, /*double*/ (uint64_t)v1, xmm0_2);"
        );
        assert_eq!(reason, "");

        let (shown, reason) = show(
            &one,
            "uint128_t xmm0, uint128_t xmm1",
            "    sub_2000((uint64_t)xmm0 + (uint64_t)xmm1);",
        );
        assert_eq!(shown[1], "    sub_2000(zw_bits64(x) + (uint64_t)xmm1);");
        assert_eq!(
            reason,
            "the text uses xmm1, which the header does not declare: the prototype has no parameter there"
        );

        let (shown, reason) = show(
            &one,
            "uint128_t xmm0",
            "    *(uint64_t*)0x2000 = (uint64_t)(xmm0 >> 0x40);",
        );
        assert_eq!(shown[0], "double f(uint128_t x) {");
        assert_eq!(shown[1], "    *(uint64_t*)0x2000 = (uint64_t)(x >> 0x40);");
        assert_eq!(
            reason,
            "x is declared `double`, and the code uses more of its register, so the header shows `uint128_t`"
        );

        // A structure of two numbers comes in the same registers.
        let (shown, reason) = show(
            &[("p", "struct pair"), ("x", DOUBLE)],
            "uint128_t xmm0",
            "    sub_2000((uint64_t)xmm0);",
        );
        assert_eq!(shown[1], "    sub_2000((uint64_t)xmm0);");
        assert!(reason.starts_with("the text uses xmm0, "), "{reason}");
    }

    /// What DWARF states for the entry agrees with the order, or no
    /// floating-point register gets a name.
    #[test]
    fn a_stated_floating_point_register_is_compared_with_the_order() {
        let at = |register: &str| json!({"entry_register": register});
        const NAMED: &str = "double f(double a, double b) {";
        for (a, b, header, expected, open) in [
            (at("xmm0"), at("xmm1"), NAMED, "a, /*double*/ b", ""),
            (json!(null), json!(null), NAMED, "a, /*double*/ b", ""),
            // The header of the code stays: the one of the prototype would
            // leave the registers of the text undeclared.
            (
                at("xmm1"),
                at("xmm0"),
                "uint64_t f(uint128_t xmm0, uint128_t xmm1) {",
                "(uint64_t)xmm0, /*double*/ (uint64_t)xmm1",
                OTHER_REGISTER,
            ),
        ] {
            let params = [("a", a), ("b", b)]
                .map(|(name, at)| json!({"name": name, "type": DOUBLE, "location": at}));
            let row = json!({
                "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE, "params": params,
            });
            let lines = lexed_lines(&[
                "uint64_t sub_1000(uint128_t xmm0, uint128_t xmm1) {",
                "    return sub_2000(/*double*/ (uint64_t)xmm0, /*double*/ (uint64_t)xmm1);",
                "}",
            ]);
            let (shown, summary) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
            assert_eq!(shown[0], header);
            assert_eq!(
                shown[1],
                format!("    return sub_2000(/*double*/ {expected});")
            );
            let reason = summary["signature"]["header_partial"].as_str();
            assert!(reason.unwrap_or_default().starts_with(open), "{summary}");
            assert_eq!(reason.is_none(), open.is_empty(), "{summary}");
        }
    }

    /// Without optimization the parameter is copied to its place in the
    /// frame first, and the text works with that.
    #[test]
    fn a_floating_point_parameter_and_its_slot_are_one_variable() {
        let params = json!([{"name": "x", "type": DOUBLE}]);
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": DOUBLE, "params": params,
            "slots": [{"offset": -0x18, "name": "x", "type": DOUBLE}],
        });
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint128_t xmm0) {",
            "    uint64_t local_18;",
            "    local_18 = xmm0;",
            "    sub_2000(local_18 ^ 1);",
            "    return sub_3000(/*double*/ local_18);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&pdb_set("elf", "x86_64", row), &lines, true);
        assert_eq!(
            shown,
            [
                "double f(double x) {",
                "",
                "",
                "    sub_2000(zw_bits64(x) ^ 1);",
                "    return sub_3000(/*double*/ x);",
                "}",
            ],
            "{summary}"
        );
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// `long long f(int a)` of 32-bit ARM code has its result in r0 and r1.
    #[test]
    fn half_of_a_declared_result_makes_the_answer_partial() {
        let half = "the text returns fewer bits than the declared result has; the others are not shown (`return arm_r0 + 1`)";
        let none = "the declaration has a result, and the text returns none (`return`)";
        for (prototype, header, line, expected) in [
            ("long long f(int a)", "uint32_t", "return arm_r0 + 1;", half),
            ("double f(int a)", "uint32_t", "return arm_r0 + 1;", half),
            ("int f(int a)", "uint32_t", "return arm_r0 + 1;", ""),
            ("long long f(int a)", "uint32_t", "return sub_2000();", ""),
            (
                "long long f(int a)",
                "uint64_t",
                "return arm_r0 | (uint64_t)(arm_r0 >> 0x1f) << 0x20;",
                "",
            ),
            ("int f(int a)", "void", "if (arm_r0 == 0) return;", none),
            ("void f(int a)", "void", "if (arm_r0 == 0) return;", ""),
        ] {
            let set = arm_set("", prototype);
            let header = format!("{header} sub_1000(uint32_t arm_r0) {{");
            let lines = lexed_lines(&[&header, &format!("    {line}"), "}"]);
            let artifact = "b".repeat(64);
            let applied = PinnedTypes::select(&set, 0x1000, &artifact, || {
                Ok(crate::decompile::profile::before_arm32_call_arguments().id)
            });
            let summary = applied.unwrap().apply(&lines, true).unwrap().summary;
            let found = summary["signature"]["result_partial"].as_str();
            assert_eq!(found.unwrap_or(""), expected, "{prototype}: {summary}");
            assert_eq!(
                summary["partial"] == true,
                !expected.is_empty(),
                "{prototype}"
            );
        }
    }

    /// A structure of two `double`s is returned in D0 and D1 with hard float.
    /// The text has no form for it, and GSL's `gsl_complex_rect`, which hands
    /// its two parameters back, had no result at all.
    #[test]
    fn a_structure_in_registers_that_is_not_returned_is_missing() {
        let lines = lexed_lines(&[
            "void sub_1000(uint32_t arm_r0) {",
            "    if (arm_r0 == 0) return;",
            "    sub_2000();",
            "}",
        ]);
        let reason = |prototype| {
            let set = arm_set_with("hard", prototype);
            let (_, summary) = shown_lines(&set, &lines, true);
            let reason = summary["signature"]["result_partial"].as_str();
            assert_eq!(summary["partial"] == true, reason.is_some(), "{summary}");
            reason.map(str::to_owned)
        };
        let none = "the declaration has a result, and the text returns none (`return`)";
        assert_eq!(reason("struct pair f(int a)").as_deref(), Some(none));
        assert_eq!(reason("void f(int a)"), None);
    }

    /// The upper half of a register is no part of an `int`: a parameter whose
    /// upper half the code uses keeps the stored type, and the reply says so.
    #[test]
    fn a_parameter_wider_than_it_is_declared_keeps_the_stored_type() {
        let texts = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            "    sub_1180(rdi >> 0x20);",
            "    return rsi;",
            "}",
        ];
        let prototype = "uint64_t f(int n, int m)";
        let (shown, summary) =
            shown_lines(&signature_set("", prototype), &lexed_lines(&texts), true);
        assert_eq!(
            shown[..3],
            [
                "uint64_t f(uint64_t n, int m) {",
                "    sub_1180(n >> 0x20);",
                "    return m;",
            ]
        );
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.contains("n is declared `int`"), "{reason}");
        assert!(partial_reason(&summary).is_some());
        assert_pages_show_the_whole("", prototype, &texts);
    }

    /// So is one on the stack, by the header of the code and without one.
    #[test]
    fn a_parameter_on_the_stack_keeps_its_value() {
        let prototype =
            "uint64_t f(long a, long b, long c, long d, long e, long g, long h, struct Node *p)";
        let registers =
            "uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9";
        let words = "uint64_t stack_8, uint64_t stack_10";
        for (header, step) in [
            (
                format!("uint64_t sub_1000({registers}, {words}) {{"),
                "&p->d",
            ),
            // No parameter of the code: the step keeps its bytes.
            (format!("uint64_t sub_1000({registers}) {{"), "(char*)p + 8"),
        ] {
            let texts = [
                header.as_str(),
                "    if (stack_8 > 7) {",
                "        return stack_10 + 8;",
                "    }",
                "    return stack_8 >> 4;",
                "}",
            ];
            let (shown, summary) =
                shown_lines(&signature_set(NODE, prototype), &lexed_lines(&texts), true);
            assert_eq!(
                shown[1..5],
                [
                    "    if ((uint64_t)h > 7) {",
                    &format!("        return {step};"),
                    "    }",
                    "    return (uint64_t)h >> 4;",
                ],
                "{summary}"
            );
            assert_eq!(partial_reason(&summary), None, "{summary}");
        }
    }

    /// No value is claimed for a place whose stored type is not known.
    #[test]
    fn a_place_without_a_stored_type_is_reported() {
        let texts = [
            "uint64_t sub_1000(uint32_t rdi) {",
            "    uint64_t rdi = sub_2000();",
            "    return rdi >> 1;",
            "}",
        ];
        let set = signature_set("", "uint64_t f(int n)");
        let (_, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        let found = &summary["values_unresolved"];
        assert_eq!(found["count"], 1, "{summary}");
        assert_eq!(found["uses"][0], json!({"was": "rdi", "type": "int"}));
        assert!(partial_reason(&summary).unwrap().contains("first: rdi"));
        assert_eq!(summary["partial"], true);
    }

    /// The declaration of a local keeps its number type, so its uses do too.
    #[test]
    fn a_local_number_keeps_its_declaration() {
        let texts = ["    uint32_t v1 = sub_2000();", "    return v1 / 3;"];
        let set = pointer_set("", "v1", "int");
        assert_eq!(shown_lines(&set, &lexed_lines(&texts), true).0, texts);
    }

    /// A covered parameter the stored text declares as an integer reads
    /// its members through a cast-dereference: under the prototype the
    /// header shows, that access is the member.
    #[test]
    fn a_covered_integer_parameter_names_its_cast_dereference() {
        let set = signature_set(
            INPUT,
            "uint64_t OnKeyDown(struct Input *this, uint64_t keycode)",
        );
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t rdx) {",
            "    return *(uint64_t*)(rdi + 0x90) + rsi + rdx;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "uint64_t OnKeyDown(struct Input *this, uint64_t keycode, uint64_t rdx) {"
        );
        assert_eq!(shown[1], "    return this->client + keycode + rdx;");
        assert!(
            summary["signature"]["header_partial"].is_string(),
            "{summary}"
        );
    }

    /// The names of a line, for tests that ask which register has which: the
    /// casts that keep the values are tested with
    /// [`a_declared_type_keeps_the_values_of_the_text`].
    fn names(line: &str) -> String {
        line.replace("(uint64_t)", "").replace("(uint32_t)", "")
    }

    /// A Go function under its debug information.
    fn go_shown(
        architecture: &str,
        ret: &str,
        params: &[(&str, &str, Value)],
        texts: &[&str],
    ) -> (Vec<String>, Value) {
        let params: Vec<Value> = params
            .iter()
            .map(|(name, ty, at)| json!({"name": name, "type": ty, "location": at}))
            .collect();
        let row = json!({
            "name": "f", "source": store::DEBUG_INFO, "return": ret, "params": params,
            "language": store::GO,
        });
        let mut lines = lexed_lines(texts);
        // The header of the code does not have these.
        for line in &mut lines[1..] {
            for token in &mut line.tokens {
                let name = line.text.get(token.start as usize..).unwrap_or_default();
                if name.starts_with("rax") || name.starts_with("rbx") {
                    token.kind = TokenKind::Global;
                }
            }
        }
        let (shown, summary) = shown_lines(&pdb_set("elf", architecture, row), &lines, true);
        (shown.iter().map(|line| names(line)).collect(), summary)
    }

    /// Go has registers of its own order, and before Go 1.17 all is on the
    /// stack: a name stands where the debug information states the place.
    #[test]
    fn a_go_function_has_the_names_of_the_stated_places() {
        let at = |register: &str| json!({"entry_register": register});
        let cfa = |offset: i64| json!({"base": "cfa", "offset": offset});
        for (ret, params, texts, header, body) in [
            (
                INT64,
                vec![("a", INT64, at("rax")), ("b", INT64, at("rbx"))],
                [
                    "uint64_t sub_1000() {",
                    "    return rax + rax * 2 + rbx;",
                    "}",
                ],
                "long long f(long long a, long long b) {",
                "    return a + a * 2 + b;",
            ),
            (
                DOUBLE,
                vec![("x", DOUBLE, at("xmm0")), ("n", INT64, at("rax"))],
                [
                    "/*double*/ uint64_t sub_1000(uint128_t xmm0) {",
                    "    return /*double*/ (uint64_t)xmm0;",
                    "}",
                ],
                "double f(double x, long long n) {",
                "    return /*double*/ x;",
            ),
            (
                INT64,
                vec![("a", INT64, cfa(0)), ("b", INT64, cfa(8))],
                [
                    "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t stack_8, uint64_t stack_10) {",
                    "    return stack_8 + stack_10;",
                    "}",
                ],
                "long long f(long long a, long long b) {",
                "    return a + b;",
            ),
        ] {
            let (shown, summary) = go_shown("x86_64", ret, &params, &texts);
            assert_eq!(shown[..2], [header, body], "{summary}");
            assert!(summary["partial"].is_null(), "{summary}");
            assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        }

        // A string has two registers, and one is not stated.
        let string = json!({"complex": "2 pieces"});
        let taken = [
            "uint64_t sub_1000(uint64_t rax, uint64_t rbx, uint64_t rcx) {",
            "    return rax + rcx;",
            "}",
        ];
        // The receiver of a wrapper is not in its list.
        let receiver = ["uint64_t sub_1000() {", "    return rax + rbx;", "}"];
        // The first integer of C is no parameter of the stack.
        let old = [
            "uint64_t sub_1000(uint64_t rdi, uint64_t stack_8) {",
            "    return rdi + stack_8;",
            "}",
        ];
        for (params, texts) in [
            (
                vec![("n", INT64, at("rax")), ("s", "struct Box", string)],
                &taken,
            ),
            (
                vec![("a", INT64, at("rax")), ("b", INT64, json!(null))],
                &receiver,
            ),
            (vec![("by", INT64, at("rbx"))], &receiver),
            (vec![], &receiver),
            (vec![("o", "struct plain", at("rax"))], &taken),
            (vec![("n", INT64, cfa(0))], &old),
        ] {
            let (shown, summary) = go_shown("x86_64", INT64, &params, texts);
            // The name of the function itself is known.
            let expected = texts.map(|line| names(line).replace("sub_1000", "f"));
            assert_eq!(shown, expected, "{summary}");
            assert_eq!(summary["signature"]["withheld"], GO_PLACES, "{summary}");
        }
    }

    /// Whatever its size, no result of a Go function goes through an address.
    #[test]
    fn a_go_function_gets_no_address_of_its_result() {
        for (architecture, at, texts) in [
            (
                "x86_64",
                json!({"entry_register": "rax"}),
                ["void sub_1000() {", "    sub_2000(rax);", "}"],
            ),
            (
                "aarch64",
                json!({"entry_register": "x0"}),
                ["void sub_1000(uint64_t x0) {", "    sub_2000(x0);", "}"],
            ),
            (
                "i386",
                json!({"base": "cfa", "offset": 0}),
                ["void sub_1000() {", "    sub_2000(1);", "}"],
            ),
            (
                "arm",
                json!({"base": "cfa", "offset": 4}),
                [
                    "void sub_1000(uint32_t arm_r0, uint32_t stack_4) {",
                    "    sub_2000(stack_4);",
                    "}",
                ],
            ),
        ] {
            for ret in ["struct vec3", "struct five", "struct quad"] {
                let params = [("a", INT64, at.clone())];
                let (shown, summary) = go_shown(architecture, ret, &params, &texts);
                assert_eq!(
                    shown[0],
                    format!("{ret} f(long long a) {{"),
                    "{architecture}: {summary}"
                );
                let address = RESULT_ADDRESS.to_owned();
                assert!(!summary.to_string().contains(&address), "{summary}");
            }
        }
    }

    /// The types of `tests/fixtures/types/pdb/m.cpp`, and one entry as an
    /// import of its PDB stored it. The rows without a word about `this`
    /// are those of 0.2.4.
    fn pdb_set(format: &str, architecture: &str, mut row: Value) -> AnnotationSet {
        let (abi, platform) = store::abi_for(format, architecture).unwrap();
        let types = "struct Box { long long side; long long depth; };\
             struct vec3 { long long x; long long y; long long z; };\
             struct plain { long long id; }; struct token { long long id; };\
             struct quad { double x; double y[2]; double z; }; struct five { double v[5]; };";
        let parsed = c::parse(types, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            let value = store::def_to_json(def, store::DEBUG_INFO, &abi, &c::NoTypes, None);
            set.insert_for_tests(store::STRUCT, &def.name, entry(value));
        }
        let config = store::config_value(&abi, platform, format, architecture);
        set.insert_for_tests(store::CONFIG, store::CONFIG_KEY, entry(config));
        let file = format!("0569ef362f7c3995{}", "0".repeat(48));
        let debug = if format == "pe" { "pdb" } else { "dwarf" };
        row["debug_file"] = json!(file[..16]);
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
        set.insert_for_tests(store::DEBUG_FILE, &file, entry(json!({"format": debug})));
        set
    }

    /// One row: the parameters are integers of 64 bits, each with the place
    /// the PDB states.
    fn pdb_row(name: &str, linkage: &str, returns: &str, params: &[(&str, Value)]) -> Value {
        let params: Vec<Value> = params
            .iter()
            .map(|(name, location)| {
                json!({"name": name, "type": "base 8 signed long long", "location": location})
            })
            .collect();
        let mut row = json!({
            "source": "debug_info", "debug_file": "0569ef362f7c3995", "name": name,
            "calling_convention": "cdecl", "params": params, "return": returns,
        });
        if !linkage.is_empty() {
            row["linkage_name"] = json!(linkage);
        }
        row
    }

    const INT64: &str = "base 8 signed long long";

    /// 0.2.4 stored the record of an exception filter as a prototype, with
    /// the parameters and slots of the function around it.
    #[test]
    fn a_function_without_a_type_has_its_name_and_no_prototype() {
        let texts = [
            "uint64_t sub_1000(uint64_t rcx, uint64_t *rdx) {",
            "    uint64_t local_10;",
            "    local_10 = rcx;",
            "    *rdx = local_10;",
            "    return local_10;",
            "}",
        ];
        let mut row = pdb_row("read$filt$0", "", INT64, &[("fd", json!(null))]);
        row["return"] = json!({"unknown": super::super::model::NO_FUNCTION_TYPE});
        row["slots"] = json!([{"offset": -0x10, "name": "count", "type": INT64}]);
        let set = pdb_set("pe", "x86_64", row);
        let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(
            shown[0],
            "uint64_t read$filt$0(uint64_t rcx, uint64_t *rdx) {"
        );
        assert_eq!(shown[1..], texts[1..]);
        assert!(summary["signature"]["decl"].is_null(), "{summary}");
        assert_eq!(partial_reason(&summary), None);
    }

    /// 0.2.4 stored the prototype of a member function without its object
    /// and named the object's register after the first parameter. The
    /// decorated name says that there is one.
    #[test]
    fn an_older_import_gets_the_object_of_a_member_function_back() {
        let at = |register: &str| json!({"register": register});
        let ranges = json!({"complex": "live ranges"});
        let area = lexed_lines(&[
            "uint64_t sub_1000(uint64_t *rcx, uint64_t rdx) {",
            "    return rdx * *rcx;",
            "}",
        ]);
        for location in [at("rdx"), ranges.clone()] {
            let row = pdb_row(
                "Box::area",
                "?area@Box@@QEBA_J_J@Z",
                INT64,
                &[("factor", location)],
            );
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &area, true);
            assert_eq!(
                shown[0],
                "long long __cdecl Box::area(const struct Box *this, long long factor) {"
            );
            assert_eq!(names(&shown[1]), "    return factor * this->side;");
            assert!(summary["partial"].is_null(), "{summary}");
        }

        // As many parameters as the code uses, by accident: the last one is
        // unused, which C allows, and the object is not in the prototype.
        let row = pdb_row(
            "Box::kept",
            "?kept@Box@@QEBA_J_J0@Z",
            INT64,
            &[("factor", at("rdx")), ("unused", at("r8"))],
        );
        let kept = lexed_lines(&[
            "uint64_t sub_1000(uint64_t *rcx, uint64_t rdx) {",
            "    return rdx + *rcx;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &kept, true);
        assert_eq!(
            shown[0],
            "long long __cdecl Box::kept(const struct Box *this, long long factor, long long unused) {"
        );
        assert_eq!(names(&shown[1]), "    return factor + this->side;");
        assert!(summary["partial"].is_null(), "{summary}");

        // Where the PDB has no record of an unused parameter, or has it after
        // the others, 0.2.4 gave the names to the wrong ones.
        let lost = [("this", at("rcx")), ("factor", at("rdx"))];
        let home = json!({"base": "rsp", "offset": 0});
        let late = [("query", at("rdx")), ("module", home)];
        for (name, linkage, params) in [
            ("Box::lost", "?lost@Box@@QEBA_J_J0@Z", &lost),
            ("exec_query", "", &late),
            (
                "exec_query",
                "",
                &[("query", ranges), ("module", json!(null))],
            ),
        ] {
            let row = pdb_row(name, linkage, INT64, params);
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &area, true);
            let withheld = summary["signature"]["withheld"].as_str().unwrap();
            assert!(withheld.contains("load the PDB again"), "{withheld}");
            assert_eq!(shown[1], area[1].text);
        }

        // The same entry from DWARF lists the object.
        let mut row = pdb_row("Box::lost", "_ZNK3Box4lostExx", INT64, &lost);
        row["params"][0]["type"] = json!({"ptr": "struct Box", "size": 8});
        let mut set = pdb_set("pe", "x86_64", row);
        let file = format!("0569ef362f7c3995{}", "0".repeat(48));
        set.insert_for_tests(store::DEBUG_FILE, &file, entry(json!({"format": "dwarf"})));
        let (shown, _) = shown_lines(&set, &area, true);
        assert_eq!(names(&shown[1]), "    return factor * this->side;");

        // A virtual function may be entered with a pointer into the object.
        let row = pdb_row(
            "Both::second",
            "?second@Both@@UEAA_J_J@Z",
            INT64,
            &[("n", at("rdx"))],
        );
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row), &area, true);
        assert_eq!(
            shown[0],
            "long long __cdecl Both::second(void *this, long long n) {"
        );
        assert!(
            names(&shown[1]).starts_with("    return n * *("),
            "{}",
            shown[1]
        );
    }

    /// A static member function and a function in a namespace have no
    /// object, before and after.
    #[test]
    fn a_function_without_an_object_keeps_its_parameters() {
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rcx, uint64_t rdx) {",
            "    return rdx + rcx * 2;",
            "}",
        ]);
        let at = |register: &str| json!({"register": register});
        let params = [("value", at("rcx")), ("bonus", at("rdx"))];
        for (name, linkage) in [
            ("Box::twice", "?twice@Box@@SA_J_J0@Z"),
            ("ns::scale", "?scale@ns@@YA_J_J0@Z"),
            ("ns::hidden", ""),
        ] {
            let old = pdb_row(name, linkage, INT64, &params);
            let mut new = old.clone();
            new["this"] = json!(false);
            for row in [old, new] {
                let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
                let header =
                    format!("long long __cdecl {name}(long long value, long long bonus) {{");
                assert_eq!(shown[0], header);
                assert_eq!(names(&shown[1]), "    return bonus + value * 2;");
                assert!(summary["partial"].is_null(), "{summary}");
            }
        }
    }

    #[test]
    fn names_of_rustc_are_told_from_names_in_c() {
        for name in [
            "_RNvC1r1f",
            "_RNvCs5WqGp7zLRnA_7___rustc17rust_begin_unwind",
            "_RNvNCNKNvCsk2WUmQzC9qg_1a3TID0s_023___RUST_STD_INTERNAL_VAL",
            "_RINvMs_NtC4core3fmtNtB5_3Box3addxE",
            "_ZN4core3fmt5write17h0123456789abcdefE",
        ] {
            assert!(names_rust(name), "{name}");
        }
        for name in [
            "_RTC_CheckStackVars",
            "_RTC_InitBase",
            "_RC4_set_key",
            "_RNG_init",
            "_RNDIS_send",
            "_RNSContext",
            "_RINGS",
            "_R",
            "_RNv",
            "_RN\u{e9}",
            "_RNvCs",
            "_ZN3Box4areaEx",
        ] {
            assert!(!names_rust(name), "{name}");
        }
    }

    /// Rust's convention is stated nowhere: a register is the one the debug
    /// information states, and counted only where conventions agree.
    #[test]
    fn a_rust_parameter_is_named_where_its_register_is_known() {
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rcx, uint64_t rdx) {",
            "    return rdx + rcx * 2;",
            "}",
        ]);
        let frame = json!({"base": "rsp", "offset": 8});
        let rdx = json!({"register": "rdx"});
        let kept = [("a", frame.clone()), ("b", frame.clone())];
        let whole = "long long __cdecl r::f(long long a, long long b) {";
        let first = "uint64_t r::f(uint64_t rcx, uint64_t a) {";
        let second = "uint64_t r::f(uint64_t rcx, uint64_t b) {";
        let none = "uint64_t r::f(uint64_t rcx, uint64_t rdx) {";
        for (returns, params, header, body) in [
            (INT64, &kept, whole, "b + a * 2"),
            // 24 bytes go through memory, whose address comes first.
            ("struct vec3", &kept, first, "a + rcx * 2"),
            // 16 bytes come back in two registers or through memory.
            ("struct Box", &kept, none, "rdx + rcx * 2"),
            // Optimized: `a` may be gone, and `rcx` something else.
            (
                INT64,
                &[("a", json!(null)), ("b", rdx.clone())],
                second,
                "b + rcx * 2",
            ),
            (
                "struct Box",
                &[("a", rdx), ("b", json!(null))],
                first,
                "a + rcx * 2",
            ),
        ] {
            // An earlier import does not say who compiled the function.
            for linkage in ["", "_RNvC1r1f", "_ZN1r1f17h0123456789abcdefE"] {
                let mut row = pdb_row("r::f", linkage, returns, params);
                if linkage.is_empty() {
                    row["language"] = json!("rust");
                }
                let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
                assert_eq!(shown[0], header, "{returns} {linkage}");
                assert_eq!(
                    names(&shown[1]),
                    format!("    return {body};"),
                    "{returns} {linkage}"
                );
                let partial = &summary["signature"]["header_partial"];
                assert_eq!(partial.is_string(), header != whole, "{summary}");
            }
        }

        // A function of Microsoft's runtime is counted as C.
        let row = pdb_row("check", "_RTC_CheckStackVars", INT64, &kept);
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
        assert_eq!(names(&shown[1]), "    return b + a * 2;");
        let row = pdb_row("check", "_RTC_CheckStackVars", "struct Box", &kept);
        // 16 bytes go through memory in C.
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
        assert_eq!(
            shown[0],
            "struct Box *__cdecl check(struct Box *__return_storage_ptr__, long long a, long long b) {"
        );

        // DWARF: the entry of a location list. What an earlier import read of
        // it says nothing.
        let at = |register: &str| json!({"entry_register": register});
        let list = json!({"complex": "location list"});
        for (a, b, body) in [
            (at("rdi"), at("rsi"), "b + a * 2"),
            (json!(null), at("rdi"), "rsi + b * 2"),
            (list.clone(), list, "rsi + rdi * 2"),
        ] {
            let row = pdb_row("r::f", "_RNvC1r1f", INT64, &[("a", a), ("b", b)]);
            let (shown, summary) = shown_lines(&elf_set(row), &sum(), true);
            assert_eq!(names(&shown[1]), format!("    return {body};"));
            let whole = body == "b + a * 2";
            assert_eq!(shown[0].ends_with("(long long a, long long b) {"), whole);
            assert_eq!(summary["partial"].is_null(), whole, "{summary}");
        }

        // Kept in the frame, they are counted: from the second register on
        // after a result in memory, from the first after a pair. A closure
        // has an object no record names, and a float takes no register here.
        let frame = json!({"base": "rsp", "offset": 8});
        for (name, returns, pair, first, body) in [
            ("r::f", INT64, false, INT64, "b + a * 2"),
            ("r::f", INT64, false, "base 8 float double", "rsi + b * 2"),
            ("r::f", "struct vec3", false, INT64, "a + rdi * 2"),
            ("r::f", "struct Box", false, INT64, "rsi + rdi * 2"),
            ("r::f", "struct Box", true, INT64, "b + a * 2"),
            ("r::f::{closure#0}", INT64, false, INT64, "rsi + rdi * 2"),
        ] {
            let params = [("a", frame.clone()), ("b", frame.clone())];
            let mut row = pdb_row(name, "", returns, &params);
            row["language"] = json!("rust");
            row["params"][0]["type"] = json!(first);
            let mut set = elf_set(row);
            if pair {
                let class = "struct Box { long long side; long long depth; };";
                set_class(&mut set, class, Some(Passed::Value));
            }
            let (shown, _) = shown_lines(&set, &sum(), true);
            assert_eq!(
                names(&shown[1]),
                format!("    return {body};"),
                "{name} {returns}"
            );
        }
    }

    /// One entry as an import of the DWARF of an ELF file stores it.
    fn elf_set(mut row: Value) -> AnnotationSet {
        row["calling_convention"] = json!(null);
        pdb_set("elf", "x86_64", row)
    }

    fn set_class(set: &mut AnnotationSet, text: &str, passed: Option<Passed>) {
        let (abi, _) = store::abi_for("elf", "x86_64").unwrap();
        let parsed = c::parse(text, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        for mut class in parsed.types {
            class.passed = passed;
            let value = store::def_to_json(&class, store::DEBUG_INFO, &abi, &c::NoTypes, None);
            let read = store::def_from_json(class.kind, &class.name, &value).unwrap();
            assert_eq!(read.passed, passed);
            let kind = store::def_kind_name(class.kind);
            set.insert_for_tests(kind, &class.name, entry(value));
        }
    }

    fn sum() -> Vec<SourceLine> {
        lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            "    return rsi + rdi * 2;",
            "}",
        ])
    }

    /// C has no two parameters of one name; a debug file can, and so can a
    /// prototype somebody declares.
    #[test]
    fn a_header_has_no_two_parameters_of_one_name() {
        let none = || json!(null);
        let twice = [("_", none()), ("_", none())];
        let debug = elf_set(pdb_row("make", "", INT64, &twice));
        let declared = |header: &str| signature_set("", header);
        for (set, first) in [
            (debug, "_"),
            (declared("long long make(long long n, long long n)"), "n"),
        ] {
            let (shown, _) = shown_lines(&set, &sum(), true);
            let header = format!("long long make(long long {first}, long long rsi) {{");
            assert_eq!(shown[0], header);
            assert_eq!(names(&shown[1]), format!("    return rsi + {first} * 2;"));
        }
    }

    /// System V: the address of a result in memory comes first. Its size
    /// says whether there is one, for a small C++ class how the debug file
    /// says it is passed, and where that is not known the registers.
    #[test]
    fn system_v_has_the_address_of_a_result_before_the_parameters() {
        let none = || json!(null);
        let at = |register: &str| json!({"entry_register": register});
        let small = "struct R { long long id; };";
        let packed = "#pragma pack(1)\nstruct R { char tag; long long id; };";
        let large = "struct R { long long a[3]; };";
        let vector = "struct R { double v[4]; };";
        let shared = "union U { long double a; long long b; }; struct R { union U u; };";
        let long = "struct R { long double a; };";
        let (value, reference) = (Some(Passed::Value), Some(Passed::Reference));
        let c = "";
        let cpp = "_Z4makex";
        for (linkage, class, passed, location, register) in [
            (c, small, None, none(), "rdi"),
            (c, packed, None, none(), "rsi"),
            (c, large, None, none(), "rsi"),
            (cpp, large, None, none(), "rsi"),
            (cpp, small, value, none(), "rdi"),
            (cpp, packed, value, none(), "rsi"),
            (cpp, small, reference, none(), "rsi"),
            (cpp, small, None, at("rsi"), "rsi"),
            (cpp, small, None, at("rdi"), "rdi"),
            (cpp, small, None, none(), "not known"),
            // `extern "C"`, in C++.
            (c, small, Some(Passed::Unknown), none(), "not known"),
            (c, shared, None, none(), "rsi"),
            (c, long, None, none(), "rdi"),
            (c, vector, Some(Passed::Vector), none(), "not known"),
            (c, vector, Some(Passed::Vector), at("rdi"), "rdi"),
        ] {
            let mut set = elf_set(pdb_row("make", linkage, "struct R", &[("n", location)]));
            set_class(&mut set, class, passed);
            let (shown, summary) = shown_lines(&set, &sum(), true);
            let case = format!("{linkage} {class} {passed:?}: {summary}");
            let withheld = summary["signature"]["withheld"].as_str();
            match register {
                "rdi" => assert_eq!(names(&shown[1]), "    return rsi + n * 2;", "{case}"),
                "rsi" => {
                    assert!(names(&shown[1]).starts_with("    return n + "), "{case}");
                    let header = "make(struct R *__return_storage_ptr__, long long n) {";
                    assert!(shown[0].ends_with(header), "{}", shown[0]);
                }
                reason => {
                    assert_eq!(shown[0], "struct R make(long long n) {", "{case}");
                    assert_eq!(shown[1], sum()[1].text, "{case}");
                    let said = summary["signature"]["header_partial"].as_str();
                    let names = "the text uses rdi, rsi, which the header does not declare";
                    assert!(said.unwrap().starts_with(names), "{case}");
                    assert!(said.unwrap().contains(reason), "{case}");
                }
            }
            assert!(withheld.is_none(), "{case}");
        }

        // Before the object, too.
        let lines = lexed_lines(&[
            "uint64_t *sub_1000(uint64_t *rdi, uint64_t *rsi, uint64_t rdx) {",
            "    *rdi = rdx * *rsi;",
            "    return rdi;",
            "}",
        ]);
        let params = [("this", at("rsi")), ("factor", none())];
        let mut row = pdb_row("Box::scaled", "_ZNK3Box6scaledEx", "struct vec3", &params);
        row["params"][0]["type"] = json!({"ptr": "struct Box", "size": 8});
        let (shown, summary) = shown_lines(&elf_set(row), &lines, true);
        assert_eq!(
            shown[0],
            "struct vec3 *Box::scaled(struct vec3 *__return_storage_ptr__, struct Box *this, long long factor) {"
        );
        assert_eq!(
            names(&shown[1]),
            "    __return_storage_ptr__->x = factor * this->side;"
        );
        assert_eq!(shown[2], "    return __return_storage_ptr__;");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// A copy GCC made gets something else in place of a parameter: no
    /// register has the name of that one, and its members are not shown.
    #[test]
    fn a_parameter_that_is_not_passed_names_no_register() {
        let gone = || json!({"complex": NOT_PASSED});
        let at = |register: &str| json!({"entry_register": register});
        for (a, b, body, undeclared) in [
            (gone(), at("rsi"), "b + rdi * 2", "the text uses rdi, "),
            (gone(), at("rdi"), "rsi + b * 2", "the text uses rsi, "),
            (at("rsi"), gone(), "a + rdi * 2", "the text uses rdi, "),
            (gone(), gone(), "rsi + rdi * 2", "the text uses rdi, rsi, "),
        ] {
            let mut set = elf_set(json!({}));
            let mut row = pdb_row("f", "", INT64, &[("a", a), ("b", b)]);
            row["calling_convention"] = json!(null);
            let case = row.to_string();
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
            let (shown, summary) = shown_lines(&set, &sum(), true);
            assert_eq!(
                shown[0], "long long f(long long a, long long b) {",
                "{case}"
            );
            assert_eq!(names(&shown[1]), format!("    return {body};"), "{case}");
            let said = summary["signature"]["header_partial"].as_str();
            let said = said.unwrap_or_default();
            assert!(said.starts_with(undeclared), "{case}: {said}");
            assert!(said.ends_with(KNOWN_VALUES), "{case}: {said}");
        }

        // Nothing is open where the text does not use another register.
        let one = lexed_lines(&["uint64_t sub_1000(uint64_t rdi) {", "    return rdi;", "}"]);
        let mut set = elf_set(json!({}));
        let mut row = pdb_row("f", "", INT64, &[("a", at("rdi")), ("b", gone())]);
        row["calling_convention"] = json!(null);
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
        let (shown, summary) = shown_lines(&set, &one, true);
        assert_eq!(shown[0], "long long f(long long a, long long b) {");
        assert_eq!(names(&shown[1]), "    return a;");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// What the debug file states is shown where its registers are not
    /// those of the prototype; the rest is not counted.
    #[test]
    fn only_stated_registers_count_where_the_order_is_another() {
        let none = || json!(null);
        let gone = || json!({"complex": NOT_PASSED});
        let at = |register: &str| json!({"entry_register": register});
        let cfa = |offset: i64| json!({"base": "cfa", "offset": offset});
        let whole = "b + a * 2";
        let withheld = "rsi + rdi * 2";
        for (reordered, convention, a, b, body, reason) in [
            // GCC knew the value of `a` and listed it last: it may still get
            // it, or the others moved up.
            (true, "", none(), at("rsi"), "b + rdi * 2", "only the"),
            (true, "", none(), at("rdi"), "rsi + b * 2", "only the"),
            (true, "", at("rdi"), at("rsi"), whole, ""),
            (true, "", none(), none(), withheld, "another order"),
            // It does not get it, and says so.
            (true, "", gone(), at("rdi"), "rsi + b * 2", "only the"),
            (true, "", gone(), gone(), withheld, "another order"),
            // LLVM says so when it changes what a function is passed.
            (
                false,
                "nocall",
                none(),
                at("rdi"),
                "rsi + b * 2",
                "only the",
            ),
            (false, "nocall", none(), none(), withheld, "changed"),
            (false, "", at("rsi"), none(), "a + rdi * 2", "only the"),
            (
                false,
                "",
                at("rax"),
                at("rbx"),
                withheld,
                "another register",
            ),
            (false, "", none(), at("rsi"), whole, ""),
            // Spilled by the function, and pushed by the caller.
            (false, "", cfa(-24), cfa(-32), whole, ""),
            (false, "", cfa(0), cfa(8), withheld, "another register"),
        ] {
            let mut set = elf_set(json!({}));
            let mut row = pdb_row("f", "", INT64, &[("a", a), ("b", b)]);
            row["calling_convention"] = json!((!convention.is_empty()).then_some(convention));
            if reordered {
                row[store::REORDERED] = json!(true);
            }
            let case = row.to_string();
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
            let (shown, summary) = shown_lines(&set, &sum(), true);
            assert_eq!(names(&shown[1]), format!("    return {body};"), "{case}");
            let header = &summary["signature"];
            let said = header["header_partial"]
                .as_str()
                .or(header["withheld"].as_str());
            assert!(
                said.unwrap_or_default().contains(reason),
                "{case}: {said:?}"
            );
            assert_eq!(said.is_none(), reason.is_empty(), "{case}");
            assert_eq!(summary["partial"].is_null(), reason.is_empty(), "{case}");
        }

        // `b` has moved into the first register, and the text has all it uses.
        let one = lexed_lines(&["uint64_t sub_1000(uint64_t rdi) {", "    return rdi;", "}"]);
        let mut set = elf_set(json!({}));
        let mut row = pdb_row("f", "", INT64, &[("a", gone()), ("b", at("rdi"))]);
        row["calling_convention"] = none();
        row[store::REORDERED] = json!(true);
        set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
        let (shown, summary) = shown_lines(&set, &one, true);
        assert_eq!(shown[0], "long long f(long long b) {");
        assert_eq!(names(&shown[1]), "    return b;");
        assert!(summary["partial"].is_null(), "{summary}");

        // The prototype itself is known, also for 32-bit code that shows no
        // parameters (as `decode_signed_num` in GNU tar).
        for (architecture, own, used) in [
            ("x86_64", "uint64_t rdi, uint64_t rsi", "rdi + rsi"),
            ("i386", "", "1"),
        ] {
            let lines = lexed_lines(&[
                &format!("uint64_t sub_1000({own}) {{"),
                &format!("    return {used};"),
                "}",
            ]);
            let mut set = pdb_set("elf", architecture, json!({}));
            let mut row = pdb_row("f", "", INT64, &[("a", none()), ("b", none())]);
            row["calling_convention"] = none();
            row[store::REORDERED] = json!(true);
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], "long long f(long long a, long long b) {");
            assert_eq!(shown[1], lines[1].text);
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(reason.contains("another order"), "{reason}");
            assert_eq!(reason.contains("the text uses rdi, rsi"), !own.is_empty());
            assert_eq!(summary["partial"], true);
        }
    }

    /// The header of a copy has the parameters it gets, as they are declared,
    /// and the answer names the others. That needs a register for each that
    /// stays, one after the other, and none that is left over.
    #[test]
    fn a_copy_that_gets_fewer_parameters_has_them_in_its_header() {
        let gone = || json!({"complex": NOT_PASSED});
        let at = |register: &str| json!({"entry_register": register});
        let show = |change: &dyn Fn(&mut Value), registers: &str| {
            let params = [("a", at("rdi")), ("b", gone()), ("c", at("rsi"))];
            let mut row = pdb_row("f", "", INT64, &params);
            row["calling_convention"] = json!(null);
            row[store::REORDERED] = json!(true);
            change(&mut row);
            let mut set = elf_set(json!({}));
            set.insert_for_tests(store::SIGNATURE, "0x1000", entry(store::pack(row)));
            let taken: Vec<_> = registers.split(' ').collect();
            let lines = lexed_lines(&[
                &format!(
                    "uint64_t sub_1000(uint64_t {}) {{",
                    taken.join(", uint64_t ")
                ),
                &format!("    return {};", taken.join(" + ")),
                "}",
            ]);
            shown_lines(&set, &lines, true)
        };
        let declared = "long long f(long long a, long long b, long long c)";
        for (registers, sum) in [("rdi rsi", "a + c"), ("rdi", "a"), ("rsi", "c")] {
            let (shown, summary) = show(&|_| {}, registers);
            assert_eq!(shown[0], "long long f(long long a, long long c) {");
            assert_eq!(names(&shown[1]), format!("    return {sum};"));
            let signature = &summary["signature"];
            assert_eq!(signature["decl"], declared);
            assert!(signature["header_partial"].is_null(), "{summary}");
            assert_eq!(
                signature["application"],
                "the debug information says that the compiler does not pass b to this copy of the function"
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }

        type Change<'a> = &'a dyn Fn(&mut Value);
        let changes: [(&str, Change<'_>, &str); 7] = [
            // It did not move up, so something may be in its place.
            (
                "a gap",
                &|row| row["params"][2]["location"] = at("rdx"),
                "rdi rdx",
            ),
            (
                "no place",
                &|row| row["params"][2]["location"] = json!(null),
                "rdi rsi",
            ),
            (
                "no register",
                &|row| row["params"][2]["location"] = json!({"complex": "fbreg"}),
                "rdi rsi",
            ),
            (
                "nothing said of b",
                &|row| row["params"][1]["location"] = json!(null),
                "rdi rsi",
            ),
            (
                "a use of b",
                &|row| row["slots"] = json!([{"name": "b", "offset": -8, "type": INT64}]),
                "rdi rsi",
            ),
            (
                "another class",
                &|row| row["params"][2]["type"] = json!(DOUBLE),
                "rdi rsi",
            ),
            // A part of what `b` points to.
            ("one more register", &|_| {}, "rdi rsi rdx"),
        ];
        for (what, change, registers) in changes {
            let (shown, summary) = show(change, registers);
            assert!(!shown[0].contains("(long long a, long long c)"), "{what}");
            let signature = &summary["signature"];
            assert_eq!(signature["decl"].as_str().unwrap().matches(',').count(), 2);
            assert!(signature["application"].is_null(), "{what}: {summary}");
            assert_eq!(summary["partial"], true, "{what}: {summary}");
        }
    }

    /// The same in 32-bit ARM code.
    #[test]
    fn aapcs32_a_copy_that_gets_fewer_parameters_has_them_in_its_header() {
        let row = |last: &str| {
            json!({
                "name": "f", "source": store::DEBUG_INFO, "return": INT32,
                store::REORDERED: true,
                "params": [
                    {"name": "a", "type": INT32, "location": {"entry_register": "r0"}},
                    {"name": "b", "type": INT32, "location": {"complex": NOT_PASSED}},
                    {"name": "c", "type": INT32, "location": {"entry_register": last}},
                ],
            })
        };
        let show = |last: &str| {
            let register = format!("arm_{last}");
            let lines = lexed_lines(&[
                &format!("uint32_t sub_1000(uint32_t arm_r0, uint32_t {register}) {{"),
                &format!("    return arm_r0 + {register};"),
                "}",
            ]);
            shown_lines(&pdb_set("elf", "arm", row(last)), &lines, true)
        };
        let (shown, summary) = show("r1");
        assert_eq!(shown[0], "int f(int a, int c) {");
        assert_eq!(names(&shown[1]), "    return a + c;");
        assert!(summary["partial"].is_null(), "{summary}");
        let (shown, summary) = show("r2");
        assert_eq!(shown[0], "int f(int a, int b, int c) {");
        assert_eq!(names(&shown[1]), "    return a + c;");
        assert_eq!(summary["partial"], true, "{summary}");
    }

    /// The registers decide only where the entry does not say what it is; a
    /// register that contradicts the prototype is never followed.
    #[test]
    fn a_prototype_its_registers_do_not_settle_is_withheld() {
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rcx, uint64_t rdx) {",
            "    return rdx;",
            "}",
        ]);
        let show = |name: &str, linkage: &str, returns: &str, location: Value| {
            let row = pdb_row(name, linkage, returns, &[("n", location)]);
            shown_lines(&pdb_set("pe", "x86_64", row), &lines, true)
        };
        let entry = |register: &str| json!({"entry_register": register});
        // The name of a template does not say whether it is a member.
        let template = "??$pick@H@Box@@QEBAHH@Z";
        let (shown, _) = show("Box::pick", template, INT64, entry("rdx"));
        assert_eq!(
            shown[0],
            "long long __cdecl Box::pick(void *this, long long n) {"
        );
        assert_eq!(names(&shown[1]), "    return n;");
        let (shown, summary) = show("Box::pick", template, INT64, entry("ecx"));
        assert_eq!(shown[0], "long long __cdecl Box::pick(long long n) {");
        assert_eq!(shown[1], "    return rdx;");
        assert_eq!(
            summary["signature"]["header_partial"],
            "the text uses rdx, which the header does not declare: the prototype has no parameter there"
        );
        for (name, linkage, returns, location, reason) in [
            (
                "Box::pick",
                template,
                INT64,
                json!({"base": "rsp", "offset": 8}),
                "neither",
            ),
            // Whether a small class has a copy constructor is not stored.
            (
                "make",
                "?make@@YA?AUtoken@@_J@Z",
                "struct token",
                json!(null),
                "neither",
            ),
            (
                "Box::area",
                "?area@Box@@QEBA_J_J@Z",
                INT64,
                entry("rcx"),
                "another register",
            ),
            (
                "Box::area",
                "?area@Box@@QEBA_J_J@Z",
                INT64,
                entry("rbx"),
                "another register",
            ),
            ("copy", "", "struct vec3", entry("rcx"), "another register"),
            ("Box::pick", template, INT64, entry("r9"), "no order"),
        ] {
            let (shown, summary) = show(name, linkage, returns, location);
            let withheld = summary["signature"]["withheld"].as_str().unwrap();
            assert!(withheld.contains(reason), "{name}: {withheld}");
            assert_eq!(summary["partial"], true, "{summary}");
            assert_eq!(
                shown[0],
                format!("uint64_t {name}(uint64_t rcx, uint64_t rdx) {{")
            );
            assert_eq!(shown[1], lines[1].text);
        }
    }

    /// Whether a small class has a copy constructor is not stored, and a
    /// public PDB has no sizes. The prototype is known all the same, but not
    /// which register has which parameter.
    #[test]
    fn a_result_of_unknown_size_leaves_the_prototype_without_registers() {
        let show = |linkage: &str, row: Value, count: usize| {
            let names = ["rcx", "rdx", "r8", "r9"];
            let own = names[..count].join(", uint64_t ");
            let header = format!("uint64_t sub_1000(uint64_t {own}) {{");
            let body = format!("    return sub_2000({});", names[count - 1]);
            let lines = lexed_lines(&[&header, &body, "}"]);
            let mut row = row;
            if !linkage.is_empty() {
                row["linkage_name"] = json!(linkage);
                row["public"] = json!(true);
            }
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &lines, true);
            assert_eq!(shown[1], body);
            (shown[0].clone(), summary)
        };
        let token = "?make@@YA?AUtoken@@_J@Z";
        let known = pdb_row("make", token, "struct token", &[("n", json!(null))]);
        // As `get_crtdouble_arg` in msvcrt.dll.
        let double = "?get_crtdouble_arg@@YA?AU_CRT_DOUBLE@@PEAPEAD@Z";
        let mut public = pdb_row(
            "get_crtdouble_arg",
            double,
            "struct _CRT_DOUBLE",
            &[("", json!(null))],
        );
        public["params"][0]["type"] = json!({"ptr": INT64, "size": 8});
        let mut declared = pdb_row("f", "", "struct unknown", &[("n", json!(null))]);
        declared["source"] = json!(store::DECLARED);
        for (linkage, row, header) in [
            (token, known, "struct token __cdecl make(long long n) {"),
            (
                double,
                public,
                "struct _CRT_DOUBLE __cdecl get_crtdouble_arg(long long *) {",
            ),
            ("", declared, "struct unknown __cdecl f(long long n) {"),
        ] {
            for count in [1, 2, 4] {
                let (shown, summary) = show(linkage, row.clone(), count);
                assert_eq!(shown, header, "{summary}");
                assert!(summary["signature"]["withheld"].is_null(), "{summary}");
                assert_eq!(summary["partial"], true, "{summary}");
                let reason = summary["signature"]["header_partial"].as_str().unwrap();
                let last = ["rcx", "rdx", "r8", "r9"][count - 1];
                assert_eq!(
                    reason,
                    format!(
                        "the text uses {last}, which the header does not declare: it is not known whether the address of the result takes a register before the parameters"
                    )
                );
            }
        }
    }

    /// Where the type leaves it open, the code can say where the result
    /// goes, but only with both signs: a register too many for the prototype
    /// and the first one handed back by every return.
    #[test]
    fn the_code_says_whether_a_result_of_unknown_size_has_an_address() {
        let show = |body: &[&str]| {
            // As `UnDecorator::getExternalDataType` in msvcrt.dll.
            let mut row = pdb_row(
                "make",
                "?make@@YA?AVDName@@AEBV1@@Z",
                "struct DName",
                &[("", json!(null))],
            );
            row["params"][0]["type"] = json!({"ptr": INT64, "size": 8});
            row["public"] = json!(true);
            // The header has the registers the body reads.
            let names = ["rcx", "rdx", "r8"];
            let used = |name: &&str| body.iter().any(|line| line.contains(*name));
            let count = names.iter().rposition(used).unwrap() + 1;
            let header = format!(
                "uint64_t sub_1000(uint64_t *{}) {{",
                names[..count].join(", uint64_t *")
            );
            let mut text = vec![header.as_str()];
            text.extend(body);
            text.push("}");
            let (shown, summary) =
                shown_lines(&pdb_set("pe", "x86_64", row), &lexed_lines(&text), true);
            (shown, summary["signature"]["header_partial"].clone())
        };
        let settled = |body: &[&str], header: &str| {
            let (shown, reason) = show(body);
            assert_eq!(shown[0], header, "{body:?}: {reason}");
            assert!(reason.is_null(), "{body:?}: {reason}");
        };
        let address =
            "struct DName *__cdecl make(struct DName *__return_storage_ptr__, long long *rdx) {";
        let direct = "struct DName __cdecl make(long long *rcx) {";
        settled(&["    *rcx = *rdx;", "    return rcx;"], address);
        // As `wil::details::ResultStatus::FromResult`: the class that the
        // result is written to is not described, and that contradicts nothing.
        let row = |ty: Value| {
            let mut row = pdb_row(
                "make",
                "?make@@YA?AVDName@@AEBV1@@Z",
                "struct DName",
                &[("", json!(null))],
            );
            row["params"][0]["type"] = ty;
            row["public"] = json!(true);
            row
        };
        for (ty, known) in [
            (json!({"ptr": INT64, "size": 8}), true),
            // One that the text reads as an address is no number.
            (json!(INT32), false),
        ] {
            let mut lines = reads_fields();
            let body = lexed_lines(&[
                "uint64_t sub_1000(struct s_1000_1 *rcx, uint64_t *rdx) {",
                "    rcx->field_8 = *rdx;",
                "    return rcx;",
                "}",
            ]);
            lines.splice(4.., body);
            let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row(ty)), &lines, true);
            let typed = shown[4].ends_with("*__return_storage_ptr__, long long *rdx) {");
            assert_eq!(typed, known, "{shown:?}: {summary}");
            assert_eq!(shown[5], "    __return_storage_ptr__->field_8 = *rdx;");
            let reason = &summary["signature"]["header_partial"];
            assert_eq!(reason.is_null(), known, "{summary}");
        }
        settled(
            &[
                "    if (*rdx) return (uint64_t)rcx;",
                "    sub_2000(rcx, rdx) /* arguments inferred */;",
                "    return rcx;",
            ],
            address,
        );
        // What an exception routine returns is not the function's result.
        settled(
            &[
                "    *rcx = *rdx;",
                "    return rcx;",
                "}",
                "void catch_1040() {",
                "    return 0;",
            ],
            address,
        );
        // As `get_crtdouble_arg`, which has the eight bytes in rax.
        settled(&["    return *(uint64_t*)rcx;"], direct);
        settled(&["    return *(uint64_t*)(rcx + 1);"], direct);
        assert!(is_no_address("rcx->field_8"));
        for (value, expected) in [
            ("/*float*/ v1", true),
            ("/*xmm0*/ v1", true),
            ("/*?*/ v1", false),
            ("/* arguments inferred */ v1", false),
        ] {
            assert_eq!(is_no_address(value), expected, "{value}");
        }
        // The same eight bytes in xmm0.
        settled(&["    return /*double*/ *(uint64_t*)rcx;"], direct);
        settled(&["    v1 = *rcx;", "    return /*xmm0*/ v1;"], direct);
        settled(
            &["    if (*rcx) return sub_2000(rcx);", "    return 0;"],
            direct,
        );

        // Members of the class show, of which nothing is known: the address
        // keeps the type it has in the code.
        settled(
            &["    rcx->field_8 = *rdx;", "    return rcx;"],
            "struct DName *__cdecl make(uint64_t *__return_storage_ptr__, long long *rdx) {",
        );

        for body in [
            // A pointer in a class comes back as it came.
            &["    return rcx;"][..],
            &["    *rcx = 0;", "    return rcx;"],
            // Another value may be the address, too.
            &["    *rcx = *rdx;", "    return sub_2000(rcx);"],
            &["    if (*rdx) return v1;", "    return rcx;"],
            &["    if (*rdx) return;", "    return rcx;"],
            &["    *rcx = *rdx;", "    return *(uint64_t*)&local_18;"],
            // What is left in rdx, not what a caller passed.
            &[
                "    sub_2000(rcx, rdx) /* arguments inferred */;",
                "    return rcx;",
            ],
            // Not the register behind the declared parameters.
            &["    *rcx = *r8;", "    return rcx;"],
            // No longer the value of the entry.
            &["    rcx = *rdx;", "    return rcx;"],
            &["    rcx += *rdx;", "    return rcx;"],
            &["    sub_2000(&rcx, *rdx);", "    return rcx;"],
            &["    *rcx = *rdx;"],
        ] {
            let (shown, reason) = show(body);
            assert_eq!(
                shown[0], "struct DName __cdecl make(long long *) {",
                "{body:?}"
            );
            assert!(
                reason
                    .as_str()
                    .is_some_and(|reason| reason.contains("whether the address of the result")),
                "{body:?}: {reason}"
            );
        }
    }

    /// A result that goes through memory: MSVC passes its address first, in
    /// a member function after the object, and there for every class.
    #[test]
    fn the_address_of_a_result_is_the_parameter_the_convention_makes_it() {
        let ranges = json!({"complex": "live ranges"});
        let small = lexed_lines(&[
            "void sub_1000(uint64_t *rcx, uint64_t *rdx, uint64_t r8) {",
            "    *rdx = r8 * *rcx;",
            "}",
        ]);
        let row = pdb_row(
            "Box::small",
            "?small@Box@@QEBA?AUplain@@_J@Z",
            "struct plain",
            &[("factor", ranges)],
        );
        let (shown, summary) = shown_lines(&pdb_set("pe", "x86_64", row), &small, true);
        assert_eq!(
            shown[0],
            "void __cdecl Box::small(const struct Box *this, struct plain *__return_storage_ptr__, long long factor) {"
        );
        assert_eq!(
            names(&shown[1]),
            "    __return_storage_ptr__->id = factor * this->side;"
        );
        assert_eq!(
            summary["signature"]["decl"],
            "struct plain __cdecl Box::small(long long factor)"
        );

        // As many parameters as the code uses, by accident.
        let copy = lexed_lines(&[
            "uint64_t *sub_1000(uint64_t *rcx, uint64_t rdx) {",
            "    *rcx = rdx;",
            "    return rcx;",
            "}",
        ]);
        let at = |register: &str| json!({"register": register});
        let row = pdb_row(
            "copy",
            "",
            "struct vec3",
            &[("input", at("rdx")), ("unused", at("r8"))],
        );
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row), &copy, true);
        assert_eq!(
            shown[0],
            "struct vec3 *__cdecl copy(struct vec3 *__return_storage_ptr__, long long input, long long unused) {"
        );
        assert_eq!(names(&shown[1]), "    __return_storage_ptr__->x = input;");

        // The same for a prototype somebody declared; the names of Itanium
        // C++ put the address before the object.
        let declared = || {
            let mut row = pdb_row("f", "", "struct vec3", &[("n", json!(null))]);
            row["source"] = json!(store::DECLARED);
            row
        };
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", declared()), &copy, true);
        assert!(
            shown[0].contains("__return_storage_ptr__, long long n) {"),
            "{}",
            shown[0]
        );
        let mut row = pdb_row("Box::at", "_ZN3Box2atEx", "struct vec3", &[("n", at("r8"))]);
        row["this"] = json!(true);
        let object = json!({"ptr": "struct Box", "size": 8});
        let params = row["params"].as_array_mut().unwrap();
        params.insert(
            0,
            json!({"name": "this", "type": object, "location": at("rdx")}),
        );
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row), &small, true);
        assert!(
            shown[0]
                .contains("(struct vec3 *__return_storage_ptr__, struct Box *this, long long n)"),
            "{}",
            shown[0]
        );

        // No other prototype is withheld for it. On ARM64 the address has a
        // register of its own, and in 32-bit code no name depends on it.
        for architecture in ["x86_64", "i386", "aarch64"] {
            let set = pdb_set("elf", architecture, declared());
            let (_, summary) = shown_lines(&set, &small, true);
            let reason = &summary["signature"]["withheld"];
            assert!(reason.is_null(), "{architecture}: {summary}");
        }
    }

    /// `struct pair pair_sub(struct pair a, double y)` as DWARF describes it,
    /// in the way of GSL's `gsl_complex` functions.
    fn pair_set(architecture: &str, params: &[(&str, &str)]) -> AnnotationSet {
        let params: Vec<Value> = params
            .iter()
            .map(|(name, ty)| json!({"name": name, "type": ty, "location": null}))
            .collect();
        let row = json!({
            "name": "pair_sub", "source": store::DEBUG_INFO, "return": "struct pair",
            "params": params,
        });
        let mut set = pdb_set("elf", architecture, row);
        let abi = store::abi_for("elf", architecture).unwrap().0;
        let types = "struct pair { double re; double im; };";
        let parsed = c::parse(types, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let value =
            store::def_to_json(&parsed.types[0], store::DEBUG_INFO, &abi, &c::NoTypes, None);
        set.insert_for_tests(store::STRUCT, "pair", entry(value));
        set
    }

    /// The stored lines under the declared header.
    fn under(header: &str, lines: &[SourceLine]) -> Vec<String> {
        let body = lines[1..].iter().map(|line| line.text.clone());
        std::iter::once(format!("{header} {{"))
            .chain(body)
            .collect()
    }

    const PAIR: [(&str, &str); 2] = [("a", "struct pair"), ("y", "base 8 float double")];
    const PAIR_SUB: &str = "struct pair pair_sub(struct pair a, double y)";

    /// Two doubles come back in d0 and d1 of hard float code. The text says
    /// `arm_r0`, which no imported name reaches.
    #[test]
    fn a_hard_float_result_hides_no_prototype() {
        let lines = lexed_lines(&[
            "void sub_1000(uint32_t arm_r0, uint32_t arm_r1) {",
            "    sub_10db4(arm_r0, arm_r1);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&pair_set("arm", &PAIR), &lines, true);
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        assert_eq!(summary["signature"]["decl"], PAIR_SUB);
        assert_eq!(shown[0], format!("{PAIR_SUB} {{"));
        assert_eq!(shown[1], lines[1].text);
    }

    /// Soft float code gets the address of the result in r0, hard float code
    /// does not. This text does not say which it is: the prototype is shown,
    /// and no register has a name of it.
    #[test]
    fn a_soft_float_result_in_memory_hides_no_prototype() {
        let lines = |register: &str| {
            let texts = [
                "void sub_1000(uint32_t *R0, uint32_t R1, uint32_t R2) {",
                "    *R0 = R1 + R2;",
                "}",
            ];
            lexed_lines(
                &texts
                    .map(|text| text.replace('R', register))
                    .each_ref()
                    .map(|t| &**t),
            )
        };
        for register in ["arm_r", "r"] {
            for params in [&PAIR[..], &[("n", "base 4 signed int")]] {
                let lines = lines(register);
                let (shown, summary) = shown_lines(&pair_set("arm", params), &lines, true);
                assert!(summary["signature"]["withheld"].is_null(), "{summary}");
                let decl = summary["signature"]["decl"].as_str().unwrap();
                assert_eq!(shown, under(decl, &lines));
                let reason = summary["signature"]["header_partial"].as_str().unwrap();
                let expected = format!(
                    "the text uses {register}0, {register}1, {register}2, which the header does not declare: it is not known whether the address of the result takes a register before the parameters"
                );
                assert_eq!(reason, expected);
            }
        }
    }

    /// Three integers come back through an address in r0 of hard float code
    /// as well, so `n` is in the next register.
    #[test]
    fn the_address_of_a_result_has_its_name_in_32_bit_arm_code() {
        let lines = lexed_lines(&[
            "void sub_1000(uint32_t *arm_r0, uint32_t arm_r1, uint64_t arm_d0) {",
            "    *arm_r0 = arm_r1 + arm_d0;",
            "}",
        ]);
        let row = json!({
            "name": "pair_sub", "source": store::DEBUG_INFO, "return": "struct vec3",
            "params": [
                {"name": "n", "type": "base 4 signed int", "location": {"register": "r1"}},
                {"name": "scale", "type": "base 8 float double", "location": null},
            ],
        });
        let (shown, summary) = shown_lines(&pdb_set("elf", "arm", row), &lines, true);
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        assert_eq!(
            summary["signature"]["decl"],
            "struct vec3 pair_sub(int n, double scale)"
        );
        assert_eq!(
            shown[..2],
            [
                "void pair_sub(struct vec3 *__return_storage_ptr__, int n, double scale) {",
                "    *(uint32_t *)__return_storage_ptr__ = (uint32_t)n + zw_bits64(scale);",
            ]
        );
        assert!(
            summary["signature"]["header_partial"].is_null(),
            "{summary}"
        );
    }

    /// i386 ELF code gets the address as the first word on the stack.
    #[test]
    fn an_i386_result_in_memory_hides_no_prototype() {
        let lines = lexed_lines(&[
            "uint32_t *sub_1000(uint32_t *stack_4, uint32_t stack_8, uint32_t stack_c) {",
            "    *stack_4 = stack_8 + stack_c;",
            "    return stack_4;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&pair_set("i386", &PAIR), &lines, true);
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        assert_eq!(summary["signature"]["decl"], PAIR_SUB);
        assert_eq!(shown, under(PAIR_SUB, &lines));
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.starts_with("the text uses stack_4, stack_8, stack_c, which"),
            "{reason}"
        );
    }

    /// 32-bit Windows, side by side: by the Microsoft C++ convention a member
    /// function gets the address of any structure as the first word on the
    /// stack, `struct plain` of 8 bytes too; a function in C has those in
    /// edx:eax and an address for larger ones. The object stays in ecx, and
    /// `st4` becomes no parameter.
    #[test]
    fn an_x86_32_function_with_a_structure_result_keeps_its_prototype() {
        let texts = |texts: &[&str]| {
            let mut lines = lexed_lines(texts);
            for line in &mut lines {
                line.text = line.text.replace("rdx", "st4").replace("rcx", "st8");
            }
            lines
        };
        let member = texts(&[
            "uint32_t *sub_1000(uint32_t *ecx, uint32_t *rdx) {",
            "    *rdx = *ecx;",
            "    return rdx;",
            "}",
        ]);
        for returned in ["struct vec3", "struct plain"] {
            let mut row = pdb_row(
                "Box::spread",
                "?spread@Box@@QAE?AUvec3@@_J0@Z",
                returned,
                &[("value", json!(null)), ("bonus", json!(null))],
            );
            row["calling_convention"] = json!("thiscall");
            let object = json!({"ptr": "struct Box", "size": 4});
            row["this"] = json!(true);
            let this =
                json!({"name": "this", "type": object, "location": {"entry_register": "ecx"}});
            row["params"].as_array_mut().unwrap().insert(0, this);
            let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &member, true);
            assert!(summary["signature"]["withheld"].is_null(), "{summary}");
            assert_eq!(
                shown[0],
                format!(
                    "{returned} __thiscall Box::spread(struct Box *this, long long value, long long bonus) {{"
                )
            );
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(reason.starts_with("the text uses st4, which"), "{reason}");
            assert!(shown[1].starts_with("    *st4 = "), "{}", shown[1]);
            assert!(shown[1].contains("this"), "{}", shown[1]);
            assert_eq!(shown[2], "    return st4;");
        }

        let plain = texts(&[
            "uint32_t sub_1000(uint32_t *rdx, uint32_t rcx, uint32_t rax) {",
            "    return *rdx + rcx + rax;",
            "}",
        ]);
        for returned in ["struct vec3", "struct plain"] {
            let row = pdb_row("make", "", returned, &[("source", json!(null))]);
            let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &plain, true);
            assert!(summary["signature"]["withheld"].is_null(), "{summary}");
            assert_eq!(
                summary["signature"]["decl"],
                format!("{returned} __cdecl make(long long source)")
            );
            let header = format!("{returned} __cdecl make(long long source) {{");
            assert_eq!(shown[..2], [header, plain[1].text.clone()]);
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(
                reason.starts_with("the text uses st4, st8, which"),
                "{reason}"
            );
        }
    }

    /// The model has no argument registers for x86-32, so one that a PDB
    /// states contradicts no prototype there. The object is in ecx, and no
    /// other parameter has a name. What cannot be right stays withheld.
    #[test]
    fn a_register_in_a_32_bit_pdb_names_the_object_alone() {
        let mut lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t *ecx, uint32_t rdx) {",
            "    return rdx + *ecx;",
            "}",
        ]);
        for line in &mut lines {
            line.text = line.text.replace("rdx", "edx");
        }
        let at = |register: &str| json!({"entry_register": register});
        let area = "?area@Box@@QBE_J_J@Z";
        let mut row = pdb_row("Box::area", area, INT64, &[("factor", at("edx"))]);
        row["calling_convention"] = json!("thiscall");
        row["this"] = json!(true);
        let object = json!({"ptr": "struct Box", "size": 4});
        let this = json!({"name": "this", "type": object, "location": at("ecx")});
        row["params"].as_array_mut().unwrap().insert(0, this);
        let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
        assert!(summary["signature"]["withheld"].is_null(), "{summary}");
        assert_eq!(
            summary["signature"]["decl"],
            "long long __thiscall Box::area(struct Box *this, long long factor)"
        );
        assert_eq!(
            shown[0],
            "long long __thiscall Box::area(struct Box *this, long long factor) {"
        );
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.starts_with("the text uses edx, which"), "{reason}");
        assert!(shown[1].starts_with("    return edx + "), "{}", shown[1]);
        assert!(shown[1].contains("this"), "{}", shown[1]);

        // The code takes two, the prototype has one, and no object.
        let row = pdb_row("make", "", INT64, &[("source", at("ecx"))]);
        let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
        assert_eq!(shown[0], "long long __cdecl make(long long source) {");
        assert_eq!(shown[1], lines[1].text);
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.starts_with("the text uses ecx, edx, which"),
            "{reason}"
        );

        // 0.2.4 may have given these each other's names.
        let live = json!({"register": "ecx"});
        let mixed = [("left", live), ("right", json!(null))];
        let row = pdb_row("make", "", INT64, &mixed);
        let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
        assert_eq!(shown[0], "uint32_t make(uint32_t *ecx, uint32_t edx) {");
        let reason = summary["signature"]["withheld"].as_str().unwrap();
        assert!(reason.contains("each other's names"), "{reason}");
        assert_eq!(summary["partial"], true);
    }

    /// AArch64 has the address of a large result in x8, in front of the
    /// parameters, and moves none of them. The header has it where the code
    /// uses it.
    #[test]
    fn the_address_of_a_result_in_x8_stands_in_front_of_the_parameters() {
        let show = |format: &str, returns: &str, params: &[&str], lines: &[&str]| {
            let params: Vec<_> = params.iter().map(|&name| (name, json!(null))).collect();
            let row = pdb_row("copy", "", returns, &params);
            shown_lines(&pdb_set(format, "aarch64", row), &lexed_lines(lines), true)
        };
        let one = [
            "void sub_1000(uint64_t *x8, uint64_t x0) {",
            "    *x8 = x0;",
            "}",
        ];
        for format in ["elf", "macho", "pe"] {
            let (shown, summary) = show(format, "struct vec3", &["n"], &one);
            assert_eq!(
                shown[0],
                "void __cdecl copy(struct vec3 *__return_storage_ptr__, long long n) {"
            );
            assert_eq!(shown[1], "    __return_storage_ptr__->x = n;");
            assert_eq!(
                summary["signature"]["decl"],
                "struct vec3 __cdecl copy(long long n)"
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }

        let none = ["void sub_1000(uint64_t *x8) {", "    *x8 = 1;", "}"];
        let (shown, _) = show("elf", "struct vec3", &[], &none);
        assert_eq!(
            shown[0],
            "void __cdecl copy(struct vec3 *__return_storage_ptr__) {"
        );
        // A parameter that only the code has.
        let two = [
            "void sub_1000(uint64_t *x8, uint64_t x0, uint64_t x1) {",
            "    *x8 = x0 + x1;",
            "}",
        ];
        for (declared, list, extra) in [
            (&["n"][..], ", long long n", "uses x1,"),
            (&[], "", "uses x0, x1,"),
        ] {
            let (shown, summary) = show("elf", "struct vec3", declared, &two);
            assert_eq!(
                shown[0],
                format!("void __cdecl copy(struct vec3 *__return_storage_ptr__{list}) {{")
            );
            let partial = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(partial.contains(extra), "{partial}");
            assert!(!partial.contains("x8"), "{partial}");
        }

        // C++ returns a class with a destructor of its own through memory at any
        // size, and Rust does so with four equal floating-point members. The
        // declaration states neither, and the code writes through x8.
        for returns in ["struct five", "struct quad", "struct Box", "struct token"] {
            let (shown, summary) = show("elf", returns, &["n"], &one);
            assert_eq!(
                shown[0],
                format!("void __cdecl copy({returns} *__return_storage_ptr__, long long n) {{")
            );
            assert!(summary["partial"].is_null(), "{summary}");
        }
        // A field the declared type does not have: the address keeps the type
        // the code gives it, and the parameters behind it are the declared ones.
        let other = [
            "struct s_1000_1 {",
            "    uint32_t field_0;",
            "    uint32_t field_4;",
            "};",
            "void sub_1000(struct s_1000_1 *x8, uint64_t x0) {",
            "    x8->field_4 = x0;",
            "}",
        ];
        let (shown, summary) = show("elf", "struct vec3", &["n"], &other);
        assert_eq!(
            shown[4],
            "void __cdecl copy(struct s_1000_1 *__return_storage_ptr__, long long n) {"
        );
        assert_eq!(names(&shown[5]), "    __return_storage_ptr__->field_4 = n;");
        let partial = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            partial.contains("the inferred type of __return_storage_ptr__: the text reads"),
            "{partial}"
        );
        // No struct to put there: the header stays as the code has it.
        for returns in [INT64, "void"] {
            let (shown, _) = show("elf", returns, &["n"], &one);
            assert!(
                shown[0].starts_with("void copy(uint64_t *x8, "),
                "{shown:?}"
            );
            assert_eq!(names(&shown[1]), "    *x8 = n;", "{returns}");
        }
        // What the code returns beside it keeps its inferred type.
        let both = [
            "uint64_t sub_1000(uint64_t *x8, uint64_t x0) {",
            "    *x8 = x0;",
            "    return 1;",
            "}",
        ];
        let (shown, summary) = show("elf", "struct vec3", &["n"], &both);
        assert_eq!(
            shown[0],
            "uint64_t __cdecl copy(struct vec3 *__return_storage_ptr__, long long n) {"
        );
        assert_eq!(names(&shown[1]), "    __return_storage_ptr__->x = n;");
        let partial = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(partial.contains("beside the result in memory"), "{partial}");
        // Where the code does not use the address the prototype is shown as it
        // is declared.
        let without = ["void sub_1000(uint64_t x0) {", "    g_10 = x0;", "}"];
        let (shown, _) = show("elf", "struct vec3", &["n"], &without);
        assert_eq!(shown[0], "struct vec3 __cdecl copy(long long n) {");
    }

    /// MSVC's constructors return the object, though the PDB says void.
    #[test]
    fn a_constructor_that_returns_its_object_says_so() {
        let row = || {
            pdb_row(
                "token::token",
                "??0token@@QEAA@_J@Z",
                "void",
                &[("v", json!(null))],
            )
        };
        let lines = lexed_lines(&[
            "uint64_t *sub_1000(uint64_t *rcx, uint64_t rdx) {",
            "    *rcx = rdx;",
            "    return rcx;",
            "}",
        ]);
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row()), &lines, true);
        assert_eq!(
            shown[0],
            "struct token *__cdecl token::token(struct token *this, long long v) {"
        );
        assert_eq!(names(&shown[1]), "    this->id = v;");
        assert_eq!(shown[2], "    return this;");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rcx, uint64_t rdx) {",
            "    *rcx = rdx;",
            "}",
        ]);
        let (shown, _) = shown_lines(&pdb_set("pe", "x86_64", row()), &lines, true);
        assert_eq!(
            shown[0],
            "void __cdecl token::token(struct token *this, long long v) {"
        );
        assert!(names_constructor("ns::Vec<ns::T>::Vec"));
        assert!(!names_constructor("ns::Vec<ns::Vec>::size"));
        assert!(!names_constructor("main"));
    }

    /// x86-32: the object is in ecx, the others are on the stack, where the
    /// text names them by their place.
    #[test]
    fn an_x86_32_member_function_names_its_object() {
        let mut row = pdb_row(
            "Box::area",
            "?area@Box@@QBE_J_J@Z",
            INT64,
            &[("factor", json!(null))],
        );
        row["calling_convention"] = json!("thiscall");
        let mut lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t *ecx, uint32_t rdx) {",
            "    return rdx + *ecx;",
            "}",
        ]);
        for line in &mut lines {
            // A parameter on the stack; the names are of one length.
            line.text = line.text.replace("rdx", "st4");
        }
        let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
        assert_eq!(
            shown[0],
            "long long __thiscall Box::area(const struct Box *this, long long factor) {"
        );
        assert!(shown[1].starts_with("    return st4 + "), "{}", shown[1]);
        assert!(shown[1].contains("this"), "{}", shown[1]);
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(reason.starts_with("the text uses st4, which"), "{reason}");
    }

    /// A member function has its prototype as the header whether or not the
    /// binary names it, whether or not its code uses the object, and also
    /// when its words cannot be matched but are as many as declared.
    #[test]
    fn a_32_bit_member_function_keeps_its_prototype_as_the_header() {
        let none = || json!(null);
        let member = |ty| [(THIS, "struct Box *", none()), ("a", ty, none())];
        for (ty, texts, header, body) in [
            (
                INT32,
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t stack_4) {",
                    "    sub_2000(ecx, stack_4);",
                ],
                "void __thiscall Box::set(struct Box *this, int a) {",
                "    sub_2000(this, a);",
            ),
            // The object is not in the header of the code, but in its body.
            (
                DOUBLE,
                [
                    "uint32_t sub_1000(uint32_t stack_4, uint32_t stack_8) {",
                    "    sub_2000(ecx, stack_4, stack_8);",
                ],
                "void __thiscall Box::set(struct Box *this, double a) {",
                "    sub_2000(this, stack_4, stack_8);",
            ),
            // Not matched: the declared words are one, the code has two.
            (
                INT32,
                [
                    "uint32_t sub_1000(uint32_t stack_4, uint32_t stack_8) {",
                    "    sub_2000(ecx, stack_4, stack_8);",
                ],
                "void __thiscall Box::set(struct Box *this, int a) {",
                "    sub_2000(this, stack_4, stack_8);",
            ),
        ] {
            for named in [false, true] {
                let set = pdb_set("pe", "i386", words_row("Box::set", "thiscall", &member(ty)));
                let mut lines = lexed_lines(&[texts[0], texts[1], "}"]);
                if named {
                    // The name of an export, as long as the other.
                    lines[0].text = lines[0].text.replace("sub_1000", "exported");
                }
                let (shown, summary) = shown_lines(&set, &lines, true);
                assert_eq!(shown[0], header, "{named} {summary}");
                assert_eq!(names(&shown[1]), body, "{named} {summary}");
                let reason = summary["signature"]["header_partial"].as_str();
                assert_eq!(
                    reason.is_some_and(|reason| {
                        reason.starts_with("the text uses stack_4, stack_8, which")
                    }),
                    body.contains("stack_"),
                    "{summary}"
                );
            }
        }
    }

    /// With another number of parameters than the prototype has, and no match,
    /// the header keeps those of the code, but for the object in ecx.
    #[test]
    fn a_32_bit_member_function_with_other_words_keeps_them() {
        let member = [
            (THIS, "struct Box *", json!(null)),
            ("a", INT32, json!(null)),
        ];
        let set = pdb_set("pe", "i386", words_row("Box::set", "thiscall", &member));
        let lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t ecx, uint32_t stack_4, uint32_t stack_8) {",
            "    sub_2000(ecx, stack_4, stack_8);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "void __thiscall Box::set(struct Box *this, int a) {"
        );
        assert_eq!(shown[1], "    sub_2000(this, stack_4, stack_8);");
        assert_eq!(
            summary["signature"]["header_partial"],
            "the text uses stack_4, stack_8, which the header does not declare: which parameter of the prototype each one is, is not known"
        );
        assert_eq!(summary["partial"], true);
    }

    /// The address of a structure result is the first word on the stack, also
    /// behind an object in ecx, and a parameter of eight bytes takes two.
    #[test]
    fn the_result_address_comes_first_among_the_words_of_32_bit_code() {
        let none = || json!(null);
        let object = (THIS, "struct Box *", none());
        let four = "uint32_t sub_1000(uint32_t ecx, uint32_t stack_4, uint32_t stack_8, uint32_t stack_c, uint32_t stack_10) {";
        let body = "    sub_2000(ecx, stack_4, stack_8, stack_c, stack_10);";
        for (convention, params, header, texts, shown_body) in [
            (
                "thiscall",
                vec![object.clone(), ("a", INT64, none()), ("b", INT32, none())],
                "struct vec3 *__thiscall Box::turn(struct Box *this, struct vec3 *__return_storage_ptr__, long long a, int b) {",
                [four, body],
                "    sub_2000(this, __return_storage_ptr__, stack_8, stack_c, b);",
            ),
            (
                "thiscall",
                vec![object, ("b", INT32, none()), ("a", DOUBLE, none())],
                "struct vec3 *__thiscall Box::turn(struct Box *this, struct vec3 *__return_storage_ptr__, int b, double a) {",
                [four, body],
                "    sub_2000(this, __return_storage_ptr__, b, stack_c, stack_10);",
            ),
            (
                "stdcall",
                vec![("a", INT64, none()), ("b", INT32, none())],
                "struct vec3 *__stdcall Box::turn(struct vec3 *__return_storage_ptr__, long long a, int b) {",
                [
                    "uint32_t sub_1000(uint32_t stack_4, uint32_t stack_8, uint32_t stack_c, uint32_t stack_10) {",
                    "    sub_2000(stack_4, stack_8, stack_c, stack_10);",
                ],
                "    sub_2000(__return_storage_ptr__, stack_8, stack_c, b);",
            ),
        ] {
            let mut row = words_row("Box::turn", convention, &params);
            row["return"] = json!("struct vec3");
            let set = pdb_set("pe", "i386", row.clone());
            let lines = lexed_lines(&[texts[0], texts[1], "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], header, "{summary}");
            assert_eq!(names(&shown[1]), shown_body, "{summary}");
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(reason.contains("a word of a parameter"), "{reason}");

            // One word less than the prototype needs: nothing on the stack
            // has a name, the object keeps its own.
            let cut = |text: &str| {
                text.replace(", uint32_t stack_10", "")
                    .replace(", stack_10", "")
            };
            let texts = texts.map(cut);
            let lines = lexed_lines(&[&texts[0], &texts[1], "}"]);
            let (shown, _) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
            assert_eq!(shown[1], texts[1].replace("ecx", "this"));
        }
    }

    /// Rows of one word each, as a PDB of 32-bit code has them.
    fn words_row(name: &str, convention: &str, params: &[(&str, &str, Value)]) -> Value {
        let mut row = pdb_row(name, "", "void", &[]);
        row["calling_convention"] = json!(convention);
        row["this"] = json!(params.first().is_some_and(|(name, ..)| *name == THIS));
        let params = params.iter().map(|(name, ty, location)| {
            let ty = match ty.strip_suffix(" *") {
                Some(to) => json!({"ptr": to, "size": 4}),
                None => json!(ty),
            };
            json!({"name": name, "type": ty, "location": location})
        });
        row["params"] = params.collect();
        row
    }

    #[test]
    fn the_arguments_of_a_32_bit_header_end_where_other_registers_begin() {
        for (names, count) in [
            (&[][..], 0),
            (&["stack_4", "stack_8", "ebx", "esi"], 2),
            (&["stack_4", "ecx"], 1),
            (&["ecx"], 1),
            (&["edx"], 0),
            (&["edx", "stack_4"], 2),
            (&["stack_4", "edx"], 1),
            (&["ecx", "edx"], 2),
            (&["ecx", "edx", "esi"], 2),
            (&["ecx", "edx", "stack_4", "ebp"], 3),
            (&["ecx", "stack_4", "edx"], 2),
            (&["eax", "edx"], 0),
        ] {
            assert_eq!(x86_arguments(names), count, "{names:?}");
        }
    }

    /// 32-bit code declares the registers it reads beside its arguments, as
    /// ebx and esi in front of a `push`. The prototype has none of them and
    /// stays the header, and the answer names them.
    #[test]
    fn registers_beside_the_arguments_of_32_bit_code_keep_the_prototype() {
        let none = || json!(null);
        let show = |set: &AnnotationSet, header: &str, body: &str| {
            let lines = [format!("uint32_t sub_1000({header}) {{"), body.to_owned()];
            let mut lines = words_lines(&[&lines[0], &lines[1], "}"]);
            for line in &mut lines {
                line.text = line.text.replace("rsi", "esi").replace("rdi", "edi");
            }
            shown_lines(set, &lines, true)
        };
        // A public symbol: the decorated name has the types alone.
        let decorated = |convention: &str, params: &[(&str, &str, Value)]| {
            let mut row = words_row("write", convention, params);
            row["public"] = json!(true);
            row["prototype"] = json!(store::PROTOTYPE_DECORATED_NAME);
            pdb_set("pe", "i386", row)
        };
        let two = [("", INT32, none()), ("", INT32, none())];
        let named = [
            ("a", INT32, none()),
            ("b", INT32, none()),
            ("c", INT32, none()),
        ];
        let user = target_signature("pe", "i386", "void write(int a, int b)");
        for (set, header, body, expected, shown_body, beside) in [
            (
                decorated("stdcall", &two),
                "uint32_t stack_4, uint32_t stack_8, uint32_t rsi, uint32_t rdi",
                "    sub_2000(stack_4, stack_8, rsi, rdi);",
                "void __stdcall write(int stack_4, int stack_8) {",
                "    sub_2000(stack_4, stack_8, esi, edi);",
                "esi, edi, which the prototype does not pass: the values they have",
            ),
            (
                decorated("cdecl", &[]),
                "uint32_t ecx",
                "    sub_2000(ecx);",
                "void __cdecl write(void) {",
                "    sub_2000(ecx);",
                "ecx, which the prototype does not pass: the value it has",
            ),
            (
                decorated("stdcall", &two[..1]),
                "uint32_t stack_4, uint32_t ecx",
                "    sub_2000(stack_4, ecx);",
                "void __stdcall write(int stack_4) {",
                "    sub_2000(stack_4, ecx);",
                "ecx, which the prototype does not pass: the value it has",
            ),
            // As the optimizer passes them, whatever is declared.
            (
                pdb_set("pe", "i386", words_row("write", "stdcall", &named)),
                "uint32_t ecx, uint32_t rdx, uint32_t stack_4, uint32_t rsi",
                "    sub_2000(ecx, rdx, stack_4, rsi);",
                "void __stdcall write(int a, int b, int c) {",
                "    sub_2000(a, b, c, esi);",
                "esi, which the prototype does not pass: the value it has",
            ),
            (
                user,
                "uint32_t stack_4, uint32_t stack_8, uint32_t rsi",
                "    sub_2000(stack_4, stack_8, rsi);",
                "void write(int a, int b) {",
                "    sub_2000(a, b, esi);",
                "esi, which the prototype does not pass: the value it has",
            ),
        ] {
            let (shown, summary) = show(&set, header, body);
            assert_eq!(shown[0], expected, "{summary}");
            assert_eq!(names(&shown[1]), shown_body);
            assert_eq!(
                summary["signature"]["header_partial"],
                format!("the text uses {beside} at the entry")
            );
            assert_eq!(summary["partial"], true, "{summary}");
        }
        // The engine leaves the save of ebx out of the text and out of the
        // header, and says so in front of it: only esi is left to name.
        let set = decorated("stdcall", &two[..1]);
        for (header, body, reason) in [
            (
                "uint32_t stack_4, uint32_t rsi",
                "    sub_2000(stack_4, rsi);",
                json!(
                    "the text uses esi, which the prototype does not pass: the value it has at the entry"
                ),
            ),
            ("uint32_t stack_4", "    sub_2000(stack_4);", json!(null)),
        ] {
            let mut lines = words_lines(&[
                "// assumes: saves of ebx not shown",
                &format!("uint32_t sub_1000({header}) {{"),
                body,
                "}",
            ]);
            for line in &mut lines {
                line.text = line.text.replace("rsi", "esi");
            }
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], lines[0].text);
            assert_eq!(shown[1], "void __stdcall write(int stack_4) {");
            assert_eq!(summary["signature"]["header_partial"], reason);
            assert_eq!(summary["partial"].is_null(), reason.is_null(), "{summary}");
        }
        // One that no line of the body has is not mentioned.
        let set = decorated("stdcall", &two[..1]);
        let (shown, summary) = show(
            &set,
            "uint32_t stack_4, uint32_t rsi",
            "    sub_2000(stack_4);",
        );
        assert_eq!(shown[0], "void __stdcall write(int stack_4) {");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    /// Lines with `edx`, which the lexer above does not know as a parameter.
    fn words_lines(texts: &[&str]) -> Vec<SourceLine> {
        let mut lines = lexed_lines(texts);
        for line in &mut lines {
            line.text = line.text.replace("rdx", "edx");
        }
        lines
    }

    /// The code's own header does not take the register, and declares it for
    /// a `push`. The prototype has a parameter there.
    #[test]
    fn a_register_the_header_declares_is_not_declared_again() {
        let none = || json!(null);
        let member = [(THIS, "struct Box *", none()), ("a", INT32, none())];
        let row = |convention: &str| words_row("Box::set", convention, &member);
        let texts = [
            "uint32_t sub_1000(uint32_t stack_4) {",
            "    uint32_t ecx; /* value at entry, no parameter */",
            "    sub_2000(stack_4, ecx);",
            "}",
        ];
        let set = pdb_set("pe", "i386", row("thiscall"));
        let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(
            shown[0], "void __thiscall Box::set(struct Box *this, int a) {",
            "{summary}"
        );
        assert_eq!(shown[1], "", "{summary}");
        assert_eq!(names(&shown[2]), "    sub_2000(a, this);", "{summary}");

        // Nothing declares it here but this line.
        let row = words_row("set", "stdcall", &member[1..]);
        let set = pdb_set("pe", "i386", row);
        let (shown, summary) = shown_lines(&set, &lexed_lines(&texts), true);
        assert_eq!(shown[1], texts[1], "{summary}");
    }

    const INT32: &str = "base 4 signed int";
    const DOUBLE: &str = "base 8 float double";

    fn at(offset: i64) -> Value {
        json!({"base": "ebp", "offset": offset})
    }

    /// The code takes exactly the registers and words the convention gives
    /// the prototype, so each parameter has its name, or its type where the
    /// PDB states no names.
    #[test]
    fn a_32_bit_windows_function_names_the_words_it_takes() {
        let none = || json!(null);
        let ints = |a, b| [("a", INT32, a), ("b", INT32, b)];
        let member = || [(THIS, "struct Box *", none()), ("a", INT32, none())];
        let two = [
            "uint32_t sub_1000(uint32_t stack_4, uint32_t stack_8) {",
            "    sub_2000(stack_4 + stack_8);",
        ];
        for (row, texts, wanted) in [
            (
                words_row("add", "stdcall", &ints(none(), none())),
                two,
                ["void __stdcall add(int a, int b) {", "    sub_2000(a + b);"],
            ),
            (
                words_row("add", "cdecl", &ints(at(8), at(12))),
                two,
                ["void __cdecl add(int a, int b) {", "    sub_2000(a + b);"],
            ),
            (
                words_row(
                    "add",
                    "stdcall",
                    &[("", INT32, none()), ("", INT32, none())],
                ),
                two,
                [
                    "void __stdcall add(int stack_4, int stack_8) {",
                    "    sub_2000(stack_4 + stack_8);",
                ],
            ),
            (
                words_row("add", "fastcall", &ints(none(), none())),
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t rdx) {",
                    "    sub_2000(ecx + rdx);",
                ],
                [
                    "void __fastcall add(int a, int b) {",
                    "    sub_2000(a + b);",
                ],
            ),
            (
                words_row("Box::set", "thiscall", &member()),
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t stack_4) {",
                    "    sub_2000(ecx, stack_4);",
                ],
                [
                    "void __thiscall Box::set(struct Box *this, int a) {",
                    "    sub_2000(this, a);",
                ],
            ),
            // The function does not use its object.
            (
                words_row("Box::set", "thiscall", &member()),
                [
                    "uint32_t sub_1000(uint32_t stack_4) {",
                    "    sub_2000(stack_4);",
                ],
                [
                    "void __thiscall Box::set(struct Box *this, int a) {",
                    "    sub_2000(a);",
                ],
            ),
            // The second parameter is not used, and passed in registers
            // neither would be on the stack.
            (
                words_row("add", "cdecl", &ints(none(), none())),
                [
                    "uint32_t sub_1000(uint32_t stack_4) {",
                    "    sub_2000(stack_4);",
                ],
                ["void __cdecl add(int a, int b) {", "    sub_2000(a);"],
            ),
        ] {
            let set = pdb_set("pe", "i386", row);
            let (shown, summary) =
                shown_lines(&set, &words_lines(&[texts[0], texts[1], "}"]), true);
            assert_eq!(shown[0], wanted[0], "{summary}");
            assert_eq!(names(&shown[1]), wanted[1], "{summary}");
            assert!(summary["partial"].is_null(), "{summary}");
            assert!(summary["signature"]["application"].is_null(), "{summary}");
        }
    }

    /// A prototype somebody declares is matched with the registers of the code
    /// as one of a PDB is, and never without the same line. One whose
    /// convention has the registers needs none.
    #[test]
    fn a_declared_prototype_is_not_matched_by_registers_in_silence() {
        for (prototype, optimized) in [
            ("int f(int a, int b, int c)", true),
            ("int __cdecl f(int a, int b, int c)", true),
            ("int __stdcall f(int a, int b, int c)", true),
            ("int __fastcall f(int a, int b, int c)", false),
        ] {
            let set = target_signature("pe", "i386", prototype);
            let lines = words_lines(&[
                "uint32_t sub_1000(uint32_t ecx, uint32_t rdx, uint32_t stack_4) {",
                "    sub_2000(ecx + rdx, stack_4);",
                "}",
            ]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], format!("{prototype} {{"), "{summary}");
            assert_eq!(names(&shown[1]), "    sub_2000(a + b, c);", "{summary}");
            let said = summary["signature"]["application"].as_str();
            let expected = optimized.then_some(OPTIMIZED_PLACES);
            assert_eq!(said, expected, "{summary}");
            assert_eq!(summary["signature"]["source"], store::DECLARED);
        }
    }

    /// Microsoft's optimizer passes the first two parameters of one word in
    /// ecx and edx, whatever the function is declared as. The names follow
    /// from the registers the code takes, and the answer says so once.
    #[test]
    fn a_function_the_optimizer_passes_registers_names_them_and_says_how() {
        let none = || json!(null);
        let three = || {
            [
                ("a", INT32, none()),
                ("b", INT32, none()),
                ("c", INT32, none()),
            ]
        };
        let inferred = |summary: &Value| {
            let said = summary["signature"]["application"].as_str();
            said.is_some_and(|said| said.starts_with("inferred: the code takes ecx or edx"))
        };
        for (row, texts, wanted) in [
            (
                words_row("add", "cdecl", &three()),
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t rdx, uint32_t stack_4) {",
                    "    sub_2000(ecx + rdx, stack_4);",
                ],
                [
                    "void __cdecl add(int a, int b, int c) {",
                    "    sub_2000(a + b, c);",
                ],
            ),
            (
                words_row("add", "stdcall", &three()),
                [
                    "uint32_t sub_1000(uint32_t rdx, uint32_t stack_4) {",
                    "    sub_2000(rdx, stack_4);",
                ],
                [
                    "void __stdcall add(int a, int b, int c) {",
                    "    sub_2000(b, c);",
                ],
            ),
            // A `double` never takes a register.
            (
                words_row(
                    "add",
                    "cdecl",
                    &[
                        ("a", DOUBLE, none()),
                        ("b", INT32, none()),
                        ("c", INT32, none()),
                    ],
                ),
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t rdx) {",
                    "    sub_2000(ecx + rdx);",
                ],
                [
                    "void __cdecl add(double a, int b, int c) {",
                    "    sub_2000(b + c);",
                ],
            ),
        ] {
            let set = pdb_set("pe", "i386", row);
            let lines = words_lines(&[texts[0], texts[1], "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], wanted[0], "{summary}");
            assert_eq!(names(&shown[1]), wanted[1], "{summary}");
            assert!(summary["partial"].is_null(), "{summary}");
            assert!(inferred(&summary), "{summary}");
        }

        // The header of a cdecl function has a register its body never reads:
        // that alone does not say how the others are passed.
        for (params, texts, wanted) in [
            (
                &three()[..1],
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t rdx, uint32_t stack_4) {",
                    "    sub_2000(stack_4);",
                ],
                "    sub_2000(a);",
            ),
            (
                &three()[..],
                [
                    "uint32_t sub_1000(uint32_t ecx, uint32_t stack_4) {",
                    "    sub_2000(stack_4);",
                ],
                "    sub_2000(stack_4);",
            ),
        ] {
            let set = pdb_set("pe", "i386", words_row("add", "cdecl", params));
            let lines = words_lines(&[texts[0], texts[1], "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(names(&shown[1]), wanted, "{summary}");
            assert!(!inferred(&summary), "{summary}");
            // The declaration is the header. A word of the body it does not
            // name is listed.
            let known = params.len() == 1;
            let whole = [
                "void __cdecl add(int a, int b, int c) {",
                "void __cdecl add(int a) {",
            ];
            assert_eq!(shown[0], whole[usize::from(known)]);
            let reason = &summary["signature"]["header_partial"];
            assert_eq!(reason.is_null(), known, "{summary}");
            assert_eq!(summary["partial"].is_null(), known, "{summary}");
            assert!(
                known || reason.to_string().contains("the text uses stack_4"),
                "{summary}"
            );
        }

        // Both ways fit: `stack_4` is `a` in one and `c` in the other.
        let one = [
            "uint32_t sub_1000(uint32_t stack_4) {",
            "    sub_2000(stack_4);",
        ];
        // Here the PDB states the second for `c`, but the code takes no
        // register that would show it for the others.
        let mut stated = three();
        stated[2].2 = at(8);
        for row in [
            words_row("add", "cdecl", &three()),
            words_row("add", "stdcall", &three()),
            words_row("add", "cdecl", &stated),
            // Zword does not know this convention.
            words_row("add", "vectorcall", &three()),
        ] {
            let set = pdb_set("pe", "i386", row);
            let lines = words_lines(&[one[0], one[1], "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert!(
                shown[0].ends_with(" add(int a, int b, int c) {"),
                "{shown:?}"
            );
            assert_eq!(names(&shown[1]), one[1]);
            assert!(!inferred(&summary), "{summary}");
            let reason = summary["signature"]["header_partial"].as_str().unwrap();
            assert!(reason.ends_with("each one is, is not known"), "{reason}");
        }
    }

    /// Every number of stack words is matched as the convention has them, and
    /// one parameter more or less, or a place the PDB states elsewhere, never.
    #[test]
    fn the_words_of_32_bit_code_are_matched_only_when_all_of_them_agree() {
        for count in 1..=STACK_WORDS.len() + 2 {
            let names: Vec<String> = (0..count).map(|index| format!("p{index}")).collect();
            for (more, moved) in [(0, false), (1, false), (0, true)] {
                let params: Vec<_> = names
                    .iter()
                    .enumerate()
                    .map(|(index, name)| {
                        let place = 8 + 4 * index as i64 + 4 * i64::from(moved);
                        (name.as_str(), INT32, at(place))
                    })
                    .collect();
                let set = pdb_set("pe", "i386", words_row("f", "stdcall", &params));
                let words = (0..count + more).map(|index| format!("stack_{:x}", 4 * index + 4));
                let words: Vec<String> = words.collect();
                let header = format!(
                    "uint32_t sub_1000(uint32_t {}) {{",
                    words.join(", uint32_t ")
                );
                let used = |names: &[String]| format!("    sub_2000({});", names.join(", "));
                let body = used(&words);
                let (shown, _) = shown_lines(&set, &lexed_lines(&[&header, &body, "}"]), true);
                let fits = more == 0 && !moved && count <= STACK_WORDS.len();
                assert_eq!(
                    self::names(&shown[1]),
                    if fits { used(&names) } else { body },
                    "{count}"
                );
            }
        }
    }

    /// A name of the code that the shown header does not declare never stands
    /// in the text without a reason.
    #[test]
    fn a_name_the_32_bit_header_does_not_declare_has_a_reason() {
        let none = || json!(null);
        let words = [
            "uint32_t sub_1000(uint32_t stack_4, uint32_t stack_8, uint32_t stack_c) {",
            "    sub_2000(stack_4 + stack_8, stack_c);",
        ];
        let ints = || [("a", INT32, none()), ("b", INT32, none())];
        let wide = "each one is a word of a parameter that takes more than one";
        let unknown = "which parameter of the prototype each one is, is not known";
        for (row, formats, body, names, why) in [
            // `b` has its name; the words of the `double` keep theirs.
            (
                words_row(
                    "add",
                    "stdcall",
                    &[("a", DOUBLE, none()), ("b", INT32, none())],
                ),
                &["pe", "elf"][..],
                "    sub_2000(stack_4 + stack_8, b);",
                "stack_4, stack_8",
                wide,
            ),
            // As many words as declared, and a place that differs.
            (
                words_row(
                    "add",
                    "cdecl",
                    &[
                        ("a", INT32, at(12)),
                        ("b", INT32, at(8)),
                        ("c", INT32, at(16)),
                    ],
                ),
                &["pe"],
                words[1],
                "stack_4, stack_8, stack_c",
                unknown,
            ),
        ] {
            for format in formats {
                let mut row = row.clone();
                if *format == "elf" {
                    row["calling_convention"] = json!(null);
                }
                let set = pdb_set(format, "i386", row);
                let lines = lexed_lines(&[words[0], words[1], "}"]);
                let (shown, summary) = shown_lines(&set, &lines, true);
                assert!(shown[0].contains("add("), "{shown:?}");
                assert_eq!(self::names(&shown[1]), body);
                let reason = summary["signature"]["header_partial"].as_str().unwrap();
                assert_eq!(
                    reason,
                    format!("the text uses {names}, which the header does not declare: {why}")
                );
                assert_eq!(summary["partial"], true, "{summary}");
            }
        }

        // A register the code reads although its own header leaves it out,
        // as in `DName::operator+` of the 32-bit msvcrt.dll.
        let member = [(THIS, "struct Box *", none()), ("a", INT32, none())];
        let set = pdb_set("pe", "i386", words_row("Box::add", "thiscall", &member));
        let mut lines = lexed_lines(&[
            "uint32_t sub_1000(uint32_t stack_4) {",
            "    sub_2000(ecx, stack_4);",
            "}",
        ]);
        for token in &mut lines[1].tokens {
            if token.kind == TokenKind::Param && token.len == 3 {
                token.kind = TokenKind::Global;
            }
        }
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "void __thiscall Box::add(struct Box *this, int a) {"
        );
        assert_eq!(self::names(&shown[1]), "    sub_2000(this, a);");
        assert!(
            summary["signature"]["header_partial"].is_null(),
            "{summary}"
        );
        // No parameter of this one is in ecx.
        let row = words_row("add", "stdcall", &[("a", INT32, none())]);
        let (shown, summary) = shown_lines(&pdb_set("pe", "i386", row), &lines, true);
        assert_eq!(self::names(&shown[1]), "    sub_2000(ecx, a);");
        assert_eq!(
            summary["signature"]["header_partial"],
            "the text uses ecx, which neither the header nor the code's own parameters declare: the value it has at the entry"
        );

        // With one word more than declared none of them has a name.
        for (format, header) in [
            ("pe", "void __stdcall add(int a, int b) {"),
            ("elf", "void add(int a, int b) {"),
        ] {
            let mut row = words_row("add", "stdcall", &ints());
            if format == "elf" {
                row["calling_convention"] = none();
            }
            let set = pdb_set(format, "i386", row);
            let lines = lexed_lines(&[words[0], words[1], "}"]);
            let (shown, summary) = shown_lines(&set, &lines, true);
            assert_eq!(shown[0], header);
            assert_eq!(self::names(&shown[1]), words[1]);
            assert_eq!(
                summary["signature"]["header_partial"],
                format!(
                    "the text uses stack_4, stack_8, stack_c, which the header does not declare: {unknown}"
                )
            );
        }

        // Nothing is said of a name the text does not use.
        let swapped = [
            ("a", INT32, at(12)),
            ("b", INT32, at(8)),
            ("c", INT32, at(16)),
        ];
        let set = pdb_set("pe", "i386", words_row("add", "stdcall", &swapped));
        let lines = lexed_lines(&[words[0], "    sub_2000(1);", "}"]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void __stdcall add(int a, int b, int c) {");
        assert!(summary["partial"].is_null(), "{summary}");
    }

    #[test]
    fn tagged_union_stack_slot_and_pointer_guards_resolve_arms_and_enums() {
        const PKT_C: &str = r#"
            enum ProtoNo {
                PROTO_Login = 10,
                PROTO_Chat = 20
            };
            struct LoginData {
                uint32_t account_id;
                uint16_t world_id;
                uint8_t flags;
                uint8_t count;
                uint32_t tokens[4];
            };
            struct ChatData {
                uint32_t channel;
                char message[32];
            };
            union ProtoPayload {
                struct LoginData protoLogin;
                struct ChatData protoChat;
            };
            struct Packet {
                enum ProtoNo protoNo;
                uint32_t size;
                union ProtoPayload payload;
            };
        "#;
        let set = signature_set(PKT_C, "void handle_pkt(struct Packet *pkt)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t rdi) {",
            "    if (*(uint32_t*)rdi == 0xa) {",
            "        *(uint32_t*)(rdi + 8) = 42;",
            "        *(uint16_t*)(rdi + 0xc) = 7;",
            "    }",
            "    switch (*(uint32_t*)rdi) {",
            "    case 0x14:",
            "        *(uint32_t*)(rdi + 8) = 3;",
            "        *(uint64_t*)(rdi + 0xc) = 0x4142;",
            "        break;",
            "    }",
            "}",
        ]);
        let (shown, _) = shown_lines(&set, &lines, true);
        assert_eq!(names(&shown[1]), "    if (pkt->protoNo == PROTO_Login) {");
        assert_eq!(shown[2], "        pkt->payload.protoLogin.account_id = 42;");
        assert_eq!(shown[3], "        pkt->payload.protoLogin.world_id = 7;");
        assert_eq!(shown[7], "        pkt->payload.protoChat.channel = 3;");
        assert_eq!(
            shown[8],
            "        *(uint64_t*)pkt->payload.protoChat.message = 0x4142;"
        );

        // Stack-slot tag write scheduled after payload field writes in the same block,
        // plus address-of array member inside active union arm (`memcpy`).
        let mut set2 = signature_set(PKT_C, "void build_pkt(uint64_t src)");
        let mut sig_json = set2.get(store::SIGNATURE, "0x1000").unwrap().value.clone();
        sig_json["slots"] = serde_json::json!([{
            "offset": -64,
            "name": "pkt",
            "type": store::ty_to_json(&Ty::Named {
                kind: DefKind::Struct,
                name: "Packet".to_owned(),
            }),
            "base": "cfa"
        }]);
        set2.insert_for_tests(store::SIGNATURE, "0x1000", entry(sig_json));
        let lines2 = lexed_lines(&[
            "void sub_1000(uint64_t rdi) {",
            "    if (rdi != 0) {",
            "        *(uint32_t*)(rsp - 0x38) = 99;",
            "        *(uint32_t*)(rsp - 0x40) = 0xa;",
            "        memcpy(rsp - 0x30, rdi, 0x10);",
            "    }",
            "}",
        ]);
        let (shown2, _) = shown_lines(&set2, &lines2, true);
        assert_eq!(shown2[2], "        pkt.payload.protoLogin.account_id = 99;");
        assert_eq!(shown2[3], "        pkt.protoNo = PROTO_Login;");
        assert_eq!(
            shown2[4],
            "        memcpy(pkt.payload.protoLogin.tokens, src, 0x10);"
        );
    }

    #[test]
    fn opd_vtable_folding_ro_floats_and_variadic_capping() {
        // 1. Read-only float literal folding (big-endian IEEE-754 0.5f = 0x3f000000).
        let ro = vec![(0x10000u64, 0.5f32.to_be_bytes().to_vec())];
        assert_eq!(
            replace_ro_float_literals("    v1 = *(float*)0x10000 * x;", &ro, true),
            "    v1 = 0.5f * x;"
        );

        // 2. Bare vtable address naming.
        let mut syms = HashMap::new();
        syms.insert(0x19bc028u64, "&Demo::Camera::vftable".to_owned());
        assert_eq!(
            replace_bare_data_symbols("    *(uint32_t*)this = 0x19bc028;", &syms),
            "    *(uint32_t*)this = &Demo::Camera::vftable;"
        );

        // 3. Printf specifier counting & variadic capping.
        assert_eq!(
            count_printf_specifiers("\"hello world\\n\" /* 0x100 */"),
            Some(0)
        );
        assert_eq!(count_printf_specifiers("\"a=%u b=%% c=%*.*f\""), Some(4));

        let set = AnnotationSet::default();
        let resolvers = Resolvers::new(&set, &Abi::CELL_PPU_ILP32, Platform::Posix);
        let sig = Signature {
            ret: None,
            params: vec![
                (
                    "file".to_owned(),
                    Ty::Pointer {
                        to: Box::new(Ty::Base {
                            name: "char".to_owned(),
                            size: 1,
                            encoding: Encoding::Signed,
                        }),
                        size: 4,
                        reference: false,
                    },
                ),
                (
                    "fmt".to_owned(),
                    Ty::Pointer {
                        to: Box::new(Ty::Base {
                            name: "char".to_owned(),
                            size: 1,
                            encoding: Encoding::Signed,
                        }),
                        size: 4,
                        reference: false,
                    },
                ),
            ],
            variadic: true,
            calling_convention: None,
        };
        assert_eq!(
            rewrite_call_args_with_sig(
                "    Trace::Print(\"a.cpp\" /* 0x10 */, \"no specs\\n\" /* 0x20 */, v2) /* arguments inferred */;",
                "Trace::Print",
                &sig,
                true,
                &resolvers,
            ),
            "    Trace::Print(\"a.cpp\" /* 0x10 */, \"no specs\\n\" /* 0x20 */) /* arguments inferred */;"
        );

        // 4. Cell PPU `.opd` single-deref `->_vptr$[slot]` folding with vtable method lookup.
        let mut vars = HashMap::new();
        vars.insert(
            "ppc_r3".to_owned(),
            Var {
                name: Some("this".to_owned()),
                ty: Ty::Pointer {
                    to: Box::new(Ty::Named {
                        kind: DefKind::Struct,
                        name: "Demo::Handler".to_owned(),
                    }),
                    size: 4,
                    reference: false,
                },
                source: store::DEBUG_INFO.to_owned(),
                key: "ppc_r3".to_owned(),
                applied: true,
            },
        );
        let mut vslots = HashMap::new();
        vslots.insert(("Demo::Handler".to_owned(), 0), "Init".to_owned());
        vslots.insert(("Demo::Handler".to_owned(), 174 * 4), "OnReload".to_owned());
        let mut vptr_aliases = HashMap::new();
        vptr_aliases.insert("v2".to_owned(), ("this".to_owned(), "->"));
        let mut vslot_aliases = HashMap::new();
        vslot_aliases.insert("v24".to_owned(), ("this".to_owned(), "->", 174));
        assert_eq!(
            fold_cell_ppu_opd_calls(
                "    ((uint64_t (*)())(uint64_t)*(uint32_t*)((uint64_t)this->_vptr$[174]))(this);",
                &vars,
                &vslots,
                &resolvers,
                &vptr_aliases,
                &vslot_aliases,
            ),
            "    this->_vptr$->OnReload(this);"
        );
        assert_eq!(
            fold_cell_ppu_opd_calls(
                "    ((uint64_t (*)())(uint64_t)*(uint32_t*)((uint64_t)*(uint32_t*)((uint64_t)*(uint32_t*)this + 0x2b8)))(this);",
                &vars,
                &vslots,
                &resolvers,
                &vptr_aliases,
                &vslot_aliases,
            ),
            "    this->_vptr$->OnReload(this);"
        );
        assert_eq!(
            fold_cell_ppu_opd_calls(
                "    ((void (*)())(uint32_t)*this->_vptr$)(this);",
                &vars,
                &vslots,
                &resolvers,
                &vptr_aliases,
                &vslot_aliases,
            ),
            "    this->_vptr$->Init(this);"
        );
        assert_eq!(
            fold_cell_ppu_opd_calls(
                "    ((void (*)())*(uint32_t*)(v2 + 0x2b8))(this);",
                &vars,
                &vslots,
                &resolvers,
                &vptr_aliases,
                &vslot_aliases,
            ),
            "    this->_vptr$->OnReload(this);"
        );
        assert_eq!(
            fold_cell_ppu_opd_calls(
                "    ((void (*)())*(uint32_t*)v24)(this);",
                &vars,
                &vslots,
                &resolvers,
                &vptr_aliases,
                &vslot_aliases,
            ),
            "    this->_vptr$->OnReload(this);"
        );
    }
}
