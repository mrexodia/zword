//! The DWARF of a relocatable object, relocated to the addresses of its
//! layout.
//!
//! In a relocatable object the debug sections are not finished: an address
//! is an offset into a code or data section, and an offset into another
//! debug section (a name in `.debug_str`, a unit's abbreviations) is the
//! place of a relocation. An x86-64 or AArch64 assembler leaves zero there
//! and puts the value into the relocation row, so a reader of the bare bytes
//! takes the first string for every name and address 0 for every function.
//! ARM keeps the value in the section, where it is an offset that can equal
//! the layout address of another function.
//!
//! [`relocate`] applies the rows of those sections to bytes the caller read
//! (and expanded, when compressed), with the readers and the formulas of the
//! layout itself ([`super::layout`]). Only the types that state an address
//! or an offset are applied: `R_X86_64_64` and `R_X86_64_32`,
//! `R_AARCH64_ABS64` and `R_AARCH64_ABS32`, `R_ARM_ABS32`. [`Places`] knows
//! for each byte what the rows made of it, and the reader takes a name or an
//! address only from a value that is exactly what one row wrote.
//!
//! Everything read is untrusted. The rows are bounded as the layout bounds
//! them and read once, in pieces. A byte is written at most once: two rows
//! that share one leave both places unresolved, in either order.

use std::{
    collections::HashMap,
    fmt::Display,
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

use anyhow::{Context, Result, ensure};
use object::read::ReadRef;

use super::{
    Class, Formula, MAX_LOADED_SECTIONS, MAX_RELOCATIONS, MAX_SYMBOLS, SHF_ALLOC, SHN_ABS,
    SHN_COMMON, SHN_LORESERVE, SHN_UNDEF, SHT_REL, SHT_RELA, SHT_SYMTAB, Section, SymbolRow,
    allocated_sections, apply_aarch64, apply_x86, arm, extended_indices, name_sections,
    place_commons, read_sections, relocatable_architecture, relocation_row, symbol_row,
};

/// Rows of a relocation table read at a time.
const ROWS_READ: usize = 4096;
/// Examples of rows that were not applied, for the reply.
const MAX_EXAMPLES: usize = 3;
/// The section a layout puts the common symbols in.
const COMMON_SECTION: &str = ".zword.common";

/// Where a layout put the sections of its object.
#[derive(Debug, Clone, Default)]
pub struct Layout {
    /// The sections that have an address, in section-table order.
    sections: Vec<Placed>,
    /// Start and size of the zero-fill of the common symbols.
    common: Option<(u64, u64)>,
}

#[derive(Debug, Clone)]
struct Placed {
    name: String,
    address: u64,
    size: u64,
}

fn class_of(architecture: &str) -> Class {
    if architecture == "arm" {
        Class::Elf32
    } else {
        Class::Elf64
    }
}

/// The architecture of the relocatable object `data` holds, when it is one
/// that is laid out.
fn architecture<'a, D: ReadRef<'a>>(data: D) -> Result<&'static str> {
    data.read_bytes_at(0, 20)
        .ok()
        .and_then(relocatable_architecture)
        .context(
            "not a relocatable object of x86-64, AArch64 or little-endian 32-bit ARM: its debug \
             information is not relocated",
        )
}

/// Why the debug information of the relocatable object `data` holds is not
/// read, when its architecture is none that is laid out.
pub fn unsupported<'a, D: ReadRef<'a>>(data: D) -> Option<String> {
    architecture(data).err().map(|error| error.to_string())
}

/// The section headers of an object, with their names.
fn named_sections<'a, D: ReadRef<'a>>(data: D, class: Class) -> Result<Vec<Section>> {
    let (mut sections, names) = read_sections(data, class)?;
    let length = data.len().ok().context("reading the object's length")?;
    name_sections(&mut sections, names, usize::try_from(length)?)?;
    Ok(sections)
}

impl Layout {
    /// The addresses the laid-out `image` gives the sections of `object`.
    /// The image lists them in layout order from section 1.
    pub fn read<'a, 'b>(object: impl ReadRef<'a>, image: impl ReadRef<'b>) -> Result<Self> {
        let class = class_of(architecture(object)?);
        let sections = named_sections(object, class)?;
        let laid_out = named_sections(image, class).context("reading the layout")?;
        let mut order = allocated_sections(&sections);
        order.truncate(MAX_LOADED_SECTIONS);
        ensure!(
            laid_out.len() > order.len()
                && order
                    .iter()
                    .zip(&laid_out[1..])
                    .all(|(&index, placed)| sections[index].size == placed.size),
            "the stored layout is not one of this object"
        );
        let mut placed: Vec<(usize, u64)> = order
            .iter()
            .zip(&laid_out[1..])
            .map(|(&index, placed)| (index, placed.address))
            .collect();
        placed.sort_unstable();
        Ok(Layout {
            sections: placed
                .into_iter()
                .map(|(index, address)| Placed {
                    name: sections[index].name.clone(),
                    address,
                    size: sections[index].size,
                })
                .collect(),
            common: laid_out
                .iter()
                .find(|section| section.name == COMMON_SECTION)
                .map(|section| (section.address, section.size)),
        })
    }

    /// Address and size of each of `sections` that has a place in the
    /// layout, by index. The sections of the object's separate debug file
    /// are the same by name, order and size; where the two differ, none of
    /// that name has an address.
    fn addresses(&self, sections: &[Section]) -> HashMap<usize, (u64, u64)> {
        let mut placed: HashMap<&str, Vec<&Placed>> = HashMap::new();
        for section in &self.sections {
            placed.entry(&section.name).or_default().push(section);
        }
        let mut found: HashMap<&str, Vec<usize>> = HashMap::new();
        for (index, section) in sections.iter().enumerate() {
            if section.flags & SHF_ALLOC != 0 && section.size != 0 && section.kind != 0 {
                found.entry(&section.name).or_default().push(index);
            }
        }
        let mut addresses = HashMap::new();
        for (name, indices) in found {
            let Some(placed) = placed.get(name) else {
                continue;
            };
            let same = placed.len() == indices.len()
                && indices
                    .iter()
                    .zip(placed)
                    .all(|(&index, placed)| sections[index].size == placed.size);
            if same {
                for (index, placed) in indices.into_iter().zip(placed) {
                    addresses.insert(index, (placed.address, placed.size));
                }
            }
        }
        addresses
    }
}

/// The debug sections of one name, in one buffer. An object may have several
/// (a type unit has its own); a linker would join them the same way.
#[derive(Debug, Default)]
pub struct Joined {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    /// The section index of each part, its start in `bytes` and its length.
    pub parts: Vec<(usize, usize, usize)>,
}

/// One bit for each byte of a section. It holds no memory while none is set.
#[derive(Debug, Clone, Default)]
struct Bits(Vec<u64>);

impl Bits {
    /// Set `range` in a section of `length` bytes that holds it.
    fn set(&mut self, range: Range<usize>, length: usize) {
        if self.0.is_empty() {
            self.0 = vec![0; length.div_ceil(64)];
        }
        for at in range {
            self.0[at / 64] |= 1 << (at % 64);
        }
    }

    fn get(&self, at: usize) -> bool {
        self.any(at..at + 1)
    }

    /// Whether a bit of `range` is set.
    fn any(&self, range: Range<usize>) -> bool {
        let mut at = range.start;
        while at < range.end {
            let Some(word) = self.0.get(at / 64) else {
                return false;
            };
            let rest = word >> (at % 64);
            if rest != 0 {
                return at + (rest.trailing_zeros() as usize) < range.end;
            }
            at = (at / 64 + 1) * 64;
        }
        false
    }
}

/// What relocation made of one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// No row names a byte of it: it stands as the file has it.
    Plain,
    /// One row wrote it, exactly: an address of the layout.
    Address,
    /// One row wrote it, exactly: an offset into the debug section of this
    /// name, or into one that is not read.
    Offset(Option<&'static str>),
    /// A row that was not applied names a byte of it, or it is not exactly
    /// what one row wrote.
    Unresolved,
}

/// [`Places::targets`] of an address.
const TO_ADDRESS: usize = 0;
/// [`Places::targets`] of an offset into a section that is not read. Those
/// between are one more than an index of [`Places::names`].
const TO_OTHER: usize = 15;

/// What relocation did to the bytes of one [`Joined`] section, byte for
/// byte: a damaged row can begin in the middle of a value.
#[derive(Debug, Clone, Default)]
pub struct Places {
    /// Bytes a row wrote.
    written: Bits,
    /// The first byte of each row that was applied.
    starts: Bits,
    /// What the row states, in the bits of its first four bytes.
    targets: Bits,
    /// The first byte of each row that was not applied.
    refused: Bits,
    /// The bytes such a row may name ([`reach`]).
    failed: Bits,
    names: Vec<&'static str>,
    offsets_stand: bool,
}

impl Places {
    /// What the value in `range`, which is not empty, is.
    pub fn place(&self, range: Range<usize>) -> Place {
        let (start, end) = (range.start, range.end);
        if self.failed.any(range.clone()) {
            return Place::Unresolved;
        }
        if !self.written.any(range) {
            return Place::Plain;
        }
        let exactly = self.starts.get(start)
            && !self.starts.any(start + 1..end)
            && self.written.get(end - 1)
            && (self.starts.get(end) || !self.written.get(end));
        if !exactly {
            return Place::Unresolved;
        }
        // Every type that is applied writes four bytes or more.
        let target = (0..4).fold(0, |target, bit| {
            target | (usize::from(self.targets.get(start + bit)) << bit)
        });
        match target {
            TO_ADDRESS => Place::Address,
            target => Place::Offset(self.names.get(target - 1).copied()),
        }
    }

    /// Whether a row wrote a byte of `range`, or was to write from there on,
    /// for bytes that are no place of a relocation, such as a length or a
    /// member's offset.
    pub fn disturbed(&self, range: Range<usize>) -> bool {
        self.written.any(range.clone()) || self.refused.any(range)
    }

    /// The object has relocations for its addresses and none for its offsets
    /// between debug sections. A tool may have resolved those and dropped
    /// their rows (`eu-strip --reloc-debug-sections` does), or the rows are
    /// lost: the reader decides it for each unit by what stands in them.
    pub fn offsets_may_stand(&self) -> bool {
        self.offsets_stand
    }
}

/// The result of [`relocate`].
#[derive(Debug, Default)]
pub struct Relocated {
    places: HashMap<&'static str, Places>,
    pub applied: u64,
    pub unresolved: u64,
    /// The first rows that were not applied, and why.
    pub examples: Vec<String>,
}

impl Relocated {
    /// The places of the section `name`, for the sections that were given.
    pub fn places(&self, name: &str) -> Option<&Places> {
        self.places.get(name)
    }

    /// How many rows were not applied, for a reply.
    pub fn note(&self) -> String {
        if self.unresolved == 0 {
            return "the object has no relocation for them".to_owned();
        }
        format!(
            "{} of the {} relocations of its debug sections were not applied (first: {})",
            self.unresolved,
            self.unresolved + self.applied,
            self.examples.join("; ")
        )
    }
}

/// The bytes a relocation type writes when it states an address or an
/// offset; None for every type that is not applied to a debug section.
fn width(architecture: &str, kind: u32) -> Option<usize> {
    match (architecture, kind) {
        // R_X86_64_64, R_X86_64_32
        ("x86_64", 1) => Some(8),
        ("x86_64", 10) => Some(4),
        // R_AARCH64_ABS64, R_AARCH64_ABS32
        ("aarch64", 257) => Some(8),
        ("aarch64", 258) => Some(4),
        // R_ARM_ABS32
        ("arm", 2) => Some(4),
        _ => None,
    }
}

/// The bytes that count as named by a row that is not applied: those its
/// type writes, and for a type of no known width as many as any type of the
/// class writes.
fn reach(architecture: &str, kind: u32) -> usize {
    let known = match (architecture, kind) {
        ("arm", _) => Some(4),
        // R_X86_64_DTPOFF32, R_X86_64_TPOFF32: where a thread-local variable
        // lies. The next entry follows directly.
        ("x86_64", 21 | 23) => Some(4),
        ("x86_64", _) => super::x86_width(kind),
        _ => super::aarch64_width(kind),
    };
    known.map_or(8, |width| width as usize)
}

/// `R_*_NONE`: no relocation.
fn is_none(architecture: &str, kind: u32) -> bool {
    kind == 0 || (architecture == "aarch64" && kind == 256)
}

/// What a symbol names, for the value of a relocation.
struct Target {
    /// S without the symbol's own value.
    base: u64,
    /// The symbol's value in its section.
    value: u64,
    /// The size of what it lies in: S + A stays inside or at its end.
    size: u64,
    /// [`TO_ADDRESS`], or which debug section it is an offset into.
    into: usize,
}

struct Symbols<'a> {
    table: &'a [u8],
    extended: Option<&'a [u8]>,
    class: Class,
    sections: &'a [Section],
    /// Address and size of the sections the layout places.
    addresses: HashMap<usize, (u64, u64)>,
    commons: HashMap<usize, u64>,
    /// The index of the [`Joined`] buffer of each debug section, and its
    /// start and length there.
    joined: HashMap<usize, (usize, usize, usize)>,
}

impl Symbols<'_> {
    fn row(&self, index: usize) -> Option<SymbolRow> {
        symbol_row(self.table, index, self.class, self.extended)
    }

    fn target(&self, index: usize) -> Result<Target, &'static str> {
        let symbol = self
            .row(index)
            .ok_or("its symbol is past the end of the table")?;
        if index == 0 {
            return Err("it names no symbol");
        }
        // Bit 0 of an ARM function symbol says Thumb; debug information
        // states the address of the instruction.
        let thumb = self.class == Class::Elf32 && arm::is_function_type(symbol.info & 0xf);
        let value = if thumb {
            symbol.value & !1
        } else {
            symbol.value
        };
        let section = match symbol.shndx {
            shndx if shndx == u32::from(SHN_UNDEF) => return Err("its symbol is undefined"),
            shndx if shndx == u32::from(SHN_ABS) => return Err("its symbol is in no section"),
            shndx if shndx == u32::from(SHN_COMMON) => {
                let base = *self
                    .commons
                    .get(&index)
                    .ok_or("its common symbol has no address in the layout")?;
                return Ok(Target {
                    base,
                    value: 0,
                    size: symbol.size,
                    into: TO_ADDRESS,
                });
            }
            shndx if shndx >= u32::from(SHN_LORESERVE) && shndx < 0x1_0000 => {
                return Err("its symbol is in no section");
            }
            shndx => shndx as usize,
        };
        if let Some(&(index, start, length)) = self.joined.get(&section) {
            return Ok(Target {
                base: start as u64,
                value,
                size: length as u64,
                into: index + 1,
            });
        }
        if let Some(&(base, size)) = self.addresses.get(&section) {
            return Ok(Target {
                base,
                value,
                size,
                into: TO_ADDRESS,
            });
        }
        match self.sections.get(section) {
            None => Err("its symbol names a section the object does not have"),
            Some(section) if section.flags & SHF_ALLOC != 0 => {
                Err("its section has no address in the layout")
            }
            // Debug information that is not read, such as line numbers.
            Some(_) => Ok(Target {
                base: 0,
                value,
                size: u64::MAX,
                into: TO_OTHER,
            }),
        }
    }
}

struct Table {
    /// The [`Joined`] buffer, and the start and length of the part in it.
    joined: usize,
    start: usize,
    length: usize,
    offset: u64,
    rows: usize,
    rela: bool,
}

/// Apply the relocations of the debug sections `joined` of the object
/// `data`, with the addresses of `layout` (None: no address is known, and
/// none is stated). `file` is the same object; its relocation tables are
/// read from it in pieces.
pub fn relocate<'a, D: ReadRef<'a>>(
    data: D,
    file: &mut (impl Read + Seek),
    joined: &mut [Joined],
    layout: Option<&Layout>,
) -> Result<Relocated> {
    let architecture = architecture(data)?;
    let class = class_of(architecture);
    let sections = named_sections(data, class)?;
    let read = |section: &Section| {
        data.read_bytes_at(section.offset, section.size)
            .ok()
            .with_context(|| format!("section {} extends past the object", section.name))
    };
    let symtab = sections
        .iter()
        .position(|section| section.kind == SHT_SYMTAB);
    let table = symtab
        .map(|index| read(&sections[index]))
        .transpose()?
        .unwrap_or_default();
    let count = table.len() / class.symbol_bytes();
    ensure!(count <= MAX_SYMBOLS, "symbol table has {count} rows");
    let mut symbols = Symbols {
        table,
        extended: symtab
            .and_then(|index| extended_indices(&sections, index))
            .map(read)
            .transpose()?,
        class,
        sections: &sections,
        addresses: layout
            .map(|layout| layout.addresses(&sections))
            .unwrap_or_default(),
        commons: HashMap::new(),
        joined: HashMap::new(),
    };
    if let Some((start, size)) = layout.and_then(|layout| layout.common) {
        let rows = (0..count).filter_map(|index| {
            let symbol = symbols.row(index)?;
            (symbol.shndx == u32::from(SHN_COMMON)).then_some((index, symbol.value, symbol.size))
        });
        let (placed, _, end) = place_commons(rows, start)?;
        // A debug file with other common symbols is not of this object.
        if end - start == size {
            symbols.commons = placed;
        }
    }
    ensure!(joined.len() < TO_OTHER, "too many kinds of debug section");
    let names: Vec<&'static str> = joined.iter().map(|buffer| buffer.name).collect();
    for (index, buffer) in joined.iter().enumerate() {
        ensure!(
            u32::try_from(buffer.bytes.len()).is_ok(),
            "{} is too large to relocate",
            buffer.name
        );
        for &(section, start, length) in &buffer.parts {
            symbols.joined.insert(section, (index, start, length));
        }
    }

    // The tables, with the bounds of a layout: the rows in all, and tables
    // that share bytes.
    let length = data.len().ok().context("reading the object's length")?;
    let mut tables: Vec<Table> = Vec::new();
    let (mut total_rows, mut total_bytes) = (0usize, 0u64);
    for section in &sections {
        if !matches!(section.kind, SHT_RELA | SHT_REL) {
            continue;
        }
        let Some(&(index, start, part)) = symbols.joined.get(&(section.info as usize)) else {
            continue;
        };
        let rela = section.kind == SHT_RELA;
        let rows = usize::try_from(section.size)? / class.relocation_bytes(rela);
        total_rows = total_rows.saturating_add(rows);
        total_bytes = total_bytes.saturating_add(section.size);
        ensure!(
            total_rows <= MAX_RELOCATIONS && total_bytes <= length,
            "the debug sections have more than {MAX_RELOCATIONS} relocations, or relocation \
             tables that share bytes"
        );
        ensure!(
            Some(section.link as usize) == symtab,
            "{} names another symbol table than the object's",
            section.name
        );
        tables.push(Table {
            joined: index,
            start,
            length: part,
            offset: section.offset,
            rows,
            rela,
        });
    }

    let mut out = Relocated::default();
    let (mut addresses, mut offsets) = (false, false);
    for (index, buffer) in joined.iter_mut().enumerate() {
        let mut places = Places {
            names: names.clone(),
            ..Default::default()
        };
        let whole = buffer.bytes.len();
        for table in tables.iter().filter(|table| table.joined == index) {
            let part = table.start..table.start + table.length;
            let width = class.relocation_bytes(table.rela);
            let mut raw = vec![0u8; ROWS_READ.min(table.rows) * width];
            for first in (0..table.rows).step_by(ROWS_READ) {
                let rows = (table.rows - first).min(ROWS_READ);
                let raw = &mut raw[..rows * width];
                // `data` may read through the same handle.
                file.seek(SeekFrom::Start(table.offset + (first * width) as u64))?;
                file.read_exact(raw)
                    .with_context(|| format!("reading the relocations of {}", buffer.name))?;
                for row in raw.chunks_exact(width) {
                    let row = relocation_row(row, class, table.rela)?;
                    if is_none(architecture, row.kind) {
                        continue;
                    }
                    // Strings and abbreviations hold neither.
                    ensure!(
                        !matches!(
                            buffer.name,
                            ".debug_str" | ".debug_line_str" | ".debug_abbrev"
                        ),
                        "{} has relocations, and states no address and no offset",
                        buffer.name
                    );
                    let mut fail = |why: &dyn Display| {
                        out.unresolved += 1;
                        if out.examples.len() < MAX_EXAMPLES {
                            out.examples.push(format!(
                                "type {} at {}+0x{:x}: {why}",
                                row.kind, buffer.name, row.offset
                            ));
                        }
                    };
                    let Some(offset) = usize::try_from(row.offset)
                        .ok()
                        .filter(|&offset| offset < table.length)
                    else {
                        fail(&"outside its section");
                        continue;
                    };
                    let at = table.start + offset;
                    match apply(
                        architecture,
                        &symbols,
                        &row,
                        &mut buffer.bytes[part.clone()],
                        |range| {
                            places
                                .written
                                .any(part.start + range.start..part.start + range.end)
                        },
                    ) {
                        Ok((width, into)) => {
                            out.applied += 1;
                            places.written.set(at..at + width, whole);
                            places.starts.set(at..at + 1, whole);
                            for bit in (0..4).filter(|bit| (into >> bit) & 1 != 0) {
                                places.targets.set(at + bit..at + bit + 1, whole);
                            }
                            addresses |= into == TO_ADDRESS;
                            offsets |= into != TO_ADDRESS;
                        }
                        Err(why) => {
                            fail(&why);
                            let end = part.end.min(at + reach(architecture, row.kind));
                            places.failed.set(at..end, whole);
                            places.refused.set(at..at + 1, whole);
                        }
                    }
                }
            }
        }
        out.places.insert(buffer.name, places);
    }
    for places in out.places.values_mut() {
        places.offsets_stand = addresses && !offsets;
    }
    Ok(out)
}

/// Apply one row to `section`, unless a row `wrote` one of its bytes: the
/// addend of `SHT_REL` stands in them. The bytes written and what the value
/// is ([`Target::into`]), or why nothing was written.
fn apply(
    architecture: &str,
    symbols: &Symbols<'_>,
    row: &super::RelocationRow,
    section: &mut [u8],
    wrote: impl FnOnce(Range<usize>) -> bool,
) -> Result<(usize, usize), String> {
    let width = width(architecture, row.kind).ok_or("unsupported type")?;
    let start = row.offset as usize;
    let range = start..start.checked_add(width).ok_or("outside its section")?;
    let field = section
        .get_mut(range.clone())
        .ok_or("outside its section")?;
    if wrote(range) {
        return Err("another relocation writes the same bytes".to_owned());
    }
    let target = symbols.target(row.symbol)?;
    let mut stored = [0u8; 4];
    stored.copy_from_slice(&field[..4]);
    let addend = match row.addend {
        Some(addend) => addend,
        None if architecture == "arm" => {
            arm::implicit_addend(row.kind, &stored).ok_or("unsupported type")?
        }
        None => return Err("REL (implicit addend) table".to_owned()),
    };
    // Where S + A lies in what the symbol names. Past its end it would be
    // the address or the string of something else.
    let inside = target
        .value
        .checked_add_signed(addend)
        .is_some_and(|value| value <= target.size);
    if !inside {
        return Err("it names a place outside its symbol's section".to_owned());
    }
    let s = target.base.wrapping_add(target.value);
    match architecture {
        "arm" => {
            let formula = arm::Formula {
                symbol: arm::Resolved {
                    address: s,
                    mode: None,
                },
                a: addend,
                p: 0,
                slot: None,
                got: 0,
            };
            arm::apply(row.kind, &formula, &stored, field)?;
        }
        _ => {
            let formula = Formula {
                s,
                a: addend,
                p: 0,
                z: 0,
                g: None,
                got: 0,
            };
            if architecture == "x86_64" {
                apply_x86(row.kind, &formula, field)?;
            } else {
                apply_aarch64(row.kind, &formula, field)?;
            }
        }
    }
    Ok((width, target.into))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::types::{
        dwarf::{self, Sections},
        model::{DebugInfo, DebugLimits, DefKind},
    };

    const NAMES: [&str; 11] = [
        ".debug_info",
        ".debug_abbrev",
        ".debug_str",
        ".debug_line_str",
        ".debug_str_offsets",
        ".debug_addr",
        ".debug_ranges",
        ".debug_rnglists",
        ".debug_types",
        ".debug_loc",
        ".debug_loclists",
    ];
    /// The objects of two units; see tests/fixtures/object_dwarf/README.md.
    const PAIRS: [&str; 6] = [
        "pair-x86_64.o",
        "sections-x86_64.o",
        "pair-aarch64.o",
        "pair-arm.o",
        "clang-x86_64.o",
        "clang-arm.o",
    ];

    fn fixture(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/object_dwarf")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn laid_out(object: &[u8]) -> Vec<u8> {
        crate::elf_rel::layout(object, &"0".repeat(64))
            .unwrap()
            .bytes
    }

    fn sections_of(object: &[u8]) -> Vec<Section> {
        named_sections(object, class_of(architecture(object).unwrap())).unwrap()
    }

    fn joined(object: &[u8]) -> Vec<Joined> {
        let sections = sections_of(object);
        let mut all = Vec::new();
        for name in NAMES {
            let mut buffer = Joined {
                name,
                ..Default::default()
            };
            for (index, section) in sections.iter().enumerate() {
                if section.name == name {
                    let start = buffer.bytes.len();
                    let at = section.offset as usize;
                    buffer
                        .bytes
                        .extend_from_slice(&object[at..at + section.size as usize]);
                    buffer.parts.push((index, start, section.size as usize));
                }
            }
            if !buffer.parts.is_empty() {
                all.push(buffer);
            }
        }
        all
    }

    /// Read the debug information of `object` with the layout `image`.
    fn read_with(object: &[u8], image: &[u8]) -> Result<(DebugInfo, Relocated, Vec<Joined>)> {
        read_named(object, image, None)
    }

    /// Function symbols with the addresses of the layout.
    #[derive(Debug)]
    struct Named(Vec<(String, u64)>);

    impl dwarf::FunctionSymbols for Named {
        fn has(&self, address: u64, name: &str) -> bool {
            self.0.iter().any(|row| row.0 == name && row.1 == address)
        }
    }

    fn read_named(
        object: &[u8],
        image: &[u8],
        symbols: Option<&Named>,
    ) -> Result<(DebugInfo, Relocated, Vec<Joined>)> {
        let layout = Layout::read(object, image)?;
        let mut joined = joined(object);
        let relocated = relocate(object, &mut Cursor::new(object), &mut joined, Some(&layout))?;
        let get = |name: &str| {
            joined
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| &buffer.bytes[..])
        };
        let sections = Sections {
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
            loclists: get(".debug_loclists"),
            relocated: Some(&relocated),
            symbols: symbols.map(|symbols| symbols as &dyn dwarf::FunctionSymbols),
        };
        let arch = match architecture(object)? {
            "x86_64" => dwarf::Arch::X86_64,
            "aarch64" => dwarf::Arch::Aarch64,
            _ => dwarf::Arch::Arm,
        };
        let info = dwarf::read(&sections, true, arch, &DebugLimits::default());
        Ok((info, relocated, joined))
    }

    fn read(object: &[u8]) -> (DebugInfo, Relocated) {
        let (info, relocated, _) = read_with(object, &laid_out(object)).unwrap();
        (info, relocated)
    }

    /// Name and layout address of the object's defined function and data
    /// symbols, from its symbol table and not from its debug information.
    fn symbols_of(object: &[u8]) -> Vec<(String, u64, bool)> {
        let sections = sections_of(object);
        let class = class_of(architecture(object).unwrap());
        let layout = Layout::read(object, &laid_out(object)[..]).unwrap();
        let addresses = layout.addresses(&sections);
        let symtab = sections
            .iter()
            .find(|section| section.kind == SHT_SYMTAB)
            .unwrap();
        let bytes = |section: &Section| {
            &object[section.offset as usize..(section.offset + section.size) as usize]
        };
        let strings = bytes(&sections[symtab.link as usize]);
        let mut found = Vec::new();
        for index in 1..symtab.size as usize / class.symbol_bytes() {
            let row = symbol_row(bytes(symtab), index, class, None).unwrap();
            let function = row.info & 0xf == 2;
            if !function && row.info & 0xf != 1 {
                continue;
            }
            let base = if row.shndx == u32::from(SHN_COMMON) {
                // The one common symbol of the fixtures starts the section.
                layout.common.unwrap().0 - row.value
            } else {
                addresses[&(row.shndx as usize)].0
            };
            let name = strings[row.name as usize..]
                .split(|&byte| byte == 0)
                .next()
                .unwrap();
            let value = if function { row.value & !1 } else { row.value };
            found.push((
                String::from_utf8(name.to_vec()).unwrap(),
                base + value,
                function,
            ));
        }
        found
    }

    /// Every function and global of `info` is at the address its symbol has,
    /// and none has a name the symbol table does not give that address.
    fn assert_true(info: &DebugInfo, symbols: &[(String, u64, bool)], case: &str) {
        let symbol = |name: &str, address: u64, function: bool| {
            symbols
                .iter()
                .any(|row| row.0 == name && row.1 == address && row.2 == function)
        };
        for function in &info.functions {
            assert!(
                symbol(&function.name, function.low, true),
                "{case}: {} at 0x{:x}",
                function.name,
                function.low
            );
        }
        for global in &info.globals {
            assert!(
                symbol(&global.name, global.address, false),
                "{case}: {} at 0x{:x}",
                global.name,
                global.address
            );
        }
    }

    /// Clang lists the entry of a function of several blocks last. The
    /// symbol of the function says where it is, those of its blocks do not,
    /// and if two places have it neither is taken.
    #[test]
    fn the_symbol_says_where_a_split_function_begins() {
        let object = fixture("clang-x86_64.o");
        let image = laid_out(&object);
        let entries: Vec<(String, u64)> = symbols_of(&object)
            .into_iter()
            .filter(|row| row.2)
            .map(|(name, address, _)| (name, address))
            .collect();
        let entry = |name: &str| entries.iter().find(|row| row.0 == name).unwrap().1;
        let read = |symbols: Vec<(String, u64)>| {
            let (info, _, _) = read_named(&object, &image, Some(&Named(symbols))).unwrap();
            let low = |name: &str| {
                let function = info
                    .functions
                    .iter()
                    .find(|function| function.name == name)?;
                Some(function.low)
            };
            (low("axle_check"), low("axle_label"), info.problems.clone())
        };
        let (check, label) = (entry("axle_check"), entry("axle_label"));
        assert_eq!(
            read(entries.clone()),
            (Some(check), Some(label), Vec::new())
        );

        // The last block of axle_check begins at 0x13 of its section.
        let block = check + 0x13;
        let mut parts = entries.clone();
        for (name, address) in &mut parts {
            if name == "axle_check" {
                (*name, *address) = ("axle_check.__part.2".to_owned(), block);
            }
        }
        let mut twice = entries.clone();
        twice.push(("axle_check".to_owned(), block));
        for symbols in [parts, twice] {
            let (found, other, problems) = read(symbols);
            assert_eq!((found, other), (None, Some(label)));
            assert_eq!(problems.len(), 1, "{problems:?}");
            assert!(problems[0].starts_with("1 function with code in several places"));
        }
    }

    fn members(info: &DebugInfo, kind: DefKind, name: &str) -> Vec<(String, u64)> {
        info.types
            .iter()
            .find(|def| def.kind == kind && def.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.offset))
            .collect()
    }

    fn parameters(info: &DebugInfo, name: &str) -> Vec<String> {
        info.functions
            .iter()
            .find(|function| function.name == name)
            .unwrap_or_else(|| panic!("no {name}"))
            .params
            .iter()
            .map(|parameter| parameter.name.clone())
            .collect()
    }

    /// Both units of each object, with DWARF 4 and DWARF 5: names, members
    /// and addresses as `readelf` lists them.
    #[test]
    fn names_and_addresses_of_two_units_are_the_objects_own() {
        for name in PAIRS {
            let object = fixture(name);
            let (info, relocated) = read(&object);
            // Its two functions of several blocks list the entry last, and
            // the reader is given no symbols.
            let blocks = name == "clang-x86_64.o";
            if blocks {
                assert_eq!(info.problems.len(), 1, "{:?}", info.problems);
                assert!(info.problems[0].starts_with("2 functions with code in several places"));
            } else {
                assert!(!info.is_partial(), "{name}: {:?}", info.problems);
            }
            assert_eq!(info.units, 2, "{name}");
            assert!(relocated.applied > 40, "{name}: {}", relocated.applied);
            // The offset of `axle_spin` in thread-local storage, which GCC
            // for AArch64 does not state.
            let threads = u64::from(name != "pair-aarch64.o");
            assert_eq!(
                relocated.unresolved, threads,
                "{name}: {:?}",
                relocated.examples
            );
            let mut functions: Vec<&str> = info
                .functions
                .iter()
                .map(|function| function.name.as_str())
                .collect();
            functions.sort_unstable();
            let all = [
                "axle_check",
                "axle_label",
                "axle_weigh",
                "wheel_count",
                "wheel_turns",
            ];
            assert_eq!(functions, all[if blocks { 2 } else { 0 }..], "{name}");
            let mut globals: Vec<&str> = info
                .globals
                .iter()
                .map(|global| global.name.as_str())
                .collect();
            globals.sort_unstable();
            assert_eq!(
                globals,
                [
                    "axle_mark",
                    "axle_total",
                    "spare",
                    "wheel_first",
                    "wheel_limit"
                ],
                "{name}"
            );
            assert_true(&info, &symbols_of(&object), name);
            let word = if name.ends_with("-arm.o") { 4 } else { 8 };
            let row = |name: &str, offset: u64| (name.to_owned(), offset);
            assert_eq!(
                members(&info, DefKind::Struct, "wheel"),
                [row("teeth", 0), row("next", word), row("kind", 2 * word)],
                "{name}"
            );
            assert_eq!(
                members(&info, DefKind::Struct, "axle"),
                [row("length", 0), row("load", word), row("label", 2 * word)],
                "{name}"
            );
            assert_eq!(
                members(&info, DefKind::Union, "load"),
                [row("whole", 0), row("half", 0)],
                "{name}"
            );
            assert_eq!(parameters(&info, "wheel_turns"), ["wheel", "times"]);
            assert_eq!(parameters(&info, "wheel_count"), ["start"]);
            assert_eq!(parameters(&info, "axle_weigh"), ["axle", "extra"]);
            if !blocks {
                assert_eq!(parameters(&info, "axle_check"), ["checked"]);
            }
        }
    }

    /// The sections of DWARF 5 that hold a unit's tables. Clang states no
    /// string and no address in `.debug_info` itself, and the two units of
    /// `ld -r` start at different places of each table. A row that is lost
    /// takes away the entry it is for and never shows that of another.
    #[test]
    fn tables_of_strings_addresses_and_ranges_are_relocated() {
        for name in ["clang-x86_64.o", "clang-arm.o"] {
            let object = fixture(name);
            let image = laid_out(&object);
            let symbols = symbols_of(&object);
            let (whole, relocated, joined) = read_with(&object, &image).unwrap();
            let sections = sections_of(&object);
            for (table, expected) in [
                (".debug_str_offsets", Place::Offset(Some(".debug_str"))),
                (".debug_addr", Place::Address),
            ] {
                let width = match expected {
                    Place::Address if name == "clang-x86_64.o" => 8,
                    _ => 4,
                };
                let places = relocated.places(table).unwrap();
                let bytes = joined
                    .iter()
                    .find(|buffer| buffer.name == table)
                    .unwrap()
                    .bytes
                    .len();
                let entries = (8..bytes)
                    .step_by(4)
                    .filter(|&at| at + width <= bytes && places.place(at..at + width) == expected)
                    .count();
                assert!(entries > 4, "{name}: {table}: {entries}");

                let index = sections
                    .iter()
                    .position(|section| section.name == table)
                    .unwrap();
                let rows = sections
                    .iter()
                    .find(|section| {
                        matches!(section.kind, SHT_REL | SHT_RELA) && section.info as usize == index
                    })
                    .unwrap();
                let (row, kind) = match rows.kind {
                    SHT_RELA => (24, 8),
                    _ => (8, 4),
                };
                for at in (0..rows.size as usize).step_by(row) {
                    let mut damaged = object.clone();
                    damaged[rows.offset as usize + at + kind] = 0xee;
                    let case = format!("{name}, {table}, row at {at}");
                    let (info, relocated, _) = read_with(&damaged, &image).unwrap();
                    assert_eq!(relocated.unresolved, 2, "{case}");
                    assert_true(&info, &symbols, &case);
                    assert_part(&info, &whole, &case);
                }
            }
        }
    }

    /// ARM keeps the offset in the section, and an offset over 64 KiB equals
    /// the layout address of another function.
    #[test]
    fn an_offset_that_equals_another_functions_address_names_the_right_one() {
        let object = fixture("far-arm.o");
        let (info, _) = read(&object);
        let at = |name: &str| {
            info.functions
                .iter()
                .find(|function| function.name == name)
                .unwrap()
                .low
        };
        assert_eq!(at("near_first"), 0x10000);
        assert_eq!(at("far_second"), 0x20000);
        assert_eq!(parameters(&info, "near_first"), ["nearest"]);
        assert_eq!(parameters(&info, "far_second"), ["farthest", "step"]);
        assert!(!info.is_partial(), "{:?}", info.problems);
    }

    /// A debug file kept beside its module has the module's addresses.
    #[test]
    fn a_separate_debug_file_gets_the_addresses_of_its_module() {
        let module = fixture("module.ko");
        let debug = fixture("module.ko.debug");
        let image = laid_out(&module);
        let layout = Layout::read(&module[..], &image[..]).unwrap();
        let mut buffers = joined(&debug);
        let relocated = relocate(
            &debug[..],
            &mut Cursor::new(&debug[..]),
            &mut buffers,
            Some(&layout),
        )
        .unwrap();
        let info = buffers
            .iter()
            .find(|buffer| buffer.name == ".debug_info")
            .unwrap();
        let addresses = |places: &Places| -> Vec<u64> {
            (0..info.bytes.len() - 8)
                .filter(|&at| places.place(at..at + 8) == Place::Address)
                .map(|at| u64::from_le_bytes(info.bytes[at..at + 8].try_into().unwrap()))
                .collect()
        };
        let stated = addresses(relocated.places(".debug_info").unwrap());
        for (name, address, _) in symbols_of(&module) {
            // axle_check has a range list, and its cold part is no function
            // of the debug information.
            if !name.starts_with("axle_check") {
                assert!(stated.contains(&address), "{name} at 0x{address:x}");
            }
        }
        // Without a layout, or with that of another object, no address.
        for layout in [None, Some(&Layout::default())] {
            let mut buffers = joined(&debug);
            let relocated = relocate(
                &debug[..],
                &mut Cursor::new(&debug[..]),
                &mut buffers,
                layout,
            )
            .unwrap();
            let places = relocated.places(".debug_info").unwrap();
            assert!(addresses(places).is_empty());
            assert!(relocated.applied > 0 && relocated.unresolved > 0);
        }
    }

    /// The rows of `.rela.debug_info` or `.rel.debug_info`: file offset of
    /// the first, bytes of one, and their number.
    fn info_rows(object: &[u8]) -> (usize, usize, usize) {
        let sections = sections_of(object);
        let class = class_of(architecture(object).unwrap());
        let info = sections
            .iter()
            .position(|section| section.name == ".debug_info")
            .unwrap();
        let table = sections
            .iter()
            .find(|section| {
                matches!(section.kind, SHT_REL | SHT_RELA) && section.info as usize == info
            })
            .unwrap();
        let width = class.relocation_bytes(table.kind == SHT_RELA);
        (table.offset as usize, width, table.size as usize / width)
    }

    /// What a damaged object gives is part of what the whole one gives: the
    /// same names, members, types and prototypes, and never another. Where
    /// it is less, the import says so.
    fn assert_part(info: &DebugInfo, whole: &DebugInfo, case: &str) {
        // A type whose name or description was lost.
        let vague = |ty: &dyn std::fmt::Debug| {
            let text = format!("{ty:?}");
            text.contains("Unknown") || text.contains("__anon")
        };
        for def in &info.types {
            if def.anonymous || def.name.contains('#') {
                continue;
            }
            let known = whole
                .types
                .iter()
                .find(|known| known.kind == def.kind && known.name == def.name)
                .unwrap_or_else(|| panic!("{case}: {}", def.name));
            assert_eq!(def.size, known.size, "{case}: {}", def.name);
            assert_eq!(def.fields.len(), known.fields.len(), "{case}: {}", def.name);
            for (field, known) in def.fields.iter().zip(&known.fields) {
                assert!(
                    field.name.is_empty() || field.name == known.name,
                    "{case}: {}.{}",
                    def.name,
                    field.name
                );
                assert_eq!(field.offset, known.offset, "{case}: {}", known.name);
                assert!(
                    field.ty == known.ty || vague(&field.ty),
                    "{case}: {}: {:?}",
                    known.name,
                    field.ty
                );
            }
        }
        for function in &info.functions {
            let known = whole
                .functions
                .iter()
                .find(|known| known.name == function.name)
                .unwrap_or_else(|| panic!("{case}: {}", function.name));
            let (is, was) = (&function.signature, &known.signature);
            assert_eq!(is.params.len(), was.params.len(), "{case}: {}", known.name);
            assert!(
                is.ret == was.ret || vague(&is.ret),
                "{case}: {}",
                known.name
            );
            for (is, was) in is.params.iter().zip(&was.params) {
                assert!(is.0.is_empty() || is.0 == was.0, "{case}: {}", is.0);
                assert!(is.1 == was.1 || vague(&is.1), "{case}: {}", was.0);
            }
        }
        let same = info.types == whole.types
            && info.functions == whole.functions
            && info.globals == whole.globals;
        assert!(
            same || (info.is_partial() && info.problems != whole.problems),
            "{case}: nothing says what is missing"
        );
    }

    /// Whatever stands in a relocation row, a name or an address that is
    /// shown is a true one, and one that is lost makes the import partial.
    #[test]
    fn a_damaged_relocation_never_gives_a_wrong_name() {
        for name in [
            "one-x86_64.o",
            "pair-aarch64.o",
            "pair-arm.o",
            "clang-x86_64.o",
            "clang-arm.o",
        ] {
            let object = fixture(name);
            let image = laid_out(&object);
            let symbols = symbols_of(&object);
            let (whole, _) = read(&object);
            assert_eq!(whole.units_failed, 0, "{name}");
            let (table, width, rows) = info_rows(&object);
            let elf64 = width == 24;
            // Offset of the type and of the symbol in a row, and a type that
            // is not applied.
            let (kind, symbol) = if elf64 { (8, 12) } else { (4, 5) };
            for row in 0..rows {
                let at = table + row * width;
                let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
                let mut case = |what: &str, start: usize, bytes: &[u8]| {
                    let mut damaged = object.clone();
                    damaged[at + start..at + start + bytes.len()].copy_from_slice(bytes);
                    cases.push((what.to_owned(), damaged));
                };
                case("unknown type", kind, &[0xee]);
                case("no relocation", kind, &[0]);
                case("symbol past the table", symbol, &[0xff, 0xff, 0xff]);
                case("no symbol", symbol, &[0, 0, 0]);
                case("outside the section", 0, &[0xf0, 0xff, 0xff, 0x7f]);
                if elf64 {
                    case("addend past the section", 16, &[0, 0, 0, 0x7f]);
                    case(
                        "addend before the section",
                        16,
                        &[0, 0, 0, 0, 0, 0, 0, 0x80],
                    );
                    // The other width of the two that are applied.
                    let other = match (name, object[at + kind]) {
                        ("one-x86_64.o" | "clang-x86_64.o", 1) => 10,
                        ("pair-aarch64.o", 1) => 2,
                        _ => 1,
                    };
                    case("other width", kind, &[other]);
                }
                if row > 0 {
                    let before = object[at - width..at].to_vec();
                    case("two at one place", 0, &before);
                }
                let place = u32::from_le_bytes(object[at..at + 4].try_into().unwrap());
                for by in [-7i32, -4, -3, -1, 1, 2, 4, 5, 8] {
                    let moved = place.wrapping_add_signed(by);
                    case(&format!("moved by {by}"), 0, &moved.to_le_bytes());
                }
                for (what, damaged) in cases {
                    let case = format!("{name}, row {row}, {what}");
                    let Ok((info, _, _)) = read_with(&damaged, &image) else {
                        continue;
                    };
                    assert_true(&info, &symbols, &case);
                    assert_part(&info, &whole, &case);
                }
            }
        }
    }

    /// The file offset of the row that writes to `place` in `.debug_info`.
    fn row_at(object: &[u8], place: usize) -> usize {
        let (table, width, rows) = info_rows(object);
        (0..rows)
            .map(|row| table + row * width)
            .find(|&at| object[at..at + 4] == (place as u32).to_le_bytes())
            .unwrap()
    }

    /// Two rows that share a byte leave both values unresolved, whichever
    /// begins first and whichever is read first; so does one row that is not
    /// applied, for every byte its type may write.
    #[test]
    fn rows_that_overlap_leave_every_value_they_touch_unresolved() {
        let object = fixture("one-x86_64.o");
        let image = laid_out(&object);
        let places_of = |object: &[u8]| {
            let (_, relocated, _) = read_with(object, &image).unwrap();
            relocated.places(".debug_info").unwrap().clone()
        };
        let clean = places_of(&object);
        // An address, a name well behind it, and the row of each.
        let length = info_bytes(&object);
        let address = (0..length - 8)
            .find(|&at| clean.place(at..at + 8) == Place::Address)
            .unwrap();
        let name = (0..length - 4)
            .rev()
            .find(|&at| clean.place(at..at + 4) == Place::Offset(Some(".debug_str")))
            .unwrap();
        assert!(address + 16 < name, "the two are apart");
        let (first, second) = (row_at(&object, address), row_at(&object, name));
        for by in [-3i32, -1, 0, 1, 4, 7] {
            for swapped in [false, true] {
                let case = format!("{by}, {swapped}");
                let mut damaged = object.clone();
                let moved = (address as u32).wrapping_add_signed(by);
                damaged[second..second + 4].copy_from_slice(&moved.to_le_bytes());
                if swapped {
                    let row: Vec<u8> = damaged[first..first + 24].to_vec();
                    damaged.copy_within(second..second + 24, first);
                    damaged[second..second + 24].copy_from_slice(&row);
                }
                let places = places_of(&damaged);
                let moved = moved as usize;
                assert_eq!(
                    places.place(address..address + 8),
                    Place::Unresolved,
                    "{case}"
                );
                assert_eq!(places.place(moved..moved + 4), Place::Unresolved, "{case}");
                // No row writes to the place it was moved from.
                assert_eq!(places.place(name..name + 4), Place::Plain, "{case}");
            }
        }

        // Two offsets that follow each other, and a row for the first that
        // reaches into the second.
        let pair = (0..length - 8)
            .find(|&at| {
                [at, at + 4]
                    .iter()
                    .all(|&at| matches!(clean.place(at..at + 4), Place::Offset(_)))
            })
            .unwrap();
        let (first, second) = (row_at(&object, pair), row_at(&object, pair + 4));
        for (what, kind) in [("unknown type", 0xee), ("R_X86_64_64", 1)] {
            for swapped in [false, true] {
                let mut damaged = object.clone();
                damaged[first + 8] = kind;
                if swapped {
                    let row: Vec<u8> = damaged[first..first + 24].to_vec();
                    damaged.copy_within(second..second + 24, first);
                    damaged[second..second + 24].copy_from_slice(&row);
                }
                let places = places_of(&damaged);
                for at in [pair, pair + 4] {
                    assert_eq!(
                        places.place(at..at + 4),
                        Place::Unresolved,
                        "{what}, {swapped}: 0x{at:x}"
                    );
                }
            }
        }
        // Read in halves, an address is none, and neither half is an offset.
        assert_eq!(clean.place(address..address + 4), Place::Unresolved);
        assert_eq!(clean.place(address + 4..address + 8), Place::Unresolved);
        assert_eq!(clean.place(address..address + 9), Place::Unresolved);
    }

    /// The bytes of `.debug_info`.
    fn info_bytes(object: &[u8]) -> usize {
        sections_of(object)
            .iter()
            .find(|section| section.name == ".debug_info")
            .unwrap()
            .size as usize
    }

    /// An offset into another section than the one its form names is none.
    #[test]
    fn an_offset_into_another_section_is_not_a_name() {
        let object = fixture("one-x86_64.o");
        let image = laid_out(&object);
        let (whole, relocated, _) = read_with(&object, &image).unwrap();
        let clean = relocated.places(".debug_info").unwrap();
        let place_of = |section: &'static str| {
            (0..info_bytes(&object) - 4)
                .find(|&at| clean.place(at..at + 4) == Place::Offset(Some(section)))
                .unwrap()
        };
        let string = row_at(&object, place_of(".debug_str"));
        let abbreviations = row_at(&object, place_of(".debug_abbrev"));
        let symbol = object[abbreviations + 12..abbreviations + 16].to_vec();
        let other = object[string + 12..string + 16].to_vec();
        for (row, symbol) in [(string, symbol), (abbreviations, other)] {
            let mut damaged = object.clone();
            damaged[row + 12..row + 16].copy_from_slice(&symbol);
            // Within both sections, so that the row is applied.
            damaged[row + 16..row + 24].copy_from_slice(&1u64.to_le_bytes());
            let (info, relocated, _) = read_with(&damaged, &image).unwrap();
            assert_eq!(relocated.unresolved, 0, "the row is applied");
            assert_part(&info, &whole, "another section");
            assert!(info.is_partial());
        }
    }

    /// Only `eu-strip` leaves offsets without rows. An object that lost
    /// them has zeros there, and each would be the first string.
    #[test]
    fn offsets_whose_rows_are_lost_do_not_stand() {
        for name in [
            "pair-x86_64.o",
            "sections-x86_64.o",
            "pair-aarch64.o",
            "clang-x86_64.o",
        ] {
            let object = fixture(name);
            let image = laid_out(&object);
            let (whole, _) = read(&object);
            let symbols = symbols_of(&object);
            let (table, width, rows) = info_rows(&object);
            // Every offset row of `.debug_info` is gone, the addresses stay.
            let mut dropped = object.clone();
            for row in 0..rows {
                let at = table + row * width;
                if matches!(object[at + 8], 10 | 2) {
                    dropped[at..at + width].fill(0);
                }
            }
            // The whole table is: `.debug_ranges` still states addresses.
            let mut lost = object.clone();
            let headers = u64::from_le_bytes(object[40..48].try_into().unwrap()) as usize;
            let index = sections_of(&object)
                .iter()
                .position(|section| section.name == ".rela.debug_info")
                .unwrap();
            lost[headers + index * 64 + 44..][..4].fill(0);
            for (what, damaged) in [("offsets", dropped), ("table", lost)] {
                let case = format!("{name}, {what}");
                let (info, _, _) = read_with(&damaged, &image).unwrap();
                assert!(info.is_partial(), "{case}");
                assert_true(&info, &symbols, &case);
                assert_part(&info, &whole, &case);
                assert!(info.functions.is_empty(), "{case}");
            }
        }
    }

    /// `eu-strip --reloc-debug-sections` writes the offsets between debug
    /// sections and drops their rows; the rows of the addresses stay.
    #[test]
    fn offsets_that_a_tool_resolved_stand() {
        for name in ["one-x86_64.o", "pair-x86_64.o", "clang-x86_64.o"] {
            let object = fixture(name);
            let image = laid_out(&object);
            let (whole, relocated, buffers) = read_with(&object, &image).unwrap();
            let sections = sections_of(&object);
            let mut resolved = object.clone();
            for section in &sections {
                if section.kind != SHT_RELA || !section.name.starts_with(".rela.debug_") {
                    continue;
                }
                let target = &sections[section.info as usize];
                let Some(buffer) = buffers.iter().find(|buffer| buffer.name == target.name) else {
                    continue;
                };
                let places = relocated.places(buffer.name).unwrap();
                for row in 0..section.size as usize / 24 {
                    let at = section.offset as usize + row * 24;
                    let place = u64::from_le_bytes(object[at..at + 8].try_into().unwrap()) as usize;
                    if !matches!(places.place(place..place + 4), Place::Offset(_)) {
                        continue;
                    }
                    let field = target.offset as usize + place;
                    resolved[field..field + 4].copy_from_slice(&buffer.bytes[place..place + 4]);
                    resolved[at..at + 24].fill(0);
                }
            }
            let (info, relocated, _) = read_with(&resolved, &image).unwrap();
            assert!(
                relocated.applied > 0,
                "{name}: the addresses keep their rows"
            );
            assert_eq!(info.problems, whole.problems, "{name}");
            assert_eq!(info.functions, whole.functions, "{name}");
            assert_eq!(info.globals, whole.globals, "{name}");
            assert_eq!(info.types, whole.types, "{name}");
        }
    }

    /// A table that claims more rows than the file holds, or the rows of
    /// another symbol table, is refused before a row is read.
    #[test]
    fn a_table_that_is_not_the_objects_is_refused() {
        let object = fixture("one-x86_64.o");
        let image = laid_out(&object);
        let headers = u64::from_le_bytes(object[40..48].try_into().unwrap()) as usize;
        let table = sections_of(&object)
            .iter()
            .position(|section| section.name == ".rela.debug_info")
            .unwrap();
        for (field, value) in [(32, u64::MAX / 2), (32, 1 << 40), (40, 1)] {
            let mut damaged = object.clone();
            let at = headers + table * 64 + field;
            let width = if field == 40 { 4 } else { 8 };
            damaged[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
            assert!(read_with(&damaged, &image).is_err(), "{field}: {value}");
        }
        // The layout of another object is not taken.
        let other = laid_out(&fixture("pair-x86_64.o"));
        assert!(Layout::read(&object[..], &other[..]).is_err());
    }
}
