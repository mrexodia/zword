//! Win64 split runtime functions for the fast embedder. A CHAININFO trailer
//! names a complete RUNTIME_FUNCTION, not just another start address. Keep
//! the individual ranges: the bytes between them can belong to other code.

use super::{
    Image, PeUnwindRule, Segment, WindowedRead, mapped_file_offset, pe_eh, ranges_overlap,
};
use object::read::{ReadCache, ReadRef};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::OnceLock,
};

/// Bytes of unwind headers and opcodes [`Records`] may keep. Shared records
/// are kept once; a table of 4 million rows that names distinct, overlapping
/// records still stays inside this.
const MAX_RECORD_BYTES: usize = 32 << 20;
const NO_SHAPE: u32 = u32::MAX;

#[derive(Default)]
pub(crate) struct Chains {
    fragments: BTreeMap<u64, u64>,
    groups: BTreeMap<u64, Vec<Range<u64>>>,
    /// The directory was refused or unreadable, so an empty map does not
    /// show that a row has no chained fragments.
    failed: bool,
    records: OnceLock<Option<Records>>,
}

impl Chains {
    fn records(&self, image: &Image) -> Option<&Records> {
        self.records
            .get_or_init(|| read_records(image, self))
            .as_ref()
    }
    pub(crate) fn owner(&self, address: u64) -> Option<u64> {
        self.fragments.get(&address).copied()
    }

    pub(crate) fn ranges(&self, entry: u64) -> Option<&[Range<u64>]> {
        self.groups.get(&entry).map(Vec::as_slice)
    }

    /// Sorted instruction intervals must exactly tile the declared ranges.
    /// No synthetic entry into an unreachable fragment, no invented edge
    /// across the gap, and no complete function for a fragment on its own.
    pub(crate) fn covered(
        &self,
        entry: u64,
        instructions: impl Iterator<Item = (u64, u64)>,
    ) -> bool {
        let Some(ranges) = self.ranges(entry) else {
            return self.owner(entry).is_none();
        };
        let mut spans = ranges.iter();
        let mut current = spans.next();
        let mut next = ranges[0].start;
        for (start, size) in instructions {
            let Some(span) = current else { return false };
            if start != next || size > span.end - start {
                return false;
            }
            next += size;
            if next == span.end {
                current = spans.next();
                if let Some(span) = current {
                    next = span.start;
                }
            }
        }
        current.is_none()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.fragments.is_empty()
    }
}

impl Image {
    pub(crate) fn pe_chains(&self) -> &Chains {
        self.function_evidence.pe_chains.get_or_init(|| {
            if self.info.format != "pe" || self.info.architecture != "x86_64" {
                return Chains::default();
            }
            read_chains(self).unwrap_or_else(|| Chains {
                failed: true,
                ..Chains::default()
            })
        })
    }

    /// Potential leaf-code intervals between adjacent verified, unsplit
    /// Win64 runtime functions. These are *not* function starts: a gap can
    /// contain alignment bytes, literal pools, or any number of leaves.
    /// Callers must establish instruction boundaries and CFG closure.
    /// Never bridge a missing or invalid record, or two executable sections.
    pub fn pe_x64_unwind_gaps(&self) -> impl Iterator<Item = Range<u64>> + '_ {
        let chains = self.pe_chains();
        let records =
            (!chains.failed && self.info.format == "pe" && self.info.architecture == "x86_64")
                .then(|| chains.records(self))
                .flatten();
        records.into_iter().flat_map(move |records| {
            records.rows.windows(2).filter_map(move |rows| {
                let [a, b] = rows else { return None };
                if a.end >= b.start || a.shape == NO_SHAPE || b.shape == NO_SHAPE {
                    return None;
                }
                let va = |rva: u32| records.base.checked_add(u64::from(rva));
                let gap = va(a.end)?..va(b.start)?;
                let left = va(a.start)?;
                if chains.ranges(left).is_some()
                    || chains.ranges(gap.end).is_some()
                    || !self.visit_pe_x64_unwind(left, |_, _, _| {})
                    || !self.visit_pe_x64_unwind(gap.end, |_, _, _| {})
                {
                    return None;
                }
                mapped_file_offset(&self.info.segments, left, u64::from(b.end - a.start), true)?;
                Some(gap)
            })
        })
    }

    /// Visits every part of the verified PE x64 runtime function that starts
    /// at `entry`, in ascending address order, and returns `true`. A function
    /// of one `.pdata` row has one part; a split function has the row of its
    /// primary part and each row chained to it (`UNW_FLAG_CHAININFO`),
    /// directly or through other chained rows.
    ///
    /// `visit` gets the part's address range; `None` for the primary part, or
    /// else the position, among the parts in visiting order, of the part the
    /// row chains to; and the part's `UNWIND_INFO` header and unwind opcodes
    /// as stored in the image (`4 + 2 * count` bytes of a version 1 record:
    /// no padding, handler address or chain trailer).
    ///
    /// Returns `false`, and does not call `visit`, for a different
    /// architecture or format, an `entry` that is not the primary row of an
    /// owner whose unwind information the strict owner reader accepts (a
    /// fragment included), a function with a part that cannot be verified
    /// (a chain that is broken, cyclic, of another frame, or deeper than the
    /// chain reader follows; a row that names a part of it and does not
    /// qualify), a record that is not version 1, or a table that cannot be
    /// read within the metadata limits.
    ///
    /// The directory and its records are read once per image, on the first
    /// call; later calls allocate nothing and read no file.
    pub fn visit_pe_x64_unwind(
        &self,
        entry: u64,
        mut visit: impl FnMut(Range<u64>, Option<usize>, &[u8]),
    ) -> bool {
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return false;
        }
        let chains = self.pe_chains();
        if chains.failed || chains.owner(entry).is_some() {
            return false;
        }
        let Some(records) = chains.records(self) else {
            return false;
        };
        let Some(extent) = self.pe_x64_unwind_owner_extent_under(entry, PeUnwindRule::ANY_SIZE)
        else {
            return false;
        };
        let single = [extent];
        let parts = chains.ranges(entry).unwrap_or(&single);
        if records.is_tainted(entry)
            || !parts.contains(&single[0])
            || (0..parts.len()).any(|index| records.part(parts, index, entry).is_none())
        {
            return false;
        }
        for (index, range) in parts.iter().enumerate() {
            let Some((bytes, parent)) = records.part(parts, index, entry) else {
                return false;
            };
            visit(range.clone(), parent, bytes);
        }
        true
    }
}

/// The unwind headers and opcodes of the rows of a PE x64 exception
/// directory, kept once for all lookups of [`Image::visit_pe_x64_unwind`].
struct Records {
    base: u64,
    /// Every row, ascending by start.
    rows: Vec<Record>,
    shapes: Vec<Shape>,
    /// The headers and opcodes of `shapes`.
    arena: Vec<u8>,
    /// Starts (RVAs) of rows some chained row names though it is not one of
    /// their verified parts: the part list they would give is not complete.
    tainted: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Record {
    start: u32,
    end: u32,
    /// Index of a [`Shape`], or [`NO_SHAPE`] for a row whose record is not
    /// readable, not version 1, or not mapped as code.
    shape: u32,
}

/// What a row's unwind record says; rows with the same record and length
/// share one.
struct Shape {
    offset: u32,
    len: u16,
    chained: bool,
    /// For a chained row: its trailer names an existing row and the
    /// opcodes are only the secondary saves that may extend a prologue.
    linked: bool,
    /// For a chained row: the start (RVA) its trailer names.
    link: u32,
}

impl Records {
    fn find(&self, start: u32) -> Option<usize> {
        self.rows.binary_search_by_key(&start, |r| r.start).ok()
    }

    fn is_tainted(&self, entry: u64) -> bool {
        entry
            .checked_sub(self.base)
            .and_then(|rva| u32::try_from(rva).ok())
            .is_some_and(|rva| self.tainted.binary_search(&rva).is_ok())
    }

    /// The header and opcodes of part `index` of `parts` (all of one
    /// function whose primary part starts at `entry`), and the position of
    /// the part it chains to.
    fn part(
        &self,
        parts: &[Range<u64>],
        index: usize,
        entry: u64,
    ) -> Option<(&[u8], Option<usize>)> {
        let range = &parts[index];
        let rva = u32::try_from(range.start.checked_sub(self.base)?).ok()?;
        let row = self.rows[self.find(rva)?];
        if u64::from(row.end) + self.base != range.end || row.shape == NO_SHAPE {
            return None;
        }
        let shape = &self.shapes[row.shape as usize];
        let bytes = &self.arena[shape.offset as usize..][..usize::from(shape.len)];
        if range.start == entry {
            return (!shape.chained).then_some((bytes, None));
        }
        if !shape.chained || !shape.linked {
            return None;
        }
        let link = self.base + u64::from(shape.link);
        let parent = parts.binary_search_by_key(&link, |p| p.start).ok()?;
        (parent != index).then_some((bytes, Some(parent)))
    }
}

fn mapped<'a>(
    file: &'a WindowedRead<'a>,
    segments: &[Segment],
    va: u64,
    length: u64,
) -> Option<&'a [u8]> {
    let offset = mapped_file_offset(segments, va, length, false)?;
    if !segments
        .iter()
        .any(|s| s.readable && !s.writable && va >= s.address && va - s.address < s.memory_size)
    {
        return None;
    }
    file.read_bytes_at(offset, length).ok()
}

/// Reads the header, opcodes and chain link of each row with the validation
/// of [`read_chains`]. A row is kept when its record is version 1 and it is
/// either a primary record (no CHAININFO, at most the handler flags) or a
/// record with only CHAININFO; the chain and owner checks are not repeated
/// here, [`Image::visit_pe_x64_unwind`] combines these with `chains`.
fn read_records(image: &Image, chains: &Chains) -> Option<Records> {
    let layout = image.pe64_layout()?;
    let base = layout.image_base;
    let directory = layout.exception_directory?;
    let size = directory.end.checked_sub(directory.start)?;
    if !size.is_multiple_of(12) || size / 12 > pe_eh::MAX_DIRECTORY_ROWS as u64 {
        return None;
    }
    let cache = ReadCache::new(image.file.lock().ok()?.try_clone().ok()?);
    let file = WindowedRead {
        cache: &cache,
        windows: pe_eh::Windows::new(cache.len().ok()?),
    };
    let segments = &image.info.segments;
    let mut rows: Vec<_> = mapped(&file, segments, directory.start, size)?
        .chunks_exact(12)
        .map(Row::parse)
        .collect();
    rows.sort_unstable_by_key(|r| r.start);
    if rows.windows(2).any(|p| p[0].end > p[1].start) || rows.iter().any(|r| r.start >= r.end) {
        return None;
    }
    let address = |rva: u32| base.checked_add(u64::from(rva));
    let unwind = |row: Row, len: u64| {
        let start = address(row.unwind)?;
        if row.unwind == 0
            || !row.unwind.is_multiple_of(4)
            || ranges_overlap(start..start.checked_add(len)?, directory.start, size)
        {
            return None;
        }
        mapped(&file, segments, start, len)
    };
    let mut shapes = Vec::<Shape>::new();
    let mut arena = Vec::<u8>::new();
    let mut interned = HashMap::<(u32, u32), u32>::new();
    // The outer `None`: the record budget is spent.
    let mut shape_of = |row: Row| -> Option<Option<u32>> {
        let length = row.end - row.start;
        if let Some(&shape) = interned.get(&(row.unwind, length)) {
            return Some(Some(shape));
        }
        let Some(header) = unwind(row, 4) else {
            return Some(None);
        };
        let (version, flags) = (header[0] & 7, header[0] >> 3);
        // Flags 0..=3 are the handler flags; 4 is CHAININFO alone.
        if version != 1 || flags > 4 {
            return Some(None);
        }
        let codes = 4 + 2 * usize::from(header[2]);
        let chained = flags == 4;
        let trailer = codes.next_multiple_of(4);
        let Some(record) = unwind(row, if chained { trailer + 12 } else { codes } as u64) else {
            return Some(None);
        };
        let (linked, link) = if chained {
            let linked = parent(record, length).is_some_and(|link| {
                rows.binary_search_by_key(&link.start, |r| r.start)
                    .is_ok_and(|at| rows[at] == link)
            });
            (linked, Row::parse(&record[trailer..]).start)
        } else {
            (false, 0)
        };
        if arena.len() + codes > MAX_RECORD_BYTES {
            return None;
        }
        shapes.push(Shape {
            offset: arena.len() as u32,
            len: codes as u16,
            chained,
            linked,
            link,
        });
        arena.extend_from_slice(&record[..codes]);
        let shape = shapes.len() as u32 - 1;
        interned.insert((row.unwind, length), shape);
        Some(Some(shape))
    };
    let mut records = Vec::with_capacity(rows.len());
    for &row in &rows {
        let code = address(row.start).and_then(|start| {
            mapped_file_offset(segments, start, u64::from(row.end - row.start), true)
        });
        records.push(Record {
            start: row.start,
            end: row.end,
            shape: match code {
                Some(_) => shape_of(row)?.unwrap_or(NO_SHAPE),
                None => NO_SHAPE,
            },
        });
    }
    if file.windows.refused() {
        return None;
    }
    let mut records = Records {
        base,
        rows: records,
        shapes,
        arena,
        tainted: Vec::new(),
    };
    // A chained row that is no verified part of a function still names a row
    // of one: that function is not what its rows say. Follow it as far as
    // the chain reader does and mark the primary record it ends in.
    let mut tainted = Vec::new();
    for row in &records.rows {
        let Some(shape) = records.shapes.get(row.shape as usize).filter(|s| s.chained) else {
            continue;
        };
        if chains.owner(base + u64::from(row.start)).is_some() {
            continue;
        }
        let mut at = shape.link;
        for _ in 0..33 {
            if let Some(root) = chains.owner(base + u64::from(at)) {
                tainted.extend(u32::try_from(root - base));
                break;
            }
            let Some(next) = records.find(at) else { break };
            match records.shapes.get(records.rows[next].shape as usize) {
                Some(shape) if shape.chained => at = shape.link,
                Some(_) => {
                    tainted.push(at);
                    break;
                }
                None => break,
            }
        }
    }
    tainted.sort_unstable();
    tainted.dedup();
    records.tainted = tainted;
    Some(records)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Row {
    start: u32,
    end: u32,
    unwind: u32,
}

impl Row {
    fn parse(row: &[u8]) -> Self {
        let field = |at| u32::from_le_bytes(row[at..at + 4].try_into().unwrap());
        Self {
            start: field(0),
            end: field(4),
            unwind: field(8),
        }
    }
}

// Only secondary save operations may extend the primary prologue. A new
// frame allocation, a different frame register, or a handler is not a link.
fn parent(record: &[u8], length: u32) -> Option<Row> {
    let prologue = record[1];
    if u32::from(prologue) > length {
        return None;
    }
    let end = 4 + 2 * usize::from(record[2]);
    let mut at = 4;
    let mut prev = prologue;
    while at < end {
        if record[at] > prev {
            return None;
        }
        prev = record[at];
        at += match record[at + 1] & 15 {
            4 | 8 => 4, // SAVE_NONVOL / SAVE_XMM128
            5 | 9 => 6, // corresponding FAR encoding
            _ => return None,
        };
    }
    (at == end).then(|| Row::parse(&record[end.next_multiple_of(4)..]))
}

fn read_chains(image: &Image) -> Option<Chains> {
    let layout = image.pe64_layout()?;
    let base = layout.image_base;
    let directory = layout.exception_directory?;
    let size = directory.end.checked_sub(directory.start)?;
    if !size.is_multiple_of(12) || size / 12 > pe_eh::MAX_DIRECTORY_ROWS as u64 {
        return None;
    }
    let cache = ReadCache::new(image.file.lock().ok()?.try_clone().ok()?);
    let file = WindowedRead {
        cache: &cache,
        windows: pe_eh::Windows::new(cache.len().ok()?),
    };
    let segments = &image.info.segments;
    let read = |va: u64, length: u64| mapped(&file, segments, va, length);
    let mut rows: Vec<_> = read(directory.start, size)?
        .chunks_exact(12)
        .map(Row::parse)
        .collect();
    rows.sort_unstable_by_key(|r| r.start);
    if rows.windows(2).any(|p| p[0].end > p[1].start) || rows.iter().any(|r| r.start >= r.end) {
        return None;
    }
    let address = |rva: u32| base.checked_add(u64::from(rva));
    let unwind = |row: Row, len: u64| {
        let start = address(row.unwind)?;
        if row.unwind == 0
            || !row.unwind.is_multiple_of(4)
            || ranges_overlap(start..start.checked_add(len)?, directory.start, size)
        {
            return None;
        }
        read(start, len)
    };
    let mut chains = Chains::default();
    for &child in &rows {
        let Some(header) = unwind(child, 4) else {
            continue;
        };
        if header[0] != 0x21 {
            continue;
        } // version 1, CHAININFO only
        let mut current = child;
        // Same ceiling as the exception handler reader. Cycles, missing
        // parents, and indirect or mismatched rows cannot grant ownership.
        for _ in 0..32 {
            let length = current.end - current.start;
            if mapped_file_offset(segments, address(current.start)?, u64::from(length), true)
                .is_none()
            {
                break;
            }
            let Some(info) = unwind(current, 4) else {
                break;
            };
            if info[3] != header[3] {
                break;
            }
            if info[0] != 0x21 {
                let root = address(current.start)?;
                // Reuse the strict owner reader, including PE layout checks,
                // unwind-code validation and the executable handler check.
                let Some(range) =
                    image.pe_x64_unwind_owner_extent_under(root, PeUnwindRule::ANY_SIZE)
                else {
                    break;
                };
                let start = address(child.start)?;
                chains.fragments.insert(start, root);
                chains
                    .groups
                    .entry(root)
                    .or_insert_with(|| vec![range])
                    .push(start..address(child.end)?);
                break;
            }
            let bytes = (4 + 2 * u64::from(info[2])).next_multiple_of(4) + 12;
            let Some(link) = unwind(current, bytes).and_then(|r| parent(r, length)) else {
                break;
            };
            let Ok(at) = rows.binary_search_by_key(&link.start, |row| row.start) else {
                break;
            };
            if rows[at] != link {
                break;
            }
            current = link;
        }
    }
    if file.windows.refused() {
        return None;
    }
    for group in chains.groups.values_mut() {
        group.sort_unstable_by_key(|range| range.start);
    }
    Some(chains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::pe_noreturn_closure_tests::image_of;
    use crate::strings::fixtures;

    const BASE: u64 = 0x1_4000_0000;
    /// File offset of `.rdata` (RVA 0x2000) in an image of a short `.text`.
    const RDATA: usize = 0x400;
    const ROOT: [u8; 6] = [0x01, 0x04, 0x01, 0x00, 0x04, 0x42];
    const HANDLER: [u8; 6] = [0x09, 0x04, 0x01, 0x00, 0x04, 0x42];
    const F0_RECORD: [u8; 4] = [0x21, 0x00, 0x00, 0x00];
    const F1_RECORD: [u8; 8] = [0x21, 0x02, 0x02, 0x00, 0x02, 0x34, 0x01, 0x00];

    type Parts = Vec<(Range<u64>, Option<usize>, Vec<u8>)>;

    /// `.text` rows, then `.rdata` records:
    /// - F0 0x1000..0x1010 chains to the root (0x2060),
    /// - R  0x1020..0x1030 is the primary part (0x2000),
    /// - F1 0x1040..0x1050 chains to F0 and saves a register (0x2070),
    /// - S  0x1060..0x1070 is a function of its own with a handler (0x2010).
    ///
    /// `edit` changes the file bytes; `rdata` gives offsets in `.rdata`.
    fn image(edit: impl FnOnce(&mut dyn FnMut(usize, &[u8]))) -> Vec<u8> {
        let rows = [
            (0x1000_u32, 0x1010_u32),
            (0x1020, 0x1030),
            (0x1040, 0x1050),
            (0x1060, 0x1070),
        ];
        let mut bytes = image_of(&[0x90; 0x80], &rows, None, "KERNEL32.dll", "ExitProcess");
        let mut put = |at: usize, value: &[u8]| {
            bytes[RDATA + at..RDATA + at + value.len()].copy_from_slice(value);
        };
        let word = |value: u32| value.to_le_bytes();
        for (row, unwind) in [0x2060_u32, 0x2000, 0x2070, 0x2010].into_iter().enumerate() {
            put(0x20 + 12 * row + 8, &word(unwind));
        }
        put(0x60, &F0_RECORD);
        for (at, value) in [(0x64, 0x1020), (0x68, 0x1030), (0x6c, 0x2000)] {
            put(at, &word(value));
        }
        put(0x70, &F1_RECORD);
        for (at, value) in [(0x78, 0x1000), (0x7c, 0x1010), (0x80, 0x2060)] {
            put(at, &word(value));
        }
        edit(&mut put);
        bytes
    }

    #[test]
    fn gaps_are_bounded_by_immediately_adjacent_standalone_owners() {
        let scratch = fixtures::Scratch::new("pe-unwind-gaps");
        let collect = |bytes: &[u8]| {
            let image = Image::open(&fixtures::write(&scratch.0, bytes)).unwrap();
            image.pe_x64_unwind_gaps().collect::<Vec<_>>()
        };
        // Fragments on both sides of the primary must not create free gaps.
        assert!(collect(&image(|_| {})).is_empty());
        let ordinary = |bad: bool| {
            image(|put| {
                for i in [0, 2] {
                    put(0x20 + i * 12 + 8, &0x2000_u32.to_le_bytes());
                }
                if bad {
                    put(0x20 + 12 + 8, &0_u32.to_le_bytes());
                }
            })
        };
        let gap = |a, b| BASE + a..BASE + b;
        assert_eq!(
            collect(&ordinary(false)),
            vec![
                gap(0x1010, 0x1020),
                gap(0x1030, 0x1040),
                gap(0x1050, 0x1060)
            ]
        );
        assert_eq!(collect(&ordinary(true)), vec![gap(0x1050, 0x1060)]);
    }

    fn parts(bytes: &[u8], entry: u64) -> Option<Parts> {
        let scratch = fixtures::Scratch::new("pe-unwind-visit");
        let image = Image::open(&fixtures::write(&scratch.0, bytes)).unwrap();
        let mut parts = Parts::new();
        let found = image.visit_pe_x64_unwind(BASE + entry, |range, parent, bytes| {
            parts.push((range, parent, bytes.to_vec()));
        });
        assert!(found || parts.is_empty(), "{parts:?}");
        found.then_some(parts)
    }

    fn part(
        start: u64,
        end: u64,
        parent: Option<usize>,
        bytes: &[u8],
    ) -> (Range<u64>, Option<usize>, Vec<u8>) {
        (BASE + start..BASE + end, parent, bytes.to_vec())
    }

    #[test]
    fn visits_a_chain_in_address_order_and_a_regular_function() {
        let bytes = image(|_| {});
        // The primary part sits between its fragments; the second fragment
        // chains to the first, not to the primary part.
        assert_eq!(
            parts(&bytes, 0x1020),
            Some(vec![
                part(0x1000, 0x1010, Some(1), &F0_RECORD),
                part(0x1020, 0x1030, None, &ROOT),
                part(0x1040, 0x1050, Some(0), &F1_RECORD),
            ])
        );
        // One row, with a handler that is not part of the bytes.
        assert_eq!(
            parts(&bytes, 0x1060),
            Some(vec![part(0x1060, 0x1070, None, &HANDLER)])
        );
        for entry in [0x1000, 0x1040, 0x1022, 0x1070, 0x5000] {
            assert_eq!(parts(&bytes, entry), None, "{entry:#x}");
        }
    }

    #[test]
    fn a_fragment_that_cannot_be_verified_refuses_its_function() {
        // Each leaves F1 outside the verified chain though it names F0.
        let cases: [(&str, &[(usize, &[u8])]); 4] = [
            ("another frame", &[(0x73, &[0x05])]),
            ("link to another end", &[(0x7c, &[0x12, 0x10, 0, 0])]),
            ("link with a new allocation", &[(0x75, &[0x32])]),
            ("link to another record", &[(0x80, &[0x00, 0x20, 0, 0])]),
        ];
        for (name, patches) in cases {
            let bytes = image(|put| patches.iter().for_each(|&(at, value)| put(at, value)));
            for entry in [0x1020, 0x1000, 0x1040] {
                assert_eq!(parts(&bytes, entry), None, "{name}: {entry:#x}");
            }
            assert!(parts(&bytes, 0x1060).is_some(), "{name}");
        }
    }

    #[test]
    fn a_link_to_no_row_names_no_function() {
        let bytes = image(|put| put(0x78, &0x1074_u32.to_le_bytes()));
        assert_eq!(
            parts(&bytes, 0x1020),
            Some(vec![
                part(0x1000, 0x1010, Some(1), &F0_RECORD),
                part(0x1020, 0x1030, None, &ROOT),
            ])
        );
    }

    #[test]
    fn a_cycle_of_fragments_has_no_primary_part() {
        // F0 and F1 chain to each other; the root is a function of one row.
        let bytes = image(|put| {
            for (at, value) in [(0x64, 0x1040_u32), (0x68, 0x1050), (0x6c, 0x2070)] {
                put(at, &value.to_le_bytes());
            }
        });
        assert_eq!(
            parts(&bytes, 0x1020),
            Some(vec![part(0x1020, 0x1030, None, &ROOT)])
        );
        assert_eq!(parts(&bytes, 0x1000), None);
        assert_eq!(parts(&bytes, 0x1040), None);
    }

    #[test]
    fn unsupported_or_malformed_primary_records_are_refused() {
        let cases: [(&str, &[(usize, &[u8])]); 3] = [
            ("version 2", &[(0x00, &[0x02])]),
            ("unknown opcode", &[(0x05, &[0x0f])]),
            ("chain and handler flags", &[(0x00, &[0x29])]),
        ];
        for (name, patches) in cases {
            let bytes = image(|put| patches.iter().for_each(|&(at, value)| put(at, value)));
            for entry in [0x1000, 0x1020, 0x1040] {
                assert_eq!(parts(&bytes, entry), None, "{name}: {entry:#x}");
            }
        }
    }
}
