use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

const MAX_ENTRIES: u32 = 128;
const ABSOLUTE_ROW_BYTES: usize = 8;
const NOP: u32 = 0xd503_201f;

pub(crate) fn infer(image: &Image, graph: &FunctionGraph) -> Option<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho" | "pe")
        || image.info.architecture != "aarch64"
    {
        return None;
    }
    let entry = graph
        .blocks
        .iter()
        .find(|block| block.start == graph.entry)?;
    let mut guard = entry.instructions.as_slice();
    let mut compare_address = graph.entry;
    if let [first, rest @ ..] = guard {
        if word(first, graph.entry) == Some(NOP) {
            guard = rest;
            compare_address = compare_address.checked_add(4)?;
        }
    }
    let [compare, branch] = guard else {
        return None;
    };
    let blocks = BlockLookup::new(&graph.blocks);
    infer_guarded(
        image,
        &blocks,
        compare,
        branch,
        compare_address,
        graph.entry,
    )
}

/// Blocks of one graph by start address. Dispatch inference looks up the
/// fall-through block once per candidate block, so a linear find was
/// quadratic in the block count (about 4e8 comparisons at the 20,000-block
/// graph ceiling). Sorted graphs use binary search; others a map. Both
/// return the first block with the start, as the linear find did.
enum BlockLookup<'a> {
    Sorted(&'a [Block]),
    Map(HashMap<u64, &'a Block>),
}

impl<'a> BlockLookup<'a> {
    fn new(blocks: &'a [Block]) -> Self {
        if blocks.is_sorted_by_key(|block| block.start) {
            return Self::Sorted(blocks);
        }
        let mut map = HashMap::with_capacity(blocks.len());
        for block in blocks {
            map.entry(block.start).or_insert(block);
        }
        Self::Map(map)
    }

    fn at(&self, start: u64) -> Option<&'a Block> {
        match self {
            Self::Sorted(blocks) => {
                let index = blocks.partition_point(|block| block.start < start);
                blocks.get(index).filter(|block| block.start == start)
            }
            Self::Map(map) => map.get(&start).copied(),
        }
    }
}

/// Every guarded dispatch in the function: any block that ends in the bounds
/// comparison and its branch, followed by the dispatch sequence. The caller
/// verifies that nothing reaches the dispatch except through its guard.
pub(crate) fn infer_all(
    image: &Image,
    graph: &FunctionGraph,
    allow_frozen_absolute: bool,
) -> Vec<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho" | "pe")
        || image.info.architecture != "aarch64"
    {
        return Vec::new();
    }
    if !graph.blocks.iter().any(|block| {
        block
            .instructions
            .last()
            .is_some_and(|insn| insn.flow == "indirect_branch")
    }) {
        return Vec::new();
    }
    let blocks = BlockLookup::new(&graph.blocks);
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let [before @ .., compare, branch] = block.instructions.as_slice() else {
                return None;
            };
            infer_guarded(
                image,
                &blocks,
                compare,
                branch,
                compare.address,
                compare.address,
            )
            .or_else(|| {
                infer_general(
                    image,
                    graph,
                    &blocks,
                    before,
                    compare,
                    branch,
                    allow_frozen_absolute,
                )
            })
        })
        .collect()
}

/// The encoding of a clamped table's evidence: rows as in
/// `aarch64_pc_relative_i32`, bounded by the clamp instead of a guard.
pub(crate) const CLAMPED_ENCODING: &str = "aarch64_clamped_pc_relative_i32";

/// Most rows of a clamped table ([`infer_clamped`]).
const MAX_CLAMPED_ENTRIES: u32 = 512;

/// The hardened jump tables Clang emits for arm64e (LLVM
/// `AArch64AsmPrinter::LowerHardenedBRJumpTable`), whose last eight
/// instructions bound the row themselves:
///
/// ```text
/// cmp   x16, #N                   ; N + 1 rows
/// csel  x16, x16, xzr, ls         ; a row above N is row 0
/// adrp  x17, table@PAGE           ; or ADR X17 and NOP (a linker hint)
/// add   x17, x17, table@PAGEOFF
/// ldrsw x16, [x17, x16, lsl #2]
/// anchor: adr x17, anchor
/// add   x16, x17, x16
/// br    x16
/// ```
///
/// Whatever X16 holds before the comparison, the CSEL leaves a row from 0
/// to N, so the destinations are exactly the N + 1 rows added to the
/// anchor, and no guard before the sequence is needed. The table is
/// accepted only when all eight instructions end one block (no transfer
/// enters between them; the caller verifies that again on the graph it
/// completes), its rows are bytes of the file no loader fixup writes, and
/// every destination is executable, aligned and outside the sequence. A
/// row above N selects row 0, so the table has no default destination.
/// Mach-O arm64 under `AnalysisProfile::Current` itself (sweeps v152 and
/// v153, one-function commands), tried only at jumps the other readers
/// leave unresolved.
pub(crate) fn infer_clamped(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    if image.info.format != "macho" || image.info.architecture != "aarch64" {
        return Vec::new();
    }
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let suffix = clamped_suffix(&block.instructions)?;
            clamped_dispatch(image, &suffix)
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct ClampedSuffix {
    compare_address: u64,
    clamp_address: u64,
    count: u32,
    table_address: u64,
    anchor: u64,
    jump_address: u64,
}

/// The hardened sequence at the end of `records`, one block's instructions.
fn clamped_suffix(records: &[InstructionRecord]) -> Option<ClampedSuffix> {
    const CSEL_X16_X16_XZR_LS: u32 = 0x9a9f_9210;
    const LDRSW_X16_X17_X16_LSL2: u32 = 0xb8b0_7a30;
    const ADD_X16_X17_X16: u32 = 0x8b10_0230;
    const BR_X16: u32 = 0xd61f_0200;
    let [.., compare, clamp, first, second, load, base, add, jump] = records else {
        return None;
    };
    let compare_address = compare.address;
    let at = |record: &InstructionRecord, index: u64| word(record, compare_address + index * 4);
    let bound = at(compare, 0)?;
    // CMP X16, #imm12 (SUBS XZR, X16, #imm12, unshifted).
    if bound & 0xffc0_03ff != 0xf100_021f
        || at(clamp, 1)? != CSEL_X16_X16_XZR_LS
        || at(load, 4)? != LDRSW_X16_X17_X16_LSL2
        || at(add, 6)? != ADD_X16_X17_X16
        || at(jump, 7)? != BR_X16
    {
        return None;
    }
    let count = ((bound >> 10) & 0xfff) + 1;
    if count > MAX_CLAMPED_ENTRIES {
        return None;
    }
    let (first_address, second_address) = (compare_address + 8, compare_address + 12);
    let (first, second) = (at(first, 2)?, at(second, 3)?);
    let is_adr_x17 = |word: u32| word & 0x9f00_001f == 0x1000_0011;
    let table_address = if first & 0x9f00_001f == 0x9000_0011 {
        // ADRP X17; ADD X17, X17, #imm12 (unshifted).
        if second & 0xffc0_03ff != 0x9100_0231 {
            return None;
        }
        let page = (first_address & !0xfff).checked_add_signed(adr_immediate(first) * 4096)?;
        page.checked_add(u64::from((second >> 10) & 0xfff))?
    } else if is_adr_x17(first) && second == NOP {
        adr(first, first_address)?
    } else if first == NOP && is_adr_x17(second) {
        adr(second, second_address)?
    } else {
        return None;
    };
    let anchor_address = compare_address + 20;
    let anchor_word = at(base, 5)?;
    if !is_adr_x17(anchor_word) {
        return None;
    }
    Some(ClampedSuffix {
        compare_address,
        clamp_address: compare_address + 4,
        count,
        table_address,
        anchor: adr(anchor_word, anchor_address)?,
        jump_address: compare_address + 28,
    })
}

fn clamped_dispatch(image: &Image, suffix: &ClampedSuffix) -> Option<Dispatch> {
    let dispatch_end = suffix.jump_address.checked_add(4)?;
    if !suffix.table_address.is_multiple_of(4) || !suffix.anchor.is_multiple_of(4) {
        return None;
    }
    let size = suffix.count as usize * 4;
    let (table_file_offset, bytes) = image
        .read_static_dispatch_table(suffix.table_address, size)
        .ok()?;
    if bytes.len() != size {
        return None;
    }
    let mut entries = Vec::with_capacity(suffix.count as usize);
    for (index, row) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let target_address = suffix
            .anchor
            .checked_add_signed(i64::from(i32::from_le_bytes(*row)))?;
        if target_address % 4 != 0
            || (suffix.compare_address..dispatch_end).contains(&target_address)
            || !image.is_executable_address(target_address)
        {
            return None;
        }
        let row_offset = index as u64 * 4;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: suffix.table_address.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: crate::analysis::hex(row),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address: suffix.jump_address,
        protected_start: suffix.clamp_address,
        compare_address: suffix.compare_address,
        evidence: JumpTableEvidence {
            encoding: CLAMPED_ENCODING.to_owned(),
            selector: "x16".to_owned(),
            guard_address: suffix.clamp_address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: None,
            table_address: suffix.table_address,
            table_file_offset,
            target_base: Some(suffix.anchor),
            entries,
            assumptions: Vec::new(),
        },
    })
}

/// Go's type-switch dispatcher bounds the index with UBFX or a low-bit AND.
/// Every possible index has a table row.
pub(crate) fn infer_bounded_absolute(
    image: &Image,
    graph: &FunctionGraph,
    allow_masked_and: bool,
) -> Vec<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho")
        || image.info.architecture != "aarch64"
    {
        return Vec::new();
    }
    let Some(owner) = verified_go_extent(image, graph.entry) else {
        return Vec::new();
    };
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let proof = bounded_absolute_suffix(&block.instructions, allow_masked_and)?;
            let end = proof.jump_address.checked_add(4)?;
            if proof.bounds_address < owner.start || end > owner.end {
                return None;
            }
            let size = proof.count * ABSOLUTE_ROW_BYTES;
            let (file_offset, bytes) = image
                .read_verified_bounded_dispatch_table(proof.table_address, size)
                .ok()?;
            if bytes.len() != size {
                return None;
            }
            let mut targets = BTreeSet::new();
            let mut entries = Vec::with_capacity(proof.count);
            for (index, row) in bytes.chunks_exact(ABSOLUTE_ROW_BYTES).enumerate() {
                let target = u64::from_le_bytes(row.try_into().ok()?);
                if (proof.bounds_address..end).contains(&target) {
                    return None;
                }
                verify_local_target(image, &owner, &mut targets, target)?;
                let delta = (index * ABSOLUTE_ROW_BYTES) as u64;
                entries.push(JumpTableEntry {
                    index: index as u32,
                    entry_address: proof.table_address.checked_add(delta)?,
                    file_offset: file_offset.checked_add(delta)?,
                    bytes: crate::analysis::hex(&row),
                    target_address: target,
                });
            }
            Some(Dispatch {
                jump_address: proof.jump_address,
                protected_start: proof.bounds_address.checked_add(4)?,
                compare_address: proof.bounds_address,
                evidence: JumpTableEvidence {
                    encoding: "aarch64_absolute_u64".to_owned(),
                    selector: format!("x{}", proof.selector),
                    guard_address: proof.bounds_address,
                    alternate_guard_address: None,
                    index_remap: None,
                    selector_proof: None,
                    reentry_guards: Vec::new(),
                    default_address: None,
                    table_address: proof.table_address,
                    table_file_offset: file_offset,
                    target_base: None,
                    entries,
                    assumptions: Vec::new(),
                },
            })
        })
        .collect()
}

fn verified_go_extent(image: &Image, entry: u64) -> Option<Range<u64>> {
    let functions = &image.go_call_index()?.table.entries;
    let index = functions
        .binary_search_by_key(&entry, |function| function.address)
        .ok()?;
    Some(entry..functions[index].end)
}

fn verify_local_target(
    image: &Image,
    owner: &Range<u64>,
    verified: &mut BTreeSet<u64>,
    target: u64,
) -> Option<()> {
    if !target.is_multiple_of(4)
        || target < owner.start
        || target.checked_add(4)? > owner.end
        || (verified.insert(target) && image.read_code(target, 4).ok()?.len() != 4)
    {
        return None;
    }
    Some(())
}

#[derive(Debug, PartialEq, Eq)]
struct BoundedAbsoluteSuffix {
    bounds_address: u64,
    selector: usize,
    count: usize,
    table_address: u64,
    jump_address: u64,
}

fn bounded_absolute_suffix(
    records: &[InstructionRecord],
    allow_masked_and: bool,
) -> Option<BoundedAbsoluteSuffix> {
    let [.., bound, page, add, load, branch] = records else {
        return None;
    };
    if branch.flow != "indirect_branch" {
        return None;
    }
    let address = bound.address;
    let page_address = address.checked_add(4)?;
    let jump_address = address.checked_add(16)?;
    let bound = word(bound, address)?;
    let immr = (bound >> 16) & 63;
    let imms = (bound >> 10) & 63;
    let bits = match bound & 0xffc0_0000 {
        // Non-wrapping UBFM Xd, Xn, #lsb, #last (UBFX).
        0xd340_0000 => imms.checked_sub(immr)? + 1,
        // AND Xd, Xn, #mask with N = 1 and no rotation: a single
        // 64-bit element with exactly imms + 1 low bits set.
        0x9240_0000 if allow_masked_and && immr == 0 => imms + 1,
        _ => return None,
    };
    let count = 1u32.checked_shl(bits)?;
    if count > MAX_ENTRIES {
        return None;
    }
    let selector = register(bound)?;
    // XZR is a constant source, so this table's full index domain would be spurious.
    register(bound >> 5)?;
    let page = word(page, page_address)?;
    let add = word(add, address.checked_add(8)?)?;
    let load = word(load, address.checked_add(12)?)?;
    let branch = word(branch, jump_address)?;
    let base = register(page)?;
    let target = register(load)?;
    if page & 0x9f00_0000 != 0x9000_0000
        || add & 0xffc0_0000 != 0x9100_0000
        || base == selector
        || register(add)? != base
        || register(add >> 5)? != base
        || load & 0xffe0_fc00 != 0xf860_7800
        || register(load >> 5)? != base
        || register(load >> 16)? != selector
        || branch != 0xd61f_0000 | ((target as u32) << 5)
    {
        return None;
    }
    let table_page = (page_address & !0xfff).checked_add_signed(adr_immediate(page) * 4096)?;
    let table_address = table_page.checked_add(u64::from((add >> 10) & 0xfff))?;
    if !table_address.is_multiple_of(ABSOLUTE_ROW_BYTES as u64) {
        return None;
    }
    Some(BoundedAbsoluteSuffix {
        bounds_address: address,
        selector,
        count: count as usize,
        table_address,
        jump_address,
    })
}

/// Instruction classes whose only register write is Rd (bits 4:0), and
/// whether that write is a 32-bit one, which clears bits 63:32 of the X
/// register: data processing (immediate and register classes) and loads
/// with an unsigned offset. `None` for every other class.
fn single_destination(word: u32) -> Option<bool> {
    let data_processing = word & 0x1f00_0000 == 0x1100_0000 // ADD/SUB immediate
        || word & 0x1f80_0000 == 0x1200_0000 // logical immediate
        || word & 0x1f80_0000 == 0x1280_0000 // move wide
        || word & 0x1f80_0000 == 0x1300_0000 // bitfield
        || word & 0x1f00_0000 == 0x0a00_0000 // logical shifted register
        || word & 0x1f20_0000 == 0x0b00_0000 // ADD/SUB shifted register
        || word & 0x1fe0_0000 == 0x1a80_0000; // conditional select
    if data_processing {
        return Some(word >> 31 == 0);
    }
    // LDRB, LDRH, LDR (32-bit) zero-extend; LDR (64-bit) does not.
    match word & 0xffc0_0000 {
        0x3940_0000 | 0x7940_0000 | 0xb940_0000 => Some(true),
        0xf940_0000 => Some(false),
        _ => None,
    }
}

/// Whether the last write of X`register` in `before`, the straight-line
/// instructions of the guard's block ahead of the comparison, is a 32-bit
/// write. Unclassified instructions stop the search.
fn upper_half_is_zero(before: &[InstructionRecord], register: usize) -> bool {
    for record in before.iter().rev() {
        if record.size != 4 || record.bytes.byte_len() != 4 {
            return false;
        }
        let Ok(word) = u32::from_str_radix(&record.bytes.as_str(), 16).map(u32::swap_bytes) else {
            return false;
        };
        if is_plain_store(word) {
            continue;
        }
        match single_destination(word) {
            Some(narrow) if (word & 31) as usize == register => return narrow,
            Some(_) => continue,
            None => return false,
        }
    }
    false
}

/// STR, STRB, STRH (unsigned offset), STUR forms and STP (signed offset):
/// stores that write no register.
fn is_plain_store(word: u32) -> bool {
    word & 0x3fc0_0000 == 0x3900_0000
        || word & 0x3fe0_0c00 == 0x3800_0000
        || word & 0x7fc0_0000 == 0x2900_0000
}

/// The dispatch forms of Go and of Clang with speculative load hardening,
/// which [`infer_guarded`] does not accept: a 64-bit bounds comparison, a
/// 32-bit comparison whose register the guard block zero-extends, the
/// re-clamp `cmp xN, #max; csel xN, xN, xzr, ls` inside the dispatch,
/// stores to the stack interleaved with the setup, and rows that hold
/// absolute 8-byte addresses (`ldr xT, [xB, xN, lsl #3]; br xT`).
fn infer_general(
    image: &Image,
    graph: &FunctionGraph,
    blocks: &BlockLookup<'_>,
    before: &[InstructionRecord],
    compare_record: &InstructionRecord,
    branch_record: &InstructionRecord,
    allow_frozen_absolute: bool,
) -> Option<Dispatch> {
    let compare_address = compare_record.address;
    let compare = word(compare_record, compare_address)?;
    // CMP Wn|Xn, #imm12 (SUBS ZR, Rn, #imm12, no shift), then B.HI.
    if compare & 0x7fc0_001f != 0x7100_001f {
        return None;
    }
    let wide = compare >> 31 == 1;
    let selector = register(compare >> 5)?;
    let limit = (compare >> 10) & 0xfff;
    let count = limit + 1;
    if count > MAX_GENERAL_ENTRIES {
        return None;
    }
    let guard_address = compare_address.checked_add(4)?;
    let branch = word(branch_record, guard_address)?;
    if branch & 0xff00_001f != 0x5400_0008 {
        return None;
    }
    let default_address =
        guard_address.checked_add_signed(signed((branch >> 5) & 0x7ffff, 19) * 4)?;
    let fallthrough = guard_address.checked_add(4)?;
    let dispatch = blocks.at(fallthrough)?;
    if dispatch.instructions.len() > 12 {
        return None;
    }
    let mut registers = [Value::Unknown; 31];
    registers[selector] = if wide || upper_half_is_zero(before, selector) {
        Value::Selector64
    } else {
        Value::Selector
    };
    let mut address = fallthrough;
    let mut table_setup = false;
    let mut target_setup = false;
    let mut loaded: Option<(u64, GeneralRow, usize)> = None;
    let mut computed: Option<(usize, u64)> = None;
    let mut jump = None;
    let mut instructions = dispatch.instructions.iter().peekable();
    while let Some(record) = instructions.next() {
        let instruction = word(record, address)?;
        let pc = address;
        address = address.checked_add(4)?;
        if instructions.peek().is_none() {
            // BR Xn.
            if instruction & 0xffff_fc1f != 0xd61f_0000 {
                return None;
            }
            jump = Some((pc, register(instruction >> 5)?));
            break;
        }
        if is_plain_store(instruction) {
            continue;
        }
        // CMP Xs, #limit; CSEL Xs, Xs, XZR, LS clamps the selector.
        if instruction == (0xf100_001f | (limit << 10) | ((selector as u32) << 5)) {
            let next = word(instructions.next()?, address)?;
            address = address.checked_add(4)?;
            let s = selector as u32;
            if next != 0x9a9f_9000 | (s << 5) | s {
                return None;
            }
            registers[selector] = Value::Selector64;
            continue;
        }
        let relaxed_macho = image.info.format == "macho"
            && instruction & 0x9f00_0000 == 0x1000_0000
            && instructions.peek().and_then(|next| word(next, address)) == Some(NOP);
        if instruction & 0x9f00_0000 == 0x9000_0000 || instruction == NOP || relaxed_macho {
            if table_setup || loaded.is_some() {
                return None;
            }
            let second = word(instructions.next()?, address)?;
            let (destination, table_address) = if relaxed_macho {
                (register(instruction)?, adr(instruction, pc)?)
            } else if instruction == NOP {
                (register(second)?, adr(second, address)?)
            } else {
                let reg = register(instruction)?;
                if second & 0xffc0_0000 != 0x9100_0000
                    || register(second >> 5)? != reg
                    || register(second)? != reg
                {
                    return None;
                }
                let page = (pc & !0xfff).checked_add_signed(adr_immediate(instruction) * 4096)?;
                (reg, page.checked_add(u64::from((second >> 10) & 0xfff))?)
            };
            registers[destination] = Value::Table(table_address);
            table_setup = true;
            address = address.checked_add(4)?;
            continue;
        }
        if instruction & 0x9f00_0000 == 0x1000_0000 {
            if target_setup {
                return None;
            }
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination) {
                return None;
            }
            registers[destination] = Value::TargetBase(adr(instruction, pc)?);
            target_setup = true;
            continue;
        }
        if instruction & 0xffe0_ffe0 == 0x2a00_03e0 {
            // MOV Wd, Wn zeroes the high half of the physical register.
            if !matches!(
                registers[register(instruction >> 16)?],
                Value::Selector | Value::Selector64
            ) {
                return None;
            }
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination) {
                return None;
            }
            registers[destination] = Value::ZeroExtendedSelector;
            continue;
        }
        let row = match instruction & 0xffe0_fc00 {
            0x3860_4800 => Some((GeneralRow::Byte, true)), // LDRB Wt, [Xn, Wm, UXTW]
            0x3860_6800 => Some((GeneralRow::Byte, false)), // LDRB Wt, [Xn, Xm]
            0x7860_5800 => Some((GeneralRow::Half, true)), // LDRH Wt, [Xn, Wm, UXTW #1]
            0x7860_7800 => Some((GeneralRow::Half, false)), // LDRH Wt, [Xn, Xm, LSL #1]
            0xb8a0_7800 => Some((GeneralRow::Word, false)), // LDRSW Xt, [Xn, Xm, LSL #2]
            0xf860_7800 => Some((GeneralRow::Absolute, false)), // LDR Xt, [Xn, Xm, LSL #3]
            _ => None,
        };
        if let Some((row, uses_w)) = row {
            let Value::Table(table_address) = registers[register(instruction >> 5)?] else {
                return None;
            };
            let index = registers[register(instruction >> 16)?];
            let valid_index = if uses_w {
                matches!(index, Value::Selector | Value::Selector64)
            } else {
                matches!(index, Value::Selector64 | Value::ZeroExtendedSelector)
            };
            if loaded.is_some() || !valid_index {
                return None;
            }
            let destination = register(instruction)?;
            loaded = Some((table_address, row, destination));
            registers[destination] = Value::Unknown;
            continue;
        }
        // ADD Xd, Xbase, Xrow with the row encoding's shift.
        let (_, row, row_register) = loaded?;
        let shift = match row {
            GeneralRow::Byte | GeneralRow::Half => 0x8b00_0800,
            GeneralRow::Word => 0x8b00_0000,
            GeneralRow::Absolute => return None,
        };
        if computed.is_some()
            || instruction & 0xffe0_fc00 != shift
            || register(instruction >> 16)? != row_register
        {
            return None;
        }
        let Value::TargetBase(base) = registers[register(instruction >> 5)?] else {
            return None;
        };
        let target = register(instruction)?;
        registers[target] = Value::Unknown;
        computed = Some((target, base));
    }
    let (jump_address, jump_register) = jump?;
    let (table_address, row, row_register) = loaded?;
    let (target_base, width, encoding_name) = match row {
        GeneralRow::Absolute => {
            if computed.is_some() || row_register != jump_register {
                return None;
            }
            (None, 8, "aarch64_absolute_u64")
        }
        _ => {
            let (target, base) = computed?;
            if target != jump_register {
                return None;
            }
            let (width, name) = match row {
                GeneralRow::Byte => (1, "aarch64_pc_relative_u8_scaled4"),
                GeneralRow::Half => (2, "aarch64_pc_relative_u16_scaled4"),
                _ => (4, "aarch64_pc_relative_i32"),
            };
            (Some(base), width, name)
        }
    };
    let dispatch_end = jump_address.checked_add(4)?;
    let valid_destination = |address: u64| {
        address % 4 == 0
            && !(compare_address..dispatch_end).contains(&address)
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address)
        || target_base.is_some_and(|base| base % 4 != 0)
        || table_address % width as u64 != 0
    {
        return None;
    }
    let size = count as usize * width;
    let mut frozen_extent = None;
    let (table_file_offset, bytes) = match image.read_static_dispatch_table(table_address, size) {
        Ok(table) => table,
        Err(_) if allow_frozen_absolute && matches!(row, GeneralRow::Absolute) => {
            let extent = verified_go_extent(image, graph.entry)?;
            if compare_address < extent.start || dispatch_end > extent.end {
                return None;
            }
            frozen_extent = Some(extent);
            image
                .read_verified_bounded_dispatch_table(table_address, size)
                .ok()?
        }
        Err(_) => return None,
    };
    if bytes.len() != size {
        return None;
    }
    let mut verified = BTreeSet::new();
    if let Some(extent) = &frozen_extent {
        verify_local_target(image, extent, &mut verified, default_address)?;
    }
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        let target_address = match (row, target_base) {
            ([low], Some(base)) => base.checked_add(u64::from(*low) * 4)?,
            ([low, high], Some(base)) => {
                base.checked_add(u64::from(u16::from_le_bytes([*low, *high])) * 4)?
            }
            ([a, b, c, d], Some(base)) => {
                base.checked_add_signed(i64::from(i32::from_le_bytes([*a, *b, *c, *d])))?
            }
            (row, None) if row.len() == 8 => u64::from_le_bytes(row.try_into().ok()?),
            _ => return None,
        };
        if !valid_destination(target_address) {
            return None;
        }
        if let Some(extent) = &frozen_extent {
            verify_local_target(image, extent, &mut verified, target_address)?;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: crate::analysis::hex(&row),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address,
        protected_start: compare_address.checked_add(4)?,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: encoding_name.to_owned(),
            selector: format!("{}{selector}", if wide { "x" } else { "w" }),
            guard_address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base,
            entries,
            assumptions: Vec::new(),
        },
    })
}

const MAX_GENERAL_ENTRIES: u32 = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeneralRow {
    Byte,
    Half,
    Word,
    Absolute,
}

/// Recover the table behind one guard. Destinations may not lie between
/// `guarded_start` and the end of the dispatch sequence, and the range after
/// the instruction at `guarded_start` is the one no other transfer may enter.
fn infer_guarded(
    image: &Image,
    blocks: &BlockLookup<'_>,
    compare: &InstructionRecord,
    branch: &InstructionRecord,
    compare_address: u64,
    guarded_start: u64,
) -> Option<Dispatch> {
    // CMP Wn, #imm12 (SUBS WZR, Wn, #imm12) and B.HI.
    let compare = word(compare, compare_address)?;
    if compare & 0xffc0_001f != 0x7100_001f {
        return None;
    }
    let selector = register(compare >> 5)?;
    let count = ((compare >> 10) & 0xfff) + 1;
    if count > MAX_ENTRIES {
        return None;
    }
    let guard_address = compare_address.checked_add(4)?;
    let branch = word(branch, guard_address)?;
    if branch & 0xff00_001f != 0x5400_0008 {
        return None;
    }
    let default_address =
        guard_address.checked_add_signed(signed((branch >> 5) & 0x7ffff, 19) * 4)?;
    let fallthrough = guard_address.checked_add(4)?;
    let dispatch = blocks.at(fallthrough)?;
    let [setup @ .., add, jump] = dispatch.instructions.as_slice() else {
        return None;
    };
    if !(3..=5).contains(&setup.len()) {
        return None;
    }
    let mut address = fallthrough;
    let mut registers = [Value::Unknown; 31];
    registers[selector] = Value::Selector;
    let mut table_setup = false;
    let mut target_setup = false;
    let mut copied = false;
    let mut loaded = false;
    let mut instructions = setup.iter().peekable();
    while let Some(record) = instructions.next() {
        let instruction = word(record, address)?;
        let pc = address;
        address = address.checked_add(4)?;
        // Mach-O linker optimization hints can relax ADRP+ADD to ADR+NOP.
        // ELF LLD emits the same address calculation as NOP+ADR.
        let relaxed_macho = image.info.format == "macho"
            && instruction & 0x9f00_0000 == 0x1000_0000
            && instructions.peek().and_then(|next| word(next, address)) == Some(NOP);
        if instruction & 0x9f00_0000 == 0x9000_0000 || instruction == NOP || relaxed_macho {
            if table_setup || loaded {
                return None;
            }
            let second = word(instructions.next()?, address)?;
            let (destination, table_address) = if relaxed_macho {
                (register(instruction)?, adr(instruction, pc)?)
            } else if instruction == NOP {
                (register(second)?, adr(second, address)?)
            } else {
                let reg = register(instruction)?;
                if second & 0xffc0_0000 != 0x9100_0000
                    || register(second >> 5)? != reg
                    || register(second)? != reg
                {
                    return None;
                }
                let page = (pc & !0xfff).checked_add_signed(adr_immediate(instruction) * 4096)?;
                (reg, page.checked_add(u64::from((second >> 10) & 0xfff))?)
            };
            registers[destination] = Value::Table(table_address);
            table_setup = true;
            address = address.checked_add(4)?;
        } else if instruction & 0x9f00_0000 == 0x1000_0000 {
            if target_setup {
                return None;
            }
            registers[register(instruction)?] = Value::TargetBase(adr(instruction, pc)?);
            target_setup = true;
        } else if instruction & 0xffe0_ffe0 == 0x2a00_03e0 {
            // MOV Wd, Wn zeroes the high half of the physical register.
            if loaded || copied || registers[register(instruction >> 16)?] != Value::Selector {
                return None;
            }
            registers[register(instruction)?] = Value::ZeroExtendedSelector;
            copied = true;
        } else {
            let (encoding, uses_w) = match instruction & 0xffe0_fc00 {
                0x3860_4800 => (Encoding::Byte, true), // LDRB Wt, [Xn, Wm, UXTW]
                0x3860_6800 => (Encoding::Byte, false), // LDRB Wt, [Xn, Xm]
                0x7860_5800 => (Encoding::Half, true), // LDRH Wt, [Xn, Wm, UXTW #1]
                0x7860_7800 => (Encoding::Half, false), // LDRH Wt, [Xn, Xm, LSL #1]
                0xb8a0_7800 => (Encoding::Word, false), // LDRSW Xt, [Xn, Xm, LSL #2]
                _ => return None,
            };
            let Value::Table(table_address) = registers[register(instruction >> 5)?] else {
                return None;
            };
            let index = registers[register(instruction >> 16)?];
            let valid_index = matches!(
                (uses_w, index, copied),
                (true, Value::Selector, false) | (false, Value::ZeroExtendedSelector, true)
            );
            if loaded || !valid_index {
                return None;
            }
            registers[register(instruction)?] = Value::Row {
                table_address,
                encoding,
            };
            loaded = true;
        }
    }
    // ADD Xd, Xbase, Xrow with the row encoding's shift, followed by BR Xd.
    let add = word(add, address)?;
    let Value::TargetBase(target_base) = registers[register(add >> 5)?] else {
        return None;
    };
    let Value::Row {
        table_address,
        encoding,
    } = registers[register(add >> 16)?]
    else {
        return None;
    };
    let (width, add_opcode, encoding_name) = match encoding {
        Encoding::Byte => (1, 0x8b00_0800, "aarch64_pc_relative_u8_scaled4"),
        Encoding::Half => (2, 0x8b00_0800, "aarch64_pc_relative_u16_scaled4"),
        Encoding::Word => (4, 0x8b00_0000, "aarch64_pc_relative_i32"),
    };
    if add & 0xffe0_fc00 != add_opcode {
        return None;
    }
    let jump_address = address.checked_add(4)?;
    let jump = word(jump, jump_address)?;
    if jump & 0xffff_fc1f != 0xd61f_0000 || register(jump >> 5)? != register(add)? {
        return None;
    }
    let dispatch_end = jump_address.checked_add(4)?;
    let valid_destination = |address| {
        address % 4 == 0
            && !(guarded_start..dispatch_end).contains(&address)
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address)
        || target_base % 4 != 0
        || table_address % width as u64 != 0
    {
        return None;
    }
    let (table_file_offset, bytes) = image
        .read_static_jump_table(table_address, count as usize * width)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        let (offset, bytes) = match row {
            [low] => (i64::from(*low) * 4, format!("{low:02x}")),
            [low, high] => (
                i64::from(u16::from_le_bytes([*low, *high])) * 4,
                format!("{low:02x}{high:02x}"),
            ),
            [a, b, c, d] => (
                i64::from(i32::from_le_bytes([*a, *b, *c, *d])),
                format!("{a:02x}{b:02x}{c:02x}{d:02x}"),
            ),
            _ => return None,
        };
        let target_address = target_base.checked_add_signed(offset)?;
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes,
            target_address,
        });
    }

    Some(Dispatch {
        jump_address,
        protected_start: guarded_start.checked_add(4)?,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: encoding_name.to_owned(),
            selector: format!("w{selector}"),
            guard_address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: Some(target_base),
            entries,
            assumptions: Vec::new(),
        },
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Unknown,
    /// The W register holds the bounded selector; the X register's upper
    /// half is unknown.
    Selector,
    /// The whole X register holds the bounded selector.
    Selector64,
    ZeroExtendedSelector,
    Table(u64),
    TargetBase(u64),
    Row {
        table_address: u64,
        encoding: Encoding,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Byte,
    Half,
    Word,
}

fn word(record: &InstructionRecord, address: u64) -> Option<u32> {
    if record.address != address
        || address % 4 != 0
        || record.size != 4
        || record.bytes.byte_len() != 4
    {
        return None;
    }
    Some(
        u32::from_str_radix(&record.bytes.as_str(), 16)
            .ok()?
            .swap_bytes(),
    )
}

fn register(bits: u32) -> Option<usize> {
    let reg = (bits & 31) as usize;
    (reg < 31).then_some(reg)
}

fn signed(bits: u32, width: u32) -> i64 {
    i64::from(((bits << (32 - width)) as i32) >> (32 - width))
}

fn adr_immediate(instruction: u32) -> i64 {
    signed(
        ((instruction >> 3) & 0x1f_fffc) | ((instruction >> 29) & 3),
        21,
    )
}

fn adr(instruction: u32, address: u64) -> Option<u64> {
    if instruction & 0x9f00_0000 != 0x1000_0000 {
        return None;
    }
    address.checked_add_signed(adr_immediate(instruction))
}

#[cfg(test)]
mod bounded_absolute_tests {
    use super::*;

    const ADDRESS: u64 = 0x1000_e0260;
    // Go 1.27.4, go/parser.(*resolver).Visit, arm64 Mach-O.
    const WORDS: [u32; 5] = [
        0xd346_2d4a,
        0xd000_0ae3,
        0x912b_0063,
        0xf86a_787b,
        0xd61f_0360,
    ];

    fn records(words: [u32; 5], address: u64) -> Vec<InstructionRecord> {
        words
            .into_iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: address + index as u64 * 4,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!(
                    "{:08x}",
                    word.swap_bytes()
                ))
                .unwrap(),
                text: String::new(),
                flow: if index == 4 {
                    "indirect_branch".into()
                } else {
                    Default::default()
                },
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect()
    }

    #[test]
    fn accepts_observed_six_and_seven_bit_go_dispatches() {
        assert_eq!(
            bounded_absolute_suffix(&records(WORDS, ADDRESS), false),
            Some(BoundedAbsoluteSuffix {
                bounds_address: ADDRESS,
                selector: 10,
                count: 64,
                table_address: 0x1002_3eac0,
                jump_address: ADDRESS + 16,
            })
        );
        // go/printer.(*printer).expr1 uses all seven extracted selector bits.
        let address = 0x1000_f21cc;
        let words = [
            0xd34d_4ca5,
            0xb000_0a62,
            0x910d_8042,
            0xf865_785b,
            0xd61f_0360,
        ];
        assert_eq!(
            bounded_absolute_suffix(&records(words, address), false),
            Some(BoundedAbsoluteSuffix {
                bounds_address: address,
                selector: 5,
                count: 128,
                table_address: 0x1002_3f360,
                jump_address: address + 16,
            })
        );
    }

    #[test]
    fn rejects_unbounded_or_inconsistent_dispatch_inputs() {
        let reject = |index: usize, word: u32| {
            let mut words = WORDS;
            words[index] = word;
            assert_eq!(
                bounded_absolute_suffix(&records(words, ADDRESS), false),
                None
            );
        };
        reject(0, WORDS[0] & !(63 << 10) | (5 << 10)); // Wrapping UBFM.
        reject(0, WORDS[0] & !(63 << 10) | (13 << 10)); // 256 rows.
        reject(0, WORDS[0] | (31 << 5)); // The index is always zero.
        reject(0, WORDS[0] & !31 | 3); // ADRP overwrites the index.
        reject(2, WORDS[2] ^ 1); // ADD writes a different register.
        reject(3, WORDS[3] ^ (1 << 16)); // LDR uses a different index.
        reject(3, WORDS[3] ^ (1 << 12)); // Unscaled register offset.
        reject(4, WORDS[4] ^ (1 << 5)); // BR uses a different pointer.
        let mut gap = records(WORDS, ADDRESS);
        gap[2].address += 4;
        assert_eq!(bounded_absolute_suffix(&gap, false), None);
    }

    #[test]
    fn accepts_observed_low_masked_go_dispatches_under_current_profile() {
        // go/ast.(*Object).Pos and go/printer.getLastComment on arm64 Mach-O.
        let cases = [
            (
                0x1000_c72b0,
                [
                    0x9240_0cc6,
                    0xd000_0ba0,
                    0x9137_8000,
                    0xf866_781b,
                    0xd61f_0360,
                ],
                6,
                16,
                0x1002_3dde0,
            ),
            (
                0x1000_fb378,
                [
                    0x9240_0842,
                    0xd000_0a03,
                    0x9111_0063,
                    0xf862_787b,
                    0xd61f_0360,
                ],
                2,
                8,
                0x1002_3d440,
            ),
        ];
        for (address, words, selector, count, table_address) in cases {
            let records = records(words, address);
            assert_eq!(bounded_absolute_suffix(&records, false), None);
            assert_eq!(
                bounded_absolute_suffix(&records, true),
                Some(BoundedAbsoluteSuffix {
                    bounds_address: address,
                    selector,
                    count,
                    table_address,
                    jump_address: address + 16,
                })
            );
        }
    }

    #[test]
    fn rejects_masks_or_operands_without_a_bounded_low_bit_domain() {
        let address = 0x1000_c72b0;
        let words = [
            0x9240_0cc6,
            0xd000_0ba0,
            0x9137_8000,
            0xf866_781b,
            0xd61f_0360,
        ];
        let bound = words[0];
        for invalid in [
            bound | (1 << 16),               // A rotated mask includes the top bit.
            bound & !(1 << 22),              // A replicated mask sets bits in both halves.
            bound & !(1 << 31 | 1 << 22),    // AND Wd, Wn.
            bound | (1 << 29),               // ORR retains unbounded source bits.
            bound & !(63 << 10) | (7 << 10), // 256 rows.
            bound | (31 << 5),               // XZR admits only one possible index.
            bound | 31,                      // Writes SP rather than the index.
            bound ^ 1,                       // Writes a different register.
        ] {
            let mut candidate = words;
            candidate[0] = invalid;
            assert_eq!(
                bounded_absolute_suffix(&records(candidate, address), true),
                None
            );
        }
    }
}

#[cfg(test)]
mod clamped_tests {
    use super::*;

    const ADDRESS: u64 = 0x1_0000_7010;
    // bin/dash, arm64e, macOS 27.2.1: cmp x16, #0xe ... br x16.
    const WORDS: [u32; 8] = [
        0xf100_3a1f,
        0x9a9f_9210,
        0x9000_0011,
        0x9109_9231,
        0xb8b0_7a30,
        0x1000_0011,
        0x8b10_0230,
        0xd61f_0200,
    ];

    fn records(words: &[u32], address: u64) -> Vec<InstructionRecord> {
        words
            .iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: address + index as u64 * 4,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!(
                    "{:08x}",
                    word.swap_bytes()
                ))
                .unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect()
    }

    #[test]
    fn reads_the_hardened_sequence_and_its_bound() {
        let expected = ClampedSuffix {
            compare_address: ADDRESS,
            clamp_address: ADDRESS + 4,
            count: 15,
            table_address: 0x1_0000_7264,
            anchor: ADDRESS + 20,
            jump_address: ADDRESS + 28,
        };
        assert_eq!(clamped_suffix(&records(&WORDS, ADDRESS)), Some(expected));
        // Instructions before the sequence do not matter.
        let mut longer = vec![0xaa10_03e9, 0x5280_0058];
        longer.extend(WORDS);
        let found = clamped_suffix(&records(&longer, ADDRESS - 8)).unwrap();
        assert_eq!(found.compare_address, ADDRESS);
        assert_eq!(found.count, 15);
        // ADR X17 with a NOP, as a linker optimization hint leaves it.
        let mut relaxed = WORDS;
        relaxed[2] = 0x1000_1291; // adr x17, #+0x250
        relaxed[3] = NOP;
        let found = clamped_suffix(&records(&relaxed, ADDRESS)).unwrap();
        assert_eq!(found.table_address, ADDRESS + 8 + 0x250);
    }

    #[test]
    fn refuses_a_sequence_that_does_not_bound_or_compute_the_row() {
        let reject = |index: usize, word: u32| {
            let mut words = WORDS;
            words[index] = word;
            assert_eq!(clamped_suffix(&records(&words, ADDRESS)), None, "{index}");
        };
        reject(0, WORDS[0] ^ 1); // CMP X17.
        reject(0, WORDS[0] | 1 << 22); // CMP X16, #N, LSL #12.
        reject(0, 0xf108_021f); // CMP X16, #0x200: 513 rows, above the 512 read.
        reject(1, 0x9a9f_8210); // CSEL ... HI keeps the large rows.
        reject(1, 0x9a91_9210); // CSEL X16, X16, X17, LS.
        reject(2, WORDS[2] ^ 1); // ADRP X16.
        reject(3, WORDS[3] ^ 1); // ADD X16.
        reject(4, WORDS[4] ^ (1 << 12)); // Unscaled index.
        reject(5, WORDS[5] ^ 1); // ADR X16.
        reject(6, 0x8b11_0230); // ADD X16, X17, X17.
        reject(7, 0xd61f_0220); // BR X17.
        let mut gap = records(&WORDS, ADDRESS);
        gap[4].address += 4;
        assert_eq!(clamped_suffix(&gap), None);
        assert_eq!(clamped_suffix(&records(&WORDS[1..], ADDRESS + 4)), None);
    }
}

#[cfg(test)]
mod block_lookup_tests {
    use super::*;

    fn block(start: u64, tag: u64) -> Block {
        Block {
            start,
            instructions: Vec::new(),
            successors: smallvec::smallvec![tag],
        }
    }

    /// P2-L2: the indexed lookup returns exactly what the linear find did,
    /// first block for a repeated start included, sorted or not.
    #[test]
    fn block_lookup_matches_linear_find() {
        let sorted = vec![
            block(0x10, 0),
            block(0x20, 1),
            block(0x20, 2),
            block(0x40, 3),
        ];
        let unsorted = vec![
            block(0x40, 0),
            block(0x10, 1),
            block(0x20, 2),
            block(0x10, 3),
        ];
        for blocks in [&sorted, &unsorted] {
            let lookup = BlockLookup::new(blocks);
            for start in [0, 0x10, 0x18, 0x20, 0x40, 0x50] {
                let linear = blocks.iter().find(|block| block.start == start);
                assert_eq!(
                    lookup.at(start).map(|block| block.successors[0]),
                    linear.map(|block| block.successors[0]),
                    "start {start:#x}"
                );
            }
        }
        assert!(matches!(BlockLookup::new(&sorted), BlockLookup::Sorted(_)));
        assert!(matches!(BlockLookup::new(&unsorted), BlockLookup::Map(_)));
    }
}
