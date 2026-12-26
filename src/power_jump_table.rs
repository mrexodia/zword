//! PowerPC / Cell PPU jump tables in the shape SNC, GCC, and LLVM emit for a
//! dense `switch` statement:
//!
//! ```text
//!     cmplwi crF, sel, N          # or cmpldi; guard: sel <= N (N+1 rows)
//!     bgt    crF, default         # or ble crF, dispatch
//! dispatch:
//!     lwz    base, disp(r2)       # TOC-loaded table base (or addis + addi/ori)
//!     rldic  idx, sel, 2, 30      # or rlwinm / slwi (scale by 4)
//!     lwzx   off, idx, base       # signed 32-bit table-relative offset
//!     extsw  off, off             # optional sign extension
//!     add    tgt, off, base       # target = base + off
//!     mtctr  tgt
//!     bctr
//! ```
//!
//! Every entry is read from file-backed bytes; every destination must be
//! 4-byte aligned, executable, and outside the guard and dispatch setup.

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::ir::decode_hex_into;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};
use crate::power::{Insn, Op, Variant, decode::decode as decode_words};

const MAX_ENTRIES: u64 = 512;
const MAX_SETUP: usize = 12;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegVal {
    Unknown,
    Selector,
    /// Original register whose low `width` bits were zero-extended into the
    /// compared selector register (`clrlwi rCmp, rOrig, 32 - width`). Valid
    /// only when masked to `<= width` low bits during table index scaling.
    SelectorMasked(u8),
    Scaled(u8),
    Upper(u64),
    Base(u64),
    Row {
        table: u64,
    },
    Target {
        table: u64,
    },
}

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    let Some(variant) = Variant::for_architecture(&image.info.architecture) else {
        return Vec::new();
    };
    if image.info.format != "elf" {
        return Vec::new();
    }
    let toc = image.power_toc();
    graph
        .blocks
        .iter()
        .filter_map(|block| infer_from_guard(image, graph, variant, toc, &block.instructions))
        .collect()
}

fn decode(record: &InstructionRecord, variant: Variant) -> Option<(u32, Insn)> {
    let mut raw = [0u8; 4];
    if record.size != 4 || decode_hex_into(&record.bytes, &mut raw)? != 4 {
        return None;
    }
    let word = variant.word(raw);
    let mut insn = decode_words(word, None, record.address, variant.wide())?;
    if let Some(target) = insn.target {
        insn.target = Some(variant.wrap(target));
    }
    Some((word, insn))
}

/// Parsed guard branch + compare summary for a single block.
struct GuardInfo {
    branch_address: u64,
    compare_address: u64,
    compare_index: usize,
    selector: u8,
    dispatch_start: u64,
    default_address: Option<u64>,
    count: u64,
}

/// Extract a PowerPC unsigned immediate range guard (`cmplwi`/`cmpldi` + `bc`
/// or conditional return `bclr`) from a block's instructions.
fn parse_guard(variant: Variant, instructions: &[InstructionRecord]) -> Option<GuardInfo> {
    let [before @ .., branch_record] = instructions else {
        return None;
    };
    let (bword, binsn) = decode(branch_record, variant)?;
    let bop = bword >> 26;
    let is_bclr = bop == 19 && ((bword >> 1) & 0x3ff) == 16 && (bword & 1) == 0;
    if bop != 16 && !is_bclr {
        return None;
    }
    let bo = ((bword >> 21) & 31) as u8;
    let bi = ((bword >> 16) & 31) as u8;
    let cr_field = bi / 4;
    let cr_bit = bi % 4;
    // Branch condition sense: bo bit 4 == 0 (conditional on CR), bit 3 == 1 means branch-if-true.
    if bo & 16 != 0 || bo & 4 == 0 {
        return None;
    }
    let branch_if_true = (bo & 8) != 0;
    let fallthrough = branch_record
        .address
        .checked_add(u64::from(branch_record.size))?;

    // Find the last `cmplwi`/`cmpldi` writing `cr_field` before the branch.
    let mut cmp_info = None;
    for (idx, record) in before.iter().enumerate().rev() {
        let (cword, _cinsn) = decode(record, variant)?;
        if cword >> 26 == 10 {
            let bf = ((cword >> 23) & 7) as u8;
            if bf == cr_field {
                let ra = ((cword >> 16) & 31) as u8;
                let imm = u64::from(cword & 0xffff);
                cmp_info = Some((idx, record.address, ra, imm));
                break;
            }
        } else if cword >> 26 == 31 && ((cword >> 1) & 0x3ff) == 32 {
            let bf = ((cword >> 23) & 7) as u8;
            if bf == cr_field {
                return None;
            }
        }
    }
    let (compare_index, compare_address, selector, limit) = cmp_info?;
    if limit >= MAX_ENTRIES {
        return None;
    }

    let (dispatch_start, default_address, count) = if is_bclr {
        // Conditional return (`bgtlr` / `bgelr`): taken returns (resolved to
        // a real `blr` return site in `branch_record.successors` when present),
        // fallthrough is the guarded dispatch.
        let ret_target = branch_record
            .successors
            .iter()
            .copied()
            .find(|&t| t != fallthrough);
        match (cr_bit, branch_if_true) {
            (1, true) => (fallthrough, ret_target, limit + 1),
            (0, false) => (fallthrough, ret_target, limit),
            _ => return None,
        }
    } else {
        let taken_target = binsn.target?;
        // cr_bit == 1 is GT:
        //   - bgt (branch_if_true=true)  -> taken is default, fallthrough is dispatch (0..=limit)
        //   - ble (branch_if_true=false) -> taken is dispatch, fallthrough is default (0..=limit)
        // cr_bit == 0 is LT:
        //   - blt (branch_if_true=true)  -> taken is dispatch, fallthrough is default (0..limit)
        //   - bge (branch_if_true=false) -> taken is default, fallthrough is dispatch (0..limit)
        match (cr_bit, branch_if_true) {
            (1, true) => (fallthrough, Some(taken_target), limit + 1),
            (1, false) => (taken_target, Some(fallthrough), limit + 1),
            (0, true) => (taken_target, Some(fallthrough), limit),
            (0, false) => (fallthrough, Some(taken_target), limit),
            _ => return None,
        }
    };
    if count == 0 || count > MAX_ENTRIES {
        return None;
    }
    Some(GuardInfo {
        branch_address: branch_record.address,
        compare_address,
        compare_index,
        selector,
        dispatch_start,
        default_address,
        count,
    })
}

fn step_reg_state(
    image: &Image,
    variant: Variant,
    toc: Option<u64>,
    record: &InstructionRecord,
    regs: &mut [RegVal; 32],
    ctr: &mut RegVal,
) -> Option<()> {
    let (word, insn) = decode(record, variant)?;
    let op = word >> 26;
    let rt = ((word >> 21) & 31) as usize;
    let ra = ((word >> 16) & 31) as usize;
    let rb = ((word >> 11) & 31) as usize;
    match op {
        // `lwz rt, disp(r2)` loading a 32-bit table base pointer from TOC/GOT.
        32 if ra == 2 => {
            if let Some(toc_addr) = toc {
                let disp = i64::from(word as i16);
                let slot = variant.wrap(toc_addr.wrapping_add_signed(disp));
                if let Ok(read) = image.read_mapped_bytes(slot, 4)
                    && let Ok(arr) = <[u8; 4]>::try_from(read.bytes.as_slice())
                {
                    let ptr = u64::from(variant.word(arr));
                    regs[rt] = RegVal::Base(variant.wrap(ptr));
                } else {
                    regs[rt] = RegVal::Unknown;
                }
            } else {
                regs[rt] = RegVal::Unknown;
            }
        }
        // `ld rt, disp(r2)` loading a 64-bit table base pointer from TOC/GOT.
        58 if (word & 3) == 0 && ra == 2 => {
            if let Some(toc_addr) = toc {
                let disp = i64::from((word as i16) & !3);
                let slot = variant.wrap(toc_addr.wrapping_add_signed(disp));
                if let Ok(read) = image.read_mapped_bytes(slot, 8)
                    && let Ok(arr) = <[u8; 8]>::try_from(read.bytes.as_slice())
                {
                    let ptr = if variant.little_endian() {
                        u64::from_le_bytes(arr)
                    } else {
                        u64::from_be_bytes(arr)
                    };
                    regs[rt] = RegVal::Base(variant.wrap(ptr));
                } else {
                    regs[rt] = RegVal::Unknown;
                }
            } else {
                regs[rt] = RegVal::Unknown;
            }
        }
        // `addis rt, ra|0, simm`
        15 => {
            let simm = i64::from(word as i16) << 16;
            if ra == 0 {
                regs[rt] = RegVal::Upper(variant.wrap(simm as u64));
            } else if ra == 2
                && let Some(toc_addr) = toc
            {
                regs[rt] = RegVal::Upper(variant.wrap(toc_addr.wrapping_add_signed(simm)));
            } else {
                regs[rt] = RegVal::Unknown;
            }
        }
        // `addi rt, ra, simm`
        14 => {
            let simm = i64::from(word as i16);
            regs[rt] = match regs[ra] {
                RegVal::Upper(v) | RegVal::Base(v) => {
                    RegVal::Base(variant.wrap(v.wrapping_add_signed(simm)))
                }
                _ => RegVal::Unknown,
            };
        }
        // `ori ra, rs, uimm`
        24 => {
            let uimm = u64::from(word & 0xffff);
            regs[ra] = match regs[rt] {
                RegVal::Upper(v) => RegVal::Base(variant.wrap(v | uimm)),
                other if uimm == 0 => other,
                _ => RegVal::Unknown,
            };
        }
        // `rlwinm ra, rs, sh, mb, me` (scale selector by 4: sh == 2)
        21 => {
            let sh = ((word >> 11) & 31) as u8;
            let mb = ((word >> 6) & 31) as u8;
            let me = ((word >> 1) & 31) as u8;
            let src = regs[rt];
            regs[ra] = if sh == 2 && me == 29 && mb <= 29 {
                match src {
                    RegVal::Selector => RegVal::Scaled(2),
                    RegVal::SelectorMasked(w) if 30u8.saturating_sub(mb) <= w => RegVal::Scaled(2),
                    _ => RegVal::Unknown,
                }
            } else if sh == 0 && me == 31 {
                match src {
                    RegVal::Selector => RegVal::Selector,
                    RegVal::SelectorMasked(w) if 32u8.saturating_sub(mb) <= w => RegVal::Selector,
                    _ => RegVal::Unknown,
                }
            } else {
                RegVal::Unknown
            };
        }
        // `rldic` / `rldicr` / `rldicl` (op 30): SNC emits `rldic rIdx, rSel, 2, 30` (xo=2, sh=2)
        30 => {
            let sh = (((word >> 11) & 31) | (((word >> 1) & 1) << 5)) as u8;
            let xo3 = (word >> 2) & 7;
            regs[ra] = if regs[rt] == RegVal::Selector && sh == 2 && matches!(xo3, 1 | 2) {
                RegVal::Scaled(2)
            } else if regs[rt] == RegVal::Selector && sh == 0 && xo3 == 0 {
                RegVal::Selector
            } else {
                RegVal::Unknown
            };
        }
        31 => {
            let xo = (word >> 1) & 0x3ff;
            match xo {
                // `lwzx rt, ra, rb` or `lwax rt, ra, rb`
                23 | 341 => {
                    let a = if ra == 0 { RegVal::Unknown } else { regs[ra] };
                    let b = regs[rb];
                    regs[rt] = match (a, b) {
                        (RegVal::Scaled(2), RegVal::Base(table))
                        | (RegVal::Base(table), RegVal::Scaled(2)) => RegVal::Row { table },
                        _ => RegVal::Unknown,
                    };
                }
                // `extsw ra, rs`
                986 => {
                    regs[ra] = regs[rt];
                }
                // `add rt, ra, rb`
                266 => {
                    regs[rt] = match (regs[ra], regs[rb]) {
                        (RegVal::Row { table }, RegVal::Base(base))
                        | (RegVal::Base(base), RegVal::Row { table })
                            if base == table =>
                        {
                            RegVal::Target { table }
                        }
                        _ => RegVal::Unknown,
                    };
                }
                // `or ra, rs, rb` (`mr` when rs == rb)
                444 if rt == rb => {
                    regs[ra] = regs[rt];
                }
                // `mtctr rs` (mtspr 9, rs)
                467 if ((word >> 16) & 31) == 9 && ((word >> 11) & 31) == 0 => {
                    *ctr = regs[rt];
                }
                _ => {
                    if let Some(Op::R(dst)) = insn.operands().first() {
                        regs[usize::from(*dst)] = RegVal::Unknown;
                    }
                }
            }
        }
        // Other GPR-writing loads/stores: clear destination GPR conservatively
        // (stores have op in 36..=47 or 52..=55 or 62 and do not write a GPR).
        32..=35 | 40..=43 | 58 => {
            regs[rt] = RegVal::Unknown;
        }
        _ => {}
    }
    Some(())
}

/// Inspect a guard block ending in a conditional branch after an unsigned
/// immediate compare (`cmplwi` / `cmpldi`) on `crF`.
fn infer_from_guard(
    image: &Image,
    graph: &FunctionGraph,
    variant: Variant,
    toc: Option<u64>,
    instructions: &[InstructionRecord],
) -> Option<Dispatch> {
    let guard = parse_guard(variant, instructions)?;
    // Resolve an optional 1-instruction unconditional jump bridge (`b dispatch`)
    // between the guard branch and the dispatch block.
    let resolve_dispatch = |start: u64| -> Option<&crate::analysis::Block> {
        let block = graph.blocks.iter().find(|block| block.start == start)?;
        if block.instructions.len() == 1
            && block.instructions[0].flow == "jump"
            && block.successors.len() == 1
        {
            graph
                .blocks
                .iter()
                .find(|next| next.start == block.successors[0])
        } else {
            Some(block)
        }
    };
    let dispatch = resolve_dispatch(guard.dispatch_start)?;
    let dispatch_start = dispatch.start;
    let [setup @ .., jump_record] = dispatch.instructions.as_slice() else {
        return None;
    };
    if setup.is_empty() || setup.len() > MAX_SETUP {
        return None;
    }
    let (jword, jinsn) = decode(jump_record, variant)?;
    if jinsn.mnemonic != "bctr" || jword != 0x4e80_0420 {
        return None;
    }

    let mut regs = [RegVal::Unknown; 32];
    regs[usize::from(guard.selector)] = RegVal::Selector;

    // Look backwards before `cmplwi` for an alias of `guard.selector`
    // (`clrlwi rCmp, rOrig, mb`, `clrldi rCmp, rOrig, mb`, or `mr rCmp, rOrig`)
    // where `rOrig` stays unmodified up to `cmplwi`.
    let before = &instructions[..instructions.len() - 1];
    let mut clobbered = [false; 32];
    for record in before[..guard.compare_index].iter().rev() {
        let (word, insn) = decode(record, variant)?;
        let op = word >> 26;
        let rt = ((word >> 21) & 31) as usize;
        let ra = ((word >> 16) & 31) as usize;
        let rb = ((word >> 11) & 31) as usize;
        if op == 21 && ra == usize::from(guard.selector) {
            let sh = ((word >> 11) & 31) as u8;
            let mb = ((word >> 6) & 31) as u8;
            let me = ((word >> 1) & 31) as u8;
            if sh == 0 && me == 31 && !clobbered[rt] {
                let width = 32u8.saturating_sub(mb);
                if width > 0 {
                    regs[rt] = if width == 32 {
                        RegVal::Selector
                    } else {
                        RegVal::SelectorMasked(width)
                    };
                }
            }
            break;
        }
        if op == 30 && ra == usize::from(guard.selector) {
            let sh = (((word >> 11) & 31) | (((word >> 1) & 1) << 5)) as u8;
            let xo3 = (word >> 2) & 7;
            if sh == 0 && xo3 == 0 && !clobbered[rt] {
                let mb = (((word >> 6) & 31) | (((word >> 5) & 1) << 5)) as u8;
                let width = 64u8.saturating_sub(mb);
                if width > 0 {
                    regs[rt] = if width >= 32 {
                        RegVal::Selector
                    } else {
                        RegVal::SelectorMasked(width)
                    };
                }
            }
            break;
        }
        if op == 31 && ((word >> 1) & 0x3ff) == 444 && rt == rb && ra == usize::from(guard.selector)
        {
            if !clobbered[rt] {
                regs[rt] = RegVal::Selector;
            }
            break;
        }
        // Track writes so we don't alias a register that was overwritten
        // between its definition and `cmplwi`.
        match op {
            14 | 15 | 32..=35 | 40..=43 | 58 => clobbered[rt] = true,
            21 | 24..=30 => clobbered[ra] = true,
            31 => {
                if let Some(Op::R(dst)) = insn.operands().first() {
                    clobbered[usize::from(*dst)] = true;
                }
            }
            _ => {}
        }
        if clobbered[usize::from(guard.selector)] {
            break;
        }
    }

    // Step through instructions between `cmplwi` and the guard branch so
    // selector copies (`mr r10, r4`) and hoisted setup propagate into dispatch.
    let mut ctr = RegVal::Unknown;
    for record in &before[guard.compare_index + 1..] {
        step_reg_state(image, variant, toc, record, &mut regs, &mut ctr)?;
    }
    for record in setup {
        step_reg_state(image, variant, toc, record, &mut regs, &mut ctr)?;
    }

    let RegVal::Target { table } = ctr else {
        return None;
    };
    let dispatch_end = jump_record
        .address
        .checked_add(u64::from(jump_record.size))?;
    let valid_destination = |target: u64| {
        target.is_multiple_of(4)
            && target < variant.address_space_end()
            && image.is_executable_address(target)
            && target != guard.branch_address
            && target != guard.compare_address
            && !(dispatch_start..dispatch_end).contains(&target)
    };
    let table_bytes_len = (guard.count as usize).checked_mul(4)?;
    let (table_file_offset, bytes) = image.read_static_jump_table(table, table_bytes_len).ok()?;
    let mut entries = Vec::with_capacity(guard.count as usize);
    for index in 0..guard.count as usize {
        let slice = &bytes[index * 4..index * 4 + 4];
        let raw_word = variant.word(slice.try_into().ok()?);
        let signed_off = i64::from(raw_word as i32);
        let target_address = variant.wrap(table.wrapping_add_signed(signed_off));
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * 4) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: slice.iter().map(|b| format!("{b:02x}")).collect(),
            target_address,
        });
    }

    // Check if another block in the same function is a second matching guard
    // entering `dispatch_start` directly or through a 1-instruction `b` bridge.
    let alternate_guard_address = graph.blocks.iter().find_map(|other| {
        let alt = parse_guard(variant, &other.instructions)?;
        let alt_dispatch = resolve_dispatch(alt.dispatch_start)?.start;
        (alt.branch_address != guard.branch_address
            && alt_dispatch == dispatch_start
            && alt.selector == guard.selector
            && alt.count <= guard.count)
            .then_some(alt.branch_address)
    });

    Some(Dispatch {
        jump_address: jump_record.address,
        protected_start: dispatch_start,
        compare_address: guard.branch_address,
        evidence: JumpTableEvidence {
            encoding: "power_table_relative_i32".to_owned(),
            selector: format!("r{}", guard.selector),
            guard_address: guard.branch_address,
            alternate_guard_address,
            reentry_guards: Vec::new(),
            default_address: guard.default_address,
            table_address: table,
            table_file_offset,
            target_base: None,
            index_remap: None,
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}
