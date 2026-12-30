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
use std::collections::{BTreeMap, HashMap};

use crate::ir::decode_hex_into;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence, ReentryGuardEvidence};
use crate::power::{Insn, Op, Variant, decode::decode as decode_words};

const MAX_ENTRIES: u64 = 512;
const MAX_SETUP: usize = 12;
const MAX_ALIAS_ROUNDS: usize = 16;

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

/// Alias relation `reg == origin & low_bits(width)` where `width >= 32`
/// indicates an exact low-32-bit copy (`mr`, `ori r,s,0`, `clrldi r,s,32`,
/// `extsw`) and `0 < width < 32` indicates a low-bit mask (`clrlwi`/`clrldi`).
type AliasMap = [Option<(u8, u8)>; 32];

fn step_alias_record(variant: Variant, record: &InstructionRecord, aliases: &mut AliasMap) {
    let Some((word, insn)) = decode(record, variant) else {
        *aliases = [None; 32];
        return;
    };
    let op = word >> 26;
    let rt = ((word >> 21) & 31) as usize;
    let ra = ((word >> 16) & 31) as usize;
    let rb = ((word >> 11) & 31) as usize;

    let invalidate = |aliases: &mut AliasMap, written: usize| {
        aliases[written] = None;
        for slot in aliases.iter_mut() {
            if let Some((orig, _)) = *slot
                && usize::from(orig) == written
            {
                *slot = None;
            }
        }
    };

    // Calls clobber volatile GPRs (r0, r3..=r12).
    if record.flow == "call" || record.flow == "indirect_call" {
        invalidate(aliases, 0);
        for reg in 3..=12 {
            invalidate(aliases, reg);
        }
        return;
    }

    match op {
        // `ori ra, rs, 0` (`mr`-equivalent)
        24 if (word & 0xffff) == 0 => {
            if ra != rt {
                let src = aliases[rt].unwrap_or((rt as u8, 64));
                invalidate(aliases, ra);
                if usize::from(src.0) != ra {
                    aliases[ra] = Some(src);
                }
            }
        }
        // `rlwinm ra, rs, 0, mb, 31` (`clrlwi ra, rs, mb`)
        21 => {
            let sh = ((word >> 11) & 31) as u8;
            let mb = ((word >> 6) & 31) as u8;
            let me = ((word >> 1) & 31) as u8;
            if sh == 0 && me == 31 {
                let width = 32u8.saturating_sub(mb);
                let src = if width > 0 {
                    match aliases[rt] {
                        Some((orig, w)) if usize::from(orig) != ra => Some((orig, w.min(width))),
                        _ if ra != rt => Some((rt as u8, width)),
                        _ => None,
                    }
                } else {
                    None
                };
                invalidate(aliases, ra);
                aliases[ra] = src;
            } else {
                invalidate(aliases, ra);
            }
        }
        // `rldicl ra, rs, 0, mb` (`clrldi ra, rs, mb`)
        30 => {
            let sh = (((word >> 11) & 31) | (((word >> 1) & 1) << 5)) as u8;
            let xo3 = (word >> 2) & 7;
            if sh == 0 && xo3 == 0 {
                let mb = (((word >> 6) & 31) | (((word >> 5) & 1) << 5)) as u8;
                let width = 64u8.saturating_sub(mb);
                let src = if width > 0 {
                    match aliases[rt] {
                        Some((orig, w)) if usize::from(orig) != ra => Some((orig, w.min(width))),
                        _ if ra != rt => Some((rt as u8, width)),
                        _ => None,
                    }
                } else {
                    None
                };
                invalidate(aliases, ra);
                aliases[ra] = src;
            } else {
                invalidate(aliases, ra);
            }
        }
        31 => {
            let xo = (word >> 1) & 0x3ff;
            // `mr ra, rs` (`or ra, rs, rs`) or `extsw ra, rs`
            if (xo == 444 && rt == rb) || xo == 986 {
                let width = if xo == 986 { 32 } else { 64 };
                if ra != rt {
                    let src = match aliases[rt] {
                        Some((orig, w)) if usize::from(orig) != ra => Some((orig, w.min(width))),
                        _ => Some((rt as u8, width)),
                    };
                    invalidate(aliases, ra);
                    aliases[ra] = src;
                }
            } else if let Some(Op::R(dst)) = insn.operands().first() {
                invalidate(aliases, usize::from(*dst));
            }
        }
        // GPR-writing immediates / loads (stores do not write GPRs; update forms write ra too).
        7 | 8 | 12..=15 | 32 | 34 | 40 | 42 | 58 => invalidate(aliases, rt),
        33 | 35 | 41 | 43 => {
            invalidate(aliases, rt);
            if ra != 0 {
                invalidate(aliases, ra);
            }
        }
        24..=29 => invalidate(aliases, ra),
        37 | 39 | 45 | 47 | 53 | 55 => {
            if ra != 0 {
                invalidate(aliases, ra);
            }
        }
        _ => {}
    }
}

/// Forward CFG fixed-point computing dominating register aliases at each block
/// entry. Soundly intersects across predecessors at join points.
fn compute_block_entry_aliases(graph: &FunctionGraph, variant: Variant) -> HashMap<u64, AliasMap> {
    let mut entry_states: HashMap<u64, AliasMap> = HashMap::with_capacity(graph.blocks.len());
    entry_states.insert(graph.entry, [None; 32]);
    let block_index: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.start, i))
        .collect();
    let mut visits = vec![0usize; graph.blocks.len()];
    let mut worklist = vec![graph.entry];
    while let Some(start) = worklist.pop() {
        let Some(&bi) = block_index.get(&start) else {
            continue;
        };
        if visits[bi] >= MAX_ALIAS_ROUNDS {
            continue;
        }
        visits[bi] += 1;
        let mut state = entry_states.get(&start).copied().unwrap_or([None; 32]);
        let block = &graph.blocks[bi];
        for record in &block.instructions {
            step_alias_record(variant, record, &mut state);
        }
        for &succ in &block.successors {
            if !block_index.contains_key(&succ) {
                continue;
            }
            match entry_states.get_mut(&succ) {
                None => {
                    entry_states.insert(succ, state);
                    worklist.push(succ);
                }
                Some(existing) => {
                    let mut changed = false;
                    for i in 0..32 {
                        if existing[i] != state[i] && existing[i].is_some() {
                            existing[i] = None;
                            changed = true;
                        }
                    }
                    if changed {
                        worklist.push(succ);
                    }
                }
            }
        }
    }
    entry_states
}

struct GuardCandidate {
    guard: GuardInfo,
    chain: Vec<u64>,
    jump_address: u64,
    table: u64,
    table_file_offset: u64,
    entries: Vec<JumpTableEntry>,
}

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    let Some(variant) = Variant::for_architecture(&image.info.architecture) else {
        return Vec::new();
    };
    if image.info.format != "elf" {
        return Vec::new();
    }
    let has_bctr = graph.blocks.iter().any(|block| {
        block
            .instructions
            .last()
            .is_some_and(|record| record.flow == "indirect_branch")
    });
    if !has_bctr {
        return Vec::new();
    }
    let toc = image.power_toc();
    let entry_aliases = compute_block_entry_aliases(graph, variant);

    let mut by_jump: BTreeMap<u64, Vec<GuardCandidate>> = BTreeMap::new();
    for block in &graph.blocks {
        let init_aliases = entry_aliases
            .get(&block.start)
            .copied()
            .unwrap_or([None; 32]);
        if let Some(cand) = infer_candidate(
            image,
            graph,
            variant,
            toc,
            &block.instructions,
            init_aliases,
        ) {
            by_jump.entry(cand.jump_address).or_default().push(cand);
        }
    }

    let mut incoming: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    for block in &graph.blocks {
        let Some(last) = block.instructions.last() else {
            continue;
        };
        for &succ in &block.successors {
            incoming
                .entry(succ)
                .or_default()
                .push((block.start, last.address));
        }
    }

    let mut out = Vec::new();
    for (jump_address, cands) in by_jump {
        let Some(first) = cands.first() else {
            continue;
        };
        if cands.len() == 1 {
            let protected_start = *first.chain.first().unwrap_or(&jump_address);
            let mut reentry_guards = Vec::new();
            if first.guard.dispatch_start != protected_start
                && let Some(bridge) = graph
                    .blocks
                    .iter()
                    .find(|b| b.start == first.guard.dispatch_start)
                && bridge.instructions.len() == 1
                && bridge.instructions[0].flow == "branch"
                && bridge.successors.as_slice() == [protected_start]
                && incoming.get(&bridge.start).is_some_and(|preds| {
                    preds
                        .iter()
                        .all(|&(_, ea)| ea == first.guard.branch_address)
                })
            {
                reentry_guards.push(ReentryGuardEvidence {
                    compare_address: first.guard.compare_address,
                    guard_address: first.guard.branch_address,
                    bridge_start: bridge.instructions[0].address,
                    reentry_address: protected_start,
                });
            }
            out.push(Dispatch {
                jump_address,
                protected_start,
                compare_address: first.guard.branch_address,
                evidence: JumpTableEvidence {
                    encoding: "power_table_relative_i32".to_owned(),
                    selector: format!("r{}", first.guard.selector),
                    guard_address: first.guard.branch_address,
                    alternate_guard_address: None,
                    reentry_guards,
                    default_address: first.guard.default_address,
                    table_address: first.table,
                    table_file_offset: first.table_file_offset,
                    target_base: None,
                    index_remap: None,
                    selector_proof: None,
                    entries: first.entries.clone(),
                    assumptions: Vec::new(),
                },
            });
            continue;
        }

        let matching: Vec<&GuardCandidate> = cands
            .iter()
            .filter(|c| c.table == first.table && c.entries.len() == first.entries.len())
            .collect();
        let Some(&merge_start) = first
            .chain
            .iter()
            .find(|&&blk| matching.iter().all(|c| c.chain.contains(&blk)))
        else {
            continue;
        };

        let mut reentry_guards = Vec::new();
        let mut alternate_guard_address = None;
        let preds = incoming.get(&merge_start).map(Vec::as_slice).unwrap_or(&[]);
        let mut all_verified = !preds.is_empty();
        for &(pred_start, pred_last_ea) in preds {
            let mut proved_by = None;
            for cand in &matching {
                if pred_last_ea == cand.guard.branch_address {
                    proved_by = Some(*cand);
                    break;
                }
                let in_prefix = cand
                    .chain
                    .iter()
                    .take_while(|&&b| b != merge_start)
                    .any(|&b| b == pred_start)
                    || pred_start == cand.guard.dispatch_start;
                if in_prefix {
                    let mut cur = pred_start;
                    let mut ok = false;
                    for _ in 0..4 {
                        let Some(ps) = incoming.get(&cur) else {
                            break;
                        };
                        if ps.len() == 1 && ps[0].1 == cand.guard.branch_address {
                            ok = true;
                            break;
                        }
                        if ps.len() == 1
                            && (cand.chain.contains(&ps[0].0)
                                || ps[0].0 == cand.guard.dispatch_start)
                        {
                            cur = ps[0].0;
                        } else {
                            break;
                        }
                    }
                    if ok {
                        proved_by = Some(*cand);
                        break;
                    }
                }
            }
            if let Some(cand) = proved_by {
                if pred_last_ea != first.guard.branch_address {
                    if alternate_guard_address.is_none()
                        && cand.guard.branch_address != first.guard.branch_address
                        && pred_last_ea == cand.guard.branch_address
                    {
                        alternate_guard_address = Some(cand.guard.branch_address);
                    } else {
                        reentry_guards.push(ReentryGuardEvidence {
                            compare_address: cand.guard.compare_address,
                            guard_address: cand.guard.branch_address,
                            bridge_start: pred_last_ea,
                            reentry_address: merge_start,
                        });
                    }
                }
            } else {
                all_verified = false;
                break;
            }
        }
        if !all_verified {
            continue;
        }
        out.push(Dispatch {
            jump_address,
            protected_start: merge_start,
            compare_address: first.guard.branch_address,
            evidence: JumpTableEvidence {
                encoding: "power_table_relative_i32".to_owned(),
                selector: format!("r{}", first.guard.selector),
                guard_address: first.guard.branch_address,
                alternate_guard_address,
                reentry_guards,
                default_address: first.guard.default_address,
                table_address: first.table,
                table_file_offset: first.table_file_offset,
                target_base: None,
                index_remap: None,
                selector_proof: None,
                entries: first.entries.clone(),
                assumptions: Vec::new(),
            },
        });
    }
    out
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
        // and GCC/Havok emits `sldi rIdx, rSel, 2` (`rldicr`, xo=1, sh=2).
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
        // `lmw`: loads `rT..=r31`.
        46 => {
            for r in &mut regs[rt..] {
                *r = RegVal::Unknown;
            }
        }
        // `bl`: calls clobber volatile GPRs `r0, r3..=r12` and `ctr`.
        18 if (word & 1) != 0 => {
            regs[0] = RegVal::Unknown;
            for r in &mut regs[3..=12] {
                *r = RegVal::Unknown;
            }
            *ctr = RegVal::Unknown;
        }
        // Conservative default: any unhandled non-store, non-branch opcode that
        // writes a GPR clears its destination register so we never assume stale state.
        op if !matches!(op, 16 | 17 | 18 | 19 | 36..=39 | 44 | 45 | 47 | 52..=55 | 62) => {
            if let Some(Op::R(dst)) = insn.operands().first() {
                regs[usize::from(*dst)] = RegVal::Unknown;
            }
        }
        _ => {}
    }
    Some(())
}

/// Follow a linear chain of setup blocks from `start` (skipping an optional
/// 1-instruction unconditional `branch` bridge and stepping across block splits
/// caused by another guard merging mid-setup, up to `MAX_SETUP` instructions)
/// until reaching a block ending in `bctr`.
fn collect_dispatch_chain<'a>(
    graph: &'a FunctionGraph,
    variant: Variant,
    start: u64,
) -> Option<(Vec<u64>, Vec<&'a InstructionRecord>, &'a InstructionRecord)> {
    let find_block = |addr: u64| graph.blocks.iter().find(|block| block.start == addr);
    let mut cur = find_block(start)?;
    // Skip an optional 1-instruction unconditional `b dispatch` bridge.
    if cur.instructions.len() == 1
        && cur.instructions[0].flow == "branch"
        && cur.successors.len() == 1
    {
        cur = find_block(cur.successors[0])?;
    }

    let mut chain = Vec::with_capacity(3);
    let mut setup: Vec<&'a InstructionRecord> = Vec::with_capacity(MAX_SETUP);
    for _ in 0..4 {
        if chain.contains(&cur.start) {
            return None;
        }
        chain.push(cur.start);
        let [body @ .., last] = cur.instructions.as_slice() else {
            return None;
        };
        if last.flow == "indirect_branch" {
            let (jword, jinsn) = decode(last, variant)?;
            if jinsn.mnemonic != "bctr" || jword != 0x4e80_0420 {
                return None;
            }
            setup.extend(body.iter());
            if setup.is_empty() || setup.len() > MAX_SETUP {
                return None;
            }
            return Some((chain, setup, last));
        }
        // Only follow straight-line fallthrough or unconditional `b` into the
        // next setup block (e.g. two guards converging at `lwzx r0, r9, r11`).
        if !matches!(last.flow.as_str(), "next" | "branch") || cur.successors.len() != 1 {
            return None;
        }
        setup.extend(body.iter());
        if last.flow == "next" {
            setup.push(last);
        }
        if setup.len() > MAX_SETUP {
            return None;
        }
        cur = find_block(cur.successors[0])?;
    }
    None
}

/// Inspect a guard block ending in a conditional branch after an unsigned
/// immediate compare (`cmplwi` / `cmpldi`) on `crF`.
fn infer_candidate(
    image: &Image,
    graph: &FunctionGraph,
    variant: Variant,
    toc: Option<u64>,
    instructions: &[InstructionRecord],
    mut aliases: AliasMap,
) -> Option<GuardCandidate> {
    let guard = parse_guard(variant, instructions)?;
    let (chain, setup, jump_record) = collect_dispatch_chain(graph, variant, guard.dispatch_start)?;

    let before = &instructions[..instructions.len() - 1];
    // Advance block-entry dominating aliases up to `cmplwi`.
    for record in &before[..guard.compare_index] {
        step_alias_record(variant, record, &mut aliases);
    }

    let mut regs = [RegVal::Unknown; 32];
    let sel = usize::from(guard.selector);
    regs[sel] = RegVal::Selector;

    // Seed aliases of `guard.selector` proven by dominating CFG dataflow:
    //   - Any `x` with `aliases[x] == (sel, w)` where `w >= 32` holds the exact
    //     low 32 bits of `sel` (`RegVal::Selector`).
    //   - If `aliases[sel] == (orig, w)`:
    //       * `w >= 32` -> `orig` and all `w2 >= 32` aliases of `orig` are `Selector`.
    //       * `0 < w < 32` -> `orig` is `SelectorMasked(w)` (`clrlwi`/`clrldi`).
    for (r, slot) in aliases.iter().enumerate() {
        if let Some((orig, w)) = *slot
            && usize::from(orig) == sel
            && w >= 32
        {
            regs[r] = RegVal::Selector;
        }
    }
    if let Some((orig, w)) = aliases[sel] {
        let orig_idx = usize::from(orig);
        if w >= 32 {
            regs[orig_idx] = RegVal::Selector;
            for (r, slot) in aliases.iter().enumerate() {
                if let Some((o2, w2)) = *slot
                    && usize::from(o2) == orig_idx
                    && w2 >= 32
                {
                    regs[r] = RegVal::Selector;
                }
            }
        } else if w > 0 {
            regs[orig_idx] = RegVal::SelectorMasked(w);
        }
    }

    // Step through instructions between `cmplwi` and the guard branch so
    // selector copies (`mr r10, r4`) and hoisted setup propagate into dispatch.
    let mut ctr = RegVal::Unknown;
    for record in &before[guard.compare_index + 1..] {
        step_reg_state(image, variant, toc, record, &mut regs, &mut ctr)?;
    }
    for record in &setup {
        step_reg_state(image, variant, toc, record, &mut regs, &mut ctr)?;
    }

    let RegVal::Target { table } = ctr else {
        return None;
    };
    let dispatch_end = jump_record
        .address
        .checked_add(u64::from(jump_record.size))?;
    let dispatch_ranges: Vec<std::ops::Range<u64>> = chain
        .iter()
        .filter_map(|&start| {
            let blk = graph.blocks.iter().find(|b| b.start == start)?;
            let end = blk
                .instructions
                .last()
                .and_then(|r| r.address.checked_add(u64::from(r.size)))
                .unwrap_or(start);
            Some(start..end)
        })
        .collect();
    let valid_destination = |target: u64| {
        target.is_multiple_of(4)
            && target < variant.address_space_end()
            && image.is_executable_address(target)
            && target != guard.branch_address
            && target != guard.compare_address
            && target != dispatch_end
            && !dispatch_ranges.iter().any(|r| r.contains(&target))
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

    Some(GuardCandidate {
        guard,
        chain,
        jump_address: jump_record.address,
        table,
        table_file_offset,
        entries,
    })
}
