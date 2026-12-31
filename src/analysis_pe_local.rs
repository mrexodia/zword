//! Local control flow is independent of knowing the names or addresses of
//! callees. A switch escalated to the full pipeline needs a positive proof
//! before projecting a partial interprocedural graph to a complete fast CFG.

use super::{
    BTreeSet, Decoder, DecoderOptions, FastCfgScratch, FastFlow, FunctionGraph,
    INDIRECT_CALL_WARNINGS_OMITTED, Image, Mnemonic, pe_tail,
};
use crate::jump_table::JumpTableEvidence;
use std::ops::Range;

// A remapped table can repeat physical rows in selector order. Account for
// each referenced row once, never the hull (which could cover unseen code).
fn table_data(table: &JumpTableEvidence, data: &mut Vec<Range<u64>>) -> Option<()> {
    if table.entries.is_empty() {
        return None;
    }
    for row in &table.entries {
        if row.bytes.len() != 8 || !row.entry_address.is_multiple_of(4) {
            return None;
        }
        data.push(row.entry_address..row.entry_address.checked_add(4)?);
    }
    if let Some(map) = &table.index_remap {
        let n = map.bytes.len();
        if n == 0 || !n.is_multiple_of(2) {
            return None;
        }
        data.push(map.address..map.address.checked_add((n / 2) as u64)?);
    }
    Some(())
}

fn alignment(image: &Image, gap: Range<u64>) -> bool {
    if gap.is_empty() || gap.end - gap.start > 15 || !gap.end.is_multiple_of(4) {
        return false;
    }
    let Ok(bytes) = image.read_mapped_bytes(gap.start, (gap.end - gap.start) as usize) else {
        return false;
    };
    // MSVC also emits the short spelling of XCHG AX, AX.
    if bytes.bytes == [0x66, 0x90] {
        return true;
    }
    let mut decoder = Decoder::new(64, &bytes.bytes, DecoderOptions::NONE);
    while decoder.can_decode() {
        if decoder.decode().mnemonic() != Mnemonic::Nop {
            return false;
        }
    }
    true
}

/// Merge ordered code and evidenced data into the verified runtime-function
/// ranges. No instruction or row may straddle a part. Unowned gaps between
/// parts do not get decoded, and alignment is not a substitute for a missing
/// fragment. For external tables there is nothing to subtract from the body.
fn covers(image: &Image, graph: &FunctionGraph, mut data: Vec<Range<u64>>) -> bool {
    data.sort_unstable_by_key(|r| (r.start, r.end));
    data.dedup();
    let mut tables = data.into_iter().peekable();
    let mut code = graph.blocks.iter().flat_map(|b| &b.instructions).peekable();
    let mut valid = true;
    let verified = image.visit_pe_x64_unwind(graph.entry, |part, _, _| {
        if !valid {
            return;
        }
        while tables.peek().is_some_and(|r| r.end <= part.start) {
            tables.next();
        }
        let mut next = part.start;
        while next < part.end {
            let ip = code.peek().map_or(u64::MAX, |r| r.address);
            let row = tables.peek().map_or(u64::MAX, |r| r.start);
            let start = ip.min(row);
            if start < next || start > part.end || (start > next && !alignment(image, next..start))
            {
                valid = false;
                return;
            }
            if start == part.end {
                // A table-only child can start immediately after padding in
                // its parent; never accept an entire missing part as fill.
                valid = next > part.start && row == start;
                return;
            }
            let end = if ip < row {
                code.next()
                    .and_then(|r| r.address.checked_add(u64::from(r.size)))
            } else {
                tables.next().map(|r| r.end)
            };
            let Some(end) = end.filter(|&e| e > start && e <= part.end) else {
                valid = false;
                return;
            };
            next = end;
        }
        if tables.peek().is_some_and(|r| r.start < part.end) {
            valid = false;
        }
    });
    verified && valid && code.next().is_none()
}

/// `Some` certifies local closure. The boolean records whether a non-table
/// indirect exit was separately proved. Do not clear full-graph warnings.
pub(super) fn switch_closure(
    image: &Image,
    graph: &FunctionGraph,
    known_starts: Option<&BTreeSet<u64>>,
) -> Option<bool> {
    if image.info.format != "pe"
        || image.info.architecture != "x86_64"
        || !graph.warnings.iter().all(|w| {
            w.starts_with("unresolved indirect call at ")
                || w.starts_with("unresolved indirect branch at ")
                || w.starts_with(super::HANDLER_PROVENANCE_PREFIX)
                || w.starts_with(super::TAIL_JUMP_WARNING_PREFIX)
                || w == INDIRECT_CALL_WARNINGS_OMITTED
        })
    {
        return None;
    }
    let mut data = Vec::new();
    let mut tail = false;
    for block in &graph.blocks {
        if block.start != graph.entry && known_starts.is_some_and(|s| s.contains(&block.start)) {
            return None;
        }
        for r in &block.instructions {
            match r.flow.as_str() {
                "indirect_branch" => {
                    if let Some(table) = &r.jump_table {
                        table_data(table, &mut data)?;
                        if r.successors.is_empty() {
                            return None;
                        }
                    } else {
                        tail = true;
                    }
                }
                "call" | "indirect_call" | "next" => {
                    let next = r.address.checked_add(u64::from(r.size))?;
                    if r.successors.as_slice() != [next] {
                        return None;
                    }
                }
                "branch" | "conditional_branch" if !r.successors.is_empty() => {}
                "return" => {}
                _ => return None,
            }
        }
        if !block.successors.iter().all(|dest| {
            graph.blocks.binary_search_by_key(dest, |b| b.start).is_ok()
                || (block
                    .instructions
                    .last()
                    .is_some_and(|r| r.flow == "branch")
                    && known_starts.is_some_and(|s| s.contains(dest))
                    && image
                        .pe_x64_unwind_owner_extent_under(*dest, super::PeUnwindRule::ANY_SIZE)
                        .is_some())
        }) {
            return None;
        }
    }
    if data.is_empty()
        || !covers(image, graph, data)
        || (tail && !pe_tail::remaining_exits(image, graph))
    {
        return None;
    }
    Some(tail)
}

/// INT3 after a call is not a noreturn proof. The debugger may resume at
/// the following byte. Only model that edge if the next instruction was
/// independently reached as a block start in this same verified owner.
/// Never use a breakpoint to start decoding padding or another function.
pub(super) fn resume_breakpoints(image: &Image, entry: u64, scratch: &mut FastCfgScratch) -> bool {
    let mut extent = None;
    if !image.visit_pe_x64_unwind(entry, |range, _, _| extent = Some(range)) {
        return false;
    }
    // Chained owners already passed Chains::covered in the fast walker.
    if image.pe_chains().ranges(entry).is_none()
        && !extent.is_some_and(|range| {
            let mut cursor = range.start;
            for a in &scratch.sorted_addrs {
                if *a != cursor {
                    return false;
                }
                cursor += u64::from(scratch.nodes[a].0.size);
            }
            cursor == range.end
        })
    {
        return false;
    }
    let mut previous = None;
    for address in &scratch.sorted_addrs {
        let insn = &scratch.nodes[address].0;
        if insn.flow == FastFlow::Trap {
            let Some(next) = address.checked_add(1) else {
                return false;
            };
            if previous != Some(*address)
                || scratch.leaders.contains(address)
                || !scratch.leaders.contains(&next)
                || !scratch.nodes.contains_key(&next)
                || !image
                    .read_mapped_bytes(*address, 1)
                    .is_ok_and(|b| b.bytes == [0xcc])
            {
                return false;
            }
        }
        previous = (insn.flow == FastFlow::Call).then_some(insn.address + u64::from(insn.size));
    }
    for (&addr, (insn, succs)) in &mut scratch.nodes {
        if insn.flow == FastFlow::Trap {
            succs.push(addr + 1);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{
        AnalysisStatus, Limits, analyze_cfg_fast, analyze_function_no_text,
        pe_noreturn_closure_tests::image_of,
    };
    const START: u64 = 0x1_4000_1000;
    const LIMITS: Limits = Limits {
        max_instructions: 64,
        max_blocks: 32,
    };

    fn open(text: &[u8], split: usize) -> anyhow::Result<Image> {
        let middle = 0x1000 + split as u32;
        let mut bytes = image_of(
            text,
            &[(0x1000, middle), (middle, 0x1000 + text.len() as u32)],
            None,
            "KERNEL32.dll",
            "GetLastError",
        );
        bytes[0x434..0x438].copy_from_slice(&0x2080u32.to_le_bytes());
        bytes[0x480] = 0x21;
        bytes.copy_within(0x420..0x42c, 0x484);
        Image::open_bytes("chained.exe".as_ref(), bytes.into())
    }

    #[test]
    fn embedded_switch_data_closes_only_verified_ranges() -> anyhow::Result<()> {
        let mut text = vec![
            0x89, 0xc8, 0x83, 0xf8, 2, 0x77, 0x17, // eax = ecx; cmp eax,2; ja default
            0x48, 0x8d, 0x15, 0xf2, 0xef, 0xff, 0xff, // image base
            0x8b, 0x8c, 0x82, 0x20, 0x10, 0, 0, // load case RVA
            0x48, 0x03, 0xca, 0xff, 0xe1, // add rcx,rdx; jmp rcx
            0xff, 0xd0, 0xc3, 0xc3, 0xc3, 0x90, // call rax, returns, NOP
        ];
        for rva in [0x101au32, 0x101d, 0x101e] {
            text.extend(rva.to_le_bytes());
        }
        let image = open(&text, 32)?;
        let full = analyze_function_no_text(&image, START, LIMITS, None)?;
        assert_eq!(full.status, AnalysisStatus::Partial);
        let cfg = analyze_cfg_fast(&image, START, LIMITS, None, None, None)?;
        assert_eq!(cfg.resolved_jump_tables, 1, "{:?}", full.warnings);
        assert_eq!(cfg.status, AnalysisStatus::Complete, "{:?}", full.warnings);
        assert_eq!(cfg.instruction_count, 11);
        assert!(
            cfg.blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|i| i.address < START + 31)
        );
        let starts = BTreeSet::from([START + 29]);
        let cut = analyze_cfg_fast(&image, START, LIMITS, None, None, Some(&starts))?;
        assert_eq!(cut.status, AnalysisStatus::Partial);
        let budget = Limits {
            max_instructions: 8,
            ..LIMITS
        };
        assert_eq!(
            analyze_cfg_fast(&image, START, budget, None, None, None)?.status,
            AnalysisStatus::Partial
        );
        for bad in [0xcc, 0xc3, 0x50] {
            text[31] = bad;
            let image = open(&text, 32)?;
            assert_eq!(
                analyze_cfg_fast(&image, START, LIMITS, None, None, None)?.status,
                AnalysisStatus::Partial
            );
        }
        Ok(())
    }

    #[test]
    fn constant_bridge_to_switch_with_cases_in_chained_child() -> anyhow::Result<()> {
        let mut text = vec![
            0x90, 0x90, 0x33, 0xed, // xor ebp,ebp
            0x41, 0xf6, 0x00, 0x0f, 0x75, 4, 0x8b, 0xc5, 0xeb, 0x10, // eax = ebp; jmp setup
            0x8b, 0x84, 0xce, 0xa0, 0x12, 0, 0, 0x83, 0xf8, 15, 0x0f, 0x87, 0x15, 0, 0, 0, 0x48,
            0x8d, 0x15, 0xdb, 0xef, 0xff, 0xff, 0x48, 0x98, // cdqe
            0x8b, 0x8c, 0x82, 0x38, 0x10, 0, 0, 0x48, 3, 0xca, 0xff, 0xe1, 0xc3, 0xc3, 0xc3, 0xc3,
            0xc3,
        ];
        for i in 0..16_u32 {
            text.extend((0x1034 + i % 4).to_le_bytes());
        }
        let image = open(&text, 0x34)?;
        let cfg = analyze_cfg_fast(&image, START, LIMITS, None, None, None)?;
        assert_eq!(cfg.resolved_jump_tables, 1);
        assert!(cfg.blocks.iter().any(|b| b.successors.len() == 4));
        assert_eq!(cfg.status, AnalysisStatus::Complete);
        let separate = image_of(
            &text,
            &[(0x1000, 0x1034), (0x1034, 0x1078)],
            None,
            "KERNEL32.dll",
            "GetLastError",
        );
        let image = Image::open_bytes("two.exe".as_ref(), separate.into())?;
        assert_eq!(
            analyze_cfg_fast(&image, START, LIMITS, None, None, None)?.resolved_jump_tables,
            0
        );
        Ok(())
    }

    #[test]
    fn post_call_breakpoints_need_an_independent_resume_path() -> anyhow::Result<()> {
        let mut text = [0x75, 6, 0xe8, 0x39, 0, 0, 0, 0xcc, 0xc3];
        let image = open(&text, 8)?;
        let cfg = analyze_cfg_fast(&image, START, LIMITS, None, None, None)?;
        assert_eq!(cfg.status, AnalysisStatus::Complete);
        let stop = cfg.blocks.iter().find(|b| b.start == START + 2).unwrap();
        assert_eq!(stop.instructions.last().unwrap().flow, FastFlow::Trap);
        assert_eq!(stop.successors.as_slice(), [START + 8]);
        text[..2].fill(0x90); // The next byte is no longer independently reached.
        let image = open(&text, 8)?;
        let cut = analyze_cfg_fast(&image, START, LIMITS, None, None, None)?;
        assert_eq!(cut.status, AnalysisStatus::Partial);
        assert!(!cut.blocks.iter().any(|b| b.start == START + 8));
        Ok(())
    }
}
