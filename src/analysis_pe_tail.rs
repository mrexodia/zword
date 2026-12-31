//! Local completion of a fast PE x64 CFG, not resolution of the callee.
//! A loader-bound jump leaves the image through an import. A virtual call
//! can leave through a slot of the receiver's vtable after frame teardown.
//! Neither licenses following arbitrary computed jumps or skipping code.

use super::{
    FastCfgScratch, FastFlow, FunctionGraph, Image, InstructionRecord, InstructionSet,
    PeUnwindRule, decode_x86, record_bytes, x86_slot_jump, x86_stack_offsets,
};
use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};
use std::collections::BTreeMap;

pub(super) fn all_exits(image: &Image, graph: &FunctionGraph, scratch: &FastCfgScratch) -> bool {
    prove_exits(image, graph, Some(scratch))
}

/// The caller checks exact owner coverage, including embedded tables, on
/// this refined graph. Require at least one exit beyond the switch itself.
pub(super) fn remaining_exits(image: &Image, graph: &FunctionGraph) -> bool {
    prove_exits(image, graph, None)
}

fn prove_exits(image: &Image, graph: &FunctionGraph, scratch: Option<&FastCfgScratch>) -> bool {
    if image.info.format != "pe"
        || image.info.architecture != "x86_64"
        || scratch.is_some_and(|s| graph.instruction_count != s.nodes.len())
    {
        return false;
    }
    // Stack facts on the refined graph must describe the very same paths
    // as the fast walk. In particular, known-start cuts can differ.
    let mut next = graph.entry;
    let mut contiguous = true;
    let mut needs_owner = false;
    let mut exits = 0;
    let mut proof = DispatchProof {
        graph,
        predecessors: None,
        remaining: graph.instruction_count.saturating_mul(4),
    };
    for (index, block) in graph.blocks.iter().enumerate() {
        for record in &block.instructions {
            if let Some(scratch) = scratch {
                let Some((fast, edges)) = scratch.nodes.get(&record.address) else {
                    return false;
                };
                if record.size != u32::from(fast.size)
                    || *edges != record.successors
                    || (fast.flow == FastFlow::IndirectBranch) != (record.flow == "indirect_branch")
                {
                    return false;
                }
                contiguous &= next == record.address;
                next = record.address + u64::from(record.size);
            }
            if record.flow != "indirect_branch" {
                continue;
            }
            if record.jump_table.is_some() {
                if scratch.is_some() || record.successors.is_empty() {
                    return false;
                }
                continue;
            }
            if !record.successors.is_empty() {
                return false;
            }
            exits += 1;
            if let Some(slot) = x86_slot_jump(record) {
                if !image
                    .pe_import_index()
                    .ok()
                    .flatten()
                    .is_some_and(|index| index.contains_key(&slot.slot_address))
                {
                    return false;
                }
            } else {
                needs_owner = true;
                if !proof.virtual_exit(index) {
                    return false;
                }
            }
        }
    }
    // The caller verifies exact range coverage for chained owners. For a
    // single row require its exact extent, not the next symbol estimate.
    if exits == 0
        || (scratch.is_some()
            && needs_owner
            && image.pe_chains().ranges(graph.entry).is_none()
            && (!contiguous
                || image.pe_x64_unwind_owner_extent_under(graph.entry, PeUnwindRule::ANY_SIZE)
                    != Some(graph.entry..next)))
    {
        return false;
    }
    let sp = x86_stack_offsets(
        graph,
        |call, target| call.address.checked_add(u64::from(call.size)) == Some(target),
        InstructionSet::X86,
    );
    graph
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|r| r.flow == "indirect_branch" && r.jump_table.is_none())
        .all(|r| sp.get(&r.address) == Some(&0))
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let mut buf = [0; 15];
    let bytes = record_bytes(record, &mut buf)?;
    let insn = decode_x86(64, bytes, record.address);
    (!insn.is_invalid() && insn.len() == bytes.len()).then_some(insn)
}

fn slot_base(insn: &Instruction) -> Option<Register> {
    let base = insn.memory_base();
    (base.is_gpr64()
        && base != Register::RSP
        && insn.memory_index() == Register::None
        && insn.segment_prefix() == Register::None
        && insn.memory_displacement64() <= i32::MAX as u64
        && insn.memory_displacement64().is_multiple_of(8))
    .then_some(base)
}

/// Backward obligation: prove that the target is [[RCX] + constant slot]
/// at the tail transfer. The receiver can be an adjusted subobject.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Trace {
    value: Register,
    loads: u8,
    receiver: Register,
    receiver_offset: u64,
    object_offset: u64,
    dismantled: bool,
}

struct DispatchProof<'a> {
    graph: &'a FunctionGraph,
    predecessors: Option<BTreeMap<u64, Vec<usize>>>,
    remaining: usize,
}

impl DispatchProof<'_> {
    fn virtual_exit(&mut self, index: usize) -> bool {
        let blocks = &self.graph.blocks;
        let Some((last, before)) = blocks[index].instructions.split_last() else {
            return false;
        };
        let Some(jump) = decode(last) else {
            return false;
        };
        if jump.code() != Code::Jmp_rm64 {
            return false;
        }
        let (value, loads) = match jump.op0_kind() {
            OpKind::Memory => match slot_base(&jump) {
                Some(table) => (table, 1),
                None => return false,
            },
            OpKind::Register => (jump.op0_register(), 2),
            _ => return false,
        };
        let mut state = Trace {
            value,
            loads,
            receiver: Register::RCX,
            receiver_offset: 0,
            object_offset: 0,
            dismantled: false,
        };
        let mut factory = InstructionInfoFactory::new();
        // Keep the common straight-line proof free of predecessor bookkeeping.
        let mut work = Vec::new();
        let mut seen = BTreeMap::new();
        let mut current = (index, before);
        let mut witnessed = false;
        loop {
            let (at, records) = current;
            let Some(left) = self.remaining.checked_sub(records.len()) else {
                return false;
            };
            self.remaining = left;
            match trace_block(records, state, &mut factory) {
                None => return false,
                Some(Path::Proven) => witnessed = true,
                Some(Path::Incoming(needed)) => {
                    let start = blocks[at].start;
                    // The initial invocation has no predecessor, even in a loop.
                    if start == self.graph.entry {
                        return false;
                    }
                    let incoming = self.predecessors.get_or_insert_with(|| {
                        let mut edges = BTreeMap::new();
                        for (i, block) in blocks.iter().enumerate() {
                            for &next in block.successors.iter() {
                                edges.entry(next).or_insert_with(Vec::new).push(i);
                            }
                        }
                        edges
                    });
                    let Some(preds) = incoming.get(&start) else {
                        return false;
                    };
                    for &pred in preds {
                        // Every incoming path must discharge its obligation. A
                        // loop may repeat an identical one, never change it.
                        if let Some(old) = seen.insert(pred, needed) {
                            if old != needed {
                                return false;
                            }
                        } else {
                            work.push(pred);
                        }
                    }
                }
            }
            let Some(pred) = work.pop() else {
                return witnessed;
            };
            state = seen[&pred];
            current = (pred, &blocks[pred].instructions);
        }
    }
}

enum Path {
    Proven,
    Incoming(Trace),
}

fn trace_block(
    records: &[InstructionRecord],
    state: Trace,
    factory: &mut InstructionInfoFactory,
) -> Option<Path> {
    let Trace {
        mut value,
        mut loads,
        mut receiver,
        mut receiver_offset,
        mut object_offset,
        mut dismantled,
    } = state;
    for record in records.iter().rev() {
        let insn = decode(record)?;
        if !matches!(
            insn.flow_control(),
            FlowControl::Next | FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) {
            return None;
        }
        if matches!(insn.code(), Code::Add_rm64_imm8 | Code::Add_rm64_imm32)
            && insn.op0_kind() == OpKind::Register
            && insn.op0_register() == Register::RSP
            && (insn.immediate(1) as i64) > 0
        {
            dismantled = true;
        }
        let writes = factory.info(&insn).used_registers().iter().any(|r| {
            let reg = r.register().full_register();
            (reg == value || reg == receiver)
                && !matches!(
                    r.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                )
        });
        if !writes {
            continue;
        }
        if insn.op0_kind() != OpKind::Register {
            return None;
        }
        let dst = insn.op0_register();
        if dst == receiver && dst != value && insn.code() == Code::Lea_r64_m {
            receiver = slot_base(&insn)?;
            receiver_offset += insn.memory_displacement64();
        } else if dst == receiver
            && dst != value
            && matches!(insn.code(), Code::Add_rm64_imm8 | Code::Add_rm64_imm32)
            && (insn.immediate(1) as i64) > 0
        {
            receiver_offset += insn.immediate(1);
        } else if !matches!(insn.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64) {
            return None;
        } else if insn.op1_kind() == OpKind::Register {
            if dst == value {
                value = insn.op1_register();
            }
            if dst == receiver {
                receiver = insn.op1_register();
            }
        } else {
            if dst != value || dst == receiver || loads == 0 {
                return None;
            }
            value = slot_base(&insn)?;
            loads -= 1;
            if loads == 0 {
                object_offset = insn.memory_displacement64();
            }
        }
        if loads == 0 && value == receiver {
            return (dismantled && receiver_offset == object_offset).then_some(Path::Proven);
        }
    }
    Some(Path::Incoming(Trace {
        value,
        loads,
        receiver,
        receiver_offset,
        object_offset,
        dismantled,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{
        AnalysisStatus, FastFunctionCfg, Limits, analyze_cfg_fast, analyze_function_no_text,
        pe_noreturn_closure_tests,
    };

    const ENTRY: u64 = 0x1_4000_1000;
    const SUB: &[u8] = &[0x48, 0x83, 0xec, 0x28];
    const ADD: &[u8] = &[0x48, 0x83, 0xc4, 0x28];
    const TABLE: &[u8] = &[0x48, 0x8b, 0x01]; // mov rax,[rcx]
    const SLOT: &[u8] = &[0xff, 0x60, 0x18]; // jmp [rax+24]

    fn recover(parts: &[&[u8]], owner: bool) -> anyhow::Result<FastFunctionCfg> {
        let text = parts.concat();
        let rows = [(0x1000, 0x1000 + text.len() as u32)];
        let bytes = pe_noreturn_closure_tests::image_of(
            &text,
            if owner { &rows } else { &[] },
            None,
            "KERNEL32.dll",
            "GetLastError",
        );
        let image = Image::open_bytes("tail.exe".as_ref(), bytes.into())?;
        analyze_cfg_fast(
            &image,
            ENTRY,
            Limits {
                max_instructions: 128,
                max_blocks: 32,
            },
            None,
            None,
            None,
        )
    }

    #[test]
    fn import_exit_needs_a_bound_slot_and_caller_stack() -> anyhow::Result<()> {
        let mut jmp = [0xff, 0x25, 0, 0, 0, 0];
        let slot = pe_noreturn_closure_tests::IAT;
        jmp[2..].copy_from_slice(&(slot - 0x100e).to_le_bytes());
        let cfg = recover(&[SUB, ADD, &jmp], false)?;
        assert_eq!(cfg.status, AnalysisStatus::Complete);
        assert!(cfg.has_tail_jump_cut && cfg.has_indirect_branch);
        assert!(cfg.blocks[0].successors.is_empty());
        assert_eq!(
            recover(&[SUB, &[0x90; 4], &jmp], true)?.status,
            AnalysisStatus::Partial
        );
        jmp[2] += 8; // the terminator after the one imported address
        assert_eq!(
            recover(&[SUB, ADD, &jmp], true)?.status,
            AnalysisStatus::Partial
        );
        Ok(())
    }

    #[test]
    fn two_instruction_import_wrappers_require_a_bound_slot_and_neutral_stack() -> anyhow::Result<()>
    {
        let mut jmp = [0xff, 0x25, 0, 0, 0, 0];
        jmp[2..].copy_from_slice(&(pe_noreturn_closure_tests::IAT - 0x1008).to_le_bytes());
        let setup = &[0x31, 0xd2]; // xor edx,edx
        let cfg = recover(&[setup, &jmp], false)?;
        assert_eq!(cfg.status, AnalysisStatus::Complete);
        assert!(cfg.has_tail_jump_cut && cfg.blocks[0].successors.is_empty());
        assert_eq!(
            recover(&[&[0x41, 0x50], &jmp], false)?.status, // push r8
            AnalysisStatus::Partial
        );
        jmp[2] += 8;
        assert_eq!(
            recover(&[setup, &jmp], false)?.status,
            AnalysisStatus::Partial
        );
        assert_eq!(
            recover(&[TABLE, SLOT], true)?.status,
            AnalysisStatus::Partial
        );
        Ok(())
    }

    #[test]
    fn switch_exits_require_each_tail_to_restore_the_stack_and_prove_its_target()
    -> anyhow::Result<()> {
        // The switch runs with an active frame; only the exits must restore it.
        let mut text = SUB.to_vec();
        text.extend_from_slice(&[
            0x83, 0xe1, 3, // and ecx,3
            0x48, 0x8d, 0x15, 0x72, 0x10, 0, 0, // lea rdx,[rip -> 2080]
            0x48, 0x63, 0x0c, 0x8a, // movsxd rcx,[rdx+rcx*4]
            0x48, 0x01, 0xd1, 0xff, 0xe1, // add rcx,rdx; jmp rcx
        ]);
        let virtual_case = text.len();
        text.extend_from_slice(&[0x48, 0x8b, 0x4b, 0x18]); // mov rcx,[rbx+18h]
        text.extend_from_slice(TABLE);
        text.extend_from_slice(ADD);
        text.extend_from_slice(&[0xff, 0xa0, 8, 1, 0, 0]); // jmp [rax+108h]
        let import_case = text.len();
        text.extend_from_slice(ADD);
        text.extend_from_slice(&[0xff, 0x25]);
        let next = 0x1000 + text.len() as u32 + 4;
        text.extend_from_slice(&(pe_noreturn_closure_tests::IAT - next).to_le_bytes());
        let ret_case = text.len();
        text.extend_from_slice(ADD);
        text.push(0xc3);
        let last_case = text.len();
        text.extend_from_slice(ADD);
        text.push(0xc3);

        for (case, at, patch, expected) in [
            ("valid", 0, &[][..], true),
            ("unrestored import", import_case + 3, &[0x20], false),
            ("unbound import", import_case + 6, &[0], false),
            ("wrong receiver", virtual_case + 6, &[0x02], false),
            ("unknown peer", last_case + 4, &[0xff, 0xe2], false), // jmp rdx
        ] {
            let mut code = text.clone();
            code.resize(code.len().max(at + patch.len()), 0);
            code[at..at + patch.len()].copy_from_slice(patch);
            let mut bytes = pe_noreturn_closure_tests::image_of(
                &code,
                &[(0x1000, 0x1000 + code.len() as u32)],
                None,
                "KERNEL32.dll",
                "GetLastError",
            );
            for (row, offset) in bytes[0x480..].chunks_exact_mut(4).zip([
                virtual_case,
                import_case,
                ret_case,
                last_case,
            ]) {
                row.copy_from_slice(&(offset as i32 - 0x1080).to_le_bytes());
            }
            let image = Image::open_bytes("switch.exe".as_ref(), bytes.into())?;
            let graph = analyze_function_no_text(
                &image,
                ENTRY,
                Limits {
                    max_instructions: 128,
                    max_blocks: 32,
                },
                None,
            )?;
            assert_eq!(graph.status, AnalysisStatus::Partial, "{case}");
            assert!(
                graph
                    .blocks
                    .iter()
                    .flat_map(|b| &b.instructions)
                    .any(|r| r.jump_table.is_some()),
                "{case}"
            );
            assert_eq!(remaining_exits(&image, &graph), expected, "{case}");
        }
        Ok(())
    }

    #[test]
    fn virtual_exits_track_the_receiver_and_never_synthesize_a_callee() -> anyhow::Result<()> {
        for cfg in [
            recover(&[SUB, TABLE, ADD, SLOT], true)?,
            // mov rax,[rcx+8]; add rcx,8
            recover(
                &[SUB, &[0x48, 0x8b, 0x41, 8, 0x48, 0x83, 0xc1, 8], ADD, SLOT],
                true,
            )?,
            // mov rax,[rdx+8]; lea rcx,[rdx+8]
            recover(
                &[SUB, &[0x48, 0x8b, 0x42, 8, 0x48, 0x8d, 0x4a, 8], ADD, SLOT],
                true,
            )?,
            // mov r8,[rax]; mov rcx,rax; mov rdx,[r8+24]; add rsp,40; jmp rdx
            recover(
                &[
                    SUB,
                    &[0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x49, 0x8b, 0x50, 0x18],
                    ADD,
                    &[0xff, 0xe2],
                ],
                true,
            )?,
        ] {
            assert_eq!(cfg.status, AnalysisStatus::Complete);
            assert!(cfg.has_tail_jump_cut && cfg.has_indirect_branch);
            assert!(cfg.call_targets.is_empty() && cfg.blocks[0].successors.is_empty());
        }
        Ok(())
    }

    #[test]
    fn every_path_must_supply_a_matching_dispatch() -> anyhow::Result<()> {
        // jz alternate; mov rax,[rcx]; jmp join; alternate: ...; join: epilogue
        for (alternate, expected) in [
            (TABLE, AnalysisStatus::Complete),
            (&[0x48, 0x8b, 0x02], AnalysisStatus::Partial), // [rdx]
            (&[0xb0, 0x01, 0x90], AnalysisStatus::Partial), // clobber AL
            (&[0xff, 0xd2, 0x90], AnalysisStatus::Partial), // call rdx
        ] {
            let cfg = recover(
                &[SUB, &[0x74, 5], TABLE, &[0xeb, 3], alternate, ADD, SLOT],
                true,
            )?;
            assert_eq!(cfg.status, expected, "{alternate:x?}");
        }
        // A loop may carry the fact, but cannot create or change it.
        for (body, expected) in [
            (&[0x90, 0x90], AnalysisStatus::Complete),
            (&[0x31, 0xc0], AnalysisStatus::Partial),
        ] {
            let cfg = recover(&[SUB, TABLE, body, &[0x75, 0xfc], ADD, SLOT], true)?;
            assert_eq!(cfg.status, expected, "{body:x?}");
        }
        Ok(())
    }

    fn split_image() -> Vec<u8> {
        // A real jump spans an unrelated gap; the last two rows fall through.
        // The trailer of the final row points at the middle one, not the root.
        let text = [SUB, TABLE, &[0xeb, 3], &[0xcc; 3], ADD, SLOT].concat();
        let mut bytes = pe_noreturn_closure_tests::image_of(
            &text,
            &[(0x1000, 0x1009), (0x100c, 0x1010), (0x1010, 0x1013)],
            None,
            "KERNEL32.dll",
            "GetLastError",
        );
        let data = &mut bytes[0x400..];
        for (i, offset) in [(1, 0x80usize), (2, 0x90)] {
            let at = 0x20 + i * 12;
            data[at + 8..at + 12].copy_from_slice(&(0x2000 + offset as u32).to_le_bytes());
            data[offset] = 0x21;
            data.copy_within(at - 12..at, offset + 4);
        }
        bytes
    }

    fn from_discovery(bytes: Vec<u8>, limit: usize) -> anyhow::Result<(Vec<u64>, FastFunctionCfg)> {
        let image = Image::open_bytes("split.exe".as_ref(), bytes.into())?;
        let (discovery, cache) =
            crate::discovery::discover_with_x86_cache(&image, Default::default());
        let starts = discovery.candidates.iter().map(|c| c.address).collect();
        let cfg = analyze_cfg_fast(
            &image,
            ENTRY,
            Limits {
                max_instructions: limit,
                max_blocks: 32,
            },
            Some(&cache),
            None,
            Some(&starts),
        )?;
        Ok((starts.into_iter().collect(), cfg))
    }

    #[test]
    fn chains_rejoin_reachable_ranges_without_decoding_the_gap() -> anyhow::Result<()> {
        let (starts, cfg) = from_discovery(split_image(), 128)?;
        assert!(starts.contains(&ENTRY));
        assert!(!starts.contains(&(ENTRY + 12)) && !starts.contains(&(ENTRY + 16)));
        assert_eq!(cfg.status, AnalysisStatus::Complete);
        assert!(cfg.has_tail_jump_cut);
        let offsets: Vec<_> = cfg
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .map(|ins| ins.address - ENTRY)
            .collect();
        assert_eq!(offsets, [0, 4, 7, 12, 16]);
        assert_eq!(
            from_discovery(split_image(), 3)?.1.status,
            AnalysisStatus::Partial
        );
        let mut disconnected = split_image();
        disconnected[0x207..0x209].copy_from_slice(&[0x90, 0xc3]);
        let (_, cfg) = from_discovery(disconnected, 128)?;
        assert_eq!(cfg.status, AnalysisStatus::Partial);
        assert_eq!(cfg.instruction_count, 4);
        Ok(())
    }

    #[test]
    fn contradictory_unwind_records_never_remove_independent_seeds() -> anyhow::Result<()> {
        for (case, offset, byte) in [
            ("wrong parent end", 0x88, 0x08),
            ("wrong parent unwind", 0x8c, 0x10),
            ("handler plus chain", 0x80, 0x29),
            ("inconsistent frame", 0x83, 0x05),
            ("truncated save", 0x82, 1),
            ("cyclic", 0x80, 0x21),
        ] {
            let mut bytes = split_image();
            bytes[0x400 + offset] = byte;
            if case == "cyclic" {
                bytes.copy_within(0x438..0x444, 0x484);
            }
            let (starts, cfg) = from_discovery(bytes, 128)?;
            assert!(
                starts.contains(&(ENTRY + 12)) && starts.contains(&(ENTRY + 16)),
                "{case}"
            );
            assert_eq!(cfg.instruction_count, 3, "{case}");
        }
        Ok(())
    }

    #[test]
    fn ambiguous_exits_stay_partial() -> anyhow::Result<()> {
        for (case, cfg) in [
            (
                "different subobject",
                recover(
                    &[SUB, &[0x48, 0x8b, 0x42, 8, 0x48, 0x8d, 0x4a, 16], ADD, SLOT],
                    true,
                )?,
            ),
            (
                "no verified extent",
                recover(&[SUB, TABLE, ADD, SLOT], false)?,
            ),
            (
                "unvisited case",
                recover(&[SUB, TABLE, ADD, SLOT, &[0xc3]], true)?,
            ),
            (
                "indexed table",
                recover(&[SUB, TABLE, ADD, &[0xff, 0x24, 0xd0]], true)?,
            ),
            (
                "receiver changed",
                recover(&[SUB, TABLE, &[0x31, 0xc9], ADD, SLOT], true)?,
            ),
            (
                "wrong stack",
                recover(&[SUB, TABLE, &[0x48, 0x83, 0xc4, 0x20], SLOT], true)?,
            ),
            (
                "base clobbered",
                recover(&[SUB, TABLE, &[0xb0, 0x04], ADD, SLOT], true)?,
            ),
            // jz skips a push. Both paths enter an otherwise convincing epilogue.
            (
                "stack conflict",
                recover(&[SUB, &[0x74, 1, 0x53], TABLE, ADD, SLOT], true)?,
            ),
            // jz skips an unknown register jump. The other exit is a vcall.
            (
                "unresolved peer",
                recover(&[SUB, &[0x74, 2, 0xff, 0xe2], TABLE, ADD, SLOT], true)?,
            ),
        ] {
            assert_eq!(cfg.status, AnalysisStatus::Partial, "{case}");
            assert!(!cfg.has_tail_jump_cut, "{case}");
        }
        Ok(())
    }
}
