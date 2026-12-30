//! Local completion of a fast PE x64 CFG, not resolution of the callee.
//! A loader-bound jump leaves the image through an import. A virtual call
//! can leave through a slot of the receiver's vtable after frame teardown.
//! Neither licenses following arbitrary computed jumps or skipping code.

use super::{
    FastCfgScratch, FastFlow, FunctionGraph, Image, InstructionRecord, InstructionSet,
    PeUnwindRule, decode_x86, record_bytes, x86_slot_jump, x86_stack_offsets,
};
use iced_x86::{Code, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register};

pub(super) fn all_exits(image: &Image, graph: &FunctionGraph, scratch: &FastCfgScratch) -> bool {
    if image.info.format != "pe"
        || image.info.architecture != "x86_64"
        || graph.instruction_count != scratch.nodes.len()
    {
        return false;
    }
    // Stack facts on the refined graph must describe the very same paths
    // as the fast walk. In particular, known-start cuts can differ.
    let mut next = graph.entry;
    let mut contiguous = true;
    let mut needs_owner = false;
    let mut exits = 0;
    for block in &graph.blocks {
        for record in &block.instructions {
            let Some((fast, edges)) = scratch.nodes.get(&record.address) else {
                return false;
            };
            if record.size != u32::from(fast.size) || *edges != record.successors {
                return false;
            }
            contiguous &= next == record.address;
            next = record.address + u64::from(record.size);
            if fast.flow != FastFlow::IndirectBranch {
                continue;
            }
            if record.flow != "indirect_branch" || !edges.is_empty() {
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
                if !virtual_exit(&block.instructions) {
                    return false;
                }
            }
        }
    }
    // Require the whole unchained runtime function, not an estimate from
    // the next symbol. A gap could be a case body invisible to both walks.
    if exits == 0
        || (needs_owner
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
        .filter(|r| r.flow == "indirect_branch")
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

/// Trace two values backwards in one straight-line block: the target
/// `[[object] + constant slot]` and the Microsoft x64 `this` argument RCX.
/// Both must refer to the same register at the same program point. Do not
/// guess through calls, partial writes, scaled indices or stack reloads.
fn virtual_exit(records: &[InstructionRecord]) -> bool {
    let Some((last, before)) = records.split_last() else {
        return false;
    };
    let Some(jump) = decode(last) else {
        return false;
    };
    if jump.code() != Code::Jmp_rm64 {
        return false;
    }
    let (mut value, mut loads) = match jump.op0_kind() {
        OpKind::Memory => match slot_base(&jump) {
            Some(table) => (table, 1),
            None => return false,
        },
        OpKind::Register => (jump.op0_register(), 2),
        _ => return false,
    };
    let mut receiver = Register::RCX;
    // A secondary base's vptr may be read before RCX is adjusted to point
    // at that subobject. Require the exact same displacement on both paths.
    let mut receiver_offset = 0_u64;
    let mut object_offset = 0_u64;
    let mut dismantled = false;
    let mut factory = InstructionInfoFactory::new();
    for record in before.iter().rev() {
        if record.flow != "next" {
            break;
        }
        let Some(insn) = decode(record) else {
            return false;
        };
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
            return false;
        }
        let dst = insn.op0_register();
        if dst == receiver && dst != value && insn.code() == Code::Lea_r64_m {
            let Some(base) = slot_base(&insn) else {
                return false;
            };
            receiver = base;
            receiver_offset += insn.memory_displacement64();
        } else if dst == receiver
            && dst != value
            && matches!(insn.code(), Code::Add_rm64_imm8 | Code::Add_rm64_imm32)
            && (insn.immediate(1) as i64) > 0
        {
            receiver_offset += insn.immediate(1);
        } else if !matches!(insn.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64) {
            return false;
        } else if insn.op1_kind() == OpKind::Register {
            if dst == value {
                value = insn.op1_register();
            }
            if dst == receiver {
                receiver = insn.op1_register();
            }
        } else {
            if dst != value || dst == receiver || loads == 0 {
                return false;
            }
            let Some(base) = slot_base(&insn) else {
                return false;
            };
            value = base;
            loads -= 1;
            if loads == 0 {
                object_offset = insn.memory_displacement64();
            }
        }
        if loads == 0 && value == receiver {
            return dismantled && receiver_offset == object_offset;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{
        AnalysisStatus, FastFunctionCfg, Limits, analyze_cfg_fast, pe_noreturn_closure_tests,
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
