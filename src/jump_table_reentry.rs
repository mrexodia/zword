//! Original-byte proof for a second bounded edge into an x64 PE switch.

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{Block, FunctionGraph};

use super::{Dispatch, decode};

const MAX_BRIDGE_INSTRUCTIONS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReentryGuardEvidence {
    /// For an exact selector, the definition of the copied constant.
    pub compare_address: u64,
    /// For an exact selector, the instruction copying it into the selector.
    pub guard_address: u64,
    pub bridge_start: u64,
    pub reentry_address: u64,
}

/// Prove that an additional edge into the original dispatch's first
/// instruction has the same unsigned bound and default or supplies an
/// exact in-range selector. The caller also replays the common dispatch
/// without relying on path-specific registers or the selector's high bits.
pub(crate) fn prove(
    graph: &FunctionGraph,
    dispatch: &Dispatch,
    reentry_source: u64,
    reentry_destination: u64,
) -> Option<ReentryGuardEvidence> {
    let default = dispatch.evidence.default_address?;
    let primary = find_tail(graph, dispatch.evidence.guard_address)?;
    let (primary_compare, primary_branch, selector, limit) = decode_guard(primary, default)?;
    if primary_compare.ip() != dispatch.compare_address
        || primary_branch.next_ip() != reentry_destination
        || limit.checked_add(1)? as usize != dispatch.evidence.entries.len()
        || graph
            .blocks
            .iter()
            .find(|block| block.start == reentry_destination)?
            .instructions
            .last()?
            .address
            != dispatch.jump_address
    {
        return None;
    }

    let bridge = find_tail(graph, reentry_source)?;
    let [steps @ .., last] = bridge.instructions.as_slice() else {
        return None;
    };
    if steps.len() >= MAX_BRIDGE_INSTRUCTIONS || bridge.successors[..] != [reentry_destination] {
        return None;
    }
    let reentry = decode(last)?;
    if !matches!(reentry.code(), Code::Jmp_rel8_64 | Code::Jmp_rel32_64)
        || reentry.near_branch_target() != reentry_destination
        || last.successors[..] != [reentry_destination]
    {
        return None;
    }

    // MSVC can skip CMP/JA when selecting a known case. Prove the source
    // DWORD on *every* incoming path, not just the preceding fallthrough.
    // Cite a single definition; competing definitions need more evidence
    // than one ReentryGuardEvidence can represent.
    if let [copy] = steps {
        let mov = decode(copy)?;
        if matches!(mov.code(), Code::Mov_r32_rm32 | Code::Mov_rm32_r32)
            && mov.op0_kind() == OpKind::Register
            && mov.op0_register() == selector
            && mov.op1_kind() == OpKind::Register
            && mov.ip() == bridge.start
            && mov.next_ip() == reentry.ip()
            && copy.successors[..] == [reentry.ip()]
        {
            let exact = super::constant::before_tail_pair(graph, bridge, mov.op1_register())?;
            let [definition] = exact.definition_addresses.as_slice() else {
                return None;
            };
            return (exact.value <= limit).then_some(ReentryGuardEvidence {
                compare_address: *definition,
                guard_address: mov.ip(),
                bridge_start: bridge.start,
                reentry_address: reentry.ip(),
            });
        }
    }

    let (alternate, compare, branch) = graph.blocks.iter().find_map(|block| {
        let (compare, branch, register, upper) = decode_guard(block, default)?;
        (branch.next_ip() == bridge.start
            && compare.ip() != primary_compare.ip()
            && register == selector
            && upper == limit)
            .then_some((block, compare, branch))
    })?;
    let mut next = bridge.start;
    let mut used = InstructionInfoFactory::new();
    for record in steps {
        let instruction = decode(record)?;
        if instruction.ip() != next
            || record.successors[..] != [instruction.next_ip()]
            || !preserves_selector(&instruction, selector, &mut used)
        {
            return None;
        }
        next = instruction.next_ip();
    }
    if reentry.ip() != next {
        return None;
    }

    // Nothing may enter after the secondary CMP, apart from the proven
    // fallthrough instructions. In particular, neither jumping to the JA
    // nor starting inside one of the bridge's instructions is sufficient.
    let interior = compare.ip().checked_add(1)?..reentry.next_ip();
    if interior.contains(&graph.entry)
        || interior.contains(&default)
        || interior.contains(&reentry_destination)
        || graph
            .call_targets
            .iter()
            .any(|target| interior.contains(target))
    {
        return None;
    }
    for block in &graph.blocks {
        if interior.contains(&block.start) && block.start != bridge.start {
            return None;
        }
        if block.successors.iter().any(|target| {
            interior.contains(target)
                && (*target != bridge.start
                    || block.instructions.last().map(|last| last.address) != Some(branch.ip()))
        }) {
            return None;
        }
        for record in &block.instructions {
            if (record.address == compare.ip() || record.address == branch.ip())
                && !std::ptr::eq(block, alternate)
            {
                return None;
            }
            if interior.contains(&record.address)
                && record.address != branch.ip()
                && !std::ptr::eq(block, bridge)
            {
                return None;
            }
            if record.successors.iter().any(|target| {
                interior.contains(target)
                    && (record.address < compare.ip()
                        || record.address >= reentry.ip()
                        || record.address.checked_add(u64::from(record.size)) != Some(*target))
            }) {
                return None;
            }
        }
    }

    Some(ReentryGuardEvidence {
        compare_address: compare.ip(),
        guard_address: branch.ip(),
        bridge_start: bridge.start,
        reentry_address: reentry.ip(),
    })
}

fn find_tail(graph: &FunctionGraph, address: u64) -> Option<&Block> {
    graph.blocks.iter().find(|block| {
        block
            .instructions
            .last()
            .is_some_and(|last| last.address == address)
    })
}

fn decode_guard(block: &Block, default: u64) -> Option<(Instruction, Instruction, Register, u32)> {
    let [.., compare_record, branch_record] = block.instructions.as_slice() else {
        return None;
    };
    let compare = decode(compare_record)?;
    let branch = decode(branch_record)?;
    if !matches!(
        compare.code(),
        Code::Cmp_rm32_imm8 | Code::Cmp_rm32_imm32 | Code::Cmp_EAX_imm32
    ) || compare.op0_kind() != OpKind::Register
        || !matches!(branch.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
        || compare.next_ip() != branch.ip()
        || compare_record.successors[..] != [branch.ip()]
        || branch.near_branch_target() != default
        || branch.next_ip() == default
        || !two_edges(&branch_record.successors, default, branch.next_ip())
        || !two_edges(&block.successors, default, branch.next_ip())
    {
        return None;
    }
    let upper = compare.immediate(1) as u32;
    (upper < super::MAX_ENTRIES).then_some((compare, branch, compare.op0_register(), upper))
}

fn two_edges(edges: &[u64], one: u64, other: u64) -> bool {
    edges == [one, other] || edges == [other, one]
}

/// The bridge allows common integer register setup and has no calls,
/// stores, or hidden control transfers. Memory source operands may read
/// ordinary values that the common dispatch replay treats as unknown.
fn preserves_selector(
    instruction: &Instruction,
    selector: Register,
    used: &mut InstructionInfoFactory,
) -> bool {
    if instruction.flow_control() != FlowControl::Next
        || instruction.op0_kind() != OpKind::Register
        || !matches!(
            instruction.code(),
            Code::Mov_r8_rm8
                | Code::Mov_rm8_r8
                | Code::Mov_r32_rm32
                | Code::Mov_rm32_r32
                | Code::Mov_r64_rm64
                | Code::Mov_rm64_r64
                | Code::Mov_r32_imm32
                | Code::Mov_r64_imm64
                | Code::Mov_rm64_imm32
                | Code::Lea_r32_m
                | Code::Lea_r64_m
                | Code::Xor_rm32_r32
                | Code::Xor_r32_rm32
                | Code::Xor_rm64_r64
                | Code::Xor_r64_rm64
        )
    {
        return false;
    }
    let selector = selector.full_register();
    used.info(instruction)
        .used_registers()
        .iter()
        .all(|access| {
            access.register().full_register() != selector
                || matches!(
                    access.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, InstructionRecord, Limits};
    use crate::jump_table::{JumpTableEntry, JumpTableEvidence};

    const PRIMARY: u64 = 0x1000;
    const DISPATCH: u64 = 0x1005;
    const ALTERNATE: u64 = 0x1020;
    const BRIDGE: u64 = 0x1025;
    const REENTRY: u64 = 0x102d;
    const DEFAULT: u64 = 0x1040;

    fn record(address: u64, bytes: &[u8], successors: &[u64]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: Default::default(),
            successors: successors.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn block(instructions: Vec<InstructionRecord>) -> Block {
        Block {
            start: instructions[0].address,
            successors: instructions.last().unwrap().successors.clone(),
            instructions,
        }
    }

    fn fixture() -> (FunctionGraph, Dispatch) {
        let primary = block(vec![
            record(PRIMARY, &[0x83, 0xf9, 0x1f], &[PRIMARY + 3]),
            record(PRIMARY + 3, &[0x77, 0x3b], &[DEFAULT, DISPATCH]),
        ]);
        let shared = block(vec![record(DISPATCH, &[0xff, 0xe1], &[ALTERNATE, DEFAULT])]);
        let alternate = block(vec![
            record(ALTERNATE, &[0x83, 0xf9, 0x1f], &[ALTERNATE + 3]),
            record(ALTERNATE + 3, &[0x77, 0x1b], &[DEFAULT, BRIDGE]),
        ]);
        let bridge = block(vec![
            record(BRIDGE, &[0x44, 0x8b, 0xc0], &[BRIDGE + 3]), // mov r8d,eax
            record(BRIDGE + 3, &[0x45, 0x33, 0xff], &[BRIDGE + 6]), // xor r15d,r15d
            record(BRIDGE + 6, &[0x8b, 0xf8], &[REENTRY]),      // mov edi,eax
            record(REENTRY, &[0xeb, 0xd6], &[DISPATCH]),        // jmp dispatch
        ]);
        let default = block(vec![record(DEFAULT, &[0xc3], &[])]);
        let graph = FunctionGraph {
            schema_version: 1,
            stage: String::new(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: PRIMARY,
            limits: Limits {
                max_instructions: 128,
                max_blocks: 32,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 10,
            blocks: vec![primary, shared, alternate, bridge, default],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let dispatch = Dispatch {
            jump_address: DISPATCH,
            compare_address: PRIMARY,
            protected_start: PRIMARY + 1,
            evidence: JumpTableEvidence {
                encoding: "x86_64_base_relative_u32".to_owned(),
                selector: "ecx".to_owned(),
                guard_address: PRIMARY + 3,
                alternate_guard_address: None,
                index_remap: None,
                selector_proof: None,
                default_address: Some(DEFAULT),
                table_address: 0x2000,
                table_file_offset: 0x400,
                target_base: Some(0),
                entries: (0..32)
                    .map(|index| JumpTableEntry {
                        index,
                        entry_address: 0x2000 + u64::from(index) * 4,
                        file_offset: 0x400 + u64::from(index) * 4,
                        bytes: "40100000".to_owned(),
                        target_address: DEFAULT,
                    })
                    .collect(),
                assumptions: Vec::new(),
                reentry_guards: Vec::new(),
            },
        };
        (graph, dispatch)
    }

    #[test]
    fn msvc_cdqe_dispatch_requires_a_bounded_selector_on_the_shortcut_too() {
        // The short path bypasses CMP/JA but still enters before CDQE.
        let code = [
            0x90, 0x90, // space for a bypass
            0x33, 0xed, // xor ebp,ebp
            0x41, 0xf6, 0x00, 0x0f, // test byte [r8],15
            0x75, 4, // jne load
            0x8b, 0xc5, // mov eax,ebp
            0xeb, 0x10, // jmp setup
            0x8b, 0x84, 0xce, 0xa0, 0x12, 0, 0, // load: mov eax,[rsi+rcx*8+12a0h]
            0x83, 0xf8, 15, // cmp eax,15
            0x0f, 0x87, 0x15, 0, 0, 0, // ja default
            0x48, 0x8d, 0x15, 0xdb, 0xef, 0xff, 0xff, // setup: lea rdx,[rip-1025h]
            0x48, 0x98, // cdqe
            0x8b, 0x8c, 0x82, 0, 0x20, 0, 0, // mov ecx,[rdx+rax*4+2000h]
            0x48, 3, 0xca, // add rcx,rdx
            0xff, 0xe1, // jmp rcx
            0xc3, // default: ret
        ];
        let (_, mut table) = fixture();
        table.compare_address = 0x1015;
        table.protected_start = 0x1016;
        table.jump_address = 0x1031;
        table.evidence.selector = "eax".to_owned();
        table.evidence.guard_address = 0x1018;
        table.evidence.default_address = Some(0x1033);
        table.evidence.entries.truncate(16);
        let analyze = |bytes: &[u8]| crate::analysis::test_x64_graph(bytes, 0x1000, 0x1000);
        let graph = analyze(&code);
        assert!(crate::jump_table::replays_guarded_setup(&graph, &table));
        assert_eq!(
            prove(&graph, &table, 0x100c, 0x101e),
            Some(ReentryGuardEvidence {
                compare_address: 0x1002,
                guard_address: 0x100a,
                bridge_start: 0x100a,
                reentry_address: 0x100c,
            })
        );

        for (offset, replacement) in [
            (0, &[0x75, 8][..]),             // another predecessor of MOV skips XOR
            (4, &[0x40, 0xb5, 16, 0x90]),    // mov bpl,16; nop: partial clobber
            (2, &[0xbd, 16, 0, 0, 0, 0x90]), // mov ebp,16; nop: one past the end
        ] {
            let mut bad = code;
            bad[offset..offset + replacement.len()].copy_from_slice(replacement);
            assert_eq!(prove(&analyze(&bad), &table, 0x100c, 0x101e), None);
        }
        let mut bad = code;
        bad[0x25..0x27].copy_from_slice(&[0x90, 0x90]); // high bits no longer proved
        assert!(!crate::jump_table::replays_guarded_setup(
            &analyze(&bad),
            &table
        ));
    }

    #[test]
    fn admits_an_independently_guarded_selector_preserving_bridge() {
        let (graph, dispatch) = fixture();
        assert_eq!(
            prove(&graph, &dispatch, REENTRY, DISPATCH),
            Some(ReentryGuardEvidence {
                compare_address: ALTERNATE,
                guard_address: ALTERNATE + 3,
                bridge_start: BRIDGE,
                reentry_address: REENTRY,
            })
        );
    }

    #[test]
    fn rejects_a_bridge_that_writes_the_selector_or_calls_out() {
        for (index, bytes) in [(0, "4088c1"), (2, "8bc8"), (2, "ffd0")] {
            let (mut graph, dispatch) = fixture();
            graph.blocks[3].instructions[index].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            assert_eq!(prove(&graph, &dispatch, REENTRY, DISPATCH), None, "{bytes}");
        }
    }

    #[test]
    fn rejects_non_equivalent_guard_or_a_hidden_ingress() {
        for bytes in ["83f91e", "83fa1f"] {
            let (mut graph, dispatch) = fixture();
            graph.blocks[2].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            assert_eq!(prove(&graph, &dispatch, REENTRY, DISPATCH), None);
        }
        let (mut graph, dispatch) = fixture();
        graph.blocks[2].instructions[1].bytes =
            crate::analysis::RecordBytes::from_hex("7f1b").unwrap(); // signed jg
        assert_eq!(prove(&graph, &dispatch, REENTRY, DISPATCH), None);

        for hidden in [ALTERNATE + 3, BRIDGE, BRIDGE + 1, BRIDGE + 3] {
            let (mut graph, dispatch) = fixture();
            graph.blocks[1].instructions[0].successors.push(hidden);
            assert_eq!(prove(&graph, &dispatch, REENTRY, DISPATCH), None);

            let (mut graph, dispatch) = fixture();
            graph.call_targets.push(hidden);
            assert_eq!(prove(&graph, &dispatch, REENTRY, DISPATCH), None);
        }
    }
}
