//! Exact DWORDs for x64 PE register bounds and constant selector bridges.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};

use crate::analysis::{Block, FunctionGraph};

use super::{decode, decode_any};

const MAX_PROOF_BLOCKS: usize = 64;
const MAX_PROOF_INSTRUCTIONS: usize = 512;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct RegisterBound {
    pub value: u32,
    pub definition_addresses: Vec<u64>,
}

/// Prove the low DWORD of the right-hand register on every ordinary
/// incoming path. Each path stops at a decoded exact definition. A bypass,
/// unknown writer, call clobber, or disagreement leaves the bound unknown.
pub(super) fn prove(
    graph: &FunctionGraph,
    block: &Block,
    compare: &Instruction,
) -> Option<RegisterBound> {
    let [.., compare_record, branch_record] = block.instructions.as_slice() else {
        return None;
    };
    let original = decode(compare_record)?;
    if !matches!(original.code(), Code::Cmp_rm32_r32 | Code::Cmp_r32_rm32)
        || original.op0_kind() != OpKind::Register
        || original.op1_kind() != OpKind::Register
        || original.op0_register() == original.op1_register()
        || original.code() != compare.code()
        || original.ip() != compare.ip()
        || original.op0_register() != compare.op0_register()
        || original.op1_register() != compare.op1_register()
        || original.next_ip() != branch_record.address
        || compare_record.successors[..] != [branch_record.address]
    {
        return None;
    }

    before_tail_pair(graph, block, original.op1_register())
}

/// The caller verifies the final consumer and branch, including adjacency.
/// No edge may enter between them, even on a path added by a newly read row.
pub(super) fn before_tail_pair(
    graph: &FunctionGraph,
    block: &Block,
    bound: Register,
) -> Option<RegisterBound> {
    let position = graph
        .blocks
        .binary_search_by_key(&block.start, |block| block.start)
        .ok()?;
    if !std::ptr::eq(block, &graph.blocks[position]) {
        return None;
    }
    let prefix_len = block.instructions.len().checked_sub(2)?;
    let mut incoming: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (index, block) in graph.blocks.iter().enumerate() {
        // Ordinary graph blocks list the explicit successors of their tail.
        for &target in &block.instructions.last()?.successors {
            incoming.entry(target).or_default().push(index);
        }
    }

    let mut stack = vec![(position, prefix_len)];
    let mut seen = BTreeSet::from([(position, prefix_len)]);
    let mut definitions = BTreeSet::new();
    let mut value = None;
    let mut remaining = MAX_PROOF_INSTRUCTIONS;
    let mut used = InstructionInfoFactory::new();

    while let Some((position, end)) = stack.pop() {
        let block = &graph.blocks[position];
        let records = block.instructions.get(..end)?;
        let tail = block.instructions.last()?;
        if block.instructions.first()?.address != block.start || block.successors != tail.successors
        {
            return None;
        }
        let suffix_end = tail.address.checked_add(u64::from(tail.size))?;
        let mut suffix_start = block.start;
        let mut previous = block.instructions.get(end).map(|record| record.address);
        let mut found_definition = false;

        for record in records.iter().rev() {
            remaining = remaining.checked_sub(1)?;
            let instruction = decode_any(record)?;
            if let Some(next) = previous
                && (instruction.next_ip() != next || record.successors[..] != [next])
            {
                return None;
            }
            previous = Some(instruction.ip());
            if matches!(
                instruction.flow_control(),
                FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::Return
                    | FlowControl::Interrupt
                    | FlowControl::XbeginXabortXend
                    | FlowControl::Exception
            ) {
                return None;
            }
            if writes_register(&instruction, bound, &mut used) {
                let constant = exact_write(&instruction, bound)?;
                if value.is_some_and(|value| value != constant) {
                    return None;
                }
                value = Some(constant);
                definitions.insert(instruction.ip());
                suffix_start = instruction.ip();
                found_definition = true;
                break;
            }
        }
        let suffix = suffix_start..suffix_end;
        if (suffix.contains(&graph.entry) && graph.entry != block.start)
            || graph
                .call_targets
                .iter()
                .any(|target| suffix.contains(target))
            || incoming
                .range(suffix)
                .any(|(&address, _)| address != block.start)
        {
            return None;
        }
        if !found_definition {
            if block.start == graph.entry {
                return None;
            }
            for &predecessor in incoming.get(&block.start)? {
                let next = (predecessor, graph.blocks[predecessor].instructions.len());
                if seen.insert(next) {
                    if seen.len() > MAX_PROOF_BLOCKS {
                        return None;
                    }
                    stack.push(next);
                }
            }
        }
    }

    Some(RegisterBound {
        value: value?,
        definition_addresses: definitions.into_iter().collect(),
    })
}

fn writes_register(
    instruction: &Instruction,
    register: Register,
    used: &mut InstructionInfoFactory,
) -> bool {
    used.info(instruction)
        .used_registers()
        .iter()
        .any(|access| {
            access.register().full_register() == register.full_register()
                && !matches!(
                    access.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                )
        })
}

fn exact_write(instruction: &Instruction, bound: Register) -> Option<u32> {
    if instruction.op0_kind() != OpKind::Register
        || !matches!(instruction.op0_register().size(), 4 | 8)
        || instruction.op0_register().full_register() != bound.full_register()
    {
        return None;
    }
    match instruction.code() {
        Code::Mov_r32_imm32 | Code::Mov_rm32_imm32 | Code::Mov_r64_imm64 | Code::Mov_rm64_imm32 => {
            Some(instruction.immediate(1) as u32)
        }
        Code::Xor_rm32_r32 | Code::Xor_r32_rm32 | Code::Xor_rm64_r64 | Code::Xor_r64_rm64
            if instruction.op1_kind() == OpKind::Register
                && instruction.op0_register() == instruction.op1_register() =>
        {
            Some(0)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, InstructionRecord, Limits};

    const LEFT: u64 = 0x1002;
    const RIGHT: u64 = 0x1010;
    const GUARD: u64 = 0x1018;
    const DEFAULT: u64 = 0x1030;
    const WRITE_15: &[u8] = &[0x41, 0xb9, 15, 0, 0, 0];
    const WRITE_16: &[u8] = &[0x41, 0xb9, 16, 0, 0, 0];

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

    fn path(start: u64, write: &[u8]) -> Block {
        let jump = start + write.len() as u64;
        let delta = (GUARD as i64 - jump as i64 - 2) as i8 as u8;
        block(vec![
            record(start, write, &[jump]),
            record(jump, &[0xeb, delta], &[GUARD]),
        ])
    }

    fn fixture(left: &[u8], right: &[u8]) -> FunctionGraph {
        let blocks = vec![
            block(vec![record(0x1000, &[0x75, 0x0e], &[RIGHT, LEFT])]),
            path(LEFT, left),
            path(RIGHT, right),
            block(vec![
                record(GUARD, &[0x41, 0x3b, 0xc1], &[GUARD + 3]),
                record(GUARD + 3, &[0x77, 0x13], &[DEFAULT, GUARD + 5]),
            ]),
            block(vec![record(GUARD + 5, &[0xc3], &[])]),
            block(vec![record(DEFAULT, &[0xc3], &[])]),
        ];
        FunctionGraph {
            schema_version: 1,
            stage: String::new(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
            blocks,
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn prove_fixture(graph: &FunctionGraph) -> Option<RegisterBound> {
        let guard = &graph.blocks[3];
        prove(graph, guard, &decode(&guard.instructions[0])?)
    }

    #[test]
    fn uses_the_same_exact_low_word_on_every_predecessor() {
        let wide = &[0x49, 0xb9, 15, 0, 0, 0, 0xef, 0xbe, 0xad, 0xde];
        for left in [WRITE_15, wide] {
            assert_eq!(
                prove_fixture(&fixture(left, WRITE_15)),
                Some(RegisterBound {
                    value: 15,
                    definition_addresses: vec![LEFT, RIGHT],
                })
            );
        }
        assert!(prove_fixture(&fixture(WRITE_15, WRITE_16)).is_none());
    }

    #[test]
    fn rejects_unknown_partial_and_call_clobbers() {
        for left in [
            &[0x41, 0xb1, 0x0f][..], // mov r9b,15
            &[0x44, 0x8b, 0xc8][..], // mov r9d,eax
            &[0xff, 0xd0][..],       // call rax
        ] {
            assert!(prove_fixture(&fixture(left, WRITE_15)).is_none());
        }
    }

    #[test]
    fn rejects_a_bypass_or_interior_call() {
        let mut bypass = fixture(WRITE_15, WRITE_15);
        bypass.blocks[0] = block(vec![record(0x1000, &[0x75, 0x16], &[GUARD, LEFT])]);
        assert!(prove_fixture(&bypass).is_none());

        let mut interior = fixture(WRITE_15, WRITE_15);
        interior.blocks[5] = block(vec![record(DEFAULT, &[0xeb, 0xe7], &[GUARD + 1])]);
        assert!(prove_fixture(&interior).is_none());

        for target in [LEFT + 1, GUARD] {
            let mut called = fixture(WRITE_15, WRITE_15);
            called.call_targets.push(target);
            assert!(prove_fixture(&called).is_none());
        }
    }
}
