//! Guarded x86-64 dispatch tables in the forms the fixed sequence of
//! [`super::infer_guarded`] does not cover:
//!
//! * MSVC image-relative tables: `mov ecx, [rbase + rax*4 + rva]`,
//!   `add rcx, rbase`, `jmp rcx`, where `rbase` holds the image base and
//!   each row is an unsigned 32-bit RVA;
//! * MSVC byte maps that translate the guarded selector to a slot in
//!   a second, immutable table of 32-bit image-relative rows;
//! * absolute 8-byte tables of non-PIE ELF images:
//!   `jmp qword ptr [rax*8 + table]` or a load of the row and `jmp rax`;
//! * GCC and Clang tables whose base register was loaded outside the
//!   dispatch block, whose selector is reloaded from the memory operand the
//!   guard compared, or whose index is sign-extended (`movsxd`, `cdqe`) from
//!   a value the unsigned guard bounds below 2^31;
//! * with `unoptimized` (ELF x86-64 and PE x64 under
//!   `AnalysisProfile::Current`), the sequences GCC and Clang emit without
//!   optimization, which form the row's address in steps: the index scaled
//!   by `lea r, [idx*4]` or `shl`, the row read as `mov r32, [scaled +
//!   table]` and sign-extended by `cdqe` (`lea rdx, [rax*4]`,
//!   `lea rax, [rip+T]`, `mov eax, [rdx+rax]`, `cdqe`, `lea rdx, [rip+T]`,
//!   `add rax, rdx`), or an absolute row's address formed in one register
//!   (`shl rax, 3`, `add rax, T`, `mov rax, [rax]`), a 64-bit selector
//!   reloaded from the compared memory operand, and Clang's `sub r, imm`
//!   guard over a selector kept in a frame slot ([`spilled_selector`]);
//! * with the masked forms (PE x64 under `AnalysisProfile::Current`), a
//!   table with no guard whose selector is masked to its low bits
//!   ([`infer_masked`]).
//!
//! Register contents at the guard come from a forward data-flow pass over
//! the function graph that tracks two facts per general-purpose register:
//! an address loaded by `lea reg, [rip + disp]`, and an upper bound on the
//! register's set bits from a zero-extending write (a 32-bit destination,
//! `movzx`). A call keeps only the registers the image's calling convention
//! preserves, and a table whose recovery relies on such a register records
//! that assumption in its evidence.

use std::collections::BTreeSet;
use std::ops::Deref;

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};

use super::{
    Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, PeSwitchProfile,
    SelectorProof, decode_any,
};
use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;

/// Largest table this recovery reads. The guard's bound gives the count.
pub(crate) const MAX_ENTRIES: u64 = 2048;
/// Longest dispatch block, in instructions, between the guard and the jump.
pub(crate) const MAX_DISPATCH_INSTRUCTIONS: usize = 12;
/// Allows a short prologue between the bounds check and table load.
const MAX_PROSPERO_DISPATCH_INSTRUCTIONS: usize = 16;
/// Bound on data-flow block visits per block.
const MAX_VISITS_PER_BLOCK: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fact {
    Unknown,
    /// Bits at and above `bits` are zero.
    Narrow {
        bits: u8,
        assumed: bool,
    },
    /// All 64 bits are the sign extension of the low 32 bits.
    SignExtended32 {
        assumed: bool,
    },
    /// The address `lea reg, [rip + disp]` produced.
    Address {
        address: u64,
        assumed: bool,
    },
}

impl Fact {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (
                Self::Narrow {
                    bits: a,
                    assumed: x,
                },
                Self::Narrow {
                    bits: b,
                    assumed: y,
                },
            ) => Self::Narrow {
                bits: a.max(b),
                assumed: x || y,
            },
            (
                Self::Address {
                    address: a,
                    assumed: x,
                },
                Self::Address {
                    address: b,
                    assumed: y,
                },
            ) if a == b => Self::Address {
                address: a,
                assumed: x || y,
            },
            (Self::SignExtended32 { assumed: a }, Self::SignExtended32 { assumed: b }) => {
                Self::SignExtended32 { assumed: a || b }
            }
            _ => Self::Unknown,
        }
    }

    fn assume(self) -> Self {
        match self {
            Self::Narrow { bits, .. } => Self::Narrow {
                bits,
                assumed: true,
            },
            Self::Address { address, .. } => Self::Address {
                address,
                assumed: true,
            },
            Self::SignExtended32 { .. } => Self::SignExtended32 { assumed: true },
            Self::Unknown => Self::Unknown,
        }
    }
}

type State = [Fact; 16];

/// The distinct block starts of a graph in ascending order, each with the
/// position of the last block that starts there (the block a map collected
/// from the blocks in order would keep).
struct BlockIndex(Vec<(u64, usize)>);

impl BlockIndex {
    fn new(blocks: &[crate::analysis::Block]) -> Self {
        let mut starts = blocks
            .iter()
            .enumerate()
            .map(|(position, block)| (block.start, position))
            .collect::<Vec<_>>();
        starts.sort_unstable();
        starts.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                kept.1 = later.1;
            }
            same
        });
        Self(starts)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The slot of a block start, an index into per-start tables.
    fn slot(&self, start: u64) -> Option<usize> {
        self.0.binary_search_by_key(&start, |&(key, _)| key).ok()
    }

    fn position(&self, slot: usize) -> usize {
        self.0[slot].1
    }
}

/// Entry states by block-start slot. A reached block starts with shared
/// storage if nothing is known yet. Once allocated, its own state is kept
/// even if a meet or the visit bound loses the last fact.
struct EntryStates {
    /// Position in `states`, `u32::MAX` for unseen, or `SHARED_UNKNOWN`.
    of_slot: Vec<u32>,
    states: Vec<State>,
}

impl EntryStates {
    const SHARED_UNKNOWN: u32 = u32::MAX - 1;

    // Each slot allocates at most once. Use the marker only when it is
    // beyond every possible index, even if all slots acquire storage.
    fn can_share(slots: usize) -> bool {
        slots <= Self::SHARED_UNKNOWN as usize
    }

    fn new(slots: usize) -> Self {
        Self {
            of_slot: vec![u32::MAX; slots],
            states: Vec::new(),
        }
    }

    fn get(&self, slot: usize) -> Option<&State> {
        let index = self.of_slot[slot];
        if index == Self::SHARED_UNKNOWN && Self::can_share(self.of_slot.len()) {
            Some(&[Fact::Unknown; 16])
        } else {
            self.states.get(index as usize)
        }
    }

    fn set(&mut self, slot: usize, state: State) {
        if let Some(known) = self.states.get_mut(self.of_slot[slot] as usize) {
            *known = state;
        } else if Self::can_share(self.of_slot.len()) && state == [Fact::Unknown; 16] {
            self.of_slot[slot] = Self::SHARED_UNKNOWN;
        } else {
            self.of_slot[slot] = self.states.len() as u32;
            self.states.push(state);
        }
    }
}

fn gpr(register: Register) -> Option<usize> {
    let full = register.full_register();
    (Register::RAX..=Register::R15)
        .contains(&full)
        .then(|| full as usize - Register::RAX as usize)
}

/// Registers a callee preserves: RBX, RBP, RSP and R12 to R15 under the
/// System V AMD64 ABI, and RSI and RDI as well under the Microsoft x64
/// convention.
fn preserved(format: &str, index: usize) -> bool {
    matches!(index, 3 | 4 | 5 | 12..=15) || (format == "pe" && matches!(index, 6 | 7))
}

/// Register facts at the start of every block, by block-start slot.
pub(super) struct Facts {
    index: BlockIndex,
    entry: EntryStates,
    tracks_address_copies: bool,
    pe_profile: PeSwitchProfile,
    interior_call_paths: BTreeSet<u64>,
    unknown_interior_call_path: bool,
}

impl Facts {
    pub(super) fn compute(
        image: &Image,
        graph: &FunctionGraph,
        prospero: bool,
        pe_profile: PeSwitchProfile,
    ) -> Self {
        let format = image.info.format.as_str();
        Self::compute_for(format, graph, prospero, pe_profile)
    }

    fn compute_for(
        format: &str,
        graph: &FunctionGraph,
        tracks_address_copies: bool,
        pe_profile: PeSwitchProfile,
    ) -> Self {
        let index = BlockIndex::new(&graph.blocks);
        // Only block starts are ever read; an entry that starts no block
        // is never traversed.
        let mut entry = EntryStates::new(index.len());
        if let Some(slot) = index.slot(graph.entry) {
            entry.set(slot, [Fact::Unknown; 16]);
        }
        let mut visits = vec![0usize; graph.blocks.len()];
        let mut work = vec![graph.entry];
        while let Some(start) = work.pop() {
            let Some(slot) = index.slot(start) else {
                continue;
            };
            let position = index.position(slot);
            visits[position] += 1;
            if visits[position] > MAX_VISITS_PER_BLOCK {
                // Give up on precision rather than iterate without bound:
                // the block starts with nothing known, and that state still
                // flows to its successors below, so no successor keeps a
                // fact computed from an earlier, more precise entry state.
                // Unknown is the bottom of the meet, so the entry cannot
                // change again and the block is not revisited.
                entry.set(slot, [Fact::Unknown; 16]);
            }
            let block = &graph.blocks[position];
            let mut state = *entry.get(slot).expect("a queued block has an entry state");
            for record in &block.instructions {
                transfer(
                    format,
                    record,
                    &mut state,
                    tracks_address_copies,
                    pe_profile,
                );
            }
            for successor in &block.successors {
                let Some(successor_slot) = index.slot(*successor) else {
                    continue;
                };
                let merged = match entry.get(successor_slot) {
                    None => state,
                    Some(previous) => {
                        let mut merged = *previous;
                        for (fact, incoming) in merged.iter_mut().zip(state) {
                            *fact = fact.meet(incoming);
                        }
                        merged
                    }
                };
                if entry.get(successor_slot) != Some(&merged) {
                    entry.set(successor_slot, merged);
                    work.push(*successor);
                }
            }
        }
        // A block reached by an edge from outside the graph, such as the
        // entry of a loop that is also the function entry, keeps the meet.
        if let Some(slot) = index.slot(graph.entry)
            && graph
                .blocks
                .iter()
                .any(|block| block.successors.contains(&graph.entry))
        {
            // The entry also has unknown incoming state from the caller.
            entry.set(slot, [Fact::Unknown; 16]);
        }
        // An interior call can enter a block without executing instructions
        // that established its incoming register or flag facts. Only paths
        // reachable from those entries can affect a dispatch proof.
        let mut interior_call_paths = BTreeSet::new();
        let mut unknown_interior_call_path = false;
        if tracks_address_copies || pe_profile >= PeSwitchProfile::Reentry {
            let mut work = Vec::new();
            for &target in &graph.call_targets {
                if target == graph.entry {
                    continue;
                }
                let previous = graph.blocks.partition_point(|block| block.start <= target);
                if let Some(block) = previous.checked_sub(1).map(|index| &graph.blocks[index])
                    && block.instructions.last().is_some_and(|last| {
                        target < last.address.saturating_add(u64::from(last.size))
                    })
                {
                    if block
                        .instructions
                        .binary_search_by_key(&target, |record| record.address)
                        .is_err()
                    {
                        unknown_interior_call_path = true;
                    }
                    work.push(block.start);
                }
            }
            while let Some(start) = work.pop() {
                if let Some(position) = index.slot(start).map(|slot| index.position(slot))
                    && interior_call_paths.insert(start)
                {
                    let block = &graph.blocks[position];
                    unknown_interior_call_path |= block.instructions.last().is_some_and(|record| {
                        record.flow == "indirect_branch" && record.successors.is_empty()
                    });
                    work.extend(block.successors.iter().copied());
                }
            }
        }
        Self {
            index,
            entry,
            tracks_address_copies,
            pe_profile,
            interior_call_paths,
            unknown_interior_call_path,
        }
    }

    fn entry_at(&self, start: u64) -> Option<State> {
        self.entry.get(self.index.slot(start)?).copied()
    }

    fn at(&self, format: &str, block: &crate::analysis::Block, end: usize) -> Option<State> {
        if self.tracks_address_copies
            && (self.unknown_interior_call_path || self.interior_call_paths.contains(&block.start))
        {
            return None;
        }
        let mut state = self.entry_at(block.start)?;
        for record in block.instructions.get(..end)? {
            transfer(
                format,
                record,
                &mut state,
                self.tracks_address_copies,
                self.pe_profile,
            );
        }
        Some(state)
    }

    /// The RIP-relative address `register` holds right before
    /// `block.instructions[end]`, and whether it holds it only because a
    /// call keeps the register, as the image's calling convention requires.
    pub(super) fn address_at(
        &self,
        format: &str,
        block: &crate::analysis::Block,
        end: usize,
        register: Register,
    ) -> Option<(u64, bool)> {
        match self.at(format, block, end)?[gpr(register)?] {
            Fact::Address { address, assumed } => Some((address, assumed)),
            _ => None,
        }
    }
}

fn transfer(
    format: &str,
    record: &InstructionRecord,
    state: &mut State,
    tracks_address_copies: bool,
    pe_profile: PeSwitchProfile,
) {
    if matches!(record.flow.as_str(), "call" | "indirect_call") {
        // A call the Go runtime tables name follows Go's internal ABI, which
        // has no callee-saved general-purpose register: only the stack
        // pointer comes back as it was.
        let go = record.go_call.is_some();
        for (index, fact) in state.iter_mut().enumerate() {
            let kept = if go {
                index == 4
            } else {
                preserved(format, index)
            };
            *fact = if kept { fact.assume() } else { Fact::Unknown };
        }
        return;
    }
    let Some(instruction) = decode_any(record) else {
        *state = [Fact::Unknown; 16];
        return;
    };
    // A full-width register move can carry a RIP-relative table base
    // through a temporary register on a path that returns to the guard.
    let copy = if tracks_address_copies
        && matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
    {
        gpr(instruction.op1_register())
            .map(|index| state[index])
            .filter(|fact| matches!(fact, Fact::Address { .. }))
    } else {
        None
    };
    // One factory per thread: a new one allocates its two lists for every
    // instruction of every block the facts visit.
    INFO_FACTORY.with_borrow_mut(|factory| {
        let info = factory.info(&instruction);
        for used in info.used_registers() {
            if matches!(
                used.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::None
            ) {
                continue;
            }
            let Some(index) = gpr(used.register()) else {
                continue;
            };
            state[index] = written_fact(
                &instruction,
                used.register(),
                used.access(),
                copy,
                pe_profile,
            );
        }
    });
}

thread_local! {
    static INFO_FACTORY: std::cell::RefCell<InstructionInfoFactory> =
        std::cell::RefCell::new(InstructionInfoFactory::new());
}

fn written_fact(
    instruction: &Instruction,
    register: Register,
    access: OpAccess,
    copy: Option<Fact>,
    pe_profile: PeSwitchProfile,
) -> Fact {
    let destination = instruction.op_count() > 0
        && instruction.op0_kind() == OpKind::Register
        && instruction.op0_register().full_register() == register.full_register()
        && matches!(access, OpAccess::Write | OpAccess::ReadWrite);
    if !destination {
        return Fact::Unknown;
    }
    if let Some(copy) = copy {
        return copy;
    }
    match instruction.code() {
        Code::Movsxd_r64_rm32 if pe_profile >= PeSwitchProfile::Reentry => {
            Fact::SignExtended32 { assumed: false }
        }
        // A sign-extended byte or word also equals a sign extension of its
        // low DWORD. The 32-bit destination forms zero the upper half.
        Code::Movsx_r64_rm8 | Code::Movsx_r64_rm16 if pe_profile == PeSwitchProfile::Bounds => {
            Fact::SignExtended32 { assumed: false }
        }
        Code::Lea_r64_m if instruction.is_ip_rel_memory_operand() => Fact::Address {
            address: instruction.ip_rel_memory_address(),
            assumed: false,
        },
        Code::Movzx_r32_rm8 => Fact::Narrow {
            bits: 8,
            assumed: false,
        },
        Code::Movzx_r32_rm16 => Fact::Narrow {
            bits: 16,
            assumed: false,
        },
        // iced reports a 32-bit destination as a write of the 64-bit
        // register it zero-extends into.
        _ if instruction.op0_register().size() == 4 => Fact::Narrow {
            bits: 32,
            assumed: false,
        },
        _ => Fact::Unknown,
    }
}

/// The bounded quantity of a guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selector {
    /// A register whose low `bits` were compared.
    Register { index: usize, bits: u8 },
    /// A memory operand the guard compared, reloaded by the dispatch.
    Memory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Abstract {
    Unknown,
    /// The low `bits` of the register are the guarded selector; bits above
    /// them are unknown.
    Low(u8),
    /// The whole register is the guarded selector, below the count.
    Index,
    /// The zero-extended byte read from the selector map.
    RemappedIndex(u64),
    Constant(u64),
    /// `table + selector * scale` in the whole register: the address of
    /// the selector's row in a table of `scale`-byte rows, `table` 0 for
    /// the scaled selector alone. Only the unoptimized forms make it.
    RowAddress {
        table: u64,
        scale: u8,
    },
    Row {
        table: u64,
        bytes: u8,
        signed: bool,
        remap_address: Option<u64>,
    },
    Target {
        table: u64,
        base: u64,
        signed: bool,
        remap_address: Option<u64>,
    },
}

pub(super) fn infer(
    image: &Image,
    graph: &FunctionGraph,
    facts: &impl Deref<Target = Facts>,
    block: &crate::analysis::Block,
    prospero: bool,
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
) -> Option<Dispatch> {
    let format = image.info.format.as_str();
    let [.., compare_record, branch_record] = block.instructions.as_slice() else {
        return None;
    };
    let compare = decode_any(compare_record)?;
    let branch = decode_any(branch_record)?;
    // Clang without optimization tests `sub r32, imm` and keeps the
    // selector in a frame slot for the dispatch (`spilled_selector`).
    let subtracted = unoptimized
        && matches!(
            compare.code(),
            Code::Sub_rm32_imm8
                | Code::Sub_rm32_imm32
                | Code::Sub_EAX_imm32
                | Code::Sub_rm64_imm8
                | Code::Sub_rm64_imm32
                | Code::Sub_RAX_imm32
        )
        && compare.op0_kind() == OpKind::Register;
    if !matches!(branch.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
        || compare.next_ip() != branch.ip()
        || (compare.mnemonic() != iced_x86::Mnemonic::Cmp && !subtracted)
        || !plain(compare_record)
    {
        return None;
    }
    let spill = if subtracted {
        let before = &block.instructions[..block.instructions.len() - 2];
        Some(spilled_selector(before, compare.op0_register())?)
    } else {
        None
    };
    let immediate_count = guarded_count(&compare);
    if immediate_count.is_none()
        && (pe_profile != PeSwitchProfile::Bounds
            || !matches!(compare.code(), Code::Cmp_rm32_r32 | Code::Cmp_r32_rm32)
            || compare.op0_kind() != OpKind::Register
            || compare.op1_kind() != OpKind::Register)
    {
        return None;
    }
    let (selector, selector_name) = match compare.op0_kind() {
        // The value the subtraction tested is the slot's.
        _ if spill.is_some() => (Selector::Memory, "memory".to_owned()),
        OpKind::Register => {
            let register = compare.op0_register();
            let index = gpr(register)?;
            let bits = (register.size() * 8) as u8;
            if register_is_high_byte(register) {
                return None;
            }
            (
                Selector::Register { index, bits },
                format!("{register:?}").to_ascii_lowercase(),
            )
        }
        OpKind::Memory => (Selector::Memory, "memory".to_owned()),
        _ => return None,
    };
    let default_address = branch.near_branch_target();
    let fallthrough = branch.next_ip();
    let dispatch = graph
        .blocks
        .iter()
        .find(|candidate| candidate.start == fallthrough)?;
    // Nothing else can end a dispatch (`evaluate_records`).
    if !super::may_be_dispatch_jump(dispatch.instructions.last()?) {
        return None;
    }
    let max_instructions = if prospero {
        MAX_PROSPERO_DISPATCH_INSTRUCTIONS
    } else {
        MAX_DISPATCH_INSTRUCTIONS
    };
    if dispatch.instructions.len() > max_instructions
        || (facts.tracks_address_copies && facts.interior_call_paths.contains(&dispatch.start))
    {
        return None;
    }
    let (count, selector_proof) = match immediate_count {
        Some(count) => (count, None),
        None if pe_profile == PeSwitchProfile::Bounds
            && !facts.unknown_interior_call_path
            && !facts.interior_call_paths.contains(&block.start)
            && !facts.interior_call_paths.contains(&dispatch.start)
            && dispatch.instructions.last()?.flow == "indirect_branch" =>
        {
            let proof = super::constant::prove(graph, block, &compare)?;
            let count = u64::from(proof.value) + 1;
            if count > MAX_ENTRIES {
                return None;
            }
            (
                count,
                Some(SelectorProof::RegisterBound {
                    compare_address: compare.ip(),
                    bound_register: format!("{:?}", compare.op1_register()).to_ascii_lowercase(),
                    upper_bound: proof.value,
                    definition_addresses: proof.definition_addresses,
                }),
            )
        }
        None => return None,
    };
    let mut state = facts.at(format, block, block.instructions.len() - 2)?;
    let mut assumptions = Vec::new();
    let mut alternate_guard_address = None;
    if prospero {
        // Clang can duplicate the compare, with JA leaving the dispatch and
        // JBE entering it. The two admitted paths must agree on the incoming
        // register facts used to evaluate the same table.
        for predecessor in graph.blocks.iter().filter(|candidate| {
            candidate.start != block.start && candidate.successors.contains(&fallthrough)
        }) {
            let [.., other_compare, other_branch] = predecessor.instructions.as_slice() else {
                return None;
            };
            let other_jump = decode_any(other_branch)?;
            if alternate_guard_address.is_some()
                || other_compare.bytes != compare_record.bytes
                || other_compare
                    .address
                    .checked_add(u64::from(other_compare.size))
                    != Some(other_jump.ip())
                || !matches!(other_jump.code(), Code::Jbe_rel8_64 | Code::Jbe_rel32_64)
                || other_jump.near_branch_target() != fallthrough
                || other_jump.next_ip() != default_address
            {
                return None;
            }
            let other = facts.at(format, predecessor, predecessor.instructions.len() - 2)?;
            for (fact, incoming) in state.iter_mut().zip(other) {
                *fact = fact.meet(incoming);
            }
            alternate_guard_address = Some(other_jump.ip());
        }
    }
    let mut registers = [Abstract::Unknown; 16];
    for (index, fact) in state.iter().enumerate() {
        if let Fact::Address { address, assumed } = fact {
            registers[index] = Abstract::Constant(*address);
            if *assumed {
                assumptions.push(index);
            }
        }
    }
    if let Selector::Register { index, bits } = selector {
        registers[index] = match state[index] {
            Fact::Narrow {
                bits: narrow,
                assumed,
            } if narrow <= bits => {
                if assumed {
                    assumptions.push(index);
                }
                Abstract::Index
            }
            Fact::SignExtended32 { assumed }
                if bits == 32
                    && count <= 1 << 31
                    && !facts.unknown_interior_call_path
                    && !facts.interior_call_paths.contains(&block.start)
                    && !facts.interior_call_paths.contains(&dispatch.start) =>
            {
                // The unsigned CMP/JA excludes every low DWORD with bit 31
                // set, so the earlier sign extension leaves the upper bits zero.
                if assumed {
                    assumptions.push(index);
                }
                Abstract::Index
            }
            _ if bits == 64 => Abstract::Index,
            _ => Abstract::Low(bits),
        };
    }
    let EvaluatedDispatch {
        jump,
        table_address,
        row_bytes,
        signed,
        base,
        remap_address,
    } = {
        // The dispatch reloads the selector from the spill slot, not from
        // anything the subtraction read.
        let source = spill.as_ref().unwrap_or(&compare);
        // The unoptimized forms are tried only where the others find no
        // table, so that every table they find is found as before.
        evaluate_dispatch(
            dispatch, source, selector, count, registers, pe_profile, false,
        )
        .or_else(|| {
            unoptimized
                .then(|| {
                    evaluate_dispatch(
                        dispatch, source, selector, count, registers, pe_profile, true,
                    )
                })
                .flatten()
        })?
    };
    let dispatch_end = jump.next_ip();
    let guarded_start = compare.ip();
    let valid_destination = |address: u64| {
        !(guarded_start..dispatch_end).contains(&address) && image.is_executable_address(address)
    };
    if !valid_destination(default_address) || table_address % u64::from(row_bytes) != 0 {
        return None;
    }
    let width = usize::from(row_bytes);
    let len = count as usize * width;
    let remap = match remap_address {
        Some(address) => Some(super::remap::read(image, address, count, table_address)?),
        None => None,
    };
    let data_spans = match (remap_address, &remap) {
        (Some(address), Some(remap)) => Some([
            address..address.checked_add(count)?,
            table_address..table_address.checked_add(remap.target_rows.len() as u64)?,
        ]),
        _ => None,
    };
    if let Some(spans) = &data_spans
        && (facts.interior_call_paths.contains(&block.start)
            || facts.interior_call_paths.contains(&dispatch.start)
            || facts.unknown_interior_call_path
            || graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .any(|instruction| {
                    spans.iter().any(|span| {
                        instruction.address < span.end
                            && span.start
                                < instruction
                                    .address
                                    .saturating_add(u64::from(instruction.size))
                    })
                }))
    {
        return None;
    }
    let outside_data = |address| {
        data_spans
            .as_ref()
            .is_none_or(|spans| spans.iter().all(|span| !span.contains(&address)))
    };
    if !outside_data(default_address) {
        return None;
    }
    let (table_file_offset, bytes) = if let Some(remap) = &remap {
        (remap.target_file_offset, Vec::new())
    } else if prospero {
        if row_bytes != 4 || !signed || base != Some(table_address) || selector == Selector::Memory
        {
            return None;
        }
        image
            .read_prospero_dispatch_table(table_address, len)
            .ok()?
    } else {
        image.read_static_dispatch_table(table_address, len).ok()?
    };
    let mut entries = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let mapped_row;
        let (slot, row) = if let Some(remap) = &remap {
            let (slot, raw) = remap.target_row(index)?;
            mapped_row = raw;
            (usize::from(slot), &mapped_row[..])
        } else {
            (index, bytes.get(index * width..(index + 1) * width)?)
        };
        let target_address = match (row_bytes, base) {
            (4, Some(base)) => {
                let word = u32::from_le_bytes(row.try_into().ok()?);
                if signed {
                    base.checked_add_signed(i64::from(word as i32))?
                } else {
                    base.checked_add(u64::from(word))?
                }
            }
            (8, None) => u64::from_le_bytes(row.try_into().ok()?),
            _ => return None,
        };
        if !valid_destination(target_address) || !outside_data(target_address) {
            return None;
        }
        let offset = (slot * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(offset)?,
            file_offset: table_file_offset.checked_add(offset)?,
            bytes: crate::analysis::hex(&row),
            target_address,
        });
    }
    let index_remap = remap_address
        .zip(remap)
        .map(|(address, remap)| IndexRemapEvidence {
            address,
            file_offset: remap.remap_file_offset,
            bytes: crate::analysis::hex(&remap.remap_bytes),
        });
    let encoding = table_encoding(row_bytes, signed, base, table_address);
    let mut notes = Vec::new();
    assumptions.sort_unstable();
    assumptions.dedup();
    for index in assumptions {
        notes.push(format!(
            "{} keeps its value across a call, as the {} calling convention requires",
            REGISTER_NAMES[index],
            if format == "pe" {
                "Microsoft x64"
            } else {
                "System V AMD64"
            }
        ));
    }
    if prospero {
        notes.push(
            "Prospero table bytes are invariant under the validated static fixup map".to_owned(),
        );
    }
    if spill.is_some() {
        notes.push(
            "the frame slot the guard's block stored the selector to holds it when the \
             dispatch reloads it"
                .to_owned(),
        );
    } else if selector == Selector::Memory {
        notes.push(
            "the compared memory operand holds the same value when the dispatch reloads it"
                .to_owned(),
        );
    }
    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: guarded_start.checked_add(1)?,
        compare_address: guarded_start,
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: selector_name,
            guard_address: branch.ip(),
            alternate_guard_address,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: base.filter(|base| *base != table_address),
            index_remap,
            selector_proof,
            entries,
            assumptions: notes,
        },
    })
}

/// A dispatch whose selector is bounded by masking it to its low bits, with
/// no guard. For a switch whose cases cover every value of `x & (2^k - 1)`,
/// Clang keeps only the mask and the table read (PE x64, issue #16):
///
/// ```text
/// and    ecx, 7
/// lea    rdx, [rip + T]
/// movsxd rcx, dword ptr [rdx + rcx*4]
/// add    rcx, rdx
/// jmp    rcx
/// ```
///
/// An AND with an immediate writes the whole 64-bit register, at 32 bits
/// too (a 32-bit destination zero-extends, Intel SDM volume 1, section
/// 3.4.1.1), so with a mask of the low `k` bits (`k` from 1 to 9) the
/// register holds one of `0 ..= 2^k - 1` whatever it held before, and the
/// table has a row for each. The instructions from the AND to the jump, all
/// in `block`, are read as a guarded dispatch's are, with the function's
/// register facts at the AND; the caller verifies that nothing enters them
/// but through the AND. The evidence names the AND as the guard and has no
/// default: every value the AND leaves has its row.
pub(super) fn infer_masked(
    image: &Image,
    facts: &impl Deref<Target = Facts>,
    block: &crate::analysis::Block,
    pe_profile: PeSwitchProfile,
    scheduled: bool,
) -> Option<Dispatch> {
    let format = image.info.format.as_str();
    let last = block.instructions.len().checked_sub(1)?;
    if block.instructions[last].flow != "indirect_branch"
        || facts.unknown_interior_call_path
        || facts.interior_call_paths.contains(&block.start)
    {
        return None;
    }
    // Clang can schedule dozens of loads/spills between ADD and JMP. Bound
    // the extra search to masked PE dispatches, not every guarded block.
    let window = if scheduled {
        64
    } else {
        MAX_DISPATCH_INSTRUCTIONS
    };
    (last.saturating_sub(window)..last)
        .rev()
        .find_map(|position| {
            let record = &block.instructions[position];
            let mask = decode_any(record).filter(|_| plain(record))?;
            let count = masked_count(&mask)?;
            masked_dispatch(
                image, facts, format, block, position, &mask, count, pe_profile, scheduled,
            )
        })
}

/// The number of values `and r32, imm` or `and r64, imm` leaves in its
/// register when the immediate is a mask of the low bits that a table of
/// at most `MAX_ENTRIES` rows covers.
fn masked_count(instruction: &Instruction) -> Option<u64> {
    if !matches!(
        instruction.code(),
        Code::And_rm32_imm8
            | Code::And_rm32_imm32
            | Code::And_EAX_imm32
            | Code::And_rm64_imm8
            | Code::And_rm64_imm32
            | Code::And_RAX_imm32
    ) || instruction.op0_kind() != OpKind::Register
    {
        return None;
    }
    let mask = match instruction.op1_kind() {
        OpKind::Immediate8to32 => u64::from(instruction.immediate8to32() as u32),
        OpKind::Immediate32 => u64::from(instruction.immediate32()),
        OpKind::Immediate8to64 => instruction.immediate8to64() as u64,
        OpKind::Immediate32to64 => instruction.immediate32to64() as u64,
        _ => return None,
    };
    let count = mask.checked_add(1)?;
    (count.is_power_of_two() && (2..=MAX_ENTRIES).contains(&count)).then_some(count)
}

/// The table behind the mask at `position` of `block`, if the rest of the
/// block reads it.
#[allow(clippy::too_many_arguments)]
fn masked_dispatch(
    image: &Image,
    facts: &Facts,
    format: &str,
    block: &crate::analysis::Block,
    position: usize,
    mask: &Instruction,
    count: u64,
    pe_profile: PeSwitchProfile,
    scheduled: bool,
) -> Option<Dispatch> {
    let selector = mask.op0_register();
    let index = gpr(selector)?;
    let state = facts.at(format, block, position)?;
    let mut registers = [Abstract::Unknown; 16];
    let mut assumptions = Vec::new();
    for (register, fact) in state.iter().enumerate() {
        if let Fact::Address { address, assumed } = fact {
            registers[register] = Abstract::Constant(*address);
            if *assumed {
                assumptions.push(register);
            }
        }
    }
    // The mask writes the whole register: nothing it held before counts.
    registers[index] = Abstract::Index;
    assumptions.retain(|&register| register != index);
    let EvaluatedDispatch {
        jump,
        table_address,
        row_bytes,
        signed,
        base,
        remap_address,
    } = evaluate_records(
        mask.next_ip(),
        block.instructions.get(position + 1..)?,
        mask,
        Selector::Register { index, bits: 64 },
        count,
        registers,
        pe_profile,
        false,
        scheduled,
    )?;
    if remap_address.is_some() || table_address % u64::from(row_bytes) != 0 {
        return None;
    }
    let masked_start = mask.ip();
    let dispatch_end = jump.next_ip();
    let valid_destination = |address: u64| {
        !(masked_start..dispatch_end).contains(&address) && image.is_executable_address(address)
    };
    let width = usize::from(row_bytes);
    let (table_file_offset, bytes) = image
        .read_static_dispatch_table(table_address, count as usize * width)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (row_index, row) in bytes.chunks_exact(width).enumerate() {
        let target_address = match (row_bytes, base) {
            (4, Some(base)) => {
                let word = u32::from_le_bytes(row.try_into().ok()?);
                if signed {
                    base.checked_add_signed(i64::from(word as i32))?
                } else {
                    base.checked_add(u64::from(word))?
                }
            }
            (8, None) => u64::from_le_bytes(row.try_into().ok()?),
            _ => return None,
        };
        if !valid_destination(target_address) {
            return None;
        }
        let offset = (row_index * width) as u64;
        entries.push(JumpTableEntry {
            index: row_index as u32,
            entry_address: table_address.checked_add(offset)?,
            file_offset: table_file_offset.checked_add(offset)?,
            bytes: crate::analysis::hex(&row),
            target_address,
        });
    }
    if entries.len() as u64 != count {
        return None;
    }
    let notes = assumptions
        .into_iter()
        .map(|register| {
            format!(
                "{} keeps its value across a call, as the {} calling convention requires",
                REGISTER_NAMES[register],
                if format == "pe" {
                    "Microsoft x64"
                } else {
                    "System V AMD64"
                }
            )
        })
        .collect();
    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: masked_start.checked_add(1)?,
        compare_address: masked_start,
        evidence: JumpTableEvidence {
            encoding: table_encoding(row_bytes, signed, base, table_address).to_owned(),
            selector: format!("{selector:?}").to_ascii_lowercase(),
            guard_address: masked_start,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: None,
            table_address,
            table_file_offset,
            target_base: base.filter(|base| *base != table_address),
            index_remap: None,
            selector_proof: None,
            entries,
            assumptions: notes,
        },
    })
}

/// The store that keeps Clang's unoptimized selector for its dispatch. Clang
/// without optimization guards a table with `sub r32, imm` and `ja`, which
/// tests the register's value before the subtraction as `cmp` would, and
/// reads the selector back from a frame slot it stored earlier in the
/// guard's block:
///
/// ```text
/// mov ecx, eax                 ; rcx = the selector, zero-extended
/// mov qword ptr [rbp-0x10], rcx
/// sub eax, 6
/// ja default
/// mov rax, qword ptr [rbp-0x10]
/// ```
///
/// or, for a selector loaded at 32 bits, `mov rax, ...` stored and
/// subtracted whole (`mov qword ptr [rbp-0x10], rax`, `sub rax, 6`).
///
/// `before` is the guard's block ahead of the subtraction and `register`
/// the subtracted register. The slot holds the selector when nothing after
/// the store writes memory, the slot's base register or `register`, or
/// calls out, and the stored register is `register` itself (64 bits), or
/// was last written by a 32-bit copy of `register` or, being `register`'s
/// own, by any write of its 32-bit half (both zero-extend), with nothing
/// writing `register` from there to the subtraction.
fn spilled_selector(before: &[InstructionRecord], register: Register) -> Option<Instruction> {
    if !matches!(register.size(), 4 | 8) {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    // Full registers written after the instruction being looked at.
    let mut written: Vec<Register> = Vec::new();
    let mut store: Option<Instruction> = None;
    for record in before.iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") || !plain(record) {
            return None;
        }
        let instruction = decode_any(record)?;
        let info = factory.info(&instruction);
        let writes: Vec<Register> = info
            .used_registers()
            .iter()
            .filter(|used| {
                !matches!(
                    used.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                )
            })
            .map(|used| used.register().full_register())
            .collect();
        match store {
            None if instruction.code() == Code::Mov_rm64_r64
                && instruction.op0_kind() == OpKind::Memory
                && instruction.op1_kind() == OpKind::Register
                && matches!(instruction.memory_base(), Register::RBP | Register::RSP)
                && instruction.memory_index() == Register::None
                && instruction.segment_prefix() == Register::None
                && !written.contains(&instruction.memory_base())
                && !written.contains(&register.full_register()) =>
            {
                // A 64-bit subtraction tests the stored register whole.
                if register.size() == 8 {
                    return (instruction.op1_register() == register).then_some(instruction);
                }
                store = Some(instruction);
            }
            None => {
                let writes_memory = info.used_memory().iter().any(|used| {
                    !matches!(
                        used.access(),
                        OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
                    )
                });
                if writes_memory {
                    return None;
                }
            }
            Some(stored) => {
                let source = stored.op1_register();
                if writes.contains(&source) {
                    // The last write of the stored register before the store.
                    let writes_low_half = instruction.op0_kind() == OpKind::Register
                        && instruction.op0_register().size() == 4
                        && instruction.op0_register().full_register() == source
                        && matches!(info.op0_access(), OpAccess::Write | OpAccess::ReadWrite);
                    let copies =
                        matches!(instruction.code(), Code::Mov_r32_rm32 | Code::Mov_rm32_r32)
                            && instruction.op1_kind() == OpKind::Register
                            && instruction.op1_register() == register;
                    let own = source == register.full_register();
                    return (writes_low_half
                        && (copies || own)
                        && !written.contains(&register.full_register()))
                    .then_some(stored);
                }
            }
        }
        written.extend(writes);
    }
    None
}

fn guarded_count(compare: &Instruction) -> Option<u64> {
    let limit = match compare.op1_kind() {
        OpKind::Immediate8 => u64::from(compare.immediate8()),
        OpKind::Immediate16 => u64::from(compare.immediate16()),
        OpKind::Immediate32 => u64::from(compare.immediate32()),
        OpKind::Immediate8to16 => u64::from(compare.immediate8to16() as u16),
        OpKind::Immediate8to32 => u64::from(compare.immediate8to32() as u32),
        OpKind::Immediate8to64 => compare.immediate8to64() as u64,
        OpKind::Immediate32to64 => compare.immediate32to64() as u64,
        _ => return None,
    };
    limit.checked_add(1).filter(|count| *count <= MAX_ENTRIES)
}

struct EvaluatedDispatch {
    jump: Instruction,
    table_address: u64,
    row_bytes: u8,
    signed: bool,
    base: Option<u64>,
    remap_address: Option<u64>,
}

fn evaluate_dispatch(
    dispatch: &crate::analysis::Block,
    compare: &Instruction,
    selector: Selector,
    count: u64,
    registers: [Abstract; 16],
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
) -> Option<EvaluatedDispatch> {
    evaluate_records(
        dispatch.start,
        &dispatch.instructions,
        compare,
        selector,
        count,
        registers,
        pe_profile,
        unoptimized,
        false,
    )
}

/// [`evaluate_dispatch`] over the contiguous `records` from `start` to the
/// jump that ends them.
#[allow(clippy::too_many_arguments)]
fn evaluate_records(
    start: u64,
    records: &[InstructionRecord],
    compare: &Instruction,
    selector: Selector,
    count: u64,
    mut registers: [Abstract; 16],
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
    scheduled: bool,
) -> Option<EvaluatedDispatch> {
    let mut expected = start;
    let [setup @ .., jump_record] = records else {
        return None;
    };
    let jump = super::decode_jump(jump_record)?;
    let target =
        if scheduled && jump.code() == Code::Jmp_rm64 && jump.op0_kind() == OpKind::Register {
            gpr(jump.op0_register())
        } else {
            None
        };
    let mut effects = None;
    for (position, record) in setup.iter().enumerate() {
        if record.address != expected {
            return None;
        }
        let instruction = decode_any(record)?;
        expected = instruction.next_ip();
        if instruction.flow_control() != FlowControl::Next {
            return None;
        }
        // A decoded multi-byte NOP has no register or memory effect even
        // when the compiler pads it with repeated operand-size prefixes.
        if pe_profile == PeSwitchProfile::Bounds
            && instruction.mnemonic() == iced_x86::Mnemonic::Nop
        {
            continue;
        }
        if !plain(record) {
            return None;
        }
        // Once the final register holds a proved address, the selector and
        // base are dead. Only the jump register must survive to the branch.
        // Include implicit, partial and conditional writes to any alias.
        if let Some(target) = target
            && matches!(registers[target], Abstract::Target { .. })
        {
            let effects = effects.get_or_insert_with(InstructionInfoFactory::new);
            if effects
                .info(&instruction)
                .used_registers()
                .iter()
                .any(|used| {
                    gpr(used.register()) == Some(target)
                        && !matches!(
                            used.access(),
                            OpAccess::Read | OpAccess::CondRead | OpAccess::None
                        )
                })
            {
                return None;
            }
            continue;
        }
        step(
            &instruction,
            compare,
            selector,
            position,
            count,
            pe_profile,
            unoptimized,
            &mut registers,
        )?;
    }
    if jump_record.address != expected {
        return None;
    }
    let (table_address, row_bytes, signed, base, remap_address) = match jump.code() {
        Code::Jmp_rm64 if jump.op0_kind() == OpKind::Register => {
            match registers[gpr(jump.op0_register())?] {
                Abstract::Target {
                    table: at,
                    base,
                    signed,
                    remap_address,
                } => (at, 4_u8, signed, Some(base), remap_address),
                Abstract::Row {
                    table: at,
                    bytes: 8,
                    ..
                } => (at, 8, false, None, None),
                _ => return None,
            }
        }
        Code::Jmp_rm64 if jump.op0_kind() == OpKind::Memory => {
            let (at, bytes, None) = row_address(&jump, &registers, unoptimized)? else {
                return None;
            };
            if bytes != 8 || jump.memory_size().size() != 8 {
                return None;
            }
            (at, 8, false, None, None)
        }
        _ => return None,
    };
    Some(EvaluatedDispatch {
        jump,
        table_address,
        row_bytes,
        signed,
        base,
        remap_address,
    })
}

fn table_encoding(
    row_bytes: u8,
    signed: bool,
    base: Option<u64>,
    table_address: u64,
) -> &'static str {
    match (row_bytes, signed, base) {
        (8, _, _) => "x86_64_absolute_u64",
        (_, true, Some(base)) if base == table_address => "x86_64_rip_relative_i32",
        (_, true, _) => "x86_64_base_relative_i32",
        (_, false, _) => "x86_64_base_relative_u32",
    }
}

/// A secondary guard bounds only the selector. Prove that the dispatch
/// still reaches the same immutable table without relying on any other
/// register values or unguarded high bits from its primary predecessor.
pub(super) fn replay_from_guard(graph: &FunctionGraph, table: &Dispatch) -> Option<()> {
    let primary = graph.blocks.iter().find(|block| {
        block
            .instructions
            .last()
            .is_some_and(|record| record.address == table.evidence.guard_address)
    })?;
    let [.., cmp, branch] = primary.instructions.as_slice() else {
        return None;
    };
    let compare = decode_any(cmp)?;
    let guard = decode_any(branch)?;
    if compare.ip() != table.compare_address
        || compare.next_ip() != guard.ip()
        || !plain(cmp)
        || compare.mnemonic() != iced_x86::Mnemonic::Cmp
        || compare.op0_kind() != OpKind::Register
        || !matches!(guard.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
        || Some(guard.near_branch_target()) != table.evidence.default_address
    {
        return None;
    }
    let count = guarded_count(&compare)?;
    if count as usize != table.evidence.entries.len() {
        return None;
    }
    let block = graph
        .blocks
        .iter()
        .find(|block| block.start == guard.next_ip())?;
    if block.instructions.len() > MAX_DISPATCH_INSTRUCTIONS {
        return None;
    }
    let register = compare.op0_register();
    if register_is_high_byte(register) {
        return None;
    }
    let index = gpr(register)?;
    let bits = (register.size() * 8) as u8;
    let mut registers = [Abstract::Unknown; 16];
    registers[index] = if bits == 64 {
        Abstract::Index
    } else {
        Abstract::Low(bits)
    };
    let EvaluatedDispatch {
        jump,
        table_address: address,
        row_bytes: width,
        signed,
        base,
        remap_address,
    } = evaluate_dispatch(
        block,
        &compare,
        Selector::Register { index, bits },
        count,
        registers,
        if table.evidence.index_remap.is_some() {
            PeSwitchProfile::Remapped
        } else {
            PeSwitchProfile::Original
        },
        false,
    )?;
    (jump.ip() == table.jump_address
        && address == table.evidence.table_address
        && remap_address
            == table
                .evidence
                .index_remap
                .as_ref()
                .map(|evidence| evidence.address)
        && table_encoding(width, signed, base, address) == table.evidence.encoding
        && base.filter(|base| *base != address) == table.evidence.target_base)
        .then_some(())
}

const REGISTER_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn register_is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::BH | Register::CH | Register::DH
    )
}

/// Whether the record has no prefix other than REX, the operand-size prefix
/// of a 16-bit operation (66) or a CET notrack (3E): segment overrides and
/// address-size prefixes change addressing, and lock and repeat prefixes
/// change the operation.
fn plain(record: &InstructionRecord) -> bool {
    let Some((bytes, size)) = super::record_bytes(record) else {
        return false;
    };
    let bytes = &bytes[..size];
    let rest = bytes
        .strip_prefix(&[0x3e])
        .or_else(|| bytes.strip_prefix(&[0x66]))
        .unwrap_or(bytes);
    super::plain_prefixes(rest)
}

/// The table address and row size of a memory operand indexed by the
/// guarded selector: `[base + index*scale + disp]` with a constant base or
/// none. With `unoptimized`, also a row address formed in registers
/// ([`unoptimized_row_address`]).
fn row_address(
    instruction: &Instruction,
    registers: &[Abstract; 16],
    unoptimized: bool,
) -> Option<(u64, u8, Option<u64>)> {
    // A DS override (the CET notrack prefix) addresses the flat segment.
    if instruction.is_ip_rel_memory_operand()
        || !matches!(instruction.segment_prefix(), Register::None | Register::DS)
    {
        return None;
    }
    if unoptimized && let Some((address, scale)) = unoptimized_row_address(instruction, registers) {
        return Some((address, scale, None));
    }
    let index = gpr(instruction.memory_index())?;
    if instruction.memory_index().size() != 8 {
        return None;
    }
    let remap_address = match registers[index] {
        Abstract::Index => None,
        Abstract::RemappedIndex(address) => Some(address),
        _ => return None,
    };
    let base = match instruction.memory_base() {
        Register::None => 0,
        register => match registers[gpr(register)?] {
            Abstract::Constant(value) if register.size() == 8 => value,
            _ => return None,
        },
    };
    let displacement = instruction.memory_displacement64();
    let address = base.wrapping_add(displacement);
    let scale = instruction.memory_index_scale();
    Some((address, scale as u8, remap_address))
}

/// The row a memory operand addresses through a register that holds a row
/// address ([`Abstract::RowAddress`]): `[r + disp]`, or `[r + c*1 + disp]`
/// and `[c + r*1 + disp]` where `c` holds a constant. Only the unoptimized
/// forms make row addresses.
fn unoptimized_row_address(
    instruction: &Instruction,
    registers: &[Abstract; 16],
) -> Option<(u64, u8)> {
    let value = |register: Register| match register {
        Register::None => Some(Abstract::Constant(0)),
        register if register.size() == 8 => gpr(register).map(|index| registers[index]),
        _ => None,
    };
    if instruction.memory_index() != Register::None && instruction.memory_index_scale() != 1 {
        return None;
    }
    let (table, scale, offset) = match (
        value(instruction.memory_base())?,
        value(instruction.memory_index())?,
    ) {
        (Abstract::RowAddress { table, scale }, Abstract::Constant(offset))
        | (Abstract::Constant(offset), Abstract::RowAddress { table, scale }) => {
            (table, scale, offset)
        }
        _ => return None,
    };
    let address = table
        .wrapping_add(offset)
        .wrapping_add(instruction.memory_displacement64());
    Some((address, scale))
}

/// Apply one dispatch instruction to the abstract registers. `None` when
/// the instruction does something this recovery does not follow.
fn step(
    instruction: &Instruction,
    compare: &Instruction,
    selector: Selector,
    position: usize,
    count: u64,
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
    registers: &mut [Abstract; 16],
) -> Option<()> {
    let destination = |instruction: &Instruction| {
        (instruction.op0_kind() == OpKind::Register)
            .then(|| gpr(instruction.op0_register()))
            .flatten()
    };
    // AH, BH, CH and DH are bits 15:8 of their register, not its low byte:
    // they never carry the low bits of a tracked value.
    let source = |registers: &[Abstract; 16]| {
        (instruction.op1_kind() == OpKind::Register
            && !register_is_high_byte(instruction.op1_register()))
        .then(|| gpr(instruction.op1_register()).map(|index| registers[index]))
        .flatten()
    };
    let reload = |bits: u32| {
        // The selector reloaded from the compared operand, before
        // anything else can write it.
        selector == Selector::Memory
            && position == 0
            && instruction.op1_kind() == OpKind::Memory
            && compare.op0_kind() == OpKind::Memory
            && instruction.memory_base() == compare.memory_base()
            && instruction.memory_index() == compare.memory_index()
            && instruction.memory_index_scale() == compare.memory_index_scale()
            && instruction.memory_displacement64() == compare.memory_displacement64()
            && instruction.segment_prefix() == compare.segment_prefix()
            && compare.memory_size().size() as u32 * 8 == bits
            && instruction
                .memory_base()
                .full_register()
                .ne(&instruction.op0_register().full_register())
    };
    let index_of = |value: Option<Abstract>, bits: u8| match value {
        Some(Abstract::Index) => true,
        Some(Abstract::Low(low)) => low == bits,
        _ => false,
    };
    let result = match instruction.code() {
        Code::Mov_r32_rm32 | Code::Mov_rm32_r32 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 32).then_some(Abstract::Index)
        }
        Code::Mov_r32_rm32 if reload(32) => Some(Abstract::Index),
        Code::Movzx_r32_rm8 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 8).then_some(Abstract::Index)
        }
        Code::Movzx_r32_rm8 if reload(8) => Some(Abstract::Index),
        Code::Movzx_r32_rm8
            if pe_profile >= PeSwitchProfile::Remapped
                && instruction.op1_kind() == OpKind::Memory =>
        {
            row_address(instruction, registers, false).and_then(|(address, scale, remap)| {
                (scale == 1 && remap.is_none()).then_some(Abstract::RemappedIndex(address))
            })
        }
        Code::Movzx_r32_rm16 if reload(16) => Some(Abstract::Index),
        Code::Movzx_r32_rm16 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 16).then_some(Abstract::Index)
        }
        // A sign extension of a value the unsigned guard keeps below 2^31
        // is its zero extension.
        Code::Movsxd_r64_rm32 if instruction.op1_kind() == OpKind::Register => {
            (count <= 1 << 31 && index_of(source(registers), 32)).then_some(Abstract::Index)
        }
        Code::Movsx_r64_rm16 | Code::Movsx_r32_rm16
            if instruction.op1_kind() == OpKind::Register =>
        {
            (count <= 1 << 15 && index_of(source(registers), 16)).then_some(Abstract::Index)
        }
        Code::Movsx_r64_rm8 | Code::Movsx_r32_rm8 if instruction.op1_kind() == OpKind::Register => {
            (count <= 1 << 7 && index_of(source(registers), 8)).then_some(Abstract::Index)
        }
        // CDQE of a 32-bit row MOV read (zero-extended into RAX) is that
        // row sign-extended, as MOVSXD would have read it.
        Code::Cdqe
            if unoptimized
                && matches!(
                    registers[0],
                    Abstract::Row {
                        bytes: 4,
                        signed: false,
                        remap_address: None,
                        ..
                    }
                ) =>
        {
            let Abstract::Row { table, .. } = registers[0] else {
                return None;
            };
            Some(Abstract::Row {
                table,
                bytes: 4,
                signed: true,
                remap_address: None,
            })
        }
        Code::Cdqe => {
            (count <= 1 << 31 && index_of(Some(registers[0]), 32)).then_some(Abstract::Index)
        }
        Code::Lea_r64_m if instruction.is_ip_rel_memory_operand() => {
            Some(Abstract::Constant(instruction.ip_rel_memory_address()))
        }
        // The guarded selector scaled to a row offset: `lea r, [idx*s]`
        // with no base and no displacement. The guard keeps the selector
        // below 512, so the product is exact.
        Code::Lea_r64_m
            if unoptimized
                && instruction.memory_base() == Register::None
                && instruction.memory_index().size() == 8
                && instruction.memory_displacement64() == 0
                && matches!(instruction.memory_index_scale(), 2 | 4 | 8) =>
        {
            matches!(registers[gpr(instruction.memory_index())?], Abstract::Index).then_some(
                Abstract::RowAddress {
                    table: 0,
                    scale: instruction.memory_index_scale() as u8,
                },
            )
        }
        // The same by a shift of 1 to 3 bits. A 32-bit shift of the
        // selector's low half is exact and zero-extends; a 64-bit shift
        // needs the whole register to be the selector.
        Code::Shl_rm64_imm8 | Code::Shl_rm32_imm8 | Code::Shl_rm64_1 | Code::Shl_rm32_1
            if unoptimized && instruction.op0_kind() == OpKind::Register =>
        {
            let shift = match instruction.code() {
                Code::Shl_rm64_1 | Code::Shl_rm32_1 => 1,
                _ => instruction.immediate8(),
            };
            let value = Some(registers[destination(instruction)?]);
            let selector = if instruction.op0_register().size() == 8 {
                value == Some(Abstract::Index)
            } else {
                index_of(value, 32)
            };
            (selector && (1..=3).contains(&shift)).then(|| Abstract::RowAddress {
                table: 0,
                scale: 1 << shift,
            })
        }
        // A table address added to a row offset.
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
            if unoptimized && instruction.op0_kind() == OpKind::Register =>
        {
            match registers[destination(instruction)?] {
                Abstract::RowAddress { table, scale } => Some(Abstract::RowAddress {
                    table: table.wrapping_add(instruction.immediate(1)),
                    scale,
                }),
                _ => None,
            }
        }
        // A 64-bit selector reloaded from the compared operand.
        Code::Mov_r64_rm64 if unoptimized && reload(64) => Some(Abstract::Index),
        // A load of a table row. Any other load (a spill reloaded between
        // the guard and the jump, `mov r10, [rbp-0x60]`) is no row: it is
        // judged below like any other instruction, by what it writes.
        Code::Movsxd_r64_rm32 | Code::Mov_r32_rm32 | Code::Mov_r64_rm64
            if instruction.op1_kind() == OpKind::Memory =>
        {
            let bytes = if instruction.code() == Code::Mov_r64_rm64 {
                8
            } else {
                4
            };
            row_address(instruction, registers, unoptimized)
                .filter(|&(_, scale, remap)| {
                    scale == bytes && (remap.is_none() || instruction.code() == Code::Mov_r32_rm32)
                })
                .map(|(table, _, remap_address)| Abstract::Row {
                    table,
                    bytes,
                    signed: instruction.code() == Code::Movsxd_r64_rm32,
                    remap_address,
                })
        }
        Code::Add_r64_rm64 | Code::Add_rm64_r64 if instruction.op1_kind() == OpKind::Register => {
            let target = registers[destination(instruction)?];
            let other = source(registers)?;
            match (target, other) {
                (
                    Abstract::Row {
                        table,
                        bytes: 4,
                        signed,
                        remap_address,
                    },
                    Abstract::Constant(base),
                )
                | (
                    Abstract::Constant(base),
                    Abstract::Row {
                        table,
                        bytes: 4,
                        signed,
                        remap_address,
                    },
                ) => Some(Abstract::Target {
                    table,
                    base,
                    signed,
                    remap_address,
                }),
                (Abstract::RowAddress { table, scale }, Abstract::Constant(base))
                | (Abstract::Constant(base), Abstract::RowAddress { table, scale })
                    if unoptimized =>
                {
                    Some(Abstract::RowAddress {
                        table: table.wrapping_add(base),
                        scale,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    };
    match result {
        // CDQE names RAX implicitly.
        Some(value) if instruction.code() == Code::Cdqe => registers[0] = value,
        Some(value) => registers[destination(instruction)?] = value,
        None => {
            // Anything else may run in the dispatch block as long as it
            // writes no register this recovery follows and no flags-only
            // trick changes the path: clear what it writes.
            let mut factory = InstructionInfoFactory::new();
            let info = factory.info(instruction);
            for used in info.used_registers() {
                if matches!(
                    used.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                ) {
                    continue;
                }
                if let Some(index) = gpr(used.register()) {
                    if !matches!(registers[index], Abstract::Unknown) {
                        return None;
                    }
                }
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};

    fn record(address: u64, bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    /// `op r32/r64, ...` with register `n` as both operands: REX (with W for
    /// 64-bit), the opcode bytes and a register-direct ModRM (Intel SDM
    /// volume 2, sections 2.1.5 and 2.2.1).
    fn same_register(n: u8, wide: bool, opcode: &[u8]) -> Vec<u8> {
        let high = n >> 3;
        let mut bytes = vec![0x40 | (u8::from(wide) << 3) | (high << 2) | high];
        bytes.extend_from_slice(opcode);
        bytes.push(0xc0 | ((n & 7) << 3) | (n & 7));
        bytes
    }

    #[test]
    fn an_unknown_entry_is_reached_without_allocating_register_states() {
        let unknown = [Fact::Unknown; 16];
        let mut entries = EntryStates::new(3);
        entries.set(0, unknown);
        entries.set(1, unknown);
        entries.set(0, unknown);
        assert_eq!(entries.get(0), Some(&unknown));
        assert_eq!(entries.get(1), Some(&unknown));
        assert_eq!(entries.get(2), None);
        assert_eq!(entries.states.capacity(), 0);

        let mut known = unknown;
        known[15] = Fact::Address {
            address: 0,
            assumed: true,
        };
        entries.set(1, known);
        assert_eq!(entries.get(0), Some(&unknown));
        assert_eq!(entries.get(1), Some(&known));
        entries.set(1, unknown);
        assert_eq!(entries.get(1), Some(&unknown));
        entries.set(1, known);
        assert_eq!(entries.get(1), Some(&known));
        assert_eq!(entries.states.len(), 1);
        assert_eq!(entries.get(2), None);
    }

    #[test]
    fn sharing_requires_a_spare_state_index() {
        let marker = EntryStates::SHARED_UNKNOWN as usize;
        assert!(EntryStates::can_share(marker));
        assert!(!EntryStates::can_share(marker + 1));
        assert!(!EntryStates::can_share(usize::MAX));
    }

    #[test]
    fn an_unknown_loop_still_visits_its_successors() {
        // test edi, edi; jnz entry; jmp [rip]
        let code = [0x85, 0xff, 0x75, 0xfc, 0xff, 0x25, 0, 0, 0, 0];
        let graph = crate::analysis::test_x64_graph(&code, 0x1000, 0x1000);
        let facts = Facts::compute_for("pe", &graph, false, PeSwitchProfile::Bounds);
        assert_eq!(facts.entry_at(0x1000), Some([Fact::Unknown; 16]));
        assert_eq!(facts.entry_at(0x1004), Some([Fact::Unknown; 16]));
        assert_eq!(facts.entry.states.capacity(), 0);
    }

    #[test]
    fn a_loop_keeps_dominating_and_merged_facts_but_starts_with_unknown_registers() {
        let code = [
            0x0f, 0xb6, 0xd2, // movzx edx, dl
            0x85, 0xff, 0x75, 5, // test edi, edi; jnz word
            0x0f, 0xb6, 0xc0, 0xeb, 3, // movzx eax, al; jmp join
            0x0f, 0xb7, 0xc0, // word: movzx eax, ax
            0xeb, 0xef, // join: jmp entry
        ];
        let mut graph = crate::analysis::test_x64_graph(&code, 0x1000, 0x1000);
        assert_eq!(graph.blocks[0].successors.len(), 2);
        for _ in 0..2 {
            let facts = Facts::compute_for("elf", &graph, false, PeSwitchProfile::Original);
            assert_eq!(facts.entry_at(0x1000), Some([Fact::Unknown; 16]));
            let mut merged = [Fact::Unknown; 16];
            merged[0] = Fact::Narrow {
                bits: 16,
                assumed: false,
            };
            merged[2] = Fact::Narrow {
                bits: 8,
                assumed: false,
            };
            assert_eq!(facts.entry_at(0x100f), Some(merged));
            graph.blocks[0].successors.reverse();
        }
    }

    #[test]
    fn the_first_visit_past_the_bound_forgets_even_an_unchanged_register() {
        // The direct edge reaches the join first. Each subsequent path
        // weakens one register from 8 to 16 to 32 bits, never touching R10.
        let registers = [0, 1, 2, 3, 6, 7, 8, 9];
        for visits in [MAX_VISITS_PER_BLOCK, MAX_VISITS_PER_BLOCK + 1] {
            let mut graph = crate::analysis::test_x64_graph(&[0xc3], 0x1000, 0x1000);
            let mut instructions = Vec::new();
            for n in registers.into_iter().chain([10]) {
                let address = 0x1000 + instructions.len() as u64 * 4;
                instructions.push(record(address, &same_register(n, false, &[0x0f, 0xb6])));
            }
            graph.blocks[0].instructions = instructions;
            for i in 0..visits - 1 {
                let start = 0x2000 + i as u64 * 16;
                let opcode: &[u8] = if i % 2 == 0 { &[0x0f, 0xb7] } else { &[0x89] };
                let bytes = same_register(registers[i / 2], false, opcode);
                graph.blocks[0].successors.insert(0, start);
                graph.blocks.push(Block {
                    start,
                    instructions: vec![record(start, &bytes)],
                    successors: smallvec::smallvec![0x3000],
                });
            }
            graph.blocks[0].successors.push(0x3000);
            graph.blocks.push(Block {
                start: 0x3000,
                instructions: vec![record(0x3000, &[0xc3])],
                successors: Default::default(),
            });
            let facts = Facts::compute_for("elf", &graph, false, PeSwitchProfile::Original);
            let joined = facts.entry_at(0x3000).unwrap();
            if visits == MAX_VISITS_PER_BLOCK {
                assert_eq!(
                    joined[10],
                    Fact::Narrow {
                        bits: 8,
                        assumed: false
                    }
                );
            } else {
                assert_eq!(joined, [Fact::Unknown; 16]);
            }
        }
    }

    /// Across a call, System V AMD64 keeps RBX, RBP, RSP and R12 to R15
    /// (AMD64 psABI section 3.2.1, figure 3.4) and Microsoft x64 also RSI
    /// and RDI. Go's internal ABI (Go `abi-internal.md`, amd64 register
    /// table) keeps no general-purpose register a table base could live in,
    /// so a call the Go tables describe keeps nothing but RSP.
    #[test]
    fn calls_keep_only_what_their_convention_preserves() {
        let mut call = record(0x1000, &[0xe8, 0, 0, 0, 0]);
        call.flow = "call".into();
        let start = || {
            let mut state = [Fact::Unknown; 16];
            for (index, fact) in state.iter_mut().enumerate() {
                *fact = Fact::Address {
                    address: 0x5000 + index as u64,
                    assumed: false,
                };
            }
            state
        };
        let kept = |format: &str, call: &InstructionRecord| -> Vec<usize> {
            let mut state = start();
            transfer(format, call, &mut state, false, PeSwitchProfile::Original);
            (0..16)
                .filter(|&index| {
                    state[index]
                        == Fact::Address {
                            address: 0x5000 + index as u64,
                            assumed: true,
                        }
                })
                .collect()
        };
        assert_eq!(kept("elf", &call), [3, 4, 5, 12, 13, 14, 15]);
        assert_eq!(kept("pe", &call), [3, 4, 5, 6, 7, 12, 13, 14, 15]);
        call.go_call = Some(Box::new(crate::analysis::GoCallEvidence {
            layout: crate::go_pclntab::GoPclnLayout::Go120,
            caller_entry: 0x1000,
            caller_table_entry_file_offset: 0,
            callee: None,
            stack_callee: None,
            abi: None,
        }));
        assert_eq!(kept("elf", &call), [4]);
    }

    #[test]
    fn pe_selector_sign_extension_survives_only_a_preserving_path() {
        let save = record(0x1000, &[0x48, 0x63, 0xe8]); // movsxd rbp, eax
        let volatile = record(0x1003, &[0x48, 0x63, 0xc8]); // movsxd rcx, eax
        let mut call = record(0x1006, &[0xe8, 0, 0, 0, 0]);
        call.flow = "call".into();
        let clobber = record(0x100b, &[0x40, 0xb5, 1]); // mov bpl, 1
        let mut state = [Fact::Unknown; 16];
        transfer("pe", &save, &mut state, false, PeSwitchProfile::Original);
        assert_eq!(state[5], Fact::Unknown);
        transfer("pe", &save, &mut state, false, PeSwitchProfile::Reentry);
        transfer("pe", &volatile, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::SignExtended32 { assumed: false });
        assert_eq!(state[1], Fact::SignExtended32 { assumed: false });
        transfer("pe", &call, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::SignExtended32 { assumed: true });
        assert_eq!(state[1], Fact::Unknown);
        transfer("pe", &clobber, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::Unknown);
    }

    #[test]
    fn verified_full_width_register_moves_keep_the_table_base() {
        let saved = record(0x1000, &[0x4d, 0x89, 0xe5]); // mov r13, r12
        let restored = record(0x1003, &[0x4d, 0x89, 0xec]); // mov r12, r13
        let truncated = record(0x1006, &[0x45, 0x89, 0xec]); // mov r12d, r13d
        let base = Fact::Address {
            address: 0x1_0000_4320,
            assumed: true,
        };
        let mut state = [Fact::Unknown; 16];
        state[12] = base;
        transfer("elf", &saved, &mut state, false, PeSwitchProfile::Original);
        assert_eq!(state[13], Fact::Unknown);
        transfer("elf", &saved, &mut state, true, PeSwitchProfile::Original);
        assert_eq!(state[13], base);
        state[12] = Fact::Unknown;
        transfer(
            "elf",
            &restored,
            &mut state,
            true,
            PeSwitchProfile::Original,
        );
        assert_eq!(state[12], base);
        transfer(
            "elf",
            &truncated,
            &mut state,
            true,
            PeSwitchProfile::Original,
        );
        assert_eq!(
            state[12],
            Fact::Narrow {
                bits: 32,
                assumed: false
            }
        );
    }

    /// GNU tar 1.35 (`elf-x64-tar` at 0x4912e) reloads a spilled register
    /// between the guard and the jump: `lea rsi, [rip+0x14b33]`,
    /// `mov eax, r11d`, `mov r10, [rbp-0x60]`, `movsxd rax, [rsi+rax*4]`,
    /// `add rax, rsi`, `notrack jmp rax`. The reload is no table row and
    /// writes no register the recovery follows, so it is stepped over;
    /// the same load into a followed register still stops the recovery.
    #[test]
    fn a_reload_into_an_unfollowed_register_does_not_stop_the_dispatch() {
        let decode = |address: u64, bytes: &[u8]| {
            decode_any(&record(address, bytes)).expect("valid instruction")
        };
        // cmp r11d, 0xa (41 83 FB 0A)
        let compare = decode(0x49124, &[0x41, 0x83, 0xfb, 0x0a]);
        let selector = Selector::Register {
            index: 11,
            bits: 32,
        };
        let mut registers = [Abstract::Unknown; 16];
        registers[11] = Abstract::Index;
        let sequence: [(u64, &[u8]); 5] = [
            (0x4912e, &[0x48, 0x8d, 0x35, 0x33, 0x4b, 0x01, 0x00]), // lea rsi, [rip+0x14b33]
            (0x49135, &[0x44, 0x89, 0xd8]),                         // mov eax, r11d
            (0x49138, &[0x4c, 0x8b, 0x55, 0xa0]),                   // mov r10, [rbp-0x60]
            (0x4913c, &[0x48, 0x63, 0x04, 0x86]),                   // movsxd rax, [rsi+rax*4]
            (0x49140, &[0x48, 0x01, 0xf0]),                         // add rax, rsi
        ];
        for (position, (address, bytes)) in sequence.iter().enumerate() {
            let instruction = decode(*address, bytes);
            step(
                &instruction,
                &compare,
                selector,
                position,
                11,
                PeSwitchProfile::Original,
                false,
                &mut registers,
            )
            .unwrap_or_else(|| panic!("stopped at {address:#x}"));
        }
        // RIP-relative: 0x49135 + 0x14b33 = 0x5dc68, the table and the base.
        assert_eq!(
            registers[0],
            Abstract::Target {
                table: 0x5dc68,
                base: 0x5dc68,
                signed: true,
                remap_address: None,
            }
        );
        assert_eq!(registers[10], Abstract::Unknown);
        // mov rsi, [rbp-0x60] (48 8B 75 A0) would overwrite the table base.
        let mut followed = [Abstract::Unknown; 16];
        followed[6] = Abstract::Constant(0x5dc68);
        let clobber = decode(0x49138, &[0x48, 0x8b, 0x75, 0xa0]);
        assert!(
            step(
                &clobber,
                &compare,
                selector,
                0,
                11,
                PeSwitchProfile::Original,
                false,
                &mut followed
            )
            .is_none()
        );
    }

    /// The block of `(address, bytes)` records, the last an indirect jump.
    fn dispatch_block(records: &[(u64, &[u8])]) -> Block {
        let mut block = Block {
            start: records[0].0,
            instructions: records
                .iter()
                .map(|(address, bytes)| record(*address, bytes))
                .collect(),
            successors: Default::default(),
        };
        block.instructions.last_mut().unwrap().flow = "indirect_branch".into();
        block
    }

    /// GCC without optimization, as in libselinux 3.x
    /// (`selinux_get_callback`, DecBench O0): the guard compares the
    /// variable in memory, `cmp dword [rbp-0x14], 4` (83 7D EC 04), and the
    /// dispatch reads it again, scales it with `lea`, reads the row with
    /// `mov` and sign-extends it with `cdqe`. Only `unoptimized` follows it.
    #[test]
    fn unoptimized_gcc_rows_read_by_mov_and_cdqe_resolve_only_when_asked() {
        let compare = decode_any(&record(0xe034, &[0x83, 0x7d, 0xec, 0x04])).unwrap();
        let block = dispatch_block(&[
            (0xe03a, &[0x8b, 0x45, 0xec]),                   // mov eax, [rbp-0x14]
            (0xe03d, &[0x48, 0x8d, 0x14, 0x85, 0, 0, 0, 0]), // lea rdx, [rax*4+0]
            (0xe045, &[0x48, 0x8d, 0x05, 0x6c, 0xe5, 0x01, 0x00]), // lea rax, [rip+0x1e56c]
            (0xe04c, &[0x8b, 0x04, 0x02]),                   // mov eax, [rdx+rax*1]
            (0xe04f, &[0x48, 0x98]),                         // cdqe
            (0xe051, &[0x48, 0x8d, 0x15, 0x60, 0xe5, 0x01, 0x00]), // lea rdx, [rip+0x1e560]
            (0xe058, &[0x48, 0x01, 0xd0]),                   // add rax, rdx
            (0xe05b, &[0x3e, 0xff, 0xe0]),                   // notrack jmp rax
        ]);
        let evaluate = |unoptimized| {
            evaluate_dispatch(
                &block,
                &compare,
                Selector::Memory,
                5,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                unoptimized,
            )
        };
        assert!(evaluate(false).is_none());
        let dispatch = evaluate(true).expect("the unoptimized sequence");
        // 0xe04c + 0x1e56c and 0xe058 + 0x1e560: the table is its own base.
        assert_eq!(dispatch.table_address, 0x2c5b8);
        assert_eq!(dispatch.base, Some(0x2c5b8));
        assert_eq!((dispatch.row_bytes, dispatch.signed), (4, true));
        assert_eq!(dispatch.jump.ip(), 0xe05b);

        // A guard on a register: the reload is not the selector.
        let register = decode_any(&record(0xe034, &[0x83, 0xf8, 0x04])).unwrap();
        assert!(
            evaluate_dispatch(
                &block,
                &register,
                Selector::Register { index: 0, bits: 32 },
                5,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                true,
            )
            .is_none()
        );
    }

    /// GCC without optimization and without PIE, for a 64-bit selector:
    /// `cmp qword [rbp-8], 7` (48 83 7D F8 07), then `mov rax, [rbp-8]`,
    /// `shl rax, 3`, `add rax, 0x4020f8`, `mov rax, [rax]`: the row's
    /// address is formed in RAX.
    #[test]
    fn unoptimized_absolute_rows_addressed_in_one_register_resolve() {
        let compare = decode_any(&record(0x40120e, &[0x48, 0x83, 0x7d, 0xf8, 0x07])).unwrap();
        let block = dispatch_block(&[
            (0x401215, &[0x48, 0x8b, 0x45, 0xf8]), // mov rax, [rbp-8]
            (0x401219, &[0x48, 0xc1, 0xe0, 0x03]), // shl rax, 3
            (0x40121d, &[0x48, 0x05, 0xf8, 0x20, 0x40, 0x00]), // add rax, 0x4020f8
            (0x401223, &[0x48, 0x8b, 0x00]),       // mov rax, [rax]
            (0x401226, &[0x3e, 0xff, 0xe0]),       // notrack jmp rax
        ]);
        let evaluate = |block: &Block, unoptimized| {
            evaluate_dispatch(
                block,
                &compare,
                Selector::Memory,
                8,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                unoptimized,
            )
        };
        assert!(evaluate(&block, false).is_none());
        let dispatch = evaluate(&block, true).expect("the unoptimized sequence");
        assert_eq!(dispatch.table_address, 0x4020f8);
        assert_eq!((dispatch.row_bytes, dispatch.base), (8, None));
        // A shift by 4 scales past the row: not a row address.
        let mut wide = block.clone();
        wide.instructions[1] = record(0x401219, &[0x48, 0xc1, 0xe0, 0x04]);
        assert!(evaluate(&wide, true).is_none());
        // Nor is a shift by a byte or more, whose scale does not fit the
        // row's `u8`: it is refused like any other, not computed first.
        for count in [8, 32, 63] {
            let mut far = block.clone();
            far.instructions[1] = record(0x401219, &[0x48, 0xc1, 0xe0, count]);
            assert!(evaluate(&far, true).is_none(), "shl rax, {count}");
        }
        // The reload must read what the guard compared: another slot is
        // not the selector.
        let mut other = block;
        other.instructions[0] = record(0x401215, &[0x48, 0x8b, 0x45, 0xf0]);
        assert!(evaluate(&other, true).is_none());
    }

    /// Clang 18 without optimization guards with `sub` and reads the
    /// selector back from a frame slot stored in the guard's block.
    #[test]
    fn clang_spilled_selectors_are_proved_from_the_guard_block() {
        // sw(int): mov eax, [rbp-4]; mov [rbp-0x10], rax; then sub rax, 6.
        let whole = [
            record(0x116b, &[0x8b, 0x45, 0xfc]),
            record(0x116e, &[0x48, 0x89, 0x45, 0xf0]),
        ];
        let store = spilled_selector(&whole, Register::RAX).expect("the stored selector");
        assert_eq!(store.ip(), 0x116e);
        // Stored whole, tested at 32 bits: the 32-bit load zero-extended it.
        assert!(spilled_selector(&whole, Register::EAX).is_some());
        // Another register stored: not the tested one.
        assert!(spilled_selector(&whole, Register::RCX).is_none());
        // sw(int x - 10): mov eax, [rbp-8]; add eax, -10; mov ecx, eax;
        // mov [rbp-0x10], rcx; then sub eax, 7.
        let copied = [
            record(0x120b, &[0x8b, 0x45, 0xf8]),
            record(0x120e, &[0x83, 0xc0, 0xf6]),
            record(0x1211, &[0x89, 0xc1]),
            record(0x1213, &[0x48, 0x89, 0x4d, 0xf0]),
        ];
        assert_eq!(
            spilled_selector(&copied, Register::EAX).map(|store| store.ip()),
            Some(0x1213)
        );
        // EAX changed after the copy: the slot holds an older value.
        let mut changed = copied.to_vec();
        changed.push(record(0x1217, &[0x83, 0xc0, 0x01])); // add eax, 1
        assert!(spilled_selector(&changed, Register::EAX).is_none());
        // A store after the spill may overwrite the slot.
        let mut stored = copied.to_vec();
        stored.push(record(0x1217, &[0x89, 0x45, 0xf8])); // mov [rbp-8], eax
        assert!(spilled_selector(&stored, Register::EAX).is_none());
        // RCX copied from EDX: not the selector.
        let mut other = copied.to_vec();
        other[2] = record(0x1211, &[0x89, 0xd1]); // mov ecx, edx
        assert!(spilled_selector(&other, Register::EAX).is_none());
        // The dispatch then reads the slot the store wrote.
        let store = spilled_selector(&copied, Register::EAX).unwrap();
        let block = dispatch_block(&[
            (0x1220, &[0x48, 0x8b, 0x45, 0xf0]), // mov rax, [rbp-0x10]
            (0x1224, &[0x48, 0x8d, 0x0d, 0xf1, 0x0d, 0x00, 0x00]), // lea rcx, [rip+0xdf1]
            (0x122b, &[0x48, 0x63, 0x04, 0x81]), // movsxd rax, [rcx+rax*4]
            (0x122f, &[0x48, 0x01, 0xc8]),       // add rax, rcx
            (0x1232, &[0xff, 0xe0]),             // jmp rax
        ]);
        let dispatch = evaluate_dispatch(
            &block,
            &store,
            Selector::Memory,
            8,
            [Abstract::Unknown; 16],
            PeSwitchProfile::Original,
            true,
        )
        .expect("the reloaded selector indexes the table");
        assert_eq!(dispatch.table_address, 0x201c);
    }

    #[test]
    fn pe_bounds_accept_architectural_nop_padding_without_accepting_prefixed_writes() {
        let compare = decode_any(&record(0x1000, &[0x41, 0x83, 0xf8, 0x0f])).unwrap();
        let nop = [0x66, 0x66, 0x66, 0x66, 0xf, 0x1f, 0x84, 0, 0, 0, 0, 0];
        let mut block = Block {
            start: 0x1008,
            instructions: vec![
                record(0x1008, &nop),
                record(0x1014, &[0x47, 0x8b, 0x8c, 0x82, 0x90, 0xfb, 0x14, 0]),
                record(0x101c, &[0x4d, 0x03, 0xca]),
                record(0x101f, &[0x41, 0xff, 0xe1]),
            ],
            successors: smallvec::smallvec![],
        };
        block.instructions.last_mut().unwrap().flow = "indirect_branch".into();
        let selector = Selector::Register { index: 8, bits: 32 };
        let mut registers = [Abstract::Unknown; 16];
        registers[8] = Abstract::Index;
        registers[10] = Abstract::Constant(0x180000000);
        let evaluate = |block: &Block, profile| {
            evaluate_dispatch(block, &compare, selector, 16, registers, profile, false)
        };
        assert!(evaluate(&block, PeSwitchProfile::Remapped).is_none());
        let dispatch = evaluate(&block, PeSwitchProfile::Bounds).unwrap();
        assert_eq!(dispatch.table_address, 0x18014fb90);
        assert_eq!(dispatch.base, Some(0x180000000));
        assert_eq!(dispatch.jump.ip(), 0x101f);

        let write = [
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x31, 0xc0,
        ];
        block.instructions[0] = record(0x1008, &write);
        assert!(evaluate(&block, PeSwitchProfile::Bounds).is_none());
    }

    #[test]
    fn pe_bounds_track_full_width_sign_extensions_from_a_byte_or_word() {
        for opcode in [0xbe, 0xbf] {
            let movsx = record(0x1000, &[0x49, 0x0f, opcode, 0xc0]);
            let mut state = [Fact::Unknown; 16];
            transfer("pe", &movsx, &mut state, false, PeSwitchProfile::Remapped);
            assert_eq!(state[0], Fact::Unknown);
            transfer("pe", &movsx, &mut state, false, PeSwitchProfile::Bounds);
            assert_eq!(state[0], Fact::SignExtended32 { assumed: false });
        }
    }

    /// A data-flow solution is sound when no block's entry state claims
    /// more than what some predecessor's exit state supplies: for every
    /// edge, meeting the entry with the predecessor's exit leaves it as it
    /// is.
    #[test]
    fn facts_stay_a_sound_solution_when_a_block_hits_the_visit_bound() {
        // Every register but RSP and RBP starts zero-extended from a byte
        // (MOVZX r32, r8: 0F B6). The loop head at 0x2000 is entered back
        // from 42 blocks, each weakening one register once: MOVZX r32, r16
        // (0F B7) to 16 bits, MOV r/m32, r32 (89) to 32 bits, MOV r/m64,
        // r64 (REX.W 89) to nothing known. The head's entry state can
        // weaken 42 times, far past the per-block visit bound.
        let registers: Vec<u8> = (0..16).filter(|n| !matches!(n, 4 | 5)).collect();
        let mut instructions = Vec::new();
        let mut address = 0x1000;
        for &n in &registers {
            let bytes = same_register(n, false, &[0x0f, 0xb6]);
            instructions.push(record(address, &bytes));
            address += bytes.len() as u64;
        }
        let mut blocks = vec![Block {
            start: 0x1000,
            instructions,
            successors: smallvec::smallvec![0x2000],
        }];
        let mut weakening = Vec::new();
        for &n in &registers {
            // Listed strongest last: the work list visits the successors
            // of the head in reverse, so each register weakens in three
            // steps rather than at once.
            weakening.push(same_register(n, true, &[0x89]));
            weakening.push(same_register(n, false, &[0x89]));
            weakening.push(same_register(n, false, &[0x0f, 0xb7]));
        }
        let starts: Vec<u64> = (0..weakening.len() as u64)
            .map(|k| 0x3000 + k * 0x10)
            .collect();
        blocks.push(Block {
            start: 0x2000,
            instructions: vec![record(0x2000, &[0x90])],
            successors: starts.clone().into(),
        });
        for (start, bytes) in starts.iter().zip(&weakening) {
            blocks.push(Block {
                start: *start,
                instructions: vec![record(*start, bytes)],
                successors: smallvec::smallvec![0x2000],
            });
        }
        let graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 4096,
                max_blocks: 256,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let facts = Facts::compute_for("elf", &graph, false, PeSwitchProfile::Original);
        for block in &graph.blocks {
            let exit = facts
                .at("elf", block, block.instructions.len())
                .expect("every block is reached");
            for successor in &block.successors {
                let entry = facts.entry_at(*successor).expect("a successor is reached");
                for (register, (claimed, supplied)) in entry.iter().zip(exit).enumerate() {
                    assert_eq!(
                        claimed.meet(supplied),
                        *claimed,
                        "{:#x} -> {successor:#x}: {} is {claimed:?} at entry but {supplied:?} on the edge",
                        block.start,
                        REGISTER_NAMES[register]
                    );
                }
            }
        }
        // Every weakening reaches the head, so nothing is known there.
        for &n in &registers {
            assert_eq!(
                facts.entry_at(0x2000).expect("the head is reached")[usize::from(n)],
                Fact::Unknown
            );
        }
    }
}
