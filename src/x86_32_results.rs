//! Where a 32-bit x86 function leaves its result.
//!
//! EAX holds a result of up to 32 bits. The conventions of the 32-bit
//! Windows compilers return a 64-bit integer, and a structure of eight
//! bytes, in EDX and EAX, and a floating-point value in ST0 ("Argument
//! passing and naming conventions" and "Return values", Microsoft Learn);
//! code compiled as one unit may return one in XMM0. A text that shows EAX
//! alone is wrong for such a function, and for one that hands on the result
//! of such a callee.
//!
//! [`declared`] says it of a declaration of the prototype database, for a
//! call of an import, a jump to one and the function's own declaration
//! alike. [`Results::of`] reads it from the code:
//!
//! - **EDX.** A return is reached with EDX that an ordinary instruction
//!   wrote whole and that nothing in the function reads after it, nor the
//!   flags the instruction set: the write is there for the caller. Every
//!   exit has to be reached so, or with the EDX of a callee that returns 64
//!   bits, for the function to count as one that returns 64 bits
//!   ([`Leaves::Pair`]). Compared with the private symbols of a DLL of 8,930
//!   functions, that held for 28 of the 35 with a 64-bit result and six
//!   64-bit helpers of the compiler's library, and for none of the 7,738
//!   with a result of 32 bits or fewer. A function that only hands on the
//!   EDX of such callees may cut the result to 32 bits, which its code does
//!   not show ([`Leaves::PairMaybe`]): nine did, and four of them returned
//!   64 bits.
//! - **ST0.** The x87 stack is one value higher at every return than at
//!   entry.
//! - **XMM0.** As for EDX; arithmetic that some paths do on the value in the
//!   register does not count as a read. Nor does a comparison, if another
//!   value for the caller has no use in the function.
//!
//! `div` leaves a remainder in EDX and a two-operand `imul` a factor: neither
//! is a value made for the caller.
//!
//! The same code compiled as one unit also passes numbers in the XMM
//! registers, as `__vectorcall` does. [`Results::of_callee`]
//! says which ones a function reads before anything can have written them.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::decompile::abi::ParamKind;
use crate::decompile::protos::{self, DataModel, TypeKind, TypeRef};
use crate::pe_metadata::PeImportTarget;

/// What a function leaves for its caller beside EAX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Leaves {
    /// A 64-bit result, its high half in EDX.
    Pair,
    /// The EDX of a callee that returns 64 bits: the function returns them
    /// too, or the low 32 of them.
    PairMaybe,
    /// A floating-point result in ST0.
    St0,
    /// A floating-point result in XMM0.
    Xmm0,
    /// EDX, ST0 and XMM0 as the caller left them (the stack cookie check).
    Kept,
}

impl Leaves {
    /// The word that names it in the evidence about a callee.
    pub(crate) const fn word(self) -> &'static str {
        match self {
            Self::Pair => "edx:eax",
            Self::PairMaybe => "edx:eax?",
            Self::St0 => "st0",
            Self::Xmm0 => "xmm0",
            Self::Kept => "kept",
        }
    }

    pub(crate) fn from_word(word: &str) -> Option<Self> {
        [
            Self::Pair,
            Self::PairMaybe,
            Self::St0,
            Self::Xmm0,
            Self::Kept,
        ]
        .into_iter()
        .find(|known| known.word() == word)
    }

    /// What the callee does, for the reason a text is partial.
    pub(crate) const fn returns(self) -> &'static str {
        match self {
            Self::Pair => "returns 64 bits in EDX and EAX",
            Self::PairMaybe => "may return 64 bits in EDX and EAX",
            Self::St0 => "returns a floating-point value in ST0",
            Self::Xmm0 => "returns a floating-point value in XMM0",
            Self::Kept => "keeps EDX",
        }
    }
}

/// Where a declared result is on 32-bit x86.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declared {
    /// None, or one that EAX holds.
    Word,
    Leaves(Leaves),
    /// Memory whose address the caller passes as one more argument.
    Structure,
    /// The declaration does not say.
    Unknown,
}

impl Declared {
    /// What the callee does, where EAX does not hold its result.
    pub(crate) const fn returns(self) -> Option<&'static str> {
        match self {
            Self::Word => None,
            Self::Leaves(leaves) => Some(leaves.returns()),
            Self::Structure => Some("returns a structure"),
            Self::Unknown => Some("returns a value whose type is not known"),
        }
    }
}

/// Where the result of the declared type `result` is.
pub(crate) fn declared(result: TypeRef) -> Declared {
    if result.is_void() || names_time(result) {
        return Declared::Word;
    }
    if let TypeKind::Struct(name) | TypeKind::Union(name) = result.resolved().kind() {
        // The database does not record a layout.
        return match name {
            "_COORD" | "_CLIENT_CALL_RETURN" | "_POWER_STATE" => Declared::Word,
            "_LARGE_INTEGER" | "_CLS_LSN" | "_CLFS_LSN" | "_div_t" | "_ldiv_t" => {
                Declared::Leaves(Leaves::Pair)
            }
            _ => Declared::Structure,
        };
    }
    match result.param_kind(DataModel::Ilp32) {
        ParamKind::Float { .. } | ParamKind::LongDouble => Declared::Leaves(Leaves::St0),
        ParamKind::Integer { bytes: 0..=4 } => Declared::Word,
        ParamKind::Integer { bytes: 8 } => Declared::Leaves(Leaves::Pair),
        ParamKind::Aggregate(_) => Declared::Structure,
        _ => Declared::Unknown,
    }
}

/// Whether the declaration names `time_t`. The database has it with 64
/// bits, as the headers do; the function a 32-bit image imports by the plain
/// name (`time`, `mktime`) is the one of `msvcrt.dll`, whose `time_t` has 32.
fn names_time(result: TypeRef) -> bool {
    let mut current = result;
    for _ in 0..8 {
        match current.kind() {
            TypeKind::Typedef { name: "time_t", .. } => return true,
            TypeKind::Typedef { target, .. } => current = target,
            _ => return false,
        }
    }
    false
}

/// Where the declaration of an import has its result; `None` without one.
pub(crate) fn declared_import(import: &PeImportTarget) -> Option<Declared> {
    let name = import.name.as_ref()?.text.as_str();
    let found = protos::lookup(
        protos::Family::Windows,
        Some(&import.library.text),
        name.strip_prefix("__imp_").unwrap_or(name),
    )?;
    Some(declared(found.prototype.return_type()))
}

/// What a call of an import leaves beside EAX by its declaration.
pub(crate) fn left_by_import(import: &PeImportTarget) -> Option<Leaves> {
    match declared_import(import)? {
        Declared::Leaves(leaves) => Some(leaves),
        _ => None,
    }
}

/// What the direct callees of a graph leave, and the functions it jumps to,
/// as its warnings list them (`x86_32_abi::annotate`).
pub(crate) fn left_by_callees(graph: &FunctionGraph) -> Vec<(u64, Leaves)> {
    let mut found: Vec<(u64, Leaves)> = crate::x86_32_abi::callee_summaries(graph)
        .into_iter()
        .filter_map(|(target, summary)| Some((target, summary.leaves?)))
        .collect();
    found.sort_unstable();
    found
}

/// The XMM registers in which the direct callees of a graph, and the functions
/// it jumps to, take a value, as its warnings list them. Bit 0 is XMM0.
pub(crate) fn taken_by_callees(graph: &FunctionGraph) -> Vec<(u64, u8)> {
    let mut found: Vec<(u64, u8)> = crate::x86_32_abi::callee_summaries(graph)
        .into_iter()
        .filter(|(_, summary)| summary.taken != 0)
        .map(|(target, summary)| (target, summary.taken))
        .collect();
    found.sort_unstable();
    found
}

/// A call, or a jump out of the function, whose callee's result the function
/// hands on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HandedOn {
    pub address: u64,
    pub leaves: Leaves,
    pub jump: bool,
}

/// What the code of a function shows of its results beside EAX.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Results {
    /// What it leaves for a caller.
    pub leaves: Option<Leaves>,
    /// The returns that a value of EDX made for the caller reaches.
    pub second: BTreeSet<u64>,
    /// Every return of the function.
    pub returns: BTreeSet<u64>,
    /// The instructions that wrote a floating-point value left in XMM0, and
    /// the returns reached with one in ST0 that an instruction of the
    /// function put there.
    pub floating: BTreeSet<u64>,
    /// The callees whose result the function hands on.
    pub handed_on: Vec<HandedOn>,
    /// A value made for the caller passes a call that keeps it.
    pub past_kept: bool,
}

/// The registers a result may be in beside EAX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Second {
    Edx,
    Xmm0,
}

/// What reaches an exit in a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Definition {
    /// What the function was entered with.
    Entry,
    /// What the call at this step left there.
    Call(usize),
    /// What the instruction at this step wrote.
    Write(usize),
}

/// What the function does itself with a value that reaches an exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Need {
    /// Nothing: it is there for the caller.
    Nothing,
    /// It compares the value of XMM0. A value loaded for that comparison alone
    /// is in the register at the exit too.
    Compared,
    /// It reads the value, or a callee may.
    Read,
}

/// How one exit is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reached {
    /// On some path with a value that is none for the caller.
    Otherwise,
    /// On every path with a value made for the caller, by the function or by
    /// a callee that returns one, and on some path by the function.
    Made,
    /// The same, but what a callee on some path returns is not known.
    MadeOrUnknown,
    /// On every path with what a callee returns there.
    HandedOn,
}

/// One instruction.
struct Step {
    address: u64,
    /// `None` where the bytes do not decode.
    instruction: Option<Instruction>,
    call: bool,
    /// What the callee of a call or of a jump out of the function leaves.
    callee: Option<Leaves>,
    /// Number of x87 stack entries consumed by this direct callee (e.g.
    /// `_ftol2`/`_ftol2_sse` = 1, `__CIfmod`/`__CIpow` = 2).
    consumes_st0: u8,
}

/// One way out of the function.
#[derive(Clone, Copy)]
struct Exit {
    block: usize,
    step: usize,
    jump: bool,
}

struct Body {
    steps: Vec<Step>,
    /// The steps of each block, `starts[block]..starts[block + 1]`.
    starts: Vec<usize>,
    successors: Vec<Vec<usize>>,
    predecessors: Vec<Vec<usize>>,
    /// The blocks with a successor outside the graph.
    leaving: Vec<bool>,
    entry: usize,
    exits: Vec<Exit>,
    factory: InstructionInfoFactory,
    /// Steps left before the reading gives up.
    budget: usize,
}

/// Steps one function's reading may take for each of its instructions.
const PASSES: usize = 64;

impl Results {
    /// Reads `graph`. `callee` says what the callee of a call, or of a jump
    /// out of the function, leaves, where that is known.
    pub(crate) fn of(
        graph: &FunctionGraph,
        callee: &mut dyn FnMut(&InstructionRecord, &Instruction) -> Option<Leaves>,
    ) -> Self {
        Body::new(graph, &mut |r, i| (callee(r, i), 0))
            .map_or_else(Self::default, |mut body| Self::read(&mut body))
    }

    /// [`Self::of`] for a callee, with the XMM registers in which the function
    /// takes a value ([`Body::taken`]).
    #[cfg(test)]
    pub(crate) fn of_callee(
        graph: &FunctionGraph,
        callee: &mut dyn FnMut(&InstructionRecord, &Instruction) -> Option<Leaves>,
    ) -> (Self, u8) {
        Self::of_callee_with_st0(graph, &mut |r, i| (callee(r, i), 0))
    }

    /// [`Self::of_callee`] where `callee` also reports `consumes_st0` for
    /// direct callees (e.g. `_ftol2_sse` = 1, `__CIfmod` = 2) before `graph`
    /// has its own summary warning string written.
    pub(crate) fn of_callee_with_st0(
        graph: &FunctionGraph,
        callee: &mut dyn FnMut(&InstructionRecord, &Instruction) -> (Option<Leaves>, u8),
    ) -> (Self, u8) {
        let Some(mut body) = Body::new(graph, callee) else {
            return Default::default();
        };
        let taken = body.taken();
        (Self::read(&mut body), taken)
    }

    fn read(body: &mut Body) -> Self {
        let mut results = Self {
            returns: body
                .exits
                .iter()
                .filter(|exit| !exit.jump)
                .map(|exit| body.steps[exit.step].address)
                .collect(),
            ..Self::default()
        };
        body.second(Second::Edx, &mut results);
        if body.uses_xmm() {
            body.second(Second::Xmm0, &mut results);
        }
        body.st0(&mut results);
        results.handed_on.sort_by_key(|handed| handed.address);
        results.handed_on.dedup();
        results
    }
}

impl Body {
    fn new(
        graph: &FunctionGraph,
        callee: &mut dyn FnMut(&InstructionRecord, &Instruction) -> (Option<Leaves>, u8),
    ) -> Option<Self> {
        let index: HashMap<u64, usize> = graph
            .blocks
            .iter()
            .enumerate()
            .map(|(position, block)| (block.start, position))
            .collect();
        let st0_consumers: HashMap<u64, u8> = crate::x86_32_abi::callee_summaries(graph)
            .into_iter()
            .filter(|(_, summary)| summary.consumes_st0 > 0)
            .map(|(target, summary)| (target, summary.consumes_st0))
            .collect();
        let entry = *index.get(&graph.entry)?;
        let mut body = Self {
            steps: Vec::with_capacity(graph.instruction_count),
            starts: vec![0],
            successors: Vec::with_capacity(graph.blocks.len()),
            predecessors: vec![Vec::new(); graph.blocks.len()],
            leaving: Vec::with_capacity(graph.blocks.len()),
            entry,
            exits: Vec::new(),
            factory: InstructionInfoFactory::new(),
            budget: 0,
        };
        for (position, block) in graph.blocks.iter().enumerate() {
            let inside: Vec<usize> = block
                .successors
                .iter()
                .filter_map(|successor| index.get(successor).copied())
                .collect();
            for &next in &inside {
                body.predecessors[next].push(position);
            }
            for (at, record) in block.instructions.iter().enumerate() {
                let instruction = crate::x86_32_abi::decode(record);
                let flow = instruction.as_ref().map(Instruction::flow_control);
                let call = matches!(flow, Some(FlowControl::Call | FlowControl::IndirectCall));
                let last = at + 1 == block.instructions.len();
                let jump = last
                    && inside.is_empty()
                    && matches!(
                        flow,
                        Some(FlowControl::UnconditionalBranch | FlowControl::IndirectBranch)
                    );
                if jump || flow == Some(FlowControl::Return) {
                    body.exits.push(Exit {
                        block: position,
                        step: body.steps.len(),
                        jump,
                    });
                }
                let (callee_leaves, cb_consumes) = instruction
                    .as_ref()
                    .filter(|_| call || jump)
                    .map(|instruction| callee(record, instruction))
                    .unwrap_or((None, 0));
                let consumes_st0 = if cb_consumes > 0 {
                    cb_consumes
                } else if call {
                    instruction
                        .as_ref()
                        .filter(|i| i.op0_kind() == OpKind::NearBranch32)
                        .and_then(|i| st0_consumers.get(&i.near_branch_target()).copied())
                        .unwrap_or(0)
                } else {
                    0
                };
                body.steps.push(Step {
                    address: record.address,
                    instruction,
                    call,
                    callee: callee_leaves,
                    consumes_st0,
                });
            }
            body.starts.push(body.steps.len());
            body.leaving.push(inside.len() != block.successors.len());
            body.successors.push(inside);
        }
        body.budget = body.steps.len().saturating_mul(PASSES).max(4096);
        let reached = body.reached();
        body.exits.retain(|exit| reached[exit.block]);
        for predecessors in &mut body.predecessors {
            predecessors.retain(|&block| reached[block]);
        }
        (!body.exits.is_empty()).then_some(body)
    }

    /// The blocks the entry reaches.
    fn reached(&self) -> Vec<bool> {
        let mut reached = vec![false; self.successors.len()];
        reached[self.entry] = true;
        let mut work = vec![self.entry];
        while let Some(block) = work.pop() {
            for &next in &self.successors[block] {
                if !reached[next] {
                    reached[next] = true;
                    work.push(next);
                }
            }
        }
        reached
    }

    /// One step of the reading; `None` when it has taken too many.
    fn spend(&mut self) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        Some(())
    }

    /// Whether the instruction at `step` reads `register`, and whether it
    /// writes any part of it. One that may write it reads it too: the value
    /// before stays on some path.
    fn uses(&mut self, step: usize, register: Second) -> Option<(bool, bool)> {
        let instruction = self.steps[step].instruction?;
        let same = instruction.op_count() == 2
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
            && instruction.op0_register() == instruction.op1_register();
        let zeroes = same
            && matches!(
                instruction.mnemonic(),
                Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd
            );
        let (mut reads, mut writes) = (false, false);
        for used in self.factory.info(&instruction).used_registers() {
            let known = match register {
                Second::Edx => {
                    used.register().is_gpr() && used.register().full_register32() == Register::EDX
                }
                Second::Xmm0 => used.register().full_register() == Register::ZMM0,
            };
            if !known {
                continue;
            }
            match used.access() {
                OpAccess::Read | OpAccess::CondRead => reads = true,
                OpAccess::Write => writes = true,
                OpAccess::ReadWrite | OpAccess::ReadCondWrite | OpAccess::CondWrite => {
                    reads = true;
                    writes = true;
                }
                _ => {}
            }
        }
        Some((reads && !zeroes, writes))
    }

    /// Whether anything in it can leave a value in XMM0: an instruction, or a
    /// function that it calls.
    fn uses_xmm(&self) -> bool {
        self.steps.iter().any(|step| {
            step.callee == Some(Leaves::Xmm0) || step.instruction.as_ref().is_some_and(names_xmm)
        })
    }

    /// The XMM registers (bit 0 is XMM0) that the function itself reads where
    /// neither it nor a function it called can have written them on some path
    /// from its entry. One that it only hands on to another function is not
    /// among them.
    fn taken(&mut self) -> u8 {
        let named = |step: &Step| step.instruction.as_ref().is_some_and(names_xmm);
        if !self.steps.iter().any(named) {
            return 0;
        }
        let mut taken = 0;
        // The registers that may hold what the caller left there, by block.
        let mut held_at: Vec<u8> = vec![0; self.successors.len()];
        held_at[self.entry] = u8::MAX;
        let mut work = vec![self.entry];
        while let Some(block) = work.pop() {
            let mut held = held_at[block];
            for step in &self.steps[self.starts[block]..self.starts[block + 1]] {
                let Some(instruction) = &step.instruction else {
                    held = 0;
                    break;
                };
                if step.call {
                    if step.callee != Some(Leaves::Kept) {
                        held = 0;
                    }
                } else if names_xmm(instruction) {
                    let (reads, writes) = xmm_uses(&mut self.factory, instruction);
                    taken |= reads & held;
                    held &= !writes;
                }
            }
            // A register is only ever added to a block, so this ends.
            for &next in &self.successors[block] {
                if held & !held_at[next] != 0 {
                    held_at[next] |= held;
                    work.push(next);
                }
            }
        }
        taken
    }

    /// What `register` holds at an exit, by path; `None` when the reading
    /// gives up.
    fn definitions(&mut self, exit: Exit, register: Second) -> Option<BTreeSet<Definition>> {
        let mut found = BTreeSet::new();
        if exit.jump {
            // The callee's result is the function's.
            found.insert(Definition::Call(exit.step));
            return Some(found);
        }
        let mut seen = vec![false; self.successors.len()];
        let mut work = vec![(exit.block, exit.step)];
        while let Some((block, end)) = work.pop() {
            let mut definition = None;
            for step in (self.starts[block]..end).rev() {
                self.spend()?;
                if self.steps[step].call {
                    if self.steps[step].callee == Some(Leaves::Kept) {
                        continue;
                    }
                    definition = Some(Definition::Call(step));
                    break;
                }
                if self.uses(step, register)?.1 {
                    definition = Some(Definition::Write(step));
                    break;
                }
            }
            if let Some(definition) = definition {
                found.insert(definition);
                continue;
            }
            if block == self.entry {
                found.insert(Definition::Entry);
            }
            for &before in &self.predecessors[block] {
                if !seen[before] {
                    seen[before] = true;
                    work.push((before, self.starts[before + 1]));
                }
            }
        }
        Some(found)
    }

    /// Whether the instruction at `step` writes all of `register` with a
    /// value a compiler makes for a result.
    fn makes(&self, step: usize, register: Second) -> bool {
        let Some(instruction) = self.steps[step].instruction else {
            return false;
        };
        let first = |known: Register| {
            instruction.op0_kind() == OpKind::Register && instruction.op0_register() == known
        };
        match register {
            Second::Edx => match instruction.mnemonic() {
                Mnemonic::Cdq => true,
                Mnemonic::Mul | Mnemonic::Imul => {
                    instruction.op_count() == 1
                        && (instruction.op0_register().size() == 4
                            || instruction.memory_size().size() == 4)
                }
                Mnemonic::Mov
                | Mnemonic::Movzx
                | Mnemonic::Movsx
                | Mnemonic::Lea
                | Mnemonic::Xor
                | Mnemonic::Or
                | Mnemonic::And
                | Mnemonic::Add
                | Mnemonic::Adc
                | Mnemonic::Sub
                | Mnemonic::Sbb
                | Mnemonic::Neg
                | Mnemonic::Not
                | Mnemonic::Shl
                | Mnemonic::Shr
                | Mnemonic::Sar
                | Mnemonic::Shld
                | Mnemonic::Shrd
                | Mnemonic::Movd
                | Mnemonic::Pextrd => first(Register::EDX),
                _ => false,
            },
            Second::Xmm0 => {
                first(Register::XMM0)
                    && matches!(
                        instruction.mnemonic(),
                        Mnemonic::Movsd
                            | Mnemonic::Movss
                            | Mnemonic::Movaps
                            | Mnemonic::Movapd
                            | Mnemonic::Movq
                            | Mnemonic::Movd
                            | Mnemonic::Xorps
                            | Mnemonic::Xorpd
                            | Mnemonic::Andps
                            | Mnemonic::Andpd
                            | Mnemonic::Addss
                            | Mnemonic::Addsd
                            | Mnemonic::Subss
                            | Mnemonic::Subsd
                            | Mnemonic::Mulss
                            | Mnemonic::Mulsd
                            | Mnemonic::Divss
                            | Mnemonic::Divsd
                            | Mnemonic::Sqrtss
                            | Mnemonic::Sqrtsd
                            | Mnemonic::Unpcklpd
                            | Mnemonic::Cvtsi2ss
                            | Mnemonic::Cvtsi2sd
                            | Mnemonic::Cvtss2sd
                            | Mnemonic::Cvtsd2ss
                            | Mnemonic::Cvtps2pd
                            | Mnemonic::Cvtpd2ps
                            | Mnemonic::Cvtdq2pd
                            | Mnemonic::Cvtdq2ps
                    )
            }
        }
    }

    /// What the function does with what the instruction at `step` writes to
    /// `register`, and with the flags it sets; `None` when the reading gives
    /// up. The second answer is whether a call that keeps the register follows.
    fn need(&mut self, step: usize, register: Second) -> Option<(Need, bool)> {
        let sets_flags = self.steps[step]
            .instruction
            .is_some_and(|instruction| instruction.rflags_modified() != 0);
        let block = self.starts.partition_point(|&start| start <= step) - 1;
        let mut past_kept = false;
        let mut need = Need::Nothing;
        let mut seen = BTreeSet::new();
        let mut work = vec![(block, step + 1, true, sets_flags)];
        'path: while let Some((block, from, mut value, mut flags)) = work.pop() {
            for at in from..self.starts[block + 1] {
                self.spend()?;
                let here = &self.steps[at];
                let Some(instruction) = here.instruction else {
                    return Some((Need::Read, past_kept));
                };
                if here.call {
                    if here.callee == Some(Leaves::Kept) {
                        past_kept |= value;
                    } else if value {
                        return Some((Need::Read, past_kept));
                    }
                    flags = false;
                } else {
                    let (reads, writes) = self.uses(at, register)?;
                    // What arithmetic makes of the value in XMM0 stays the
                    // value for the caller, on the paths that have it.
                    let goes_on =
                        register == Second::Xmm0 && reads && writes && self.makes(at, register);
                    let compares = register == Second::Xmm0
                        && matches!(
                            instruction.mnemonic(),
                            Mnemonic::Comiss
                                | Mnemonic::Comisd
                                | Mnemonic::Ucomiss
                                | Mnemonic::Ucomisd
                        );
                    if value && reads && compares {
                        need = Need::Compared;
                    } else if value && reads && !goes_on || flags && instruction.rflags_read() != 0
                    {
                        return Some((Need::Read, past_kept));
                    }
                    value &= goes_on || !writes;
                    flags &= instruction.rflags_modified() == 0;
                }
                if !value && !flags {
                    continue 'path;
                }
                if instruction.flow_control() == FlowControl::Return {
                    continue 'path;
                }
            }
            // A jump out of the function takes the register along.
            let jumps = self.successors[block].is_empty()
                && self.steps[self.starts[block]..self.starts[block + 1]]
                    .last()
                    .and_then(|last| last.instruction)
                    .is_some_and(|last| {
                        matches!(
                            last.flow_control(),
                            FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
                        )
                    });
            if value && (jumps || self.leaving[block]) {
                return Some((Need::Read, past_kept));
            }
            for &next in &self.successors[block] {
                if seen.insert((next, value, flags)) {
                    work.push((next, self.starts[next], value, flags));
                }
            }
        }
        Some((need, past_kept))
    }

    /// Reads what the exits are reached with in `register`.
    fn second(&mut self, register: Second, results: &mut Results) {
        let of_callee = |leaves: Option<Leaves>| match (register, leaves) {
            (Second::Edx, Some(Leaves::Pair)) => Some(true),
            (Second::Edx, Some(Leaves::PairMaybe)) => Some(false),
            (Second::Xmm0, Some(Leaves::Xmm0)) => Some(true),
            _ => None,
        };
        let mut made: BTreeMap<usize, bool> = BTreeMap::new();
        let mut past_kept = false;
        // Whether one of the values made for the caller has no other use.
        let mut for_caller_alone = false;
        let mut writers = BTreeSet::new();
        let mut handed = Vec::new();
        let mut reached = Vec::with_capacity(self.exits.len());
        let mut certain = true;
        for exit in self.exits.clone() {
            let Some(definitions) = self.definitions(exit, register) else {
                return;
            };
            let (mut own, mut unknown, mut otherwise) = (false, false, definitions.is_empty());
            let mut calls = Vec::new();
            for definition in definitions {
                match definition {
                    Definition::Entry => otherwise = true,
                    Definition::Write(step) => {
                        let known = match made.get(&step) {
                            Some(&known) => known,
                            None => {
                                let mut known = self.makes(step, register);
                                if known {
                                    let Some((need, kept)) = self.need(step, register) else {
                                        return;
                                    };
                                    known = need != Need::Read;
                                    for_caller_alone |= need == Need::Nothing;
                                    past_kept |= known && kept;
                                }
                                made.insert(step, known);
                                known
                            }
                        };
                        own |= known;
                        otherwise |= !known;
                        if known {
                            writers.insert(self.steps[step].address);
                        }
                    }
                    Definition::Call(step) => match of_callee(self.steps[step].callee) {
                        Some(_)
                            if register == Second::Edx
                                && self.steps[step].call
                                && self.eax_overwritten_before(step, exit) =>
                        {
                            // A 64-bit helper (e.g. `__aullshr`) returned EDX:EAX,
                            // and the caller subsequently transformed/overwrote EAX
                            // without touching EDX: EDX is dead leftover, not a
                            // handed-on 64-bit return pair.
                            otherwise = true;
                        }
                        Some(sure) => calls.push((step, sure)),
                        None => unknown = true,
                    },
                }
            }
            let sure = calls.iter().all(|&(_, sure)| sure);
            let here = match (otherwise, own, unknown) {
                (true, ..) | (false, false, true) => Reached::Otherwise,
                (false, true, false) if sure => Reached::Made,
                (false, true, _) => Reached::MadeOrUnknown,
                (false, false, false) => Reached::HandedOn,
            };
            if here != Reached::Otherwise {
                certain &= sure;
                handed.extend(calls.into_iter().map(|(step, _)| HandedOn {
                    address: self.steps[step].address,
                    leaves: self.steps[step].callee.unwrap_or(Leaves::PairMaybe),
                    jump: !self.steps[step].call,
                }));
            }
            reached.push((exit, here));
        }
        let own = reached
            .iter()
            .any(|(_, here)| matches!(here, Reached::Made | Reached::MadeOrUnknown));
        let every =
            |accept: &dyn Fn(Reached) -> bool| reached.iter().all(|&(_, here)| accept(here));
        let proven = every(&|here| matches!(here, Reached::Made | Reached::HandedOn)) && certain;
        match register {
            Second::Edx => {
                if proven && own {
                    results.leaves.get_or_insert(Leaves::Pair);
                } else if every(&|here| here != Reached::Otherwise) {
                    results.leaves.get_or_insert(Leaves::PairMaybe);
                }
                results.second = reached
                    .iter()
                    .filter(|(exit, here)| {
                        !exit.jump && matches!(here, Reached::Made | Reached::MadeOrUnknown)
                    })
                    .map(|(exit, _)| self.steps[exit.step].address)
                    .collect();
                results.past_kept = past_kept;
                results.handed_on.extend(handed);
            }
            // A value of XMM0 that some return is reached without is none
            // for the caller. Nor are values that are all compared: `return
            // x != 0.0;` leaves `x` there.
            Second::Xmm0 if proven && (for_caller_alone || !own) => {
                results.leaves = Some(Leaves::Xmm0);
                results.floating.extend(writers);
                results.handed_on.extend(handed);
            }
            Second::Xmm0 => {}
        }
    }

    /// Whether every path from `call_step + 1` to `exit` writes EAX without
    /// writing EDX (so EDX left by a 64-bit helper call is dead leftover rather
    /// than the high half of a returned 64-bit pair).
    fn eax_overwritten_before(&mut self, call_step: usize, exit: Exit) -> bool {
        let Some(start_block) = self
            .starts
            .windows(2)
            .position(|w| call_step >= w[0] && call_step < w[1])
        else {
            return false;
        };
        let writes_eax_only = |factory: &mut InstructionInfoFactory, step: &Step| -> Option<bool> {
            let insn = step.instruction?;
            if step.call {
                return None;
            }
            let info = factory.info(&insn);
            let mut writes_eax = false;
            let mut touches_edx = false;
            for reg in info.used_registers() {
                let full = reg.register().full_register32();
                if full == Register::EDX {
                    touches_edx = true;
                }
                if full == Register::EAX
                    && matches!(
                        reg.access(),
                        OpAccess::Write
                            | OpAccess::CondWrite
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    )
                {
                    writes_eax = true;
                }
            }
            if touches_edx { None } else { Some(writes_eax) }
        };
        // Fast path: exit in the same block as the call.
        if start_block == exit.block && call_step < exit.step {
            let mut wrote = false;
            for at in (call_step + 1)..exit.step {
                match writes_eax_only(&mut self.factory, &self.steps[at]) {
                    Some(true) => wrote = true,
                    Some(false) => {}
                    None => return false,
                }
            }
            return wrote;
        }
        false
    }

    /// Reads the height of the x87 stack at the exits, from its height at
    /// entry.
    fn st0(&mut self, results: &mut Results) {
        let floating = |step: &Step| {
            step.callee == Some(Leaves::St0)
                || step
                    .instruction
                    .is_some_and(|instruction| instruction.fpu_stack_increment_info().writes_top())
        };
        if !self.steps.iter().any(floating) {
            return;
        }
        let mut heights: Vec<Option<i32>> = vec![None; self.successors.len()];
        heights[self.entry] = Some(0);
        let mut work = vec![self.entry];
        let mut left = Vec::new();
        // Where each value on the stack at a block's entry came from, for
        // the one at a height of one: a call's result nothing took off.
        let mut from: Vec<Option<usize>> = vec![None; self.successors.len()];
        while let Some(block) = work.pop() {
            let Some(mut height) = heights[block] else {
                continue;
            };
            let mut top = from[block];
            for at in self.starts[block]..self.starts[block + 1] {
                let step = &self.steps[at];
                let Some(instruction) = step.instruction else {
                    return;
                };
                let change = instruction.fpu_stack_increment_info();
                if change.writes_top() {
                    if change.conditional() || change.increment() == 0 {
                        return;
                    }
                    height -= change.increment();
                    top = None;
                }
                let exit = self.exits.iter().find(|exit| exit.step == at);
                if step.consumes_st0 > 0 {
                    height -= i32::from(step.consumes_st0);
                    if height < 0 {
                        return;
                    }
                    top = None;
                }
                if step.callee == Some(Leaves::St0) {
                    height += 1;
                    top = Some(at);
                } else if exit.is_some_and(|exit| exit.jump) && height == 0 {
                    // What another callee returns is not known.
                    return;
                }
                if exit.is_some() {
                    left.push((at, height, top));
                }
            }
            for &next in &self.successors[block] {
                match heights[next] {
                    None => {
                        heights[next] = Some(height);
                        from[next] = top;
                        work.push(next);
                    }
                    Some(known) if known != height => return,
                    Some(_) => {}
                }
            }
        }
        if left.is_empty() || left.iter().any(|&(_, height, _)| height != 1) {
            return;
        }
        results.leaves = Some(Leaves::St0);
        for (exit, _, top) in left {
            match top {
                Some(call) => results.handed_on.push(HandedOn {
                    address: self.steps[call].address,
                    leaves: Leaves::St0,
                    jump: !self.steps[call].call,
                }),
                None => {
                    results.floating.insert(self.steps[exit].address);
                }
            }
        }
    }
}

/// Whether an operand of `instruction` is an XMM register.
fn names_xmm(instruction: &Instruction) -> bool {
    (0..instruction.op_count()).any(|operand| {
        instruction.op_kind(operand) == OpKind::Register
            && instruction.op_register(operand).is_vector_register()
    })
}

/// The XMM registers whose value `instruction` uses, and those it writes. Bit 0
/// is XMM0.
fn xmm_uses(factory: &mut InstructionInfoFactory, instruction: &Instruction) -> (u8, u8) {
    use Mnemonic::*;
    let mnemonic = instruction.mnemonic();
    let register = |operand: u32| {
        (operand < instruction.op_count() && instruction.op_kind(operand) == OpKind::Register)
            .then(|| instruction.op_register(operand))
            .filter(|register| register.is_vector_register() && register.number() < 8)
    };
    let bit = |register: Register| 1u8 << register.number();
    let first = register(0);
    // The same value whatever the register held.
    let constant = first.is_some()
        && first == register(1)
        && matches!(
            mnemonic,
            Pxor | Xorps | Xorpd | Psubb | Psubw | Psubd | Psubq | Pcmpeqb | Pcmpeqw | Pcmpeqd
        );
    // All 128 bits put away are no number.
    let saved = first.is_none()
        && matches!(
            mnemonic,
            Movaps | Movups | Movapd | Movupd | Movdqa | Movdqu | Movntps | Movntpd | Movntdq
        );
    // These write one number and keep the rest of the register.
    let keeps = matches!(
        mnemonic,
        Movss
            | Movsd
            | Movlps
            | Movlpd
            | Movhps
            | Movhpd
            | Cvtsi2ss
            | Cvtsi2sd
            | Cvtss2sd
            | Cvtsd2ss
            | Sqrtss
            | Sqrtsd
            | Rcpss
            | Rsqrtss
            | Roundss
            | Roundsd
    );
    let (mut reads, mut writes) = (0, 0);
    for used in factory.info(instruction).used_registers() {
        let used_register = used.register();
        if !used_register.is_vector_register() || used_register.number() >= 8 {
            continue;
        }
        let (read, write) = match used.access() {
            OpAccess::Read | OpAccess::CondRead => (true, false),
            OpAccess::Write | OpAccess::CondWrite => (false, true),
            OpAccess::ReadWrite | OpAccess::ReadCondWrite => (true, true),
            _ => (false, false),
        };
        if read {
            reads |= bit(used_register);
        }
        if write {
            writes |= bit(used_register);
        }
    }
    if constant || saved {
        reads = 0;
    } else if keeps
        && let Some(first) = first
        && Some(first) != register(1)
    {
        reads &= !bit(first);
    }
    (reads, writes)
}

#[cfg(test)]
#[path = "x86_32_results_tests.rs"]
mod tests;
