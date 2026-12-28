//! Registers a function reads at its entry although its calling convention
//! passes nothing in them.
//!
//! A compiler moves a part of a function out of it (`f.cold`, an outlined
//! run of instructions that several functions share), and such a part goes on
//! with the registers as they were there. Hand-written code agrees on a
//! register of its own. The text of the part named the register and its header
//! did not, and the text of its caller called it without a word about it.
//!
//! What counts is the value, not the instruction. A register counts as read
//! where the value it held at the entry reaches memory, a condition, a
//! computation, a call or the result, by one of the paths. These are no reads:
//!
//! - a save into the function's own frame, whether or not it is restored.
//!   Where the function has saved the register on every path, what it reads
//!   there later is a variable of its own that this path never set. The frame
//!   can be one that it aligns, or whose place is not known for another reason
//!   (`put_away`),
//! - the bits that a write of a narrower part leaves as they were,
//! - `xor r, r`, `sub r, r` and `sbb r, r`, `or r, -1` and `and r, 0`, which
//!   give the same whatever the register held,
//! - the registers a system call lists, which the kernel may read,
//! - a dump of the registers (`setjmp`, `getcontext`, `RtlCaptureContext`):
//!   it stores what its caller has in them, and asks for nothing
//!   ([`EntryReads::dumped`]),
//! - RAX in front of the register save area of a variadic function, where AL
//!   has the number of vector registers ([`EntryReads::variadic`]),
//! - what follows a call that never returns, where the analysis went on behind
//!   it because nothing told it so ([`own_code`]).
//!
//! The answer for one body ([`body`]) is kept with the other reads of the
//! body ([`callee_reads::BodyReads::inputs`]), so that the function itself
//! and those that call it have it from one source. A jump out of the body
//! hands on the registers that still hold what they held at the entry
//! ([`resolve`]). A call does so as well, but there only the function called
//! is asked, not those behind it: nearly every function leaves some preserved
//! register as it is, so that question would reach through the whole image.
//!
//! i386 code passes arguments in ECX and EDX under two conventions, and GCC
//! passes them in EAX, EDX and ECX to functions of its own choice, which no
//! convention says. The answer has all the registers ([`any_kind`]); what the
//! convention of a function or a call passes is left out where the answer is
//! used ([`names`]).
//!
//! X30 on AArch64 and LR on ARM32 are the return address, and X18 belongs to
//! the platform. They are not looked at. Go passes its own registers by its
//! own conventions, and has none of these.
//!
//! Whether the callers show these registers, and the header with them, is
//! decided by [`ASKS_CALLEES`]. Without it the text of a function says that it
//! reads the register and does not declare it.
//!
//! Under the 0.2.5 outputs alone (`PassSet::OUTPUTS_025_LATER`).
//!
//! [`callee_reads::BodyReads::inputs`]: super::callee_reads::BodyReads::inputs

use std::cell::{Cell, OnceCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::callee_reads::gives_the_same;
use super::calls::{
    ArgPlace, CallTable, CalleeSource, MsvcX64Helper, RecoveredArg, RecoveredCall, Source,
    argument_registers,
};
use super::confidence::Confidence;
use super::hir::{
    ArgLoc, BlockId, CallSite, Function, IntrinsicDef, IssueKind, Op, RetLoc, Status, Target,
    Terminator, ValueId, VarId,
};
use super::id_hash::InputMap;
use super::left_registers::{Left, left_names};
use super::origin::InsnIx;
use super::pipeline::GraphSideInfo;
use super::profile::SemanticProfile;
use super::put_away::{Stack, is_on_the_stack};
use super::result_addresses;
use super::ssa_build::Asks;
use super::stack_arguments::base_and_offset;
use crate::ir::{
    Aarch64SystemOp, Arm32SystemOp, BinaryOp, CallConvention, ControlTarget, Effect, FunctionIr,
    I386Basis, I386Call, I386Kind, X86SystemOp,
};
use crate::ssa::Variable;

/// Bodies one answer looks at, the function asked about included.
pub(super) const MAX_BODIES: usize = 64;

/// Joins one question about the stack pointer follows.
const MAX_JOINS: usize = 16;

/// Words of the stack that one value is followed through
/// ([`Body::is_put_away`]).
const MAX_WORDS: usize = 16;

/// How far the words of a buffer at a fixed address lie apart at most
/// ([`dumps`]). The largest `CONTEXT` of the platforms looked at has 1,232
/// bytes.
const MAX_BUFFER: u64 = 0x500;

/// i386 code whose convention passes nothing in a register.
const I386: CallConvention = CallConvention::I386(I386Call {
    kind: I386Kind::Cdecl,
    callee_pops: 0,
    stack_words: None,
    basis: I386Basis::OwnReturns,
    reads: None,
    edx_alone: false,
    extra_regs: 0,
    kept_regs: 0,
});

/// The convention that the answers for `convention` are kept under: the same
/// function can be called under several of i386, and is asked about once.
pub(crate) fn any_kind(convention: CallConvention) -> CallConvention {
    match convention {
        CallConvention::I386(_) => I386,
        _ => convention,
    }
}

/// The convention this layer looks at the function `ir` under. i386 ELF and
/// Mach-O code has none otherwise: its arguments are on the stack, or where a
/// compiler has put them.
pub(crate) fn convention(
    ir: &FunctionIr,
    side: Option<&GraphSideInfo>,
    profile: &SemanticProfile,
) -> Option<CallConvention> {
    let i386 = |side: &GraphSideInfo| {
        side.architecture == "i386" && matches!(side.format.as_str(), "elf" | "macho")
    };
    super::calls::function_convention(ir, side, profile)
        .or_else(|| side.is_some_and(i386).then_some(I386))
}

/// Whether `root` is a register of i386 code, which has 32 bits.
pub(crate) fn is_i386(root: &str) -> bool {
    registers(I386).contains(&root)
}

/// The general registers in which `convention` passes no argument, in the
/// order of the bits of an answer. Empty for a convention this layer does not
/// look at. Of i386 all are listed, also those of the kinds that pass one in
/// ECX or EDX ([`passes`]).
pub(crate) fn registers(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::SysvAmd64 => &[
            "rax", "r10", "r11", "rbx", "rbp", "r12", "r13", "r14", "r15",
        ],
        CallConvention::MicrosoftX64 => &[
            "rax", "r10", "r11", "rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15",
        ],
        CallConvention::Aapcs64 => &[
            "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x19", "x20",
            "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29",
        ],
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => &[
            "arm_r4", "arm_r5", "arm_r6", "arm_r7", "arm_r8", "arm_r9", "arm_r10", "arm_r11",
            "arm_r12",
        ],
        CallConvention::I386(_) => &["eax", "ecx", "edx", "ebx", "ebp", "esi", "edi"],
        _ => &[],
    }
}

/// Whether `convention` is a kind of i386 that passes an argument in `root`.
fn passes(convention: CallConvention, root: &str) -> bool {
    match convention {
        CallConvention::I386(call) => call.kind.argument_registers().contains(&root),
        _ => false,
    }
}

/// The bit of the register `root` in an answer under `convention`. None for
/// one that passes an argument.
pub(super) fn bit(convention: CallConvention, root: &str) -> Option<u32> {
    if passes(convention, root) {
        return None;
    }
    let place = registers(convention)
        .iter()
        .position(|&name| name == root)?;
    Some(1 << place)
}

/// The names of the registers in `mask`, in the order of [`registers`], but
/// for those in which `convention` passes an argument.
pub(crate) fn names(convention: CallConvention, mask: u32) -> impl Iterator<Item = &'static str> {
    let registers = registers(convention).iter().enumerate();
    registers.filter_map(move |(place, &name)| {
        (mask & (1 << place) != 0 && !passes(convention, name)).then_some(name)
    })
}

/// What one body does with the registers of [`registers`] that it receives,
/// as masks over them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntryReads {
    /// Registers whose entry value the body itself reads.
    pub read: u32,
    /// Registers whose entry value 32-bit x86 code puts into a word of the
    /// stack at a place that is not known, where it also calls something of
    /// which the lift does not say what it reads: the word can be an argument.
    /// They are not in `read`. A lift that knows the callees decides it.
    pub open: u32,
    /// Registers that hold their entry value at a direct jump out of the
    /// body, by its destination.
    pub handed: Vec<(u64, u32)>,
    /// The body stores the registers its caller must find preserved, or all
    /// that a call may overwrite, as received and through one pointer
    /// ([`dumps`]). They are not in `read`.
    pub dumped: bool,
    /// RAX is read as the number of vector registers a variadic call used. It
    /// is not in `read`.
    pub variadic: bool,
}

/// What the body of `function` does with the registers in which `convention`
/// passes nothing. `stores` lists the values the body stores, with the store
/// (`callee_reads::body_reads`): most functions only save such a register, and
/// that is all that is looked at then. `tail_jumps` are the jumps to another
/// function's start.
pub(super) fn body(
    function: &Function,
    convention: CallConvention,
    stores: &[(ValueId, ValueId)],
    tail_jumps: &[u64],
) -> EntryReads {
    let found = body_within(function, convention, stores, tail_jumps, None);
    if found.read == 0 && found.handed.is_empty() {
        return found;
    }
    match own_code(function) {
        Some(own) => body_within(function, convention, stores, tail_jumps, Some(&own)),
        None => found,
    }
}

/// [`body`] of the operations that `own` counts, or of all.
fn body_within(
    function: &Function,
    convention: CallConvention,
    stores: &[(ValueId, ValueId)],
    tail_jumps: &[u64],
    own: Option<&[usize]>,
) -> EntryReads {
    let mut found = EntryReads::default();
    if registers(convention).is_empty() {
        return found;
    }
    // The registers of this layer that the function names, by variable.
    let mut named: Vec<Option<(u32, bool)>> = vec![None; function.vars.len()];
    let mut any = false;
    for (known, var) in named.iter_mut().zip(&function.vars) {
        if let Variable::Register { root } = &var.variable
            && let Some(bit) = bit(convention, root)
        {
            *known = Some((bit, convention.preserves_register(root)));
            any = true;
        }
    }
    let sp = stack_pointer(function);
    let body = Body::of(function, sp);
    // The registers that are only stored to memory, with the address.
    let mut stored: Vec<(u32, bool, ValueId)> = Vec::new();
    for (id, value) in function.values.iter().enumerate().filter(|_| any) {
        let Op::LiveIn(var) = value.op else {
            continue;
        };
        let Some(&Some((bit, preserved))) = named.get(usize::from(var)) else {
            continue;
        };
        if value.uses == 0 {
            continue;
        }
        let id = id as ValueId;
        let used = value.uses.saturating_sub(body.listed(id));
        if used == 0 {
            continue;
        }
        let only = stores
            .iter()
            .find(|&&(stored, _)| used == 1 && stored == id && own.is_none());
        if let Some(&(_, store)) = only
            && let Op::Store { addr, .. } = function.value(store).op
        {
            match sp.and_then(|sp| stack_offset(function, addr, sp)) {
                Some(_) if preserved => {}
                Some(_) => {
                    if reloaded(function, store) {
                        found.read |= bit;
                    }
                }
                None if body.is_put_away(store, id) => {}
                None => {
                    found.read |= bit;
                    stored.push((bit, preserved, addr));
                }
            }
            if body.open.take() {
                found.open |= bit;
            }
            continue;
        }
        if Reader::new(&body, id, preserved).reads(own) {
            found.read |= bit;
        }
        if body.open.take() {
            found.open |= bit;
        }
    }
    if dumps(function, convention, &stored) {
        found.dumped = true;
        for (bit, ..) in stored {
            found.read &= !bit;
        }
    }
    if !tail_jumps.is_empty() {
        found.handed = handed(function, convention, tail_jumps, own);
    }
    found
}

/// How far `value` lies above the stack pointer at the entry, also behind a
/// join of paths on which that is the same. A body is read together with the
/// functions it jumps to, and two ways out that jump to one give up the frame
/// each for itself: where they meet, the stack pointer is a join.
pub(super) fn stack_offset(function: &Function, value: ValueId, sp: VarId) -> Option<i64> {
    let is_sp = |base: ValueId| matches!(function.value(base).op, Op::LiveIn(var) if var == sp);
    let (base, offset) = base_and_offset(function, value)?;
    if is_sp(base) {
        return Some(offset);
    }
    let mut found = None;
    let mut joins = vec![(base, offset)];
    let mut next = 0;
    while let Some(&(join, above)) = joins.get(next) {
        next += 1;
        let Op::Phi { inputs, .. } = &function.value(join).op else {
            return None;
        };
        for &(_, input) in inputs {
            let (base, offset) = base_and_offset(function, input)?;
            let offset = above.checked_add(offset)?;
            if is_sp(base) {
                if *found.get_or_insert(offset) != offset {
                    return None;
                }
                continue;
            }
            match joins.iter().find(|(known, _)| *known == base) {
                Some(&(_, known)) if known == offset => {}
                None if joins.len() < MAX_JOINS => joins.push((base, offset)),
                _ => return None,
            }
        }
    }
    found
}

/// How many operations of each block are code of the function, where its blocks
/// go on behind a call that never returns and nothing told the analysis so: the
/// next function follows there, or the constants behind the last instruction.
/// It shows in a return behind a call that leaves the frame of the function on
/// the stack ([`keeps_its_frame`]). What leads to such returns alone ends at
/// its first call. `None` if there is no such return.
fn own_code(function: &Function) -> Option<Vec<usize>> {
    let sp = stack_pointer(function)?;
    let count = function.blocks.len();
    let mut foreign = Vec::new();
    let mut others = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        match &block.term {
            Terminator::Return { values, .. } if keeps_its_frame(function, sp, index, values) => {
                foreign.push(index);
            }
            term if term.successors().is_empty() => others.push(index),
            _ => {}
        }
    }
    if foreign.is_empty() {
        return None;
    }
    // The blocks from which one of `ends` can be reached.
    let leading = |ends: Vec<usize>| {
        let mut found = vec![false; count];
        let mut waiting = ends;
        while let Some(index) = waiting.pop() {
            if !std::mem::replace(&mut found[index], true) {
                let preds = function.blocks[index].preds.iter();
                waiting.extend(preds.map(|&pred| pred as usize));
            }
        }
        found
    };
    let (foreign, others) = (leading(foreign), leading(others));
    let ends = |index: usize| foreign[index] && !others[index];
    let mut own: Vec<usize> = (0..count)
        .map(|index| if ends(index) { 0 } else { usize::MAX })
        .collect();
    let mut waiting: Vec<usize> = (0..count)
        .filter(|&index| {
            let mut preds = function.blocks[index].preds.iter();
            ends(index) && (index == 0 || preds.any(|&pred| !ends(pred as usize)))
        })
        .collect();
    while let Some(index) = waiting.pop() {
        if own[index] != 0 {
            continue;
        }
        let block = &function.blocks[index];
        let mut body = block.body.iter();
        let call = body.position(|&id| matches!(function.value(id).op, Op::Call(_)));
        own[index] = call.map_or(usize::MAX, |call| call + 1);
        if call.is_none() {
            let next = block.term.successors().into_iter();
            waiting.extend(next.map(|next| next as usize));
        }
    }
    Some(own)
}

/// Whether the word at `offset` from the stack pointer at the entry is in the
/// frame of the function: below it, or one of the four that a caller on Windows
/// x64 leaves free above the return address. MSVC saves RBX, RSI, RDI and RBP
/// there, and the code it splits off gives them back from there.
pub(super) fn is_own_frame(convention: CallConvention, offset: i64) -> bool {
    offset < 0 || convention == CallConvention::MicrosoftX64 && (8..0x28).contains(&offset)
}

/// Whether the return with these `values` at the end of the block `index`
/// comes behind a call and leaves a frame below the stack pointer of the entry
/// on the stack. No function returns so: a part that makes the frame of its
/// caller calls nothing.
pub(super) fn keeps_its_frame(
    function: &Function,
    sp: VarId,
    index: usize,
    values: &[(RetLoc, ValueId)],
) -> bool {
    let pointer = values.iter().find(|(loc, _)| loc.var() == sp);
    pointer
        .and_then(|&(_, value)| stack_offset(function, value, sp))
        .is_some_and(|offset| offset < 0)
        && on_the_way(function, index).0
}

/// Whether the stores `stored` are a dump of the registers: at least four that
/// the convention preserves, and all of these but two, through one pointer. The
/// two are for a `setjmp` that disguises the frame pointer before it stores it
/// and for a frame pointer the function has saved first.
///
/// So are all that a call may overwrite, if they are as many as X8 to X17 of
/// AArch64: no caller means something by each of them
/// (`result_addresses::dumps_registers`).
///
/// A buffer at a fixed address has no pointer. There three are enough, which
/// are all of 32-bit x86 but the frame pointer: `__report_gsfailure` stores the
/// registers of a function whose frame was overwritten and ends the program. The
/// check of the frame, `__security_check_cookie`, jumps there, so what this
/// path stores is nothing the check asks its callers for.
fn dumps(function: &Function, convention: CallConvention, stored: &[(u32, bool, ValueId)]) -> bool {
    let preserved = registers(convention)
        .iter()
        .filter(|root| convention.preserves_register(root))
        .count();
    let base = |mut address: ValueId| {
        // `pointer + constant`, at most a few of them.
        for _ in 0..8 {
            let Op::Bin(BinaryOp::Add | BinaryOp::Subtract, left, right) =
                function.value(address).op
            else {
                break;
            };
            if !matches!(function.value(right).op, Op::Const(_)) {
                break;
            }
            address = left;
        }
        address
    };
    let others = registers(convention).len() - preserved;
    let kept = stored.iter().filter(|(_, preserved, _)| *preserved).count();
    let Some(&(_, _, first)) = stored.first() else {
        return false;
    };
    let fixed = |address: ValueId| match &function.value(address).op {
        Op::Const(constant) => u64::try_from(constant.get()).ok(),
        _ => None,
    };
    let buffer = fixed(first);
    let all = kept >= 4 && kept + 2 >= preserved
        || others >= 8 && stored.len() - kept == others
        || buffer.is_some() && kept >= 3 && kept + 1 >= preserved;
    all && stored.iter().all(|&(_, _, address)| match buffer {
        Some(buffer) => fixed(address).is_some_and(|at| at.abs_diff(buffer) < MAX_BUFFER),
        None => base(address) == base(first),
    })
}

/// One function, with what several questions about it need, made once.
struct Body<'f> {
    function: &'f Function,
    sp: Option<VarId>,
    /// [`listed`].
    listed: OnceCell<BTreeMap<ValueId, u32>>,
    uses: OnceCell<Uses>,
    stack: OnceCell<Stack<'f>>,
    /// [`Stack::has_silent_calls`].
    silent: OnceCell<bool>,
    /// Whether [`Self::is_put_away`] has said yes of a function with such calls.
    open: Cell<bool>,
}

impl<'f> Body<'f> {
    fn of(function: &'f Function, sp: Option<VarId>) -> Self {
        Self {
            function,
            sp,
            listed: OnceCell::new(),
            uses: OnceCell::new(),
            stack: OnceCell::new(),
            silent: OnceCell::new(),
            open: Cell::new(false),
        }
    }

    fn uses(&self) -> &Uses {
        self.uses.get_or_init(|| Uses::of(self.function))
    }

    /// How often a way out or a call lists a register under its own name with
    /// `received`, what it held at the entry.
    fn listed(&self, received: ValueId) -> u32 {
        let listed = self.listed.get_or_init(|| listed(self.function));
        listed.get(&received).copied().unwrap_or(0)
    }

    /// Whether the store `store` puts `received`, what a register held at the
    /// entry, into a word of the stack only to bring it back. It is for words
    /// whose distance from the stack pointer at the entry is not known;
    /// [`stack_offset`] has the others.
    fn is_put_away(&self, store: ValueId, received: ValueId) -> bool {
        let function = self.function;
        let (Some(sp), &Op::LiveIn(register), &Op::Store { addr, .. }) = (
            self.sp,
            &function.value(received).op,
            &function.value(store).op,
        ) else {
            return false;
        };
        let stack = match self.stack.get() {
            Some(stack) => stack,
            // Most stores of such a value that are no save go to other memory.
            None if !is_on_the_stack(function, addr, sp) => return false,
            None => self.stack.get_or_init(|| Stack::of(function, sp)),
        };
        if !stack.has(addr) {
            return false;
        }
        let mut stores = vec![store];
        let mut next = 0;
        while let Some(&store) = stores.get(next) {
            next += 1;
            if stores.len() > MAX_WORDS || stack.is_passed(store, register) {
                return false;
            }
            for load in stack.loads(store) {
                if Reader::loaded(self, load, register).goes_on(stack, &mut stores) {
                    return false;
                }
            }
        }
        if *self.silent.get_or_init(|| stack.has_silent_calls()) {
            self.open.set(true);
        }
        true
    }
}

/// The registers that hold their entry value at each direct jump out of the
/// body, by its destination.
/// Only of the blocks whose operations `own` counts all, if it is given.
fn handed(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    own: Option<&[usize]>,
) -> Vec<(u64, u32)> {
    let mut handed: Vec<(u64, u32)> = Vec::new();
    // The bits of the registers the function names, by variable.
    let named: Vec<(VarId, u32)> = function
        .vars
        .iter()
        .enumerate()
        .filter_map(|(var, known)| match &known.variable {
            Variable::Register { root } => Some((var as VarId, bit(convention, root)?)),
            _ => None,
        })
        .collect();
    let all = (1u32 << registers(convention).len()) - 1;
    let unnamed = all & !named.iter().fold(0, |mask, (_, bit)| mask | bit);
    let preserved = registers(convention)
        .iter()
        .enumerate()
        .filter(|(_, root)| convention.preserves_register(root))
        .fold(0, |mask, (place, _)| mask | 1 << place);
    for (index, block) in function.blocks.iter().enumerate() {
        let Terminator::Unrecovered {
            target: Some(destination),
            targets,
            values,
        } = &block.term
        else {
            continue;
        };
        let last = block
            .insn_count
            .checked_sub(1)
            .and_then(|last| function.insns.get((block.first_insn + last) as usize));
        if !targets.is_empty()
            || !last.is_some_and(|insn| tail_jumps.contains(&insn.address))
            || own.is_some_and(|own| own[index] != usize::MAX)
        {
            continue;
        }
        let mut mask = match changed(function, index) {
            Changed::No => unnamed,
            Changed::ByCalls => unnamed & preserved,
            Changed::Unknown => 0,
        };
        for &(loc, value) in values {
            if let Op::LiveIn(var) = function.value(value).op
                && var == loc.var()
                && let Some((_, bit)) = named.iter().find(|(known, _)| *known == var)
            {
                mask |= bit;
            }
        }
        if mask == 0 {
            continue;
        }
        match handed.iter_mut().find(|(known, _)| known == destination) {
            Some((_, known)) => *known |= mask,
            None => handed.push((*destination, mask)),
        }
    }
    handed.sort_unstable();
    handed
}

/// What may have changed a register the function does not name on the way from
/// the entry to a place.
enum Changed {
    No,
    /// Calls, which keep the registers the convention preserves.
    ByCalls,
    /// An instruction that is not modeled.
    Unknown,
}

/// What lies on the paths from the entry to the end of the block `index`.
fn changed(function: &Function, index: usize) -> Changed {
    match on_the_way(function, index) {
        (_, true) => Changed::Unknown,
        (true, false) => Changed::ByCalls,
        (false, false) => Changed::No,
    }
}

/// Whether a call lies on a path from the entry to the end of the block
/// `index`, and whether an instruction does that is not modeled.
fn on_the_way(function: &Function, index: usize) -> (bool, bool) {
    let mut seen = vec![false; function.blocks.len()];
    let mut work = vec![index];
    let (mut calls, mut open) = (false, false);
    while let Some(block) = work.pop() {
        if seen
            .get_mut(block)
            .is_none_or(|seen| std::mem::replace(seen, true))
        {
            continue;
        }
        let block = &function.blocks[block];
        for &id in &block.body {
            match function.value(id).op {
                Op::Call(_) => calls = true,
                Op::OpaqueEffect { .. } => open = true,
                _ => {}
            }
        }
        work.extend(block.preds.iter().map(|&pred| pred as usize));
    }
    (calls, open)
}

/// Whether the register `root`, which `function` does not name, is at the end
/// of the block `index` what it was at the entry.
pub(super) fn is_kept(
    function: &Function,
    index: usize,
    convention: CallConvention,
    root: &str,
) -> bool {
    match changed(function, index) {
        Changed::No => true,
        Changed::ByCalls => convention.preserves_register(root),
        Changed::Unknown => false,
    }
}

#[cfg(test)]
thread_local! {
    /// The steps from a load to its store, and the bodies read for a load.
    pub(super) static RELOAD_WORK: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// Whether the body loads what the store `store` put into its frame, a pop that
/// only drops the slot aside: a register that need not be preserved is stored
/// there to be used, not to be given back.
///
/// 32-bit x86 code passes arguments in the words above the return address. A
/// jump out of the function leaves them in place for the function it goes to,
/// so what is stored there is an argument of that one.
fn reloaded(function: &Function, store: ValueId) -> bool {
    let (Some(sp), Op::Store { addr, v, .. }) =
        (stack_pointer(function), &function.value(store).op)
    else {
        return false;
    };
    let Some(slot) = stack_offset(function, *addr, sp) else {
        return false;
    };
    let goes_on = |term: &Terminator| {
        !matches!(term, Terminator::Return { .. } | Terminator::NoReturn)
            && term.successors().is_empty()
    };
    if slot > 0
        && function.var_is(sp, "esp")
        && function.blocks.iter().any(|block| goes_on(&block.term))
    {
        return true;
    }
    let end = slot + i64::from(function.value(*v).bits.div_ceil(8));
    let over = |address: ValueId, bits: u16| {
        stack_offset(function, address, sp)
            .is_some_and(|at| at < end && slot < at + i64::from(bits.div_ceil(8)))
    };
    let fills = |id: ValueId| {
        matches!(function.value(id).op, Op::Store { addr, v, .. }
            if over(addr, function.value(v).bits))
    };
    let mut loads = Vec::new();
    let mut stores = 0;
    for &id in function.blocks.iter().flat_map(|block| &block.body) {
        match function.value(id).op {
            Op::Load { addr, mem } if over(addr, function.value(id).bits) => loads.push((id, mem)),
            Op::Store { .. } if fills(id) => stores += 1,
            _ => {}
        }
    }
    if loads.is_empty() {
        return false;
    }
    // The last store of the slot in front of a load is what the load finds.
    // Where paths join, it is this one if there is no other. Many loads can
    // stand behind the same stores, so each is passed only once.
    let mut known: Vec<Option<bool>> = vec![None; function.values.len()];
    let mut passed = Vec::new();
    let mut finds = |mut memory: ValueId| {
        let found = loop {
            if let Some(found) = known[memory as usize] {
                break found;
            }
            #[cfg(test)]
            RELOAD_WORK.with(|work| work.set((work.get().0 + 1, work.get().1)));
            passed.push(memory);
            memory = match &function.value(memory).op {
                Op::Store { .. } if memory == store => break true,
                Op::Store { .. } if fills(memory) => break false,
                Op::Store { mem_in, .. } => *mem_in,
                Op::Call(site) => site.mem,
                _ => break stores == 1,
            }
        };
        for memory in passed.drain(..) {
            known[memory as usize] = Some(found);
        }
        found
    };
    let mut read = None;
    // `only_sets` reads the whole body, so it is asked last: a load finds one
    // store at most, and a body can have many of both.
    loads.into_iter().any(|(load, memory)| {
        if !finds(memory) {
            return false;
        }
        let made = function
            .origins
            .members(function.value(load).origin)
            .first();
        // `pop r64` has one byte, or two. No other load from the stack does.
        let pops = made
            .and_then(|&made| function.insns.get(made as usize))
            .is_some_and(|insn| insn.size <= 2);
        let is_read = !pops
            || read
                .get_or_insert_with(|| super::made_room::instruction_reads(function, &[], &[]))
                .get(load as usize)
                .is_none_or(|read| *read);
        // `and dword ptr [slot], 0` sets the slot, whatever is in it.
        is_read && !only_sets(function, load)
    })
}

/// Whether `value` is only taken by operations that give the same for every
/// value.
fn only_sets(function: &Function, value: ValueId) -> bool {
    #[cfg(test)]
    RELOAD_WORK.with(|work| work.set((work.get().0, work.get().1 + 1)));
    let mut sets = false;
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            let op = &function.value(id).op;
            let mut takes = false;
            op.for_each_operand(|operand| takes |= operand == value);
            if !takes {
                continue;
            }
            match *op {
                Op::Bin(op, a, b) | Op::Flags { op, a, b, .. }
                    if gives_the_same(function, op, a, b) =>
                {
                    sets = true;
                }
                _ => return false,
            }
        }
        let mut leaves = false;
        block
            .term
            .for_each_operand(|operand| leaves |= operand == value);
        if leaves {
            return false;
        }
    }
    sets
}

/// What the function does with values that is no read of one.
struct Uses {
    /// The joins that take a value: of two paths, or of what an instruction
    /// writes where its condition holds and leaves where it does not.
    joins: Takers,
    /// The values that are cut out of a value.
    cuts: Takers,
}

/// Values and what takes them.
struct Takers {
    /// For each value the number of its last row,
    last: Vec<u32>,
    /// and the rows: what takes it, and the number of the one before.
    rows: Vec<(ValueId, u32)>,
}

impl Takers {
    /// No row.
    const NONE: u32 = u32::MAX;

    fn new(values: usize) -> Self {
        Self {
            last: vec![Self::NONE; values],
            rows: Vec::new(),
        }
    }

    fn add(&mut self, value: ValueId, taker: ValueId) {
        let row = self.rows.len() as u32;
        let before = std::mem::replace(&mut self.last[value as usize], row);
        self.rows.push((taker, before));
    }

    fn of(&self, value: ValueId) -> impl Iterator<Item = ValueId> {
        let mut row = self.last[value as usize];
        std::iter::from_fn(move || {
            let (taker, before) = *self.rows.get(row as usize)?;
            row = before;
            Some(taker)
        })
    }
}

impl Uses {
    fn of(function: &Function) -> Self {
        let count = function.values.len();
        let (mut joins, mut cuts) = (Takers::new(count), Takers::new(count));
        for (id, value) in function.values.iter().enumerate() {
            let id = id as ValueId;
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs {
                        joins.add(input, id);
                    }
                }
                Op::Select { t, f, .. } => {
                    joins.add(*t, id);
                    joins.add(*f, id);
                }
                Op::Ext { v, .. } | Op::Extract { v, .. } => {
                    cuts.add(*v, id);
                }
                _ => {}
            }
        }
        Self { joins, cuts }
    }
}

/// [`Body::listed`] of every value.
fn listed(function: &Function) -> BTreeMap<ValueId, u32> {
    let mut found = BTreeMap::new();
    let mut list = |var: VarId, value: ValueId| {
        if function.value(value).op == Op::LiveIn(var) {
            *found.entry(value).or_insert(0) += 1;
        }
    };
    let mut site = |site: &CallSite| {
        for arg in &site.args {
            let ArgLoc::Register(var) = arg.loc;
            list(var, arg.value);
        }
    };
    for value in &function.values {
        if let Op::Call(call) = &value.op {
            site(call);
        }
    }
    for block in &function.blocks {
        if let Terminator::TailCall { site: call, .. } = &block.term {
            site(call);
        }
    }
    for block in &function.blocks {
        let (Terminator::Return { values, .. }
        | Terminator::TailCall { values, .. }
        | Terminator::Unrecovered { values, .. }) = &block.term
        else {
            continue;
        };
        for &(loc, value) in values {
            list(loc.var(), value);
        }
    }
    found
}

/// The answer about `function` itself, which was built from `ir`, with what the
/// functions it jumps to read and leave. There is one only where one of the
/// registers is used for more than a save, or a way out finds one changed, in
/// the function as it was built, or where `jumps` says that a function it jumps
/// to has an answer.
///
/// `callees` would lift and build the whole body a second time. So that is done
/// only where the answer needs more than the function at hand: what others
/// leave or save for it, and whether Go or Swift made it, which only a function
/// with a name of its own can be.
pub(crate) fn own(
    function: &Function,
    ir: &FunctionIr,
    convention: Option<CallConvention>,
    jumps: bool,
    callees: &dyn CalleeSource,
) -> Option<SideRegisters> {
    let convention = convention.filter(|&convention| !registers(convention).is_empty())?;
    let used = is_used(function, convention, false);
    if !jumps && !used && !is_changed(function, convention) {
        return None;
    }
    let kind = any_kind(convention);
    if !jumps && !asks_callees() && !super::left_registers::leaves(function, kind) {
        let alone = if used {
            read_alone(function, ir, kind)
        } else {
            SideRegisters::default()
        };
        if alone == SideRegisters::default() {
            return None;
        }
        if matches!(
            callees.start(function.entry),
            None | Some(super::calls::Start::Fragment)
        ) {
            return Some(alone);
        }
    }
    callees.side_registers(function.entry, convention)
}

/// What the code of `function` itself reads, which leaves nothing. A register
/// that a function it calls has saved for it is among them.
fn read_alone(function: &Function, ir: &FunctionIr, convention: CallConvention) -> SideRegisters {
    let body_values = function.blocks.iter().flat_map(|block| &block.body);
    let stores: Vec<(ValueId, ValueId)> = body_values
        .filter_map(|&id| match function.value(id).op {
            Op::Store { v, .. } => Some((v, id)),
            _ => None,
        })
        .collect();
    let mut reads = body(function, convention, &stores, &[]);
    leave_vector_count(&mut reads, ir, convention);
    SideRegisters {
        read: reads.read,
        dumped: reads.dumped,
        variadic: reads.variadic,
        ..SideRegisters::default()
    }
}

/// Whether the function `ir` goes on with all of the register its result is in:
/// its header declares RAX, or it is a landing pad, which gets no header of its
/// own. Such a part of a function can mean the bits its other part made, so its
/// result is not narrowed to AL or AX (`narrow_results`). EAX of 32-bit x86 code
/// says nothing of that kind: GCC passes the first argument of a function that
/// only its own file calls there. `own` is the answer of [`own`].
pub(crate) fn keeps_result(
    ir: &FunctionIr,
    side: Option<&GraphSideInfo>,
    profile: &SemanticProfile,
    own: Option<SideRegisters>,
) -> bool {
    if side.is_some_and(|side| side.landing_pad) {
        return true;
    }
    let Some(own) = own.filter(|own| own.read != 0) else {
        return false;
    };
    convention(ir, side, profile)
        .is_some_and(|convention| names(convention, own.read).any(|root| root == "rax"))
}

/// Whether `function` uses what a register of this layer held at the entry for
/// anything but a save. With `preserved` only the registers that the convention
/// preserves count.
pub(super) fn is_used(function: &Function, convention: CallConvention, preserved: bool) -> bool {
    // How often each such value is used, and whether the register is one that
    // the convention preserves.
    let mut received: BTreeMap<ValueId, (u32, bool)> = BTreeMap::new();
    for (id, value) in function.values.iter().enumerate() {
        if value.uses != 0
            && let Op::LiveIn(var) = value.op
            && let Variable::Register { root } = &function.vars[usize::from(var)].variable
            && bit(convention, root).is_some()
        {
            let kept = convention.preserves_register(root);
            if kept || !preserved {
                received.insert(id as ValueId, (value.uses, kept));
            }
        }
    }
    if received.is_empty() {
        return false;
    }
    let listed = listed(function);
    let sp = stack_pointer(function);
    for (id, (used, _)) in &mut received {
        *used = used.saturating_sub(listed.get(id).copied().unwrap_or(0));
    }
    for value in &function.values {
        if let Op::Store { addr, v, .. } = value.op
            && let Some((used, true)) = received.get_mut(&v)
            && sp.is_some_and(|sp| stack_offset(function, addr, sp).is_some())
        {
            *used = used.saturating_sub(1);
        }
    }
    received.values().any(|&(used, _)| used != 0)
}

/// Whether a way out of `function` finds a register that the convention
/// preserves with something else in it than at the entry, or lists one for the
/// caller (`left_registers::observed`).
fn is_changed(function: &Function, convention: CallConvention) -> bool {
    let sp = stack_pointer(function);
    // The registers whose value at the entry is stored somewhere.
    let stored = OnceCell::new();
    let is_stored = |var: VarId| {
        let stored: &BTreeSet<VarId> = stored.get_or_init(|| {
            let values = function.values.iter();
            let kept = values.filter_map(|value| match value.op {
                Op::Store { v, .. } => match function.value(v).op {
                    Op::LiveIn(received) => Some(received),
                    _ => None,
                },
                _ => None,
            });
            kept.collect()
        });
        stored.contains(&var)
    };
    function.blocks.iter().any(|block| {
        let (Terminator::Return { values, .. }
        | Terminator::TailCall { values, .. }
        | Terminator::IndirectJump { values, .. }
        | Terminator::Unrecovered { values, .. }) = &block.term
        else {
            return false;
        };
        values.iter().any(|&(loc, value)| {
            let var = match loc {
                RetLoc::Left(_) => return true,
                RetLoc::Preserved(var) | RetLoc::Live(var) => var,
                _ => return false,
            };
            let Variable::Register { root } = &function.vars[usize::from(var)].variable else {
                return false;
            };
            if bit(convention, root).is_none() || !convention.preserves_register(root) {
                return false;
            }
            match function.value(value).op {
                Op::LiveIn(received) => received != var,
                Op::Unknown { .. } | Op::CallResult { .. } => false,
                // Given back from where it was saved. What a function without
                // a save of its own loads there is something else.
                Op::Load { addr, .. } => {
                    let offset = sp.and_then(|sp| stack_offset(function, addr, sp));
                    let own = offset.is_some_and(|offset| is_own_frame(convention, offset));
                    !own || !is_stored(var)
                }
                _ => true,
            }
        })
    })
}

/// Some values of a function, a bit for each: every operand of the function is
/// looked up in it.
struct ValueSet(Vec<u64>);

impl ValueSet {
    /// `value` alone, of a function with `count` values.
    fn of(count: usize, value: ValueId) -> Self {
        let mut set = Self(vec![0; count.div_ceil(64)]);
        set.insert(value);
        set
    }

    /// Whether `value` is new to it.
    fn insert(&mut self, value: ValueId) -> bool {
        let bit = 1 << (value % 64);
        let Some(word) = self.0.get_mut(value as usize / 64) else {
            return false;
        };
        let new = *word & bit == 0;
        *word |= bit;
        new
    }

    fn contains(&self, value: ValueId) -> bool {
        let word = self.0.get(value as usize / 64);
        word.is_some_and(|word| word >> (value % 64) & 1 != 0)
    }
}

/// Looks for the reads of what one register held at the entry.
struct Reader<'a, 'f> {
    function: &'a Function,
    register: VarId,
    /// Whether the convention preserves it.
    preserved: bool,
    /// The values that are what it held, on some path.
    whole: ValueSet,
    /// Those, and what is cut out of them. Cutting is no read yet: every
    /// instruction that names a part of a register does it, also `xor eax,
    /// eax`.
    held: ValueSet,
    /// Whether the function has saved the register on every path to the start
    /// of a block.
    saved: Vec<bool>,
    sp: Option<VarId>,
    /// What it held, to ask whether a store puts it away
    /// ([`Body::is_put_away`]). `None` for a value that was loaded again.
    entry: Option<(ValueId, &'a Body<'f>)>,
}

impl<'a, 'f> Reader<'a, 'f> {
    /// For the register whose value at the entry is `received`.
    fn new(body: &'a Body<'f>, received: ValueId, preserved: bool) -> Self {
        let function = body.function;
        let register = match function.value(received).op {
            Op::LiveIn(var) => var,
            _ => VarId::MAX,
        };
        let mut reader = Self::loaded(body, received, register);
        reader.preserved = preserved;
        reader.saved = vec![preserved; function.blocks.len()];
        reader.entry = Some((received, body));
        if let Some(entry) = reader.saved.first_mut() {
            *entry = false;
        }
        // A register that need not be preserved is not saved, but spilled.
        if !preserved {
            return reader;
        }
        let saves: Vec<bool> = function
            .blocks
            .iter()
            .map(|block| block.body.iter().any(|&id| reader.saves(id)))
            .collect();
        // Every round only takes away, so this ends.
        loop {
            let mut changed = false;
            for (index, block) in function.blocks.iter().enumerate().skip(1) {
                let kept = block.preds.iter().all(|&pred| {
                    let pred = pred as usize;
                    reader.saved[pred] || saves[pred]
                });
                if reader.saved[index] && !kept {
                    reader.saved[index] = false;
                    changed = true;
                }
            }
            if !changed {
                return reader;
            }
        }
    }

    /// For `value`, which was in `register` at the entry and is so again where
    /// the function has loaded it into that one.
    fn loaded(body: &'a Body<'f>, value: ValueId, register: VarId) -> Self {
        let uses = body.uses();
        let reached = |from: &[&Takers]| {
            let mut reached = ValueSet::of(body.function.values.len(), value);
            let mut waiting = vec![value];
            while let Some(id) = waiting.pop() {
                let next = from.iter().flat_map(|takers| takers.of(id));
                waiting.extend(next.filter(|&next| reached.insert(next)));
            }
            reached
        };
        Self {
            function: body.function,
            register,
            preserved: false,
            whole: reached(&[&uses.joins]),
            held: reached(&[&uses.joins, &uses.cuts]),
            saved: Vec::new(),
            sp: body.sp,
            entry: None,
        }
    }

    /// Whether the function does anything with the value but to leave it in its
    /// register and to put it on `stack` again. Those stores go to `stores`.
    fn goes_on(&self, stack: &Stack, stores: &mut Vec<ValueId>) -> bool {
        self.function.blocks.iter().any(|block| {
            let mut body = block.body.iter();
            body.any(|&id| match self.function.value(id).op {
                Op::Store { addr, v, .. } if self.whole.contains(v) && stack.has(addr) => {
                    if !stores.contains(&id) {
                        stores.push(id);
                    }
                    false
                }
                _ => self.takes(id),
            }) || self.leaves(&block.term)
        })
    }

    fn holds(&self, id: ValueId) -> bool {
        self.held.contains(id)
    }

    /// Whether `value` is more than the register as the function received it,
    /// listed under its own name.
    fn hands(&self, var: VarId, value: ValueId) -> bool {
        self.holds(value) && !(var == self.register && self.whole.contains(value))
    }

    /// Whether `id` stores the register into the function's own frame. Where
    /// the place of the frame is not known, that is only said of the value
    /// that the register held at the entry.
    fn saves(&self, id: ValueId) -> bool {
        let Op::Store { addr, v, .. } = self.function.value(id).op else {
            return false;
        };
        self.whole.contains(v)
            && (self.in_frame(addr)
                || self
                    .entry
                    .is_some_and(|(received, body)| v == received && body.is_put_away(id, v)))
    }

    fn in_frame(&self, address: ValueId) -> bool {
        self.sp
            .is_some_and(|sp| stack_offset(self.function, address, sp).is_some())
    }

    /// Whether some instruction reads the entry value where the function has
    /// not saved the register, among those that `own` counts if it is given.
    fn reads(&self, own: Option<&[usize]>) -> bool {
        self.function
            .blocks
            .iter()
            .enumerate()
            .any(|(index, block)| {
                let mut saved = self.saved[index];
                let own = own.map_or(usize::MAX, |own| own[index]);
                for &id in block.body.iter().take(own) {
                    if self.saves(id) {
                        // What a register that need not be preserved is stored for
                        // shows where the slot is read.
                        if self.preserved {
                            saved = true;
                        } else if !saved && reloaded(self.function, id) {
                            return true;
                        }
                    } else if !saved && self.takes(id) {
                        return true;
                    }
                }
                !saved && own == usize::MAX && self.leaves(&block.term)
            })
    }

    /// Whether the operation `id` reads the value.
    fn takes(&self, id: ValueId) -> bool {
        let function = self.function;
        match &function.value(id).op {
            Op::Phi { .. } | Op::Ext { .. } | Op::Extract { .. } => false,
            Op::Select { c, .. } => self.holds(*c),
            Op::Call(site) => self.given(site),
            // The bits around the part that is written.
            Op::Insert { v, .. } => self.holds(*v),
            Op::Bin(op, a, b) | Op::Flags { op, a, b, .. }
                if gives_the_same(function, *op, *a, *b) =>
            {
                false
            }
            Op::Intrinsic { name, .. }
                if function
                    .intrinsics
                    .get(*name as usize)
                    .is_some_and(asks_the_kernel) =>
            {
                false
            }
            op => {
                let mut takes = false;
                op.for_each_operand(|operand| takes |= self.holds(operand));
                takes
            }
        }
    }

    /// Whether a call goes through the value, or finds it copied into another
    /// register. That it finds the register as it was is no read.
    fn given(&self, site: &CallSite) -> bool {
        matches!(site.target, Target::Indirect { value } if self.holds(value))
            || site.args.iter().any(|arg| {
                let ArgLoc::Register(var) = arg.loc;
                self.hands(var, arg.value)
            })
    }

    fn leaves(&self, term: &Terminator) -> bool {
        match term {
            Terminator::Jump(_) | Terminator::NoReturn => false,
            Terminator::Branch { cond, .. } => self.holds(*cond),
            Terminator::Switch { sel, .. } => self.holds(*sel),
            Terminator::IndirectJump { target, .. } => self.holds(*target),
            Terminator::TailCall { site, words, .. } => {
                self.given(site) || words.iter().any(|&word| self.holds(word))
            }
            // A copy in the register of the result, or in one that the
            // caller finds changed (`left_registers`), or the address the
            // function returns to.
            Terminator::Return { values, target, .. } => {
                target.is_some_and(|target| self.holds(target))
                    || values.iter().any(|&(loc, value)| {
                        matches!(
                            loc,
                            RetLoc::Integer(_)
                                | RetLoc::Second(_)
                                | RetLoc::Vector(_)
                                | RetLoc::Preserved(_)
                        ) && self.hands(loc.var(), value)
                    })
            }
            Terminator::Unrecovered { .. } => false,
        }
    }
}

/// Whether the instruction is a system call. Its list names what the kernel
/// may read.
fn asks_the_kernel(def: &IntrinsicDef) -> bool {
    let IntrinsicDef::Effect { effect, .. } = def else {
        return false;
    };
    matches!(
        **effect,
        Effect::X86System {
            op: X86SystemOp::Syscall
                | X86SystemOp::WindowsSystemCall
                | X86SystemOp::LinuxSystemCall,
            ..
        } | Effect::Aarch64System {
            op: Aarch64SystemOp::SupervisorCall
                | Aarch64SystemOp::HypervisorCall
                | Aarch64SystemOp::SecureMonitorCall,
            ..
        } | Effect::Arm32System {
            op: Arm32SystemOp::SupervisorCall,
            ..
        }
    )
}

pub(super) fn stack_pointer(function: &Function) -> Option<VarId> {
    (0..function.vars.len() as VarId).find(|&var| {
        ["rsp", "sp", "arm_r13", "esp"]
            .iter()
            .any(|name| function.var_is(var, name))
    })
}

/// What a function does with the registers of [`registers`], those it jumps to
/// included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SideRegisters {
    /// Registers whose entry value it reads.
    pub read: u32,
    /// [`EntryReads::dumped`] of the function itself.
    pub dumped: bool,
    /// [`EntryReads::variadic`] of the function itself.
    pub variadic: bool,
    /// It reads a register that Swift passes something in ([`swift_role`]),
    /// and a symbol table gives it a mangled name of Swift.
    pub swift: bool,
    /// The registers it leaves changed for its caller (`left_registers`).
    pub left: Left,
}

impl SideRegisters {
    const DUMPED: u64 = 1 << 32;
    const VARIADIC: u64 = 1 << 33;
    /// The two masks of [`Left`] follow.
    const LEFT: u64 = 1 << 34;
    const SWIFT: u64 = 1 << 35;

    /// Whether it reads a register that Swift passes something in.
    pub(crate) fn may_be_swift(self, convention: CallConvention) -> bool {
        names(convention, self.read).any(|root| swift_role(root).is_some())
    }

    /// The numbers that stand for the answer in a log: one, or three.
    pub(crate) fn codes(self) -> impl Iterator<Item = u64> {
        let flag = |set: bool, flag: u64| if set { flag } else { 0 };
        let leaves = self.left != Left::default();
        let code = u64::from(self.read)
            | flag(self.dumped, Self::DUMPED)
            | flag(self.variadic, Self::VARIADIC)
            | flag(self.swift, Self::SWIFT)
            | flag(leaves, Self::LEFT);
        let left = [u64::from(self.left.some), u64::from(self.left.all)];
        std::iter::once(code).chain(left.into_iter().filter(move |_| leaves))
    }

    /// The answer that `next` reads the numbers of. `None` for numbers that
    /// stand for none, or for an empty one, which is not kept.
    pub(crate) fn from_codes<E>(
        mut next: impl FnMut() -> Result<u64, E>,
    ) -> Result<Option<Self>, E> {
        let code = next()?;
        let mut answer = Self {
            read: code as u32,
            dumped: code & Self::DUMPED != 0,
            variadic: code & Self::VARIADIC != 0,
            swift: code & Self::SWIFT != 0,
            left: Left::default(),
        };
        let mut fits = code != 0 && code < Self::SWIFT << 1;
        if code & Self::LEFT != 0 {
            let (some, all) = (next()?, next()?);
            answer.left = Left {
                some: some as u32,
                all: all as u32,
            };
            fits &= some | all != 0 && u32::try_from(some | all).is_ok();
        }
        Ok(fits.then_some(answer))
    }
}

/// Takes RAX out of what the body of `ir` reads if it only looks there for how
/// many vector registers a variadic call used.
pub(super) fn leave_vector_count(
    found: &mut EntryReads,
    ir: &FunctionIr,
    convention: CallConvention,
) {
    if convention == CallConvention::SysvAmd64
        && let Some(rax) = bit(convention, "rax")
        && found.read & rax != 0
        && super::xmm_results::variadic_spill(ir).is_some()
    {
        found.read &= !rax;
        found.variadic = true;
    }
}

/// The answer for the function at `entry`, from its body and those it jumps
/// to, each asked about the registers that still hold there what they held at
/// the entry of the first. What a body beyond the bound reads, or one that is
/// not known, is not in it: the answer names what is seen to be read, and no
/// more. What they leave is not in it either (`left_registers::resolve`).
pub(crate) fn resolve(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<EntryReads>,
) -> SideRegisters {
    let mut found = SideRegisters::default();
    let mut asked: BTreeMap<u64, u32> = BTreeMap::from([(entry, u32::MAX)]);
    let mut waiting = VecDeque::from([(entry, u32::MAX)]);
    let mut bodies = 0;
    while let Some((address, mask)) = waiting.pop_front() {
        if bodies == MAX_BODIES {
            break;
        }
        bodies += 1;
        let Some(reads) = body(address) else {
            continue;
        };
        found.read |= reads.read & mask;
        if address == entry {
            found.dumped = reads.dumped;
            found.variadic = reads.variadic;
        }
        for (destination, handed) in reads.handed {
            // What is known to be read needs no second look.
            let handed = handed & mask & !found.read;
            let known = asked.entry(destination).or_insert(0);
            if handed & !*known != 0 {
                *known |= handed;
                waiting.push_back((destination, handed));
            }
        }
    }
    found
}

/// What the functions that one calls and jumps to do with the registers of
/// this layer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Asked {
    /// The registers that each direct call and jump gives to a function that
    /// reads them, by the address of the instruction, for the builder
    /// (`xmm_results::Sites::entry_inputs`). X8 is left to `result_addresses`.
    pub inputs: BTreeMap<u64, Vec<&'static str>>,
    /// What the functions called leave, by address (`left_registers`).
    pub left: BTreeMap<u64, (CallConvention, Left)>,
    /// The registers that each call finds set on every way out, by its address
    /// (`xmm_results::Sites::left_behind`).
    pub behind: BTreeMap<u64, Vec<&'static str>>,
    /// A function jumped to reads or leaves such a register.
    pub jumps: bool,
}

/// Whether a function asks those it calls what they read beside their
/// arguments. Its calls then show it, and the headers declare it. Off: the
/// question needs the whole body of each callee once more, which was up to a
/// third of all the work on some files, for a handful of texts.
const ASKS_CALLEES: bool = false;

#[cfg(test)]
std::thread_local! {
    /// Turns [`ASKS_CALLEES`] on for this thread.
    static ASKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `work` as with [`ASKS_CALLEES`].
#[cfg(test)]
pub(super) fn asking_callees<T>(work: impl FnOnce() -> T) -> T {
    let before = ASKED.with(|asked| asked.replace(true));
    let done = work();
    ASKED.with(|asked| asked.set(before));
    done
}

/// [`ASKS_CALLEES`], which a test can turn on.
pub(super) fn asks_callees() -> bool {
    #[cfg(test)]
    if ASKED.with(std::cell::Cell::get) {
        return true;
    }
    ASKS_CALLEES
}

/// Whether a function under `convention` asks those it calls what they leave
/// changed (`left_registers`), so that it shows it behind the call. Not on
/// x86-64 and 32-bit x86: the answer needs the bodies of the callees, and no
/// caller in seven files, `ntdll.dll` and Python among them, had one to show.
pub(super) fn asks_what_is_left(convention: CallConvention) -> bool {
    use CallConvention as C;
    asks_callees() || !matches!(convention, C::SysvAmd64 | C::MicrosoftX64 | C::I386(_))
}

/// Asks about the direct calls and jumps out of `ir` that `asks` names.
/// `image` is the convention of the function itself, for its jumps.
pub(super) fn sites(
    ir: &FunctionIr,
    image: Option<CallConvention>,
    asks: &Asks,
    callees: &dyn CalleeSource,
) -> Asked {
    let mut asked = Asked::default();
    if *asks == Asks::default() {
        return asked;
    }
    let Some(image) = image.filter(|&image| !registers(image).is_empty()) else {
        return asked;
    };
    let starts: BTreeSet<u64> = ir.blocks.iter().map(|block| block.start).collect();
    // A function may call another one thousands of times.
    let mut known: InputMap<u64, (CallConvention, Option<SideRegisters>)> = InputMap::default();
    let mut ask = |at: u64, target: u64, convention: CallConvention, call: bool| {
        let reads = asks.inputs.has(at);
        if !(reads || call && asks.left) {
            return;
        }
        let answer = match known.get(&target) {
            Some(&(under, answer)) if under == convention => answer,
            _ => {
                let answer = callees.side_registers(target, convention);
                known.insert(target, (convention, answer));
                answer
            }
        };
        let Some(answer) = answer else {
            return;
        };
        // The size a stack probe is given, and nothing else is.
        if callees.msvc_x64_helper(target).is_some()
            || matches!(convention, CallConvention::I386(call) if call.kind == I386Kind::StackProbe)
        {
            return;
        }
        asked.jumps |= !call;
        let read = if reads { answer.read } else { 0 };
        let mut wanted: Vec<&'static str> = names(convention, read).collect();
        wanted.retain(|&root| root != result_addresses::REGISTER);
        if !wanted.is_empty() {
            asked.inputs.insert(at, wanted);
        }
        if call && answer.left != Left::default() {
            asked.left.insert(target, (convention, answer.left));
            let names: Vec<_> = left_names(convention, answer.left.all).collect();
            if !names.is_empty() {
                asked.behind.insert(at, names);
            }
        }
    };
    for block in &ir.blocks {
        for instruction in &block.instructions {
            for effect in &instruction.effects {
                match effect {
                    Effect::AbiCall {
                        target: ControlTarget::Direct { address },
                        convention,
                        ..
                    } => ask(instruction.address, *address, *convention, true),
                    Effect::Branch {
                        target: ControlTarget::Direct { address },
                        ..
                    }
                    | Effect::Aarch64Branch {
                        target: address, ..
                    } if !starts.contains(address) => {
                        ask(instruction.address, *address, image, false);
                    }
                    _ => {}
                }
            }
        }
    }
    asked
}

/// What the text says of the registers of this layer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EntryRegisters {
    /// Whether the text says what the registers it shows as received are. Not
    /// under the outputs of an earlier release, and not for a landing pad,
    /// whose notes say it.
    asked: bool,
    /// The convention the function was looked at under ([`convention`]).
    convention: Option<CallConvention>,
    /// The registers the header declares behind the parameters.
    pub declared: Vec<(VarId, &'static str)>,
    /// What the function is, where that says what it finds in a register.
    kind: Kind,
    /// Whether its name is one of Swift, whose convention gives two of the
    /// declared registers a meaning ([`swift_role`]).
    swift: bool,
    /// The calls whose callee reads a register that holds something unknown,
    /// by address, with the registers.
    pub unknown: Vec<(u64, Vec<&'static str>)>,
    /// Of these calls the ones whose argument an outlined fragment has set,
    /// with the name of the fragment ([`set_by_fragments`]).
    pub fragments: BTreeMap<u64, String>,
}

/// What a function is that asks for no register it names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Kind {
    #[default]
    Plain,
    /// Variadic under System V AMD64.
    Variadic,
    /// The stack probe of Microsoft x64.
    Probe,
    /// It stores the registers of its caller ([`EntryReads::dumped`]).
    Dump,
}

/// What a register holds at the entry that is no parameter and has a meaning
/// of its own.
fn role(kind: Kind, convention: CallConvention, root: &str) -> Option<&'static str> {
    use CallConvention as C;
    let go_arm64 = convention == C::GoInternalArm64;
    let go_amd64 = convention == C::GoInternalAmd64;
    match (kind, root) {
        (Kind::Variadic, "rax") => {
            Some("al holds how many vector registers the call of this variadic function used")
        }
        (Kind::Probe, "rax") => Some("rax holds the size of the frame to probe"),
        (Kind::Dump, _) if convention.preserves_register(root) => {
            Some("the registers stored as received are those of the caller")
        }
        (_, "x28") if go_arm64 => Some("x28 holds the goroutine"),
        (_, "x26") if go_arm64 => Some("x26 holds the context of a closure"),
        (_, "r14") if go_amd64 => Some("r14 holds the goroutine"),
        (_, "rdx") if go_amd64 => Some("rdx holds the context of a closure"),
        (_, "x30") => Some("x30 holds the return address"),
        (_, "arm_r14") => Some("arm_r14 holds the return address"),
        _ => None,
    }
}

/// What Swift passes in a register that the platform's convention passes
/// nothing in. The header declares it like any other.
fn swift_role(root: &str) -> Option<&'static str> {
    match root {
        "x20" => Some("x20 holds self or the context of a closure, as Swift passes it"),
        "r13" => Some("r13 holds self or the context of a closure, as Swift passes it"),
        "x21" => Some("x21 holds the error of a function that throws, as Swift passes it"),
        "r12" => Some("r12 holds the error of a function that throws, as Swift passes it"),
        _ => None,
    }
}

/// Whether the text of a function under `convention` says what `root` is where
/// it names the register for what it held at the entry.
fn is_told(convention: CallConvention, root: &str) -> bool {
    bit(convention, root).is_some()
        || role(Kind::Plain, convention, root).is_some()
        // A function whose callers are all known can get a number there.
        || matches!(convention, CallConvention::I386(_)) && root.starts_with("xmm")
}

/// Gives the recovered calls of `table` what their callees read beside the
/// arguments, as the builder listed it for `sites`, and finds what the header
/// of `function` declares, which gets no header of its own if it is a landing
/// pad. Where a callee reads a register that holds something unknown at the
/// call, the function is partial. Behind `result_addresses::settle`, which has
/// X8. `own` is the answer of [`own`].
pub(crate) fn settle(
    function: &mut Function,
    table: &mut CallTable,
    convention: Option<CallConvention>,
    sites: &BTreeMap<u64, Vec<&'static str>>,
    landing_pad: bool,
    own: Option<SideRegisters>,
    callees: &dyn CalleeSource,
) {
    let mut found = EntryRegisters {
        asked: !landing_pad,
        convention,
        ..EntryRegisters::default()
    };
    if !sites.is_empty() {
        give(function, table, sites, &mut found);
    }
    set_by_fragments(function, table, callees, &mut found);
    if let Some(convention) = convention
        && !landing_pad
        && !registers(convention).is_empty()
    {
        if callees.msvc_x64_helper(function.entry) == Some(MsvcX64Helper::StackProbe) {
            found.kind = Kind::Probe;
        } else if let Some(own) = own {
            if own.variadic {
                found.kind = Kind::Variadic;
            } else if own.dumped {
                found.kind = Kind::Dump;
            }
            // The address of a result is the first parameter already.
            let addresses = table.result_addresses.as_ref();
            let address = addresses.is_some_and(|found| found.own.is_some());
            let read = if asks_callees() { own.read } else { 0 };
            found.declared = names(convention, read)
                .filter(|&root| !(address && root == result_addresses::REGISTER))
                .map(|root| (register(function, root).unwrap_or(VarId::MAX), root))
                .collect();
            found.swift = own.swift;
        }
    }
    if !found.unknown.is_empty() {
        for (address, _) in &found.unknown {
            super::m68k_results::add_issue(function, IssueKind::CalleeInputUnknown, *address);
        }
        function
            .issues
            .sort_by_key(|issue| (issue.kind, issue.address));
        if function.status == Status::Complete {
            function.status = Status::Partial;
        }
    }
    table.entry_registers = found;
}

/// The recovered calls and tail calls of `function`, each with its block and its
/// place in `table`.
fn sites_of<'f>(function: &'f Function, table: &CallTable) -> Vec<(usize, &'f CallSite, usize)> {
    let mut found = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        let calls = block
            .body
            .iter()
            .filter_map(|&id| match &function.value(id).op {
                Op::Call(site) => Some((&**site, table.place_of_value(id)?)),
                _ => None,
            });
        let jump = match &block.term {
            Terminator::TailCall { site, .. } => table
                .place_of_block(index as BlockId)
                .map(|place| (&**site, place)),
            _ => None,
        };
        let sites = calls.chain(jump);
        found.extend(sites.map(|(site, place)| (index, site, place)));
    }
    found
}

/// What `site` lists for `root`, with the register.
fn passed(function: &Function, site: &CallSite, root: &str) -> Option<(VarId, ValueId)> {
    let var = register(function, root)?;
    let mut args = site.args.iter();
    let arg = args.find(|arg| arg.loc == ArgLoc::Register(var))?;
    Some((var, arg.value))
}

fn give(
    function: &Function,
    table: &mut CallTable,
    sites: &BTreeMap<u64, Vec<&'static str>>,
    found: &mut EntryRegisters,
) {
    let mut left = result_addresses::MAX_STEPS;
    for (_, site, place) in sites_of(function, table) {
        let call = &mut table.calls[place];
        let Some(insn) = function.insns.get(call.instruction as usize) else {
            continue;
        };
        let mut unknown = Vec::new();
        for &root in sites.get(&insn.address).into_iter().flatten() {
            let var = register(function, root);
            // Shown with the call for another reason.
            if call.carried.is_some_and(|carried| {
                var.is_some_and(|var| carried.place == ArgPlace::Register(var))
            }) {
                continue;
            }
            match passed(function, site, root) {
                Some((var, value)) if result_addresses::is_known(function, value, &mut left) => {
                    call.inputs.push(RecoveredArg {
                        unknown: false,
                        place: ArgPlace::Register(var),
                        float: None,
                        value,
                        confidence: Confidence::Medium,
                    });
                }
                _ => unknown.push(root),
            }
        }
        if !unknown.is_empty() {
            found.unknown.push((insn.address, unknown));
        }
    }
}

/// Finds the arguments that a call gets from a fragment called before it.
/// LLVM's outliner moves instructions out of several functions, and what they
/// set stays in the registers for the code behind the call
/// (`result_addresses::is_outlined`). By the convention an argument register
/// holds nothing there, so the text ends the list of the next call in front of
/// it. Only a register that the callee is known to read counts.
fn set_by_fragments(
    function: &Function,
    table: &CallTable,
    callees: &dyn CalleeSource,
    found: &mut EntryRegisters,
) {
    const CONVENTION: CallConvention = CallConvention::Aapcs64;
    let calls = table.calls.iter();
    let fragments: BTreeMap<InsnIx, &str> = calls
        .filter(|call| call.convention == Some(CONVENTION))
        .filter_map(|call| Some((call.instruction, call.name.as_deref()?)))
        .filter(|(_, name)| result_addresses::is_outlined(name))
        .collect();
    if fragments.is_empty() {
        return;
    }
    let mut left = result_addresses::MAX_STEPS;
    let mut last: Option<(usize, Option<&str>)> = None;
    for (block, site, place) in sites_of(function, table) {
        let call = &table.calls[place];
        // The fragment, if the call right before this one is of one.
        let before = last
            .replace((block, fragments.get(&call.instruction).copied()))
            .filter(|&(earlier, _)| earlier == block)
            .and_then(|(_, name)| name);
        let (Some(target), Some(insn)) =
            (call.target, function.insns.get(call.instruction as usize))
        else {
            continue;
        };
        if site.convention != Some(CONVENTION) || call.arity == Source::Prototype {
            continue;
        }
        let mut lost: Vec<(u32, &'static str)> = Vec::new();
        let mut from = None;
        for (index, &root) in argument_registers(CONVENTION).iter().enumerate() {
            let name = match passed(function, site, root) {
                Some((var, value)) => {
                    let mut shown = call.args.iter();
                    if shown.any(|arg| arg.place == ArgPlace::Register(var)) {
                        continue;
                    }
                    left_by(function, value, &fragments, &mut left)
                }
                // Nothing the function has done sets the register.
                None => before,
            };
            if let Some(name) = name {
                lost.push((1 << index, root));
                from = Some(name);
            }
        }
        let Some(name) = from else { continue };
        let read = callees.argument_reads(target, CONVENTION).unwrap_or(0);
        lost.retain(|(bit, _)| read & bit != 0);
        if !lost.is_empty() {
            let roots = lost.into_iter().map(|(_, root)| root).collect();
            found.unknown.push((insn.address, roots));
            found.fragments.insert(insn.address, name.to_owned());
        }
    }
}

/// The name of the fragment, of those called at `fragments`, that left
/// `value` in its register on some path.
fn left_by<'a>(
    function: &Function,
    value: ValueId,
    fragments: &BTreeMap<InsnIx, &'a str>,
    left: &mut usize,
) -> Option<&'a str> {
    let mut seen = BTreeSet::from([value]);
    let mut waiting = vec![value];
    while let Some(value) = waiting.pop() {
        *left = left.checked_sub(1)?;
        match &function.value(value).op {
            Op::Unknown { cause, .. } => {
                if let Some(name) = fragments.get(cause) {
                    return Some(name);
                }
            }
            Op::Phi { inputs, .. } => {
                let inputs = inputs.iter().map(|&(_, input)| input);
                waiting.extend(inputs.filter(|&input| seen.insert(input)));
            }
            _ => {}
        }
    }
    None
}

/// How the text shows what a register held at the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shown {
    Read,
    /// Only in the list of what a system call finds, which the kernel need not
    /// read.
    Listed,
    /// Only by a store that puts it away on the stack (`put_away`). Where the
    /// place of the word is known, the text leaves such a store out.
    PutAway,
}

/// The parts of the line of assumptions for the registers the text of
/// `function` names for what they held at the entry, but for those it declares,
/// which are `known`. A save that the text leaves out shows nothing
/// ([`shown`]), and neither does a store that is `hidden`.
pub(crate) fn assumptions(
    function: &Function,
    table: &CallTable,
    convention: Option<CallConvention>,
    known: impl Fn(&str) -> bool,
    hidden: impl Fn(ValueId) -> bool,
) -> Vec<String> {
    let found = &table.entry_registers;
    let mut parts: Vec<String> = Vec::new();
    let convention = convention.or(found.convention);
    let Some(convention) = convention.filter(|_| found.asked) else {
        return parts;
    };
    if found.swift {
        let declared = found.declared.iter();
        parts.extend(declared.filter_map(|&(_, root)| swift_role(root).map(str::to_owned)));
    }
    let mut read: Vec<&str> = Vec::new();
    let mut listed: Vec<&str> = Vec::new();
    let mut put_away: Vec<&str> = Vec::new();
    let told = function.vars.iter().enumerate();
    let told: Vec<(VarId, &str)> = told
        .filter_map(|(var, variable)| match &variable.variable {
            Variable::Register { root } if is_told(convention, root) && !known(root) => {
                Some((var as VarId, root.as_ref()))
            }
            _ => None,
        })
        .collect();
    let shown = shown(function, table, &told, hidden);
    for (&(_, root), shown) in told.iter().zip(shown) {
        let role = role(found.kind, convention, root)
            .or_else(|| found.swift.then(|| swift_role(root)).flatten());
        match (shown, role) {
            (None, _) => {}
            (Some(_), Some(role)) => {
                if !parts.iter().any(|part| part == role) {
                    parts.push(role.to_owned());
                }
            }
            (Some(Shown::Read), None) => read.push(root),
            (Some(Shown::Listed), None) => listed.push(root),
            (Some(Shown::PutAway), None) => put_away.push(root),
        }
    }
    match read.as_slice() {
        [] => {}
        [one] => parts.push(format!(
            "{one} is read as the function received it, and is not declared as a parameter"
        )),
        several => parts.push(format!(
            "{} are read as the function received them, and are not declared as parameters",
            several.join(", ")
        )),
    }
    if !listed.is_empty() {
        parts.push(format!(
            "a system call finds {} as the function received {}",
            listed.join(", "),
            if listed.len() == 1 { "it" } else { "them" }
        ));
    }
    // Such a word can also be an argument: a call without a known convention
    // does not say what it reads.
    match put_away.as_slice() {
        [] => {}
        [one] => parts.push(format!(
            "{one} is only stored on the stack as the function received it"
        )),
        several => parts.push(format!(
            "{} are only stored on the stack as the function received them",
            several.join(", ")
        )),
    }
    parts
}

/// The values that the text of `function` shows by themselves or as a part of
/// another one. `sub sp, sp, x9` shows nothing: what the stack pointer is
/// belongs to no statement, and neither does the return address that is read
/// where it points.
fn printed_values(function: &Function, table: &CallTable) -> Vec<bool> {
    let mut printed = vec![false; function.values.len()];
    let mut waiting: Vec<ValueId> = Vec::new();
    let call = |waiting: &mut Vec<ValueId>, site: &CallSite, call: Option<&RecoveredCall>| {
        if let Target::Indirect { value } = site.target {
            waiting.push(value);
        }
        if let Some(call) = call {
            let shown = call.displayed_arguments().iter();
            let shown = shown.chain(&call.carried).chain(&call.inputs);
            waiting.extend(shown.map(|arg| arg.value));
        }
    };
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            match &value.op {
                Op::Call(site) => {
                    printed[id as usize] = true;
                    call(&mut waiting, site, table.of_value(id));
                }
                Op::Store { .. } | Op::Intrinsic { .. } | Op::Aarch64DitWrite { .. } => {
                    waiting.push(id);
                }
                Op::Load { .. } if value.uses == 0 => waiting.push(id),
                _ => {}
            }
        }
        match &block.term {
            Terminator::Branch { cond: read, .. }
            | Terminator::Switch { sel: read, .. }
            | Terminator::IndirectJump { target: read, .. } => waiting.push(*read),
            Terminator::Return { values, .. } => {
                waiting.extend(super::emit::returned(function, values));
                waiting.extend(super::left_registers::shown(function, values));
            }
            Terminator::TailCall { site, values, .. } => {
                call(&mut waiting, site, table.of_block(index as BlockId));
                waiting.extend(super::left_registers::shown(function, values));
            }
            _ => {}
        }
    }
    while let Some(id) = waiting.pop() {
        if !std::mem::replace(&mut printed[id as usize], true) {
            function
                .value(id)
                .op
                .for_each_operand(|read| waiting.push(read));
        }
    }
    printed
}

/// How the text shows what each of the registers `told` held at the entry,
/// without the operations that are `hidden`. A save into the frame names the
/// register and reads nothing. All of them are looked for at once: a function
/// saves several registers and says nothing of them.
fn shown(
    function: &Function,
    table: &CallTable,
    told: &[(VarId, &str)],
    hidden: impl Fn(ValueId) -> bool,
) -> Vec<Option<Shown>> {
    let sp = stack_pointer(function);
    let mut found = Vec::with_capacity(told.len());
    // Most functions only save their registers, and that needs no answer.
    let printed: OnceCell<Vec<bool>> = OnceCell::new();
    let is_printed =
        |id: ValueId| printed.get_or_init(|| printed_values(function, table))[id as usize];
    for told in told.chunks(u64::BITS as usize) {
        let vars: Vec<VarId> = told.iter().map(|&(var, _)| var).collect();
        let Some(held) = received(function, &vars) else {
            found.extend(told.iter().map(|_| None));
            continue;
        };
        let (mut read, mut listed, mut put_away) = (0, 0, 0);
        let mut call = |site: &CallSite, call: Option<&RecoveredCall>| {
            if let Target::Indirect { value } = site.target {
                read |= held[value as usize];
            }
            if let Some(call) = call {
                let shown = call.displayed_arguments().iter();
                for arg in shown.chain(&call.carried).chain(&call.inputs) {
                    read |= held[arg.value as usize];
                }
            }
        };
        for (index, block) in function.blocks.iter().enumerate() {
            for &id in &block.body {
                if let Op::Call(site) = &function.value(id).op {
                    call(site, table.of_value(id));
                }
            }
            if let Terminator::TailCall { site, .. } = &block.term {
                call(site, table.of_block(index as BlockId));
            }
        }
        for block in &function.blocks {
            for &id in &block.body {
                let op = &function.value(id).op;
                if matches!(op, Op::Call(_)) {
                    continue;
                }
                let mut reads = 0;
                op.for_each_operand(|value| reads |= held[value as usize]);
                if reads == 0 || hidden(id) {
                    continue;
                }
                if let Op::Store { addr, v, .. } = op
                    && held[*v as usize] == reads
                    && sp.is_some_and(|sp| stack_offset(function, *addr, sp).is_some())
                {
                    // The text leaves it out.
                    continue;
                }
                if !is_printed(id) {
                    continue;
                }
                match op {
                    Op::Store { addr, v, .. } => {
                        let stored = held[*v as usize];
                        read |= reads & !stored;
                        let Some(sp) = sp.filter(|_| stored != 0) else {
                            read |= stored;
                            continue;
                        };
                        if stack_offset(function, *addr, sp).is_some() {
                            // The text leaves it out.
                        } else if is_on_the_stack(function, *addr, sp) {
                            put_away |= stored;
                        } else {
                            read |= stored;
                        }
                    }
                    Op::Intrinsic { name, .. }
                        if (function.intrinsics.get(*name as usize))
                            .is_some_and(asks_the_kernel) =>
                    {
                        listed |= reads;
                    }
                    _ => read |= reads,
                }
            }
            let values = match &block.term {
                Terminator::Return { values, .. } => {
                    if let Some(value) = super::emit::returned(function, values) {
                        read |= held[value as usize];
                    }
                    values
                }
                Terminator::TailCall { values, .. } => values,
                _ => continue,
            };
            for value in super::left_registers::shown(function, values) {
                read |= held[value as usize];
            }
        }
        found.extend((0..told.len()).map(|place| {
            let is = |mask: u64| mask >> place & 1 != 0;
            if is(read) {
                Some(Shown::Read)
            } else if is(listed) {
                Some(Shown::Listed)
            } else {
                is(put_away).then_some(Shown::PutAway)
            }
        }));
    }
    found
}

/// Which of up to 64 registers each value of `function` holds as they were at
/// the entry, on some path: a bit for each of `vars`. `None` if no value does.
/// For one register, `Received`.
fn received(function: &Function, vars: &[VarId]) -> Option<Vec<u64>> {
    let bit = |value: &super::hir::Value| match value.op {
        Op::LiveIn(var) => {
            let place = vars.iter().position(|&one| one == var);
            place.map_or(0, |place| 1 << place)
        }
        _ => 0,
    };
    let mut held: Vec<u64> = function.values.iter().map(bit).collect();
    if held.iter().all(|&mask| mask == 0) {
        return None;
    }
    let joins = function.blocks.iter().flat_map(|block| &block.phis);
    let joins: Vec<ValueId> = joins.copied().collect();
    let mut left = result_addresses::MAX_STEPS;
    loop {
        let mut more = 0;
        for &join in &joins {
            if let Op::Phi { inputs, .. } = &function.value(join).op {
                let all = inputs.iter().fold(0, |all, one| all | held[one.1 as usize]);
                more |= all & !held[join as usize];
                held[join as usize] |= all;
            }
        }
        left = left.saturating_sub(joins.len());
        if more == 0 {
            return Some(held);
        }
        // Too much to follow: any join can hold those not settled yet.
        if left == 0 {
            joins.iter().for_each(|&join| held[join as usize] |= more);
            return Some(held);
        }
    }
}

fn register(function: &Function, name: &str) -> Option<VarId> {
    (0..function.vars.len() as VarId).find(|&var| function.var_is(var, name))
}
