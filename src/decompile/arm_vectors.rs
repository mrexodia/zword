//! The vector argument registers of an AArch64 (Go's convention included),
//! hard-float ARM32 or System V x86-64 function, read from its lifted IR
//! alone (`PassSet::OUTPUTS_025_LATER`, docs/pseudocode-semantics.md
//! "Floating-point arguments on ARM" and "Floating-point calls and frame
//! saves").
//!
//! One forward pass follows, for every argument register, where its value
//! came from: the function's entry, an instruction of the function, or
//! something else (what a call left). It answers two questions.
//!
//! - As a callee ([`Reads`]): which registers does the body read while they
//!   still hold what the caller put there? Such a read is evidence of a
//!   parameter. A register the body only hands on, untouched, to another
//!   function is a parameter if that function reads it ([`resolve`]). Where
//!   the pass cannot tell (an indirect call, an unmodeled instruction, a
//!   traversal cut short, the whole-register stores of a variadic
//!   prologue's save area) the register is `open`: neither a parameter nor
//!   ruled out. A function that stores all its registers for somebody else
//!   ([`pictured`]) reads none by that.
//! - As a caller ([`Flow::sites`]): what does each argument register hold
//!   at every call and at every jump out of the function?
//!
//! It also says how the function leaves the first of these registers, which
//! holds a floating-point result ([`FloatResult`]).
//!
//! A slot is one V or XMM register under AAPCS64 and System V, and one S
//! register under the hard-float AAPCS32, where D`n` is S`2n` and S`2n+1`:
//! the convention allocates singles (AAPCS32 6.1.2.1, with back-filling),
//! so `f(int, double, float)` takes D0 and S2.

use std::collections::{BTreeMap, BTreeSet};

use super::calls::FloatLane;
use super::lifted_callees::LiftedCallees;
use super::second_registers::AfterCall;
use crate::ir::{
    Arm32Condition, Arm32FloatOp, BinaryOp, CallConvention, ControlTarget, Effect, FunctionIr,
    InstructionIr, LiftStatus, Location, RegisterSlice, SelectCondition, Value,
};
use crate::ssa::{Variable, effect_variables, native_arm_effect_variables};

/// Passes over the blocks before a fixed point is given up.
const MAX_PASSES: usize = 64;
/// Functions one answer follows a handed-on register through, and bodies it
/// asks in all.
const MAX_DEPTH: usize = 8;
const MAX_BODIES: usize = 32;

/// What a slot may hold, joined over the paths.
const ENTRY: u8 = 1;
const WRITTEN: u8 = 2;
const OTHER: u8 = 4;
/// An instruction has read the slot since.
const READ: u8 = 8;
/// Nothing but the next call or jump out of the function can use the value
/// written: no path leads from the write to another read or to a return.
const SOLE: u8 = 16;
/// Of [`Flow::returned`]: what a call left, which nothing read since; the
/// function called is one of the tails.
const CALLED: u8 = 32;
/// Written, and on some path not read since.
const UNREAD: u8 = 64;
/// Of the integer return register: read only to be moved into a vector
/// register.
const MOVED: u8 = 128;

/// The argument slots a state follows, and behind them the integer return
/// register.
const HELD: usize = 17;
const INTEGER: usize = 16;
type Slots = [u8; HELD];

/// What [`follow`] is asked for. The rest of its answer may be left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// All of it.
    #[cfg(test)]
    Whole,
    /// The [`Flow::sites`] alone.
    Sites,
    /// All but the sites, for [`of_callee`].
    Callee,
}

/// The V, D or XMM argument registers of a convention this module knows: eight,
/// and sixteen under Go's.
pub(crate) fn registers(convention: CallConvention) -> Option<&'static [&'static str]> {
    match convention {
        CallConvention::Aapcs64 => Some(&["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"]),
        CallConvention::GoInternalArm64 => Some(super::abi::GO_INTERNAL_ARM64.fp_args),
        CallConvention::Aapcs32Vfp => Some(&[
            "arm_d0", "arm_d1", "arm_d2", "arm_d3", "arm_d4", "arm_d5", "arm_d6", "arm_d7",
        ]),
        CallConvention::SysvAmd64 => Some(&super::calls::SYSV_VECTOR_ARGUMENTS),
        _ => None,
    }
}

/// Whether the instruction words of a function under `convention` are A64.
const fn is_a64(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::Aapcs64 | CallConvention::GoInternalArm64
    )
}

/// The register `convention` returns an integer in.
const fn integer_result(convention: CallConvention) -> &'static str {
    match convention {
        CallConvention::SysvAmd64 => "rax",
        CallConvention::Aapcs32Vfp => "arm_r0",
        _ => "x0",
    }
}

/// The slots (bits) of the register at `index` of [`registers`].
pub(crate) const fn slots_of(index: usize, vfp: bool) -> u16 {
    if vfp { 3 << (2 * index) } else { 1 << index }
}

/// The registers (bits) that hold any of `slots`, the first eight alone.
pub(crate) fn registers_of(slots: u16, vfp: bool) -> u8 {
    (0..8)
        .filter(|&index| slots & slots_of(index, vfp) != 0)
        .fold(0, |mask, index| mask | 1 << index)
}

/// The slots of `used` and those that must be arguments when they are. The
/// conventions allocate in order: under AAPCS64 every register below the
/// last one used is one, and under AAPCS32 every slot is, except the upper
/// half of a D register whose lower half holds a single (what follows it
/// may be a double, which starts at the next D register).
pub(crate) fn without_gaps(used: u16, vfp: bool) -> u16 {
    if used == 0 {
        return 0;
    }
    let below = u16::MAX >> used.leading_zeros();
    if !vfp {
        return below;
    }
    (0..8)
        .map(|index| slots_of(index, true))
        .filter(|slots| below & slots != 0)
        .fold(used, |all, slots| match used & slots {
            0 => all | slots,
            // The upper half alone: the lower one is taken first.
            held if held & 0x5555 == 0 => all | slots,
            _ => all,
        })
}

/// What a function leaves in its first vector register, read from its code
/// and that of the functions it ends in.
///
/// A value it wrote there and did not read again is a result: a compiler
/// does not keep a write nothing can read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FloatResult {
    /// No floating-point result: some return leaves the register as
    /// received, or with a value the function has read itself.
    #[default]
    No,
    /// At every return the register holds a scalar of this width, which an
    /// instruction or a function called last left there.
    /// `FloatLane::Register`: a scalar whose width the code does not say (a
    /// zero, a parameter handed back).
    One(FloatLane),
    /// As `One`, with a second value in the next register: a complex number
    /// or a structure of two.
    Two,
    /// Not known: a limit, a call through a pointer, a function nothing is
    /// known of, a function that ends in itself, a vector, a second value in
    /// the integer register, or returns that disagree.
    Open,
}

impl FloatResult {
    /// Whether the function returns a floating-point value.
    pub fn floating(self) -> bool {
        matches!(self, Self::One(_) | Self::Two)
    }

    /// The answer for a function that ends in either way.
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::One(one), Self::One(two)) => one_width(one, two).map_or(Self::Open, Self::One),
            (one, two) if one == two => one,
            _ => Self::Open,
        }
    }

    const fn code(self) -> u64 {
        match self {
            Self::No => 0,
            Self::One(FloatLane::Float) => 1,
            Self::One(FloatLane::Double) => 2,
            Self::One(FloatLane::Register) => 3,
            Self::Two => 4,
            Self::Open => 5,
        }
    }

    const fn of_code(code: u64) -> Option<Self> {
        Some(match code {
            0 => Self::No,
            1 => Self::One(FloatLane::Float),
            2 => Self::One(FloatLane::Double),
            3 => Self::One(FloatLane::Register),
            4 => Self::Two,
            5 => Self::Open,
            _ => return None,
        })
    }
}

/// The one width of two scalars; a width not known agrees with each.
fn one_width(one: FloatLane, two: FloatLane) -> Option<FloatLane> {
    match (one, two) {
        (FloatLane::Register, known) | (known, FloatLane::Register) => Some(known),
        _ => (one == two).then_some(one),
    }
}

/// The argument slots a function reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reads {
    /// Read while the slot still holds the caller's value.
    pub read: u16,
    /// The D registers read as one 64-bit value under AAPCS32; the V or XMM
    /// registers whose low 64 bits are read under the other conventions, V8
    /// to V15 left out: their width is not known.
    pub double: u8,
    /// Of the V or XMM registers, those whose low 32 bits are read. A
    /// register read in both widths, or whole, is in both masks and its
    /// type is not known.
    pub single: u8,
    /// Not known: never a slot of `read`.
    pub open: u16,
    pub result: FloatResult,
    /// What the function leaves in the register of an integer result. Only
    /// asked under AAPCS64, of a function whose result is a floating-point
    /// value: `second_registers` answers it for ARM32.
    pub integer: AfterCall,
    /// The registers open only because the body, among other calls, makes
    /// one that may take them while they still hold the caller's values: a
    /// call through a pointer, or of a function nothing more is known of.
    /// A body that reads none of its parameters and does this is most often
    /// one that has none (an error handler that calls the user's). One that
    /// reads a number may as well hand another one on untouched, so its open
    /// registers are not weak.
    pub weak: u8,
    /// Every return leaves the first register as the function received it, no
    /// instruction read it before, and no call is on the way: behind a call of
    /// the function it holds a value of the caller's. `false` says nothing.
    pub kept: bool,
}

impl Reads {
    /// Whether the function is seen to take a register or to return a number.
    pub(crate) fn passes(self) -> bool {
        self.read != 0 || self.result.floating()
    }

    /// Nothing is known of the callee.
    pub const UNKNOWN: Self = Self {
        read: 0,
        double: 0,
        single: 0,
        open: u16::MAX,
        result: FloatResult::Open,
        integer: AfterCall::Unsettled,
        weak: 0,
        kept: false,
    };

    pub(crate) fn pack(self) -> u64 {
        u64::from(self.read)
            | u64::from(self.open) << 16
            | u64::from(self.double) << 32
            | u64::from(self.single) << 40
            | self.result.code() << 48
            | u64::from(self.weak) << 51
            | u64::from(self.integer.code()) << 59
            | u64::from(self.kept) << 61
    }

    /// The open slots that are not `weak`.
    pub(crate) fn strong(self, vfp: bool) -> u16 {
        (0..8)
            .filter(|&index| self.weak & 1 << index != 0)
            .fold(self.open, |open, index| open & !slots_of(index, vfp))
    }

    /// Set the open slots, `strong` those that are not weak.
    fn set_open(&mut self, open: u16, strong: u16, vfp: bool) {
        self.open = open & !self.read;
        self.weak = registers_of(self.open, vfp) & !registers_of(strong & self.open, vfp);
    }

    pub(crate) fn unpack(packed: u64) -> Option<Self> {
        let reads = Self {
            read: packed as u16,
            open: (packed >> 16) as u16,
            double: (packed >> 32) as u8,
            single: (packed >> 40) as u8,
            result: FloatResult::of_code(packed >> 48 & 7)?,
            integer: AfterCall::of_code((packed >> 59 & 3) as u8)?,
            weak: (packed >> 51) as u8,
            kept: packed >> 61 & 1 != 0,
        };
        (packed >> 62 == 0 && reads.read & reads.open == 0).then_some(reads)
    }
}

/// The slots at a call or a jump out of the function.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SiteState {
    /// Still what the function received, on every path.
    pub entry: u16,
    /// Written by an instruction of the function on some path.
    pub written: u16,
    /// Read since it was written or received: a parameter of the function,
    /// or a value that may only be a temporary.
    pub read: u16,
    /// Of `written`, those that hold what an earlier call left on another
    /// path.
    pub mixed: u16,
    /// Of `written`, those whose value the function also uses, or returns,
    /// where it does not come here.
    pub shared: u16,
    /// Of `written`, those that only carry 16 bytes from one place in memory
    /// to another ([`fills_whole`]): every value the slot may hold was loaded
    /// or set whole, was stored whole on every path before this place, and
    /// nothing else reads it anywhere.
    pub carried: u16,
    /// The function whose call left what the first register holds, where
    /// that is one function and nothing read the register since.
    pub left: Option<u64>,
}

/// [`flow`] of one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Flow {
    pub(crate) reads: Reads,
    /// Slots handed on untouched, by the address of the function that
    /// receives them.
    pub(crate) forwarded: Vec<(u64, u16)>,
    /// What the first slot may hold at the returns, and the functions the
    /// body leaves to or whose result it returns; 0 stands for one not
    /// known.
    returned: u8,
    tails: Vec<u64>,
    /// What the next three slots and the integer return register may hold
    /// at the returns.
    others: [u8; 3],
    integer: u8,
    /// What the function itself wrote into the first slot last.
    left: Left,
    /// The body makes one call or jump out of the function and no other: it
    /// may be a wrapper that only hands its arguments on.
    wrapper: bool,
    pub(crate) sites: BTreeMap<u64, SiteState>,
}

/// What a function wrote last into its first vector register
/// ([`last_written`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Left {
    Scalar(FloatLane),
    /// A vector, scalars of two widths, a part of the result, or not known.
    #[default]
    Other,
    /// Zero, with the registers that return nothing: a compiler that clears
    /// what the function used (`-fzero-call-used-regs`) leaves out the
    /// registers it returns a value in.
    Cleared,
}

impl Flow {
    /// A return with `state` in the slots. Where the first holds what a call
    /// left, `left` is the function called, if it is one.
    fn leave(&mut self, state: &Slots, left: Option<u64>) {
        for (all, held) in self.others.iter_mut().zip(&state[1..]) {
            *all |= held;
        }
        self.integer |= state[INTEGER];
        let held = state[0];
        let Some(to) = left.filter(|_| held & (OTHER | READ) == OTHER) else {
            self.returned |= held;
            return;
        };
        self.returned |= held & !OTHER | CALLED;
        if !self.tails.contains(&to) {
            self.tails.push(to);
        }
    }

    /// [`Reads::kept`]. A call leaves something else in the register.
    pub(super) fn keeps_first(&self) -> bool {
        self.returned == ENTRY && self.tails.is_empty()
    }

    /// What the function's own writes make of the result; `None` where only
    /// functions it ends in decide.
    fn own_result(&self, vfp: bool) -> Option<FloatResult> {
        let held = self.returned & !(CALLED | SOLE);
        if held & OTHER != 0 {
            return Some(FloatResult::Open);
        }
        if held == 0 {
            // A second value beside what the call left.
            let second = !self.tails.is_empty() && self.others[0] & UNREAD != 0;
            return second.then_some(FloatResult::Open);
        }
        if held & UNREAD == 0 {
            // A number the function computed, compared and returns, where
            // the integer register held only a part of the computation.
            let moved = held == WRITTEN | READ && self.integer & !SOLE == WRITTEN | MOVED;
            return Some(match moved {
                true => FloatResult::Open,
                false => FloatResult::No,
            });
        }
        if held & (ENTRY | READ) != 0 {
            return Some(FloatResult::Open);
        }
        let lane = match self.left {
            Left::Scalar(lane) => lane,
            Left::Other => return Some(FloatResult::Open),
            Left::Cleared => return Some(FloatResult::No),
        };
        // The slots of the second value, and those of the first two.
        let (second, both): (u8, u16) = match (vfp, lane) {
            (false, _) => (self.others[0], 0b11),
            (true, FloatLane::Float) => (self.others[0], 0b11),
            (true, _) => (self.others[1] | self.others[2], 0b1111),
        };
        let beside: u16 = both & !(both >> (both.count_ones() / 2));
        Some(match (second & UNREAD != 0, second & (ENTRY | READ)) {
            (true, 0) => FloatResult::Two,
            (true, _) => FloatResult::Open,
            // A complex number whose second part the function hands back
            // as it received it: it takes a third number.
            (false, ENTRY) if self.reads.read & !both != 0 && self.reads.read & beside == 0 => {
                FloatResult::Open
            }
            (false, _) => FloatResult::One(lane),
        })
    }
}

/// One read of a register: its root, the bits read, and whether it is a
/// store of the whole 128-bit register.
type OnRead<'a> = dyn FnMut(&str, u16, u16, bool) + 'a;

fn slice_read(slice: &RegisterSlice, stored: bool, on: &mut OnRead<'_>) {
    on(
        &slice.root,
        u16::from(slice.low_bit),
        u16::from(slice.bits),
        stored && slice.low_bit == 0 && slice.bits == 128,
    );
}

/// Every register read of `value`. An operation of two equal operands that
/// gives a constant (`eor v0, v0, v0`) reads nothing.
fn value_reads(value: &Value, stored: bool, on: &mut OnRead<'_>) {
    match value {
        Value::Read { location } => {
            if let Location::Register { slice } = location.as_ref() {
                slice_read(slice, stored, on);
            }
        }
        Value::Constant { .. } | Value::Address { .. } | Value::ReadMemoryLanes { .. } => {}
        Value::Extend { value, .. }
        | Value::ByteSwap { value, .. }
        | Value::CountLeadingZeros { value, .. }
        | Value::RepeatLane { value, .. }
        | Value::PackedShiftLeft { value, .. } => value_reads(value, false, on),
        Value::Binary {
            op: BinaryOp::Xor | BinaryOp::Subtract,
            left,
            right,
            ..
        } if left == right => {}
        Value::MultiplyHigh { left, right, .. }
        | Value::MipsDivide { left, right, .. }
        | Value::Arm32Add8Ge { left, right }
        | Value::Binary { left, right, .. }
        | Value::PackedBinary { left, right, .. } => {
            value_reads(left, false, on);
            value_reads(right, false, on);
        }
        Value::Arm32Select8 { left, right, ge } => {
            value_reads(left, false, on);
            value_reads(right, false, on);
            value_reads(ge, false, on);
        }
        Value::Aarch64Aes {
            state, round_key, ..
        } => {
            slice_read(state, false, on);
            if let Some(key) = round_key {
                slice_read(key, false, on);
            }
        }
        Value::Aarch64Intrinsic { operands, .. } => {
            for operand in operands {
                value_reads(operand, false, on);
            }
        }
        Value::Select {
            when_true,
            when_false,
            ..
        } => {
            value_reads(when_true, false, on);
            value_reads(when_false, false, on);
        }
    }
}

/// The number of the vector register `root`, an argument register or not.
fn vector_register(root: &str) -> Option<u8> {
    ["v", "xmm", "arm_d"]
        .into_iter()
        .find_map(|file| root.strip_prefix(file)?.parse().ok())
}

/// Pass the registers an effect reads to `on`, and those it writes to
/// `written` with the bits written and whether the register may keep its old
/// value (a write under a condition). The upper bits an operation takes over
/// from its destination are no read, and nor is the value such a write
/// keeps. `false` for an effect with no answer.
fn accesses(
    effect: &Effect,
    schema: u32,
    on: &mut OnRead<'_>,
    written: &mut dyn FnMut(&str, u16, u16, bool),
) -> bool {
    if let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Select {
                when_true,
                when_false,
                ..
            },
        ..
    } = effect
    {
        let new = match (keeps(when_true, slice), keeps(when_false, slice)) {
            (false, true) => Some(when_true),
            (true, false) => Some(when_false),
            _ => None,
        };
        if let Some(new) = new {
            value_reads(new, false, on);
            let (low, bits) = (u16::from(slice.low_bit), u16::from(slice.bits));
            written(&slice.root, low, bits, true);
            return true;
        }
    }
    let mut destination = |slice: &RegisterSlice| {
        let (low, bits) = (u16::from(slice.low_bit), u16::from(slice.bits));
        written(&slice.root, low, bits, false);
    };
    match effect {
        Effect::Write {
            destination: to,
            value,
            ..
        } => match to {
            Location::Register { slice } => {
                value_reads(value, false, on);
                destination(slice);
            }
            Location::Memory { .. } => value_reads(value, true, on),
        },
        Effect::StorePair { first, second, .. } => {
            value_reads(first, true, on);
            value_reads(second, true, on);
        }
        Effect::StoreMemoryLanes { values, .. } => {
            for value in values {
                value_reads(value, false, on);
            }
        }
        // The integer is in the low word: `vmov s10, r0; vcvt.f64.s32 d5,
        // d5, #2` says nothing about S11.
        Effect::Arm32Float {
            op: Arm32FloatOp::FromSignedFixed | Arm32FloatOp::FromUnsignedFixed,
            operands,
            destination: to,
            ..
        } => {
            for operand in operands {
                value_reads(operand, false, &mut |root, low, bits, _| {
                    on(root, low, bits.min(32), false);
                });
            }
            to.iter().for_each(destination);
        }
        Effect::Aarch64Float {
            operands,
            destination: to,
            ..
        }
        | Effect::Arm32Float {
            operands,
            destination: to,
            ..
        } => {
            for operand in operands {
                value_reads(operand, false, on);
            }
            to.iter().for_each(destination);
        }
        Effect::Aarch64FloatFixed {
            source,
            destination: to,
            ..
        } => {
            value_reads(source, false, on);
            to.iter().for_each(destination);
        }
        // A conversion, a square root and a move keep the upper lanes of
        // the register, which is no read of its scalar.
        Effect::X86Float {
            op,
            bits,
            register,
            source,
            ..
        } => {
            use crate::ir::X86FloatOp::{
                Add, CompareOrdered, CompareUnordered, Divide, Maximum, Minimum, Multiply, Subtract,
            };
            // Two lanes for the one a `float` parameter is in: no width.
            let packed = op.is_packed();
            value_reads(source, false, &mut |root, low, bits, stored| {
                on(root, low, if packed { 128 } else { bits }, stored);
            });
            if op.is_packed_binary() {
                on(&register.root, 0, 128, false);
            } else if matches!(
                op,
                Add | Subtract
                    | Multiply
                    | Divide
                    | Minimum
                    | Maximum
                    | CompareOrdered
                    | CompareUnordered
            ) {
                on(&register.root, 0, *bits, false);
            }
            if !op.is_comparison() {
                destination(register);
            }
        }
        Effect::Aarch64VectorFloat {
            operands,
            destination: to,
            ..
        } => {
            for operand in operands {
                slice_read(operand, false, on);
            }
            destination(to);
        }
        _ => {
            if let Some((reads, writes)) = effect_variables(effect, schema) {
                for variable in &reads {
                    if let Variable::Register { root } = variable {
                        on(root, 0, 128, false);
                    }
                }
                for variable in &writes {
                    if let Variable::Register { root } = variable {
                        written(root, 0, 128, false);
                    }
                }
                return true;
            }
            let root = |read: &crate::ssa::Read<'_>| match read {
                crate::ssa::Read::Root(root) => Some((*root).to_owned()),
                crate::ssa::Read::Variable(Variable::Register { root }) => Some(root.to_string()),
                crate::ssa::Read::Variable(_) => None,
            };
            return native_arm_effect_variables(
                effect,
                &mut |read| {
                    if let Some(root) = root(&read) {
                        on(&root, 0, 128, false);
                    }
                },
                &mut |write| {
                    if let Some(root) = root(&write) {
                        written(&root, 0, 128, false);
                    }
                },
            )
            .is_some();
        }
    }
    true
}

/// The registers' argument slots an access of `bits` from `low` covers, and
/// the D register it reads whole.
fn access_slots(
    names: &[&str],
    vfp: bool,
    root: &str,
    low: u16,
    bits: u16,
) -> Option<(u16, Option<usize>)> {
    // Most registers asked for are core registers.
    if root.as_bytes().first() != names.first()?.as_bytes().first() {
        return None;
    }
    let index = names.iter().position(|name| *name == root)?;
    if !vfp {
        return Some((1 << index, None));
    }
    let halves = u16::from(low < 32) | u16::from(low + bits > 32) << 1;
    Some((
        halves << (2 * index),
        (halves == 3 && low == 0).then_some(index),
    ))
}

/// The A64 word of `instruction`.
fn a64_word(instruction: &InstructionIr) -> Option<u32> {
    if instruction.size != 4 || instruction.bytes.digits().len() != 8 {
        return None;
    }
    let mut word = [0; 4];
    crate::ir::decode_hex_into(&instruction.bytes, &mut word)?;
    Some(u32::from_le_bytes(word))
}

/// What an A64 instruction that the lift leaves opaque does, where only the
/// profile keeps it out of the text, and what FNMUL reads and writes
/// ([`negated_multiply`]). For readers that show no text.
pub(super) fn a64_gap(instruction: &InstructionIr) -> Option<Vec<Effect>> {
    if instruction.status != LiftStatus::Opaque {
        return None;
    }
    let word = a64_word(instruction)?;
    crate::ir::lift_aarch64_gap(word).or_else(|| Some(vec![negated_multiply(word)?]))
}

/// The argument registers an unmodeled A64 word of the group "Data
/// processing: scalar floating-point and Advanced SIMD" (bits 28:25 are
/// x111) may read or write: those its register fields name. `None` for
/// every other word, and for the table lookups, which read a list.
fn a64_vector_operands(word: u32) -> Option<u16> {
    if word >> 25 & 7 != 7 || word & 0xbf20_8c00 == 0x0e00_0000 {
        return None;
    }
    let mut fields = vec![word & 31, word >> 5 & 31];
    // A shift by an immediate has its amount in place of Rm.
    if word & 0x8f80_0400 != 0x0f00_0400 {
        // An operation by element may have four bits of Rm only.
        fields.extend([word >> 16 & 31, word >> 16 & 15]);
    }
    if word >> 24 & 0x5f == 0x1f {
        fields.push(word >> 10 & 31);
    }
    Some(
        fields
            .into_iter()
            .filter(|&register| register < 8)
            .fold(0, |mask, register| mask | 1 << register),
    )
}

/// The V register such a word writes, whatever else it does. `None` for a
/// comparison and for a move or conversion to a core register, whose low
/// five bits name no vector register.
fn a64_vector_destination(word: u32) -> Option<usize> {
    let core = if word & 0x5f00_0000 == 0x1e00_0000 {
        // Scalar floating point: conversions, FCMP, FCCMP.
        if word & 1 << 21 == 0 || word >> 10 & 63 == 0 {
            !matches!(word >> 16 & 7, 2 | 3 | 7)
        } else {
            word >> 10 & 15 == 8 || word >> 10 & 3 == 1
        }
    } else {
        // SMOV and UMOV.
        word & 0xbfe0_ec00 == 0x0e00_2c00
    };
    (!core).then_some((word & 31) as usize)
}

/// What one instruction writes into the low end of a vector register.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Low {
    /// The instruction leaves it alone.
    Kept,
    /// A scalar of this width.
    Scalar(FloatLane),
    /// What this register held before, or its sign bit changed.
    Copy(crate::ir::RegisterName),
    Zero,
    /// A vector, or something not modeled.
    Other,
}

/// Whether `value` is zero whatever the registers hold.
fn is_zero(value: &Value) -> bool {
    match value {
        Value::Constant { value: 0, .. } => true,
        Value::Binary {
            op: BinaryOp::Xor | BinaryOp::Subtract,
            left,
            right,
            ..
        } => left == right,
        Value::Extend { value, .. } | Value::RepeatLane { value, .. } => is_zero(value),
        _ => false,
    }
}

/// [`Low`] of `effects` for the vector register `root`.
fn written_low(effects: &[Effect], schema: u32, root: &str, vfp: bool) -> Low {
    let scalar = |bits: u16| FloatLane::of_bits(bits).map_or(Low::Other, Low::Scalar);
    let whole = |value: &Value| match value {
        Value::Read { location } => match location.as_ref() {
            Location::Register { slice } if slice.low_bit == 0 && slice.bits == 128 => {
                Some(slice.root.clone())
            }
            _ => None,
        },
        _ => None,
    };
    let mut found = Low::Kept;
    for effect in effects {
        let here = match effect {
            Effect::X86Float {
                op, bits, register, ..
            } if register.root == root && !op.is_comparison() && !op.to_integer() => {
                if op.is_packed() {
                    Low::Other
                } else {
                    scalar(*bits)
                }
            }
            Effect::Aarch64Float {
                bits,
                destination: Some(slice),
                ..
            } if slice.root == root => scalar(*bits),
            Effect::Arm32Float {
                destination: Some(slice),
                ..
            }
            | Effect::Aarch64FloatFixed {
                destination: Some(slice),
                ..
            } if slice.root == root => match slice.low_bit {
                0 => scalar(slice.bits.into()),
                _ => Low::Kept,
            },
            Effect::Write {
                destination: Location::Register { slice },
                value,
                ..
            } if slice.root == root => {
                // The other half of a D register, and of one moved in two.
                if vfp && slice.low_bit == 32 {
                    match found {
                        Low::Scalar(_) => scalar(64),
                        _ => Low::Kept,
                    }
                } else if slice.low_bit != 0 {
                    Low::Other
                } else if is_zero(value) && slice.bits >= 64 {
                    Low::Zero
                } else if slice.bits != 128 {
                    scalar(slice.bits.into())
                } else {
                    match value {
                        Value::Extend {
                            value,
                            signed: false,
                            ..
                        } => match value.as_ref() {
                            Value::Read { location } => scalar(match location.as_ref() {
                                Location::Register { slice } => slice.bits.into(),
                                Location::Memory { bits, .. } => *bits,
                            }),
                            _ => Low::Other,
                        },
                        // `andps`, `xorps` and `orps` with a mask.
                        Value::Binary {
                            op: BinaryOp::And | BinaryOp::Or | BinaryOp::Xor,
                            left,
                            right,
                            ..
                        } => whole(left)
                            .or_else(|| whole(right))
                            .map_or(Low::Other, Low::Copy),
                        value => whole(value).map_or(Low::Other, Low::Copy),
                    }
                }
            }
            Effect::BoundedOpaque { registers, .. } => {
                match registers.iter().any(|register| register == root) {
                    true => Low::Other,
                    false => Low::Kept,
                }
            }
            _ => {
                let mut touched = false;
                let known = accesses(effect, schema, &mut |_, _, _, _| {}, &mut |to, _, _, _| {
                    touched |= to == root;
                });
                if known && !touched {
                    Low::Kept
                } else {
                    Low::Other
                }
            }
        };
        if here != Low::Kept {
            found = here;
        }
    }
    found
}

/// The register an instruction does nothing with but clear, `None` for
/// every other instruction.
fn clears<'a>(instruction: &'a InstructionIr, schema: u32) -> Option<&'a str> {
    let mut found = None;
    for effect in &instruction.effects {
        if let Effect::Write {
            destination: Location::Register { slice },
            value,
            ..
        } = effect
            && is_zero(value)
        {
            if found.replace(slice.root.as_str()).is_some() {
                return None;
            }
            continue;
        }
        // The flags of `xor eax, eax`.
        let mut others = matches!(effect, Effect::Write { .. });
        let known = accesses(effect, schema, &mut |_, _, _, _| {}, &mut |_, _, _, _| {
            others = true;
        });
        if !known || others {
            return None;
        }
    }
    found
}

/// Whether the function clears the first vector register before the return
/// at `end` with registers that return nothing: a core register before it,
/// and a vector register behind the first two. No instruction can read
/// such a write (`return_uses::cleared_before_returns`).
fn cleared(before: &[InstructionIr], schema: u32, first: &str) -> bool {
    let (mut core, mut result, mut unread) = (false, false, false);
    for instruction in before.iter().rev() {
        let Some(root) = clears(instruction, schema) else {
            break;
        };
        match vector_register(root) {
            None => core |= result,
            Some(_) if root == first => result = true,
            Some(number) => unread |= number > 1,
        }
    }
    core && result && unread
}

/// What the function wrote last into its first vector register before its
/// returns, on every path on which it wrote there itself ([`Left`]). A
/// scalar beside a value of its own in the integer register is one half of
/// the result, and `Other`; so is a pair of singles moved as one value.
fn last_written(ir: &FunctionIr, convention: CallConvention) -> Left {
    let before = predecessors(ir);
    match scalar_written(ir, convention, &before) {
        Left::Scalar(FloatLane::Double)
            if convention == CallConvention::SysvAmd64 && handles_singles_alone(ir) =>
        {
            Left::Other
        }
        Left::Scalar(_) if leaves_integer(ir, convention, &before) => Left::Other,
        left => left,
    }
}

/// The blocks that lead to each block of `ir`.
fn predecessors(ir: &FunctionIr) -> Vec<Vec<usize>> {
    let index: BTreeMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); ir.blocks.len()];
    for (position, block) in ir.blocks.iter().enumerate() {
        for next in block.successors.iter().filter_map(|next| index.get(next)) {
            before[*next].push(position);
        }
    }
    before
}

/// Whether the instruction returns from the function.
fn returns(instruction: &InstructionIr, vfp: bool) -> bool {
    instruction.effects.iter().any(|effect| {
        matches!(
            effect,
            Effect::Return { .. } | Effect::RegisterReturn { .. } | Effect::Arm32Return { .. }
        )
    }) || vfp
        && instruction.status == LiftStatus::Opaque
        && plain(instruction, instruction.bytes.len() == 4) == Some(Plain::Return)
}

fn is_call(instruction: &InstructionIr) -> bool {
    instruction
        .effects
        .iter()
        .any(|effect| matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. }))
}

/// Whether the x86-64 function handles `float` values and no `double`. The
/// last write of a result of 64 bits is often a plain move (`movq xmm0,
/// rax`, `movsd xmm0, [rsp - 8]`), and the ABI returns a `float _Complex`
/// or a structure of two `float` in the same 64 bits as a `double`.
pub(super) fn handles_singles_alone(ir: &FunctionIr) -> bool {
    use crate::ir::X86FloatOp::{Narrow, Widen};

    let vector =
        |slice: &RegisterSlice| slice.low_bit == 0 && vector_register(&slice.root).is_some();
    // `movss` between memory and a register.
    let single = |value: &Value| {
        let value = match value {
            Value::Extend { value, .. } => value.as_ref(),
            value => value,
        };
        let Value::Read { location } = value else {
            return false;
        };
        match location.as_ref() {
            Location::Memory { bits, .. } => *bits == 32,
            Location::Register { slice } => slice.bits == 32 && vector(slice),
        }
    };
    let mut found = false;
    for effect in ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
    {
        match effect {
            Effect::X86Float { op, bits, .. } => {
                if *bits != 32 || matches!(op, Narrow | Widen) {
                    return false;
                }
                found = true;
            }
            Effect::Write {
                destination: Location::Register { slice },
                value,
                ..
            } => found |= vector(slice) && single(value),
            Effect::Write {
                destination: Location::Memory { bits: 32, .. },
                value: Value::Read { location },
                ..
            } => {
                found |= matches!(
                    location.as_ref(),
                    Location::Register { slice } if vector(slice)
                );
            }
            _ => {}
        }
    }
    found
}

/// Whether all that `instruction` does is to put a number a constant away
/// from what `root` holds into another general register, as `lea rcx, [rax +
/// 1]` does. x86 code counts in place where nothing needs the old value any
/// more. A copy (`mov rbx, rax`) says no such thing: the function goes on with
/// that one.
pub(super) fn keeps_value(instruction: &InstructionIr, root: &str) -> bool {
    let [
        Effect::Write {
            destination: Location::Register { slice: into },
            value: Value::Address { address, .. },
            ..
        },
    ] = instruction.effects.as_slice()
    else {
        return false;
    };
    address.index.is_none()
        && address.segment.is_none()
        && address.displacement != 0
        && address
            .base
            .as_ref()
            .is_some_and(|from| *from.root == *root)
        && *into.root != *root
        && *into.root != *"rsp"
        && vector_register(&into.root).is_none()
}

/// Whether the function leaves a value of its own in the integer return
/// register at some return. `struct { double x; long n; }`, `Option<f64>`
/// and `(f64, i32)` come back in a vector register and that one, and no
/// instruction of the function reads either again.
///
/// Other writes stay unread as well, and are no value: a computation for
/// its flags (`sub rax, fs:[40]` of a stack canary, the counter of a loop)
/// and the `pop` of a stack slot nobody wants.
fn leaves_integer(ir: &FunctionIr, convention: CallConvention, before: &[Vec<usize>]) -> bool {
    let vfp = convention == CallConvention::Aapcs32Vfp;
    let system_v = convention == CallConvention::SysvAmd64;
    let integer = integer_result(convention);
    let schema = ir.schema_version;
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (position, block) in ir.blocks.iter().enumerate() {
        for (at, instruction) in block.instructions.iter().enumerate() {
            if returns(instruction, vfp) {
                work.push((position, at));
            }
        }
    }
    let mut entered = BTreeSet::new();
    while let Some((position, end)) = work.pop() {
        let block = &ir.blocks[position];
        let settled = (0..end).rev().find_map(|at| {
            let instruction = &block.instructions[at];
            if is_call(instruction) || instruction.status == LiftStatus::Opaque {
                return Some(false);
            }
            if system_v && keeps_value(instruction, integer) {
                return Some(true);
            }
            let (mut read, mut written) = (false, false);
            for effect in &instruction.effects {
                accesses(
                    effect,
                    schema,
                    &mut |root, _, _, _| read |= root == integer,
                    &mut |root, _, _, _| written |= root == integer,
                );
            }
            if written {
                return Some(
                    !for_its_flags(&block.instructions[at..], schema)
                        && !drops_a_stack_slot(&block.instructions[..=at]),
                );
            }
            read.then_some(false)
        });
        match settled {
            Some(true) => return true,
            Some(false) => {}
            None => {
                for &from in &before[position] {
                    if entered.insert(from) {
                        work.push((from, ir.blocks[from].instructions.len()));
                    }
                }
            }
        }
    }
    false
}

/// Whether the first of `instructions` writes the flags and a later one of
/// the block reads them before they are written again.
fn for_its_flags(instructions: &[InstructionIr], schema: u32) -> bool {
    let is_flags = |variable: &Variable| matches!(variable, Variable::Flags | Variable::Nzcv);
    let touched = |instruction: &InstructionIr| {
        let (mut read, mut written) = (false, false);
        for effect in &instruction.effects {
            let (mut reads, mut writes) = (false, false);
            if let Some((from, to)) = effect_variables(effect, schema) {
                reads = from.iter().any(is_flags);
                writes = to.iter().any(is_flags);
            } else {
                let of = |access: crate::ssa::Read<'_>| matches!(access, crate::ssa::Read::Variable(variable) if is_flags(&variable));
                native_arm_effect_variables(
                    effect,
                    &mut |access| reads |= of(access),
                    &mut |access| writes |= of(access),
                );
            }
            read |= reads && !written;
            written |= writes;
        }
        (read, written)
    };
    let Some((first, later)) = instructions.split_first() else {
        return false;
    };
    touched(first).1
        && later
            .iter()
            .map(touched)
            .find(|(read, written)| *read || *written)
            .is_some_and(|(read, _)| read)
}

/// Whether the last of `instructions` is a `pop`, other than one that takes
/// back what the instruction before it pushed (`push 2; pop rax`).
fn drops_a_stack_slot(instructions: &[InstructionIr]) -> bool {
    let moves_stack = |instruction: &InstructionIr| {
        instruction.effects.iter().any(|effect| {
            matches!(
                effect,
                Effect::Write { destination: Location::Register { slice }, .. }
                    if matches!(&*slice.root, "rsp" | "sp" | "arm_sp")
            )
        })
    };
    let pushes = |instruction: &InstructionIr| {
        moves_stack(instruction)
            && instruction.effects.iter().any(|effect| {
                matches!(
                    effect,
                    Effect::Write {
                        destination: Location::Memory { .. },
                        ..
                    }
                )
            })
    };
    instructions
        .split_last()
        .is_some_and(|(last, before)| moves_stack(last) && !before.last().is_some_and(pushes))
}

/// [`last_written`] of the vector register alone.
fn scalar_written(ir: &FunctionIr, convention: CallConvention, before: &[Vec<usize>]) -> Left {
    let Some(&[first, ..]) = registers(convention) else {
        return Left::Other;
    };
    let vfp = convention == CallConvention::Aapcs32Vfp;
    let a64 = is_a64(convention);
    let schema = ir.schema_version;
    let gap = |instruction: &InstructionIr| a64.then(|| a64_gap(instruction)).flatten();
    // The places to look before, the register to look for there, and
    // whether it still is the first one itself.
    let mut work: Vec<(usize, usize, crate::ir::RegisterName, bool)> = Vec::new();
    for (position, block) in ir.blocks.iter().enumerate() {
        for (at, instruction) in block.instructions.iter().enumerate() {
            if returns(instruction, vfp) {
                if cleared(&block.instructions[..at], schema, first) {
                    return Left::Cleared;
                }
                work.push((position, at, first.into(), true));
            }
        }
    }
    let mut width = None;
    let mut entered: BTreeSet<(usize, crate::ir::RegisterName, bool)> = BTreeSet::new();
    while let Some((position, end, mut root, mut itself)) = work.pop() {
        let block = &ir.blocks[position];
        let mut lane = None;
        for instruction in block.instructions[..end].iter().rev() {
            // What a call left is that function's answer.
            if is_call(instruction) {
                lane = Some(None);
                break;
            }
            let modeled = gap(instruction);
            let effects = modeled.as_ref().unwrap_or(&instruction.effects);
            if vfp && instruction.status == LiftStatus::Opaque && modeled.is_none() {
                match plain(instruction, instruction.bytes.len() == 4) {
                    Some(_) => continue,
                    None => return Left::Other,
                }
            }
            match written_low(effects, schema, &root, vfp) {
                Low::Kept => {
                    let mut read = false;
                    if itself && !vfp {
                        for effect in effects {
                            accesses(
                                effect,
                                schema,
                                &mut |from, _, _, _| read |= from == &*root,
                                &mut |_, _, _, _| {},
                            );
                        }
                    }
                    if read {
                        return Left::Other;
                    }
                }
                Low::Copy(from) => (root, itself) = (from, false),
                Low::Scalar(here) => {
                    lane = Some(Some(here));
                    // Under a condition the register may keep its value.
                    if !effects
                        .iter()
                        .any(|effect| conditional_write(effect).is_some())
                    {
                        break;
                    }
                    match merge_width(&mut width, here) {
                        true => lane = None,
                        false => return Left::Other,
                    }
                }
                Low::Zero => {
                    lane = Some(Some(FloatLane::Register));
                    break;
                }
                Low::Other => return Left::Other,
            }
        }
        match lane {
            Some(Some(here)) => {
                if !merge_width(&mut width, here) {
                    return Left::Other;
                }
            }
            Some(None) => {}
            None => {
                // A parameter the function hands back says no width.
                if block.start == ir.entry
                    && (itself || !merge_width(&mut width, FloatLane::Register))
                {
                    return Left::Other;
                }
                for &from in &before[position] {
                    if entered.insert((from, root.clone(), itself)) {
                        let end = ir.blocks[from].instructions.len();
                        work.push((from, end, root.clone(), itself));
                    }
                }
            }
        }
    }
    width.map_or(Left::Other, Left::Scalar)
}

/// Join a scalar of the width `here` to those found; `false` when the
/// widths disagree.
fn merge_width(width: &mut Option<FloatLane>, here: FloatLane) -> bool {
    let joined = width.map_or(Some(here), |known| one_width(known, here));
    let agree = joined.is_some();
    *width = joined;
    agree
}

/// Whether every edge of `graph` was followed, apart from what an import
/// stub it jumps to does.
fn closed_without(graph: &crate::analysis::FunctionGraph, stub: &dyn Fn(u64) -> bool) -> bool {
    let starts: BTreeSet<u64> = graph.blocks.iter().map(|block| block.start).collect();
    let mut stubs = 0;
    graph.blocks.iter().all(|block| {
        if block.start != graph.entry && stub(block.start) {
            stubs += 1;
            return true;
        }
        let Some(last) = block.instructions.last() else {
            return false;
        };
        let ways = block.successors.len();
        block.successors.iter().all(|next| starts.contains(next))
            && match last.flow.as_str() {
                "return" | "indirect_branch" => true,
                "next" | "branch" | "call" | "indirect_call" => ways == 1,
                _ => ways == 2,
            }
    }) && stubs != 0
}

/// Whether `graph`, a traversal that stopped at its limits, may have stopped
/// before the function calls anything: no call was read at all, or a path
/// comes to an unresolved jump first (a `switch` whose table was too large).
/// What such a body hands on is then not known, however little it shows. Other
/// paths that end early are left as they are: nearly every long function has
/// one.
pub(crate) fn stopped_before_calls(graph: &crate::analysis::FunctionGraph) -> bool {
    let calls = |block: &crate::analysis::Block| {
        let mut flows = block.instructions.iter().map(|insn| insn.flow.as_str());
        flows.any(|flow| matches!(flow, "call" | "indirect_call"))
    };
    if !graph.blocks.iter().any(calls) {
        return true;
    }
    let blocks: BTreeMap<u64, &crate::analysis::Block> =
        (graph.blocks.iter().map(|block| (block.start, block))).collect();
    let mut seen = BTreeSet::new();
    let mut work = vec![graph.entry];
    while let Some(start) = work.pop() {
        let Some(block) = (blocks.get(&start).copied()).filter(|_| seen.insert(start)) else {
            continue;
        };
        if calls(block) {
            continue;
        }
        let jumps =
            (block.instructions.last()).is_some_and(|last| last.flow.as_str() == "indirect_branch");
        if jumps && block.successors.is_empty() {
            return true;
        }
        work.extend(block.successors.iter().copied());
    }
    false
}

/// The function at `entry` as [`flow`] reads a callee, from the graph
/// `analysis` makes of it and the newest lift: that of an earlier profile
/// leaves instructions unmodeled that read arguments (`fccmp`, predicated
/// VFP), and so would leave the arguments out. Where the traversal stopped at
/// `limits` before any call ([`stopped_before_calls`]) it is made again with
/// as many blocks as instructions. Only plans with the 0.2.5 outputs ask.
pub(crate) fn of_callee(
    image: &crate::image::Image,
    entry: u64,
    convention: CallConvention,
    limits: crate::analysis::Limits,
    analysis: crate::analysis::AnalysisProfile,
    lifted: &LiftedCallees,
) -> Option<Flow> {
    let read = |limits| lifted.read(image, entry, None, limits, analysis);
    let mut code = read(limits)?;
    if code.stopped()
        && limits.max_blocks < limits.max_instructions
        && stopped_before_calls(code.graph())
    {
        code = read(crate::analysis::Limits {
            max_blocks: limits.max_instructions,
            ..limits
        })?;
    }
    let (graph, ir) = (code.graph(), &code.ir);
    let stub = |address| crate::analysis::import_stub_slot(image, address).is_some();
    let complete = code.whole() || closed_without(graph, &stub);
    let mut found = follow(ir, convention, complete, &stub, Asked::Callee)?;
    if found.returned & UNREAD != 0 {
        found.left = last_written(ir, convention);
    }
    Some(found)
}

/// What the slots hold on one side of a condition; all zero where no path
/// leads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Side {
    held: Slots,
    /// Of the slots written, those whose value may be more than bytes on
    /// their way ([`SiteState::carried`]).
    valued: u16,
    /// The call that left the first slot.
    left: Option<u64>,
}

impl Side {
    const UNREACHED: Self = Self {
        held: [0; HELD],
        valued: 0,
        left: None,
    };

    fn join(self, other: Self) -> Self {
        if self.held[0] == 0 {
            return other;
        }
        if other.held[0] == 0 {
            return self;
        }
        Self {
            held: std::array::from_fn(|slot| self.held[slot] | other.held[slot]),
            valued: self.valued | other.valued,
            left: match (self.held[0] & OTHER != 0, other.held[0] & OTHER != 0) {
                (true, true) => self.left.filter(|_| self.left == other.left),
                (true, false) => self.left,
                (false, true) => other.left,
                (false, false) => None,
            },
        }
    }
}

/// What the slots hold at one place. ARM32 writes registers under a
/// condition and then branches on the same one, so the state is kept apart
/// for the condition (`base`, without its low bit) and its inverse until
/// the flags change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    base: Option<u8>,
    sides: [Side; 2],
}

impl State {
    const fn new(side: Side) -> Self {
        Self {
            base: None,
            sides: [side; 2],
        }
    }

    fn merged(&self) -> Side {
        self.sides[0].join(self.sides[1])
    }

    fn merge(&mut self) {
        if self.base.is_some() {
            *self = Self::new(self.merged());
        }
    }

    /// Tell the condition `code` from its inverse; its side is `code & 1`.
    fn split(&mut self, code: u8) {
        if self.base != Some(code >> 1) {
            self.merge();
            self.base = Some(code >> 1);
        }
    }

    fn join(self, other: Self) -> Self {
        if self.base == other.base {
            return Self {
                base: self.base,
                sides: [
                    self.sides[0].join(other.sides[0]),
                    self.sides[1].join(other.sides[1]),
                ],
            };
        }
        Self::new(self.merged().join(other.merged()))
    }

    /// The state on the edges where `code` holds.
    fn taken(mut self, code: u8) -> Self {
        self.split(code);
        self.sides[usize::from(code & 1 ^ 1)] = Side::UNREACHED;
        self
    }
}

/// Whether an effect may change the ARM condition flags.
fn writes_flags(effect: &Effect, schema: u32) -> bool {
    match effect {
        Effect::Write { .. } | Effect::StorePair { .. } | Effect::StoreMemoryLanes { .. } => false,
        Effect::Arm32Branch { .. } => false,
        Effect::Arm32Float { op, .. } => *op == Arm32FloatOp::TransferFlags,
        _ => match effect_variables(effect, schema) {
            Some((_, writes)) => writes
                .iter()
                .any(|variable| matches!(variable, Variable::Nzcv | Variable::Flags)),
            None => true,
        },
    }
}

/// An ARM32 register write under a condition: the code under which it
/// happens, the register and the value.
fn conditional_write(effect: &Effect) -> Option<(u8, &RegisterSlice, &Value)> {
    let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Select {
                condition: SelectCondition::Arm32 { code },
                when_true,
                when_false,
                ..
            },
        ..
    } = effect
    else {
        return None;
    };
    match (keeps(when_true, slice), keeps(when_false, slice)) {
        (false, true) => Some((*code, slice, when_true)),
        (true, false) => Some((*code ^ 1, slice, when_false)),
        _ => None,
    }
}

/// Whether `value` is what `slice` holds.
fn keeps(value: &Value, slice: &RegisterSlice) -> bool {
    matches!(value, Value::Read { location }
        if matches!(location.as_ref(), Location::Register { slice: read } if read == slice))
}

/// What an unmodeled ARM32 instruction that does not touch the VFP registers
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plain {
    /// It computes, loads or stores in the core registers, or traps.
    Core,
    /// It may return.
    Return,
    /// It may jump where a register or a loaded word says.
    Jump,
}

const PC: u32 = 15;

/// [`Plain`] of `instruction`; `None` for a VFP, Advanced SIMD or system
/// instruction, a branch and every form not listed.
fn plain(instruction: &InstructionIr, thumb: bool) -> Option<Plain> {
    let text = std::str::from_utf8(instruction.bytes.as_bytes()).ok()?;
    let raw = u32::from_str_radix(text, 16).ok()?;
    match (thumb, text.len()) {
        (false, 8) => plain_a32(raw.swap_bytes()),
        (true, 4) => plain_t16(raw.swap_bytes() >> 16),
        (true, 8) => {
            let word = raw.swap_bytes();
            plain_t32(word & 0xffff, word >> 16)
        }
        _ => None,
    }
}

fn to_pc(returns: bool) -> Option<Plain> {
    Some(if returns { Plain::Return } else { Plain::Jump })
}

fn plain_a32(word: u32) -> Option<Plain> {
    if word >> 28 == 15 {
        return None;
    }
    let base = word >> 16 & 15;
    if word & 0x0fff_fff0 == 0x012f_ff10 {
        return to_pc(word & 15 == 14); // bx
    }
    if word & 0x0ff0_00f0 == 0x07f0_00f0 {
        return Some(Plain::Core); // udf
    }
    match word >> 25 & 7 {
        // The miscellaneous group: status registers, exceptions, clz.
        0 if word & 0x0190_0000 == 0x0100_0000 => None,
        // MOVW, MOVT, hints and writes of the status register.
        1 if word & 0x0190_0000 == 0x0100_0000 => Some(Plain::Core),
        0 | 1 if word >> 12 & 15 == PC => to_pc(word & 0x0fff_ffff == 0x01a0_f00e),
        2 | 3 if word >> 12 & 15 == PC => to_pc(word >> 20 & 1 == 1 && base == 13),
        0..=3 => Some(Plain::Core),
        4 if word >> 20 & 1 == 1 && word >> 15 & 1 == 1 => to_pc(base == 13),
        4 => Some(Plain::Core),
        _ => None,
    }
}

fn plain_t16(word: u32) -> Option<Plain> {
    match word >> 8 {
        0x47 if word & 0x87 == 0 => to_pc(word >> 3 & 15 == 14), // bx
        0x46 if word & 0x87 == 0x87 => to_pc(word >> 3 & 15 == 14), // mov pc
        0xbd => Some(Plain::Return),                             // pop {..., pc}
        0x47 | 0xbe => None,                                     // blx, bkpt
        0xde => Some(Plain::Core),                               // udf
        0x00..=0xcf => Some(Plain::Core),
        _ => None,
    }
}

fn plain_t32(first: u32, second: u32) -> Option<Plain> {
    let base = first & 15;
    let load = first >> 4 & 1 == 1;
    match first >> 8 {
        // Table branches.
        0xe8 if first & 0xfff0 == 0xe8d0 && second & 0xffe0 == 0xf000 => to_pc(false),
        // Load and store dual and exclusive.
        0xe8 | 0xe9 if first >> 6 & 1 == 1 => Some(Plain::Core),
        // Load and store multiple; the other two of the group are SRS and RFE.
        0xe8 | 0xe9 if matches!(first >> 7 & 3, 1 | 2) => match load && second >> 15 == 1 {
            true => to_pc(base == 13),
            false => Some(Plain::Core),
        },
        // Data processing: shifted register; register, and multiplication.
        0xea | 0xeb | 0xfa | 0xfb => Some(Plain::Core),
        // Data processing: immediate.
        0xf0..=0xf7 if second >> 15 == 0 => Some(Plain::Core),
        // Load and store single.
        0xf8 if load && second >> 12 == PC && first >> 5 & 3 == 2 => to_pc(base == 13),
        0xf8 => Some(Plain::Core),
        _ => None,
    }
}

/// An effect with the register reads and writes of FNMUL, which no profile
/// models.
fn negated_multiply(word: u32) -> Option<Effect> {
    let bits = match word & 0xffe0_fc00 {
        0x1e60_8800 => 64,
        0x1e20_8800 => 32,
        _ => return None,
    };
    let slice = |register: u32| RegisterSlice {
        root: format!("v{}", register & 31).into(),
        low_bit: 0,
        bits,
    };
    let read = |register| {
        Box::new(Value::Read {
            location: Box::new(Location::Register {
                slice: slice(register),
            }),
        })
    };
    Some(Effect::Write {
        destination: Location::Register { slice: slice(word) },
        value: Value::Binary {
            op: BinaryOp::Multiply,
            left: read(word >> 5),
            right: read(word >> 16),
            bits: u16::from(bits),
        },
        zero_extend_upper: true,
    })
}

/// Whether `effect` is Go's write barrier, which keeps every register its
/// caller uses (`runtime.gcWriteBarrier`).
fn write_barrier(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::AbiCall {
            convention: CallConvention::GoWriteBarrierArm64,
            ..
        }
    )
}

/// Whether `effect` fills a whole V register from memory or with one
/// constant, as compilers do to copy a structure (`ldp q0, q1`) or to clear
/// one (`movi v0.2d, #0`). A `float` or `double` is loaded or set in its own
/// width.
fn fills_whole(effect: &Effect) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value,
        ..
    } = effect
    else {
        return false;
    };
    slice.low_bit == 0
        && slice.bits == 128
        && match value {
            Value::Read { location } => {
                matches!(location.as_ref(), Location::Memory { bits: 128, .. })
            }
            Value::RepeatLane {
                value, bits: 128, ..
            } => matches!(value.as_ref(), Value::Constant { .. }),
            _ => false,
        }
}

/// The slots each instruction leaves live, by block: those some path reads,
/// or returns, before a call. A call clears them all and a jump out of the
/// function uses none, since both are what the answer is asked for. The
/// upper half has the slots some path reads in another way than by a store
/// of the whole register; a return is no such read, and an instruction
/// without an answer may read them all. `core` tells the instructions that name
/// no such register ([`is_core`]).
fn live_after(
    ir: &FunctionIr,
    index: &BTreeMap<u64, usize>,
    names: &[&str],
    vfp: bool,
    core: &[Vec<bool>],
) -> Vec<Vec<u32>> {
    let both = |slots: u16| u32::from(slots) << 16 | u32::from(slots);
    // The slots read and written by each instruction; `None` for a call.
    let steps: Vec<Vec<Option<(u32, u16)>>> = ir
        .blocks
        .iter()
        .zip(core)
        .map(|(block, core)| {
            block
                .instructions
                .iter()
                .zip(core)
                .map(|(instruction, &core)| {
                    if core {
                        return Some((0, 0));
                    }
                    let (mut reads, mut writes) = (0u32, 0u16);
                    for effect in &instruction.effects {
                        if write_barrier(effect) {
                            continue;
                        }
                        if matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. }) {
                            return None;
                        }
                        if matches!(
                            effect,
                            Effect::Return { .. }
                                | Effect::RegisterReturn { .. }
                                | Effect::Arm32Return { .. }
                        ) {
                            reads |= u32::from(slots_of(0, vfp));
                            continue;
                        }
                        let (mut here, mut sets) = (0u32, 0u16);
                        let answered = accesses(
                            effect,
                            ir.schema_version,
                            &mut |root, low, bits, stored| {
                                let slots =
                                    access_slots(names, vfp, root, low, bits).map_or(0, |a| a.0);
                                here |= if stored {
                                    u32::from(slots)
                                } else {
                                    both(slots)
                                };
                            },
                            &mut |root, low, bits, kept| {
                                if !kept {
                                    sets |= access_slots(names, vfp, root, low, bits)
                                        .map_or(0, |a| a.0);
                                }
                            },
                        );
                        if !answered {
                            here |= u32::from(u16::MAX) << 16;
                        }
                        reads |= here & !both(writes);
                        writes |= sets;
                    }
                    Some((reads, writes))
                })
                .collect()
        })
        .collect();
    let mut entered = vec![0u32; ir.blocks.len()];
    let mut after: Vec<Vec<u32>> = steps.iter().map(|steps| vec![0; steps.len()]).collect();
    for _ in 0..MAX_PASSES {
        let mut changed = false;
        for (position, block) in ir.blocks.iter().enumerate().rev() {
            let mut live = block
                .successors
                .iter()
                .filter_map(|next| index.get(next))
                .fold(0, |live, &next| live | entered[next]);
            for (step, after) in steps[position].iter().zip(&mut after[position]).rev() {
                *after = live;
                live = step.map_or(0, |(reads, writes)| live & !both(writes) | reads);
            }
            changed |= entered[position] != live;
            entered[position] = live;
        }
        if !changed {
            return after;
        }
    }
    // Given up: every slot may be read as a value.
    for live in after.iter_mut().flatten() {
        *live |= u32::from(u16::MAX) << 16;
    }
    after
}

/// Note that the body hands `slots`, untouched, to the function at `to`.
fn hand_on(found: &mut Flow, to: u64, slots: u16) {
    if slots == 0 {
        return;
    }
    match found.forwarded.iter_mut().find(|(known, _)| *known == to) {
        Some((_, known)) => *known |= slots,
        None => found.forwarded.push((to, slots)),
    }
}

/// Whether `instruction` only computes with core registers or moves them from
/// and to memory, so that no vector register is of interest to it.
fn is_core(instruction: &InstructionIr) -> bool {
    let plain = |effect: &Effect| matches!(effect, Effect::Write { .. } | Effect::StorePair { .. });
    instruction.effects.iter().all(plain)
        && a64_word(instruction).is_some_and(|word| match word >> 25 & 15 {
            // Vectors, scalable ones and what has no meaning.
            0..=3 | 7 | 15 => false,
            6 | 14 => word >> 26 & 1 == 0,
            _ => true,
        })
}

/// What the argument slots of `convention` hold at the calls and jumps out of
/// `ir`.
pub(crate) fn at_calls(
    ir: &FunctionIr,
    convention: CallConvention,
) -> Option<BTreeMap<u64, SiteState>> {
    Some(follow(ir, convention, true, &|_| false, Asked::Sites)?.sites)
}

/// The pointer an effect stores through, with the values it stores.
fn store_through(effect: &Effect) -> Option<(&str, impl Iterator<Item = &Value>)> {
    let (address, first, second, rest) = match effect {
        Effect::Write {
            destination: Location::Memory { address, .. },
            value,
            ..
        } => (address, Some(value), None, &[][..]),
        Effect::StorePair {
            address,
            first,
            second,
            ..
        } => (address, Some(first), Some(&**second), &[][..]),
        Effect::StoreWords32 { address, values } => (address, None, None, values.as_slice()),
        _ => return None,
    };
    let base = address.base.as_ref().filter(|_| address.index.is_none())?;
    Some((&*base.root, first.into_iter().chain(second).chain(rest)))
}

/// One of D8 to D15, if `value` is what it holds, with its bit.
fn preserved(value: &Value) -> Option<(&str, u8)> {
    let Value::Read { location } = value else {
        return None;
    };
    let Location::Register { slice } = location.as_ref() else {
        return None;
    };
    let number = vector_register(&slice.root).filter(|number| (8..16).contains(number))?;
    Some((&*slice.root, 1 << (number - 8)))
}

/// The stores with which `ir` takes a picture of its registers: those through
/// one pointer it received, if they put away D8 to D15, all or all but two, as
/// the function received them. Its caller must find these preserved, and a
/// function that saves them for itself has them in its frame. One that stores
/// them for somebody else (`getcontext`, the start of an unwinder) stores what
/// every register holds, the argument registers among them, which says nothing
/// of a parameter. `entry_registers` has the same rule for the general
/// registers (`dumps`), but reads them from the built function; this pass has
/// the lifted one alone.
fn pictured(ir: &FunctionIr, convention: CallConvention) -> BTreeSet<u64> {
    let stack = match convention {
        CallConvention::Aapcs64 => "sp",
        CallConvention::Aapcs32Vfp => "arm_r13",
        _ => return BTreeSet::new(),
    };
    let entry = ir.blocks.iter().find(|block| block.start == ir.entry);
    let instructions = entry.map_or(&[][..], |block| block.instructions.as_slice());
    // Nearly every function ends here.
    let puts_away = |effect: &Effect| {
        store_through(effect).is_some_and(|(base, mut values)| {
            base != stack && values.any(|value| preserved(value).is_some())
        })
    };
    if !(instructions.iter()).any(|one| one.effects.iter().any(puts_away)) {
        return BTreeSet::new();
    }
    // By pointer: which of the eight went there, and the stores.
    let mut through: BTreeMap<&str, (u8, Vec<u64>)> = BTreeMap::new();
    let mut written: BTreeSet<String> = BTreeSet::new();
    for instruction in instructions {
        let stores = instruction.effects.iter().map(store_through);
        let stores: Option<Vec<_>> = stores.collect();
        if let Some(stores) = stores.filter(|stores| !stores.is_empty()) {
            let base = stores[0].0;
            let received = base != stack && !written.contains(base);
            if received && stores.iter().all(|(other, _)| *other == base) {
                let (kept, places) = through.entry(base).or_default();
                let values = stores.into_iter().flat_map(|(_, values)| values);
                for (root, bit) in values.filter_map(preserved) {
                    if !written.contains(root) {
                        *kept |= bit;
                    }
                }
                places.push(instruction.address);
            }
            continue;
        }
        let known = !is_call(instruction)
            && instruction.effects.iter().all(|effect| {
                write_barrier(effect)
                    || accesses(
                        effect,
                        ir.schema_version,
                        &mut |_, _, _, _| {},
                        &mut |root, _, _, _| {
                            written.insert(root.to_owned());
                        },
                    )
            });
        if !known {
            break;
        }
    }
    let through = through.into_values();
    through
        .filter(|(kept, _)| kept.count_ones() >= 6)
        .flat_map(|(_, places)| places)
        .collect()
}

/// Follow the argument slots of `convention` through `ir`. `complete`: the
/// traversal of the function reached every edge. `stub` tells the import
/// stubs, whose code is not the function's when a jump leads to one.
#[cfg(test)]
pub(crate) fn flow(
    ir: &FunctionIr,
    convention: CallConvention,
    complete: bool,
    stub: &dyn Fn(u64) -> bool,
) -> Option<Flow> {
    let whole = follow(ir, convention, complete, stub, Asked::Whole);
    // The two short ways give the same as far as they answer.
    let without = |flow: &Flow| Flow {
        returned: flow.returned & !SOLE,
        others: flow.others.map(|held| held & !SOLE),
        integer: flow.integer & !SOLE,
        sites: BTreeMap::new(),
        ..flow.clone()
    };
    let callee = follow(ir, convention, complete, stub, Asked::Callee);
    assert_eq!(callee.as_ref().map(without), whole.as_ref().map(without));
    let sites = follow(ir, convention, complete, stub, Asked::Sites);
    assert_eq!(
        sites.map(|flow| flow.sites),
        whole.clone().map(|flow| flow.sites)
    );
    whole
}

/// The part of [`flow`] that is `asked` for.
fn follow(
    ir: &FunctionIr,
    convention: CallConvention,
    complete: bool,
    stub: &dyn Fn(u64) -> bool,
    asked: Asked,
) -> Option<Flow> {
    let names = registers(convention)?;
    let vfp = convention == CallConvention::Aapcs32Vfp;
    let a64 = is_a64(convention);
    let count = if vfp { 16 } else { names.len() };
    // Go's prologue may grow the stack and start the function again, with
    // the arguments it stored loaded back: what the entry holds is still
    // what the caller put there, and the growth call takes none of it.
    let restarts = match convention {
        CallConvention::GoInternalArm64 => super::calls::restarting_blocks(ir),
        _ => Vec::new(),
    };
    let index: BTreeMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| block.start == ir.entry || !stub(block.start))
        .map(|(position, block)| (block.start, position))
        .collect();
    let thumb = vfp
        && ir
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| instruction.bytes.len() == 4);
    // The places the function may leave from, apart from its returns.
    let mut exits = BTreeSet::new();
    let mut found = Flow::default();
    // The slots still untouched at the end of each block.
    let mut left = vec![0u16; ir.blocks.len()];
    // What each slot may hold.
    let mut states: Vec<Option<State>> = vec![None; ir.blocks.len()];
    let entry = index.get(&ir.entry).copied()?;
    states[entry] = Some(State::new(Side {
        held: [ENTRY; HELD],
        valued: 0,
        left: None,
    }));
    // Asked once: the blocks are gone through more than once.
    let core: Vec<Vec<bool>> = ir
        .blocks
        .iter()
        .map(|block| {
            let instructions = block.instructions.iter();
            instructions.map(|one| a64 && is_core(one)).collect()
        })
        .collect();
    // Only the sites tell what `live` is for: `valued`, and SOLE, which every
    // reader of `returned`, `others` and `integer` leaves out.
    let live: Vec<Vec<u32>> = match asked {
        Asked::Callee => core.iter().map(|core| vec![0; core.len()]).collect(),
        _ => live_after(ir, &index, names, vfp, &core),
    };
    let pictured = pictured(ir, convention);
    // Slots open for another reason than a call through a pointer.
    let mut unknown = 0u16;
    // V registers copied to a core register while they hold the caller's
    // value.
    let mut copies = 0u8;
    let integer = integer_result(convention);
    let mask = |state: &Slots, test: &dyn Fn(u8) -> bool| {
        (0..count)
            .filter(|&slot| test(state[slot]))
            .fold(0u16, |mask, slot| mask | 1 << slot)
    };
    let mut settled = false;
    // Whether the state of a block changed since the block was gone through.
    // Going through it again with the same one adds nothing: what is found is
    // only ever joined, and a site has the state it had.
    let mut due = vec![false; ir.blocks.len()];
    due[entry] = true;
    for _ in 0..MAX_PASSES {
        let mut changed = false;
        for (position, block) in ir.blocks.iter().enumerate() {
            if !std::mem::take(&mut due[position]) {
                continue;
            }
            let Some(mut flowing) = states[position] else {
                continue;
            };
            let around = live[position].iter().zip(&core[position]);
            for (instruction, (live, &core)) in block.instructions.iter().zip(around) {
                // The integer result register says nothing at a call.
                if asked == Asked::Sites && core {
                    continue;
                }
                if pictured.contains(&instruction.address) {
                    continue;
                }
                let mut called = None;
                let known = a64.then(|| a64_gap(instruction)).flatten();
                if vfp
                    && instruction.status == LiftStatus::Opaque
                    && let Some(plain) = plain(instruction, thumb)
                {
                    flowing.merge();
                    let Side {
                        held: state, left, ..
                    } = flowing.sides[0];
                    match plain {
                        Plain::Return => found.leave(&state, left),
                        // Of a jump with successors they are the targets.
                        Plain::Jump if block.successors.len() < 2 => {
                            found.reads.open |= mask(&state, &|slot| slot & ENTRY != 0);
                            exits.insert(instruction.address);
                            if !found.tails.contains(&0) {
                                found.tails.push(0);
                            }
                        }
                        Plain::Core | Plain::Jump => {}
                    }
                    continue;
                }
                let opaque = |effect: &Effect| matches!(effect, Effect::Opaque { .. });
                let operands = (a64 && known.is_none() && instruction.effects.iter().any(opaque))
                    .then(|| a64_vector_operands(a64_word(instruction)?))
                    .flatten();
                // Entry slots this instruction stores one by one: a D
                // register stored as two words is one double.
                let mut words = 0u16;
                for effect in known.as_ref().unwrap_or(&instruction.effects) {
                    if write_barrier(effect) {
                        continue;
                    }
                    if restarts.get(position) == Some(&true)
                        && matches!(
                            effect,
                            Effect::AbiCall {
                                convention: CallConvention::GoMorestackArm64
                                    | CallConvention::GoUnresolved,
                                ..
                            }
                        )
                    {
                        flowing = State::new(Side::UNREACHED);
                        continue;
                    }
                    let conditional = conditional_write(effect).filter(|(_, slice, value)| {
                        let mut vector = names.contains(&&*slice.root);
                        value_reads(value, false, &mut |root, _, _, _| {
                            vector |= names.contains(&root);
                        });
                        vfp && vector
                    });
                    match effect {
                        _ if conditional.is_some() => {
                            let (code, ..) = conditional.unwrap_or_else(|| unreachable!());
                            flowing.split(code);
                        }
                        Effect::Arm32Branch { target, .. }
                        | Effect::Aarch64Branch { target, .. }
                            if !index.contains_key(target) =>
                        {
                            // A jump out of the function under a condition.
                            let handed = mask(&flowing.merged().held, &|slot| slot & ENTRY != 0);
                            hand_on(&mut found, *target, handed);
                            exits.insert(instruction.address);
                            if !found.tails.contains(target) {
                                found.tails.push(*target);
                            }
                            continue;
                        }
                        Effect::Call { .. }
                        | Effect::AbiCall { .. }
                        | Effect::Branch { .. }
                        | Effect::Return { .. }
                        | Effect::RegisterReturn { .. }
                        | Effect::Arm32Return { .. }
                        | Effect::Opaque { .. }
                        | Effect::BoundedOpaque { .. } => flowing.merge(),
                        _ if flowing.base.is_some() && writes_flags(effect, ir.schema_version) => {
                            flowing.merge();
                        }
                        _ => {}
                    }
                    for side in 0..2 {
                        if side == 1 && flowing.base.is_none() {
                            flowing.sides[1] = flowing.sides[0];
                            break;
                        }
                        if flowing.sides[side].held[0] == 0
                            || conditional.is_some_and(|(code, ..)| usize::from(code & 1) != side)
                        {
                            continue;
                        }
                        let Side {
                            held: state,
                            valued,
                            left: result_of,
                        } = &mut flowing.sides[side];
                        let target = match effect {
                            Effect::Call { target, .. } | Effect::AbiCall { target, .. } => {
                                called = Some(match target {
                                    ControlTarget::Direct { address } => Some(*address),
                                    ControlTarget::Indirect { .. } => None,
                                });
                                Some(target)
                            }
                            Effect::Branch { target, .. } => match target {
                                ControlTarget::Direct { address } => {
                                    (!index.contains_key(address)).then_some(target)
                                }
                                ControlTarget::Indirect { .. } => {
                                    block.successors.is_empty().then_some(target)
                                }
                            },
                            Effect::Return { .. }
                            | Effect::RegisterReturn { .. }
                            | Effect::Arm32Return { .. } => {
                                found.leave(state, *result_of);
                                None
                            }
                            Effect::Opaque { .. } if operands.is_some() => {
                                let touched = operands.unwrap_or_default();
                                unknown |= touched & mask(state, &|slot| slot & ENTRY != 0);
                                // A later read of the register it writes is
                                // no read of the caller's value.
                                let to = a64_word(instruction).and_then(a64_vector_destination);
                                for (slot, held) in state.iter_mut().enumerate().take(count) {
                                    if touched & (1 << slot) != 0 {
                                        *held |= OTHER;
                                    }
                                    if to == Some(slot) {
                                        *held = *held & !ENTRY | OTHER;
                                    }
                                }
                                if touched & 1 != 0 {
                                    *result_of = None;
                                }
                                continue;
                            }
                            Effect::Opaque { .. } => {
                                unknown |= mask(state, &|slot| slot & ENTRY != 0);
                                *state = [OTHER; HELD];
                                *result_of = None;
                                continue;
                            }
                            Effect::BoundedOpaque { registers, .. } => {
                                unknown |= mask(state, &|slot| slot & ENTRY != 0);
                                for root in registers {
                                    if let Some((slots, _)) = access_slots(names, vfp, root, 0, 128)
                                    {
                                        (0..count)
                                            .filter(|slot| slots & (1 << slot) != 0)
                                            .for_each(|slot| state[slot] = OTHER);
                                        if slots & 1 != 0 {
                                            *result_of = None;
                                        }
                                    } else if root == integer {
                                        state[INTEGER] = OTHER;
                                    }
                                }
                                continue;
                            }
                            _ => None,
                        };
                        if let Some(target) = target {
                            if called.is_none() {
                                let to = match target {
                                    ControlTarget::Direct { address } => *address,
                                    ControlTarget::Indirect { .. } => 0,
                                };
                                if !found.tails.contains(&to) {
                                    found.tails.push(to);
                                }
                            }
                            let handed = mask(state, &|slot| slot & ENTRY != 0);
                            match target {
                                ControlTarget::Direct { address } => {
                                    hand_on(&mut found, *address, handed);
                                }
                                ControlTarget::Indirect { .. } => found.reads.open |= handed,
                            }
                            exits.insert(instruction.address);
                            if asked == Asked::Callee {
                                continue;
                            }
                            let site = SiteState {
                                entry: mask(state, &|slot| slot & !READ == ENTRY),
                                written: mask(state, &|slot| slot & WRITTEN != 0),
                                read: mask(state, &|slot| slot & READ != 0),
                                mixed: mask(state, &|slot| {
                                    slot & WRITTEN != 0 && slot & OTHER != 0
                                }),
                                shared: mask(state, &|slot| slot & (WRITTEN | SOLE) == WRITTEN),
                                carried: mask(state, &|slot| {
                                    slot & (ENTRY | WRITTEN | OTHER | UNREAD) == WRITTEN
                                }) & !*valued,
                                left: result_of.filter(|_| state[0] & (OTHER | READ) == OTHER),
                            };
                            found.sites.insert(instruction.address, site);
                            continue;
                        }
                        let mut writes = 0u16;
                        let mut kept = 0u16;
                        let mut reads = 0u16;
                        // The integer return register, and whether the
                        // effect writes a vector register.
                        let (mut taken, mut set, mut vector) = (false, false, false);
                        // FMOV to a core register copies the bits, of a
                        // float too: no evidence of the width where another
                        // read gives it.
                        let copied = !vfp
                            && matches!(
                                effect,
                                Effect::Write {
                                    destination: Location::Register { slice },
                                    value: Value::Read { .. },
                                    ..
                                } if slice.root.starts_with('x')
                            );
                        let mut on = |root: &str, low: u16, bits: u16, stored: bool| {
                            let Some((slots, double)) = access_slots(names, vfp, root, low, bits)
                            else {
                                taken |= root == integer;
                                return;
                            };
                            let incoming = (0..count)
                                .filter(|slot| {
                                    slots & (1 << slot) != 0 && state[*slot] & ENTRY != 0
                                })
                                .fold(0u16, |all, slot| all | 1 << slot);
                            reads |= slots;
                            if stored {
                                unknown |= incoming;
                            } else {
                                found.reads.read |= incoming;
                                if !vfp && incoming != 0 {
                                    let incoming = incoming as u8;
                                    let low = low == 0;
                                    if copied {
                                        copies |= incoming;
                                    } else {
                                        if !(low && bits == 32) {
                                            found.reads.double |= incoming;
                                        }
                                        if !(low && bits == 64) {
                                            found.reads.single |= incoming;
                                        }
                                    }
                                }
                                if let Some(double) = double.filter(|_| incoming == slots) {
                                    found.reads.double |= 1 << double;
                                }
                            }
                        };
                        let answered = if let Some((_, slice, value)) = conditional {
                            value_reads(value, false, &mut on);
                            let (low, bits) = (u16::from(slice.low_bit), u16::from(slice.bits));
                            writes |= access_slots(names, vfp, &slice.root, low, bits)
                                .map_or(0, |(slots, _)| slots);
                            vector = true;
                            true
                        } else {
                            accesses(
                                effect,
                                ir.schema_version,
                                &mut on,
                                &mut |root, low, bits, keeps| {
                                    if let Some((slots, _)) =
                                        access_slots(names, vfp, root, low, bits)
                                    {
                                        *if keeps { &mut kept } else { &mut writes } |= slots;
                                    }
                                    set |= root == integer;
                                    vector |= vector_register(root).is_some();
                                },
                            )
                        };
                        let to_memory = matches!(
                            effect,
                            Effect::Write {
                                destination: Location::Memory { .. },
                                ..
                            } | Effect::StorePair { .. }
                        );
                        if vfp && to_memory && answered {
                            words |= reads & mask(state, &|slot| slot & ENTRY != 0);
                            for index in 0..8 {
                                let slots = slots_of(index, true);
                                if words & slots == slots {
                                    found.reads.double |= 1 << index;
                                }
                            }
                        }
                        if !answered {
                            unknown |= mask(state, &|slot| slot & ENTRY != 0);
                            *state = [OTHER; HELD];
                            *result_of = None;
                            continue;
                        }
                        // What a whole register brings has a value where
                        // some path reads it as one.
                        let valued_now = if a64 && fills_whole(effect) {
                            (live >> 16) as u16
                        } else {
                            u16::MAX
                        };
                        *valued = *valued & !writes | writes & valued_now | kept;
                        for (slot, held) in state.iter_mut().enumerate().take(count) {
                            if reads & (1 << slot) != 0 {
                                *held = *held & !UNREAD | READ;
                            }
                            let sole = if live & (1 << slot) == 0 { SOLE } else { 0 };
                            if writes & (1 << slot) != 0 {
                                *held = WRITTEN | UNREAD | sole;
                            } else if kept & (1 << slot) != 0 {
                                *held |= WRITTEN | UNREAD | sole;
                            }
                        }
                        let held = &mut state[INTEGER];
                        if taken {
                            let moved = if vector && !to_memory { MOVED } else { READ };
                            *held = *held & !UNREAD | moved;
                        }
                        if set {
                            *held = WRITTEN | UNREAD;
                        }
                    }
                }
                if let Some(to) = called {
                    flowing = State::new(Side {
                        held: [OTHER; HELD],
                        valued: 0,
                        left: to,
                    });
                }
            }
            left[position] = mask(&flowing.merged().held, &|slot| slot & ENTRY != 0);
            let condition = match block
                .instructions
                .last()
                .map(|last| last.effects.as_slice())
            {
                Some(
                    [
                        ..,
                        Effect::Arm32Branch {
                            target,
                            condition: Arm32Condition::Nzcv { code },
                        },
                    ],
                ) if block.successors.iter().any(|next| next != target) => Some((*target, *code)),
                _ => None,
            };
            for address in &block.successors {
                let Some(&next) = index.get(address) else {
                    continue;
                };
                let edge = match condition {
                    Some((target, code)) if target == *address => flowing.taken(code),
                    Some((_, code)) => flowing.taken(code ^ 1),
                    None => flowing,
                };
                let joined = states[next].map_or(edge, |known| known.join(edge));
                if states[next] != Some(joined) {
                    states[next] = Some(joined);
                    due[next] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        unknown = u16::MAX;
    } else if !complete {
        // The code not traversed is entered from the end of some block.
        unknown |= left.iter().fold(0, |all, slots| all | slots);
    }
    if !settled || !complete {
        found.returned |= OTHER;
    } else if found.returned & !(UNREAD | SOLE) == ENTRY | WRITTEN {
        // `return c ? 1.0 : x` hands X back without another read of it.
        found.reads.read |= slots_of(0, vfp);
        found.reads.double |= u8::from(vfp);
    }
    copies &= !(found.reads.double | found.reads.single);
    found.reads.double |= copies;
    found.reads.single |= copies;
    found.wrapper = exits.len() == 1;
    let all = u16::MAX >> (16 - count);
    let open = (found.reads.open | unknown) & all;
    let strong = if found.wrapper { open } else { unknown };
    found.reads.set_open(open, strong, vfp);
    found.forwarded.sort_unstable();
    found.tails.sort_unstable();
    Some(found)
}

/// The slots the function at `entry` reads, following what each body hands
/// on. `import` answers for a function the image's code does not define,
/// `body` for one it does; without an answer the slots stay open. The
/// answer depends on nothing asked before: a function already on the chain
/// (recursion) reads nothing more on that path, and past the bounds the
/// slots are open.
pub(crate) fn resolve(
    entry: u64,
    vfp: bool,
    body: &mut dyn FnMut(u64) -> Option<std::sync::Arc<Flow>>,
    import: &mut dyn FnMut(u64) -> Option<Reads>,
) -> Reads {
    fn visit(
        entry: u64,
        vfp: bool,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<std::sync::Arc<Flow>>,
        import: &mut dyn FnMut(u64) -> Option<Reads>,
    ) -> Reads {
        if let Some(reads) = import(entry) {
            return reads;
        }
        let Some(left) = budget.checked_sub(1).filter(|_| chain.len() < MAX_DEPTH) else {
            return Reads::UNKNOWN;
        };
        *budget = left;
        let Some(flow) = body(entry) else {
            return Reads::UNKNOWN;
        };
        let mut reads = flow.reads;
        let (mut open, mut strong) = (reads.open, reads.strong(vfp));
        let mut handed_on = 0;
        chain.push(entry);
        for &(to, handed) in &flow.forwarded {
            let handed = handed & !reads.read;
            if handed == 0 || chain.contains(&to) {
                continue;
            }
            let inner = visit(to, vfp, chain, budget, body, import);
            reads.read |= handed & inner.read;
            open |= handed & inner.open;
            handed_on |= handed & inner.strong(vfp);
            if !vfp {
                reads.double |= handed as u8 & inner.double;
                reads.single |= handed as u8 & inner.single;
                continue;
            }
            for index in 0..8 {
                let slots = slots_of(index, true);
                if inner.double & (1 << index) != 0 && handed & slots == slots {
                    reads.double |= 1 << index;
                }
            }
        }
        chain.pop();
        if flow.wrapper || reads.read != 0 {
            strong |= flow.reads.open | handed_on;
        }
        reads.set_open(open, strong, vfp);
        reads
    }
    visit(
        entry,
        vfp,
        &mut Vec::new(),
        &mut MAX_BODIES.clone(),
        body,
        import,
    )
}

/// What the function at `entry` leaves in its first vector register
/// ([`Reads::result`]), `body` and `import` as in [`resolve`]: its own
/// writes and the answers of the functions it ends in must agree. The
/// answer depends on nothing asked before: a function that ends in itself,
/// through others or not, is `Open`.
pub(crate) fn float_result(
    entry: u64,
    vfp: bool,
    body: &mut dyn FnMut(u64) -> Option<std::sync::Arc<Flow>>,
    import: &mut dyn FnMut(u64) -> Option<Reads>,
) -> FloatResult {
    fn visit(
        entry: u64,
        vfp: bool,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<std::sync::Arc<Flow>>,
        import: &mut dyn FnMut(u64) -> Option<Reads>,
    ) -> FloatResult {
        if chain.contains(&entry) {
            return FloatResult::Open;
        }
        if let Some(reads) = import(entry) {
            return reads.result;
        }
        let Some(left) = budget.checked_sub(1).filter(|_| chain.len() < MAX_DEPTH) else {
            return FloatResult::Open;
        };
        *budget = left;
        let Some(flow) = body(entry) else {
            return FloatResult::Open;
        };
        let mut result = flow.own_result(vfp);
        chain.push(entry);
        for &to in &flow.tails {
            if result == Some(FloatResult::Open) {
                break;
            }
            let ends = match to {
                0 => FloatResult::Open,
                to => visit(to, vfp, chain, budget, body, import),
            };
            result = Some(result.map_or(ends, |known| known.join(ends)));
        }
        chain.pop();
        // A function that never returns leaves nothing.
        result.unwrap_or_default()
    }
    visit(
        entry,
        vfp,
        &mut Vec::new(),
        &mut MAX_BODIES.clone(),
        body,
        import,
    )
}

#[cfg(test)]
#[path = "arm_vectors_tests.rs"]
mod tests;
