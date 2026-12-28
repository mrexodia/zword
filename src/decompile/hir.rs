//! High-level IR of the native decompiler pipeline.
//!
//! A function is a control-flow graph of blocks over one value arena in
//! pruned SSA form. Constants, live-in values and unknown values are leaves
//! without a position; every other value is listed once, in execution order,
//! in the phi list or body of its block. Each value records the instructions
//! it came from and whether it is derived, assumed or unknown.

use serde::{Deserialize, Serialize};

use crate::analysis::BoundaryConfidence;
use crate::ir::{
    Aarch64AesOp, Aarch64IntrinsicOp, BinaryOp, CallConvention, Effect, FlagRule, LiftStatus,
    PackedBinaryOp,
};
use crate::pe_import_calls::PeImportTransfer;
use crate::ssa::Variable;

use super::origin::{AssumptionId, Basis, Evidence, InsnIx, OriginId, OriginTable, RuleId};

pub type ValueId = u32;
pub type BlockId = u32;
pub type VarId = u16;
/// A memory state. Until memory is partitioned it is an ordinary value of
/// the single memory variable.
pub type MemId = ValueId;
pub type SlotId = u32;
pub type IntrinsicId = u32;
/// Index into `Function::symbols`.
pub type Symbol = u32;

pub const MAX_ISSUES: usize = 1_024;

/// The 128 bits of an integer constant, held as two 64-bit halves.
///
/// A `u128` is aligned to 16 bytes. As the payload of `Op::Const` it made
/// every operation 32 bytes and every value 64, where the halves leave them
/// at 24 and 48: the value arena of a large function is a quarter smaller.
/// It converts from and to `u128` and is stored as that number.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "u128", into = "u128")]
pub struct Const128 {
    low: u64,
    high: u64,
}

impl Const128 {
    pub const ZERO: Self = Self::new(0);

    pub const fn new(value: u128) -> Self {
        Self {
            low: value as u64,
            high: (value >> 64) as u64,
        }
    }

    pub const fn get(self) -> u128 {
        (self.high as u128) << 64 | self.low as u128
    }
}

impl From<u128> for Const128 {
    fn from(value: u128) -> Self {
        Self::new(value)
    }
}

impl From<Const128> for u128 {
    fn from(value: Const128) -> Self {
        value.get()
    }
}

impl PartialEq<u128> for Const128 {
    fn eq(&self, other: &u128) -> bool {
        self.get() == *other
    }
}

impl std::ops::BitAnd<u128> for Const128 {
    type Output = u128;

    fn bitand(self, mask: u128) -> u128 {
        self.get() & mask
    }
}

impl std::fmt::Debug for Const128 {
    /// As the number prints.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.get(), formatter)
    }
}

impl std::fmt::LowerHex for Const128 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::LowerHex::fmt(&self.get(), formatter)
    }
}

/// What a value holds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// An unsigned bit vector of `bits` bits.
    Int,
    /// A flag tuple: the x86 arithmetic flags or NZCV.
    Flags,
    /// A memory state token.
    Mem,
    /// The results of a call or intrinsic, read through `Op::Result`.
    Tuple,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum IssueKind {
    /// The source IR covers the recorded graph only partially.
    SourcePartial,
    /// A recorded or decoded edge leaves the recovered blocks.
    MissingSuccessor,
    UnreachableBlock,
    /// An instruction without modeled semantics; its writes are unknown.
    UnmodeledInstruction,
    /// Two effects of one instruction write the same state.
    ConflictingWrites,
    /// An effect that violates the IR schema's own invariants.
    MalformedEffect,
    InferredCallAbi,
    /// An i386 call uses the callee's ret immediate without a proof of
    /// its stack depth. Keep the call site partial even with all arguments.
    UnprovenI386Stack,
    UnresolvedCallAbi,
    /// The block's continuation could not be derived from its last instruction.
    UnresolvedContinuation,
    /// A condition code this pipeline does not know.
    UnsupportedCondition,
    /// Simplification stopped at a resource cap. The function is valid and
    /// partially simplified.
    SimplifyLimit,
    /// A value the instruction at the address leaves in XMM0 reaches a
    /// return and the pseudocode does not show it (`xmm_results`).
    FloatReturnNotRendered,
    /// A value the instruction at the address leaves in XMM0 to XMM3
    /// reaches a call or a jump out of the function and the pseudocode does
    /// not show it (`xmm_results`).
    FloatCallArgumentNotRendered,
    /// The return at the address leaves a value the function wrote in X1,
    /// the AAPCS64 register of the second half of a 16-byte result, and no
    /// evidence says whether it is one (`pair_results`).
    SecondResultInX1,
    /// The same for RDX under System V AMD64 (`pair_results`).
    SecondResultInRdx,
    /// The same for the second half of a 64-bit result: EDX on i386
    /// (`results_i386` for PE code), V1 under MIPS O32, R4 under the 32-bit
    /// PowerPC ABI.
    SecondResultInEdx,
    SecondResultInV1,
    SecondResultInR4,
    /// The same for R1 of 32-bit ARM code.
    SecondResultInArmR1,
    /// The AArch64 call at the address gets an address of the function's own
    /// stack in X8 and may write the object there, and the pseudocode does not
    /// show it (`result_addresses`).
    ResultAddressNotShown,
    /// The function that the AArch64 call at the address reaches reads X8, and
    /// what is there is not known (`result_addresses`).
    CalleeInputUnknown,
    /// The 68000-family return at the address leaves a value the function
    /// wrote in a register other than D0, and nothing says whether a
    /// caller reads it (`m68k_results`).
    M68kValueLeftInRegister,
    /// The condition codes of a compare or test reach the 68000-family
    /// return at the address with nothing in the function reading them
    /// (`m68k_results`).
    M68kConditionCodesLeft,
    /// The return at the address, of a DOS program, leaves a value the
    /// function wrote in a register other than AX (`dos_results`).
    DosValueLeftInRegister,
    /// The flags of a comparison, or the carry flag the function set, reach
    /// the return at the address, of a DOS program, unread (`dos_results`).
    DosFlagsLeft,
    /// The return at the address, of a DOS program, leaves the direction
    /// flag set (`dos_results`).
    DosDirectionLeft,
    /// The constant format string of the call at the address takes an
    /// argument the pseudocode does not show (`calls::report_formats`).
    CallArgumentNotRendered,
    /// The function sets R2 or R3 for the ARM32 call at the address and leaves
    /// R1 unknown, and nothing says whether that is an argument
    /// (`calls::arm::behind_empty`).
    RegisterPairNotRendered,
    /// The function that the ARM32 call at the address reaches reads an
    /// argument on the stack that the pseudocode does not show
    /// (`calls::arm::stack_arguments`).
    StackArgumentNotRendered,
    /// The call at the address has an argument on the stack whose store is
    /// narrower than its place in big-endian memory, and the pseudocode
    /// does not show it (`target_order`).
    NarrowStackArgument,
    /// The function reads the second integer result register after the call
    /// at the address, and nothing shows that the callee returns a value in
    /// it (`second_registers`).
    SecondResultNotProven,
    /// The return at the address leaves a value of the function's own in a
    /// register that returns a floating-point result, and does not show it
    /// (`left_floats`).
    FloatLeft(FloatRegister),
    /// The value every return shows is one the function reads itself, and
    /// nothing says that it is a result
    /// (`condense_demand::settle_used_result`).
    UsedResultNotProven,
    /// The function returns a floating-point value, and XMM1 may hold the
    /// second half of it (`return_uses::float_results`).
    SecondFloatResultNotProven,
    /// A caller reads a floating-point value in XMM0 after its call of the
    /// function, which shows another result (`return_uses::float_results`).
    FloatResultReadByCaller,
    /// The callers read the floating-point value the function shows, and the
    /// function leaves another in RAX, which may be a part of the result
    /// (`return_uses::float_results`).
    IntegerBesideFloatResult,
    /// The function ends in tail calls that lead back to it: whether it returns
    /// a floating-point value is not known (`return_uses::float_results`).
    TailResultNotFollowed,
    /// The same of ARM32's S1 or D1; AArch64 has [`Self::FloatLeft`] for V1.
    SecondFloatResultInD1,
    /// The function returns what a call through a pointer left, and its
    /// callers do not agree which register, or how much of it, they read
    /// (`return_uses::float_results`).
    CallersDisagree,
    /// The function reads both R0 and D0 behind the call at the address, and a
    /// function returns its result in one of them (`arm32_float_results`).
    BothResultsRead,
    /// Nothing says in which registers the function gets its parameters and
    /// returns its result (`no_convention`).
    ConventionNotKnown,
    /// Some path reaches the return at the address with a value the function
    /// made, and another with the result register as the function received it
    /// (`one_path_results`).
    ResultOnOnePath,
}

impl IssueKind {
    /// Whether it says that a return leaves a floating-point value the text
    /// does not show.
    pub(crate) const fn is_float_result(self) -> bool {
        matches!(self, Self::FloatReturnNotRendered | Self::FloatLeft(_))
    }
}

/// A register, or half of one, that returns a floating-point result, by the
/// name its assembler gives it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FloatRegister {
    D0,
    /// The high half of D0.
    S1,
    D1,
    D2,
    D3,
    V1,
    Fa0,
    Fa1,
    F0,
    F1,
    F2,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Issue {
    pub kind: IssueKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<u64>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AssumptionKind {
    /// The callee follows this convention and returns to the next instruction.
    CallAbi { convention: CallConvention },
    /// The observed Darwin import uses its documented register contract
    /// on returning paths. Authentication remains a checked operation.
    DarwinStackCheck { slot: u64 },
    /// A caller observes only the listed state at a return.
    ReturnObservation,
    /// Authentication of the return address the function signed on entry
    /// (PACIASP/PACIBSP paired with AUTIASP/AUTIBSP, RETAA or RETAB)
    /// succeeds, so it yields the entry value of the link register; see
    /// `pac`.
    AuthenticatedReturn,
    /// A store-exclusive retried until it succeeds (LDXR/STXR loop) is the
    /// store of its successful iteration, with status 0; see `atomic`.
    ExclusiveStoreSucceeds,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Assumption {
    pub id: AssumptionId,
    pub kind: AssumptionKind,
}

/// What became of a recorded instruction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Fate {
    /// Its effects are represented by values or a terminator.
    Lowered,
    /// It has no register, memory or control effect (NOP, CET and BTI markers).
    NoEffect,
    /// It is represented only by an opaque effect and unknown results.
    Opaque,
    /// Its block is not reachable from the entry and was not lowered.
    Unreachable,
    /// It was lowered, and simplification left no value that cites it.
    Eliminated { reason: Elimination },
}

/// Why simplification left no value citing an instruction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Elimination {
    /// Nothing reads any value it computed.
    Dead,
    /// A value it computed equals a value another instruction computed,
    /// and was replaced by that value.
    Forwarded,
    /// Its block cannot run: a branch that leads to it tests a constant.
    NeverExecuted,
    /// Its values are read only by state the output does not print: what
    /// an exit observes (a restored preserved register, the stack pointer,
    /// the memory state), or what a call found in a register its
    /// convention does not pass when that is a leftover of other work.
    Unobserved,
    /// A control transfer the layout of the output makes implicit: a jump
    /// to the statement that follows, or the back edge of a loop.
    Structured,
    /// The output reached its size limit before the instruction's
    /// statement was printed.
    OutputLimit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Insn {
    pub address: u64,
    pub size: u32,
    pub status: LiftStatus,
    pub fate: Fate,
    /// Position in the source IR: block index and instruction index.
    pub ir_block: u32,
    pub ir_index: u32,
    /// Index into `Function::imports` for an observed import slot use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Var {
    pub variable: Variable,
    pub bits: u16,
    pub class: Class,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum X86Cc {
    O,
    No,
    B,
    Ae,
    E,
    Ne,
    Be,
    A,
    S,
    Ns,
    P,
    Np,
    L,
    Ge,
    Le,
    G,
}

impl X86Cc {
    /// The decoded condition-code names used by the IR.
    pub fn parse(code: &str) -> Option<Self> {
        Some(match code {
            "o" => Self::O,
            "no" => Self::No,
            "b" => Self::B,
            "ae" => Self::Ae,
            "e" => Self::E,
            "ne" => Self::Ne,
            "be" => Self::Be,
            "a" => Self::A,
            "s" => Self::S,
            "ns" => Self::Ns,
            "p" => Self::P,
            "np" => Self::Np,
            "l" => Self::L,
            "ge" => Self::Ge,
            "le" => Self::Le,
            "g" => Self::G,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::O => "o",
            Self::No => "no",
            Self::B => "b",
            Self::Ae => "ae",
            Self::E => "e",
            Self::Ne => "ne",
            Self::Be => "be",
            Self::A => "a",
            Self::S => "s",
            Self::Ns => "ns",
            Self::P => "p",
            Self::Np => "np",
            Self::L => "l",
            Self::Ge => "ge",
            Self::Le => "le",
            Self::G => "g",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum CondCode {
    X86(X86Cc),
    /// A64 ConditionHolds encoding, 0 through 13.
    Aarch64(u8),
    /// Arm ConditionPassed encoding, 0 through 13.
    Arm32(u8),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Flag {
    Carry,
    Parity,
    Adjust,
    Zero,
    Sign,
    Overflow,
    Negative,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Pred {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// A floating-point relation between the two operands of a compare. The
/// ordered forms are false and the unordered forms are true when either
/// operand is a NaN.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FloatPred {
    /// Equal.
    Oeq,
    /// Less than.
    Olt,
    /// Less than or equal.
    Ole,
    /// Greater than.
    Ogt,
    /// Greater than or equal.
    Oge,
    /// Neither operand is a NaN.
    Ord,
    /// Unordered, less than or greater than: not equal.
    Une,
    /// Unordered or less than: not greater than or equal.
    Ult,
    /// Unordered, less than or equal: not greater than.
    Ule,
    /// Unordered or greater than: not less than or equal.
    Ugt,
    /// Unordered, greater than or equal: not less than.
    Uge,
    /// Either operand is a NaN.
    Uno,
}

impl FloatPred {
    /// The relation that holds exactly where this one does not.
    pub fn negated(self) -> Self {
        match self {
            Self::Oeq => Self::Une,
            Self::Une => Self::Oeq,
            Self::Olt => Self::Uge,
            Self::Uge => Self::Olt,
            Self::Ole => Self::Ugt,
            Self::Ugt => Self::Ole,
            Self::Ogt => Self::Ule,
            Self::Ule => Self::Ogt,
            Self::Oge => Self::Ult,
            Self::Ult => Self::Oge,
            Self::Ord => Self::Uno,
            Self::Uno => Self::Ord,
        }
    }
}

/// Pure IR value operators retained as intrinsics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ValueOp {
    /// `Value::ByteSwap`: argument is the operand.
    ByteSwap { lane_bits: u16 },
    /// `Value::CountLeadingZeros`.
    CountLeadingZeros,
    /// `Value::MultiplyHigh` of two 64-bit operands.
    MultiplyHigh { signed: bool },
    /// A MIPS-I 32-bit quotient or remainder. A zero divisor and signed
    /// overflow leave the result undetermined.
    MipsDivide { signed: bool, remainder: bool },
    /// `Value::RepeatLane`.
    RepeatLane { lane_bits: u16 },
    /// `Value::PackedShiftLeft`.
    PackedShiftLeft { lane_bits: u16, amount: u8 },
    /// `Value::Arm32Add8Ge`: arguments are left and right.
    Arm32Add8Ge,
    /// `Value::Arm32Select8`: arguments are left, right and GE.
    Arm32Select8,
    /// `Value::PackedBinary`.
    PackedBinary { op: PackedBinaryOp, lane_bits: u16 },
    /// Exactly 128 bits. Arguments are the old state and any round key.
    Aarch64Aes { op: Aarch64AesOp },
    /// `Value::Aarch64Intrinsic`: arguments are the operands in order.
    Aarch64Intrinsic { op: Aarch64IntrinsicOp },
    /// `Value::ReadMemoryLanes`: arguments are the memory state and address.
    LoadLanes { lane_bits: u16 },
    /// An `Effect::Arm32Float` other than `TransferFlags` (IR schema 61):
    /// arguments are its operands in order, then FPSCR's controls
    /// (`arm_fpscr`). The value is the operation's result (`exceptions`
    /// false: the destination's bits, or for a comparison the FPSCR word
    /// with NZCV in bits 31:28 and zeros elsewhere), or the FPSCR
    /// cumulative exception bits it raises (`exceptions` true).
    Arm32Float {
        op: crate::ir::Arm32FloatOp,
        bits: u16,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fixed_bits: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fraction_bits: Option<u8>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        exceptions: bool,
    },
    /// Canonical, architecture-independent IEEE-754 scalar floating-point
    /// operation shared across x87, PowerPC, and future scalar FP lifters.
    /// Hardware-dependent estimates (`fres`/`frsqrte`) and ISA status words
    /// stay in their architecture-specific variants.
    Float { op: FloatOp, format: FloatFormat },
    /// An x87-specific FPU operation (80-bit `tword` or `x87_sw` status word).
    X87Float {
        op: crate::ir::X87FloatOp,
        rhs_kind: crate::ir::X87OperandKind,
    },
    /// A PowerPC-specific scalar floating-point operation (hardware estimates
    /// `fre`/`fres`/`frsqrte` or FPSCR moves).
    PowerFloat {
        op: crate::ir::PowerFloatOp,
        single: bool,
    },
}

/// Scalar IEEE-754 precision format for [`ValueOp::Float`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FloatFormat {
    /// 32-bit IEEE-754 single precision (`float`).
    F32,
    /// 64-bit IEEE-754 double precision (`double`).
    F64,
    /// PowerPC single-precision arithmetic in a 64-bit FPR: computes in IEEE-754
    /// double precision, rounds to `f32`, and widens back to `f64`.
    F32InF64,
}

/// Canonical architecture-independent IEEE-754 scalar floating-point operator.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FloatOp {
    Add,
    Sub,
    Mul,
    Div,
    Fma,
    Fms,
    Fnma,
    Fnms,
    Sqrt,
    Abs,
    Neg,
    /// `a >= 0.0 ? c : b` (NaN picks `b`).
    SelectGeZero,
    /// Widen 32-bit IEEE-754 `f32` bits to 64-bit IEEE-754 `f64`.
    WidenF32ToF64,
    /// Narrow 64-bit IEEE-754 `f64` to 32-bit IEEE-754 `f32` bits.
    NarrowF64ToF32,
    /// Round `f64` to `f32` precision and widen back to `f64` (`frsp`).
    RoundToF32,
    /// Round `f64` to nearest integral `f64` (ties to even).
    RoundIntNearest,
    FromSignedInt {
        src_bits: u16,
    },
    FromUnsignedInt {
        src_bits: u16,
    },
    ToSignedInt {
        dst_bits: u16,
        trunc: bool,
        /// Sign-extend 32-bit signed result to 64 bits (Cell PPU `fctiw[z]`).
        sign_extend_64: bool,
    },
    ToUnsignedInt {
        dst_bits: u16,
        trunc: bool,
    },
    Sin,
    Cos,
    Tan,
    Atan2,
    /// `a * 2^trunc(b)` (`fscale`).
    Scale,
    /// Truncated remainder `fmod(a, b)` (`fprem`).
    Rem,
    /// IEEE-754 round-to-nearest remainder `remainder(a, b)` (`fprem1`).
    RemNearest,
    /// `y * log2(x)` (`fyl2x`).
    Log2Mul,
    /// `y * log2(x + 1.0)` (`fyl2xp1`).
    Log2Plus1Mul,
    /// `2^x - 1.0` (`f2xm1`).
    Exp2Minus1,
    /// Canonical IEEE-754 scalar comparison consumed by [`Op::FloatCmp`].
    Compare,
}

/// An operation without a first-class `Op`. LDG retains its known input
/// and output registers even though the external allocation tag is unknown.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IntrinsicDef {
    /// One IR effect applied to the listed variables. The arguments are the
    /// values of `reads` before the instruction, in that order. Result `n`
    /// is the value of `writes[n]` afterwards. Every other variable is
    /// unchanged by this effect.
    Effect {
        effect: Box<Effect>,
        reads: Vec<VarId>,
        writes: Vec<VarId>,
        /// It does something besides computing its results, so it is kept
        /// even when no result is used.
        side_effect: bool,
    },
    Value {
        op: ValueOp,
    },
    /// An instruction that only orders the memory accesses around it. It
    /// reads and writes no variable; it is a value so that it keeps its place
    /// and is printed (`memory_order`).
    Fence {
        fence: super::memory_order::Fence,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    Direct { address: u64 },
    Indirect { value: ValueId },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArgLoc {
    Register(VarId),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Arg {
    pub loc: ArgLoc,
    pub value: ValueId,
    /// A definition inside the function reaches the call: the register does
    /// not still hold what it held at function entry untouched.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub written: bool,
    /// An XMM argument register that an instruction of the function read
    /// after writing it (`xmm_results::Sites::spare`): it holds an argument
    /// or a temporary of the computation that read it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spare: bool,
    /// The call goes through this register (`calls::called_through`): it
    /// holds the callee's address and shows no argument.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pointer: bool,
    /// The declaration of the callee may read the register
    /// (`calls::x64::declared_sites`).
    #[serde(default, skip_serializing_if = "Declared::is_no")]
    pub declared: Declared,
}

/// How [`Arg`] came to be listed, as to the declaration of the callee.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Declared {
    /// Not for a declaration.
    #[default]
    No,
    /// A declaration may read it; it is listed without one as well.
    Also,
    /// Listed for a declaration alone, or for the code of the callee, which
    /// reads the register beside its arguments: nothing else may take it for
    /// an argument.
    Only,
}

impl Declared {
    pub fn is_no(&self) -> bool {
        *self == Self::No
    }
}

/// A call as recorded: the target and the state the callee may read. Argument
/// and result recovery belong to a later stage and extend this record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CallSite {
    pub target: Target,
    /// Convention inferred from the image, absent when none was inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<CallConvention>,
    /// Candidate argument registers with their values before the call.
    pub args: Vec<Arg>,
    /// Memory state before the call.
    pub mem: MemId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_address: Option<u64>,
    /// The convention is an assumption about the callee.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumption: Option<AssumptionId>,
}

impl CallSite {
    pub(super) fn darwin_stack_check(&self, function: &Function) -> Option<u64> {
        match function.assumptions.get(self.assumption? as usize)?.kind {
            AssumptionKind::DarwinStackCheck { slot } => Some(slot),
            _ => None,
        }
    }

    fn map_operands(&mut self, mut apply: impl FnMut(&mut ValueId)) {
        if let Target::Indirect { value } = &mut self.target {
            apply(value);
        }
        self.args.iter_mut().for_each(|arg| apply(&mut arg.value));
        apply(&mut self.mem);
    }
}

/// The part of the integer return register that is the function's result.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct NarrowResult {
    /// 8 or 16.
    pub bits: u16,
    /// What stands above it at some return was in the register before, and
    /// only that says it is no part of the result: the text states it.
    pub assumed: bool,
    /// The function computes with what stands above the part and returns what
    /// comes of it: no more bits than these are the result, but it may have
    /// fewer. The text states that where a narrower part exists.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub computed: bool,
}

/// A result that a call left and nothing tells the register of
/// ([`Function::result_of_pointer`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PointerResult {
    pub from: ResultOf,
    /// Every call of the function that the image shows was followed.
    pub all: bool,
}

/// The call that left such a result.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResultOf {
    /// One of the function's own through a pointer.
    Pointer,
    /// One through a pointer, of a function it calls last.
    Passed,
    /// One of a function whose code was not followed to every return.
    Callee,
}

/// Why an exit observes a value.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetLoc {
    /// The scalar integer return register.
    Integer(VarId),
    /// The vector return register.
    Vector(VarId),
    /// The memory state.
    Memory(VarId),
    /// A register a caller may rely on being preserved, including the
    /// stack pointer.
    Preserved(VarId),
    /// Any other tracked state, observed because the continuation is
    /// outside the recovered function.
    Live(VarId),
    /// The second integer return register (RDX, X1) at a return of a
    /// function that leaves a value it wrote there (the pair-results
    /// layer, `pair_results`): the high half of a pair result.
    Second(VarId),
    /// A 68000-family register or condition code that reaches a return
    /// holding a value the function wrote, outside the shown result
    /// (`m68k_results`): it may be a result, and the text names it.
    Left(VarId),
}

impl RetLoc {
    pub fn var(self) -> VarId {
        match self {
            Self::Integer(var)
            | Self::Vector(var)
            | Self::Memory(var)
            | Self::Preserved(var)
            | Self::Live(var)
            | Self::Second(var)
            | Self::Left(var) => var,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Op {
    /// An integer constant of the value's width.
    Const(Const128),
    /// The variable's value at function entry.
    LiveIn(VarId),
    /// One input per predecessor of the block, in predecessor order.
    Phi {
        var: VarId,
        inputs: Box<[(BlockId, ValueId)]>,
    },
    /// The variable after `cause` changed it in a way the IR does not model.
    /// Where paths that each left the variable unknown meet, one unknown
    /// stands for all of them: `cause` is then the earliest of those
    /// instructions and the value's origin lists every one.
    ///
    /// A one-bit integer unknown of a flag variable is one flag that the
    /// rule of `cause` leaves undefined.
    Unknown {
        var: VarId,
        cause: InsnIx,
    },
    /// Both operands have the value's width, except that the right operand
    /// of a shift, rotate or bit-field operator may be wider.
    Bin(BinaryOp, ValueId, ValueId),
    Not(ValueId),
    Neg(ValueId),
    /// Extend a narrower operand to the value's width.
    Ext {
        signed: bool,
        v: ValueId,
    },
    /// Bits `lo .. lo + bits` of a wider operand.
    Extract {
        lo: u8,
        v: ValueId,
    },
    /// `into` with bits `lo .. lo + width(v)` replaced by `v`.
    Insert {
        lo: u8,
        into: ValueId,
        v: ValueId,
    },
    /// The flag tuple a flag rule produces for two operands of the value's
    /// width. `prev` is the incoming tuple of a rule that reads it.
    Flags {
        rule: FlagRule,
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
        prev: Option<ValueId>,
    },
    /// One flag of a tuple, as a 1-bit integer.
    FlagBit {
        which: Flag,
        flags: ValueId,
    },
    /// A condition code evaluated on a flag tuple, as a 1-bit integer.
    Cond {
        cc: CondCode,
        flags: ValueId,
    },
    /// A relational comparison of two operands of equal width, 1 bit.
    Cmp {
        pred: Pred,
        a: ValueId,
        b: ValueId,
    },
    /// A relation between the operands of a floating-point compare, 1 bit.
    /// `compare` is the compare instruction's intrinsic, which holds the
    /// operands.
    FloatCmp {
        pred: FloatPred,
        compare: ValueId,
    },
    /// `t` when the 1-bit `c` is one, otherwise `f`. Both are evaluated.
    Select {
        c: ValueId,
        t: ValueId,
        f: ValueId,
    },
    /// A little-endian load of the value's width.
    Load {
        mem: MemId,
        addr: ValueId,
    },
    /// A little-endian store of `v`. The value is the new memory state.
    Store {
        mem_in: MemId,
        addr: ValueId,
        v: ValueId,
    },
    /// A write to PSTATE.DIT, with its new value encoded in bit 24.
    Aarch64DitWrite {
        value: ValueId,
    },
    SlotAddr(SlotId),
    Call(Box<CallSite>),
    /// A result of a call, named by a later stage.
    CallResult {
        call: ValueId,
        loc: RetLoc,
    },
    Intrinsic {
        name: IntrinsicId,
        args: Box<[ValueId]>,
    },
    /// Result `index` of an intrinsic.
    Result {
        of: ValueId,
        index: u8,
    },
    /// An instruction whose effect is not modeled. The state it may change
    /// is unknown afterwards; `memory` says whether that includes memory.
    OpaqueEffect {
        reason: Symbol,
        memory: bool,
    },
}

impl Op {
    /// The integer constant `value`.
    pub const fn constant(value: u128) -> Self {
        Self::Const(Const128::new(value))
    }

    /// Visit every value this operation reads.
    pub fn for_each_operand(&self, mut visit: impl FnMut(ValueId)) {
        match self {
            Self::Const(_)
            | Self::LiveIn(_)
            | Self::Unknown { .. }
            | Self::SlotAddr(_)
            | Self::OpaqueEffect { .. } => {}
            Self::Phi { inputs, .. } => inputs.iter().for_each(|&(_, value)| visit(value)),
            Self::Bin(_, a, b) | Self::Cmp { a, b, .. } => {
                visit(*a);
                visit(*b);
            }
            Self::Not(v)
            | Self::Neg(v)
            | Self::Ext { v, .. }
            | Self::Extract { v, .. }
            | Self::Aarch64DitWrite { value: v }
            | Self::FlagBit { flags: v, .. }
            | Self::Cond { flags: v, .. }
            | Self::CallResult { call: v, .. }
            | Self::FloatCmp { compare: v, .. }
            | Self::Result { of: v, .. } => visit(*v),
            Self::Insert { into, v, .. } => {
                visit(*into);
                visit(*v);
            }
            Self::Flags { a, b, prev, .. } => {
                visit(*a);
                visit(*b);
                if let Some(prev) = prev {
                    visit(*prev);
                }
            }
            Self::Select { c, t, f } => {
                visit(*c);
                visit(*t);
                visit(*f);
            }
            Self::Load { mem, addr } => {
                visit(*mem);
                visit(*addr);
            }
            Self::Store { mem_in, addr, v } => {
                visit(*mem_in);
                visit(*addr);
                visit(*v);
            }
            Self::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    visit(value);
                }
                site.args.iter().for_each(|arg| visit(arg.value));
                visit(site.mem);
            }
            Self::Intrinsic { args, .. } => args.iter().for_each(|&value| visit(value)),
        }
    }

    /// Replace every value this operation reads.
    pub fn map_operands(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        let mut apply = |value: &mut ValueId| *value = map(*value);
        match self {
            Self::Const(_)
            | Self::LiveIn(_)
            | Self::Unknown { .. }
            | Self::SlotAddr(_)
            | Self::OpaqueEffect { .. } => {}
            Self::Phi { inputs, .. } => inputs.iter_mut().for_each(|(_, value)| apply(value)),
            Self::Bin(_, a, b) | Self::Cmp { a, b, .. } => {
                apply(a);
                apply(b);
            }
            Self::Not(v)
            | Self::Neg(v)
            | Self::Ext { v, .. }
            | Self::Extract { v, .. }
            | Self::Aarch64DitWrite { value: v }
            | Self::FlagBit { flags: v, .. }
            | Self::Cond { flags: v, .. }
            | Self::CallResult { call: v, .. }
            | Self::FloatCmp { compare: v, .. }
            | Self::Result { of: v, .. } => apply(v),
            Self::Insert { into, v, .. } => {
                apply(into);
                apply(v);
            }
            Self::Flags { a, b, prev, .. } => {
                apply(a);
                apply(b);
                if let Some(prev) = prev {
                    apply(prev);
                }
            }
            Self::Select { c, t, f } => {
                apply(c);
                apply(t);
                apply(f);
            }
            Self::Load { mem, addr } => {
                apply(mem);
                apply(addr);
            }
            Self::Store { mem_in, addr, v } => {
                apply(mem_in);
                apply(addr);
                apply(v);
            }
            Self::Call(site) => site.map_operands(apply),
            Self::Intrinsic { args, .. } => args.iter_mut().for_each(apply),
        }
    }

    /// Leaves have no position in a block.
    pub fn is_leaf(&self) -> bool {
        matches!(
            self,
            Self::Const(_) | Self::LiveIn(_) | Self::Unknown { .. } | Self::SlotAddr(_)
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Value {
    pub op: Op,
    /// Width of an integer; operand width of a flag tuple; zero otherwise.
    pub bits: u16,
    pub class: Class,
    pub origin: OriginId,
    pub basis: Basis,
    /// Number of operand and terminator references to this value.
    pub uses: u32,
    /// It is, or is computed from, an unknown value.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tainted: bool,
    /// The simplification rule that gave the value its present form. The
    /// value's origin then also lists the instructions of every value the
    /// rule consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<RuleId>,
}

/// What the text shows at a return that a floating-point result of a call
/// reaches, where nothing decides whether the function returns it
/// (`Function::float_result_left`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LeftFloat {
    /// Nothing: the function itself uses the value.
    Used,
    /// What R0 holds beside it, which the code reads as well.
    Integer,
    /// The value, which nothing uses. What R0 holds beside it the code reads
    /// as well.
    Shown,
}

/// What the integer result register holds at the returns of a function whose
/// code does not show that the value is for the caller
/// (`Function::integer_left`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LeftInteger {
    /// What the function called last left there.
    Call,
    /// A value that the code reads as well.
    Used,
    /// The one on some paths, the other on the rest.
    Either,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Terminator {
    Jump(BlockId),
    Branch {
        cond: ValueId,
        then_: BlockId,
        else_: BlockId,
    },
    Switch {
        sel: ValueId,
        cases: Vec<(u64, BlockId)>,
        default: Option<BlockId>,
        evidence: Evidence,
    },
    Return {
        /// State a caller may observe, with the value reaching the return.
        values: Vec<(RetLoc, ValueId)>,
        /// The return address operand of a register return.
        target: Option<ValueId>,
        stack_pop_bytes: u16,
    },
    /// A jump to another function, which returns to this function's caller.
    /// `values` lists the state that caller may observe, as at a return.
    TailCall {
        site: Box<CallSite>,
        values: Vec<(RetLoc, ValueId)>,
        /// The words of the caller's stack a 32-bit x86 tail call hands on,
        /// first argument first (`calls::i386::import_tail_calls`): the jump
        /// leaves the return address on top, so the callee reads them where
        /// the function itself would.
        #[serde(default, skip_serializing_if = "<[ValueId]>::is_empty")]
        words: Box<[ValueId]>,
    },
    /// An indirect branch. `targets` are destinations inferred from
    /// file-backed evidence; with none the continuation is outside the
    /// recovered function and `values` lists the state it may observe.
    IndirectJump {
        target: ValueId,
        targets: Vec<BlockId>,
        values: Vec<(RetLoc, ValueId)>,
    },
    /// Control leaves the recovered blocks, or continues in a way the
    /// instruction does not determine. `target` is a known destination
    /// address; `targets` are recorded successor blocks whose selection is
    /// not modeled.
    Unrecovered {
        target: Option<u64>,
        targets: Vec<BlockId>,
        values: Vec<(RetLoc, ValueId)>,
    },
    /// An instruction without architectural fallthrough, such as UD2.
    NoReturn,
}

impl Terminator {
    pub fn for_each_operand(&self, mut visit: impl FnMut(ValueId)) {
        match self {
            Self::Jump(_) | Self::NoReturn => {}
            Self::Branch { cond, .. } => visit(*cond),
            Self::Switch { sel, .. } => visit(*sel),
            Self::Return { values, target, .. } => {
                values.iter().for_each(|&(_, value)| visit(value));
                if let Some(target) = target {
                    visit(*target);
                }
            }
            Self::TailCall {
                site,
                values,
                words,
            } => {
                if let Target::Indirect { value } = site.target {
                    visit(value);
                }
                site.args.iter().for_each(|arg| visit(arg.value));
                words.iter().for_each(|&word| visit(word));
                visit(site.mem);
                values.iter().for_each(|&(_, value)| visit(value));
            }
            Self::IndirectJump { target, values, .. } => {
                visit(*target);
                values.iter().for_each(|&(_, value)| visit(value));
            }
            Self::Unrecovered { values, .. } => values.iter().for_each(|&(_, value)| visit(value)),
        }
    }
}

impl Terminator {
    /// The blocks control may continue in, in the terminator's own order.
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Self::Jump(target) => vec![*target],
            Self::Branch { then_, else_, .. } => vec![*then_, *else_],
            Self::Switch { cases, default, .. } => cases
                .iter()
                .map(|&(_, target)| target)
                .chain(*default)
                .collect(),
            Self::IndirectJump { targets, .. } | Self::Unrecovered { targets, .. } => {
                targets.clone()
            }
            Self::Return { .. } | Self::TailCall { .. } | Self::NoReturn => Vec::new(),
        }
    }

    /// Rename every block this terminator names.
    pub fn map_blocks(&mut self, mut map: impl FnMut(BlockId) -> BlockId) {
        match self {
            Self::Jump(target) => *target = map(*target),
            Self::Branch { then_, else_, .. } => {
                *then_ = map(*then_);
                *else_ = map(*else_);
            }
            Self::Switch { cases, default, .. } => {
                cases
                    .iter_mut()
                    .for_each(|(_, target)| *target = map(*target));
                if let Some(default) = default {
                    *default = map(*default);
                }
            }
            Self::IndirectJump { targets, .. } | Self::Unrecovered { targets, .. } => {
                targets.iter_mut().for_each(|target| *target = map(*target));
            }
            Self::Return { .. } | Self::TailCall { .. } | Self::NoReturn => {}
        }
    }

    /// Replace every value this terminator reads.
    pub fn map_operands(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        let mut apply = |value: &mut ValueId| *value = map(*value);
        match self {
            Self::Jump(_) | Self::NoReturn => {}
            Self::Branch { cond, .. } => apply(cond),
            Self::Switch { sel, .. } => apply(sel),
            Self::Return { values, target, .. } => {
                values.iter_mut().for_each(|(_, value)| apply(value));
                if let Some(target) = target {
                    apply(target);
                }
            }
            Self::TailCall {
                site,
                values,
                words,
            } => {
                site.map_operands(&mut apply);
                words.iter_mut().for_each(&mut apply);
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
            Self::IndirectJump { target, values, .. } => {
                apply(target);
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
            Self::Unrecovered { values, .. } => {
                values.iter_mut().for_each(|(_, value)| apply(value));
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BlockKind {
    /// Instructions of the source function.
    Code,
    /// An empty block before an entry block that is also a branch target,
    /// so that the entry of the graph has no predecessor.
    EntryStub,
    /// An empty block standing for a destination outside the recovered
    /// blocks, reached by one arm of a conditional branch.
    Leave,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Block {
    pub start: u64,
    pub kind: BlockKind,
    /// The block's instructions: a range of `Function::insns`.
    pub first_insn: InsnIx,
    pub insn_count: u32,
    pub phis: Vec<ValueId>,
    pub body: Vec<ValueId>,
    pub term: Terminator,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    /// Immediate dominator. The entry block is its own.
    pub idom: BlockId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_header: Option<BlockId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Function {
    pub entry: u64,
    pub source_schema_version: u32,
    pub status: Status,
    pub boundary_confidence: BoundaryConfidence,
    /// Instructions in the order of the blocks as built. Blocks are in
    /// reverse postorder and the entry is block zero.
    pub insns: Vec<Insn>,
    pub blocks: Vec<Block>,
    pub values: Vec<Value>,
    pub vars: Vec<Var>,
    pub intrinsics: Vec<IntrinsicDef>,
    pub symbols: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<PeImportTransfer>,
    pub origins: OriginTable,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<Assumption>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<Issue>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omitted_issues: usize,
    /// Jumps (by instruction address) by which this function, a part a
    /// compiler split off another function, continues in that function and
    /// its frame (graph evidence `analysis::FRAGMENT_EXIT_WARNING_PREFIX`).
    /// Each ends a block as an `Unrecovered` exit to its known target.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fragment_exits: Vec<u64>,
    /// Calls (by instruction address) after which the graph does not go on
    /// because the bytes there are another function's, while nothing proves
    /// that the callee does not return (graph evidence
    /// `analysis::FUNCTION_END_WARNING_PREFIX`). Each ends its block
    /// without a successor, and the text says what is not known there.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub function_ends: Vec<u64>,
    /// The instructions whose memory access orders the others, by index and
    /// in rising order (`memory_order`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memory_orders: Vec<(InsnIx, super::memory_order::MemoryOrder)>,
    /// The explicit-returns layer (`explicit_returns`, semantic profile bit
    /// 99): some return of the function shows the integer return register's
    /// value and another shows none, so the function is declared with a
    /// result and every return states what the register holds there.
    #[serde(default, skip_serializing_if = "is_false")]
    pub explicit_returns: bool,
    /// The entry value of a vector register was taken out of the unused part of
    /// a result (`condense_demand::drop_kept_entry_values`).
    #[serde(skip)]
    pub upper_part_dropped: bool,
    /// Ternary stack arguments materialized across a memory `Op::Phi` for
    /// 32-bit x86 calls (`(site_mem, stack_offset_bytes, phi_value)`).
    #[serde(skip)]
    pub i386_ternary_args: Vec<(ValueId, u32, ValueId)>,
    /// With `explicit_returns`: the integer return register is also one of
    /// the convention's argument registers (R0 under AAPCS32, X0 under
    /// AAPCS64), so its entry value is one a caller passed and a return
    /// that leaves the register alone hands that value back. Unset where
    /// the register is none (RAX): its entry value is nothing a caller
    /// set, and such a return stays `return;`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub explicit_entry_returns: bool,
    /// The shared-results layer (`shared_results`, semantic profile bit 60):
    /// no return showed a value, yet the function writes one for its caller
    /// that meets the incoming return register before the return. The
    /// function is declared with a result; `explicit_returns` is set too.
    #[serde(default, skip_serializing_if = "is_false")]
    pub shared_result: bool,
    /// The shared-results layer: one path leaves the return register as the
    /// function received it and every other leaves what a call left there,
    /// or a value the function also uses (`undecided_value`), so whether
    /// the function returns a result is not decided. The text says so and is
    /// otherwise the one without the layer.
    #[serde(default, skip_serializing_if = "is_false")]
    pub undecided_result: bool,
    /// With `undecided_result`: an instruction of the function wrote a value
    /// that reaches the return, and nothing shows that it is for the caller.
    #[serde(default, skip_serializing_if = "is_false")]
    pub undecided_value: bool,
    /// The shared-results layer: the function's own code did not decide
    /// whether it returns a result, and this use behind a direct call did.
    /// With `undecided_result` it did not: every return leaves the register
    /// as received, and the caller may know that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_read: Option<super::pair_results::ResultRead>,
    /// The shared-results layer: the function's own code did not decide
    /// whether it returns a result, and the prototype its symbol names did.
    #[serde(default, skip_serializing_if = "is_false")]
    pub result_declared: bool,
    /// The shared-results layer, for ARM32: the returns show a value, and no
    /// instruction writes one for them alone. The text says that it takes the
    /// value for the result. With `result_declared` the prototype the symbol
    /// names has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integer_left: Option<LeftInteger>,
    /// A jump of another function that enters this one, where a return
    /// leaves a value nothing here wrote or read in the floating-point
    /// return register and every direct call overwrites it
    /// (`xmm_results::excuse`, semantic profile bit 60): the callers of that
    /// other function may read it. The text says so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_result_jump: Option<u64>,
    /// The call in ARM32 code whose floating-point result is still in the
    /// result register at a return, with what the text shows there
    /// (`arm32_float_results`, semantic profile bit 60): whether the function
    /// returns it is not decided. The text says so, and it counts as an
    /// undecided result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_result_left: Option<(u64, LeftFloat)>,
    /// The result is the low byte or word of the integer return register
    /// (`narrow_results`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub narrow_result: Option<NarrowResult>,
    /// The returns show two more kinds of floating-point results (semantic
    /// profile bit 60): what another argument register held at entry, moved
    /// to D0 under the hard-float AAPCS32 (`emit::returned_at`), and an
    /// integer an AArch64 instruction converted (`calls::float_lane`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub late_float_results: bool,
    /// The AArch64 instructions that put a constant shown at a return in a
    /// vector register as one lane, with that lane (`fmov d0, #0.5`): the
    /// constant itself has the width of the register
    /// (`left_floats::name_constants`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub float_moves: Vec<(InsnIx, super::calls::FloatLane)>,
    /// The function ends in tail calls, or returns what a call it made last
    /// left, and that is a floating-point value of this width
    /// (`return_uses::float_results`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_tail: Option<super::calls::FloatLane>,
    /// The floating-point result is shown because of what this many calls
    /// read, and the function can have callers the image does not show
    /// (`return_uses::float_results`, semantic profile bit 60). The text says
    /// so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_result_calls: Option<u32>,
    /// The result shown is what a call through a pointer, or of a function
    /// that was not followed to its end, left on every path, and nothing says
    /// that it is not a floating-point value, which the text would not show
    /// (`return_uses::float_results`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_of_pointer: Option<PointerResult>,

    /// The first of the two registers of a pair result holds the high half:
    /// big-endian code returns a 64-bit integer that way (`pair_results`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pair_high_first: bool,
    /// The instruction that cleared the floating-point return register, where
    /// the register then only cleared memory and is taken for a leftover at
    /// the returns (`float_returns`, semantic profile bit 60). The text says
    /// so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_leftover: Option<u64>,
    /// At a return that shows the floating-point return register the integer
    /// one holds a value the function has read, which can be a second result
    /// (`float_returns`, semantic profile bit 60). The text says so.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub integer_beside: bool,
    /// The width the code writes the floating-point return register in, at
    /// every return whose result is in that register alone
    /// (`float_returns`, semantic profile bit 60): the width of a constant
    /// result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_width: Option<super::calls::FloatLane>,
    /// Every return of a hard-float ARM32 function has its result in D0, of
    /// this width, also where that is what the function received there
    /// (`arm32_float_results::settle_others`, semantic profile bit 60).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_in_d0: Option<super::calls::FloatLane>,
    /// The blocks that end in a tail call whose callee returns one
    /// floating-point value, with its width (`float_returns`, semantic
    /// profile bit 60): that value is this function's result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub float_tails: Vec<(BlockId, super::calls::FloatLane)>,
    /// The calls whose floating-point result a return hands on in the width
    /// the callee returns it in (`float_returns`, semantic profile bit 60):
    /// that return may show the call itself.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub float_handed: Vec<ValueId>,
    /// What a floating-point register holds at joins that lead into each
    /// other is asked of all of them at once (`float_lanes`, semantic profile
    /// bit 60).
    #[serde(default, skip_serializing_if = "is_false")]
    pub joined_lanes: bool,
    /// What the function copied into the register of its result is its result
    /// also where nobody knows what the copied register held
    /// (`summary::returned_value`, semantic profile bit 88).
    #[serde(default, skip_serializing_if = "is_false")]
    pub copied_unknowns: bool,
    /// This is a function of a DOS program: a register holds 16 bits, and a
    /// division without a result raises interrupt 0 and does not go on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dos_program: bool,
    /// The integer return register, where a return also shows its value if some
    /// path reaches it with the register as the function received it
    /// (`one_path_results`, semantic profile bit 88). It says nothing of the
    /// other result registers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub one_path_result: Option<VarId>,
    /// The call instructions of callees declared without a result whose
    /// leftover in the integer return register was made an unknown
    /// (`readable_declarations::forget_void_results`,
    /// `calls::forget_void_results`). Nothing set a result there: the
    /// explicit-returns layer leaves a return that such an unknown reaches
    /// as `return;`. Kept while the text is printed, never stored.
    #[serde(skip)]
    pub void_leftovers: Vec<InsnIx>,
    /// The platform maps devices into the address space, so a load or store
    /// may be an event: it is not left out, moved or repeated unless its
    /// address proves otherwise (`device_memory`). Set while a Game Boy
    /// Advance function is decompiled, never stored.
    #[serde(skip)]
    pub device_memory: bool,
    /// The code is entered inside the frame of the function it belongs to: a
    /// landing pad or an exception continuation (semantic profile bit 88). A
    /// store of a register there is one of that function and no save, unless a
    /// `push` makes it. Set while the routine is decompiled, never stored.
    #[serde(skip)]
    pub inside_frame: bool,
    /// The calls of `void_leftovers` that `void_callees::forget` listed, and
    /// the jumps to functions that return nothing. Kept as those.
    #[serde(skip)]
    pub(crate) leftovers: Option<Box<super::void_callees::Leftovers>>,
    /// The pushes that only make room on the stack, and what the pops that
    /// drop their slots left in registers (`made_room`, semantic profile
    /// bit 60): no argument, no result and no parameter. Kept while the
    /// text is printed, never stored.
    #[serde(skip)]
    pub made_room: Vec<super::made_room::MadeRoom>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl Function {
    pub fn value(&self, id: ValueId) -> &Value {
        &self.values[id as usize]
    }

    /// The address and byte count of the memory the value itself reads: a
    /// load, or with `lanes` a vector lane load (`ValueOp::LoadLanes`), the
    /// one value intrinsic that reads memory. Without `lanes` the lane load
    /// is taken for a pure value, as every profile before the lane-loads
    /// layer takes it.
    pub fn memory_read(&self, id: ValueId, lanes: bool) -> Option<(ValueId, i64)> {
        let value = self.value(id);
        let bytes = i64::from(value.bits.div_ceil(8));
        match &value.op {
            Op::Load { addr, .. } => Some((*addr, bytes)),
            Op::Intrinsic { name, args } if lanes => match self.intrinsics.get(*name as usize) {
                Some(IntrinsicDef::Value {
                    op: ValueOp::LoadLanes { .. },
                }) => args.get(1).map(|&addr| (addr, bytes)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The integer `id` stands for when its operands are constants: a
    /// constant, an operation on two of them (the address `g_10000 + 0x30`
    /// is one), or a load from such an address of bytes that `stored`
    /// gives (the little-endian integer of this many bytes at an address
    /// the file maps: a literal-pool word, an address in a table).
    fn constant_with(
        &self,
        id: ValueId,
        stored: &dyn Fn(u64, u16) -> Option<u128>,
        depth: u32,
    ) -> Option<u128> {
        let value = self.value(id);
        let mask = super::eval::mask(value.bits);
        let depth = depth.checked_sub(1)?;
        match &value.op {
            Op::Const(constant) => Some(u128::from(*constant) & mask),
            Op::Bin(op, left, right) => {
                let left = self.constant_with(*left, stored, depth)?;
                let right = self.constant_with(*right, stored, depth)?;
                Some(super::eval::binary(*op, left, right, value.bits) & mask)
            }
            Op::Ext { signed: false, v } => self.constant_with(*v, stored, depth),
            Op::Load { addr, .. } if value.bits % 8 == 0 && value.bits <= 64 => {
                let address = u64::try_from(self.constant_with(*addr, stored, depth)?).ok()?;
                stored(address, value.bits / 8)
            }
            _ => None,
        }
    }

    /// The memory the function reads at an address its own values make a
    /// constant, whatever instructions formed it: (address, bytes), in
    /// value order. `stored` is as for a loaded address
    /// ([`Self::constant_with`]). A read that no statement uses is listed
    /// too.
    pub(crate) fn constant_reads(
        &self,
        stored: &dyn Fn(u64, u16) -> Option<u128>,
    ) -> Vec<(u64, u64)> {
        (0..self.values.len())
            .filter_map(|id| {
                let (address, bytes) = self.memory_read(ValueId::try_from(id).ok()?, true)?;
                let address = u64::try_from(self.constant_with(address, stored, 16)?).ok()?;
                Some((address, u64::try_from(bytes).ok()?))
            })
            .collect()
    }

    /// Drop the instructions, blocks, values and tables. The entry, the
    /// schema, the status and the boundary confidence stay; what is left
    /// describes no code and is good only for those.
    pub(crate) fn release_body(&mut self) {
        self.insns = Vec::new();
        self.blocks = Vec::new();
        self.values = Vec::new();
        self.vars = Vec::new();
        self.intrinsics = Vec::new();
        self.symbols = Vec::new();
        self.imports = Vec::new();
        self.origins = OriginTable::default();
        self.assumptions = Vec::new();
        self.issues = Vec::new();
        self.fragment_exits = Vec::new();
        self.function_ends = Vec::new();
    }

    pub fn var_name(&self, var: VarId) -> String {
        self.var_name_ref(var).into_owned()
    }

    /// [`Self::var_name`], borrowed where the name is stored or constant.
    pub fn var_name_ref(&self, var: VarId) -> std::borrow::Cow<'_, str> {
        use std::borrow::Cow;
        match self.vars.get(usize::from(var)).map(|var| &var.variable) {
            Some(Variable::Register { root }) => Cow::Borrowed(crate::ir::shown_root(root)),
            Some(Variable::SegmentBase { segment }) => Cow::Owned(format!("{segment}_base")),
            Some(Variable::Flags) => Cow::Borrowed("flags"),
            Some(Variable::Nzcv) => Cow::Borrowed("nzcv"),
            Some(Variable::Memory) => Cow::Borrowed("memory"),
            Some(Variable::DirectionFlag) => Cow::Borrowed("df"),
            None => Cow::Owned(format!("var{var}")),
        }
    }

    /// Whether [`Self::var_name`] of `var` is `name`, without building the
    /// name of a register.
    pub fn var_is(&self, var: VarId, name: &str) -> bool {
        match self.vars.get(usize::from(var)).map(|var| &var.variable) {
            Some(Variable::Register { root }) => root == name,
            _ => self.var_name(var) == name,
        }
    }

    pub fn has_issue(&self, kind: IssueKind) -> bool {
        self.issues.iter().any(|issue| issue.kind == kind)
    }

    pub fn phi_count(&self) -> usize {
        self.blocks.iter().map(|block| block.phis.len()).sum()
    }

    pub fn unknown_count(&self) -> usize {
        self.values
            .iter()
            .filter(|value| matches!(value.op, Op::Unknown { .. }))
            .count()
    }

    /// Values a later pass must keep even when nothing reads them, with
    /// [`Self::mark_device_roots`].
    pub fn is_root(&self, id: ValueId) -> bool {
        match &self.value(id).op {
            Op::Store { .. }
            | Op::Aarch64DitWrite { .. }
            | Op::Call(_)
            | Op::OpaqueEffect { .. } => true,
            Op::Intrinsic { name, .. } => match self.intrinsics.get(*name as usize) {
                // An effect that writes memory is kept like a store: until
                // memory is partitioned nothing proves the write unread.
                Some(IntrinsicDef::Effect {
                    side_effect,
                    writes,
                    ..
                }) => {
                    *side_effect
                        || writes.iter().any(|&var| {
                            self.vars
                                .get(usize::from(var))
                                .is_some_and(|var| var.class == Class::Mem)
                        })
                }
                Some(IntrinsicDef::Fence { .. }) => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// How the load or store `id` orders the memory accesses around it, by an
    /// instruction it stands for. A rewritten value also stands for the
    /// instructions its rule consumed and may then count as one that orders:
    /// that only keeps more in place.
    #[inline]
    pub fn memory_order(&self, id: ValueId) -> Option<super::memory_order::MemoryOrder> {
        if self.memory_orders.is_empty() {
            return None;
        }
        let value = self.values.get(id as usize)?;
        match value.op {
            Op::Load { .. } | Op::Store { .. } => self.recorded_order(value.origin),
            _ => None,
        }
    }

    /// Few functions have such an instruction.
    #[cold]
    fn recorded_order(&self, origin: OriginId) -> Option<super::memory_order::MemoryOrder> {
        self.origins.members(origin).iter().find_map(|insn| {
            let at = self
                .memory_orders
                .binary_search_by_key(insn, |&(ordered, _)| ordered)
                .ok()?;
            Some(self.memory_orders[at].1)
        })
    }

    /// The fence `id` is, if it is one.
    #[inline]
    pub fn fence(&self, id: ValueId) -> Option<super::memory_order::Fence> {
        match self.values.get(id as usize)?.op {
            Op::Intrinsic { name, .. } => self.fence_named(name),
            _ => None,
        }
    }

    #[cold]
    fn fence_named(&self, name: IntrinsicId) -> Option<super::memory_order::Fence> {
        match self.intrinsics.get(name as usize) {
            Some(IntrinsicDef::Fence { fence }) => Some(*fence),
            _ => None,
        }
    }

    /// Recompute every value's use count and taint from the operations and
    /// terminators as they are now.
    pub fn recount(&mut self) {
        let _ = self.recount_charging(|_| Ok(()));
    }

    /// The construction pass charges for the same operand count and each
    /// tainted value visited. Leave the function unchanged on exhaustion.
    pub(super) fn recount_charging(
        &mut self,
        mut charge: impl FnMut(u64) -> Result<(), super::limits::LimitHit>,
    ) -> Result<(), super::limits::LimitHit> {
        let count = self.values.len();
        let mut uses = vec![0u32; count];
        let mut edges = 0;
        let mut pending = Vec::new();
        for (index, value) in self.values.iter().enumerate() {
            value.op.for_each_operand(|operand| {
                uses[operand as usize] += 1;
                edges += 1;
            });
            if matches!(value.op, Op::Unknown { .. }) {
                pending.push(index as ValueId);
            }
        }
        // As in SSA construction, charge only for value operands here.
        charge(edges + count as u64)?;
        // Terminators are counted as uses but do not propagate taint. Keep
        // the value-only counts available long enough to build their offsets.
        let mut offsets = Vec::new();
        if !pending.is_empty() {
            offsets.reserve_exact(count + 1);
            offsets.push(0u32);
            let mut offset = 0;
            for &reads in &uses {
                offset += reads;
                offsets.push(offset);
            }
        }
        for block in &self.blocks {
            block
                .term
                .for_each_operand(|operand| uses[operand as usize] += 1);
        }
        if pending.is_empty() {
            for (value, uses) in self.values.iter_mut().zip(uses) {
                value.uses = uses;
                value.tainted = false;
            }
            return Ok(());
        }

        let edge_count = offsets[count];
        let mut users = vec![0u32; edge_count as usize];
        // Fill backwards from the end of each range. Lists retain the
        // forward value order, without a separate cursor array.
        for (index, value) in self.values.iter().enumerate().rev() {
            value.op.for_each_operand(|operand| {
                let end = &mut offsets[operand as usize + 1];
                *end -= 1;
                users[*end as usize] = index as ValueId;
            });
        }
        offsets.copy_within(1.., 0);
        offsets[count] = edge_count;
        let mut tainted = vec![false; count];
        for &id in &pending {
            tainted[id as usize] = true;
        }
        while let Some(value) = pending.pop() {
            let range = offsets[value as usize] as usize..offsets[value as usize + 1] as usize;
            charge(range.len() as u64 + 1)?;
            for &user in &users[range] {
                if !std::mem::replace(&mut tainted[user as usize], true) {
                    pending.push(user);
                }
            }
        }
        for (value, (uses, tainted)) in self.values.iter_mut().zip(uses.into_iter().zip(tainted)) {
            value.uses = uses;
            value.tainted = tainted;
        }
        Ok(())
    }

    /// Check the structural invariants every pass must preserve. Used by
    /// tests and debug assertions; a violation is a bug in a pass.
    pub fn validate(&self) -> Result<(), String> {
        let block_count = self.blocks.len() as u32;
        let value_count = self.values.len() as u32;
        let mut placed = vec![false; self.values.len()];
        if self.blocks.is_empty() {
            return Err("function has no blocks".to_owned());
        }
        for (index, block) in self.blocks.iter().enumerate() {
            let id = index as BlockId;
            if block.idom >= block_count {
                return Err(format!("block {id} has an invalid dominator"));
            }
            let mut successors = Vec::new();
            match &block.term {
                Terminator::Jump(target) => successors.push(*target),
                Terminator::Branch { then_, else_, .. } => successors.extend([*then_, *else_]),
                Terminator::Switch { cases, default, .. } => {
                    successors.extend(cases.iter().map(|&(_, target)| target));
                    successors.extend(default);
                }
                Terminator::IndirectJump { targets, .. }
                | Terminator::Unrecovered { targets, .. } => successors.extend(targets),
                Terminator::Return { .. } | Terminator::TailCall { .. } | Terminator::NoReturn => {}
            }
            successors.sort_unstable();
            successors.dedup();
            let mut recorded = block.succs.clone();
            recorded.sort_unstable();
            if recorded != successors {
                return Err(format!(
                    "block {id} successors disagree with its terminator"
                ));
            }
            for &successor in &block.succs {
                if successor >= block_count || !self.blocks[successor as usize].preds.contains(&id)
                {
                    return Err(format!(
                        "edge {id} -> {successor} lacks a predecessor entry"
                    ));
                }
            }
            for &predecessor in &block.preds {
                if predecessor >= block_count
                    || !self.blocks[predecessor as usize].succs.contains(&id)
                {
                    return Err(format!(
                        "edge {predecessor} -> {id} lacks a successor entry"
                    ));
                }
            }
            for &phi in &block.phis {
                let Some(Op::Phi { inputs, .. }) = self.values.get(phi as usize).map(|v| &v.op)
                else {
                    return Err(format!("block {id} lists a non-phi value {phi} as a phi"));
                };
                let sources: Vec<_> = inputs.iter().map(|&(block, _)| block).collect();
                if sources != block.preds {
                    return Err(format!(
                        "phi {phi} inputs do not match block {id} predecessors"
                    ));
                }
            }
            for &value in block.phis.iter().chain(&block.body) {
                if value >= value_count {
                    return Err(format!("block {id} lists an invalid value {value}"));
                }
                if std::mem::replace(&mut placed[value as usize], true) {
                    return Err(format!("value {value} is placed twice"));
                }
            }
            for &value in &block.body {
                let op = &self.values[value as usize].op;
                if op.is_leaf() || matches!(op, Op::Phi { .. }) {
                    return Err(format!("block {id} body lists leaf or phi value {value}"));
                }
            }
            let mut error = None;
            block.term.for_each_operand(|operand| {
                if operand >= value_count {
                    error = Some(format!(
                        "block {id} terminator reads invalid value {operand}"
                    ));
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
        }
        for (index, value) in self.values.iter().enumerate() {
            let mut error = None;
            value.op.for_each_operand(|operand| {
                if operand >= value_count {
                    error = Some(format!("value {index} reads invalid value {operand}"));
                } else {
                    let read = &self.values[operand as usize].op;
                    if !read.is_leaf() && !placed[operand as usize] {
                        error = Some(format!("value {index} reads unplaced value {operand}"));
                    }
                }
            });
            if let Some(error) = error {
                return Err(error);
            }
            if !value.op.is_leaf() && !placed[index] {
                return Err(format!("value {index} has no position"));
            }
            if value.op.is_leaf() && placed[index] {
                return Err(format!("leaf value {index} has a position"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod layout_tests {
    use super::{Const128, Op, Value};

    /// The value arena is the largest table of a function. Its entries stay
    /// 48 bytes as long as no operation needs more than 24 bytes or an
    /// alignment above 8.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn a_value_keeps_its_size() {
        assert_eq!(std::mem::size_of::<Const128>(), 16);
        assert_eq!(std::mem::align_of::<Const128>(), 8);
        assert!(std::mem::size_of::<Op>() <= 24);
        assert!(std::mem::size_of::<Value>() <= 48);
    }

    #[test]
    fn a_constant_reads_prints_and_is_stored_as_its_number() {
        for number in [
            0u128,
            1,
            0x1234_5678_9abc_def0,
            u128::from(u64::MAX),
            u128::from(u64::MAX) + 1,
            1 << 127,
            u128::MAX,
        ] {
            let constant = Const128::new(number);
            assert_eq!(constant.get(), number);
            assert_eq!(u128::from(constant), number);
            assert_eq!(Const128::from(number), constant);
            assert!(constant == number);
            assert_eq!(constant & 0xff, number & 0xff);
            assert_eq!(format!("{constant:?}"), format!("{number:?}"));
            assert_eq!(format!("{constant:x}"), format!("{number:x}"));
            assert_eq!(format!("{constant:#x}"), format!("{number:#x}"));
            assert_eq!(
                format!("{:?}", Op::constant(number)),
                format!("Const({number})")
            );
            let stored = serde_json::to_string(&constant).unwrap();
            assert_eq!(stored, serde_json::to_string(&number).unwrap());
            assert_eq!(serde_json::from_str::<Const128>(&stored).unwrap(), constant);
        }
        assert_eq!(Const128::ZERO.get(), 0);
    }
}

#[cfg(test)]
mod recount_tests {
    use crate::decompile::limits::{Budget, Stage};
    use crate::decompile::rules::tests::Sketch;

    use super::*;

    #[test]
    fn counts_duplicate_reads_and_charges_taint_without_partial_updates() {
        for unknown in [false, true] {
            let mut program = Sketch::new();
            let input = if unknown {
                program.unknown(64)
            } else {
                program.int(64)
            };
            let sum = program.bin(BinaryOp::Add, input, input, 64);
            let negated = program.op(Op::Neg(sum), 64);
            program.returns(0, &[sum, negated, input, input]);
            let mut input = program.finish();
            assert_eq!(input.values.len(), 3);
            for value in &mut input.values {
                value.uses = u32::MAX;
                value.tainted = !unknown;
            }

            // Six steps for three values and three value operands. The
            // three tainted lists have lengths two, one, and zero.
            let cost = if unknown { 12 } else { 6 };
            for steps in 0..=cost + 1 {
                let mut actual = input.clone();
                let mut budget = Budget::new(steps);
                budget.enter(Stage::Taint);
                let result = actual.recount_charging(|steps| budget.spend(steps));
                if steps < cost {
                    assert_eq!(result.unwrap_err().stage, Stage::Taint);
                    assert_eq!(actual.values, input.values);
                    assert_eq!(budget.remaining(), 0);
                } else {
                    result.unwrap();
                    assert_eq!(budget.remaining(), steps - cost);
                    assert_eq!(
                        actual
                            .values
                            .iter()
                            .map(|value| (value.uses, value.tainted))
                            .collect::<Vec<_>>(),
                        [(4, unknown), (2, unknown), (1, unknown)]
                    );
                    let persisted = serde_json::to_vec(&actual).unwrap();
                    let mut uncharged = input.clone();
                    uncharged.recount();
                    assert_eq!(serde_json::to_vec(&uncharged).unwrap(), persisted);
                }
            }
        }
    }
}
