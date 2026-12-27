//! The returns of a function whose result is in the floating-point return
//! register, read from the code alone (semantic profile bit 60).
//!
//! `emit::returned_at` compares what the two return registers hold. An
//! integer register that holds a constant, or a value nothing visible reads,
//! won there, although a compiler leaves such things behind: the bits of a
//! floating-point constant on their way to a vector register
//! (`mov x0, #0x3cb0000000000000; fmov d6, x0`), or the address of the stack
//! guard an epilogue compares with. The text then returned the constant or
//! the address.
//!
//! A compiler writes no register for nothing. Where the last write of the
//! floating-point return register is read by nothing before the return, that
//! write made the result. In ten AArch64 and x86-64 files built by GCC the
//! declaration agreed for all but 4 of 2,150 such functions, whatever the
//! integer return register held. One case is left to the older rule: an
//! instruction that makes a value in the integer register for the return
//! alone. System V AMD64 returns `struct { long; double; }` in both, and so
//! do Rust's scalar pairs. The function may have read the integer as well:
//! `s->n = n + 1` beside a returned `n` is `lea rcx, [rax + 1]`, where a
//! compiler that has no more use for `n` counts in place. Such a value is
//! kept for the caller, and the function is partial, as the text shows one
//! register. Of 1,162 functions of bzip2, zlib, Lua and GSL that return a
//! floating-point number none leaves RAX like that. Every other value the
//! function has read since, as an address or in a comparison, is mostly one it
//! has no more use for. The function stays as it is, and the text says that an
//! integer beside the number would not be shown
//! ([`super::hir::Function::integer_beside`]).
//!
//! In a loop such a write can be made for the next round. `b *= 0.5` at the end
//! of the round leaves a product in the register that nothing read on the way
//! out, in a function that returns nothing (`zuf_set` of GSL). Where another
//! path uses every value that reaches a return, for more than the next one in
//! the same register, the function is partial.
//!
//! What a call left in the register is the result too where the callee is
//! known to return one floating-point value: by its declaration, or by its
//! code (`CalleeSource::vector_argument_reads`). `return g(x);` moves
//! nothing, and without that the text gave such a function the integer type
//! of the register the callee left alone.
//!
//! The second floating-point register tells a complex number from a scalar
//! in the same way: written and not read again, it holds the imaginary part.
//! The text shows one register, so such a function is partial.
//!
//! System V AMD64 packs two `float`s, a complex number or a structure, into
//! the low half of the first register. The last write is then a move of 64
//! bits, from memory or from a general register. In a function that computes
//! with single precision alone this is no `double`, and the function is
//! partial. A function that only loads and returns such a pair has the code
//! of one that returns a `double`, and is shown as that. Where the function
//! puts the two together in vector registers (`unpcklps`), the text shows
//! both halves and says the same.
//!
//! The other way round, a function can be known to return nothing there. What
//! a call left in the register is no result where the declaration of the
//! callee has no floating-point result, and every path of a function returns
//! the same type. `movi v0.2d, #0` that clears a buffer is then no result on
//! the path that makes no call. Rust's `Option<f64>` leaves the register
//! alone on one path too, but makes the tag of the other register there, and
//! an instruction that writes a floating-point value nothing reads speaks
//! against it as well: both keep the report.
//!
//! Without such a call the code does not decide it: `memset(p, 0, 16);` and
//! `memset(p, 0, 16); return 0.0;` can have the same instructions. A register
//! that was cleared and then only stored whole is taken for what cleared
//! memory, and the text says so ([`super::hir::Function::float_leftover`]).

use std::collections::{BTreeMap, BTreeSet};

use super::abi::ParamKind;
use super::arm_vectors::FloatResult;
use super::calls::{Callee, CalleeSource, FloatLane};
use super::hir::{
    Class, FloatRegister, Function, Issue, IssueKind, MAX_ISSUES, Op, RetLoc, Terminator, Value,
    ValueId,
};
use super::id_hash::InputMap;
use super::xmm_results::{FloatConvention, read_root};
use crate::ir::{
    CallConvention, ControlTarget, Effect, FunctionIr, InstructionIr, Location, Value as IrValue,
};
use crate::ssa::{Read, Variable, effect_variables, simple_effect_variables};

/// Passes over the blocks before the answer is given up.
const MAX_PASSES: usize = 64;

/// What a register may hold at a place, one bit for each way some path
/// leaves it.
type Held = u16;
/// As the function received it.
const ENTRY: Held = 1;
/// Written by an instruction, and read by nothing since.
const MADE: Held = 1 << 1;
/// Written together with the condition flags, neither read since.
const WITH_FLAGS: Held = 1 << 2;
/// Moved into a vector register since it was written.
const MOVED: Held = 1 << 3;
/// Read in another way since it was written, or a by-product.
const USED: Held = 1 << 4;
/// Left by a call.
const CALLED: Held = 1 << 5;
/// Not known.
const OPEN: Held = 1 << 6;
/// 64 bits moved from memory or a general register.
const COPIED: Held = 1 << 7;
/// Left by a call whose callee is declared without a floating-point result.
const NO_FLOAT: Held = 1 << 8;
/// Set to zero as a whole, and read by nothing since.
const ZERO: Held = 1 << 9;
/// Set to zero, and only stored whole since.
const CLEARED: Held = 1 << 10;
/// Read last only to make another value beside it
/// ([`super::arm_vectors::keeps_value`]).
const KEPT: Held = 1 << 11;
/// Written, and read by nothing since.
const UNREAD: Held = MADE | ZERO;

/// The registers of a convention this looks at.
#[derive(Clone, Copy)]
struct Registers {
    integer: &'static str,
    floats: &'static [&'static str],
    stack: &'static str,
    calls: CallConvention,
}

fn registers(convention: FloatConvention) -> Option<Registers> {
    // Go returns results of both classes at once, and the hard-float
    // AAPCS32 has rules of its own (`calls::arm32_vfp_returns`).
    let (integer, stack, calls) = match convention {
        FloatConvention::MicrosoftX64 => ("rax", "rsp", CallConvention::MicrosoftX64),
        FloatConvention::SysVAmd64 => ("rax", "rsp", CallConvention::SysvAmd64),
        FloatConvention::Aapcs64 => ("x0", "sp", CallConvention::Aapcs64),
        FloatConvention::Ppc64 => ("ppc_r3", "ppc_r1", CallConvention::CellPpuIlp32),
        FloatConvention::GoInternalAmd64
        | FloatConvention::GoInternalArm64
        | FloatConvention::Aapcs32Vfp => return None,
    };
    Some(Registers {
        integer,
        floats: convention.argument_registers(),
        stack,
        calls,
    })
}

/// The integer return register and the first two floating-point registers
/// at one place.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct State {
    integer: Held,
    first: Held,
    second: Held,
}

impl State {
    const fn all(held: Held) -> Self {
        Self {
            integer: held,
            first: held,
            second: held,
        }
    }

    fn join(self, other: Self) -> Self {
        Self {
            integer: self.integer | other.integer,
            first: self.first | other.first,
            second: self.second | other.second,
        }
    }
}

/// What one instruction does to the registers of [`State`].
#[derive(Clone, Copy, Default)]
struct Step {
    /// Nothing is known of it.
    open: bool,
    call: bool,
    /// A call that leaves a floating-point result in the first register.
    float_call: bool,
    /// Such a call that leaves a second one in the next register.
    pair_call: bool,
    /// A call whose callee is declared to leave none there.
    other_call: bool,
    reads_integer: bool,
    /// That is all it does, for a value beside the one it reads.
    keeps_integer: bool,
    reads_first: bool,
    reads_second: bool,
    reads_flags: bool,
    writes_integer: bool,
    writes_first: bool,
    writes_second: bool,
    writes_flags: bool,
    /// It writes a vector register and nothing else.
    to_vector: bool,
    /// It moves 64 bits into the first register from elsewhere.
    copies_first: bool,
    /// It sets the first register to zero as a whole.
    zeroes_first: bool,
    /// It reads the first register only to store all of it.
    stores_first: bool,
    /// It writes the stack pointer (`pop`).
    pops: bool,
    /// It writes one vector register past the second, without reading
    /// anything.
    clears_spare: bool,
    /// It writes one register or its flags, without reading anything.
    clears: bool,
}

fn step(
    instruction: &InstructionIr,
    schema_version: u32,
    convention: FloatConvention,
    registers: Registers,
) -> Step {
    let mut step = Step::default();
    let mut others = false;
    let mut vectors = 0usize;
    let mut general = 0usize;
    let mut reads = false;
    let mut spare = false;
    let zero = (!matches!(
        convention,
        FloatConvention::Aapcs64 | FloatConvention::Ppc64
    ))
    .then(|| super::xmm_results::zero_idiom(instruction))
    .flatten();
    step.keeps_integer = convention == FloatConvention::SysVAmd64
        && super::arm_vectors::keeps_value(instruction, registers.integer);
    step.zeroes_first = zero == Some(0)
        || convention == FloatConvention::Aapcs64 && zeroes_vector(instruction) == Some(0);
    let mut computes_first = false;
    for effect in &instruction.effects {
        match effect {
            Effect::Call { .. } | Effect::AbiCall { .. } => {
                return Step {
                    call: true,
                    ..Step::default()
                };
            }
            Effect::Opaque { .. } => {
                return Step {
                    open: true,
                    ..Step::default()
                };
            }
            // It names what it writes, not what it reads.
            Effect::BoundedOpaque {
                registers: written, ..
            } => {
                others = true;
                reads = true;
                step.reads_integer = true;
                step.reads_first = true;
                step.reads_second = true;
                step.reads_flags = true;
                for root in written {
                    step.writes_integer |= **root == *registers.integer;
                    step.writes_first |= **root == *registers.floats[0];
                    step.writes_second |= **root == *registers.floats[1];
                }
                continue;
            }
            _ => {}
        }
        step.copies_first |= copies(effect, registers.floats[0]);
        let float_place = |root: &str| registers.floats.iter().position(|name| *name == root);
        let mut on_read = |variable: Read<'_>| match (read_root(&variable), &variable) {
            (Some(root), _) => {
                let float = float_place(root);
                // A zeroing idiom names its register and reads nothing.
                if zero.is_some() && float.map(|index| index as u8) == zero {
                    return;
                }
                reads = true;
                step.reads_integer |= root == registers.integer;
                if float == Some(0) {
                    step.reads_first = true;
                    let fpr_bits = if convention == FloatConvention::Ppc64 {
                        64
                    } else {
                        128
                    };
                    let whole = match effect {
                        Effect::Write {
                            destination: Location::Memory { bits, .. },
                            ..
                        } => *bits >= fpr_bits,
                        // `stp q0, q0, [sp]`.
                        Effect::StorePair { element_bits, .. } => *element_bits >= fpr_bits,
                        _ => false,
                    };
                    computes_first |= !whole;
                }
                step.reads_second |= float == Some(1);
            }
            (_, Read::Variable(Variable::Flags | Variable::Nzcv)) => step.reads_flags = true,
            (_, Read::Variable(Variable::Memory)) => reads = true,
            _ => {}
        };
        let mut on_write = |variable: Read<'_>| match (read_root(&variable), &variable) {
            (Some(root), _) if super::xmm_results::vector_register(root) => {
                vectors += 1;
                let float = float_place(root);
                step.writes_first |= float == Some(0);
                step.writes_second |= float == Some(1);
                spare |= !matches!(float, Some(0 | 1));
            }
            (Some(root), _) if super::xmm_results::control_root(root) => {}
            (Some(root), _) => {
                general += 1;
                step.writes_integer |= root == registers.integer;
                step.pops |= root == registers.stack;
            }
            (_, Read::Variable(Variable::Flags | Variable::Nzcv)) => step.writes_flags = true,
            _ => others = true,
        };
        // Most effects are passed on without a list of what they name.
        let known = simple_effect_variables(effect, schema_version, &mut on_read, &mut on_write)
            .unwrap_or_else(|| {
                let Some((read, written)) = effect_variables(effect, schema_version) else {
                    return false;
                };
                read.into_iter().map(Read::Variable).for_each(&mut on_read);
                let written = written.into_iter().map(Read::Variable);
                written.for_each(&mut on_write);
                true
            });
        if !known {
            return Step {
                open: true,
                ..Step::default()
            };
        }
    }
    step.stores_first = step.reads_first && !computes_first;
    step.to_vector = vectors > 0 && general == 0 && !others;
    step.clears = !others && !reads && vectors + general == 1;
    step.clears_spare = step.clears && spare;
    step
}

/// The vector register an AArch64 `movi` sets to zero as a whole, in the
/// forms compilers write: `v0.2d`, `v0.16b` and `v0.4s`.
fn zeroes_vector(instruction: &InstructionIr) -> Option<u32> {
    let bytes = super::xmm_results::instruction_bytes(instruction)?;
    let word = u32::from_le_bytes(bytes.as_slice().try_into().ok()?);
    matches!(word & !0x1f, 0x6f00_e400 | 0x4f00_e400 | 0x4f00_0400).then_some(word & 0x1f)
}

/// Whether `effect` moves 64 bits from memory or a general register into the
/// vector register `root` (`movsd`, `movq`).
fn copies(effect: &Effect, root: &str) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value: IrValue::Extend { value, .. },
        ..
    } = effect
    else {
        return false;
    };
    let IrValue::Read { location } = value.as_ref() else {
        return false;
    };
    slice.root == root
        && match location.as_ref() {
            Location::Memory { bits, .. } => *bits == 64,
            Location::Register { slice } => {
                slice.bits == 64 && !super::xmm_results::vector_register(&slice.root)
            }
        }
}

/// The state after an instruction.
fn after(step: Step, state: State) -> State {
    if step.open {
        return State::all(OPEN);
    }
    if step.call {
        return State {
            first: match (step.float_call, step.other_call) {
                (true, _) => MADE,
                (_, true) => CALLED | NO_FLOAT,
                _ => CALLED,
            },
            second: if step.pair_call { MADE } else { CALLED },
            ..State::all(CALLED)
        };
    }
    // The value stays, another way some path left it: `from` becomes `to`.
    let turn = |held: Held, from: Held, to: Held| {
        if held & from == 0 {
            held
        } else {
            held & !from | to
        }
    };
    let mut state = state;
    if step.keeps_integer {
        state.integer = turn(
            state.integer,
            MADE | WITH_FLAGS | USED | MOVED | CALLED,
            KEPT,
        );
    } else if step.reads_integer {
        state.integer = if step.to_vector {
            turn(state.integer, MADE | WITH_FLAGS | USED | KEPT, MOVED)
        } else {
            turn(state.integer, MADE | WITH_FLAGS | KEPT, USED)
        };
        state.integer = turn(state.integer, CALLED, USED);
    }
    if step.reads_flags {
        state.integer = turn(state.integer, WITH_FLAGS, USED);
    }
    if step.reads_first {
        let kept = if step.stores_first { CLEARED } else { USED };
        state.first = turn(state.first, ZERO | CLEARED, kept);
        state.first = turn(state.first, MADE | CALLED | NO_FLOAT, USED);
    }
    if step.reads_second {
        state.second = turn(state.second, MADE | CALLED, USED);
    }
    if step.writes_flags {
        state.integer = turn(state.integer, WITH_FLAGS, MADE);
    }
    if step.writes_integer {
        state.integer = match (step.pops, step.writes_flags) {
            // `pop rax` before a return drops an alignment push.
            (true, _) => USED,
            (false, true) => WITH_FLAGS,
            (false, false) => MADE,
        };
    }
    if step.writes_first {
        state.first = match (step.zeroes_first, step.copies_first) {
            (true, _) => ZERO,
            (_, true) => MADE | COPIED,
            _ => MADE,
        };
    }
    if step.writes_second {
        state.second = MADE;
    }
    state
}

/// What the code says of the returns of one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Returns {
    /// The returns, by the address of the instruction, that leave the result
    /// in the floating-point return register alone.
    pub alone: BTreeSet<u64>,
    /// Those of [`Self::alone`] at which more is open than the text says:
    /// the second register may hold a result too, the first may hold two
    /// values, or its value was read by the function as well. The others are
    /// open where the text shows the first register all the same: the
    /// function wrote the second one and did not read it again, or a call
    /// that leaves no such result was the last to touch the first on some
    /// path.
    pub open: BTreeSet<u64>,
    /// Those of [`Self::alone`] whose value the function read as well, on the
    /// way to the return or on another one.
    pub used: BTreeSet<u64>,
    /// Those of [`Self::alone`] at which the second register may hold a
    /// result too.
    pub second: BTreeSet<u64>,
    /// The calls, and the jumps out of the function, whose callee returns
    /// one floating-point value, by the address of the instruction, with the
    /// width of the value (`Register`: not known).
    pub calls: BTreeMap<u64, FloatLane>,
    /// The floating-point return register, where [`Self::alone`] has a
    /// return: no instruction may name it, as in `return exp(x);`.
    pub register: Option<&'static str>,
    /// The function returns nothing in the floating-point return register:
    /// on some path a call to a function declared without such a result was
    /// the last to touch it, and no path leaves a result there or makes one
    /// in the integer register.
    pub nothing: bool,
    /// The function is taken to return nothing there: at every return the
    /// register was cleared to clear memory, or is as a call left it or as
    /// the function received it. The instruction that cleared it.
    pub leftover: Option<u64>,
    /// At a return of [`Self::alone`] the integer return register holds a
    /// value the function made and has read since, other than to make the
    /// floating-point one. System V AMD64 alone returns in both registers.
    pub integer_beside: bool,
}

impl Returns {
    /// Whether no return of the function shows the floating-point register.
    pub fn holds_none(&self) -> bool {
        self.nothing || self.leftover.is_some()
    }
}

/// What a callee leaves in the floating-point return register.
#[derive(Clone, Copy)]
enum Left {
    Value(FloatLane),
    /// Two values, the second in the next register.
    Pair,
    /// Its declaration has an integer result, or none.
    Nothing,
}

/// The callee of a call or a jump out of the function.
fn callee(instruction: &InstructionIr) -> Option<Callee<'_>> {
    let target = instruction.effects.iter().find_map(|effect| match effect {
        Effect::Call { target, .. } | Effect::AbiCall { target, .. } => Some(target),
        Effect::Branch {
            target,
            condition: None,
        } => Some(target),
        _ => None,
    })?;
    if let Some(import) = &instruction.pe_import {
        return Some(Callee::Import {
            library: &import.target.library.text,
            name: import.target.name.as_ref().map(|name| name.text.as_str()),
            ordinal: import.target.ordinal,
        });
    }
    match target {
        ControlTarget::Direct { address } => Some(Callee::Address(*address)),
        ControlTarget::Indirect {
            value: IrValue::Read { location },
        } => {
            let Location::Memory { address, .. } = location.as_ref() else {
                return None;
            };
            super::calls::x64::fixed_address(address).map(Callee::Slot)
        }
        ControlTarget::Indirect { .. } => None,
    }
}

/// What `callee` leaves in the floating-point return register, where that is
/// known.
fn left_by(
    callee: &Callee<'_>,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> Option<Left> {
    let declared = callees
        .fixed_prototype(callee, None)
        .or_else(|| callees.prototype(callee));
    if let Some(prototype) = declared {
        let row = super::protos::by_row_id(super::protos::RowId(prototype.row))?;
        // The size of `float` and `double` is the same in every data model.
        let model = super::abi::AbiId::SysvAmd64.model().data_model;
        return match row.result_kinds(model).as_slice() {
            [ParamKind::Float { bytes }] => {
                FloatLane::of_bits(u16::from(*bytes) * 8).map(Left::Value)
            }
            [] | [ParamKind::Integer { .. }] => Some(Left::Nothing),
            _ => None,
        };
    }
    let &Callee::Address(address) = callee else {
        return None;
    };
    if let Some(known) = callees.known_float_return(address) {
        return Some(match known {
            Some(lane) => Left::Value(lane),
            None => Left::Nothing,
        });
    }
    // The code of a function is asked only where the reads are recorded too
    // (`calls::asks_vector_reads`): not under the convention of Windows x64.
    super::arm_vectors::registers(convention)?;
    if super::float_look::Code::of(convention).is_some()
        && !callees.passes_floats(address, convention)
    {
        return None;
    }
    match callees.vector_argument_reads(address, convention)?.result {
        FloatResult::One(lane) => Some(Left::Value(lane)),
        FloatResult::Two => Some(Left::Pair),
        // A body that also reads what it leaves there may return it all the
        // same (`return *p = x;`): only a declaration says that there is no
        // result.
        FloatResult::No | FloatResult::Open => None,
    }
}

/// Whether `effect` may write the register `root`. The effects of ordinary code
/// say so without a list of all they read and write.
fn may_write(effect: &Effect, root: &str, schema_version: u32) -> bool {
    match effect {
        Effect::Write {
            destination: Location::Register { slice },
            ..
        } => *slice.root == *root,
        Effect::Write {
            destination: Location::Memory { .. },
            ..
        }
        | Effect::Call { .. }
        | Effect::AbiCall { .. }
        | Effect::Branch { .. }
        | Effect::Return { .. }
        | Effect::Opaque { .. } => false,
        Effect::BoundedOpaque { registers, .. } => registers.iter().any(|name| **name == *root),
        effect => {
            let mut writes = false;
            let mut on_write = |variable: Read<'_>| writes |= read_root(&variable) == Some(root);
            // The flags, which most other effects set, need no list.
            match simple_effect_variables(effect, schema_version, &mut |_| {}, &mut on_write) {
                Some(known) => !known || writes,
                None => effect_variables(effect, schema_version).is_none_or(|(_, written)| {
                    let mut written = written.into_iter().map(Read::Variable);
                    written.any(|variable| read_root(&variable) == Some(root))
                }),
            }
        }
    }
}

/// Whether `instruction` calls or jumps to a function that takes an argument in
/// the first floating-point register, or may take one.
pub(super) fn may_take_first(
    instruction: &InstructionIr,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> bool {
    let leaves = instruction.effects.iter().any(|effect| {
        matches!(
            effect,
            Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Branch { .. }
        )
    });
    leaves && takes_first(instruction, convention, callees) != Some(false)
}

fn takes_first(
    instruction: &InstructionIr,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> Option<bool> {
    let callee = callee(instruction)?;
    let declared = callees
        .fixed_prototype(&callee, None)
        .or_else(|| callees.prototype(&callee));
    if let Some(prototype) = declared {
        let row = super::protos::by_row_id(super::protos::RowId(prototype.row))?;
        let model = super::abi::AbiId::SysvAmd64.model().data_model;
        let mut kinds = row.param_kinds(model);
        if convention == CallConvention::MicrosoftX64 {
            // The place in the list is the number of the register.
            kinds.truncate(1);
        }
        let floating = |kind: &ParamKind| matches!(kind, ParamKind::Float { .. });
        let integer = |kind: &ParamKind| matches!(kind, ParamKind::Integer { .. });
        return if kinds.iter().any(floating) {
            Some(true)
        } else {
            let fixed = !row.is_variadic() && !row.is_unprototyped();
            (fixed && kinds.iter().all(integer)).then_some(false)
        };
    }
    let Callee::Address(address) = callee else {
        return None;
    };
    let reads = callees.vector_argument_reads(address, convention)?;
    let vfp = convention == CallConvention::Aapcs32Vfp;
    let first = super::arm_vectors::slots_of(0, vfp);
    if reads.read & first != 0 {
        return Some(true);
    }
    (reads.open & first == 0).then_some(false)
}

/// The returns of `ir` whose result is in the floating-point return
/// register. `reported` says that something is to be reported at a return as
/// it stands ([`super::xmm_results::hidden`]).
pub(crate) fn find(
    ir: &FunctionIr,
    convention: FloatConvention,
    callees: &dyn CalleeSource,
    reported: bool,
) -> Returns {
    let mut found = Returns::default();
    let Some(registers) = registers(convention) else {
        return found;
    };
    let own_float = (convention == FloatConvention::Ppc64)
        .then(|| callees.known_float_return(ir.entry))
        .flatten();
    if own_float == Some(None) {
        found.nothing = true;
        return found;
    }
    let known_float = own_float.flatten().is_some();
    let mut calls = BTreeMap::new();
    // A function may call another one thousands of times.
    let mut known: InputMap<u64, Option<Left>> = InputMap::default();
    let mut left = |instruction: &InstructionIr| {
        let callee = callee(instruction)?;
        let ask = || left_by(&callee, registers.calls, callees);
        match callee {
            Callee::Address(address) => *known.entry(address).or_insert_with(ask),
            _ => ask(),
        }
    };
    // What the functions called and jumped to leave, by the address of the
    // instruction.
    let mut lefts: InputMap<u64, Left> = InputMap::default();
    let (mut one, mut none) = (false, false);
    // Most functions touch no such register, and nothing more is asked of them.
    let mut writes = false;
    for block in &ir.blocks {
        for (position, instruction) in block.instructions.iter().enumerate() {
            let last = position + 1 == block.instructions.len();
            // A call that is modeled, see [`Step::call`].
            let mut call = None;
            for effect in &instruction.effects {
                match effect {
                    Effect::Call { .. } | Effect::AbiCall { .. } => _ = call.get_or_insert(true),
                    Effect::Opaque { .. } => _ = call.get_or_insert(false),
                    effect => {
                        writes =
                            writes || may_write(effect, registers.floats[0], ir.schema_version);
                    }
                }
            }
            let call = call == Some(true);
            if (call || last && block.successors.is_empty())
                && let Some(here) = left(instruction)
            {
                lefts.insert(instruction.address, here);
                match here {
                    Left::Nothing => none |= call,
                    Left::Value(lane) => {
                        calls.insert(instruction.address, lane);
                        one |= call;
                    }
                    Left::Pair => one |= call,
                }
            }
        }
    }
    found.calls = calls;
    if !one && !(reported && none) && !writes && !known_float {
        return found;
    }
    let steps: Vec<Vec<Step>> = ir
        .blocks
        .iter()
        .map(|block| {
            let steps = block.instructions.iter().map(|instruction| {
                let mut step = step(instruction, ir.schema_version, convention, registers);
                if step.call {
                    match lefts.get(&instruction.address) {
                        Some(Left::Value(_)) => step.float_call = true,
                        Some(Left::Pair) => (step.float_call, step.pair_call) = (true, true),
                        Some(Left::Nothing) => step.other_call = true,
                        None => {}
                    }
                }
                step
            });
            steps.collect()
        })
        .collect();
    let every = || steps.iter().flatten();
    // Without a write of the register every value in it is a caller's or
    // what a callee nothing is known of left.
    let leaves_one = known_float || every().any(|step| step.writes_first || step.float_call);
    let leaves_none = reported && every().any(|step| step.other_call);
    if !leaves_one && !leaves_none {
        return found;
    }
    let index: BTreeMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let mut entering: Vec<Option<State>> = vec![None; ir.blocks.len()];
    let Some(&entry) = index.get(&ir.entry) else {
        return found;
    };
    entering[entry] = Some(State::all(ENTRY));
    let mut settled = false;
    for _ in 0..MAX_PASSES {
        let mut changed = false;
        for (position, block) in ir.blocks.iter().enumerate() {
            let Some(state) = entering[position] else {
                continue;
            };
            let state = steps[position]
                .iter()
                .fold(state, |state, &step| after(step, state));
            for next in block.successors.iter().filter_map(|to| index.get(to)) {
                let joined = entering[*next].map_or(state, |known| known.join(state));
                if entering[*next] != Some(joined) {
                    entering[*next] = Some(joined);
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
        return found;
    }
    // The function takes a third floating-point argument and never looks at
    // the second: it may hand that one on as the second half of its result.
    let hands_second_on = !every().any(|step| step.reads_second)
        && ir
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                instruction.effects.iter().any(|effect| {
                    !matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. })
                        && effect_variables(effect, ir.schema_version).is_some_and(|(read, _)| {
                            read.iter().any(|variable| {
                                matches!(variable, Variable::Register { root }
                                    if root == registers.floats[2])
                            })
                        })
                })
            });
    // The returns with a value of the function's own that it has read since, and
    // nothing made in the integer register, which `alone` does not have; each
    // with whether that register holds a value the function used.
    let mut others: Vec<(u64, bool)> = Vec::new();
    let mut nothing = false;
    let mut something = false;
    let mut cleared = false;
    let mut other = false;
    for (position, block) in ir.blocks.iter().enumerate() {
        let (Some(state), Some(last)) = (entering[position], block.instructions.last()) else {
            continue;
        };
        if !last.effects.iter().any(|effect| {
            matches!(
                effect,
                Effect::Return { .. } | Effect::RegisterReturn { .. }
            )
        }) {
            continue;
        }
        // A run of clears before the return that reaches past the two
        // result registers clears what the function used, not a result.
        if steps[position]
            .iter()
            .rev()
            .skip(1)
            .take_while(|step| step.clears)
            .any(|step| step.clears_spare)
        {
            continue;
        }
        let state = steps[position]
            .iter()
            .fold(state, |state, &step| after(step, state));
        nothing |= state.first & NO_FLOAT != 0;
        something |= state.first & (UNREAD | OPEN) != 0
            || state.integer & (MADE | WITH_FLAGS | KEPT | OPEN) != 0;
        cleared |= state.first & CLEARED != 0;
        other |= state.first & USED != 0;
        if !leaves_one {
            continue;
        }
        let only = |held: Held, allowed: Held| held & !allowed == 0;
        let made = only(state.first, UNREAD | CALLED | COPIED) && state.first & UNREAD != 0;
        let decided = made && state.integer & (MADE | WITH_FLAGS | KEPT | OPEN) == 0;
        // The integer register served a floating-point computation alone,
        // and the result register still holds what the function computed.
        let likely = !made
            && only(state.first, UNREAD | USED | CLEARED | CALLED | COPIED)
            && state.first & (UNREAD | USED | CLEARED) != 0
            && only(state.integer, MOVED | CALLED)
            && state.integer & MOVED != 0;
        if !decided && !likely {
            if convention == FloatConvention::Ppc64 && known_float {
                found.alone.insert(last.address);
                found.register = Some(registers.floats[0]);
                continue;
            }
            let half = !matches!(
                convention,
                FloatConvention::MicrosoftX64 | FloatConvention::Ppc64
            ) && state.first & USED != 0
                && state.second & MADE != 0;
            let contradicted = state.first & NO_FLOAT != 0 && state.first & UNREAD != 0;
            let both = made && state.integer & KEPT != 0;
            if half || contradicted || both {
                found.open.insert(last.address);
            } else if (state.first & USED != 0
                && only(state.first, UNREAD | USED | CLEARED)
                && state.integer & (MADE | WITH_FLAGS | KEPT | OPEN) == 0)
                || (convention == FloatConvention::Ppc64
                    && state.first & (ENTRY | USED | UNREAD | CALLED) != 0
                    && only(
                        state.first,
                        ENTRY | UNREAD | USED | CLEARED | CALLED | COPIED,
                    )
                    && state.integer & (MADE | WITH_FLAGS | KEPT | OPEN) == 0)
            {
                others.push((last.address, state.integer & USED != 0));
            }
            continue;
        }
        found.alone.insert(last.address);
        found.register = Some(registers.floats[0]);
        found.integer_beside |=
            convention == FloatConvention::SysVAmd64 && state.integer & USED != 0;
        // Microsoft x64 returns nothing in the second register, and PowerPC64
        // / Cell PPU uses f2 as a volatile scratch register on scalar floats.
        let second = !matches!(
            convention,
            FloatConvention::MicrosoftX64 | FloatConvention::Ppc64
        ) && (state.second & MADE != 0 || (state.second == ENTRY && hands_second_on));
        // Two `float`s in one register.
        let pair = convention == FloatConvention::SysVAmd64
            && state.first & COPIED != 0
            && super::arm_vectors::handles_singles_alone(ir);
        if likely || second || pair {
            found.open.insert(last.address);
        }
        if likely && state.first & UNREAD == 0 {
            found.used.insert(last.address);
        }
        if second {
            found.second.insert(last.address);
        }
    }
    let takes = |instruction: &InstructionIr| may_take_first(instruction, registers.calls, callees);
    if !found.alone.is_empty()
        && !known_float
        && !written_to_return(ir, &index, &steps, &found.alone, &takes)
        && callees.prototype(&Callee::Address(ir.entry)).is_none()
    {
        found.open.extend(&found.alone);
        found.used.extend(&found.alone);
    } else if !found.alone.is_empty() {
        // Another return says that the result is a floating-point number. Then
        // it is that value here, whatever else it was good for: a loop that
        // compares its sum returns it.
        for (address, integer) in others {
            found.alone.insert(address);
            found.integer_beside |= convention == FloatConvention::SysVAmd64 && integer;
        }
    }
    let none = !something && found.alone.is_empty();
    found.nothing = leaves_none && nothing && none;
    if reported && cleared && !other && none && !found.nothing {
        found.leftover = ir
            .blocks
            .iter()
            .zip(&steps)
            .flat_map(|(block, steps)| block.instructions.iter().zip(steps))
            .find(|(_, step)| step.zeroes_first)
            .map(|(instruction, _)| instruction.address);
    }
    found
}

/// Whether a write of the first floating-point register whose value is there at
/// one of `returns` was made for a return: no path uses that value. To make the
/// next one in the same register is no use (`x *= y` in a loop): that one has
/// to be good for something. `takes` says which calls and jumps out of the
/// function may take it as an argument.
fn written_to_return(
    ir: &FunctionIr,
    index: &BTreeMap<u64, usize>,
    steps: &[Vec<Step>],
    returns: &BTreeSet<u64>,
    takes: &dyn Fn(&InstructionIr) -> bool,
) -> bool {
    let writes = |step: &Step| step.writes_first || step.float_call;
    let goes_on = |step: &Step| {
        step.reads_first && step.writes_first && step.to_vector && !step.writes_second
    };
    let ends = |step: &Step| step.call || step.open;
    let returning = || {
        ir.blocks
            .iter()
            .zip(steps)
            .enumerate()
            .filter(|(_, (block, _))| {
                let last = block.instructions.last();
                last.is_some_and(|last| returns.contains(&last.address))
            })
    };
    // Nearly always the block that returns makes the value.
    if returning().any(|(_, (_, steps))| steps.iter().any(writes)) {
        return true;
    }
    let next = |position: usize| {
        let to = ir.blocks[position].successors.iter();
        to.filter_map(|start| index.get(start).copied())
    };
    // The steps of each block, each with whether it uses the value.
    let steps: Vec<Vec<(&Step, bool)>> = ir
        .blocks
        .iter()
        .zip(steps)
        .map(|(block, steps)| {
            let jumps = block.successors.is_empty().then_some(steps.len());
            let with = |(at, step): (usize, _)| {
                let step: &Step = step;
                let leaves = step.call || jumps == Some(at + 1);
                let taken = leaves && takes(&block.instructions[at]);
                (step, taken || step.reads_first && !goes_on(step))
            };
            steps.iter().enumerate().map(with).collect()
        })
        .collect();
    // Whether a path from the start of a block uses what the register holds
    // there.
    let mut used = vec![false; steps.len()];
    loop {
        let mut changed = false;
        for (position, steps) in steps.iter().enumerate().rev() {
            let first = steps
                .iter()
                .find(|&&(step, uses)| uses || writes(step) && !goes_on(step) || ends(step));
            let uses = match first {
                Some(&(_, uses)) => uses,
                None => next(position).any(|to| used[to]),
            };
            changed |= uses && !used[position];
            used[position] |= uses;
        }
        if !changed {
            break;
        }
    }
    // Whether such a write reaches the end of a block, and its start.
    let reaches = |position: usize, before: bool| {
        let last = steps[position]
            .iter()
            .rfind(|&&(step, uses)| uses || writes(step) || ends(step));
        match last {
            Some(&(step, _)) => writes(step) && !next(position).any(|to| used[to]),
            None => before,
        }
    };
    let mut entering = vec![false; steps.len()];
    loop {
        let mut changed = false;
        for position in 0..steps.len() {
            if reaches(position, entering[position]) {
                for to in next(position) {
                    changed |= !entering[to];
                    entering[to] = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    returning().any(|(position, _)| reaches(position, entering[position]))
}

/// The address of the instruction that ends `block`.
fn last_address(function: &Function, block: &super::hir::Block) -> Option<u64> {
    let last = block.first_insn + block.insn_count.checked_sub(1)?;
    Some(function.insns.get(last as usize)?.address)
}

/// The width every call whose result reaches `value` returns it in, where
/// `value` is nothing but such results.
fn called_lane(
    function: &Function,
    calls: &BTreeMap<u64, FloatLane>,
    value: ValueId,
) -> Option<FloatLane> {
    let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::smallvec![value];
    let mut next = 0;
    let mut found: Option<FloatLane> = None;
    while let Some(&id) = seen.get(next) {
        next += 1;
        match &function.value(id).op {
            Op::CallResult { call, .. } => {
                let &[instruction] = function.origins.members(function.value(*call).origin) else {
                    return None;
                };
                let address = function.insns.get(instruction as usize)?.address;
                let lane = *calls.get(&address)?;
                if lane == FloatLane::Register || found.is_some_and(|found| found != lane) {
                    return None;
                }
                found = Some(lane);
            }
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    if !seen.contains(&input) {
                        if seen.len() == 16 {
                            return None;
                        }
                        seen.push(input);
                    }
                }
            }
            _ => return None,
        }
    }
    found
}

/// Note the width the code writes the result register in at the returns of
/// `found`, where they agree on one, before the simplifier makes a constant
/// of `fmov d0, x0`, which no longer tells.
pub(crate) fn note_width(function: &mut Function, found: &Returns) {
    if found.alone.is_empty() {
        return;
    }
    let zero = |value| matches!(&function.value(value).op, Op::Const(bits) if bits.get() == 0);
    let mut width = None;
    for block in &function.blocks {
        let Terminator::Return { values, .. } = &block.term else {
            continue;
        };
        if !last_address(function, block).is_some_and(|last| found.alone.contains(&last)) {
            continue;
        }
        for &(loc, value) in values {
            if !matches!(loc, RetLoc::Vector(_)) {
                continue;
            }
            match super::calls::float_lane(function, value) {
                Some((_, FloatLane::Register)) => {}
                // Clang clears D0 for a `float` too: a zero says nothing.
                Some((shown, _)) if zero(shown) => {}
                Some((_, lane)) if width.is_none_or(|known| known == lane) => width = Some(lane),
                _ => return,
            }
        }
    }
    function.float_width = width;
}

/// Tell the function which of its tail calls give it a floating-point
/// result, and give a return that hands on the floating-point result of a
/// call the width the callee returns it in: the text shows the register as a
/// whole where nothing says how much of it is the result.
pub(crate) fn hand_on(function: &mut Function, found: &Returns) {
    if found.calls.is_empty() {
        return;
    }
    let tails = function
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| matches!(block.term, Terminator::TailCall { .. }))
        .filter_map(|(index, block)| {
            let lane = found.calls.get(&last_address(function, block)?)?;
            Some((index as super::hir::BlockId, *lane))
        })
        .collect();
    function.float_tails = tails;
    if found.alone.is_empty() {
        return;
    }
    let mut narrowed = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        let Terminator::Return { values, .. } = &block.term else {
            continue;
        };
        if !last_address(function, block).is_some_and(|last| found.alone.contains(&last)) {
            continue;
        }
        for (position, &(loc, value)) in values.iter().enumerate() {
            if matches!(loc, RetLoc::Vector(_))
                && function.value(value).bits == 128
                && function.value(value).class == Class::Int
                && let Some(lane) = called_lane(function, &found.calls, value)
            {
                narrowed.push((index, position, value, lane));
            }
        }
    }
    if narrowed.is_empty() {
        return;
    }
    for (block, position, value, lane) in narrowed {
        if let Op::CallResult { call, .. } = function.value(value).op {
            function.float_handed.push(call);
        }
        let (origin, basis, tainted) = {
            let whole = function.value(value);
            (whole.origin, whole.basis, whole.tainted)
        };
        let mut add = |op, bits| {
            let id = function.values.len() as ValueId;
            function.values.push(Value {
                op,
                bits,
                class: Class::Int,
                origin,
                basis,
                uses: 0,
                tainted,
                rule: None,
            });
            function.blocks[block].body.push(id);
            id
        };
        let low = add(Op::Extract { lo: 0, v: value }, lane.bits());
        let register = add(
            Op::Ext {
                signed: false,
                v: low,
            },
            128,
        );
        if let Terminator::Return { values, .. } = &mut function.blocks[block].term {
            values[position].1 = register;
        }
    }
    function.recount();
}

/// Report the returns of `found` the text does not show in full: an open
/// one, and one whose value it does not show at all. A function that returns
/// nothing in the register has nothing to report there.
pub(crate) fn settle(function: &mut Function, found: &Returns) {
    let has = |function: &Function, kinds: &[IssueKind]| {
        let mut issues = function.issues.iter();
        issues.any(|issue| kinds.contains(&issue.kind))
    };
    // A caller that reads the register says more than what cleared it.
    let read = has(function, &[IssueKind::FloatResultReadByCaller]);
    function.float_leftover = found.leftover.filter(|_| !read);
    function.integer_beside = found.integer_beside;
    if found.holds_none() {
        function
            .issues
            .retain(|issue| issue.kind != IssueKind::FloatReturnNotRendered);
        return;
    }
    // One report says it.
    if function
        .issues
        .iter()
        .any(|issue| issue.kind == IssueKind::FloatReturnNotRendered)
    {
        return;
    }
    // The callers, or what the second register holds, have said it for a
    // return that shows the first one.
    let second = has(
        function,
        &[
            IssueKind::SecondFloatResultNotProven,
            IssueKind::SecondFloatResultInD1,
            IssueKind::FloatLeft(FloatRegister::V1),
        ],
    );
    let in_second = match found.register {
        Some("xmm0") => IssueKind::SecondFloatResultNotProven,
        Some("v0") => IssueKind::FloatLeft(FloatRegister::V1),
        Some("arm_d0") => IssueKind::SecondFloatResultInD1,
        _ => IssueKind::FloatReturnNotRendered,
    };
    let mut missing = Vec::new();
    for block in &function.blocks {
        let Terminator::Return { values, .. } = &block.term else {
            continue;
        };
        let Some(last) = last_address(function, block) else {
            continue;
        };
        let shown = super::emit::float_returned(function, values);
        let pair = shown.is_some_and(|value| super::calls::joins_two_singles(function, value));
        let shown = shown.is_some() || super::emit::put_back_returned(function, values);
        let alone = found.alone.contains(&last);
        if alone && !shown || pair || found.open.contains(&last) && (alone || shown) && !second {
            missing.push(Issue {
                kind: if !shown {
                    IssueKind::FloatReturnNotRendered
                } else if found.second.contains(&last) {
                    in_second
                } else if found.used.contains(&last) {
                    IssueKind::UsedResultNotProven
                } else {
                    IssueKind::FloatReturnNotRendered
                },
                address: Some(last),
            });
        }
    }
    for issue in missing {
        if function.issues.len() < MAX_ISSUES {
            function.issues.push(issue);
        } else {
            function.omitted_issues += 1;
        }
    }
    function
        .issues
        .sort_by_key(|issue| (issue.kind, issue.address));
}

/// Reports each return that shows nothing of the floating-point return register
/// where another return of the function shows a value of it. A function has one
/// result type, so its result is in that register at all of them: what the
/// function received there (`if (k == 1) return p;` moves nothing), a value it
/// has read since, or one the text has no form for. The text there says
/// `return;`, or returns what the integer register holds.
///
/// A jump to another function is no return: that one leaves the result.
pub(crate) fn settle_others(function: &mut Function) {
    // One report says it.
    if function.has_issue(IssueKind::FloatReturnNotRendered) {
        return;
    }
    let shows = |function: &Function, block: &super::hir::Block| match &block.term {
        Terminator::Return { values, .. } => {
            let float = |(loc, _): &(RetLoc, ValueId)| matches!(loc, RetLoc::Vector(_));
            // Whether the register is observed there at all is a cheap question.
            Some(
                (function.float_tail.is_some() || values.iter().any(float))
                    && super::emit::float_returned_lane(function, values).is_some(),
            )
        }
        _ => None,
    };
    let returns: smallvec::SmallVec<[(u32, bool); 8]> = (0..)
        .zip(&function.blocks)
        .filter_map(|(index, block)| Some((index, shows(function, block)?)))
        .collect();
    if !returns.iter().any(|&(_, shown)| shown) {
        return;
    }
    let mut added = false;
    for (index, _) in returns.into_iter().filter(|&(_, shown)| !shown) {
        if let Some(address) = last_address(function, &function.blocks[index as usize]) {
            let kind = IssueKind::FloatReturnNotRendered;
            super::m68k_results::add_issue(function, kind, address);
            added = true;
        }
    }
    if added {
        function
            .issues
            .sort_by_key(|issue| (issue.kind, issue.address));
    }
}

#[cfg(test)]
#[path = "float_returns_tests.rs"]
pub(in crate::decompile) mod tests;
