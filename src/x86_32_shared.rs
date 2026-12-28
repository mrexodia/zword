//! 32-bit x86 instructions that are lifted as in 64-bit code, from the
//! outputs of 0.2.5 (semantic profile bit 60): rotates, double shifts, bit
//! tests and bit counts, byte swaps, the flags in AH, hints, exchanges with
//! memory, what a lock prefix makes atomic, and SSE. Earlier outputs leave
//! them opaque. Of an instruction without a lift the registers and flags it
//! can change are named; everything was unknown after it before.
//!
//! `x86_core` lifts the instruction and [`Translation`] gives the effects the
//! names of 32-bit code: its registers are roots of 32 bits, a write of one
//! leaves nothing above it, and its addresses are those that
//! [`super::effective_address`] reads. An effect it does not know keeps the
//! instruction opaque.

use iced_x86::{Formatter, Instruction, MasmFormatter, Mnemonic, OpKind};

use super::super::{
    SelectCondition, X86_PACKED_CONVERT_IR_SCHEMA_VERSION, X86Implicit,
    effective_address_with_absolute,
};
use super::{Effect, LiftStatus, Location, Operands, RegisterSlice, Value, unsupported, x86_core};

/// The schema whose lift is translated.
const SCHEMA: u32 = X86_PACKED_CONVERT_IR_SCHEMA_VERSION;

pub(super) fn lift(operands: Operands<'_>) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    let is_shared = matches!(
        operands.instruction.mnemonic(),
        Rol | Ror
            | Rcl
            | Rcr
            | Shld
            | Shrd
            | Bt
            | Bts
            | Btr
            | Btc
            | Bswap
            | Movbe
            | Popcnt
            | Lzcnt
            | Tzcnt
            | Andn
            | Bextr
            | Blsi
            | Blsmsk
            | Blsr
            | Bzhi
            | Pdep
            | Pext
            | Rorx
            | Lahf
            | Sahf
            | Pause
            | Lfence
            | Mfence
            | Sfence
            | Prefetchnta
            | Prefetcht0
            | Prefetcht1
            | Prefetcht2
            | Prefetchw
            | Xchg
            | Xadd
            | Cmpxchg
            | Andnps
            | Andnpd
            | Pandn
            | Cvttss2si
            | Cvtss2si
            | Cvttsd2si
            | Cvtsd2si
            | Movmskps
            | Movmskpd
            | Pmovmskb
    );
    (is_shared || uses_xmm(operands.instruction))
        .then(|| translated(operands))
        .flatten()
}

fn uses_xmm(instruction: &Instruction) -> bool {
    (0..instruction.op_count()).any(|operand| {
        instruction.op_kind(operand) == OpKind::Register
            && instruction.op_register(operand).is_xmm()
    })
}

/// An instruction with a lock prefix. `x86_core` knows which can have one.
pub(super) fn lift_atomic(operands: Operands<'_>) -> Option<Vec<Effect>> {
    translated(operands)
}

fn translated(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let (status, effects) = x86_core::lift(operands.instruction, SCHEMA);
    if status != LiftStatus::Exact {
        return None;
    }
    let translation = Translation { operands };
    effects
        .into_iter()
        .map(|effect| translation.effect(effect))
        .collect()
}

/// An instruction without a lift, limited to what the decoder reports it can
/// write, as in 64-bit code (`x86_core::bounded_opaque`). The reason names the
/// instruction with its operands, so the memory it writes too.
pub(super) fn bounded(instruction: &Instruction, reason: &str) -> (LiftStatus, Vec<Effect>) {
    let mut listed = format!("{reason}: ");
    MasmFormatter::new().format(instruction, &mut listed);
    let (status, effects) = x86_core::bounded_opaque(instruction, &listed);
    let named = |mut effect: Effect| {
        if let Effect::BoundedOpaque { registers, .. } = &mut effect {
            for name in registers {
                let whole = RegisterSlice {
                    root: name.as_str().into(),
                    low_bit: 0,
                    bits: 32,
                };
                *name = String::from(slice(whole)?.root);
            }
        }
        Some(effect)
    };
    match effects.into_iter().map(named).collect() {
        Some(effects) => (status, effects),
        None => unsupported(&listed),
    }
}

/// The names of 32-bit code for the effects of one instruction.
struct Translation<'a> {
    operands: Operands<'a>,
}

impl Translation<'_> {
    fn effect(&self, effect: Effect) -> Option<Effect> {
        Some(match effect {
            Effect::Nop | Effect::X86Lock | Effect::X86FlagUpdate { .. } => effect,
            Effect::X86LoadAh { .. } => Effect::X86LoadAh { ia32: true },
            Effect::Write {
                destination, value, ..
            } => Effect::Write {
                destination: self.location(destination)?,
                value: self.value(value)?,
                zero_extend_upper: false,
            },
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            } => Effect::Flags {
                op,
                rule,
                left: self.value(left)?,
                right: self.value(right)?,
                bits,
            },
            Effect::X86BitTest {
                target,
                index,
                update,
                bits,
            } => Effect::X86BitTest {
                target: self.location(target)?,
                index: self.value(index)?,
                update,
                bits,
            },
            Effect::X86BitCount {
                op,
                destination,
                source,
            } => Effect::X86BitCount {
                op,
                destination: slice(destination)?,
                source: self.value(source)?,
            },
            Effect::X86RotateCarry {
                destination,
                count,
                left,
                bits,
            } => Effect::X86RotateCarry {
                destination: self.location(destination)?,
                count: self.value(count)?,
                left,
                bits,
            },
            Effect::X86DoubleShift {
                destination,
                source,
                count,
                left,
                bits,
            } => Effect::X86DoubleShift {
                destination: self.location(destination)?,
                source: self.value(source)?,
                count: Box::new(self.value(*count)?),
                left,
                bits,
            },
            Effect::X86Float {
                op,
                bits,
                integer_bits,
                register,
                source,
            } => Effect::X86Float {
                op,
                bits,
                integer_bits,
                register: slice(register)?,
                source: self.value(source)?,
            },
            // With a register as the destination the accumulator can be the
            // same one, which no compiler writes.
            Effect::X86CompareExchange {
                destination: destination @ Location::Memory { .. },
                source,
                bits,
                ..
            } => Effect::X86CompareExchange {
                destination: self.location(destination)?,
                source: self.value(source)?,
                bits,
                ia32: true,
            },
            _ => return None,
        })
    }

    fn location(&self, location: Location) -> Option<Location> {
        match location {
            Location::Register { slice: register } => Some(Location::Register {
                slice: slice(register)?,
            }),
            // An instruction names one address.
            Location::Memory { address, bits } => {
                let named = effective_address_with_absolute(self.operands.instruction, true)?;
                let address = (address == named).then(|| self.operands.address())??;
                Some(Location::Memory { address, bits })
            }
        }
    }

    fn value(&self, value: Value) -> Option<Value> {
        let boxed = |value: Box<Value>| self.value(*value).map(Box::new);
        Some(match value {
            Value::Constant { .. } => value,
            Value::Read { location } => Value::Read {
                location: Box::new(self.location(*location)?),
            },
            Value::Extend {
                value,
                bits,
                signed,
            } => Value::Extend {
                value: boxed(value)?,
                bits,
                signed,
            },
            Value::ByteSwap {
                value,
                bits,
                lane_bits,
            } => Value::ByteSwap {
                value: boxed(value)?,
                bits,
                lane_bits,
            },
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => Value::Binary {
                op,
                left: boxed(left)?,
                right: boxed(right)?,
                bits,
            },
            Value::PackedBinary {
                op,
                left,
                right,
                bits,
                lane_bits,
            } => Value::PackedBinary {
                op,
                left: boxed(left)?,
                right: boxed(right)?,
                bits,
                lane_bits,
            },
            Value::Select {
                condition: condition @ SelectCondition::X86 { .. },
                when_true,
                when_false,
                bits,
            } => Value::Select {
                condition,
                when_true: boxed(when_true)?,
                when_false: boxed(when_false)?,
                bits,
            },
            _ => return None,
        })
    }
}

/// The part of a register by its name in 32-bit code. The XMM registers have
/// the same names, and 32-bit code can name eight of them.
fn slice(slice: RegisterSlice) -> Option<RegisterSlice> {
    const NAMES: [(&str, &str); 8] = [
        ("rax", X86Implicit::A.root(true)),
        ("rcx", X86Implicit::C.root(true)),
        ("rdx", X86Implicit::D.root(true)),
        ("rbx", "ebx"),
        ("rsp", "esp"),
        ("rbp", "ebp"),
        ("rsi", X86Implicit::Si.root(true)),
        ("rdi", X86Implicit::Di.root(true)),
    ];
    if let Some(number) = slice.root.strip_prefix("xmm") {
        return number
            .parse::<u8>()
            .is_ok_and(|number| number < 8)
            .then_some(slice);
    }
    let (_, root) = NAMES.iter().find(|(name, _)| slice.root == *name)?;
    (slice.low_bit + slice.bits <= 32).then(|| RegisterSlice {
        root: (*root).into(),
        ..slice
    })
}

#[cfg(test)]
#[path = "x86_32_shared_tests.rs"]
mod tests;
