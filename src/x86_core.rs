//! x86-64 semantics introduced by the core IR schema: carry and exchange
//! arithmetic, rotates, double shifts, BMI, flag and string instructions,
//! counted branches, system instructions, atomic and repeat prefixes, and
//! decoder-bounded opaque effects. The builders that take resolved operands
//! are shared with the 32-bit lifter.

use std::collections::BTreeSet;

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
    RflagsBits,
};

use super::{
    BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule, LiftStatus, Location,
    RegisterSlice, SelectCondition, Value, X86BitUpdate, X86Flag, X86Repeat, X86StringOp,
    X86SystemOp, binary, binary_constant, effective_address_with_absolute, is_near_branch,
    lift_control_flow, lift_sequential, location_bits, operand_immediate, operand_location_with,
    read, register_slice, unsupported, x86_integer_bits, zero_extends,
};

/// The arithmetic flags, tracked together. x87 condition bits are excluded.
const ARITHMETIC_FLAGS: u32 = RflagsBits::OF
    | RflagsBits::SF
    | RflagsBits::ZF
    | RflagsBits::AF
    | RflagsBits::CF
    | RflagsBits::PF;

pub(super) fn lift(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    if let Some((op, element_bits)) = string_operation(instruction.code()) {
        return match lift_string(instruction, op, element_bits, false) {
            Some(effect) => (LiftStatus::Exact, vec![effect]),
            None => bounded_opaque(instruction, "string instruction form is not modeled"),
        };
    }
    if instruction.has_lock_prefix() {
        return lift_locked(instruction, schema_version);
    }
    // A repeat prefix on any other instruction does not change its
    // successful execution: `rep ret`, BND-prefixed transfers, and hint
    // prefixes such as XACQUIRE lift as the plain instruction.
    lift_plain(instruction, schema_version)
}

fn exact(effects: Vec<Effect>) -> (LiftStatus, Vec<Effect>) {
    (LiftStatus::Exact, effects)
}

fn lift_locked(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    use Mnemonic::*;
    let lockable = matches!(
        instruction.mnemonic(),
        Add | Adc
            | And
            | Btc
            | Btr
            | Bts
            | Cmpxchg
            | Dec
            | Inc
            | Neg
            | Not
            | Or
            | Sbb
            | Sub
            | Xor
            | Xadd
            | Xchg
    ) && instruction.op0_kind() == OpKind::Memory;
    if !lockable {
        return bounded_opaque(instruction, "atomic instruction form is not modeled");
    }
    let (status, mut effects) = lift_plain(instruction, schema_version);
    if status == LiftStatus::Exact {
        effects.insert(0, Effect::X86Lock);
    }
    (status, effects)
}

fn lift_plain(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    use Mnemonic::*;
    let system = |op| exact(vec![Effect::X86System { op }]);
    match instruction.mnemonic() {
        Jrcxz | Jecxz | Jcxz | Loop | Loope | Loopne => {
            return match lift_count_branch(instruction) {
                Some(effects) => exact(effects),
                None => unsupported("counted branch form is not modeled"),
            };
        }
        Syscall => return lift_syscall(),
        Int3 => return system(X86SystemOp::Breakpoint),
        Ud2 => return system(X86SystemOp::UndefinedOpcode),
        Hlt => return system(X86SystemOp::Halt),
        Cpuid => return system(X86SystemOp::Cpuid),
        Rdtsc => return system(X86SystemOp::Rdtsc),
        _ => {}
    }
    if instruction.flow_control() != FlowControl::Next {
        return lift_control_flow(instruction, schema_version);
    }
    // SSE lane rearrangements, from IR schema 33 only (native profiles).
    if schema_version >= super::NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd_shuffle::lift(instruction)
    {
        return exact(effects);
    }
    // SSE scalar floating point, from IR schema 33 only.
    if schema_version >= super::NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_float(instruction)
    {
        return exact(effects);
    }
    // SSE2 packed conversions, from IR schema 48 only.
    if schema_version >= super::X86_PACKED_CONVERT_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_packed_convert(instruction)
    {
        return exact(effects);
    }
    // SSE/SSE2/SSE3 packed floating-point arithmetic and comparisons.
    if schema_version >= super::X86_PACKED_CONVERT_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_packed_float(instruction)
    {
        return exact(effects);
    }
    // SSE2 packed integer arithmetic and comparisons.
    if schema_version >= super::X86_PACKED_CONVERT_IR_SCHEMA_VERSION
        && let Some((_, effects)) = super::x86_simd::lift_integer_arithmetic(instruction)
    {
        return exact(effects);
    }
    if let Some(effects) = lift_core(instruction) {
        return exact(effects);
    }
    match lift_sequential(instruction, schema_version) {
        (LiftStatus::Opaque, effects) => {
            let reason = match effects.as_slice() {
                [Effect::Opaque { reason }] => reason.as_str(),
                _ => "instruction semantics are not implemented",
            };
            bounded_opaque(instruction, reason)
        }
        lifted => lifted,
    }
}

fn lift_core(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    let flag = |flag, update| Some(vec![Effect::X86FlagUpdate { flag, update }]);
    match instruction.mnemonic() {
        Adc => lift_carry(instruction, BinaryOp::Add, FlagRule::X86AddCarry),
        Sbb => lift_carry(instruction, BinaryOp::Subtract, FlagRule::X86SubtractBorrow),
        Xchg => lift_exchange(instruction),
        Xadd => lift_exchange_add(instruction),
        Cmpxchg => lift_compare_exchange(instruction),
        Leave if instruction.code() == Code::Leaveq => Some(leave(
            register_slice(Register::RBP)?,
            register_slice(Register::RSP)?,
        )),
        Cbw => extend_accumulator(Register::AL, Register::AX),
        Cwde => extend_accumulator(Register::AX, Register::EAX),
        Cdqe => extend_accumulator(Register::EAX, Register::RAX),
        Rol => lift_rotate(instruction, BinaryOp::RotateLeft),
        Ror => lift_rotate(instruction, BinaryOp::RotateRight),
        Rcl => lift_rotate_carry(instruction, true),
        Rcr => lift_rotate_carry(instruction, false),
        Shld => lift_double_shift(instruction, true),
        Shrd => lift_double_shift(instruction, false),
        Andn => lift_andn(instruction),
        Blsi => lift_lowest_set(instruction, FlagRule::X86Blsi),
        Blsr => lift_lowest_set(instruction, FlagRule::X86Blsr),
        Blsmsk => lift_lowest_set(instruction, FlagRule::X86Blsmsk),
        Bextr => lift_bit_field(
            instruction,
            BinaryOp::X86BitFieldExtract,
            FlagRule::X86Bextr,
        ),
        Bzhi => lift_bit_field(instruction, BinaryOp::X86ZeroHighBits, FlagRule::X86Bzhi),
        Pdep => lift_parallel_bits(instruction, BinaryOp::BitDeposit),
        Pext => lift_parallel_bits(instruction, BinaryOp::BitExtract),
        Rorx => lift_rorx(instruction),
        Mulx => lift_mulx(instruction),
        Clc => flag(X86Flag::Carry, X86BitUpdate::Reset),
        Stc => flag(X86Flag::Carry, X86BitUpdate::Set),
        Cmc => flag(X86Flag::Carry, X86BitUpdate::Complement),
        Cld => flag(X86Flag::Direction, X86BitUpdate::Reset),
        Std => flag(X86Flag::Direction, X86BitUpdate::Set),
        Lahf => Some(vec![Effect::X86LoadAh { ia32: false }]),
        Sahf => Some(vec![Effect::Flags {
            op: BinaryOp::Or,
            rule: FlagRule::X86StoreAh,
            left: read(Location::Register {
                slice: register_slice(Register::AH)?,
            }),
            right: Value::Constant { value: 0, bits: 8 },
            bits: 8,
        }]),
        // These hints and fences change no register, flag or memory state.
        Pause | Lfence | Sfence | Mfence | Prefetch | Prefetchnta | Prefetcht0 | Prefetcht1
        | Prefetcht2 | Prefetchw => Some(vec![Effect::Nop]),
        Bts | Btr | Btc if instruction.has_lock_prefix() => {
            x86_integer_bits::lift_with_any_prefix(instruction).map(|(_, effects)| effects)
        }
        _ => None,
    }
}

fn location(instruction: &Instruction, operand: u32) -> Option<Location> {
    operand_location_with(instruction, operand, effective_address_with_absolute)
}

fn register_location(instruction: &Instruction, operand: u32) -> Option<Location> {
    match location(instruction, operand)? {
        register @ Location::Register { .. } => Some(register),
        Location::Memory { .. } => None,
    }
}

fn value(instruction: &Instruction, operand: u32, bits: u16) -> Option<Value> {
    match location(instruction, operand) {
        Some(location) => (location_bits(&location) == bits).then(|| read(location)),
        None => operand_immediate(instruction, operand, bits),
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        zero_extend_upper: zero_extends(&destination),
        destination,
        value,
    }
}

/// ADC or SBB. The written value applies the operation to both operands
/// and then to the incoming CF; the flag rule receives the original operands.
pub(super) fn carry_arithmetic(
    destination: Location,
    right: Value,
    op: BinaryOp,
    rule: FlagRule,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let carry = Value::Select {
        condition: SelectCondition::X86 { code: "b".into() },
        when_true: Box::new(Value::Constant { value: 1, bits }),
        when_false: Box::new(Value::Constant { value: 0, bits }),
        bits,
    };
    let result = binary(op, left.clone(), right.clone(), bits);
    vec![
        write(destination, binary(op, result, carry, bits)),
        Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        },
    ]
}

/// XCHG between two registers of the same width.
pub(super) fn exchange_registers(left: RegisterSlice, right: RegisterSlice) -> Vec<Effect> {
    let first = Location::Register {
        slice: left.clone(),
    };
    let second = Location::Register {
        slice: right.clone(),
    };
    if left == right {
        // Exchanging a 32-bit register with itself still clears the upper
        // half of a 64-bit root.
        return if zero_extends(&first) {
            vec![write(first.clone(), read(first))]
        } else {
            vec![Effect::Nop]
        };
    }
    if left.root == right.root {
        // The only disjoint slices of a shared root are its two byte aliases.
        // Publish one 16-bit result so SSA preserves the rest of the root.
        let destination = Location::Register {
            slice: RegisterSlice {
                root: left.root,
                low_bit: 0,
                bits: 16,
            },
        };
        let value = Value::ByteSwap {
            value: Box::new(read(destination.clone())),
            bits: 16,
            lane_bits: 16,
        };
        return vec![write(destination, value)];
    }
    vec![
        write(first.clone(), read(second.clone())),
        write(second, read(first)),
    ]
}

/// CBW-style extension within one root, or CWD-style replication of the
/// sign into a second register of the same width.
pub(super) fn sign_extend_register(
    source: RegisterSlice,
    destination: RegisterSlice,
) -> Vec<Effect> {
    let bits = u16::from(destination.bits);
    let value = if source.bits == destination.bits {
        binary_constant(
            BinaryOp::ShiftArithmeticRight,
            read(Location::Register { slice: source }),
            u64::from(bits - 1),
            bits,
        )
    } else {
        Value::Extend {
            value: Box::new(read(Location::Register { slice: source })),
            bits,
            signed: true,
        }
    };
    vec![write(Location::Register { slice: destination }, value)]
}

/// LEAVE: the stack pointer becomes the frame pointer plus one slot, and
/// the frame pointer is loaded from the slot the old frame pointer addresses.
pub(super) fn leave(frame: RegisterSlice, stack: RegisterSlice) -> Vec<Effect> {
    let popped = frame.clone();
    leave_with_operand(frame, stack, popped)
}

/// LEAVE can select a smaller operand size than the stack address size.
/// The pop changes only the selected frame-register slice.
pub(super) fn leave_with_operand(
    frame: RegisterSlice,
    stack: RegisterSlice,
    popped: RegisterSlice,
) -> Vec<Effect> {
    let stack_bits = u16::from(stack.bits);
    let operand_bits = u16::from(popped.bits);
    let frame_pointer = Location::Register {
        slice: frame.clone(),
    };
    let saved = Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            address_bits: frame.bits,
            base: Some(frame),
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            absolute: None,
        }),
        bits: operand_bits,
    };
    vec![
        write(
            Location::Register { slice: stack },
            binary_constant(
                BinaryOp::Add,
                read(frame_pointer.clone()),
                u64::from(operand_bits / 8),
                stack_bits,
            ),
        ),
        write(Location::Register { slice: popped }, read(saved)),
    ]
}

fn lift_carry(instruction: &Instruction, op: BinaryOp, rule: FlagRule) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let right = value(instruction, 1, location_bits(&destination))?;
    Some(carry_arithmetic(destination, right, op, rule))
}

fn lift_exchange(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let first = location(instruction, 0)?;
    let second = location(instruction, 1)?;
    if location_bits(&first) != location_bits(&second) {
        return None;
    }
    match (&first, &second) {
        (Location::Register { slice: left }, Location::Register { slice: right }) => {
            Some(exchange_registers(left.clone(), right.clone()))
        }
        (Location::Memory { .. }, Location::Memory { .. }) => None,
        // The memory form is atomic even without a LOCK prefix. Both
        // writes use the pre-instruction register and memory values.
        _ => Some(vec![
            write(first.clone(), read(second.clone())),
            write(second, read(first)),
        ]),
    }
}

fn lift_exchange_add(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let source = register_location(instruction, 1)?;
    let bits = location_bits(&destination);
    if location_bits(&source) != bits {
        return None;
    }
    let left = read(destination.clone());
    let right = read(source.clone());
    let sum = write(
        destination.clone(),
        binary(BinaryOp::Add, left.clone(), right.clone(), bits),
    );
    let flags = Effect::Flags {
        op: BinaryOp::Add,
        rule: FlagRule::X86Add,
        left: left.clone(),
        right,
        bits,
    };
    match (&destination, &source) {
        // The source receives the old destination first and the sum is
        // stored last, so one shared register ends up holding the sum.
        (Location::Register { slice: target }, Location::Register { slice: other })
            if target == other =>
        {
            Some(vec![sum, flags])
        }
        (Location::Register { slice: target }, Location::Register { slice: other })
            if target.root == other.root =>
        {
            None
        }
        _ => Some(vec![sum, write(source, left), flags]),
    }
}

fn lift_compare_exchange(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let bits = location_bits(&destination);
    let source = value(instruction, 1, bits)?;
    if let Location::Register { slice } = &destination {
        // A failed 32-bit register comparison has no documented effect on
        // the destination's upper half, and a destination that shares RAX
        // with the accumulator is modeled only when it is the accumulator.
        let accumulator = slice.root == "rax" && slice.low_bit == 0;
        if slice.bits == 32 || (slice.root == "rax" && !accumulator) {
            return None;
        }
    }
    Some(vec![Effect::X86CompareExchange {
        destination,
        source,
        bits,
        ia32: false,
    }])
}

fn extend_accumulator(source: Register, destination: Register) -> Option<Vec<Effect>> {
    Some(sign_extend_register(
        register_slice(source)?,
        register_slice(destination)?,
    ))
}

/// The count operand of a rotate or shift, and its masked value when it
/// is an immediate. A memory destination needs a nonzero immediate count:
/// the IR does not express a store that depends on the masked count.
fn rotate_count(
    instruction: &Instruction,
    operand: u32,
    destination: &Location,
    modulus: u64,
) -> Option<(Value, Option<u64>)> {
    let count = value(instruction, operand, 8)?;
    let constant = match &count {
        Value::Constant { value, .. } => Some(value % modulus),
        _ => None,
    };
    if matches!(destination, Location::Memory { .. }) && constant.is_none_or(|count| count == 0) {
        return None;
    }
    Some((count, constant))
}

fn count_modulus(bits: u16) -> u64 {
    if bits == 64 { 64 } else { 32 }
}

fn lift_rotate(instruction: &Instruction, op: BinaryOp) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let bits = location_bits(&destination);
    let (count, constant) = rotate_count(instruction, 1, &destination, count_modulus(bits))?;
    let left = read(destination.clone());
    // A register destination is written even at a zero count, which
    // clears the upper half of a 32-bit destination's root.
    let mut effects = vec![write(
        destination,
        binary(op, left.clone(), count.clone(), bits),
    )];
    if constant != Some(0) {
        effects.push(Effect::Flags {
            op,
            rule: FlagRule::X86Rotate,
            left,
            right: count,
            bits,
        });
    }
    Some(effects)
}

fn lift_rotate_carry(instruction: &Instruction, left: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let bits = location_bits(&destination);
    let (count, _) = rotate_count(instruction, 1, &destination, count_modulus(bits))?;
    Some(vec![Effect::X86RotateCarry {
        destination,
        count,
        left,
        bits,
    }])
}

fn lift_double_shift(instruction: &Instruction, left: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let destination = location(instruction, 0)?;
    let bits = location_bits(&destination);
    if !matches!(bits, 16 | 32 | 64) {
        return None;
    }
    let source = value(instruction, 1, bits)?;
    let (count, _) = rotate_count(instruction, 2, &destination, count_modulus(bits))?;
    Some(vec![Effect::X86DoubleShift {
        destination,
        source,
        count: Box::new(count),
        left,
        bits,
    }])
}

fn bmi_destination(instruction: &Instruction, operands: u32) -> Option<(Location, u16)> {
    if instruction.op_count() != operands {
        return None;
    }
    let destination = register_location(instruction, 0)?;
    let bits = location_bits(&destination);
    matches!(bits, 32 | 64).then_some((destination, bits))
}

fn lift_andn(instruction: &Instruction) -> Option<Vec<Effect>> {
    let (destination, bits) = bmi_destination(instruction, 3)?;
    let inverted = value(instruction, 1, bits)?;
    let source = value(instruction, 2, bits)?;
    let ones = u64::MAX >> (64 - bits);
    let result = binary(
        BinaryOp::And,
        binary_constant(BinaryOp::Xor, inverted.clone(), ones, bits),
        source.clone(),
        bits,
    );
    Some(vec![
        write(destination, result),
        Effect::Flags {
            op: BinaryOp::And,
            rule: FlagRule::X86Andn,
            left: inverted,
            right: source,
            bits,
        },
    ])
}

fn lift_lowest_set(instruction: &Instruction, rule: FlagRule) -> Option<Vec<Effect>> {
    let (destination, bits) = bmi_destination(instruction, 2)?;
    let source = value(instruction, 1, bits)?;
    let zero = Value::Constant { value: 0, bits };
    let below = binary_constant(BinaryOp::Subtract, source.clone(), 1, bits);
    let (op, result) = match rule {
        FlagRule::X86Blsi => (
            BinaryOp::And,
            binary(
                BinaryOp::And,
                binary(BinaryOp::Subtract, zero.clone(), source.clone(), bits),
                source.clone(),
                bits,
            ),
        ),
        FlagRule::X86Blsr => (
            BinaryOp::And,
            binary(BinaryOp::And, below, source.clone(), bits),
        ),
        FlagRule::X86Blsmsk => (
            BinaryOp::Xor,
            binary(BinaryOp::Xor, below, source.clone(), bits),
        ),
        _ => return None,
    };
    Some(vec![
        write(destination, result),
        Effect::Flags {
            op,
            rule,
            left: source,
            right: zero,
            bits,
        },
    ])
}

fn lift_bit_field(instruction: &Instruction, op: BinaryOp, rule: FlagRule) -> Option<Vec<Effect>> {
    let (destination, bits) = bmi_destination(instruction, 3)?;
    let source = value(instruction, 1, bits)?;
    let control = match register_location(instruction, 2)? {
        control if location_bits(&control) == bits => read(control),
        _ => return None,
    };
    Some(vec![
        write(
            destination,
            binary(op, source.clone(), control.clone(), bits),
        ),
        Effect::Flags {
            op,
            rule,
            left: source,
            right: control,
            bits,
        },
    ])
}

fn lift_parallel_bits(instruction: &Instruction, op: BinaryOp) -> Option<Vec<Effect>> {
    let (destination, bits) = bmi_destination(instruction, 3)?;
    let source = value(instruction, 1, bits)?;
    let mask = value(instruction, 2, bits)?;
    Some(vec![write(destination, binary(op, source, mask, bits))])
}

fn lift_rorx(instruction: &Instruction) -> Option<Vec<Effect>> {
    let (destination, bits) = bmi_destination(instruction, 3)?;
    let source = value(instruction, 1, bits)?;
    if instruction.op2_kind() != OpKind::Immediate8 {
        return None;
    }
    let count = Value::Constant {
        value: u64::from(instruction.immediate8()) & u64::from(bits - 1),
        bits: 8,
    };
    Some(vec![write(
        destination,
        binary(BinaryOp::RotateRight, source, count, bits),
    )])
}

fn lift_mulx(instruction: &Instruction) -> Option<Vec<Effect>> {
    let (high, bits) = bmi_destination(instruction, 3)?;
    let low = register_location(instruction, 1)?;
    if location_bits(&low) != bits {
        return None;
    }
    let source = value(instruction, 2, bits)?;
    let implicit = read(Location::Register {
        slice: register_slice(if bits == 64 {
            Register::RDX
        } else {
            Register::EDX
        })?,
    });
    let (Location::Register { slice: high_slice }, Location::Register { slice: low_slice }) =
        (&high, &low)
    else {
        return None;
    };
    let same_register = high_slice.root == low_slice.root;
    let high_write = if bits == 64 {
        write(
            high.clone(),
            Value::MultiplyHigh {
                left: Box::new(implicit.clone()),
                right: Box::new(source.clone()),
                signed: false,
            },
        )
    } else {
        // The zero-extended 32-bit operands have a 64-bit product. Its
        // upper half, written to the whole root, equals the zero-extended
        // 32-bit destination write.
        let product = binary(BinaryOp::Multiply, implicit.clone(), source.clone(), 64);
        Effect::Write {
            destination: Location::Register {
                slice: RegisterSlice {
                    root: high_slice.root.clone(),
                    low_bit: 0,
                    bits: 64,
                },
            },
            value: binary_constant(BinaryOp::ShiftRight, product, 32, 64),
            zero_extend_upper: false,
        }
    };
    if same_register {
        // With identical destinations the register holds the high half.
        return Some(vec![high_write]);
    }
    Some(vec![
        high_write,
        write(low, binary(BinaryOp::Multiply, implicit, source, bits)),
    ])
}

fn lift_count_branch(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 1 || !is_near_branch(instruction.op0_kind()) {
        return None;
    }
    let (counter, decrement, zero_flag) = match instruction.code() {
        Code::Jrcxz_rel8_64 => (Register::RCX, false, None),
        Code::Jecxz_rel8_64 => (Register::ECX, false, None),
        Code::Loop_rel8_64_RCX => (Register::RCX, true, None),
        Code::Loope_rel8_64_RCX => (Register::RCX, true, Some(true)),
        Code::Loopne_rel8_64_RCX => (Register::RCX, true, Some(false)),
        _ => return None,
    };
    let counter = register_slice(counter)?;
    let mut effects = Vec::with_capacity(2);
    if decrement {
        let register = Location::Register {
            slice: counter.clone(),
        };
        effects.push(write(
            register.clone(),
            binary_constant(BinaryOp::Subtract, read(register), 1, 64),
        ));
    }
    effects.push(Effect::X86CountBranch {
        target: instruction.near_branch_target(),
        counter,
        decrement,
        zero_flag,
    });
    Some(effects)
}

/// The reason recorded with the syscall bound. It states that the bound is
/// inferred from kernel conventions rather than decoded.
const SYSCALL_BOUND_REASON: &str = "system call results are defined by the operating system; \
     the listed state assumes a Linux, BSD or Windows x86-64 kernel";

fn lift_syscall() -> (LiftStatus, Vec<Effect>) {
    // The union of the registers that the Linux, BSD and Windows x86-64
    // system call conventions leave undefined at the continuation. RCX and
    // R11 are overwritten by the instruction itself. A system call can also
    // install new FS and GS bases (arch_prctl, set_thread_area). The bound
    // is an assumption about the kernel, not a decoded fact, and it assumes
    // the thread continues on the same stack.
    let mut registers: Vec<String> = ["r10", "r11", "r8", "r9", "rax", "rcx", "rdx"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    registers.extend((0..6).map(|index| format!("xmm{index}")));
    (
        LiftStatus::Partial,
        vec![
            Effect::X86System {
                op: X86SystemOp::Syscall,
            },
            Effect::BoundedOpaque {
                reason: SYSCALL_BOUND_REASON.to_owned(),
                registers,
                segment_bases: vec!["fs".to_owned(), "gs".to_owned()],
                flags: true,
                direction_flag: true,
                memory: true,
            },
        ],
    )
}

pub(super) fn string_operation(code: Code) -> Option<(X86StringOp, u16)> {
    use Code::*;
    use X86StringOp::*;
    Some(match code {
        Movsb_m8_m8 => (Move, 8),
        Movsw_m16_m16 => (Move, 16),
        Movsd_m32_m32 => (Move, 32),
        Movsq_m64_m64 => (Move, 64),
        Stosb_m8_AL => (Store, 8),
        Stosw_m16_AX => (Store, 16),
        Stosd_m32_EAX => (Store, 32),
        Stosq_m64_RAX => (Store, 64),
        Lodsb_AL_m8 => (Load, 8),
        Lodsw_AX_m16 => (Load, 16),
        Lodsd_EAX_m32 => (Load, 32),
        Lodsq_RAX_m64 => (Load, 64),
        Cmpsb_m8_m8 => (Compare, 8),
        Cmpsw_m16_m16 => (Compare, 16),
        Cmpsd_m32_m32 => (Compare, 32),
        Cmpsq_m64_m64 => (Compare, 64),
        Scasb_AL_m8 => (Scan, 8),
        Scasw_AX_m16 => (Scan, 16),
        Scasd_EAX_m32 => (Scan, 32),
        Scasq_RAX_m64 => (Scan, 64),
        _ => return None,
    })
}

/// With `ia32`, of 32-bit code.
pub(super) fn lift_string(
    instruction: &Instruction,
    op: X86StringOp,
    element_bits: u16,
    ia32: bool,
) -> Option<Effect> {
    // Only the index registers of the code's own width and flat segments
    // are modeled.
    for operand in 0..instruction.op_count() {
        let modeled = match instruction.op_kind(operand) {
            OpKind::Register => true,
            OpKind::MemorySegRSI | OpKind::MemoryESRDI => !ia32,
            OpKind::MemorySegESI | OpKind::MemoryESEDI => ia32,
            _ => false,
        };
        if !modeled {
            return None;
        }
    }
    if op.reads_source_index()
        && matches!(instruction.segment_prefix(), Register::FS | Register::GS)
    {
        return None;
    }
    if instruction.has_lock_prefix() {
        return None;
    }
    let repeat = match (instruction.has_rep_prefix(), instruction.has_repne_prefix()) {
        (false, false) => X86Repeat::None,
        (true, false) if op.compares() => X86Repeat::WhileEqual,
        (true, false) => X86Repeat::Count,
        (false, true) if op.compares() => X86Repeat::WhileNotEqual,
        // REPNE is reserved for moves, stores and loads.
        _ => return None,
    };
    Some(Effect::X86String {
        op,
        element_bits,
        repeat,
        ia32,
    })
}

/// Instructions whose effects the decoder's register information does not
/// bound: they restore or switch processor state wholesale, or, like
/// XABORT, leave the instruction stream although the decoder reports
/// plain fallthrough.
fn unbounded(mnemonic: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        mnemonic,
        Xabort
            | Xrstor
            | Xrstor64
            | Xrstors
            | Xrstors64
            | Fxrstor
            | Fxrstor64
            | Wrmsr
            | Wrmsrns
            | Wrmsrlist
            | Xsetbv
            | Vmcall
            | Vmmcall
            | Vmfunc
            | Vmlaunch
            | Vmresume
            | Vmrun
            | Vmgexit
            | Enclu
            | Encls
            | Enclv
            | Rsm
            | Tdcall
            | Seamcall
            | Seamret
            | Seamops
            | Uiret
            | Getsec
            | Skinit
            | Pconfig
    )
}

/// Instructions that can change memory contents without the decoder
/// reporting a memory write: the store is implicit or goes through
/// processor state rather than an operand.
fn writes_unreported_memory(instruction: &Instruction) -> bool {
    use Mnemonic::*;
    match instruction.mnemonic() {
        // CLZERO clears the cache line RAX addresses. SAVEPREVSSP and
        // SETSSBSY write shadow stack tokens. VMSAVE fills the VMCB that RAX
        // addresses. SENDUIPI updates a posted-interrupt descriptor. The
        // SEV-SNP instructions rewrite reverse-map entries. (MPX bound-table
        // stores do not occur: without the MPX decoder option they decode
        // as NOPs.)
        Clzero | Saveprevssp | Setssbsy | Vmsave | Senduipi | Rmpupdate | Rmpadjust | Psmash
        | Pvalidate => true,
        // A write to a paging control register can remap every address.
        Mov => {
            instruction.op0_kind() == OpKind::Register
                && matches!(
                    instruction.op0_register(),
                    Register::CR0 | Register::CR3 | Register::CR4
                )
        }
        _ => false,
    }
}

fn may_write(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

/// An opaque effect for a fallthrough instruction, limited to what the
/// decoder reports the instruction can write.
pub(super) fn bounded_opaque(instruction: &Instruction, reason: &str) -> (LiftStatus, Vec<Effect>) {
    if instruction.flow_control() != FlowControl::Next || unbounded(instruction.mnemonic()) {
        return unsupported(reason);
    }
    let mut factory = InstructionInfoFactory::new();
    let info = factory.info(instruction);
    let mut registers = BTreeSet::new();
    let mut segment_bases = BTreeSet::new();
    for used in info.used_registers() {
        if !may_write(used.access()) {
            continue;
        }
        let register = used.register();
        if let Some(slice) = register_slice(register) {
            registers.insert(String::from(slice.root));
        } else if register.is_vector_register() {
            // Only XMM0-XMM15 are tracked; their roots cover the low 128
            // bits, which VZEROUPPER preserves.
            if register.number() < 16 && instruction.mnemonic() != Mnemonic::Vzeroupper {
                registers.insert(format!("xmm{}", register.number()));
            }
        } else if register == Register::FS {
            segment_bases.insert("fs".to_owned());
        } else if register == Register::GS {
            segment_bases.insert("gs".to_owned());
        }
    }
    match instruction.mnemonic() {
        Mnemonic::Wrfsbase => {
            segment_bases.insert("fs".to_owned());
        }
        Mnemonic::Wrgsbase | Mnemonic::Swapgs => {
            segment_bases.insert("gs".to_owned());
        }
        _ => {}
    }
    let memory = writes_unreported_memory(instruction)
        || info
            .used_memory()
            .iter()
            .any(|memory| may_write(memory.access()));
    let modified = instruction.rflags_modified();
    (
        LiftStatus::Opaque,
        vec![Effect::BoundedOpaque {
            reason: reason.to_owned(),
            registers: registers.into_iter().collect(),
            segment_bases: segment_bases.into_iter().collect(),
            flags: modified & ARITHMETIC_FLAGS != 0,
            direction_flag: modified & RflagsBits::DF != 0,
            memory,
        }],
    )
}

#[cfg(test)]
mod tests {
    //! Expected register, memory and flag values below are worked out by
    //! hand from the Intel SDM operation sections of each instruction.

    use super::super::x86_eval::{Flags, Machine};
    use super::super::{
        AARCH64_PACKED_FP_IR_SCHEMA_VERSION, ControlTarget, InstructionIr,
        X86_CORE_IR_SCHEMA_VERSION, lift_record_for_schema,
    };
    use super::*;
    use crate::analysis::InstructionRecord;

    const PRE_CORE: u32 = AARCH64_PACKED_FP_IR_SCHEMA_VERSION;

    fn lift_at(bytes: &[u8], schema_version: u32) -> InstructionIr {
        let record = InstructionRecord {
            address: 0x1000,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: Default::default(),
            successors: smallvec::SmallVec::new(),
            jump_table: None,
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        lift_record_for_schema(&record, schema_version)
    }

    fn lift(bytes: &[u8]) -> InstructionIr {
        lift_at(bytes, X86_CORE_IR_SCHEMA_VERSION)
    }

    fn exact(bytes: &[u8]) -> Vec<Effect> {
        let ir = lift(bytes);
        assert_eq!(
            ir.status,
            LiftStatus::Exact,
            "{bytes:02x?}: {:?}",
            ir.effects
        );
        ir.effects
    }

    fn run(bytes: &[u8], mut machine: Machine) -> Machine {
        machine.run(&exact(bytes));
        machine
    }

    /// CF, PF, AF, ZF, SF and OF in that order: `1`, `0`, or `?` when undefined.
    fn flags(spec: &str) -> Flags {
        let bit = |index: usize| match spec.as_bytes()[index] {
            b'1' => Some(true),
            b'0' => Some(false),
            b'?' => None,
            other => panic!("bad flag {other}"),
        };
        assert_eq!(spec.len(), 6);
        Flags {
            cf: bit(0),
            pf: bit(1),
            af: bit(2),
            zf: bit(3),
            sf: bit(4),
            of: bit(5),
            df: Some(false),
        }
    }

    fn bounded(bytes: &[u8]) -> (Vec<String>, Vec<String>, bool, bool) {
        let ir = lift(bytes);
        assert_eq!(ir.status, LiftStatus::Opaque, "{bytes:02x?}");
        match ir.effects.as_slice() {
            [
                Effect::BoundedOpaque {
                    registers,
                    segment_bases,
                    flags,
                    memory,
                    ..
                },
            ] => (registers.clone(), segment_bases.clone(), *flags, *memory),
            other => panic!("{bytes:02x?}: {other:?}"),
        }
    }

    #[test]
    fn adc_adds_the_incoming_carry_and_reports_both_overflows() {
        // adc eax, ebx: 0xffffffff + 0 + 1 wraps to zero with a carry out.
        let machine = run(
            &[0x11, 0xd8],
            Machine::new(&[("rax", 0xaaaa_aaaa_ffff_ffff), ("rbx", 0)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("111100"));
        // 0x7fffffff + 0 + 1 overflows the signed range without a carry.
        let machine = run(
            &[0x11, 0xd8],
            Machine::new(&[("rax", 0x7fff_ffff), ("rbx", 0)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0x8000_0000);
        assert_eq!(machine.flags, flags("011011"));
        // adc al, 0xff with CF clear keeps the rest of RAX.
        let machine = run(
            &[0x14, 0xff],
            Machine::new(&[("rax", 0x1234_5600)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0x1234_56ff);
        assert_eq!(machine.flags, flags("010010"));
        // Both carries at once: 0xff + 0xff + 1 = 0x1ff.
        let machine = run(
            &[0x14, 0xff],
            Machine::new(&[("rax", 0xff)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0xff);
        assert_eq!(machine.flags, flags("111010"));
        assert_eq!(lift_at(&[0x11, 0xd8], PRE_CORE).status, LiftStatus::Opaque);
    }

    #[test]
    fn sbb_subtracts_the_incoming_borrow() {
        // sbb eax, ebx: 0 - 0 - 1 borrows through every bit.
        let machine = run(
            &[0x19, 0xd8],
            Machine::new(&[("rax", 0), ("rbx", 0)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0xffff_ffff);
        assert_eq!(machine.flags, flags("111010"));
        // 0x80000000 - 0 - 1 leaves the signed range.
        let machine = run(
            &[0x19, 0xd8],
            Machine::new(&[("rax", 0x8000_0000), ("rbx", 0)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0x7fff_ffff);
        assert_eq!(machine.flags, flags("011001"));
        // sbb rax, rax materializes the carry as 0 or -1.
        let borrow = run(
            &[0x48, 0x19, 0xc0],
            Machine::new(&[("rax", 77)]).with_flags(flags("100000")),
        );
        assert_eq!(borrow.register("rax"), u64::MAX);
        assert_eq!(borrow.flags, flags("111010"));
        let clear = run(
            &[0x48, 0x19, 0xc0],
            Machine::new(&[("rax", 77)]).with_flags(flags("000000")),
        );
        assert_eq!(clear.register("rax"), 0);
        assert_eq!(clear.flags, flags("010100"));
    }

    #[test]
    fn xchg_swaps_pre_instruction_values_at_every_operand_shape() {
        let before = flags("101010");
        // xchg rax, rbx
        let machine = run(
            &[0x48, 0x93],
            Machine::new(&[("rax", 1), ("rbx", 2)]).with_flags(before),
        );
        assert_eq!((machine.register("rax"), machine.register("rbx")), (2, 1));
        assert_eq!(machine.flags, before);
        // xchg ecx, ecx still clears the upper half of RCX.
        let machine = run(
            &[0x87, 0xc9],
            Machine::new(&[("rcx", 0xffff_ffff_0000_0001)]),
        );
        assert_eq!(machine.register("rcx"), 1);
        // xchg al, ah swaps the two bytes and keeps the rest of RAX.
        let machine = run(&[0x86, 0xe0], Machine::new(&[("rax", 0x1111_2233)]));
        assert_eq!(machine.register("rax"), 0x1111_3322);
        // xchg [rbx], eax
        let mut memory = Machine::new(&[("rax", 0xdead_beef_5566_7788), ("rbx", 0x4000)]);
        memory.store(0x4000, 32, 0x1122_3344);
        let machine = run(&[0x87, 0x03], memory);
        assert_eq!(machine.load(0x4000, 32), 0x5566_7788);
        assert_eq!(machine.register("rax"), 0x1122_3344);
        // xchg [rax], rax addresses memory with the old RAX.
        let mut aliased = Machine::new(&[("rax", 0x4000)]);
        aliased.store(0x4000, 64, 0x9999);
        let machine = run(&[0x48, 0x87, 0x00], aliased);
        assert_eq!(machine.load(0x4000, 64), 0x4000);
        assert_eq!(machine.register("rax"), 0x9999);
    }

    #[test]
    fn xadd_stores_the_sum_and_returns_the_old_destination() {
        // xadd eax, ebx
        let machine = run(
            &[0x0f, 0xc1, 0xd8],
            Machine::new(&[("rax", 0xffff_ffff), ("rbx", 1)]),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.register("rbx"), 0xffff_ffff);
        assert_eq!(machine.flags, flags("111100"));
        // xadd rax, rax: the sum is stored last.
        let machine = run(&[0x48, 0x0f, 0xc1, 0xc0], Machine::new(&[("rax", 3)]));
        assert_eq!(machine.register("rax"), 6);
        assert_eq!(machine.flags, flags("010000"));
        // lock xadd [rdi], eax: 0x7fffffff + 1 overflows.
        let mut memory = Machine::new(&[("rax", 1), ("rdi", 0x5000)]);
        memory.store(0x5000, 32, 0x7fff_ffff);
        let effects = exact(&[0xf0, 0x0f, 0xc1, 0x07]);
        assert_eq!(effects[0], Effect::X86Lock);
        memory.run(&effects);
        assert_eq!(memory.load(0x5000, 32), 0x8000_0000);
        assert_eq!(memory.register("rax"), 0x7fff_ffff);
        assert_eq!(memory.flags, flags("011011"));
        // xadd al, ah would need two partial writes of one root.
        assert_eq!(lift(&[0x0f, 0xc0, 0xe0]).status, LiftStatus::Opaque);
    }

    #[test]
    fn cmpxchg_stores_on_equal_and_loads_the_accumulator_otherwise() {
        // cmpxchg [rdi], ecx with EAX equal to the destination.
        let mut equal =
            Machine::new(&[("rax", 0xaaaa_aaaa_0000_0005), ("rcx", 9), ("rdi", 0x6000)])
                .with_flags(flags("101011"));
        equal.store(0x6000, 32, 5);
        let equal = run(&[0x0f, 0xb1, 0x0f], equal);
        assert_eq!(equal.load(0x6000, 32), 9);
        assert_eq!(equal.register("rax"), 0xaaaa_aaaa_0000_0005);
        assert_eq!(equal.flags, flags("010100"));
        // Not equal: 5 - 7 borrows, EAX loads the destination and RAX's
        // upper half is cleared.
        let mut different =
            Machine::new(&[("rax", 0xaaaa_aaaa_0000_0005), ("rcx", 9), ("rdi", 0x6000)]);
        different.store(0x6000, 32, 7);
        let different = run(&[0x0f, 0xb1, 0x0f], different);
        assert_eq!(different.load(0x6000, 32), 7);
        assert_eq!(different.register("rax"), 7);
        assert_eq!(different.register("rcx"), 9);
        assert_eq!(different.flags, flags("101010"));
        // cmpxchg bl, cl: 0x10 - 0x20 = 0xf0; AL loads BL, upper RAX kept.
        let bytes = run(
            &[0x0f, 0xb0, 0xcb],
            Machine::new(&[("rax", 0x7700_0010), ("rbx", 0x20), ("rcx", 0x55)]),
        );
        assert_eq!(bytes.register("rax"), 0x7700_0020);
        assert_eq!(bytes.register("rbx"), 0x20);
        assert_eq!(bytes.flags, flags("110010"));
        // cmpxchg rax, rcx compares RAX with itself and always stores.
        let own = run(
            &[0x48, 0x0f, 0xb1, 0xc8],
            Machine::new(&[("rax", 4), ("rcx", 11)]),
        );
        assert_eq!(own.register("rax"), 11);
        assert_eq!(own.flags, flags("010100"));
        // lock cmpxchg [rdi], rcx
        let locked = exact(&[0xf0, 0x48, 0x0f, 0xb1, 0x0f]);
        assert_eq!(locked[0], Effect::X86Lock);
        assert!(matches!(
            &locked[1],
            Effect::X86CompareExchange { bits: 64, .. }
        ));
        // A failed 32-bit register comparison has no modeled upper half.
        let (registers, _, changes_flags, memory) = bounded(&[0x0f, 0xb1, 0xcb]);
        assert_eq!(registers, ["rax", "rbx"]);
        assert!(changes_flags && !memory);
    }

    #[test]
    fn leave_restores_the_frame_from_the_old_frame_pointer() {
        let mut machine = Machine::new(&[("rbp", 0x2000), ("rsp", 0x1f00)]);
        machine.store(0x2000, 64, 0x1122_3344_5566_7788);
        let machine = run(&[0xc9], machine);
        assert_eq!(machine.register("rsp"), 0x2008);
        assert_eq!(machine.register("rbp"), 0x1122_3344_5566_7788);
        // Schema-only lifting retains the historical opaque 16-bit form.
        assert_eq!(lift(&[0x66, 0xc9]).status, LiftStatus::Opaque);
        assert_eq!(lift_at(&[0xc9], PRE_CORE).status, LiftStatus::Opaque);
    }

    #[test]
    fn leavew_changes_only_bp_and_advances_at_the_stack_width() {
        use super::super::{I386_IR_SCHEMA_VERSION, lift_record_with_leavew, x86_32_ir};

        let record = |bytes: &[u8]| InstructionRecord {
            address: 0x1000,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            jump_table: None,
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        let word = record(&[0x66, 0xc9]);
        let native = record(&[0xc9]);
        for (lift, bp, sp, near_wrap) in [
            (
                (|record, enabled| {
                    lift_record_with_leavew(record, X86_CORE_IR_SCHEMA_VERSION, enabled)
                }) as fn(&InstructionRecord, bool) -> InstructionIr,
                "rbp",
                "rsp",
                u64::MAX - 1,
            ),
            (
                |record, enabled| {
                    x86_32_ir::lift_record_with_layers(
                        record,
                        I386_IR_SCHEMA_VERSION,
                        x86_32_ir::Layers {
                            leavew: enabled,
                            ..x86_32_ir::Layers::default()
                        },
                    )
                },
                "ebp",
                "esp",
                u64::from(u32::MAX) - 1,
            ),
        ] {
            assert_eq!(lift(&word, false).status, LiftStatus::Opaque);
            assert_eq!(lift(&native, true).effects, lift(&native, false).effects);
            let lifted = lift(&word, true);
            assert_eq!(lifted.status, LiftStatus::Exact);
            for (old_bp, next_sp) in [(0x1234_5670, 0x1234_5672), (near_wrap, 0)] {
                let mut machine = Machine::new(&[(bp, old_bp), (sp, 0x1000)]);
                let initial_flags = flags("101010");
                machine.flags = initial_flags;
                machine.store(old_bp, 16, 0xabcd);
                machine.store(0x1000, 16, 0xdcba);
                machine.run(&lifted.effects);
                assert_eq!(machine.flags, initial_flags);
                assert_eq!(machine.register(bp), old_bp & !0xffff | 0xabcd);
                assert_eq!(machine.register(sp), next_sp);
            }
        }
    }

    #[test]
    fn accumulator_sign_extensions_write_the_documented_widths() {
        // cbw: AL 0x80 becomes AX 0xff80; the rest of RAX is preserved.
        let machine = run(
            &[0x66, 0x98],
            Machine::new(&[("rax", 0xffff_ffff_ffff_1280)]),
        );
        assert_eq!(machine.register("rax"), 0xffff_ffff_ffff_ff80);
        // cwde: AX 0x8000 becomes EAX 0xffff8000 and clears the upper half.
        let machine = run(&[0x98], Machine::new(&[("rax", 0xffff_ffff_0000_8000)]));
        assert_eq!(machine.register("rax"), 0xffff_8000);
        // cdqe: EAX 0x80000000 becomes a negative RAX.
        let machine = run(&[0x48, 0x98], Machine::new(&[("rax", 0x8000_0000)]));
        assert_eq!(machine.register("rax"), 0xffff_ffff_8000_0000);
        let machine = run(
            &[0x48, 0x98],
            Machine::new(&[("rax", 0xffff_ffff_7fff_ffff)]),
        );
        assert_eq!(machine.register("rax"), 0x7fff_ffff);
    }

    #[test]
    fn rol_and_ror_set_carry_and_single_bit_overflow_only() {
        // rol al, 1: 0x81 -> 0x03, CF = LSB = 1, OF = MSB xor CF = 1.
        let machine = run(
            &[0xd0, 0xc0],
            Machine::new(&[("rax", 0x81)]).with_flags(flags("011110")),
        );
        assert_eq!(machine.register("rax"), 0x03);
        assert_eq!(machine.flags, flags("111111"));
        // ror al, 1: 0x01 -> 0x80, CF = MSB = 1, OF = top two bits differ.
        let machine = run(
            &[0xd0, 0xc8],
            Machine::new(&[("rax", 0x01)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0x80);
        assert_eq!(machine.flags, flags("100001"));
        // rol eax, 4: OF is undefined for a multi-bit rotate.
        let machine = run(
            &[0xc1, 0xc0, 0x04],
            Machine::new(&[("rax", 0xf000_0001)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0x1f);
        assert_eq!(machine.flags, flags("10000?"));
        // rol al, cl with CL = 8: the value is unchanged, yet the masked
        // count is nonzero so CF takes the low bit and OF is undefined.
        let machine = run(
            &[0xd2, 0xc0],
            Machine::new(&[("rax", 0x81), ("rcx", 8)]).with_flags(flags("011110")),
        );
        assert_eq!(machine.register("rax"), 0x81);
        assert_eq!(machine.flags, flags("11111?"));
        // CL = 32 masks to zero: nothing changes.
        let machine = run(
            &[0xd2, 0xc0],
            Machine::new(&[("rax", 0x81), ("rcx", 32)]).with_flags(flags("011110")),
        );
        assert_eq!(machine.register("rax"), 0x81);
        assert_eq!(machine.flags, flags("011110"));
        // ror eax, cl with CL = 33 rotates by one and clears upper RAX.
        let machine = run(
            &[0xd3, 0xc8],
            Machine::new(&[("rax", 0xffff_ffff_0000_0001), ("rcx", 33)]),
        );
        assert_eq!(machine.register("rax"), 0x8000_0000);
        assert_eq!(machine.flags, flags("100001"));
        // rol rax, cl: 64 masks to zero and 65 to one.
        let machine = run(
            &[0x48, 0xd3, 0xc0],
            Machine::new(&[("rax", 1 << 63), ("rcx", 64)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 1 << 63);
        assert_eq!(machine.flags, flags("000000"));
        let machine = run(
            &[0x48, 0xd3, 0xc0],
            Machine::new(&[("rax", 1 << 63), ("rcx", 65)]),
        );
        assert_eq!(machine.register("rax"), 1);
        assert_eq!(machine.flags, flags("100001"));
        // rol eax, 0 only clears the upper half of RAX.
        let effects = exact(&[0xc1, 0xc0, 0x00]);
        assert!(matches!(effects.as_slice(), [Effect::Write { .. }]));
        let mut machine = Machine::new(&[("rax", 0xffff_ffff_0000_0001)]);
        machine.run(&effects);
        assert_eq!(machine.register("rax"), 1);
        // A memory rotate needs a nonzero immediate count.
        assert_eq!(lift(&[0xd3, 0x00]).status, LiftStatus::Opaque);
        let mut memory = Machine::new(&[("rax", 0x7000)]);
        memory.store(0x7000, 32, 0x8000_0001);
        let memory = run(&[0xc1, 0x00, 0x03], memory);
        assert_eq!(memory.load(0x7000, 32), 0x0000_000c);
    }

    #[test]
    fn rcl_and_rcr_rotate_through_carry_with_reduced_counts() {
        // rcl al, 1: 0x80 with CF=0 -> 0x00, CF=1, OF = MSB xor CF = 1.
        let machine = run(
            &[0xd0, 0xd0],
            Machine::new(&[("rax", 0x80)]).with_flags(flags("011110")),
        );
        assert_eq!(machine.register("rax"), 0x00);
        assert_eq!(machine.flags, flags("111111"));
        // rcr al, 1: 0x01 with CF=1 -> 0x80, CF=1, OF = old MSB xor old CF.
        let machine = run(
            &[0xd0, 0xd8],
            Machine::new(&[("rax", 0x01)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0x80);
        assert_eq!(machine.flags, flags("100001"));
        // rcl al, cl with CL = 9: nine steps of a nine-bit ring change
        // nothing, but the multi-bit count leaves OF undefined.
        let machine = run(
            &[0xd2, 0xd0],
            Machine::new(&[("rax", 0x80), ("rcx", 9)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0x80);
        assert_eq!(machine.flags, flags("00000?"));
        // CL = 10 is one effective step.
        let machine = run(
            &[0xd2, 0xd0],
            Machine::new(&[("rax", 0x80), ("rcx", 10)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0x00);
        assert_eq!(machine.flags, flags("10000?"));
        // rcr eax, 4: the low nibble moves into CF and bits 31:29.
        let machine = run(
            &[0xc1, 0xd8, 0x04],
            Machine::new(&[("rax", 0x0000_000f)]).with_flags(flags("000000")),
        );
        assert_eq!(machine.register("rax"), 0xe000_0000);
        assert_eq!(machine.flags, flags("10000?"));
        // rcl rax, cl with CL = 64 masks to zero and preserves the flags.
        let machine = run(
            &[0x48, 0xd3, 0xd0],
            Machine::new(&[("rax", 5), ("rcx", 64)]).with_flags(flags("111111")),
        );
        assert_eq!(machine.register("rax"), 5);
        assert_eq!(machine.flags, flags("111111"));
        // rcl ax, cl with CL = 17 is a full turn of the 17-bit ring.
        let machine = run(
            &[0x66, 0xd3, 0xd0],
            Machine::new(&[("rax", 0xabcd_1234), ("rcx", 17)]).with_flags(flags("100000")),
        );
        assert_eq!(machine.register("rax"), 0xabcd_1234);
        assert_eq!(machine.flags, flags("10000?"));
        // rcl eax, cl clears the upper half of RAX even at a zero count.
        let machine = run(
            &[0xd3, 0xd0],
            Machine::new(&[("rax", 0xffff_ffff_0000_0003), ("rcx", 0)]),
        );
        assert_eq!(machine.register("rax"), 3);
        assert_eq!(lift(&[0xd3, 0x10]).status, LiftStatus::Opaque); // rcl dword [rax], cl
    }

    #[test]
    fn double_shifts_fill_from_the_source_and_bound_their_counts() {
        // shld eax, ebx, 4
        let machine = run(
            &[0x0f, 0xa4, 0xd8, 0x04],
            Machine::new(&[("rax", 0x1234_5678), ("rbx", 0xabcd_ef01)]),
        );
        assert_eq!(machine.register("rax"), 0x2345_678a);
        assert_eq!(machine.flags, flags("10?00?"));
        // shrd eax, ebx, 4
        let machine = run(
            &[0x0f, 0xac, 0xd8, 0x04],
            Machine::new(&[("rax", 0x1234_5678), ("rbx", 0xabcd_ef01)]),
        );
        assert_eq!(machine.register("rax"), 0x1123_4567);
        assert_eq!(machine.flags, flags("10?00?"));
        // shld eax, ebx, 1 changes the sign, so OF is set.
        let machine = run(
            &[0x0f, 0xa4, 0xd8, 0x01],
            Machine::new(&[("rax", 0x4000_0000), ("rbx", 0x8000_0000)]),
        );
        assert_eq!(machine.register("rax"), 0x8000_0001);
        assert_eq!(machine.flags, flags("00?011"));
        // shld eax, ebx, cl with CL = 32 is a zero count.
        let machine = run(
            &[0x0f, 0xa5, 0xd8],
            Machine::new(&[("rax", 0x1234_5678), ("rbx", 1), ("rcx", 32)])
                .with_flags(flags("111111")),
        );
        assert_eq!(machine.register("rax"), 0x1234_5678);
        assert_eq!(machine.flags, flags("111111"));
        // shld ax, bx, cl with CL = 16 replaces AX with BX.
        let machine = run(
            &[0x66, 0x0f, 0xa5, 0xd8],
            Machine::new(&[("rax", 0x9999_8001), ("rbx", 0x1234), ("rcx", 16)]),
        );
        assert_eq!(machine.register("rax"), 0x9999_1234);
        assert_eq!(machine.flags, flags("10?00?"));
        // CL = 17 exceeds the operand width: result and flags are undefined.
        let machine = run(
            &[0x66, 0x0f, 0xa5, 0xd8],
            Machine::new(&[("rax", 0x8001), ("rbx", 0x1234), ("rcx", 17)]),
        );
        assert!(machine.undefined.contains("rax"));
        assert_eq!(machine.flags, flags("??????"));
        // shrd rax, rbx, 63
        let machine = run(
            &[0x48, 0x0f, 0xac, 0xd8, 0x3f],
            Machine::new(&[("rax", 0x8000_0000_0000_0001), ("rbx", 1)]),
        );
        assert_eq!(machine.register("rax"), 3);
        assert_eq!(machine.flags, flags("01?00?"));
        assert_eq!(lift(&[0x0f, 0xa5, 0x18]).status, LiftStatus::Opaque); // shld [rax], ebx, cl
    }

    #[test]
    fn bmi1_logic_matches_documented_results_and_flags() {
        let before = flags("111111");
        // andn eax, ebx, ecx = !ebx & ecx
        let machine = run(
            &[0xc4, 0xe2, 0x60, 0xf2, 0xc1],
            Machine::new(&[("rbx", 0x0f0f_0f0f), ("rcx", 0xffff_0000)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0xf0f0_0000);
        assert_eq!(machine.flags, flags("0??010"));
        let machine = run(
            &[0xc4, 0xe2, 0x60, 0xf2, 0xc1],
            Machine::new(&[("rbx", 0xffff_ffff), ("rcx", 0xffff_0000)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("0??100"));
        // blsi eax, ecx isolates the lowest set bit; CF = source nonzero.
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xd9],
            Machine::new(&[("rcx", 0x50)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0x10);
        assert_eq!(machine.flags, flags("1??000"));
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xd9],
            Machine::new(&[("rcx", 0)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("0??100"));
        // blsr eax, ecx clears the lowest set bit; CF = source zero.
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xc9],
            Machine::new(&[("rcx", 0x50)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0x40);
        assert_eq!(machine.flags, flags("0??000"));
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xc9],
            Machine::new(&[("rcx", 0)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("1??100"));
        // blsr rax, rcx at 64 bits
        let machine = run(
            &[0xc4, 0xe2, 0xf8, 0xf3, 0xc9],
            Machine::new(&[("rcx", 1 << 63)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("0??100"));
        // blsmsk eax, ecx masks up to the lowest set bit; ZF always clears.
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xd1],
            Machine::new(&[("rcx", 0x50)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0x1f);
        assert_eq!(machine.flags, flags("0??000"));
        let machine = run(
            &[0xc4, 0xe2, 0x78, 0xf3, 0xd1],
            Machine::new(&[("rcx", 0)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0xffff_ffff);
        assert_eq!(machine.flags, flags("1??010"));
    }

    #[test]
    fn bextr_and_bzhi_follow_start_length_and_index_limits() {
        let before = flags("111111");
        let bextr = |control: u64| {
            run(
                &[0xc4, 0xe2, 0x60, 0xf7, 0xc1], // bextr eax, ecx, ebx
                Machine::new(&[("rcx", 0x1234_5678), ("rbx", control)]).with_flags(before),
            )
        };
        // start 4, length 8
        let machine = bextr(0x0804);
        assert_eq!(machine.register("rax"), 0x67);
        assert_eq!(machine.flags, flags("0??0?0"));
        // A start at the operand width extracts nothing.
        let machine = bextr(0x0820);
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("0??1?0"));
        // A zero length extracts nothing.
        assert_eq!(bextr(0x0004).register("rax"), 0);
        // start 28, length 8 reads past the top: only four bits remain.
        assert_eq!(bextr(0x081c).register("rax"), 0x1);
        let bzhi = |index: u64| {
            run(
                &[0xc4, 0xe2, 0x60, 0xf5, 0xc1], // bzhi eax, ecx, ebx
                Machine::new(&[("rcx", 0xffff_ffff), ("rbx", index)]).with_flags(before),
            )
        };
        let machine = bzhi(8);
        assert_eq!(machine.register("rax"), 0xff);
        assert_eq!(machine.flags, flags("0??000"));
        // An index of 32 keeps every bit and sets CF.
        let machine = bzhi(32);
        assert_eq!(machine.register("rax"), 0xffff_ffff);
        assert_eq!(machine.flags, flags("1??010"));
        let machine = bzhi(0);
        assert_eq!(machine.register("rax"), 0);
        assert_eq!(machine.flags, flags("0??100"));
        // Only the low index byte counts: 0x100 is index zero.
        assert_eq!(bzhi(0x100).register("rax"), 0);
    }

    #[test]
    fn bmi2_bit_moves_and_multiply_leave_flags_untouched() {
        let before = flags("101010");
        // pdep eax, ebx, ecx
        let machine = run(
            &[0xc4, 0xe2, 0x63, 0xf5, 0xc1],
            Machine::new(&[("rbx", 0b1011), ("rcx", 0xf0f0)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0xb0);
        assert_eq!(machine.flags, before);
        // pext eax, ebx, ecx
        let machine = run(
            &[0xc4, 0xe2, 0x62, 0xf5, 0xc1],
            Machine::new(&[("rbx", 0x1234_5678), ("rcx", 0xf0f0)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0x57);
        assert_eq!(machine.flags, before);
        // rorx eax, ecx, 4 and the same count with ignored high bits
        for count in [0x04, 0x24] {
            let machine = run(
                &[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, count],
                Machine::new(&[("rcx", 0x1234_5678), ("rax", u64::MAX)]).with_flags(before),
            );
            assert_eq!(machine.register("rax"), 0x8123_4567);
            assert_eq!(machine.flags, before);
        }
        // mulx eax, ebx, ecx: EDX * ECX = 0xfffffffe_00000001
        let machine = run(
            &[0xc4, 0xe2, 0x63, 0xf6, 0xc1],
            Machine::new(&[
                ("rdx", 0xffff_ffff),
                ("rcx", 0xffff_ffff),
                ("rax", u64::MAX),
                ("rbx", u64::MAX),
            ])
            .with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0xffff_fffe);
        assert_eq!(machine.register("rbx"), 1);
        assert_eq!(machine.flags, before);
        // mulx rax, rbx, rcx: 2^63 * 4 = 2^65
        let machine = run(
            &[0xc4, 0xe2, 0xe3, 0xf6, 0xc1],
            Machine::new(&[("rdx", 1 << 63), ("rcx", 4)]),
        );
        assert_eq!(machine.register("rax"), 2);
        assert_eq!(machine.register("rbx"), 0);
        // mulx eax, eax, ecx keeps the high half.
        let machine = run(
            &[0xc4, 0xe2, 0x7b, 0xf6, 0xc1],
            Machine::new(&[("rdx", 0xffff_ffff), ("rcx", 0xffff_ffff)]),
        );
        assert_eq!(machine.register("rax"), 0xffff_fffe);
    }

    #[test]
    fn flag_instructions_change_only_their_flag() {
        let before = flags("011011");
        let carry = |bytes: &[u8], machine: Machine| run(bytes, machine).flags;
        assert_eq!(
            carry(&[0xf9], Machine::new(&[]).with_flags(before)),
            flags("111011")
        ); // stc
        assert_eq!(
            carry(&[0xf8], Machine::new(&[]).with_flags(flags("111011"))),
            before
        ); // clc
        assert_eq!(
            carry(&[0xf5], Machine::new(&[]).with_flags(before)),
            flags("111011")
        ); // cmc
        assert_eq!(
            carry(&[0xf5], Machine::new(&[]).with_flags(flags("111011"))),
            before
        );
        let direction = run(&[0xfd], Machine::new(&[]).with_flags(before)).flags; // std
        assert_eq!(
            direction,
            Flags {
                df: Some(true),
                ..before
            }
        );
        let cleared = run(&[0xfc], Machine::new(&[]).with_flags(direction)).flags; // cld
        assert_eq!(cleared, before);
    }

    #[test]
    fn lahf_and_sahf_use_the_documented_bit_layout() {
        // CF=1 PF=0 AF=1 ZF=0 SF=1: AH = 1001_0011 with reserved bit 1 set.
        let before = flags("101011");
        let machine = run(
            &[0x9f],
            Machine::new(&[("rax", 0xffff_ffff_ffff_00ff)]).with_flags(before),
        );
        assert_eq!(machine.register("rax"), 0xffff_ffff_ffff_93ff);
        assert_eq!(machine.flags, before);
        // sahf with AH = 0xd5 sets SF, ZF, AF, PF and CF; OF is preserved.
        let machine = run(
            &[0x9e],
            Machine::new(&[("rax", 0xd500)]).with_flags(flags("000001")),
        );
        assert_eq!(machine.flags, flags("111111"));
        let machine = run(
            &[0x9e],
            Machine::new(&[("rax", 0x00ff)]).with_flags(flags("111111")),
        );
        assert_eq!(machine.flags, flags("000001"));
    }

    #[test]
    fn counted_branches_test_rcx_and_zf_without_changing_flags() {
        let step = |bytes: &[u8], rcx: u64, state: Flags| {
            let mut machine = Machine::new(&[("rcx", rcx)]).with_flags(state);
            let taken = machine.run(&exact(bytes));
            assert_eq!(machine.flags, state);
            (machine.register("rcx"), taken)
        };
        let clear = flags("000000");
        let zero = flags("000100");
        // jrcxz +0x10 from 0x1000
        assert_eq!(step(&[0xe3, 0x10], 0, clear), (0, Some(0x1012)));
        assert_eq!(step(&[0xe3, 0x10], 1 << 32, clear), (1 << 32, None));
        // jecxz reads only ECX
        assert_eq!(
            step(&[0x67, 0xe3, 0x10], 1 << 32, clear),
            (1 << 32, Some(0x1013))
        );
        // loop -2 targets itself
        assert_eq!(step(&[0xe2, 0xfe], 2, clear), (1, Some(0x1000)));
        assert_eq!(step(&[0xe2, 0xfe], 1, clear), (0, None));
        assert_eq!(step(&[0xe2, 0xfe], 0, clear), (u64::MAX, Some(0x1000)));
        // loope needs ZF set, loopne needs it clear; both always decrement.
        assert_eq!(step(&[0xe1, 0xfe], 2, zero), (1, Some(0x1000)));
        assert_eq!(step(&[0xe1, 0xfe], 2, clear), (1, None));
        assert_eq!(step(&[0xe1, 0xfe], 1, zero), (0, None));
        assert_eq!(step(&[0xe0, 0xfe], 2, clear), (1, Some(0x1000)));
        assert_eq!(step(&[0xe0, 0xfe], 2, zero), (1, None));
        // The ECX-counted loop and every pre-core form stay opaque.
        assert_eq!(lift(&[0x67, 0xe2, 0xfe]).status, LiftStatus::Opaque);
        assert_eq!(lift_at(&[0xe3, 0x10], PRE_CORE).status, LiftStatus::Opaque);
    }

    #[test]
    fn system_instructions_have_explicit_effects() {
        for (bytes, op) in [
            (&[0xcc][..], X86SystemOp::Breakpoint),
            (&[0x0f, 0x0b], X86SystemOp::UndefinedOpcode),
            (&[0x0f, 0xa2], X86SystemOp::Cpuid),
            (&[0x0f, 0x31], X86SystemOp::Rdtsc),
            (&[0xf4], X86SystemOp::Halt),
        ] {
            assert_eq!(exact(bytes), [Effect::X86System { op }]);
            assert_eq!(lift_at(bytes, PRE_CORE).status, LiftStatus::Opaque);
        }
        let syscall = lift(&[0x0f, 0x05]);
        assert_eq!(syscall.status, LiftStatus::Partial);
        let [
            Effect::X86System {
                op: X86SystemOp::Syscall,
            },
            Effect::BoundedOpaque {
                registers,
                segment_bases,
                flags: true,
                memory: true,
                ..
            },
        ] = syscall.effects.as_slice()
        else {
            panic!("{:?}", syscall.effects);
        };
        // RCX and R11 are overwritten by the instruction itself. The stack
        // pointer and callee-saved registers are never in the bound.
        for root in ["rax", "rcx", "r11"] {
            assert!(registers.iter().any(|register| register == root));
        }
        for root in ["rsp", "rbp", "rbx", "r12", "r13", "r14", "r15"] {
            assert!(!registers.iter().any(|register| register == root));
        }
        // arch_prctl and set_thread_area change the FS and GS bases.
        assert_eq!(segment_bases, &["fs", "gs"]);
        // The bound is labelled as an assumption about the kernel.
        assert!(matches!(
            &syscall.effects[1],
            Effect::BoundedOpaque { reason, direction_flag: true, .. }
                if reason.contains("assumes a Linux, BSD or Windows x86-64 kernel")
        ));
    }

    #[test]
    fn rep_movs_and_stos_run_to_completion_in_either_direction() {
        // rep movsb forward
        let mut machine = Machine::new(&[("rsi", 0x100), ("rdi", 0x200), ("rcx", 3)]);
        for (offset, byte) in [1u8, 2, 3].into_iter().enumerate() {
            machine.store(0x100 + offset as u64, 8, u64::from(byte));
        }
        let machine = run(&[0xf3, 0xa4], machine);
        assert_eq!(machine.load(0x200, 32), 0x0003_0201);
        assert_eq!(
            (
                machine.register("rsi"),
                machine.register("rdi"),
                machine.register("rcx")
            ),
            (0x103, 0x203, 0)
        );
        // An overlapping forward copy propagates the first byte.
        let mut overlap = Machine::new(&[("rsi", 0x100), ("rdi", 0x101), ("rcx", 3)]);
        overlap.store(0x100, 8, 0xaa);
        let overlap = run(&[0xf3, 0xa4], overlap);
        assert_eq!(overlap.load(0x100, 32), 0xaaaa_aaaa);
        // DF set copies downward.
        let mut backward =
            Machine::new(&[("rsi", 0x102), ("rdi", 0x202), ("rcx", 3)]).with_flags(Flags {
                df: Some(true),
                ..Flags::clear()
            });
        backward.store(0x100, 32, 0x0033_2211);
        let backward = run(&[0xf3, 0xa4], backward);
        assert_eq!(backward.load(0x200, 32), 0x0033_2211);
        assert_eq!(
            (backward.register("rsi"), backward.register("rdi")),
            (0xff, 0x1ff)
        );
        // A zero count does nothing.
        let idle = run(
            &[0xf3, 0xa4],
            Machine::new(&[("rsi", 0x100), ("rdi", 0x200), ("rcx", 0)]),
        );
        assert_eq!((idle.register("rsi"), idle.register("rdi")), (0x100, 0x200));
        assert!(idle.memory.is_empty());
        // rep stosq
        let machine = run(
            &[0xf3, 0x48, 0xab],
            Machine::new(&[("rax", 0x1122_3344_5566_7788), ("rdi", 0x300), ("rcx", 2)]),
        );
        assert_eq!(machine.load(0x300, 64), 0x1122_3344_5566_7788);
        assert_eq!(machine.load(0x308, 64), 0x1122_3344_5566_7788);
        assert_eq!(
            (machine.register("rdi"), machine.register("rcx")),
            (0x310, 0)
        );
        // stosd and movsq without a prefix run once and leave RCX alone.
        let machine = run(
            &[0xab],
            Machine::new(&[("rax", 0xdead_beef), ("rdi", 0x400), ("rcx", 9)]),
        );
        assert_eq!(machine.load(0x400, 32), 0xdead_beef);
        assert_eq!(
            (machine.register("rdi"), machine.register("rcx")),
            (0x404, 9)
        );
        let mut single = Machine::new(&[("rsi", 0x500), ("rdi", 0x600)]);
        single.store(0x500, 64, 0x0102_0304_0506_0708);
        let single = run(&[0x48, 0xa5], single);
        assert_eq!(single.load(0x600, 64), 0x0102_0304_0506_0708);
        assert_eq!(
            (single.register("rsi"), single.register("rdi")),
            (0x508, 0x608)
        );
        assert_eq!(lift_at(&[0xf3, 0xa4], PRE_CORE).status, LiftStatus::Opaque);
    }

    #[test]
    fn compare_scan_and_load_strings_stop_and_flag_as_documented() {
        // repe cmpsb over "abcX" and "abcY" stops at the fourth byte.
        let mut machine = Machine::new(&[("rsi", 0x100), ("rdi", 0x200), ("rcx", 10)]);
        for (offset, (left, right)) in b"abcX".iter().zip(b"abcY").enumerate() {
            machine.store(0x100 + offset as u64, 8, u64::from(*left));
            machine.store(0x200 + offset as u64, 8, u64::from(*right));
        }
        let stopped = run(&[0xf3, 0xa6], machine.clone());
        assert_eq!(
            (
                stopped.register("rsi"),
                stopped.register("rdi"),
                stopped.register("rcx")
            ),
            (0x104, 0x204, 6)
        );
        // 0x58 - 0x59 = 0xff
        assert_eq!(stopped.flags, flags("111010"));
        // With only three elements the count runs out on an equal compare.
        machine.registers.insert("rcx".to_owned(), 3);
        let exhausted = run(&[0xf3, 0xa6], machine);
        assert_eq!(exhausted.register("rcx"), 0);
        assert_eq!(exhausted.flags, flags("010100"));
        // repne scasb finds the terminator of "hi\0".
        let mut scan = Machine::new(&[("rax", 0), ("rdi", 0x300), ("rcx", u64::MAX)]);
        scan.store(0x300, 8, u64::from(b'h'));
        scan.store(0x301, 8, u64::from(b'i'));
        let scan = run(&[0xf2, 0xae], scan);
        assert_eq!(scan.register("rdi"), 0x303);
        assert_eq!(scan.register("rcx"), u64::MAX - 3);
        assert_eq!(scan.flags, flags("010100"));
        // A zero count leaves the flags alone.
        let idle = run(
            &[0xf2, 0xae],
            Machine::new(&[("rdi", 0x300), ("rcx", 0)]).with_flags(flags("101011")),
        );
        assert_eq!(idle.flags, flags("101011"));
        assert_eq!(idle.register("rdi"), 0x300);
        // scasb once: 1 - 2 = 0xff
        let mut once = Machine::new(&[("rax", 1), ("rdi", 0x400)]);
        once.store(0x400, 8, 2);
        let once = run(&[0xae], once);
        assert_eq!(once.register("rdi"), 0x401);
        assert_eq!(once.flags, flags("111010"));
        // lodsb keeps the rest of RAX; lodsd clears its upper half.
        let mut load = Machine::new(&[("rax", 0xffff_ffff_ffff_ff00), ("rsi", 0x500)]);
        load.store(0x500, 32, 0x8000_007f);
        let byte = run(&[0xac], load.clone());
        assert_eq!(byte.register("rax"), 0xffff_ffff_ffff_ff7f);
        assert_eq!(byte.register("rsi"), 0x501);
        let dword = run(&[0xad], load);
        assert_eq!(dword.register("rax"), 0x8000_007f);
        assert_eq!(dword.register("rsi"), 0x504);
    }

    #[test]
    fn unmodeled_string_forms_are_bounded_rather_than_guessed() {
        // repne movsb is reserved.
        let (registers, _, changes_flags, memory) = bounded(&[0xf2, 0xa4]);
        assert_eq!(registers, ["rcx", "rdi", "rsi"]);
        assert!(memory && !changes_flags);
        // 32-bit index registers
        let (registers, _, _, memory) = bounded(&[0x67, 0xa4]);
        assert_eq!(registers, ["rdi", "rsi"]);
        assert!(memory);
        // An FS source segment
        let (registers, _, _, memory) = bounded(&[0xf3, 0x64, 0xa4]);
        assert_eq!(registers, ["rcx", "rdi", "rsi"]);
        assert!(memory);
        // A segment override does not affect a store to ES:RDI.
        assert_eq!(
            exact(&[0x64, 0xaa]),
            [Effect::X86String {
                op: X86StringOp::Store,
                element_bits: 8,
                repeat: X86Repeat::None,
                ia32: false,
            }]
        );
    }

    #[test]
    fn ignored_repeat_and_bnd_prefixes_lift_as_the_plain_instruction() {
        // rep ret and bnd ret
        for bytes in [&[0xf3, 0xc3][..], &[0xf2, 0xc3]] {
            assert_eq!(exact(bytes), [Effect::Return { stack_pop_bytes: 0 }]);
            assert_eq!(lift_at(bytes, PRE_CORE).status, LiftStatus::Opaque);
        }
        // bnd ret 8
        assert_eq!(
            exact(&[0xf2, 0xc2, 0x08, 0x00]),
            [Effect::Return { stack_pop_bytes: 8 }]
        );
        // bnd jmp +0x10 from 0x1000 (six bytes)
        assert_eq!(
            exact(&[0xf2, 0xe9, 0x10, 0x00, 0x00, 0x00]),
            [Effect::Branch {
                target: ControlTarget::Direct { address: 0x1016 },
                condition: None,
            }]
        );
        // bnd jne +0x10 from 0x1000 (seven bytes)
        assert_eq!(
            exact(&[0xf2, 0x0f, 0x85, 0x10, 0x00, 0x00, 0x00]),
            [Effect::Branch {
                target: ControlTarget::Direct { address: 0x1017 },
                condition: Some("ne".to_owned()),
            }]
        );
        // bnd jmp rax
        assert_eq!(exact(&[0xf2, 0xff, 0xe0]), lift(&[0xff, 0xe0]).effects);
        // bnd call keeps the ordinary partial call shape.
        let call = lift(&[0xf2, 0xe8, 0x10, 0x00, 0x00, 0x00]);
        assert_eq!(call.status, LiftStatus::Partial);
        assert!(matches!(
            call.effects.as_slice(),
            [
                Effect::Call {
                    target: ControlTarget::Direct { address: 0x1016 }
                },
                Effect::Opaque { .. }
            ]
        ));
        // A repeat prefix on an arithmetic instruction is ignored.
        assert_eq!(exact(&[0xf3, 0x01, 0xd8]), lift(&[0x01, 0xd8]).effects);
        assert_eq!(exact(&[0xf2, 0x89, 0xd8]), lift(&[0x89, 0xd8]).effects);
        // pause is a hint.
        assert_eq!(exact(&[0xf3, 0x90]), [Effect::Nop]);
    }

    #[test]
    fn lock_prefix_is_recorded_before_the_unlocked_semantics() {
        for bytes in [
            &[0xf0, 0x01, 0x07][..],               // lock add [rdi], eax
            &[0xf0, 0x29, 0x07],                   // lock sub [rdi], eax
            &[0xf0, 0x21, 0x07],                   // lock and [rdi], eax
            &[0xf0, 0x09, 0x07],                   // lock or [rdi], eax
            &[0xf0, 0x31, 0x07],                   // lock xor [rdi], eax
            &[0xf0, 0x11, 0x07],                   // lock adc [rdi], eax
            &[0xf0, 0x19, 0x07],                   // lock sbb [rdi], eax
            &[0xf0, 0xff, 0x07],                   // lock inc dword [rdi]
            &[0xf0, 0xff, 0x0f],                   // lock dec dword [rdi]
            &[0xf0, 0x0f, 0xc1, 0x07],             // lock xadd [rdi], eax
            &[0xf0, 0x0f, 0xb1, 0x0f],             // lock cmpxchg [rdi], ecx
            &[0xf0, 0x87, 0x07],                   // lock xchg [rdi], eax
            &[0xf0, 0x0f, 0xba, 0x2f, 0x03],       // lock bts dword [rdi], 3
            &[0xf0, 0x48, 0x83, 0x04, 0x24, 0x00], // lock add qword [rsp], 0
        ] {
            let locked = exact(bytes);
            assert_eq!(locked[0], Effect::X86Lock, "{bytes:02x?}");
            let plain = lift(&bytes[1..]);
            assert_eq!(plain.status, LiftStatus::Exact, "{bytes:02x?}");
            assert_eq!(locked[1..], plain.effects, "{bytes:02x?}");
            assert_eq!(lift_at(bytes, PRE_CORE).status, LiftStatus::Opaque);
        }
        // lock add [rdi], eax: 0xffffffff + 1
        let mut machine = Machine::new(&[("rax", 1), ("rdi", 0x900)]);
        machine.store(0x900, 32, 0xffff_ffff);
        let machine = run(&[0xf0, 0x01, 0x07], machine);
        assert_eq!(machine.load(0x900, 32), 0);
        assert_eq!(machine.flags, flags("111100"));
        // cmpxchg16b is lockable but unmodeled: bounded, not everything.
        let (registers, _, changes_flags, memory) = bounded(&[0xf0, 0x48, 0x0f, 0xc7, 0x0f]);
        assert_eq!(registers, ["rax", "rdx"]);
        assert!(changes_flags && memory);
    }

    #[test]
    fn unmodeled_instructions_list_only_what_the_decoder_says_they_write() {
        // fld1 touches only x87 state.
        assert_eq!(bounded(&[0xd9, 0xe8]), (vec![], vec![], false, false));
        // aesenc xmm1, xmm2
        assert_eq!(
            bounded(&[0x66, 0x0f, 0x38, 0xdc, 0xca]),
            (vec!["xmm1".to_owned()], vec![], false, false)
        );
        // fistp dword [rsp+8]
        assert_eq!(
            bounded(&[0xdb, 0x5c, 0x24, 0x08]),
            (vec![], vec![], false, true)
        );
        // pushfq writes the stack slot and RSP, not the flags.
        assert_eq!(
            bounded(&[0x9c]),
            (vec!["rsp".to_owned()], vec![], false, true)
        );
        // popfq writes the flags and RSP, not memory.
        assert_eq!(
            bounded(&[0x9d]),
            (vec!["rsp".to_owned()], vec![], true, false)
        );
        // Only popfq of these can change DF.
        let direction = |bytes: &[u8]| {
            matches!(
                lift(bytes).effects.as_slice(),
                [Effect::BoundedOpaque {
                    direction_flag: true,
                    ..
                }]
            )
        };
        assert!(direction(&[0x9d]));
        assert!(!direction(&[0x9c]));
        assert!(!direction(&[0x0f, 0x2f, 0xc1]));
        // comiss xmm0, xmm1 only sets flags.
        assert_eq!(bounded(&[0x0f, 0x2f, 0xc1]), (vec![], vec![], true, false));
        // mov fs, ax reloads a segment base.
        assert_eq!(
            bounded(&[0x8e, 0xe0]),
            (vec![], vec!["fs".to_owned()], false, false)
        );
        // cvtsi2sd xmm3, rax
        assert_eq!(
            bounded(&[0xf2, 0x48, 0x0f, 0x2a, 0xd8]),
            (vec!["xmm3".to_owned()], vec![], false, false)
        );
        // xsetbv switches state the decoder cannot bound.
        let unbounded = lift(&[0x0f, 0x01, 0xd1]);
        assert_eq!(unbounded.status, LiftStatus::Opaque);
        assert!(matches!(
            unbounded.effects.as_slice(),
            [Effect::Opaque { .. }]
        ));
        // A far return is control flow and stays unbounded.
        assert!(matches!(
            lift(&[0xcb]).effects.as_slice(),
            [Effect::Opaque { .. }]
        ));
    }

    #[test]
    fn bound_covers_writes_the_decoder_does_not_report() {
        // Memory stores that are implicit or go through processor state.
        for bytes in [
            &[0x0f, 0x01, 0xfc][..],   // clzero: 64 bytes at RAX
            &[0xf3, 0x0f, 0x01, 0xea], // saveprevssp: a shadow stack token
            &[0xf3, 0x0f, 0x01, 0xe8], // setssbsy: a shadow stack token
            &[0x0f, 0x01, 0xdb],       // vmsave: the VMCB at RAX
            &[0xf3, 0x0f, 0xc7, 0xf0], // senduipi rax: a posted-interrupt descriptor
            &[0xf2, 0x0f, 0x01, 0xfe], // rmpupdate: a reverse-map entry
        ] {
            let (_, _, _, memory) = bounded(bytes);
            assert!(memory, "{bytes:02x?}");
        }
        // A write to CR0, CR3 or CR4 can remap every linear address. Other
        // control registers and reads of them cannot.
        let none: &[&str] = &[];
        for (bytes, registers, remaps) in [
            (&[0x0f, 0x22, 0xc0][..], none, true),    // mov cr0, rax
            (&[0x0f, 0x22, 0xd8], none, true),        // mov cr3, rax
            (&[0x0f, 0x22, 0xe0], none, true),        // mov cr4, rax
            (&[0x44, 0x0f, 0x22, 0xc0], none, false), // mov cr8, rax
            (&[0x0f, 0x20, 0xd8], &["rax"], false),   // mov rax, cr3
        ] {
            let (written, _, _, memory) = bounded(bytes);
            assert_eq!(written, registers, "{bytes:02x?}");
            assert_eq!(memory, remaps, "{bytes:02x?}");
        }
        // An active transaction's XABORT rolls back to the XBEGIN fallback
        // address, although the decoder reports plain fallthrough.
        let abort = lift(&[0xc6, 0xf8, 0x01]);
        assert_eq!(abort.status, LiftStatus::Opaque);
        assert!(matches!(abort.effects.as_slice(), [Effect::Opaque { .. }]));
        // VZEROUPPER leaves the tracked low 128 bits alone; VZEROALL does not.
        assert_eq!(bounded(&[0xc5, 0xf8, 0x77]), (vec![], vec![], false, false));
        let (registers, _, _, _) = bounded(&[0xc5, 0xfc, 0x77]);
        assert_eq!(registers.len(), 16);
        assert!(registers.iter().all(|root| root.starts_with("xmm")));
    }
}
