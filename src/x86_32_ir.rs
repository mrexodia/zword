//! Scalar effects for 32-bit x86, including explicit FS and GS memory operands.

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};

use super::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule,
    I386_ABI_IR_SCHEMA_VERSION, I386_INTEGER_IR_SCHEMA_VERSION, I386_SEGMENT_IR_SCHEMA_VERSION,
    InstructionIr, LiftStatus, Location, RegisterSlice, SelectCondition, Value, X86BitCountOp,
    binary, binary_constant, decode_hex_into, location_bits, opaque, operand_immediate, read,
    unsupported, x86_core,
};
use crate::analysis::InstructionRecord;

#[path = "x86_32_arithmetic.rs"]
mod arithmetic;
#[path = "x86_32_implicit.rs"]
mod implicit;
#[path = "x86_32_shared.rs"]
mod shared;

/// The layers of a semantic profile that change the lift of 32-bit code.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Layers {
    pub(super) leavew: bool,
    /// The outputs of 0.2.5 (profile bit 60): [`implicit`] and [`shared`].
    pub(super) outputs_025: bool,
}

pub(super) fn lift_record(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    lift_record_with_layers(record, schema_version, Layers::default())
}

pub(super) fn lift_record_with_layers(
    record: &InstructionRecord,
    schema_version: u32,
    layers: Layers,
) -> InstructionIr {
    let mut bytes = [0; 15];
    let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
        return opaque(record, "invalid source byte encoding");
    };
    if length == 0 || length > bytes.len() || length != record.size as usize {
        return opaque(
            record,
            "source byte length does not match instruction record",
        );
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    if instruction.is_invalid()
        || instruction.len() != length
        || record.address > u64::from(u32::MAX)
    {
        return opaque(
            record,
            "source bytes do not decode to the recorded 32-bit instruction",
        );
    }
    let (status, effects) = if layers.leavew && super::is_x86_leavew(record, &instruction) {
        (
            LiftStatus::Exact,
            x86_core::leave_with_operand(
                full_register("ebp"),
                full_register("esp"),
                register_slice(Register::BP).expect("BP is a general-purpose register"),
            ),
        )
    } else {
        lift(&instruction, schema_version, layers.outputs_025)
    };
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

fn lift(
    instruction: &Instruction,
    schema_version: u32,
    outputs_025: bool,
) -> (LiftStatus, Vec<Effect>) {
    let repeats = instruction.has_rep_prefix() || instruction.has_repne_prefix();
    if outputs_025 && let Some(lifted) = implicit::string(instruction) {
        return lifted;
    }
    // A repeat prefix on any other instruction changes nothing: `rep ret`
    // and the BND prefix of a branch.
    let is_locked = instruction.has_lock_prefix();
    if (is_locked || repeats) && !outputs_025 {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    let operands = Operands {
        instruction,
        model_segments: schema_version >= I386_SEGMENT_IR_SCHEMA_VERSION,
    };
    if is_locked {
        return match shared::lift_atomic(operands) {
            Some(effects) => (LiftStatus::Exact, effects),
            None => shared::bounded(
                instruction,
                "atomic instruction form is not modeled for 32-bit x86",
            ),
        };
    }
    match instruction.flow_control() {
        FlowControl::ConditionalBranch
            if instruction.condition_code() != ConditionCode::None
                && instruction.op0_kind() == OpKind::NearBranch32 =>
        {
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: direct_target(instruction),
                    condition: Some(format!("{:?}", instruction.condition_code())),
                }],
            );
        }
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
            let target = match (instruction.code(), instruction.op0_kind()) {
                (_, OpKind::NearBranch32) => Some(direct_target(instruction)),
                (Code::Jmp_rm32, OpKind::Register | OpKind::Memory) => operands
                    .value(0, 32)
                    .map(|value| ControlTarget::Indirect { value }),
                _ => None,
            };
            return match target {
                Some(target) => (
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target,
                        condition: None,
                    }],
                ),
                None => unsupported("branch target is not modeled"),
            };
        }
        FlowControl::Call if instruction.op0_kind() == OpKind::NearBranch32 => {
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: direct_target(instruction),
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        // From IR schema 49 a call through a register or memory operand has
        // the shape of the direct call; `crate::x86_32_abi` models both.
        FlowControl::IndirectCall
            if schema_version >= I386_ABI_IR_SCHEMA_VERSION
                && instruction.code() == Code::Call_rm32 =>
        {
            let Some(value) = operands.value(0, 32) else {
                return unsupported("call target operand is not modeled for 32-bit x86");
            };
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: ControlTarget::Indirect { value },
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::Return => {
            let stack_pop_bytes = match instruction.code() {
                Code::Retnd => 0,
                Code::Retnd_imm16 => instruction.immediate16(),
                _ => return unsupported("return form is not modeled for 32-bit x86"),
            };
            return (LiftStatus::Exact, vec![Effect::Return { stack_pop_bytes }]);
        }
        FlowControl::Next => {}
        _ => return unsupported("control flow form is not modeled for 32-bit x86"),
    }

    let effects = match instruction.mnemonic() {
        Mnemonic::Nop => Some(vec![Effect::Nop]),
        Mnemonic::Mov => lift_mov(operands),
        Mnemonic::Movsx | Mnemonic::Movzx => lift_extend(operands),
        Mnemonic::Lea => lift_lea(operands),
        Mnemonic::Push => lift_push(operands),
        Mnemonic::Pop => lift_pop(operands),
        Mnemonic::Leave if instruction.code() == Code::Leaved => Some(lift_leave()),
        Mnemonic::Add => lift_binary(operands, BinaryOp::Add, FlagRule::X86Add, true),
        Mnemonic::Sub => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, true),
        Mnemonic::Cmp => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, false),
        Mnemonic::Test => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, false),
        Mnemonic::And => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, true),
        Mnemonic::Or => lift_binary(operands, BinaryOp::Or, FlagRule::X86Logic, true),
        Mnemonic::Xor => lift_binary(operands, BinaryOp::Xor, FlagRule::X86Logic, true),
        Mnemonic::Rdtsc if outputs_025 => Some(vec![Effect::X86System {
            op: super::X86SystemOp::Rdtsc32,
        }]),
        Mnemonic::Stmxcsr if outputs_025 => operands.location(0).map(|dst| {
            vec![write(
                dst,
                read(Location::Register {
                    slice: RegisterSlice {
                        root: "mxcsr".into(),
                        low_bit: 0,
                        bits: 32,
                    },
                }),
            )]
        }),
        Mnemonic::Ldmxcsr if outputs_025 => operands.value(0, 32).map(|val| {
            vec![write(
                Location::Register {
                    slice: RegisterSlice {
                        root: "mxcsr".into(),
                        low_bit: 0,
                        bits: 32,
                    },
                },
                val,
            )]
        }),
        _ if schema_version >= I386_INTEGER_IR_SCHEMA_VERSION => {
            lift_integer(operands).or_else(|| {
                outputs_025
                    .then(|| implicit::lift(operands).or_else(|| shared::lift(operands)))
                    .flatten()
            })
        }
        _ => None,
    };
    match effects {
        Some(effects) => (LiftStatus::Exact, effects),
        None => {
            let reason = "instruction or operand form is not modeled for 32-bit x86";
            if outputs_025 {
                shared::bounded(instruction, reason)
            } else {
                unsupported(reason)
            }
        }
    }
}

fn lift_integer(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    use Mnemonic::*;
    match instruction.mnemonic() {
        Inc | Dec | Neg | Not => lift_unary(operands),
        Imul => lift_imul(operands),
        Xchg => lift_xchg(operands),
        Bsf | Bsr => lift_bit_scan(operands),
        Cbw => lift_sign_extension(Register::AL, Register::AX),
        Cwde => lift_sign_extension(Register::AX, Register::EAX),
        Cwd => lift_sign_extension(Register::AX, Register::DX),
        Cdq => lift_sign_extension(Register::EAX, Register::EDX),
        Seto | Setno | Setb | Setae | Sete | Setne | Setbe | Seta | Sets | Setns | Setp | Setnp
        | Setl | Setge | Setle | Setg => lift_conditional(operands, true),
        Cmovo | Cmovno | Cmovb | Cmovae | Cmove | Cmovne | Cmovbe | Cmova | Cmovs | Cmovns
        | Cmovp | Cmovnp | Cmovl | Cmovge | Cmovle | Cmovg => lift_conditional(operands, false),
        _ => arithmetic::lift(operands),
    }
}

fn lift_unary(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let value = read(destination.clone());
    let one = Value::Constant { value: 1, bits };
    let (op, left, right, rule) = match instruction.mnemonic() {
        Mnemonic::Inc => (BinaryOp::Add, value, one, Some(FlagRule::X86Increment)),
        Mnemonic::Dec => (BinaryOp::Subtract, value, one, Some(FlagRule::X86Decrement)),
        Mnemonic::Neg => (
            BinaryOp::Subtract,
            Value::Constant { value: 0, bits },
            value,
            Some(FlagRule::X86Subtract),
        ),
        Mnemonic::Not => (
            BinaryOp::Xor,
            value,
            Value::Constant {
                value: u64::from(u32::MAX) >> (32 - bits),
                bits,
            },
            None,
        ),
        _ => return None,
    };
    Some(arithmetic_effects32(destination, op, left, right, rule))
}

fn lift_imul(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let operand_count = instruction.op_count();
    if !matches!(operand_count, 2 | 3) {
        return None;
    }
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let bits = location_bits(&destination);
    let left = operands.value(operand_count - 2, bits)?;
    let right = operands.value(operand_count - 1, bits)?;
    Some(arithmetic_effects32(
        destination,
        BinaryOp::Multiply,
        left,
        right,
        Some(FlagRule::X86SignedMultiply),
    ))
}

fn lift_xchg(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let first = operands.location(0)?;
    let second = operands.location(1)?;
    let (Location::Register { slice: left }, Location::Register { slice: right }) =
        (&first, &second)
    else {
        // The memory form is implicitly locked.
        return None;
    };
    Some(x86_core::exchange_registers(left.clone(), right.clone()))
}

fn lift_bit_scan(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let Location::Register { slice: destination } = operands.location(0)? else {
        return None;
    };
    let source = operands.value(1, u16::from(destination.bits))?;
    let op = if instruction.mnemonic() == Mnemonic::Bsf {
        X86BitCountOp::ForwardScan
    } else {
        X86BitCountOp::ReverseScan
    };
    Some(vec![Effect::X86BitCount {
        op,
        destination,
        source,
    }])
}

fn lift_sign_extension(low: Register, high: Register) -> Option<Vec<Effect>> {
    Some(x86_core::sign_extend_register(
        register_slice(low)?,
        register_slice(high)?,
    ))
}

fn lift_conditional(operands: Operands<'_>, set_byte: bool) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let (when_true, when_false) = if set_byte {
        (
            Value::Constant { value: 1, bits },
            Value::Constant { value: 0, bits },
        )
    } else {
        (operands.value(1, bits)?, read(destination.clone()))
    };
    let condition = SelectCondition::X86 {
        code: format!("{:?}", operands.instruction.condition_code()),
    };
    Some(vec![write(
        destination,
        Value::Select {
            condition,
            when_true: Box::new(when_true),
            when_false: Box::new(when_false),
            bits,
        },
    )])
}

fn lift_mov(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let value = operands.value(1, location_bits(&destination))?;
    Some(vec![write(destination, value)])
}

fn lift_extend(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let source = operands.location(1)?;
    let bits = location_bits(&destination);
    let value = Value::Extend {
        value: Box::new(read(source)),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Movsx,
    };
    Some(vec![write(destination, value)])
}

fn lift_lea(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let address = effective_address(instruction, None)?;
    let bits = location_bits(&destination);
    Some(vec![write(destination, Value::Address { address, bits })])
}

fn lift_binary(
    operands: Operands<'_>,
    op: BinaryOp,
    rule: FlagRule,
    writes_result: bool,
) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let right = operands.value(1, bits)?;
    if writes_result {
        Some(arithmetic_effects32(
            destination,
            op,
            left,
            right,
            Some(rule),
        ))
    } else {
        Some(vec![Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        }])
    }
}

fn arithmetic_effects32(
    destination: Location,
    op: BinaryOp,
    left: Value,
    right: Value,
    rule: Option<FlagRule>,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    match rule {
        Some(rule) => vec![
            write(destination, binary(op, left.clone(), right.clone(), bits)),
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            },
        ],
        None => vec![write(destination, binary(op, left, right, bits))],
    }
}

fn lift_push(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = -instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let value = operands.value(0, bits)?;
    Some(vec![
        write(stack_memory("esp", bits, -i64::from(bytes)), value),
        adjust_stack_pointer(BinaryOp::Subtract, bytes as u64),
    ])
}

fn lift_pop(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let mut destination = operands.location(0)?;
    if location_bits(&destination) != bits {
        return None;
    }
    let mut effects = Vec::with_capacity(2);
    match &mut destination {
        Location::Register { slice } if slice.root == "esp" => {
            if slice.bits != 32 {
                return None;
            }
            // The load replaces the incremented stack pointer.
        }
        Location::Memory { address, .. } => {
            // POP addresses its destination using the incremented ESP.
            if address.base.as_ref().is_some_and(|base| base.root == "esp") {
                address.displacement += i64::from(bytes);
            }
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
        Location::Register { .. } => {
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
    }
    effects.push(write(destination, read(stack_memory("esp", bits, 0))));
    Some(effects)
}

fn lift_leave() -> Vec<Effect> {
    x86_core::leave(full_register("ebp"), full_register("esp"))
}

fn adjust_stack_pointer(op: BinaryOp, bytes: u64) -> Effect {
    let stack_pointer = Location::Register {
        slice: full_register("esp"),
    };
    write(
        stack_pointer.clone(),
        binary_constant(op, read(stack_pointer), bytes, 32),
    )
}

fn stack_memory(base: &str, bits: u16, displacement: i64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            base: Some(full_register(base)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: 32,
            linear_bits: None,
            absolute: None,
        }),
        bits,
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn direct_target(instruction: &Instruction) -> ControlTarget {
    ControlTarget::Direct {
        address: instruction.near_branch_target(),
    }
}

#[derive(Clone, Copy)]
struct Operands<'a> {
    instruction: &'a Instruction,
    model_segments: bool,
}

impl Operands<'_> {
    fn value(self, operand: u32, bits: u16) -> Option<Value> {
        match self.location(operand) {
            Some(location) => (location_bits(&location) == bits).then(|| read(location)),
            None => operand_immediate(self.instruction, operand, bits),
        }
    }

    fn location(self, operand: u32) -> Option<Location> {
        let instruction = self.instruction;
        match instruction.op_kind(operand) {
            OpKind::Register => Some(Location::Register {
                slice: register_slice(instruction.op_register(operand))?,
            }),
            OpKind::Memory => {
                let address = self.address()?;
                let bits = instruction.memory_size().size().checked_mul(8)?;
                if !matches!(bits, 8 | 16 | 32) {
                    return None;
                }
                Some(Location::Memory {
                    address,
                    bits: bits as u16,
                })
            }
            _ => None,
        }
    }

    /// The address of the operand in memory.
    fn address(self) -> Option<EffectiveAddress> {
        let segment = match self.instruction.segment_prefix() {
            Register::FS if self.model_segments => Some("fs"),
            Register::GS if self.model_segments => Some("gs"),
            Register::FS | Register::GS => return None,
            _ => None,
        };
        effective_address(self.instruction, segment)
    }
}

fn effective_address(instruction: &Instruction, segment: Option<&str>) -> Option<EffectiveAddress> {
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let raw_displacement = instruction.memory_displacement32();
    let (address_bits, displacement, absolute) = match base.as_ref().or(index.as_ref()) {
        Some(register) if register.bits == 16 => (16, i64::from(raw_displacement as i16), None),
        Some(register) if register.bits == 32 => (32, i64::from(raw_displacement as i32), None),
        Some(_) => return None,
        None => match instruction.memory_displ_size() {
            2 => (16, 0, Some(u64::from(raw_displacement as u16))),
            4 => (32, 0, Some(u64::from(raw_displacement))),
            _ => return None,
        },
    };
    Some(EffectiveAddress::from(EffectiveAddressParts {
        segment: segment.map(str::to_owned),
        base,
        index,
        index_signed: false,
        scale: instruction.memory_index_scale(),
        displacement,
        address_bits,
        linear_bits: segment.map(|_| 32),
        absolute,
    }))
}

fn register_slice(register: Register) -> Option<RegisterSlice> {
    let root = match register.full_register32() {
        Register::EAX => "eax",
        Register::ECX => "ecx",
        Register::EDX => "edx",
        Register::EBX => "ebx",
        Register::ESP => "esp",
        Register::EBP => "ebp",
        Register::ESI => "esi",
        Register::EDI => "edi",
        _ => return None,
    };
    let bits = (register.size() * 8) as u8;
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let low_bit = if matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    ) {
        8
    } else {
        0
    };
    Some(RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    })
}

fn full_register(root: &str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift_hex(bytes: &str) -> InstructionIr {
        lift_hex_for_schema(bytes, I386_INTEGER_IR_SCHEMA_VERSION)
    }

    fn lift_hex_for_schema(bytes: &str, schema_version: u32) -> InstructionIr {
        lift_record(
            &InstructionRecord {
                address: 0x401000,
                size: (bytes.len() / 2) as u32,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            schema_version,
        )
    }

    #[test]
    fn exchanges_byte_aliases_with_one_root_write_in_the_new_profile() {
        let exchanged = lift_hex("86e0");
        assert_eq!(exchanged.status, LiftStatus::Exact);
        assert!(matches!(
            exchanged.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                value: Value::ByteSwap { bits: 16, lane_bits: 16, .. },
                zero_extend_upper: false,
            }] if slice.root == "eax" && slice.low_bit == 0 && slice.bits == 16
        ));
        let old = lift_hex_for_schema("86e0", crate::ir::I386_IR_SCHEMA_VERSION);
        assert_eq!(old.status, LiftStatus::Opaque);
        assert_eq!(lift_hex("8708").status, LiftStatus::Opaque);
    }

    #[test]
    fn uses_legacy_register_roots_and_preserves_partial_slices() {
        let byte = lift_hex("b47f");
        let word = lift_hex("66b83412");
        let dword = lift_hex("b834120000");
        for (instruction, low_bit, bits) in [(byte, 8, 8), (word, 0, 16), (dword, 0, 32)] {
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    destination: Location::Register { slice },
                    zero_extend_upper: false,
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            assert_eq!(
                (slice.root.as_str(), slice.low_bit, slice.bits),
                ("eax", low_bit, bits)
            );
        }
    }

    #[test]
    fn addresses_wrap_at_the_decoded_width_and_pop_uses_incremented_esp() {
        let absolute = lift_hex("67a134f2");
        let [
            Effect::Write {
                value: Value::Read { location },
                ..
            },
        ] = absolute.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", absolute.effects);
        };
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address.address_bits, 16);
        assert_eq!(address.absolute, Some(0xf234));

        let popped = lift_hex("8f4424fc");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = popped.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", popped.effects);
        };
        assert_eq!(slice.root, "esp");
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address, destination);
        assert_eq!(destination.displacement, 0);
        assert_eq!(destination.address_bits, 32);
    }

    #[test]
    fn keeps_unmodeled_control_and_segment_effects_explicit() {
        assert_eq!(lift_hex("e800000000").status, LiftStatus::Partial);
        assert_eq!(lift_hex("c20c00").status, LiftStatus::Exact);
        assert!(matches!(
            lift_hex("c20c00").effects.as_slice(),
            [Effect::Return {
                stack_pop_bytes: 12
            }]
        ));
        for bytes in [
            "66c3",
            "cb",
            "66ff2d00000000",
            "648b0500000000",
            "e200",
            "665c",
            "90909090909090909090909090909090",
        ] {
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
    }

    #[test]
    fn segmented_operands_preserve_offset_width_and_linear_width() {
        for (bytes, segment, address_bits, absolute, base, index, displacement) in [
            ("64a130000000", "fs", 32, Some(0x30), None, None, 0),
            ("6567a134f2", "gs", 16, Some(0xf234), None, None, 0),
            ("64678b40fc", "fs", 16, None, Some("ebx"), Some("esi"), -4),
            ("658b4488fc", "gs", 32, None, Some("eax"), Some("ecx"), -4),
        ] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.bytes, bytes);
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    value: Value::Read { location },
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            let Location::Memory { address, bits: 32 } = location.as_ref() else {
                panic!("unexpected operand: {location:?}");
            };
            assert_eq!(address.segment.as_deref(), Some(segment));
            assert_eq!(address.address_bits, address_bits);
            assert_eq!(address.linear_bits, Some(32));
            assert_eq!(address.absolute, absolute);
            assert_eq!(address.displacement, displacement);
            assert_eq!(address.base.as_ref().map(|reg| reg.root.as_str()), base);
            assert_eq!(address.index.as_ref().map(|reg| reg.root.as_str()), index);
            for version in crate::ir::I386_IR_SCHEMA_VERSION..I386_SEGMENT_IR_SCHEMA_VERSION {
                let old = lift_hex_for_schema(bytes, version);
                assert_eq!(old.status, LiftStatus::Opaque);
                assert!(matches!(
                    old.effects.as_slice(),
                    [Effect::Opaque { reason }]
                        if reason == "instruction or operand form is not modeled for 32-bit x86"
                ));
            }
        }
    }

    #[test]
    fn applies_segment_only_to_the_explicit_push_or_pop_operand() {
        let push = lift_hex_for_schema("64ff3424", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(push.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Memory { address: stack, .. },
                value: Value::Read { location },
                ..
            },
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = push.effects.as_slice()
        else {
            panic!("unexpected push effects: {:?}", push.effects);
        };
        let Location::Memory {
            address: source, ..
        } = location.as_ref()
        else {
            panic!("unexpected push source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, -4);
        assert_eq!(source.segment.as_deref(), Some("fs"));
        assert_eq!(source.displacement, 0);

        let pop = lift_hex_for_schema("658f4424fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(pop.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = pop.effects.as_slice()
        else {
            panic!("unexpected pop effects: {:?}", pop.effects);
        };
        let Location::Memory { address: stack, .. } = location.as_ref() else {
            panic!("unexpected pop source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, 0);
        assert_eq!(destination.segment.as_deref(), Some("gs"));
        assert_eq!(destination.displacement, 0);
    }

    #[test]
    fn segment_prefix_does_not_change_lea_or_enable_unsupported_effects() {
        let lea = lift_hex_for_schema("64678d40fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(lea.status, LiftStatus::Exact);
        assert!(matches!(
            lea.effects.as_slice(),
            [Effect::Write { value: Value::Address { address, .. }, .. }]
                if address.segment.is_none() && address.linear_bits.is_none()
                    && address.address_bits == 16 && address.displacement == -4
        ));

        for bytes in ["648e20", "64a4", "64f0ff00", "648700", "64d320"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Opaque, "{bytes}");
        }
        for bytes in ["64ff20", "641110", "64d128", "640f9400", "650f4400"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Exact, "{bytes}");
        }
        let branch = lift_hex("64ff20");
        assert!(matches!(
            branch.effects.as_slice(),
            [Effect::Opaque { reason }] if reason == "branch target is not modeled"
        ));
    }
}
