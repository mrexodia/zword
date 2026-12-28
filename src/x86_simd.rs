//! Legacy SSE operations on the low 128 bits of XMM registers.
//! Memory effects describe successful accesses, including for aligned forms.

use iced_x86::{Code, EncodingKind, Instruction, OpKind, Register};

use super::{
    BinaryOp, Effect, LiftStatus, Location, PackedBinaryOp, RegisterSlice, Value, X86FloatOp,
    binary, effective_address_with_absolute, read, register_slice, zero_extends,
};

const XMM_BITS: u8 = 128;

pub(super) fn lift(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    use Code::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }

    let effect = match instruction.code() {
        Movups_xmm_xmmm128 | Movups_xmmm128_xmm | Movupd_xmm_xmmm128 | Movupd_xmmm128_xmm
        | Movaps_xmm_xmmm128 | Movaps_xmmm128_xmm | Movapd_xmm_xmmm128 | Movapd_xmmm128_xmm
        | Movdqu_xmm_xmmm128 | Movdqu_xmmm128_xmm | Movdqa_xmm_xmmm128 | Movdqa_xmmm128_xmm => {
            write(
                operand(instruction, 0, XMM_BITS)?,
                read(operand(instruction, 1, XMM_BITS)?),
                false,
            )
        }
        Xorps_xmm_xmmm128 | Xorpd_xmm_xmmm128 | Pxor_xmm_xmmm128 => {
            packed_logic(instruction, BinaryOp::Xor)?
        }
        Andps_xmm_xmmm128 | Andpd_xmm_xmmm128 | Pand_xmm_xmmm128 => {
            packed_logic(instruction, BinaryOp::And)?
        }
        Andnps_xmm_xmmm128 | Andnpd_xmm_xmmm128 | Pandn_xmm_xmmm128 => {
            let destination = operand(instruction, 0, XMM_BITS)?;
            let source = operand(instruction, 1, XMM_BITS)?;
            let all_ones = Value::Extend {
                value: Box::new(Value::Constant {
                    value: u64::MAX,
                    bits: 64,
                }),
                bits: XMM_BITS.into(),
                signed: true,
            };
            let inverted = binary(
                BinaryOp::Xor,
                read(destination.clone()),
                all_ones,
                XMM_BITS.into(),
            );
            let value = binary(BinaryOp::And, inverted, read(source), XMM_BITS.into());
            write(destination, value, false)
        }
        Orps_xmm_xmmm128 | Orpd_xmm_xmmm128 | Por_xmm_xmmm128 => {
            packed_logic(instruction, BinaryOp::Or)?
        }
        Movd_xmm_rm32 | Movd_rm32_xmm => scalar_move(instruction, 32, true)?,
        Movq_xmm_rm64 | Movq_rm64_xmm | Movq_xmm_xmmm64 | Movq_xmmm64_xmm => {
            scalar_move(instruction, 64, true)?
        }
        Movss_xmm_xmmm32 | Movss_xmmm32_xmm => scalar_move(instruction, 32, false)?,
        Movsd_xmm_xmmm64 | Movsd_xmmm64_xmm => scalar_move(instruction, 64, false)?,
        _ => return None,
    };
    Some((LiftStatus::Exact, vec![effect]))
}

pub(super) fn lift_integer_arithmetic(
    instruction: &Instruction,
) -> Option<(LiftStatus, Vec<Effect>)> {
    use Code::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }
    let (op, lane_bits) = match instruction.code() {
        Paddb_xmm_xmmm128 => (PackedBinaryOp::Add, 8),
        Paddw_xmm_xmmm128 => (PackedBinaryOp::Add, 16),
        Paddd_xmm_xmmm128 => (PackedBinaryOp::Add, 32),
        Paddq_xmm_xmmm128 => (PackedBinaryOp::Add, 64),
        Psubb_xmm_xmmm128 => (PackedBinaryOp::Subtract, 8),
        Psubw_xmm_xmmm128 => (PackedBinaryOp::Subtract, 16),
        Psubd_xmm_xmmm128 => (PackedBinaryOp::Subtract, 32),
        Psubq_xmm_xmmm128 => (PackedBinaryOp::Subtract, 64),
        Pmullw_xmm_xmmm128 => (PackedBinaryOp::Multiply, 16),
        Pmulld_xmm_xmmm128 => (PackedBinaryOp::Multiply, 32),
        Pcmpeqb_xmm_xmmm128 => (PackedBinaryOp::CompareEqual, 8),
        Pcmpeqw_xmm_xmmm128 => (PackedBinaryOp::CompareEqual, 16),
        Pcmpeqd_xmm_xmmm128 => (PackedBinaryOp::CompareEqual, 32),
        _ => return None,
    };
    let destination = operand(instruction, 0, XMM_BITS)?;
    let source = operand(instruction, 1, XMM_BITS)?;
    let value = Value::PackedBinary {
        op,
        left: Box::new(read(destination.clone())),
        right: Box::new(read(source)),
        bits: XMM_BITS.into(),
        lane_bits,
    };
    Some((LiftStatus::Exact, vec![write(destination, value, false)]))
}

/// Legacy SSE scalar floating-point arithmetic, comparisons and
/// conversions (IR schema 33): one [`Effect::X86Float`].
pub(super) fn lift_float(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Code::*;
    use X86FloatOp::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }
    let (op, bits, integer_bits) = match instruction.code() {
        Addss_xmm_xmmm32 => (Add, 32, None),
        Addsd_xmm_xmmm64 => (Add, 64, None),
        Subss_xmm_xmmm32 => (Subtract, 32, None),
        Subsd_xmm_xmmm64 => (Subtract, 64, None),
        Mulss_xmm_xmmm32 => (Multiply, 32, None),
        Mulsd_xmm_xmmm64 => (Multiply, 64, None),
        Divss_xmm_xmmm32 => (Divide, 32, None),
        Divsd_xmm_xmmm64 => (Divide, 64, None),
        Minss_xmm_xmmm32 => (Minimum, 32, None),
        Minsd_xmm_xmmm64 => (Minimum, 64, None),
        Maxss_xmm_xmmm32 => (Maximum, 32, None),
        Maxsd_xmm_xmmm64 => (Maximum, 64, None),
        Sqrtss_xmm_xmmm32 => (SquareRoot, 32, None),
        Sqrtsd_xmm_xmmm64 => (SquareRoot, 64, None),
        Rcpss_xmm_xmmm32 => (Reciprocal, 32, None),
        Rsqrtss_xmm_xmmm32 => (ReciprocalSqrt, 32, None),
        Comiss_xmm_xmmm32 => (CompareOrdered, 32, None),
        Comisd_xmm_xmmm64 => (CompareOrdered, 64, None),
        Ucomiss_xmm_xmmm32 => (CompareUnordered, 32, None),
        Ucomisd_xmm_xmmm64 => (CompareUnordered, 64, None),
        Cvtsi2ss_xmm_rm32 => (FromSigned, 32, Some(32)),
        Cvtsi2ss_xmm_rm64 => (FromSigned, 32, Some(64)),
        Cvtsi2sd_xmm_rm32 => (FromSigned, 64, Some(32)),
        Cvtsi2sd_xmm_rm64 => (FromSigned, 64, Some(64)),
        Cvtss2sd_xmm_xmmm32 => (Widen, 64, None),
        Cvtsd2ss_xmm_xmmm64 => (Narrow, 32, None),
        Cvtss2si_r32_xmmm32 => (ToSigned, 32, Some(32)),
        Cvtss2si_r64_xmmm32 => (ToSigned, 32, Some(64)),
        Cvtsd2si_r32_xmmm64 => (ToSigned, 64, Some(32)),
        Cvtsd2si_r64_xmmm64 => (ToSigned, 64, Some(64)),
        Cvttss2si_r32_xmmm32 => (ToSignedTruncate, 32, Some(32)),
        Cvttss2si_r64_xmmm32 => (ToSignedTruncate, 32, Some(64)),
        Cvttsd2si_r32_xmmm64 => (ToSignedTruncate, 64, Some(32)),
        Cvttsd2si_r64_xmmm64 => (ToSignedTruncate, 64, Some(64)),
        _ => return None,
    };
    if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let register = if op.to_integer() {
        let width = u8::try_from(integer_bits?).ok()?;
        register_slice(destination).filter(|slice| slice.bits == width && slice.low_bit == 0)?
    } else {
        if !destination.is_xmm() || destination.number() >= 16 {
            return None;
        }
        xmm(destination, XMM_BITS)
    };
    let source_bits = u8::try_from(op.source_bits(bits, integer_bits)?).ok()?;
    let source = operand(instruction, 1, source_bits)?;
    Some(vec![Effect::X86Float {
        op,
        bits,
        integer_bits,
        register,
        source: read(source),
    }])
}

/// Legacy SSE2 packed conversions between doubleword integers, single and
/// double precision (IR schema 48): one [`Effect::X86Float`] that replaces
/// the whole destination XMM register. The MMX forms (CVTPI2PS and the
/// like) and the VEX and EVEX encodings are outside this lift.
pub(super) fn lift_packed_convert(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Code::*;
    use X86FloatOp::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }
    let (op, bits) = match instruction.code() {
        Cvtdq2pd_xmm_xmmm64 => (PackedFromSigned, 64),
        Cvtdq2ps_xmm_xmmm128 => (PackedFromSigned, 32),
        Cvtps2pd_xmm_xmmm64 => (PackedWiden, 64),
        Cvtpd2ps_xmm_xmmm128 => (PackedNarrow, 32),
        Cvtps2dq_xmm_xmmm128 => (PackedToSigned, 32),
        Cvtpd2dq_xmm_xmmm128 => (PackedToSigned, 64),
        Cvttps2dq_xmm_xmmm128 => (PackedToSignedTruncate, 32),
        Cvttpd2dq_xmm_xmmm128 => (PackedToSignedTruncate, 64),
        _ => return None,
    };
    if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_xmm() || destination.number() >= 16 {
        return None;
    }
    let integer_bits = op.is_packed_integer().then_some(32);
    let source_bits = u8::try_from(op.source_bits(bits, integer_bits)?).ok()?;
    let source = operand(instruction, 1, source_bits)?;
    // A register source is an XMM register as well.
    if instruction.op1_kind() == OpKind::Register && !instruction.op1_register().is_xmm() {
        return None;
    }
    Some(vec![Effect::X86Float {
        op,
        bits,
        integer_bits,
        register: xmm(destination, XMM_BITS),
        source: read(source),
    }])
}

/// Legacy SSE/SSE2/SSE3 packed floating-point arithmetic, square root,
/// approximate reciprocals, and comparisons: one [`Effect::X86Float`] that
/// writes all 128 bits of its destination XMM register.
pub(super) fn lift_packed_float(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Code::*;
    use X86FloatOp::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }
    let cmp_op = |imm: u8| match imm & 7 {
        0 => PackedCompareEq,
        1 => PackedCompareLt,
        2 => PackedCompareLe,
        3 => PackedCompareUnordered,
        4 => PackedCompareNeq,
        5 => PackedCompareNlt,
        6 => PackedCompareNle,
        _ => PackedCompareOrdered,
    };
    let (op, bits) = match instruction.code() {
        Addps_xmm_xmmm128 => (PackedAdd, 32),
        Addpd_xmm_xmmm128 => (PackedAdd, 64),
        Subps_xmm_xmmm128 => (PackedSubtract, 32),
        Subpd_xmm_xmmm128 => (PackedSubtract, 64),
        Mulps_xmm_xmmm128 => (PackedMultiply, 32),
        Mulpd_xmm_xmmm128 => (PackedMultiply, 64),
        Divps_xmm_xmmm128 => (PackedDivide, 32),
        Divpd_xmm_xmmm128 => (PackedDivide, 64),
        Minps_xmm_xmmm128 => (PackedMinimum, 32),
        Minpd_xmm_xmmm128 => (PackedMinimum, 64),
        Maxps_xmm_xmmm128 => (PackedMaximum, 32),
        Maxpd_xmm_xmmm128 => (PackedMaximum, 64),
        Sqrtps_xmm_xmmm128 => (PackedSquareRoot, 32),
        Sqrtpd_xmm_xmmm128 => (PackedSquareRoot, 64),
        Rcpps_xmm_xmmm128 => (PackedReciprocal, 32),
        Rsqrtps_xmm_xmmm128 => (PackedReciprocalSqrt, 32),
        Haddps_xmm_xmmm128 => (PackedHorizontalAdd, 32),
        Haddpd_xmm_xmmm128 => (PackedHorizontalAdd, 64),
        Hsubps_xmm_xmmm128 => (PackedHorizontalSubtract, 32),
        Hsubpd_xmm_xmmm128 => (PackedHorizontalSubtract, 64),
        Cmpps_xmm_xmmm128_imm8 => (cmp_op(instruction.immediate8()), 32),
        Cmppd_xmm_xmmm128_imm8 => (cmp_op(instruction.immediate8()), 64),
        _ => return None,
    };
    if instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_xmm() || destination.number() >= 16 {
        return None;
    }
    if instruction.op1_kind() == OpKind::Register && !instruction.op1_register().is_xmm() {
        return None;
    }
    let source = operand(instruction, 1, XMM_BITS)?;
    Some(vec![Effect::X86Float {
        op,
        bits,
        integer_bits: None,
        register: xmm(destination, XMM_BITS),
        source: read(source),
    }])
}

fn packed_logic(instruction: &Instruction, op: BinaryOp) -> Option<Effect> {
    let destination = operand(instruction, 0, XMM_BITS)?;
    let source = operand(instruction, 1, XMM_BITS)?;
    let value = binary(op, read(destination.clone()), read(source), XMM_BITS.into());
    Some(write(destination, value, false))
}

pub(super) fn vex_extract_width(instruction: &Instruction) -> Option<u8> {
    if instruction.op0_kind() != OpKind::Register {
        return None;
    }
    match instruction.code() {
        Code::VEX_Vmovd_rm32_xmm => Some(32),
        Code::VEX_Vmovq_rm64_xmm => Some(64),
        _ => None,
    }
}

pub(super) fn lift_vex_extract(instruction: &Instruction) -> Option<Effect> {
    scalar_move(instruction, vex_extract_width(instruction)?, true)
}

fn scalar_move(instruction: &Instruction, bits: u8, integer: bool) -> Option<Effect> {
    let into_xmm =
        instruction.op0_kind() == OpKind::Register && instruction.op0_register().is_xmm();
    let clears_upper_xmm = into_xmm && (integer || instruction.op1_kind() == OpKind::Memory);
    let destination_bits = if clears_upper_xmm { XMM_BITS } else { bits };
    let destination = operand(instruction, 0, destination_bits)?;
    let source = read(operand(instruction, 1, bits)?);
    let value = if clears_upper_xmm {
        Value::Extend {
            value: Box::new(source),
            bits: XMM_BITS.into(),
            signed: false,
        }
    } else {
        source
    };
    let zero_extend_gpr = !into_xmm && zero_extends(&destination);
    Some(write(destination, value, zero_extend_gpr))
}

fn operand(instruction: &Instruction, index: u32, bits: u8) -> Option<Location> {
    match instruction.op_kind(index) {
        OpKind::Register => {
            let register = instruction.op_register(index);
            let slice = if register.is_xmm() && register.number() < 16 {
                xmm(register, bits)
            } else {
                register_slice(register).filter(|slice| slice.bits == bits)?
            };
            Some(Location::Register { slice })
        }
        OpKind::Memory => Some(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: bits.into(),
        }),
        _ => None,
    }
}

fn xmm(register: Register, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("xmm{}", register.number()).into(),
        low_bit: 0,
        bits,
    }
}

fn write(destination: Location, value: Value, zero_extend_upper: bool) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper,
    }
}

#[cfg(test)]
mod tests {
    use iced_x86::{Decoder, DecoderOptions};

    use super::*;

    fn decode(bytes: &[u8]) -> Instruction {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert!(!instruction.is_invalid());
        assert_eq!(instruction.len(), bytes.len());
        instruction
    }

    fn effect(bytes: &[u8]) -> Effect {
        let (status, mut effects) = lift(&decode(bytes)).expect("supported SSE instruction");
        assert_eq!(status, LiftStatus::Exact);
        assert_eq!(effects.len(), 1);
        effects.remove(0)
    }

    fn xmm_location(register: Register, bits: u8) -> Location {
        Location::Register {
            slice: xmm(register, bits),
        }
    }

    #[test]
    fn vex_extract_has_only_the_gpr_destination_effect() {
        for (bytes, dst, src, bits) in [
            (
                &[0xc5, 0xf9, 0x7e, 0xc0][..],
                Register::EAX,
                Register::XMM0,
                32,
            ),
            (
                &[0xc4, 0xc1, 0xf9, 0x7e, 0xe9],
                Register::R9,
                Register::XMM5,
                64,
            ),
        ] {
            let actual = lift_vex_extract(&decode(bytes));
            assert_eq!(
                actual,
                Some(write(
                    Location::Register {
                        slice: register_slice(dst).unwrap()
                    },
                    read(xmm_location(src, bits)),
                    bits == 32,
                )),
            );
        }
        // Memory and SIMD destinations need separate effects.
        for bytes in [[0xc5, 0xf9, 0x7e, 0x00], [0xc5, 0xf9, 0x6e, 0xe0]] {
            assert!(lift_vex_extract(&decode(&bytes)).is_none());
        }
    }

    #[test]
    fn mandatory_prefixes_distinguish_packed_and_scalar_memory_widths() {
        for (bytes, width) in [
            (&[0x0f, 0x10, 0x00][..], 128),   // movups xmm0,[rax]
            (&[0x66, 0x0f, 0x10, 0x00], 128), // movupd xmm0,[rax]
            (&[0xf3, 0x0f, 0x10, 0x00], 32),  // movss xmm0,[rax]
            (&[0xf2, 0x0f, 0x10, 0x00], 64),  // movsd xmm0,[rax]
        ] {
            let instruction = decode(bytes);
            let source = read(Location::Memory {
                address: effective_address_with_absolute(&instruction, true).unwrap(),
                bits: width,
            });
            let value = if width == 128 {
                source
            } else {
                Value::Extend {
                    value: Box::new(source),
                    bits: 128,
                    signed: false,
                }
            };
            assert_eq!(
                effect(bytes),
                write(xmm_location(Register::XMM0, 128), value, false)
            );
        }
        assert!(matches!(
            effect(&[0xf3, 0x0f, 0x11, 0x08]), // movss [rax],xmm1
            Effect::Write { destination: Location::Memory { bits: 32, .. }, value, zero_extend_upper: false }
                if value == read(xmm_location(Register::XMM1, 32))
        ));
    }

    #[test]
    fn scalar_register_transfers_preserve_or_clear_upper_lanes() {
        for (bytes, bits) in [
            (&[0xf3, 0x0f, 0x10, 0xc1][..], 32), // movss xmm0,xmm1
            (&[0xf2, 0x0f, 0x11, 0xc8], 64),     // movsd xmm0,xmm1
        ] {
            assert_eq!(
                effect(bytes),
                write(
                    xmm_location(Register::XMM0, bits),
                    read(xmm_location(Register::XMM1, bits)),
                    false
                )
            );
        }
        for bytes in [[0xf3, 0x0f, 0x7e, 0xc0], [0x66, 0x0f, 0xd6, 0xc0]] {
            assert_eq!(
                effect(&bytes), // movq xmm0,xmm0
                write(
                    xmm_location(Register::XMM0, 128),
                    Value::Extend {
                        value: Box::new(read(xmm_location(Register::XMM0, 64))),
                        bits: 128,
                        signed: false,
                    },
                    false
                )
            );
        }
        assert_eq!(
            effect(&[0x66, 0x44, 0x0f, 0x7e, 0xc8]), // movd eax,xmm9
            write(
                Location::Register {
                    slice: register_slice(Register::EAX).unwrap()
                },
                read(xmm_location(Register::XMM9, 32)),
                true
            ),
        );
    }

    #[test]
    fn xmm_logic_reads_aliases_and_leaves_mmx_and_avx_outside_scope() {
        let destination = xmm_location(Register::XMM9, 128);
        assert_eq!(
            effect(&[0x66, 0x45, 0x0f, 0xef, 0xc9]), // pxor xmm9,xmm9
            write(
                destination.clone(),
                binary(
                    BinaryOp::Xor,
                    read(destination.clone()),
                    read(destination),
                    128
                ),
                false
            ),
        );
        for bytes in [
            &[0x0f, 0xef, 0xc0][..],               // pxor mm0,mm0
            &[0xc5, 0xf9, 0xef, 0xc0],             // vpxor xmm0,xmm0,xmm0
            &[0x62, 0xf1, 0x7d, 0x08, 0xef, 0xc0], // vpxord xmm0,xmm0,xmm0
        ] {
            assert!(lift(&decode(bytes)).is_none());
        }
    }

    #[test]
    fn scalar_float_operations_name_their_register_source_and_widths() {
        use X86FloatOp::*;
        let float = |bytes: &[u8]| match lift_float(&decode(bytes)).as_deref() {
            Some(
                [
                    Effect::X86Float {
                        op,
                        bits,
                        integer_bits,
                        register,
                        source,
                    },
                ],
            ) => (*op, *bits, *integer_bits, register.clone(), source.clone()),
            other => panic!("{bytes:x?}: {other:?}"),
        };
        // addsd xmm0, xmm1: the low 64 bits of xmm1 into xmm0's low lane.
        assert_eq!(
            float(&[0xf2, 0x0f, 0x58, 0xc1]),
            (
                Add,
                64,
                None,
                xmm(Register::XMM0, 128),
                read(xmm_location(Register::XMM1, 64))
            )
        );
        // ucomiss xmm9, [rax]: a 32-bit memory source.
        let instruction = decode(&[0x44, 0x0f, 0x2e, 0x08]);
        assert_eq!(
            float(&[0x44, 0x0f, 0x2e, 0x08]),
            (
                CompareUnordered,
                32,
                None,
                xmm(Register::XMM9, 128),
                read(Location::Memory {
                    address: effective_address_with_absolute(&instruction, true).unwrap(),
                    bits: 32,
                })
            )
        );
        // cvtsi2sd xmm2, eax; cvttsd2si r8d, xmm3; cvtss2sd xmm0, xmm1.
        let eax = register_slice(Register::EAX).unwrap();
        assert_eq!(
            float(&[0xf2, 0x0f, 0x2a, 0xd0]),
            (
                FromSigned,
                64,
                Some(32),
                xmm(Register::XMM2, 128),
                read(Location::Register { slice: eax })
            )
        );
        let r8d = register_slice(Register::R8D).unwrap();
        assert_eq!(
            float(&[0xf2, 0x44, 0x0f, 0x2c, 0xc3]),
            (
                ToSignedTruncate,
                64,
                Some(32),
                r8d,
                read(xmm_location(Register::XMM3, 64))
            )
        );
        assert_eq!(
            float(&[0xf3, 0x0f, 0x5a, 0xc1]),
            (
                Widen,
                64,
                None,
                xmm(Register::XMM0, 128),
                read(xmm_location(Register::XMM1, 32))
            )
        );
        // AVX forms and packed operations are outside this lift.
        for bytes in [
            &[0xc5, 0xfb, 0x58, 0xc1][..], // vaddsd xmm0, xmm0, xmm1
            &[0x0f, 0x58, 0xc1],           // addps xmm0, xmm1
        ] {
            assert!(lift_float(&decode(bytes)).is_none());
        }
    }

    #[test]
    fn packed_conversions_replace_the_register_and_read_the_lanes_they_convert() {
        use X86FloatOp::*;
        let packed = |bytes: &[u8]| match lift_packed_convert(&decode(bytes)).as_deref() {
            Some(
                [
                    Effect::X86Float {
                        op,
                        bits,
                        integer_bits,
                        register,
                        source,
                    },
                ],
            ) => (*op, *bits, *integer_bits, register.clone(), source.clone()),
            other => panic!("{bytes:x?}: {other:?}"),
        };
        // Mnemonic, lane width, integer width and the source bits read,
        // from the Intel SDM operation section of each instruction.
        for (bytes, op, bits, integer_bits, source_bits) in [
            (
                &[0xf3, 0x0f, 0xe6, 0xc8][..],
                PackedFromSigned,
                64,
                Some(32),
                64,
            ), // cvtdq2pd
            (&[0x0f, 0x5b, 0xc8], PackedFromSigned, 32, Some(32), 128), // cvtdq2ps
            (&[0x0f, 0x5a, 0xc8], PackedWiden, 64, None, 64),           // cvtps2pd
            (&[0x66, 0x0f, 0x5a, 0xc8], PackedNarrow, 32, None, 128),   // cvtpd2ps
            (&[0x66, 0x0f, 0x5b, 0xc8], PackedToSigned, 32, Some(32), 128), // cvtps2dq
            (&[0xf2, 0x0f, 0xe6, 0xc8], PackedToSigned, 64, Some(32), 128), // cvtpd2dq
            (
                &[0xf3, 0x0f, 0x5b, 0xc8],
                PackedToSignedTruncate,
                32,
                Some(32),
                128,
            ), // cvttps2dq
            (
                &[0x66, 0x0f, 0xe6, 0xc8],
                PackedToSignedTruncate,
                64,
                Some(32),
                128,
            ), // cvttpd2dq
        ] {
            assert_eq!(
                packed(bytes),
                (
                    op,
                    bits,
                    integer_bits,
                    xmm(Register::XMM1, 128),
                    read(xmm_location(Register::XMM0, source_bits))
                ),
                "{bytes:x?}"
            );
            assert!(op.is_packed() && !op.to_integer() && !op.is_comparison());
            assert_eq!(
                op.source_bits(bits, integer_bits),
                Some(u16::from(source_bits))
            );
            // The scalar lift leaves the packed forms alone.
            assert!(lift_float(&decode(bytes)).is_none());
        }
        // cvtdq2pd xmm9, [rax]: a 64-bit memory source and a high register.
        let instruction = decode(&[0xf3, 0x44, 0x0f, 0xe6, 0x08]);
        assert_eq!(
            packed(&[0xf3, 0x44, 0x0f, 0xe6, 0x08]),
            (
                PackedFromSigned,
                64,
                Some(32),
                xmm(Register::XMM9, 128),
                read(Location::Memory {
                    address: effective_address_with_absolute(&instruction, true).unwrap(),
                    bits: 64,
                })
            )
        );
        // cvtpd2ps xmm0, [rip+0x10]: all 128 bits of the memory operand.
        assert!(matches!(
            packed(&[0x66, 0x0f, 0x5a, 0x05, 0x10, 0, 0, 0]).4,
            Value::Read { location } if matches!(*location, Location::Memory { bits: 128, .. })
        ));
        // Outside this lift: the scalar conversions, the MMX forms, the
        // VEX and EVEX encodings, and the 256-bit forms.
        for bytes in [
            &[0xf2, 0x0f, 0x5a, 0xc8][..],         // cvtsd2ss xmm1, xmm0
            &[0xf3, 0x0f, 0x5a, 0xc8],             // cvtss2sd xmm1, xmm0
            &[0x0f, 0x2a, 0xc8],                   // cvtpi2ps xmm1, mm0
            &[0x66, 0x0f, 0x2a, 0xc8],             // cvtpi2pd xmm1, mm0
            &[0x0f, 0x2d, 0xc8],                   // cvtps2pi mm1, xmm0
            &[0xc5, 0xfa, 0xe6, 0xc8],             // vcvtdq2pd xmm1, xmm0
            &[0xc5, 0xfe, 0xe6, 0xc8],             // vcvtdq2pd ymm1, xmm0
            &[0xc5, 0xf8, 0x5b, 0xc8],             // vcvtdq2ps xmm1, xmm0
            &[0xc5, 0xf9, 0x5a, 0xc8],             // vcvtpd2ps xmm1, xmm0
            &[0x62, 0xf1, 0x7e, 0x08, 0xe6, 0xc8], // vcvtdq2pd xmm1, xmm0 (EVEX)
            &[0x0f, 0x58, 0xc8],                   // addps xmm1, xmm0
        ] {
            assert!(lift_packed_convert(&decode(bytes)).is_none(), "{bytes:x?}");
        }
    }

    #[test]
    fn packed_integer_arithmetic_uses_independent_wrapping_lanes() {
        for (bytes, op, lane_bits) in [
            (&[0x66, 0x0f, 0xfc, 0xc1][..], PackedBinaryOp::Add, 8),
            (&[0x66, 0x0f, 0xfd, 0xc1], PackedBinaryOp::Add, 16),
            (&[0x66, 0x0f, 0xfe, 0xc1], PackedBinaryOp::Add, 32),
            (&[0x66, 0x0f, 0xd4, 0xc1], PackedBinaryOp::Add, 64),
            (&[0x66, 0x0f, 0xf8, 0xc1], PackedBinaryOp::Subtract, 8),
            (&[0x66, 0x0f, 0xf9, 0xc1], PackedBinaryOp::Subtract, 16),
            (&[0x66, 0x0f, 0xfa, 0xc1], PackedBinaryOp::Subtract, 32),
            (&[0x66, 0x0f, 0xfb, 0xc1], PackedBinaryOp::Subtract, 64),
            (&[0x66, 0x0f, 0xd5, 0xc1], PackedBinaryOp::Multiply, 16),
            (
                &[0x66, 0x0f, 0x38, 0x40, 0xc1],
                PackedBinaryOp::Multiply,
                32,
            ),
        ] {
            let destination = xmm_location(Register::XMM0, 128);
            assert_eq!(
                lift_integer_arithmetic(&decode(bytes)),
                Some((
                    LiftStatus::Exact,
                    vec![write(
                        destination.clone(),
                        Value::PackedBinary {
                            op,
                            left: Box::new(read(destination)),
                            right: Box::new(read(xmm_location(Register::XMM1, 128))),
                            bits: 128,
                            lane_bits,
                        },
                        false,
                    )],
                ))
            );
        }
    }

    #[test]
    fn packed_integer_arithmetic_reads_aliases_and_full_memory_sources() {
        let destination = xmm_location(Register::XMM9, 128);
        let instruction = decode(&[0x66, 0x45, 0x0f, 0xf8, 0xc9]); // psubb xmm9,xmm9
        assert_eq!(
            lift_integer_arithmetic(&instruction),
            Some((
                LiftStatus::Exact,
                vec![write(
                    destination.clone(),
                    Value::PackedBinary {
                        op: PackedBinaryOp::Subtract,
                        left: Box::new(read(destination.clone())),
                        right: Box::new(read(destination)),
                        bits: 128,
                        lane_bits: 8,
                    },
                    false,
                )],
            ))
        );
        let instruction = decode(&[0x66, 0x0f, 0x38, 0x40, 0x00]); // pmulld xmm0,[rax]
        let source = read(Location::Memory {
            address: effective_address_with_absolute(&instruction, true).unwrap(),
            bits: 128,
        });
        assert!(matches!(
            lift_integer_arithmetic(&instruction),
            Some((LiftStatus::Exact, effects))
                if matches!(effects.as_slice(), [Effect::Write {
                    value: Value::PackedBinary { right, .. }, ..
                }] if **right == source)
        ));
        for bytes in [
            &[0x0f, 0xfc, 0xc1][..],               // paddb mm0,mm1
            &[0x66, 0x0f, 0xec, 0xc1],             // paddsb xmm0,xmm1
            &[0xc5, 0xf9, 0xfc, 0xc1],             // vpaddb xmm0,xmm0,xmm1
            &[0x62, 0xf1, 0x7d, 0x08, 0xfc, 0xc1], // vpaddb xmm0,xmm0,xmm1
        ] {
            assert!(lift_integer_arithmetic(&decode(bytes)).is_none());
        }
    }
}
