//! Legacy SSE, SSE2, SSSE3 and SSE4.1 lane rearrangements of the low 128
//! bits of XMM registers, from IR schema 33: unpacks, shuffles, half moves,
//! byte shifts, immediate lane shifts, inserts, extracts and sign masks.
//!
//! Every result is an exact bit-vector expression over the instruction's
//! inputs, built from register slices, zero extension, shifts, masks and
//! ORs, following the operation pseudocode of the Intel SDM, Volume 2. The
//! lanes of an XMM register are numbered from the least significant bit.
//! Only legacy (non-VEX) encodings are lifted: a VEX form also clears the
//! upper half of the YMM register, which the IR does not track.

use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};

use super::{
    BinaryOp, Effect, Location, RegisterSlice, Value, binary, effective_address_with_absolute,
    read, register_slice, zero_extends,
};

const XMM_BITS: u16 = 128;

/// Lift one instruction, or `None` when it is not one of the forms here.
pub(super) fn lift(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    if instruction.encoding() != EncodingKind::Legacy {
        return None;
    }
    // Only XMM forms: the MMX forms of the same mnemonics use MM registers.
    if instruction.op0_kind() == OpKind::Register && instruction.op0_register().is_mm() {
        return None;
    }
    if instruction.op_count() >= 2
        && instruction.op1_kind() == OpKind::Register
        && instruction.op1_register().is_mm()
    {
        return None;
    }
    let effect = match instruction.mnemonic() {
        Punpcklbw => unpack(instruction, 8, false)?,
        Punpcklwd => unpack(instruction, 16, false)?,
        Punpckldq | Unpcklps => unpack(instruction, 32, false)?,
        Punpcklqdq | Unpcklpd => unpack(instruction, 64, false)?,
        Punpckhbw => unpack(instruction, 8, true)?,
        Punpckhwd => unpack(instruction, 16, true)?,
        Punpckhdq | Unpckhps => unpack(instruction, 32, true)?,
        Punpckhqdq | Unpckhpd => unpack(instruction, 64, true)?,
        Pshufd => {
            let imm = immediate(instruction, 2)?;
            let source = Lanes::of(instruction, 1)?;
            let picks = (0..4)
                .map(|i| (&source, (imm >> (2 * i)) & 3))
                .collect::<Vec<_>>();
            write_xmm(instruction, gather(&picks, 32))?
        }
        Pshuflw | Pshufhw => {
            let imm = immediate(instruction, 2)?;
            let source = Lanes::of(instruction, 1)?;
            let high = instruction.mnemonic() == Pshufhw;
            let base = if high { 4 } else { 0 };
            let picks = (0..8)
                .map(|i| {
                    let shuffled = (i >= 4) == high;
                    let lane = if shuffled {
                        base + ((imm >> (2 * (i - base))) & 3)
                    } else {
                        i
                    };
                    (&source, lane)
                })
                .collect::<Vec<_>>();
            write_xmm(instruction, gather(&picks, 16))?
        }
        Shufps => {
            let imm = immediate(instruction, 2)?;
            let destination = Lanes::of(instruction, 0)?;
            let source = Lanes::of(instruction, 1)?;
            let picks = [
                (&destination, imm & 3),
                (&destination, (imm >> 2) & 3),
                (&source, (imm >> 4) & 3),
                (&source, (imm >> 6) & 3),
            ];
            write_xmm(instruction, gather(&picks, 32))?
        }
        Shufpd => {
            let imm = immediate(instruction, 2)?;
            let destination = Lanes::of(instruction, 0)?;
            let source = Lanes::of(instruction, 1)?;
            let picks = [(&destination, imm & 1), (&source, (imm >> 1) & 1)];
            write_xmm(instruction, gather(&picks, 64))?
        }
        Movhlps | Movlhps => {
            let (destination, source) =
                (xmm_register(instruction, 0)?, xmm_register(instruction, 1)?);
            let (to, from) = if instruction.mnemonic() == Movhlps {
                (0, 64)
            } else {
                (64, 0)
            };
            Effect::Write {
                destination: Location::Register {
                    slice: xmm_slice(destination, to, 64),
                },
                value: read(Location::Register {
                    slice: xmm_slice(source, from, 64),
                }),
                zero_extend_upper: false,
            }
        }
        Movhps | Movhpd | Movlps | Movlpd => {
            let low_bit = if matches!(instruction.mnemonic(), Movhps | Movhpd) {
                64
            } else {
                0
            };
            match (instruction.op0_kind(), instruction.op1_kind()) {
                (OpKind::Register, OpKind::Memory) => Effect::Write {
                    destination: Location::Register {
                        slice: xmm_slice(xmm_register(instruction, 0)?, low_bit, 64),
                    },
                    value: read(memory(instruction, 64)?),
                    zero_extend_upper: false,
                },
                (OpKind::Memory, OpKind::Register) => Effect::Write {
                    destination: memory(instruction, 64)?,
                    value: read(Location::Register {
                        slice: xmm_slice(xmm_register(instruction, 1)?, low_bit, 64),
                    }),
                    zero_extend_upper: false,
                },
                _ => return None,
            }
        }
        Psrldq | Pslldq => {
            let register = xmm_register(instruction, 0)?;
            let count = immediate(instruction, 1)?;
            let value = if count > 15 {
                constant(0)
            } else {
                let op = if instruction.mnemonic() == Psrldq {
                    BinaryOp::ShiftRight
                } else {
                    BinaryOp::ShiftLeft
                };
                binary(op, whole(register), constant(count * 8), XMM_BITS)
            };
            write_whole(register, value)
        }
        Psllw | Pslld | Psllq | Psrlw | Psrld | Psrlq | Psraw | Psrad
            if instruction.op_count() == 2 && instruction.op1_kind() == OpKind::Immediate8 =>
        {
            let register = xmm_register(instruction, 0)?;
            let lane_bits = match instruction.mnemonic() {
                Psllw | Psrlw | Psraw => 16,
                Pslld | Psrld | Psrad => 32,
                _ => 64,
            };
            let count = immediate(instruction, 1)?;
            let op = match instruction.mnemonic() {
                Psllw | Pslld | Psllq => BinaryOp::ShiftLeft,
                Psrlw | Psrld | Psrlq => BinaryOp::ShiftRight,
                _ => BinaryOp::ShiftArithmeticRight,
            };
            write_whole(register, lane_shift(register, lane_bits, op, count))
        }
        Psllq | Psrlq
            if instruction.op_count() == 2
                && matches!(instruction.op1_kind(), OpKind::Register | OpKind::Memory) =>
        {
            let register = xmm_register(instruction, 0)?;
            let count = match instruction.op1_kind() {
                OpKind::Register => read(Location::Register {
                    slice: xmm_slice(xmm_register(instruction, 1)?, 0, 64),
                }),
                OpKind::Memory => read(memory(instruction, 64)?),
                _ => return None,
            };
            let op = if instruction.mnemonic() == Psllq {
                BinaryOp::ShiftLeft
            } else {
                BinaryOp::ShiftRight
            };
            let lo = binary(
                op,
                read(Location::Register {
                    slice: xmm_slice(register, 0, 64),
                }),
                count.clone(),
                64,
            );
            let hi = binary(
                op,
                read(Location::Register {
                    slice: xmm_slice(register, 64, 64),
                }),
                count,
                64,
            );
            let lo_wide = Value::Extend {
                value: Box::new(lo),
                bits: XMM_BITS,
                signed: false,
            };
            let hi_wide = binary(
                BinaryOp::ShiftLeft,
                Value::Extend {
                    value: Box::new(hi),
                    bits: XMM_BITS,
                    signed: false,
                },
                constant(64),
                XMM_BITS,
            );
            write_whole(register, binary(BinaryOp::Or, lo_wide, hi_wide, XMM_BITS))
        }
        Pandn | Andnps | Andnpd => {
            let destination = xmm_register(instruction, 0)?;
            let source = xmm_source(instruction, 1)?;
            let inverted = binary(BinaryOp::Xor, whole(destination), all_ones(), XMM_BITS);
            write_whole(
                destination,
                binary(BinaryOp::And, inverted, read(source), XMM_BITS),
            )
        }
        Pinsrb | Pinsrw | Pinsrd | Pinsrq => {
            let lane_bits: u16 = match instruction.mnemonic() {
                Pinsrb => 8,
                Pinsrw => 16,
                Pinsrd => 32,
                _ => 64,
            };
            let destination = xmm_register(instruction, 0)?;
            let lanes = u64::from(XMM_BITS / lane_bits);
            let lane = immediate(instruction, 2)? % lanes;
            let value = match instruction.op1_kind() {
                OpKind::Register => {
                    let slice = register_slice(instruction.op1_register())?;
                    read(Location::Register {
                        slice: RegisterSlice {
                            bits: u8::try_from(lane_bits).ok()?,
                            ..slice
                        },
                    })
                }
                OpKind::Memory => read(memory(instruction, lane_bits)?),
                _ => return None,
            };
            Effect::Write {
                destination: Location::Register {
                    slice: xmm_slice(destination, (lane * u64::from(lane_bits)) as u8, lane_bits),
                },
                value,
                zero_extend_upper: false,
            }
        }
        Pextrb | Pextrw | Pextrd | Pextrq => {
            let lane_bits: u16 = match instruction.mnemonic() {
                Pextrb => 8,
                Pextrw => 16,
                Pextrd => 32,
                _ => 64,
            };
            let source = xmm_register(instruction, 1)?;
            let lanes = u64::from(XMM_BITS / lane_bits);
            let lane = immediate(instruction, 2)? % lanes;
            let value = read(Location::Register {
                slice: xmm_slice(source, (lane * u64::from(lane_bits)) as u8, lane_bits),
            });
            match instruction.op0_kind() {
                // A general-purpose destination receives the lane
                // zero-extended to the register's width.
                OpKind::Register => {
                    let slice = register_slice(instruction.op0_register())?;
                    let destination = Location::Register { slice };
                    let bits = u16::from(match &destination {
                        Location::Register { slice } => slice.bits,
                        Location::Memory { .. } => return None,
                    });
                    let value = if bits > lane_bits {
                        Value::Extend {
                            value: Box::new(value),
                            bits,
                            signed: false,
                        }
                    } else if bits == lane_bits {
                        value
                    } else {
                        return None;
                    };
                    Effect::Write {
                        zero_extend_upper: zero_extends(&destination),
                        destination,
                        value,
                    }
                }
                OpKind::Memory => Effect::Write {
                    destination: memory(instruction, lane_bits)?,
                    value,
                    zero_extend_upper: false,
                },
                _ => return None,
            }
        }
        Pmovmskb | Movmskps | Movmskpd => {
            let lane_bits = match instruction.mnemonic() {
                Pmovmskb => 8,
                Movmskps => 32,
                _ => 64,
            };
            let source = xmm_register(instruction, 1)?;
            let slice = register_slice(instruction.op0_register())?;
            let destination = Location::Register { slice };
            let bits = match &destination {
                Location::Register { slice } => u16::from(slice.bits),
                Location::Memory { .. } => return None,
            };
            if !matches!(bits, 32 | 64) {
                return None;
            }
            let lanes = XMM_BITS / lane_bits;
            let mut terms = Vec::with_capacity(usize::from(lanes));
            for lane in 0..lanes {
                let sign = read(Location::Register {
                    slice: xmm_slice(source, (lane * lane_bits + lane_bits - 1) as u8, 1),
                });
                let sign = Value::Extend {
                    value: Box::new(sign),
                    bits,
                    signed: false,
                };
                terms.push(if lane == 0 {
                    sign
                } else {
                    binary(
                        BinaryOp::ShiftLeft,
                        sign,
                        Value::Constant {
                            value: u64::from(lane),
                            bits,
                        },
                        bits,
                    )
                });
            }
            Effect::Write {
                zero_extend_upper: zero_extends(&destination),
                destination,
                value: or_all(terms, bits),
            }
        }
        _ => return None,
    };
    Some(vec![effect])
}

/// The lanes of an operand: an XMM register's slices, or a 128-bit memory
/// operand read once per lane at its offset.
enum Lanes {
    Register(Register),
    Memory(Location),
}

impl Lanes {
    fn of(instruction: &Instruction, operand: u32) -> Option<Self> {
        match instruction.op_kind(operand) {
            OpKind::Register => xmm_register(instruction, operand).map(Self::Register),
            OpKind::Memory => memory(instruction, XMM_BITS).map(Self::Memory),
            _ => None,
        }
    }

    /// Lane `index` of `lane_bits`, zero-extended to 128 bits.
    fn lane(&self, index: u64, lane_bits: u16) -> Value {
        let low_bit = index * u64::from(lane_bits);
        match self {
            Self::Register(register) => Value::Extend {
                value: Box::new(read(Location::Register {
                    slice: xmm_slice(*register, low_bit as u8, lane_bits),
                })),
                bits: XMM_BITS,
                signed: false,
            },
            Self::Memory(location) => {
                let shifted = if low_bit == 0 {
                    read(location.clone())
                } else {
                    binary(
                        BinaryOp::ShiftRight,
                        read(location.clone()),
                        constant(low_bit),
                        XMM_BITS,
                    )
                };
                if lane_bits == XMM_BITS {
                    shifted
                } else {
                    binary(BinaryOp::And, shifted, lane_mask(lane_bits), XMM_BITS)
                }
            }
        }
    }
}

/// PUNPCKL*/PUNPCKH* (and UNPCK*PS/PD): interleave the low or high halves
/// of the destination and the source, destination lane first.
fn unpack(instruction: &Instruction, lane_bits: u16, high: bool) -> Option<Effect> {
    let destination = Lanes::of(instruction, 0)?;
    let source = Lanes::of(instruction, 1)?;
    let half = u64::from(XMM_BITS / lane_bits / 2);
    let first = if high { half } else { 0 };
    let mut picks = Vec::with_capacity(2 * half as usize);
    for k in 0..half {
        picks.push((&destination, first + k));
        picks.push((&source, first + k));
    }
    write_xmm(instruction, gather(&picks, lane_bits))
}

/// The value whose lane `i` is lane `picks[i].1` of `picks[i].0`.
fn gather(picks: &[(&Lanes, u64)], lane_bits: u16) -> Value {
    let terms = picks
        .iter()
        .enumerate()
        .map(|(position, (lanes, index))| {
            let lane = lanes.lane(*index, lane_bits);
            let at = position as u64 * u64::from(lane_bits);
            if at == 0 {
                lane
            } else {
                binary(BinaryOp::ShiftLeft, lane, constant(at), XMM_BITS)
            }
        })
        .collect();
    or_all(terms, XMM_BITS)
}

/// Each `lane_bits` lane of the register shifted by an immediate count.
/// A logical shift by the lane width or more clears the lane; an
/// arithmetic one fills it with its sign bit (Intel SDM PSRAW/PSRAD).
fn lane_shift(register: Register, lane_bits: u16, op: BinaryOp, count: u64) -> Value {
    let lanes = XMM_BITS / lane_bits;
    if op != BinaryOp::ShiftArithmeticRight && count >= u64::from(lane_bits) {
        return constant(0);
    }
    let count = count.min(u64::from(lane_bits) - 1);
    let terms = (0..lanes)
        .map(|lane| {
            let low_bit = lane * lane_bits;
            let value = read(Location::Register {
                slice: xmm_slice(register, low_bit as u8, lane_bits),
            });
            let shifted = binary(
                op,
                value,
                Value::Constant {
                    value: count,
                    bits: lane_bits,
                },
                lane_bits,
            );
            let wide = Value::Extend {
                value: Box::new(shifted),
                bits: XMM_BITS,
                signed: false,
            };
            if low_bit == 0 {
                wide
            } else {
                binary(
                    BinaryOp::ShiftLeft,
                    wide,
                    constant(u64::from(low_bit)),
                    XMM_BITS,
                )
            }
        })
        .collect();
    or_all(terms, XMM_BITS)
}

/// OR of the terms as a balanced tree, so that the expression stays shallow.
fn or_all(mut terms: Vec<Value>, bits: u16) -> Value {
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.into_iter();
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => binary(BinaryOp::Or, left, right, bits),
                None => left,
            });
        }
        terms = next;
    }
    terms.pop().unwrap_or(Value::Constant { value: 0, bits })
}

fn constant(value: u64) -> Value {
    Value::Constant {
        value,
        bits: XMM_BITS,
    }
}

/// The low `lane_bits` bits set, as a 128-bit value.
fn lane_mask(lane_bits: u16) -> Value {
    if lane_bits >= 64 {
        // 2^64 - 1, zero-extended.
        constant(u64::MAX)
    } else {
        constant((1u64 << lane_bits) - 1)
    }
}

/// All 128 bits set: zero minus one, wrapped to 128 bits.
fn all_ones() -> Value {
    binary(BinaryOp::Subtract, constant(0), constant(1), XMM_BITS)
}

fn immediate(instruction: &Instruction, operand: u32) -> Option<u64> {
    (instruction.op_kind(operand) == OpKind::Immediate8)
        .then(|| u64::from(instruction.immediate8()))
}

fn xmm_register(instruction: &Instruction, operand: u32) -> Option<Register> {
    (instruction.op_kind(operand) == OpKind::Register)
        .then(|| instruction.op_register(operand))
        .filter(|register| register.is_xmm() && register.number() < 16)
}

fn xmm_source(instruction: &Instruction, operand: u32) -> Option<Location> {
    match instruction.op_kind(operand) {
        OpKind::Register => xmm_register(instruction, operand).map(|register| Location::Register {
            slice: xmm_slice(register, 0, XMM_BITS),
        }),
        OpKind::Memory => memory(instruction, XMM_BITS),
        _ => None,
    }
}

fn memory(instruction: &Instruction, bits: u16) -> Option<Location> {
    Some(Location::Memory {
        address: effective_address_with_absolute(instruction, true)?,
        bits,
    })
}

fn xmm_slice(register: Register, low_bit: u8, bits: u16) -> RegisterSlice {
    RegisterSlice {
        root: format!("xmm{}", register.number()).into(),
        low_bit,
        // 128 does not fit a slice's width field as a lane count, but it
        // does as a bit count.
        bits: bits as u8,
    }
}

fn whole(register: Register) -> Value {
    read(Location::Register {
        slice: xmm_slice(register, 0, XMM_BITS),
    })
}

fn write_whole(register: Register, value: Value) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: xmm_slice(register, 0, XMM_BITS),
        },
        value,
        zero_extend_upper: false,
    }
}

fn write_xmm(instruction: &Instruction, value: Value) -> Option<Effect> {
    Some(write_whole(xmm_register(instruction, 0)?, value))
}

#[cfg(test)]
mod tests {
    //! Each instruction is lifted from its encoding and run by the reference
    //! evaluator from a seeded state. The expected results are computed here
    //! from the Intel SDM operation pseudocode with plain integer
    //! arithmetic, independently of the lifter's expressions.

    use super::super::{
        FunctionIr, InstructionRecord, IrBlock, NATIVE_COVERAGE_IR_SCHEMA_VERSION,
        lift_record_for_schema,
    };
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::decompile::eval;

    const SEED: u64 = 0x5eed_1234;

    fn record(bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address: 0x1000,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::smallvec![0x1000 + bytes.len() as u64],
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    /// Run one instruction; return the machine before and after.
    fn run(bytes: &[u8]) -> (eval::Machine, eval::Machine) {
        let lifted = lift_record_for_schema(&record(bytes), NATIVE_COVERAGE_IR_SCHEMA_VERSION);
        assert_eq!(
            lifted.status,
            super::super::LiftStatus::Exact,
            "{bytes:02x?}"
        );
        let ir = FunctionIr {
            schema_version: NATIVE_COVERAGE_IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: 0x1000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions: vec![lifted],
            }],
            exact_count: 1,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let after = eval::run_ir(&ir, SEED, 4).expect("modeled").machine;
        (eval::Machine::new(SEED), after)
    }

    fn reg(machine: &eval::Machine, root: &str) -> u128 {
        machine.register(root).expect("known register")
    }

    fn lane(value: u128, index: u32, bits: u32) -> u128 {
        (value >> (index * bits)) & ((1u128 << bits) - 1)
    }

    fn assemble(lanes: &[u128], bits: u32) -> u128 {
        lanes
            .iter()
            .enumerate()
            .fold(0, |acc, (i, lane)| acc | (lane << (i as u32 * bits)))
    }

    #[test]
    fn unpacks_interleave_destination_and_source_lanes() {
        // (bytes, lane bits, high half)
        let cases: &[(&[u8], u32, bool)] = &[
            (&[0x66, 0x0f, 0x60, 0xc1], 8, false),  // punpcklbw xmm0,xmm1
            (&[0x66, 0x0f, 0x61, 0xc1], 16, false), // punpcklwd
            (&[0x66, 0x0f, 0x62, 0xc1], 32, false), // punpckldq
            (&[0x66, 0x0f, 0x6c, 0xc1], 64, false), // punpcklqdq
            (&[0x66, 0x0f, 0x68, 0xc1], 8, true),   // punpckhbw
            (&[0x66, 0x0f, 0x69, 0xc1], 16, true),  // punpckhwd
            (&[0x66, 0x0f, 0x6a, 0xc1], 32, true),  // punpckhdq
            (&[0x66, 0x0f, 0x6d, 0xc1], 64, true),  // punpckhqdq
            (&[0x0f, 0x14, 0xc1], 32, false),       // unpcklps
            (&[0x66, 0x0f, 0x14, 0xc1], 64, false), // unpcklpd
            (&[0x0f, 0x15, 0xc1], 32, true),        // unpckhps
            (&[0x66, 0x0f, 0x15, 0xc1], 64, true),  // unpckhpd
        ];
        for &(bytes, bits, high) in cases {
            let (before, after) = run(bytes);
            let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
            let half = 64 / bits;
            let first = if high { half } else { 0 };
            let lanes: Vec<u128> = (0..half)
                .flat_map(|k| [lane(d, first + k, bits), lane(s, first + k, bits)])
                .collect();
            assert_eq!(reg(&after, "xmm0"), assemble(&lanes, bits), "{bytes:02x?}");
            assert_eq!(reg(&after, "xmm1"), s);
        }
    }

    #[test]
    fn shuffles_select_lanes_by_immediate() {
        // pshufd xmm0,xmm1,0x1b: lanes 3,2,1,0 of the source.
        let (before, after) = run(&[0x66, 0x0f, 0x70, 0xc1, 0x1b]);
        let s = reg(&before, "xmm1");
        let expected = assemble(
            &[
                lane(s, 3, 32),
                lane(s, 2, 32),
                lane(s, 1, 32),
                lane(s, 0, 32),
            ],
            32,
        );
        assert_eq!(reg(&after, "xmm0"), expected);
        // pshuflw xmm0,xmm1,0x1b: words 3,2,1,0, then the source's high qword.
        let (before, after) = run(&[0xf2, 0x0f, 0x70, 0xc1, 0x1b]);
        let s = reg(&before, "xmm1");
        let mut words: Vec<u128> = [3, 2, 1, 0].iter().map(|&i| lane(s, i, 16)).collect();
        words.extend((4..8).map(|i| lane(s, i, 16)));
        assert_eq!(reg(&after, "xmm0"), assemble(&words, 16));
        // pshufhw xmm0,xmm1,0x1b: the low qword, then words 7,6,5,4.
        let (before, after) = run(&[0xf3, 0x0f, 0x70, 0xc1, 0x1b]);
        let s = reg(&before, "xmm1");
        let mut words: Vec<u128> = (0..4).map(|i| lane(s, i, 16)).collect();
        words.extend([7, 6, 5, 4].iter().map(|&i| lane(s, i, 16)));
        assert_eq!(reg(&after, "xmm0"), assemble(&words, 16));
        // shufps xmm0,xmm1,0x4e: d[2], d[3], s[0], s[1].
        let (before, after) = run(&[0x0f, 0xc6, 0xc1, 0x4e]);
        let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
        let expected = assemble(
            &[
                lane(d, 2, 32),
                lane(d, 3, 32),
                lane(s, 0, 32),
                lane(s, 1, 32),
            ],
            32,
        );
        assert_eq!(reg(&after, "xmm0"), expected);
        // shufpd xmm0,xmm1,1: d[1], s[0].
        let (before, after) = run(&[0x66, 0x0f, 0xc6, 0xc1, 0x01]);
        let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(&[lane(d, 1, 64), lane(s, 0, 64)], 64)
        );
    }

    #[test]
    fn half_moves_replace_one_quadword() {
        // movhlps xmm0,xmm1: low qword of xmm0 from the high qword of xmm1.
        let (before, after) = run(&[0x0f, 0x12, 0xc1]);
        let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(&[lane(s, 1, 64), lane(d, 1, 64)], 64)
        );
        // movlhps xmm0,xmm1: high qword of xmm0 from the low qword of xmm1.
        let (before, after) = run(&[0x0f, 0x16, 0xc1]);
        let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(&[lane(d, 0, 64), lane(s, 0, 64)], 64)
        );
        // movhps xmm0,[rax]: high qword from memory.
        let (before, after) = run(&[0x0f, 0x16, 0x00]);
        let address = reg(&before, "rax") as u64;
        let loaded = before.load(address, 64).expect("seeded memory");
        let d = reg(&before, "xmm0");
        assert_eq!(reg(&after, "xmm0"), assemble(&[lane(d, 0, 64), loaded], 64));
        // movlps xmm0,[rax]: low qword from memory, high qword kept.
        let (before, after) = run(&[0x0f, 0x12, 0x00]);
        let address = reg(&before, "rax") as u64;
        let loaded = before.load(address, 64).expect("seeded memory");
        let d = reg(&before, "xmm0");
        assert_eq!(reg(&after, "xmm0"), assemble(&[loaded, lane(d, 1, 64)], 64));
        // movhps [rax],xmm0: memory receives the high qword.
        let (before, after) = run(&[0x0f, 0x17, 0x00]);
        let address = reg(&before, "rax") as u64;
        assert_eq!(
            after.load(address, 64),
            Some(lane(reg(&before, "xmm0"), 1, 64))
        );
    }

    #[test]
    fn whole_register_and_lane_shifts_follow_the_count_rules() {
        let x = |machine: &eval::Machine| reg(machine, "xmm0");
        // psrldq xmm0,3 and pslldq xmm0,5 shift bytes; a count over 15 clears.
        let (before, after) = run(&[0x66, 0x0f, 0x73, 0xd8, 0x03]);
        assert_eq!(x(&after), x(&before) >> 24);
        let (before, after) = run(&[0x66, 0x0f, 0x73, 0xf8, 0x05]);
        assert_eq!(x(&after), x(&before) << 40);
        let (_, after) = run(&[0x66, 0x0f, 0x73, 0xd8, 0x10]);
        assert_eq!(x(&after), 0);
        // (bytes, lane bits, kind: 0 left, 1 logical right, 2 arithmetic right, count)
        let cases: &[(&[u8], u32, u8, u32)] = &[
            (&[0x66, 0x0f, 0x71, 0xf0, 0x03], 16, 0, 3), // psllw xmm0,3
            (&[0x66, 0x0f, 0x71, 0xd0, 0x03], 16, 1, 3), // psrlw xmm0,3
            (&[0x66, 0x0f, 0x71, 0xe0, 0x03], 16, 2, 3), // psraw xmm0,3
            (&[0x66, 0x0f, 0x71, 0xe0, 0x20], 16, 2, 32), // psraw xmm0,32: sign fill
            (&[0x66, 0x0f, 0x72, 0xd0, 0x05], 32, 1, 5), // psrld xmm0,5
            (&[0x66, 0x0f, 0x72, 0xe0, 0x21], 32, 2, 33), // psrad xmm0,33
            (&[0x66, 0x0f, 0x72, 0xf0, 0x1f], 32, 0, 31), // pslld xmm0,31
            (&[0x66, 0x0f, 0x73, 0xd0, 0x40], 64, 1, 64), // psrlq xmm0,64: zero
            (&[0x66, 0x0f, 0x73, 0xf0, 0x07], 64, 0, 7), // psllq xmm0,7
        ];
        for &(bytes, bits, kind, count) in cases {
            let (before, after) = run(bytes);
            let v = x(&before);
            let mask = (1u128 << bits) - 1;
            let lanes: Vec<u128> = (0..128 / bits)
                .map(|i| {
                    let lane = lane(v, i, bits);
                    match kind {
                        0 if count >= bits => 0,
                        0 => (lane << count) & mask,
                        1 if count >= bits => 0,
                        1 => lane >> count,
                        _ => {
                            let negative = lane >> (bits - 1) == 1;
                            let count = count.min(bits - 1);
                            let shifted = lane >> count;
                            if negative {
                                (shifted | (mask << (bits - count))) & mask
                            } else {
                                shifted
                            }
                        }
                    }
                })
                .collect();
            assert_eq!(x(&after), assemble(&lanes, bits), "{bytes:02x?}");
        }
    }

    #[test]
    fn logic_inserts_extracts_and_sign_masks() {
        // pandn xmm0,xmm1: (not xmm0) and xmm1.
        let (before, after) = run(&[0x66, 0x0f, 0xdf, 0xc1]);
        let (d, s) = (reg(&before, "xmm0"), reg(&before, "xmm1"));
        assert_eq!(reg(&after, "xmm0"), !d & s);
        // pinsrw xmm0,ecx,3: word 3 from cx.
        let (before, after) = run(&[0x66, 0x0f, 0xc4, 0xc1, 0x03]);
        let d = reg(&before, "xmm0");
        let cx = reg(&before, "rcx") & 0xffff;
        assert_eq!(reg(&after, "xmm0"), (d & !(0xffff << 48)) | (cx << 48));
        // pextrw eax,xmm1,5: word 5, zero-extended into rax.
        let (before, after) = run(&[0x66, 0x0f, 0xc5, 0xc1, 0x05]);
        assert_eq!(reg(&after, "rax"), lane(reg(&before, "xmm1"), 5, 16));
        // pmovmskb, movmskps, movmskpd eax,xmm1: the sign bit of each lane.
        for (bytes, bits) in [
            (&[0x66, 0x0f, 0xd7, 0xc1][..], 8u32),
            (&[0x0f, 0x50, 0xc1], 32),
            (&[0x66, 0x0f, 0x50, 0xc1], 64),
        ] {
            let (before, after) = run(bytes);
            let s = reg(&before, "xmm1");
            let expected = (0..128 / bits).fold(0u128, |acc, i| {
                acc | (((s >> (i * bits + bits - 1)) & 1) << i)
            });
            assert_eq!(reg(&after, "rax"), expected, "{bytes:02x?}");
        }
    }

    #[test]
    fn vex_and_mmx_forms_are_left_to_other_lifters() {
        use iced_x86::{Decoder, DecoderOptions};
        for bytes in [
            &[0xc5, 0xf9, 0x6c, 0xc1][..], // vpunpcklqdq xmm0,xmm0,xmm1
            &[0x0f, 0x62, 0xc1],           // punpckldq mm0,mm1
            &[0x0f, 0x70, 0xc1, 0x1b],     // pshufw mm0,mm1,0x1b
        ] {
            let instruction = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE).decode();
            assert!(super::lift(&instruction).is_none(), "{bytes:02x?}");
        }
    }
}
