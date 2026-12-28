//! Whole-function x87 FPU stack-depth IR lifting for 32-bit x86.
//!
//! Compiled 32-bit x86 code (MSVC, GCC, Clang) uses a static x87 register stack
//! depth `d in 0..=8` at every program point:
//! - Function entry starts at depth `0`.
//! - A floating-point return (`double` / `float` in `st(0)`) exits at depth `1`.
//! - Using absolute slot registers `st0..st7` indexed as `slot = depth - 1 - i`
//!   maps `st(0)` at depth `1` directly to `"st0"` (matching the ABI's
//!   `fp_ret: &["st0"]` and `x86_32_results::Leaves::St0`), avoids emitting
//!   synthetic stack-shift copies on every push/pop, and remains exact whenever
//!   CFG predecessors agree on stack depth.
//!
//! Any block whose incoming stack depth conflicts across predecessors, or any
//! instruction that would underflow/overflow `0..=8` or uses an unmodeled form,
//! is left untouched (retaining its existing opaque/bounded-opaque IR) so
//! soundness is never compromised.

use std::collections::{HashMap, HashSet};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::ir::{
    Effect, EffectiveAddress, EffectiveAddressParts, IrBlock, LiftStatus, Location, RegisterName,
    RegisterSlice, SelectCondition, Value, X87FloatOp, X87OperandKind, decode_hex_into,
};

const ST_REGS: [&str; 8] = ["st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7"];

fn st_slice(slot: u8) -> RegisterSlice {
    RegisterSlice {
        root: RegisterName::new(ST_REGS[usize::from(slot & 7)]),
        low_bit: 0,
        bits: 64,
    }
}

fn st_loc(slot: u8) -> Location {
    Location::Register {
        slice: st_slice(slot),
    }
}

fn word_reg(root: &'static str) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: RegisterName::new(root),
            low_bit: 0,
            bits: 16,
        },
    }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn decode_record(record: &InstructionRecord) -> Option<Instruction> {
    let mut bytes = [0u8; 15];
    let len = decode_hex_into(&record.bytes, &mut bytes)?;
    if len != record.size as usize || !(1..=15).contains(&len) {
        return None;
    }
    let mut decoder = Decoder::with_ip(32, &bytes[..len], record.address, DecoderOptions::NONE);
    let instruction = decoder.decode();
    (!instruction.is_invalid() && instruction.len() == len).then_some(instruction)
}

fn is_x87_mnemonic(m: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        m,
        Fld | Fild
            | Fldz
            | Fld1
            | Fldpi
            | Fldl2t
            | Fldl2e
            | Fldlg2
            | Fldln2
            | Fst
            | Fstp
            | Fist
            | Fistp
            | Fisttp
            | Fadd
            | Faddp
            | Fiadd
            | Fsub
            | Fsubp
            | Fisub
            | Fsubr
            | Fsubrp
            | Fisubr
            | Fmul
            | Fmulp
            | Fimul
            | Fdiv
            | Fdivp
            | Fidiv
            | Fdivr
            | Fdivrp
            | Fidivr
            | Fabs
            | Fchs
            | Fsqrt
            | Frndint
            | Fscale
            | Fsin
            | Fcos
            | Fsincos
            | Fptan
            | Fpatan
            | Fyl2x
            | Fyl2xp1
            | F2xm1
            | Fprem
            | Fprem1
            | Fxch
            | Ffree
            | Ffreep
            | Fincstp
            | Fdecstp
            | Fnop
            | Wait
            | Fnclex
            | Fnstcw
            | Fldcw
            | Fnstsw
            | Fcomi
            | Fcomip
            | Fucomi
            | Fucomip
            | Fcom
            | Fcomp
            | Fcompp
            | Fucom
            | Fucomp
            | Fucompp
            | Ficom
            | Ficomp
            | Ftst
            | Fxam
            | Fcmovb
            | Fcmove
            | Fcmovbe
            | Fcmovu
            | Fcmovnb
            | Fcmovne
            | Fcmovnbe
            | Fcmovnu
    )
}

fn st_index(reg: Register) -> Option<u8> {
    match reg {
        Register::ST0 => Some(0),
        Register::ST1 => Some(1),
        Register::ST2 => Some(2),
        Register::ST3 => Some(3),
        Register::ST4 => Some(4),
        Register::ST5 => Some(5),
        Register::ST6 => Some(6),
        Register::ST7 => Some(7),
        _ => None,
    }
}

fn gpr32_slice(reg: Register) -> Option<RegisterSlice> {
    let root = match reg {
        Register::EAX => "eax",
        Register::EBX => "ebx",
        Register::ECX => "ecx",
        Register::EDX => "edx",
        Register::ESP => "esp",
        Register::EBP => "ebp",
        Register::ESI => "esi",
        Register::EDI => "edi",
        _ => return None,
    };
    Some(RegisterSlice {
        root: RegisterName::new(root),
        low_bit: 0,
        bits: 32,
    })
}

fn mem_location(instruction: &Instruction, bits: u16) -> Option<Location> {
    let segment = match instruction.segment_prefix() {
        Register::None => None,
        Register::FS => Some("fs".to_owned()),
        Register::GS => Some("gs".to_owned()),
        _ => return None,
    };
    let base = match instruction.memory_base() {
        Register::None => None,
        reg => Some(gpr32_slice(reg)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        reg => Some(gpr32_slice(reg)?),
    };
    let scale = if index.is_some() {
        instruction.memory_index_scale()
    } else {
        1
    };
    let (displacement, absolute) = if base.is_none() && index.is_none() {
        (0, Some(u64::from(instruction.memory_displacement32())))
    } else {
        (i64::from(instruction.memory_displacement32() as i32), None)
    };
    Some(Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment,
            base,
            index,
            index_signed: false,
            scale,
            displacement,
            address_bits: 32,
            linear_bits: None,
            absolute,
        }),
        bits,
    })
}

fn mem_bits(instruction: &Instruction) -> Option<u16> {
    match instruction.memory_size().size() {
        2 => Some(16),
        4 => Some(32),
        8 => Some(64),
        10 => Some(80),
        _ => None,
    }
}

/// Minimum stack depth required BEFORE `instruction` and signed depth change.
fn x87_stack_shape(instruction: &Instruction) -> Option<(u8, i8)> {
    use Mnemonic::*;
    let m = instruction.mnemonic();
    let op_count = instruction.op_count();
    let reg_idx = |i: u32| -> Option<u8> {
        (i < op_count && instruction.op_kind(i) == OpKind::Register)
            .then(|| st_index(instruction.op_register(i)))
            .flatten()
    };
    let min_for = |idx: u8| idx + 1;
    Some(match m {
        Fld => {
            let min = match instruction.op0_kind() {
                OpKind::Register => min_for(reg_idx(0)?),
                OpKind::Memory => 0,
                _ => return None,
            };
            (min, 1)
        }
        Fild | Fldz | Fld1 | Fldpi | Fldl2t | Fldl2e | Fldlg2 | Fldln2 => (0, 1),
        Fst => {
            let min = match instruction.op0_kind() {
                OpKind::Register => min_for(reg_idx(0)?).max(1),
                OpKind::Memory => 1,
                _ => return None,
            };
            (min, 0)
        }
        Fstp => {
            let min = match instruction.op0_kind() {
                OpKind::Register => min_for(reg_idx(0)?).max(1),
                OpKind::Memory => 1,
                _ => return None,
            };
            (min, -1)
        }
        Fist => (1, 0),
        Fistp | Fisttp => (1, -1),
        Fadd | Fsub | Fsubr | Fmul | Fdiv | Fdivr => {
            if op_count == 1 {
                (1, 0)
            } else if op_count == 2 {
                let a = reg_idx(0)?;
                let b = reg_idx(1)?;
                (min_for(a.max(b)), 0)
            } else {
                return None;
            }
        }
        Faddp | Fsubp | Fsubrp | Fmulp | Fdivp | Fdivrp => {
            let dst = if op_count == 0 { 1 } else { reg_idx(0)? };
            (min_for(dst).max(2), -1)
        }
        Fiadd | Fisub | Fisubr | Fimul | Fidiv | Fidivr => (1, 0),
        Fabs | Fchs | Fsqrt | Frndint | Fsin | Fcos | F2xm1 | Ftst | Fxam => (1, 0),
        Fscale | Fprem | Fprem1 => (2, 0),
        Fpatan | Fyl2x | Fyl2xp1 => (2, -1),
        Fptan | Fsincos => (1, 1),
        Fxch => {
            // iced_x86 decodes `fxch st(i)` as 2 operands (`ST0, STi`).
            let i = if op_count >= 2 {
                reg_idx(1)?
            } else if op_count == 1 {
                reg_idx(0)?
            } else {
                1
            };
            (min_for(i).max(1), 0)
        }
        Ffree => (0, 0),
        Ffreep => (1, -1),
        Fincstp => (1, -1),
        // `fdecstp` rotates TOP mod 8 exposing `st(7)`, which a linear stack-depth
        // model cannot represent soundly — keep it unlifted (`Opaque`).
        Fdecstp => return None,
        Fnop | Wait | Fnclex | Fnstcw | Fldcw | Fnstsw => (0, 0),
        Fcomi | Fucomi => {
            let b = if op_count >= 2 { reg_idx(1)? } else { 1 };
            (min_for(b).max(1), 0)
        }
        Fcomip | Fucomip => {
            let b = if op_count >= 2 { reg_idx(1)? } else { 1 };
            (min_for(b).max(1), -1)
        }
        Fcom | Fucom => {
            let min = if op_count == 0 {
                2
            } else if op_count >= 2 && instruction.op1_kind() == OpKind::Register {
                min_for(reg_idx(1)?).max(1)
            } else if instruction.op0_kind() == OpKind::Register {
                min_for(reg_idx(0)?).max(1)
            } else {
                1
            };
            (min, 0)
        }
        Fcomp | Fucomp => {
            let min = if op_count == 0 {
                2
            } else if op_count >= 2 && instruction.op1_kind() == OpKind::Register {
                min_for(reg_idx(1)?).max(1)
            } else if instruction.op0_kind() == OpKind::Register {
                min_for(reg_idx(0)?).max(1)
            } else {
                1
            };
            (min, -1)
        }
        Fcompp | Fucompp => (2, -2),
        Ficom => (1, 0),
        Ficomp => (1, -1),
        Fcmovb | Fcmove | Fcmovbe | Fcmovu | Fcmovnb | Fcmovne | Fcmovnbe | Fcmovnu => {
            let b = reg_idx(1)?;
            (min_for(b).max(1), 0)
        }
        _ => return None,
    })
}

/// Simulate forward x87 stack depth from `after_call` along single-successor
/// chains starting at `cur` vs `cur + 1`. If starting at `cur` underflows an
/// x87 instruction (e.g. `call get_float; fld [ebp-8]; fcomip st, st(1)`) while
/// starting at `cur + 1` stays valid, the call necessarily returned in `st(0)`.
fn call_produces_st0(
    graph: &FunctionGraph,
    decoded: &[Vec<Option<Instruction>>],
    starts: &HashMap<u64, usize>,
    block_idx: usize,
    after_call: usize,
    cur: u8,
) -> bool {
    if cur >= 8 {
        return false;
    }
    let mut b_idx = block_idx;
    let mut start_i = after_call;
    let mut steps = 0usize;
    let mut d0 = i16::from(cur);
    let mut d1 = i16::from(cur + 1);
    let mut d0_underflowed = false;
    let mut seen_x87 = 0usize;
    loop {
        steps += 1;
        if steps > 12 {
            return d0_underflowed;
        }
        let block = &graph.blocks[b_idx];
        for insn in decoded[b_idx][start_i..].iter().flatten() {
            if matches!(
                insn.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall | FlowControl::Return
            ) {
                return d0_underflowed;
            }
            if is_x87_mnemonic(insn.mnemonic()) {
                let Some((min, delta)) = x87_stack_shape(insn) else {
                    return d0_underflowed;
                };
                if min == 0 && delta == 0 {
                    continue;
                }
                seen_x87 += 1;
                if seen_x87 > 32 {
                    return d0_underflowed;
                }
                if d1 < i16::from(min) || !(0..=8).contains(&(d1 + i16::from(delta))) {
                    return false;
                }
                d1 += i16::from(delta);
                if !d0_underflowed {
                    if d0 < i16::from(min) || !(0..=8).contains(&(d0 + i16::from(delta))) {
                        d0_underflowed = true;
                    } else {
                        d0 += i16::from(delta);
                    }
                }
                // Once `d0` underflowed and `d1` stayed valid through the
                // consuming instruction, we have proven the call produced st(0).
                if d0_underflowed && d1 == 0 {
                    return true;
                }
            }
        }
        if block.successors.len() == 1
            && let Some(&next) = starts.get(&block.successors[0])
            && next != b_idx
        {
            b_idx = next;
            start_i = 0;
        } else {
            return d0_underflowed;
        }
    }
}

fn slot_for(depth: u8, st_i: u8) -> Option<u8> {
    depth.checked_sub(1)?.checked_sub(st_i)
}

fn lift_one_x87(instruction: &Instruction, depth: u8) -> Option<(Vec<Effect>, u8)> {
    use Mnemonic::*;
    let m = instruction.mnemonic();
    let (min_depth, delta) = x87_stack_shape(instruction)?;
    if depth < min_depth {
        return None;
    }
    let next_i16 = i16::from(depth) + i16::from(delta);
    if !(0..=8).contains(&next_i16) {
        return None;
    }
    let next_depth = next_i16 as u8;
    let op_count = instruction.op_count();

    let push_slot = depth; // valid whenever delta >= 1 (since depth + 1 <= 8 => depth <= 7)
    let top = |i: u8| slot_for(depth, i);

    let float_const = |v: f64| Value::Constant {
        value: v.to_bits(),
        bits: 64,
    };

    let effects = match m {
        Fldz => vec![write(st_loc(push_slot), float_const(0.0))],
        Fld1 => vec![write(st_loc(push_slot), float_const(1.0))],
        Fldpi => vec![write(st_loc(push_slot), float_const(std::f64::consts::PI))],
        Fldl2t => vec![write(
            st_loc(push_slot),
            float_const(std::f64::consts::LOG2_10),
        )],
        Fldl2e => vec![write(
            st_loc(push_slot),
            float_const(std::f64::consts::LOG2_E),
        )],
        Fldlg2 => vec![write(
            st_loc(push_slot),
            float_const(std::f64::consts::LOG10_2),
        )],
        Fldln2 => vec![write(
            st_loc(push_slot),
            float_const(std::f64::consts::LN_2),
        )],
        Fld => match instruction.op0_kind() {
            OpKind::Register => {
                let src = top(st_index(instruction.op0_register())?)?;
                vec![write(st_loc(push_slot), read(st_loc(src)))]
            }
            OpKind::Memory => {
                let bits = mem_bits(instruction)?;
                let loc = mem_location(instruction, bits)?;
                match bits {
                    32 => vec![Effect::X87Float {
                        op: X87FloatOp::FromF32,
                        operands: vec![read(loc)],
                        destination: Some(st_loc(push_slot)),
                        writes_flags: false,
                        rhs_kind: X87OperandKind::F32,
                    }],
                    64 => vec![write(st_loc(push_slot), read(loc))],
                    80 => vec![Effect::X87Float {
                        op: X87FloatOp::FromF80,
                        operands: vec![read(loc)],
                        destination: Some(st_loc(push_slot)),
                        writes_flags: false,
                        rhs_kind: X87OperandKind::F64,
                    }],
                    _ => return None,
                }
            }
            _ => return None,
        },
        Fild => {
            let bits = mem_bits(instruction)?;
            if !matches!(bits, 16 | 32 | 64) {
                return None;
            }
            let loc = mem_location(instruction, bits)?;
            vec![Effect::X87Float {
                op: X87FloatOp::FromSignedInt,
                operands: vec![read(loc)],
                destination: Some(st_loc(push_slot)),
                writes_flags: false,
                rhs_kind: X87OperandKind::SignedInt,
            }]
        }
        Fst | Fstp => {
            let src = top(0)?;
            match instruction.op0_kind() {
                OpKind::Register => {
                    let idx = st_index(instruction.op0_register())?;
                    if idx == 0 {
                        vec![Effect::Nop]
                    } else {
                        let dst = top(idx)?;
                        vec![write(st_loc(dst), read(st_loc(src)))]
                    }
                }
                OpKind::Memory => {
                    let bits = mem_bits(instruction)?;
                    let loc = mem_location(instruction, bits)?;
                    match bits {
                        32 => vec![Effect::X87Float {
                            op: X87FloatOp::ToF32,
                            operands: vec![read(st_loc(src))],
                            destination: Some(loc),
                            writes_flags: false,
                            rhs_kind: X87OperandKind::F64,
                        }],
                        64 => vec![write(loc, read(st_loc(src)))],
                        80 => vec![Effect::X87Float {
                            op: X87FloatOp::ToF80,
                            operands: vec![read(st_loc(src))],
                            destination: Some(loc),
                            writes_flags: false,
                            rhs_kind: X87OperandKind::F64,
                        }],
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        Fist | Fistp | Fisttp => {
            let src = top(0)?;
            let bits = mem_bits(instruction)?;
            if !matches!(bits, 16 | 32 | 64) {
                return None;
            }
            let loc = mem_location(instruction, bits)?;
            let op = if m == Fisttp {
                X87FloatOp::ToSignedIntTrunc
            } else {
                X87FloatOp::ToSignedInt
            };
            vec![Effect::X87Float {
                op,
                operands: vec![read(st_loc(src))],
                destination: Some(loc),
                writes_flags: false,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fadd | Faddp | Fsub | Fsubp | Fsubr | Fsubrp | Fmul | Fmulp | Fdiv | Fdivp | Fdivr
        | Fdivrp => {
            let (op, reversed) = match m {
                Fadd | Faddp => (X87FloatOp::Add, false),
                Fsub | Fsubp => (X87FloatOp::Subtract, false),
                Fsubr | Fsubrp => (X87FloatOp::Subtract, true),
                Fmul | Fmulp => (X87FloatOp::Multiply, false),
                Fdiv | Fdivp => (X87FloatOp::Divide, false),
                Fdivr | Fdivrp => (X87FloatOp::Divide, true),
                _ => unreachable!(),
            };
            if op_count == 1 && instruction.op0_kind() == OpKind::Memory {
                let bits = mem_bits(instruction)?;
                let rhs_kind = match bits {
                    32 => X87OperandKind::F32,
                    64 => X87OperandKind::F64,
                    _ => return None,
                };
                let loc = mem_location(instruction, bits)?;
                let s0 = top(0)?;
                let (lhs, rhs) = if reversed {
                    (read(loc), read(st_loc(s0)))
                } else {
                    (read(st_loc(s0)), read(loc))
                };
                vec![Effect::X87Float {
                    op,
                    operands: vec![lhs, rhs],
                    destination: Some(st_loc(s0)),
                    writes_flags: false,
                    rhs_kind,
                }]
            } else {
                let (dst_i, src_i) = if op_count == 0 {
                    (1, 0)
                } else {
                    (
                        st_index(instruction.op0_register())?,
                        st_index(instruction.op1_register())?,
                    )
                };
                let dst = top(dst_i)?;
                let src = top(src_i)?;
                let (lhs, rhs) = if reversed {
                    (read(st_loc(src)), read(st_loc(dst)))
                } else {
                    (read(st_loc(dst)), read(st_loc(src)))
                };
                vec![Effect::X87Float {
                    op,
                    operands: vec![lhs, rhs],
                    destination: Some(st_loc(dst)),
                    writes_flags: false,
                    rhs_kind: X87OperandKind::F64,
                }]
            }
        }
        Fiadd | Fisub | Fisubr | Fimul | Fidiv | Fidivr => {
            let (op, reversed) = match m {
                Fiadd => (X87FloatOp::Add, false),
                Fisub => (X87FloatOp::Subtract, false),
                Fisubr => (X87FloatOp::Subtract, true),
                Fimul => (X87FloatOp::Multiply, false),
                Fidiv => (X87FloatOp::Divide, false),
                Fidivr => (X87FloatOp::Divide, true),
                _ => unreachable!(),
            };
            let bits = mem_bits(instruction)?;
            if !matches!(bits, 16 | 32) {
                return None;
            }
            let loc = mem_location(instruction, bits)?;
            let s0 = top(0)?;
            let (lhs, rhs) = if reversed {
                (read(loc), read(st_loc(s0)))
            } else {
                (read(st_loc(s0)), read(loc))
            };
            vec![Effect::X87Float {
                op,
                operands: vec![lhs, rhs],
                destination: Some(st_loc(s0)),
                writes_flags: false,
                rhs_kind: X87OperandKind::SignedInt,
            }]
        }
        Fabs | Fchs | Fsqrt | Frndint | Fsin | Fcos | F2xm1 => {
            let op = match m {
                Fabs => X87FloatOp::Abs,
                Fchs => X87FloatOp::Negate,
                Fsqrt => X87FloatOp::Sqrt,
                Frndint => X87FloatOp::RoundInt,
                Fsin => X87FloatOp::Sin,
                Fcos => X87FloatOp::Cos,
                F2xm1 => X87FloatOp::Exp2Minus1,
                _ => unreachable!(),
            };
            let s0 = top(0)?;
            vec![Effect::X87Float {
                op,
                operands: vec![read(st_loc(s0))],
                destination: Some(st_loc(s0)),
                writes_flags: false,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fscale | Fprem | Fprem1 => {
            let op = match m {
                Fscale => X87FloatOp::Scale,
                Fprem => X87FloatOp::Rem,
                Fprem1 => X87FloatOp::RemNearest,
                _ => unreachable!(),
            };
            let s0 = top(0)?;
            let s1 = top(1)?;
            vec![Effect::X87Float {
                op,
                operands: vec![read(st_loc(s0)), read(st_loc(s1))],
                destination: Some(st_loc(s0)),
                writes_flags: false,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fpatan | Fyl2x | Fyl2xp1 => {
            let op = match m {
                Fpatan => X87FloatOp::Atan2,
                Fyl2x => X87FloatOp::Log2Mul,
                Fyl2xp1 => X87FloatOp::Log2Plus1Mul,
                _ => unreachable!(),
            };
            let s0 = top(0)?;
            let s1 = top(1)?;
            vec![Effect::X87Float {
                op,
                operands: vec![read(st_loc(s1)), read(st_loc(s0))],
                destination: Some(st_loc(s1)),
                writes_flags: false,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fptan => {
            let s0 = top(0)?;
            vec![
                Effect::X87Float {
                    op: X87FloatOp::Tan,
                    operands: vec![read(st_loc(s0))],
                    destination: Some(st_loc(s0)),
                    writes_flags: false,
                    rhs_kind: X87OperandKind::F64,
                },
                write(st_loc(push_slot), float_const(1.0)),
            ]
        }
        Fsincos => {
            let s0 = top(0)?;
            vec![
                Effect::X87Float {
                    op: X87FloatOp::Sin,
                    operands: vec![read(st_loc(s0))],
                    destination: Some(st_loc(s0)),
                    writes_flags: false,
                    rhs_kind: X87OperandKind::F64,
                },
                Effect::X87Float {
                    op: X87FloatOp::Cos,
                    operands: vec![read(st_loc(s0))],
                    destination: Some(st_loc(push_slot)),
                    writes_flags: false,
                    rhs_kind: X87OperandKind::F64,
                },
            ]
        }
        Fxch => {
            // iced_x86 decodes `fxch st(i)` as 2 operands (`ST0, STi`).
            let i = if op_count >= 2 {
                st_index(instruction.op1_register())?
            } else if op_count == 1 {
                st_index(instruction.op0_register())?
            } else {
                1
            };
            if i == 0 {
                vec![Effect::Nop]
            } else {
                let s0 = top(0)?;
                let si = top(i)?;
                vec![
                    write(st_loc(s0), read(st_loc(si))),
                    write(st_loc(si), read(st_loc(s0))),
                ]
            }
        }
        Ffree | Ffreep | Fincstp | Fnop | Wait | Fnclex => vec![Effect::Nop],
        Fnstcw => {
            let loc = mem_location(instruction, 16)?;
            vec![write(loc, read(word_reg("x87_cw")))]
        }
        Fldcw => {
            let loc = mem_location(instruction, 16)?;
            vec![write(word_reg("x87_cw"), read(loc))]
        }
        Fnstsw => match instruction.op0_kind() {
            OpKind::Register if instruction.op0_register() == Register::AX => {
                vec![write(
                    Location::Register {
                        slice: RegisterSlice {
                            root: RegisterName::new("eax"),
                            low_bit: 0,
                            bits: 16,
                        },
                    },
                    read(word_reg("x87_sw")),
                )]
            }
            OpKind::Memory => {
                let loc = mem_location(instruction, 16)?;
                vec![write(loc, read(word_reg("x87_sw")))]
            }
            _ => return None,
        },
        Fcomi | Fcomip | Fucomi | Fucomip => {
            let s0 = top(0)?;
            let bi = if op_count >= 2 {
                st_index(instruction.op1_register())?
            } else {
                1
            };
            let sb = top(bi)?;
            vec![Effect::X87Float {
                op: X87FloatOp::CompareFlags,
                operands: vec![read(st_loc(s0)), read(st_loc(sb))],
                destination: None,
                writes_flags: true,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fcom | Fcomp | Fcompp | Fucom | Fucomp | Fucompp | Ficom | Ficomp | Ftst => {
            let s0 = top(0)?;
            let (rhs, rhs_kind) = if m == Ftst {
                (float_const(0.0), X87OperandKind::F64)
            } else if op_count == 0 {
                (read(st_loc(top(1)?)), X87OperandKind::F64)
            } else if op_count >= 2 && instruction.op1_kind() == OpKind::Register {
                // iced_x86 decodes `fcom/fcomp/fucom/fucomp st(i)` as `(ST0, STi)`.
                (
                    read(st_loc(top(st_index(instruction.op1_register())?)?)),
                    X87OperandKind::F64,
                )
            } else if instruction.op0_kind() == OpKind::Register {
                (
                    read(st_loc(top(st_index(instruction.op0_register())?)?)),
                    X87OperandKind::F64,
                )
            } else {
                let bits = mem_bits(instruction)?;
                let kind = if matches!(m, Ficom | Ficomp) {
                    if !matches!(bits, 16 | 32) {
                        return None;
                    }
                    X87OperandKind::SignedInt
                } else {
                    match bits {
                        32 => X87OperandKind::F32,
                        64 => X87OperandKind::F64,
                        _ => return None,
                    }
                };
                (read(mem_location(instruction, bits)?), kind)
            };
            vec![Effect::X87Float {
                op: X87FloatOp::CompareStatus,
                operands: vec![read(st_loc(s0)), rhs],
                destination: Some(word_reg("x87_sw")),
                writes_flags: false,
                rhs_kind,
            }]
        }
        Fxam => {
            let s0 = top(0)?;
            vec![Effect::X87Float {
                op: X87FloatOp::ExamineStatus,
                operands: vec![read(st_loc(s0))],
                destination: Some(word_reg("x87_sw")),
                writes_flags: false,
                rhs_kind: X87OperandKind::F64,
            }]
        }
        Fcmovb | Fcmove | Fcmovbe | Fcmovu | Fcmovnb | Fcmovne | Fcmovnbe | Fcmovnu => {
            let cond = match m {
                Fcmovb => "b",
                Fcmove => "e",
                Fcmovbe => "be",
                Fcmovu => "p",
                Fcmovnb => "ae",
                Fcmovne => "ne",
                Fcmovnbe => "a",
                Fcmovnu => "np",
                _ => unreachable!(),
            };
            let s0 = top(0)?;
            let bi = st_index(instruction.op1_register())?;
            let sb = top(bi)?;
            vec![write(
                st_loc(s0),
                Value::Select {
                    condition: SelectCondition::X86 {
                        code: cond.to_owned(),
                    },
                    when_true: Box::new(read(st_loc(sb))),
                    when_false: Box::new(read(st_loc(s0))),
                    bits: 64,
                },
            )]
        }
        _ => return None,
    };

    Some((effects, next_depth))
}

/// Lift x87 FPU instructions across `blocks` using forward stack-depth
/// dataflow over `graph`. Returns `(newly_exact_from_partial, newly_exact_from_opaque)`.
pub(crate) fn lift_function(graph: &FunctionGraph, blocks: &mut [IrBlock]) -> (usize, usize) {
    if graph.blocks.len() != blocks.len() || graph.blocks.is_empty() {
        return (0, 0);
    }
    // Quick check: skip functions with zero x87 instructions (fast path).
    let decoded: Vec<Vec<Option<Instruction>>> = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode_record).collect())
        .collect();
    let has_x87 = decoded
        .iter()
        .flat_map(|v| v.iter())
        .any(|opt| opt.is_some_and(|i| is_x87_mnemonic(i.mnemonic())));
    if !has_x87 {
        return (0, 0);
    }

    let starts: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.start, i))
        .collect();
    let Some(&entry_idx) = starts.get(&graph.entry) else {
        return (0, 0);
    };

    let summaries = crate::x86_32_abi::callee_summaries(graph);
    let st0_callees: HashSet<u64> = summaries
        .iter()
        .filter_map(|(&addr, summary)| {
            (summary.leaves == Some(crate::x86_32_results::Leaves::St0)).then_some(addr)
        })
        .collect();
    // CRT x87 helpers (`_ftol2`, `__CIsin`/`__CIcos`, `__CIfmod`/`__CIpow`):
    // `consumes_st0` is 1 for 1-arg `st(0)` helpers, 2 for 2-arg `st(0), st(1)` helpers.
    let st0_in_callees: HashMap<u64, u8> = summaries
        .iter()
        .filter_map(|(&addr, summary)| {
            (summary.consumes_st0 > 0).then_some((addr, summary.consumes_st0))
        })
        .collect();
    let next_depth_after_call = |insn: &Instruction, b_idx: usize, after_i: usize, cur: u8| -> u8 {
        let direct_target =
            (insn.op0_kind() == OpKind::NearBranch32).then(|| insn.near_branch_target());
        let known_st0 = direct_target.is_some_and(|t| st0_callees.contains(&t));
        let st0_in = direct_target
            .and_then(|t| st0_in_callees.get(&t).copied())
            .unwrap_or(0);
        if st0_in == 2 && cur >= 2 {
            // 2-arg MSVC `__CI*` (`__CIfmod`, `__CIpow`, `__CIatan2`): consumes
            // `st(0)` and `st(1)`, leaves result in `st(0)` -> net delta -1.
            return cur - 1;
        }
        if st0_in == 1 && cur >= 1 {
            // 1-arg helper: if it also produces `st(0)` (`__CIsin`, `__CIcos`,
            // `__CIsqrt`, etc.), net delta is 0; otherwise (`_ftol2`) it pops `st(0)`.
            if known_st0 || call_produces_st0(graph, &decoded, &starts, b_idx, after_i, cur - 1) {
                return cur;
            }
            return cur - 1;
        }
        if known_st0 || call_produces_st0(graph, &decoded, &starts, b_idx, after_i, cur) {
            (cur + 1).min(8)
        } else {
            cur
        }
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DepthState {
        Unvisited,
        Known(u8),
        Conflict,
    }

    let mut entry_depth = vec![DepthState::Unvisited; graph.blocks.len()];
    entry_depth[entry_idx] = DepthState::Known(0);
    let mut work = vec![entry_idx];
    let mut budget = graph.blocks.len().saturating_mul(32).max(256);

    while let Some(b_idx) = work.pop() {
        if budget == 0 {
            break;
        }
        budget -= 1;
        let mut cur = match entry_depth[b_idx] {
            DepthState::Known(d) => d,
            DepthState::Unvisited | DepthState::Conflict => continue,
        };
        let mut broken = false;
        for (i, opt_insn) in decoded[b_idx].iter().enumerate() {
            let Some(insn) = opt_insn else {
                broken = true;
                break;
            };
            if matches!(
                insn.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                cur = next_depth_after_call(insn, b_idx, i + 1, cur);
                continue;
            }
            if is_x87_mnemonic(insn.mnemonic()) {
                let Some((min, delta)) = x87_stack_shape(insn) else {
                    broken = true;
                    break;
                };
                if cur < min {
                    broken = true;
                    break;
                }
                let next = i16::from(cur) + i16::from(delta);
                if !(0..=8).contains(&next) {
                    broken = true;
                    break;
                }
                cur = next as u8;
            }
        }
        let out_state = if broken {
            DepthState::Conflict
        } else {
            DepthState::Known(cur)
        };
        for succ in &graph.blocks[b_idx].successors {
            let Some(&next_idx) = starts.get(succ) else {
                continue;
            };
            let merged = match (entry_depth[next_idx], out_state) {
                (DepthState::Unvisited, s) => s,
                (DepthState::Known(a), DepthState::Known(b)) if a == b => DepthState::Known(a),
                _ => DepthState::Conflict,
            };
            if merged != entry_depth[next_idx] {
                entry_depth[next_idx] = merged;
                work.push(next_idx);
            }
        }
    }

    let mut from_partial = 0usize;
    let mut from_opaque = 0usize;

    for (b_idx, (block_ir, block_insns)) in blocks.iter_mut().zip(&decoded).enumerate() {
        let DepthState::Known(mut cur) = entry_depth[b_idx] else {
            continue;
        };
        if block_ir.instructions.len() != block_insns.len() {
            continue;
        }
        for (i, (ir_insn, opt_insn)) in block_ir
            .instructions
            .iter_mut()
            .zip(block_insns.iter())
            .enumerate()
        {
            let Some(insn) = opt_insn else {
                break;
            };
            if matches!(
                insn.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                cur = next_depth_after_call(insn, b_idx, i + 1, cur);
                continue;
            }
            if !is_x87_mnemonic(insn.mnemonic()) {
                continue;
            }
            let Some((effects, next_depth)) = lift_one_x87(insn, cur) else {
                break;
            };
            cur = next_depth;
            if ir_insn.status != LiftStatus::Exact {
                match ir_insn.status {
                    LiftStatus::Partial => from_partial += 1,
                    LiftStatus::Opaque => from_opaque += 1,
                    LiftStatus::Exact => {}
                }
                ir_insn.status = LiftStatus::Exact;
                ir_insn.effects = effects;
            }
        }
    }

    elide_dead_push_allocs(graph, blocks);
    (from_partial, from_opaque)
}

/// MSVC 32-bit code commonly emits `push ecx` (1 byte, shorter than `sub esp, 4`)
/// purely to reserve a 4-byte outgoing float slot before `fstp dword ptr [esp]`
/// or `movss dword ptr [esp], xmm0`. When the pushed register is a volatile GPR
/// (`eax`/`ecx`/`edx`) and `[esp]` is fully overwritten (32+ bits) later in the
/// same basic block before any control transfer, `esp` modification, address-of
/// `esp`, or read from `[esp..esp+4]`, the initial memory write is dead and its
/// register read is spurious (often reading a clobbered `unknown_ecx_<call>`).
/// Strip the dead store while keeping the exact `esp = esp - 4` decrement.
fn elide_dead_push_allocs(graph: &FunctionGraph, blocks: &mut [IrBlock]) {
    let mut factory = iced_x86::InstructionInfoFactory::new();
    for (block, ir_block) in graph.blocks.iter().zip(blocks.iter_mut()) {
        if block.instructions.len() != ir_block.instructions.len() {
            continue;
        }
        let n = ir_block.instructions.len();
        for i in 0..n {
            let Some(insn) = decode_record(&block.instructions[i]) else {
                continue;
            };
            if insn.code() != iced_x86::Code::Push_r32
                || !matches!(
                    insn.op0_register(),
                    Register::EAX | Register::ECX | Register::EDX
                )
            {
                continue;
            }
            if ir_block.instructions[i].status != LiftStatus::Exact {
                continue;
            }
            // Standard `push r32` lifts to `[Write(mem[esp-4], Read(r32)), Write(esp, esp-4)]`.
            let is_plain_push = matches!(
                ir_block.instructions[i].effects.as_slice(),
                [
                    Effect::Write {
                        destination: Location::Memory { address, bits: 32 },
                        value: Value::Read { .. },
                        ..
                    },
                    Effect::Write {
                        destination: Location::Register { slice },
                        ..
                    },
                ] if slice.root == "esp"
                    && address.base.as_ref().is_some_and(|b| b.root == "esp")
                    && address.index.is_none()
                    && address.segment.is_none()
                    && address.displacement == -4
            );
            if !is_plain_push {
                continue;
            }
            // Scan forward in the same basic block for a full 32/64-bit write
            // covering our pushed slot `[esp_at_i .. esp_at_i + 4]` (tracking
            // intervening `push` decrements for 8-byte `push ecx; push ecx;
            // fstp qword ptr [esp]` sequences) with no intervening control
            // flow, `esp` escape, or read/partial access overlapping the slot.
            let mut overwritten = false;
            let mut slot_offset: i64 = 0; // current offset of our pushed slot from current `esp`
            for j in (i + 1)..n {
                if ir_block.instructions[j].status != LiftStatus::Exact {
                    break;
                }
                let Some(later) = decode_record(&block.instructions[j]) else {
                    break;
                };
                if later.flow_control() != iced_x86::FlowControl::Next {
                    break;
                }
                let sp_inc = i64::from(later.stack_pointer_increment());
                if sp_inc < 0 {
                    // Intervening `push`: moves `esp` down, so our slot is higher from new `esp`.
                    slot_offset -= sp_inc;
                    if slot_offset > 16 {
                        break;
                    }
                    continue;
                }
                if sp_inc > 0 {
                    break;
                }
                // Reject `lea reg, [esp+...]` or any explicit register operand using `esp`/`sp`.
                let esp_explicit = (0..later.op_count()).any(|k| {
                    later.op_kind(k) == OpKind::Register
                        && matches!(later.op_register(k), Register::ESP | Register::SP)
                }) || (later.mnemonic() == Mnemonic::Lea
                    && (later.memory_base() == Register::ESP
                        || later.memory_index() == Register::ESP));
                if esp_explicit {
                    break;
                }
                let info = factory.info(&later);
                let writes_esp = info.used_registers().iter().any(|r| {
                    r.register().full_register32() == Register::ESP
                        && matches!(
                            r.access(),
                            iced_x86::OpAccess::Write
                                | iced_x86::OpAccess::CondWrite
                                | iced_x86::OpAccess::ReadWrite
                                | iced_x86::OpAccess::ReadCondWrite
                        )
                });
                if writes_esp {
                    break;
                }
                let mut touched_unsafe = false;
                let mut writes_slot = false;
                for mem in info.used_memory() {
                    if mem.segment() == Register::FS || mem.segment() == Register::GS {
                        continue;
                    }
                    let base = mem.base();
                    let index = mem.index();
                    let disp = mem.displacement() as i64;
                    let sz = mem.memory_size().size() as i64;
                    let may_overlap = if base == Register::ESP {
                        index != Register::None
                            || (disp < slot_offset + 4 && disp + sz.max(1) > slot_offset)
                    } else {
                        index == Register::ESP
                    };
                    if !may_overlap {
                        continue;
                    }
                    match mem.access() {
                        iced_x86::OpAccess::Write
                            if base == Register::ESP
                                && index == Register::None
                                && disp <= slot_offset
                                && disp + sz >= slot_offset + 4 =>
                        {
                            writes_slot = true;
                        }
                        _ => {
                            touched_unsafe = true;
                            break;
                        }
                    }
                }
                if touched_unsafe {
                    break;
                }
                if writes_slot {
                    overwritten = true;
                    break;
                }
            }
            if overwritten {
                // Keep only `esp = esp - 4`.
                ir_block.instructions[i].effects.remove(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode32(bytes: &[u8]) -> Instruction {
        let mut dec = Decoder::with_ip(32, bytes, 0x401000, DecoderOptions::NONE);
        let insn = dec.decode();
        assert!(!insn.is_invalid());
        assert_eq!(insn.len(), bytes.len());
        insn
    }

    #[test]
    fn x87_stack_depth_push_mul_store_pop() {
        // fld dword ptr [eax] (d: 0 -> 1, writes st0)
        let (e1, d1) = lift_one_x87(&decode32(&[0xd9, 0x00]), 0).unwrap();
        assert_eq!(d1, 1);
        assert!(matches!(
            e1.as_slice(),
            [Effect::X87Float {
                op: X87FloatOp::FromF32,
                destination: Some(Location::Register { slice }),
                ..
            }] if slice.root == "st0"
        ));

        // fld1 (d: 1 -> 2, writes st1)
        let (e2, d2) = lift_one_x87(&decode32(&[0xd9, 0xe8]), d1).unwrap();
        assert_eq!(d2, 2);
        assert!(matches!(
            e2.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                ..
            }] if slice.root == "st1"
        ));

        // fmulp st(1), st(0) (d: 2 -> 1, writes st0)
        let (e3, d3) = lift_one_x87(&decode32(&[0xde, 0xc9]), d2).unwrap();
        assert_eq!(d3, 1);
        assert!(matches!(
            e3.as_slice(),
            [Effect::X87Float {
                op: X87FloatOp::Multiply,
                destination: Some(Location::Register { slice }),
                ..
            }] if slice.root == "st0"
        ));

        // fstp dword ptr [esp] (d: 1 -> 0, writes mem32)
        let (e4, d4) = lift_one_x87(&decode32(&[0xd9, 0x1c, 0x24]), d3).unwrap();
        assert_eq!(d4, 0);
        assert!(matches!(
            e4.as_slice(),
            [Effect::X87Float {
                op: X87FloatOp::ToF32,
                destination: Some(Location::Memory { bits: 32, .. }),
                ..
            }]
        ));
    }

    #[test]
    fn x87_call_produces_st0_across_following_fld_and_fcomip() {
        // call 0x402000; fld dword ptr [ebp-4]; fcomip st, st(1); fstp st(0); ret
        let code: &[u8] = &[
            0xe8, 0xfb, 0x0f, 0x00, 0x00, // call 0x402000
            0xd9, 0x45, 0xfc, // fld dword ptr [ebp-4]
            0xdf, 0xf1, // fcomip st, st(1)
            0xdd, 0xd8, // fstp st(0)
            0xc3, // ret
        ];
        let mut decoder = Decoder::with_ip(32, code, 0x401000, DecoderOptions::NONE);
        let mut records = Vec::new();
        while decoder.can_decode() {
            let pos = decoder.position();
            let insn = decoder.decode();
            records.push(InstructionRecord {
                address: insn.ip(),
                size: insn.len() as u32,
                bytes: crate::analysis::RecordBytes::new(&code[pos..pos + insn.len()]),
                text: String::new(),
                flow: crate::analysis::Flow::default(),
                successors: crate::analysis::Successors::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            });
        }
        let instruction_count = records.len();
        let graph = FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".to_owned(),
            format: "pe".to_owned(),
            architecture: "i386".to_owned(),
            arm_mode: None,
            entry: 0x401000,
            limits: crate::analysis::Limits {
                max_instructions: 512,
                max_blocks: 64,
            },
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Verified,
            instruction_count,
            blocks: vec![crate::analysis::Block {
                start: 0x401000,
                instructions: records,
                successors: Default::default(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let mut blocks = vec![crate::ir::IrBlock {
            start: 0x401000,
            instructions: graph.blocks[0]
                .instructions
                .iter()
                .map(|r| crate::ir::lift_i386_record(r, crate::ir::I386_ABI_IR_SCHEMA_VERSION))
                .collect(),
            successors: Vec::new(),
        }];
        let (_, from_opaque) = lift_function(&graph, &mut blocks);
        assert_eq!(
            from_opaque, 3,
            "fld, fcomip, and fstp should all lift exact"
        );
        assert_eq!(blocks[0].instructions[1].status, LiftStatus::Exact);
        assert_eq!(blocks[0].instructions[2].status, LiftStatus::Exact);
        assert_eq!(blocks[0].instructions[3].status, LiftStatus::Exact);
    }

    #[test]
    fn x87_fcomip_sets_flags_and_pops() {
        // fcomip st(0), st(1) at depth 2 -> depth 1, writes_flags = true
        let (e, d) = lift_one_x87(&decode32(&[0xdf, 0xf1]), 2).unwrap();
        assert_eq!(d, 1);
        assert!(matches!(
            e.as_slice(),
            [Effect::X87Float {
                op: X87FloatOp::CompareFlags,
                writes_flags: true,
                destination: None,
                ..
            }]
        ));
    }

    #[test]
    fn dead_push_ecx_before_fstp_double_slot_is_elided() {
        // fldz; push ecx; push ecx; fstp qword ptr [esp]; ret
        let code: [&[u8]; 5] = [
            &[0xd9, 0xee],       // fldz
            &[0x51],             // push ecx
            &[0x51],             // push ecx
            &[0xdd, 0x1c, 0x24], // fstp qword ptr [esp]
            &[0xc3],             // ret
        ];
        let mut records = Vec::new();
        let mut addr = 0x401000u64;
        for (idx, bytes) in code.iter().enumerate() {
            let next = addr + bytes.len() as u64;
            records.push(crate::analysis::InstructionRecord {
                address: addr,
                size: bytes.len() as u32,
                bytes: crate::analysis::RecordBytes::new(bytes),
                text: String::new(),
                flow: if idx + 1 == code.len() {
                    "return".into()
                } else {
                    "next".into()
                },
                successors: if idx + 1 == code.len() {
                    smallvec::SmallVec::new()
                } else {
                    smallvec::smallvec![next]
                },
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            });
            addr = next;
        }
        let graph = FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".to_owned(),
            format: "pe".to_owned(),
            architecture: "i386".to_owned(),
            arm_mode: None,
            entry: 0x401000,
            limits: crate::analysis::Limits {
                max_instructions: 64,
                max_blocks: 8,
            },
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Verified,
            instruction_count: records.len(),
            blocks: vec![crate::analysis::Block {
                start: 0x401000,
                instructions: records,
                successors: Default::default(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let mut blocks = vec![crate::ir::IrBlock {
            start: 0x401000,
            instructions: graph.blocks[0]
                .instructions
                .iter()
                .map(|r| crate::ir::lift_i386_record(r, crate::ir::I386_ABI_IR_SCHEMA_VERSION))
                .collect(),
            successors: Vec::new(),
        }];
        lift_function(&graph, &mut blocks);
        // Both `push ecx` instructions should drop their dead memory store and keep only `esp = esp - 4`.
        assert_eq!(blocks[0].instructions[1].effects.len(), 1);
        assert_eq!(blocks[0].instructions[2].effects.len(), 1);
    }
}
