//! Calls of glibc's `error` and `error_at_line` that do not return.
//!
//! Both print a message and call `exit` where their first argument, the
//! status, is not zero, and return where it is zero (glibc manual, "Error
//! Messages"). So the name alone says nothing. It takes the import by that
//! name with a version of the C library, since another library can have an
//! `error` of any meaning ([`Image::exiting_error_slots`]), and a status that
//! the block of the call sets to a constant other than zero: every path that
//! reaches the call runs through its block. Where a jump table found later
//! enters that block in its middle, the call is taken back
//! ([`super::ends_without_ground`]). A status that comes from elsewhere, as
//! in `error(failed ? 1 : 0, ...)` or `error(exit_failure, ...)`, leaves the
//! call one that returns.

use iced_x86::{Code, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};

use super::{
    Block, DecodedInstruction, FunctionGraph, InstructionDecoder, InstructionRecord,
    InstructionSet, arm32_extra_loads, call_cycles, record_bytes, settles_later_elf_calls,
    stub_slot,
};
use crate::image::Image;
use crate::ir::{BinaryOp, CallConvention, Effect, InstructionIr, LiftStatus, Location, Value};

/// The end of every reason here.
pub(super) const ENDS: &str = " does not return (it calls exit)";

/// Why the call at `block.instructions[index]` to `target` does not return,
/// if it is such a call. x86-64 ELF and Mach-O graphs know it in every
/// profile, the other ELF ones only in that of 0.2.5.
pub(super) fn reason(
    image: &Image,
    graph: &FunctionGraph,
    block: &Block,
    index: usize,
    target: u64,
    isa: InstructionSet,
) -> Option<String> {
    let examined = match isa {
        InstructionSet::X86 => matches!(image.info.format.as_str(), "elf" | "macho"),
        InstructionSet::Aarch64 => call_cycles::active() && image.info.format == "elf",
        InstructionSet::Arm32(_) => arm32_extra_loads::active() && image.info.format == "elf",
        _ => settles_later_elf_calls(image),
    };
    if !examined {
        return None;
    }
    let name = import(image, target, isa)?;
    let before = &block.instructions[..index];
    let after_call = before
        .iter()
        .rposition(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
        .map_or(0, |call| call + 1);
    let before = &before[after_call..];
    let status = match isa {
        InstructionSet::X86 => status_in_edi(before)?,
        InstructionSet::X86_32 => status_on_the_stack(before)?,
        _ => status_in_a_register(image, graph, block, before, isa)?,
    };
    (status != 0).then(|| format!("{name} with the nonzero status {status}{ENDS}"))
}

/// The name of the import whose stub is at `target`, where that is `error` or
/// `error_at_line` and a call of it may exit.
pub(super) fn import(image: &Image, target: u64, isa: InstructionSet) -> Option<&str> {
    // Most images do not import it, and nothing is read of their stubs.
    let bound = image.info.format == "elf" && (isa != InstructionSet::X86 || call_cycles::active());
    let macho = image.info.format == "macho";
    let none = match bound {
        true => image.exiting_error_slots().is_empty(),
        false => !image.imports_error(|name| is_error(name, macho)),
    };
    if none {
        return None;
    }
    let slot = stub_slot(image, target, isa)?;
    // The x86-64 graphs of plans made before 0.2.5 took any import of the
    // name for the C library's, and one the image defines itself as well.
    if bound && !image.exiting_error_slots().contains(&slot) {
        return None;
    }
    let name = match image.import_slots().get(&slot) {
        Some(bound) => &bound.name.as_ref()?.0,
        None => image.loader_slots().get(&slot)?,
    };
    let name = plain_name(name, macho);
    is_error(name, false).then_some(name)
}

/// `name` without its version, and without the underscore that Mach-O puts in
/// front of a name.
fn plain_name(name: &str, macho: bool) -> &str {
    let name = name.split('@').next().unwrap_or(name);
    name.strip_prefix('_').filter(|_| macho).unwrap_or(name)
}

fn is_error(name: &str, macho: bool) -> bool {
    matches!(plain_name(name, macho), "error" | "error_at_line")
}

fn decode(isa: InstructionSet, record: &InstructionRecord) -> Option<iced_x86::Instruction> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    match InstructionDecoder::new(isa, bytes, record.address).decode() {
        DecodedInstruction::X86(instruction) => Some(instruction),
        _ => None,
    }
}

fn writes(access: OpAccess) -> bool {
    !matches!(
        access,
        OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess | OpAccess::None
    )
}

/// What the last instruction of `before` that writes `rdi` puts there.
fn status_in_edi(before: &[InstructionRecord]) -> Option<u32> {
    let mut factory = InstructionInfoFactory::new();
    for record in before.iter().rev() {
        let instruction = decode(InstructionSet::X86, record)?;
        let written = factory
            .info(&instruction)
            .used_registers()
            .iter()
            .any(|used| used.register().full_register() == Register::RDI && writes(used.access()));
        if !written {
            continue;
        }
        return (instruction.mnemonic() == Mnemonic::Mov
            && instruction.op0_kind() == OpKind::Register
            && matches!(instruction.op0_register(), Register::EDI | Register::RDI)
            && matches!(
                instruction.op1_kind(),
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
            ))
        .then(|| instruction.immediate(1) as u32);
    }
    None
}

/// The constant on top of the stack behind `before`, which is the first
/// argument of an i386 call: the last push, or a store to `[esp]` with only
/// stores above it behind. Any other instruction that moves the stack pointer
/// or writes memory may have changed the word.
fn status_on_the_stack(before: &[InstructionRecord]) -> Option<u32> {
    let mut factory = InstructionInfoFactory::new();
    for record in before.iter().rev() {
        let instruction = decode(InstructionSet::X86_32, record)?;
        if matches!(instruction.code(), Code::Pushd_imm8 | Code::Pushd_imm32) {
            return Some(instruction.immediate(0) as u32);
        }
        let to_stack = instruction.op_count() > 0
            && instruction.op0_kind() == OpKind::Memory
            && instruction.memory_base() == Register::ESP
            && instruction.memory_index() == Register::None
            && instruction.memory_segment() == Register::SS;
        let above = instruction.memory_displacement32() as i32;
        if to_stack && above == 0 && instruction.code() == Code::Mov_rm32_imm32 {
            return Some(instruction.immediate(1) as u32);
        }
        let info = factory.info(&instruction);
        let moves_stack = info.used_registers().iter().any(|used| {
            used.register().full_register32() == Register::ESP && writes(used.access())
        });
        let stores = info.used_memory().iter().any(|used| writes(used.access()));
        if moves_stack || stores && !(to_stack && above >= 4) {
            return None;
        }
    }
    None
}

/// The constant the instructions `before` a call leave in the register of its
/// first argument, as the lifted effects of `graph`'s CPU say.
fn status_in_a_register(
    image: &Image,
    graph: &FunctionGraph,
    block: &Block,
    before: &[InstructionRecord],
    isa: InstructionSet,
) -> Option<u32> {
    let first = before.first()?;
    // A graph of these instructions alone. The entry stays the function's: a
    // lift may take the first instructions at it for the prologue. `graph`
    // itself does not name its format and CPU before it is finished.
    let alone = FunctionGraph {
        schema_version: graph.schema_version,
        stage: graph.stage.clone(),
        format: image.info.format.clone(),
        architecture: image.info.architecture.clone(),
        arm_mode: isa.arm_mode(),
        entry: graph.entry,
        limits: graph.limits,
        status: graph.status,
        boundary_confidence: graph.boundary_confidence,
        instruction_count: before.len(),
        blocks: vec![Block {
            start: first.address,
            instructions: before.to_vec(),
            successors: block.successors.clone(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    };
    let convention = CallConvention::for_image(&alone.format, &alone.architecture)
        .or_else(|| alone.arm_mode.map(|_| CallConvention::Aapcs32))?;
    let register = *crate::decompile::calls::argument_registers(convention).first()?;
    // Not that of the newest profile, which moves on: a graph stays the same
    // in a later release.
    let schema = crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION;
    let lifted = crate::ir::lift_function_with_apcs_frames(&alone, schema);
    let [lifted] = &lifted.blocks[..] else {
        return None;
    };
    register_constant(&lifted.instructions, register, &mut 0).map(|status| status as u32)
}

/// Values looked at for one status. A constant takes at most three of them
/// for each instruction that loads a part of it.
const MAX_VALUES: usize = 32;

/// What the last write of `register` in `code` puts there, if the code says
/// it: the low 32 bits are right. `seen` counts the values looked at.
fn register_constant(code: &[InstructionIr], register: &str, seen: &mut usize) -> Option<u64> {
    for (index, instruction) in code.iter().enumerate().rev() {
        // What such an instruction writes is not all known.
        if instruction.status != LiftStatus::Exact {
            return None;
        }
        for effect in instruction.effects.iter().rev() {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } if slice.root == register => {
                    return (slice.low_bit == 0 && slice.bits >= 32)
                        .then(|| constant(value, &code[..index], seen))?;
                }
                Effect::Write { .. }
                | Effect::StorePair { .. }
                | Effect::StoreMemoryLanes { .. }
                | Effect::StoreWords32 { .. }
                | Effect::StoreBatch { .. }
                | Effect::DiscardLoad { .. }
                | Effect::Flags { .. }
                | Effect::Arm32GuardedFlags { .. }
                | Effect::Nop => {}
                _ => return None,
            }
        }
    }
    None
}

/// The low 32 bits of `value`, right in at least those, where the
/// instructions in front of it, `code`, make it a constant as compilers load
/// one: whole (`movz`, `li`), inverted (`mvn`), or in two parts (`movz` and
/// `movk`, `movw` and `movt`, `lis` and `ori`, `lui` and `addiw`).
fn constant(value: &Value, code: &[InstructionIr], seen: &mut usize) -> Option<u64> {
    *seen += 1;
    if *seen > MAX_VALUES {
        return None;
    }
    match value {
        Value::Constant { value, bits } if *bits >= 32 => Some(*value),
        // Every value that is accepted here has 32 bits or more, and an
        // extension keeps them.
        Value::Extend { value, .. } => constant(value, code, seen),
        Value::Read { location } => match &**location {
            Location::Register { slice } if slice.low_bit == 0 && slice.bits >= 32 => {
                register_constant(code, &slice.root, seen)
            }
            _ => None,
        },
        // Each of these gives its low 32 bits by those of its operands.
        Value::Binary {
            op: op @ (BinaryOp::Add | BinaryOp::Or | BinaryOp::And | BinaryOp::Xor),
            left,
            right,
            bits: 32..,
        } => {
            let left = constant(left, code, seen)?;
            let right = constant(right, code, seen)?;
            Some(match op {
                BinaryOp::Add => left.wrapping_add(right),
                BinaryOp::Or => left | right,
                BinaryOp::And => left & right,
                _ => left ^ right,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "exiting_error_tests.rs"]
mod tests;
