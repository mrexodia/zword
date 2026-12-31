use std::cell::LazyCell;

use iced_x86::{Code, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register};
use serde::{Deserialize, Serialize};

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;

const MAX_ENTRIES: u32 = 128;
const ENTRY_BYTES: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JumpTableEvidence {
    pub encoding: String,
    pub selector: String,
    /// The conditional guard branch, or the selector extraction instruction
    /// when the table covers its entire output range.
    pub guard_address: u64,
    /// A second conditional guard whose in-range edge enters the same dispatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_guard_address: Option<u64>,
    /// Other bounds checks or exact selectors and the edges entering the same setup.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reentry_guards: Vec<ReentryGuardEvidence>,
    /// Out-of-range branch of a conditional guard. An extracted selector
    /// admits exactly the recorded rows and has no out-of-range branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_address: Option<u64>,
    pub table_address: u64,
    pub table_file_offset: u64,
    /// Base of the encoded destinations when it differs from the table address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_base: Option<u64>,
    /// Original bytes of the optional selector-to-row map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_remap: Option<IndexRemapEvidence>,
    /// Additional bounded selector facts recovered from the original instruction stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector_proof: Option<SelectorProof>,
    pub entries: Vec<JumpTableEntry>,
    /// What the recovery takes for granted beyond the bytes it cites, such
    /// as a register a call is assumed to preserve under the image's
    /// calling convention. Empty for a table proved from its bytes alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexRemapEvidence {
    pub address: u64,
    pub file_offset: u64,
    pub bytes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectorProof {
    RegisterBound {
        compare_address: u64,
        bound_register: String,
        upper_bound: u32,
        definition_addresses: Vec<u64>,
    },
    RoundedUnsigned {
        compare_address: u64,
        source: String,
        input_upper_bound: u64,
        addend: u64,
        #[serde(with = "rounded_mask")]
        mask: u64,
        shift: u8,
        calculation_addresses: Vec<u64>,
    },
}

mod rounded_mask {
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(bits: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("0x{bits:016x}"))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Mask {
            Hex(String),
            Integer(u64),
        }
        match Mask::deserialize(deserializer)? {
            Mask::Hex(text) => text
                .strip_prefix("0x")
                .and_then(|digits| u64::from_str_radix(digits, 16).ok())
                .ok_or_else(|| de::Error::custom("invalid rounded selector mask")),
            Mask::Integer(bits) => Ok(bits),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PeSwitchProfile {
    Original,
    Reentry,
    Remapped,
    Bounds,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JumpTableEntry {
    pub index: u32,
    pub entry_address: u64,
    pub file_offset: u64,
    pub bytes: String,
    pub target_address: u64,
}

#[derive(Clone)]
pub(crate) struct Dispatch {
    pub jump_address: u64,
    pub protected_start: u64,
    /// Address of the instruction establishing the bound. Control may fall from it into the
    /// protected range, and from nowhere else outside that range.
    pub compare_address: u64,
    pub evidence: JumpTableEvidence,
}

pub(crate) fn infer(image: &Image, graph: &FunctionGraph) -> Option<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "pe") || image.info.architecture != "x86_64" {
        return None;
    }
    let entry_block = graph
        .blocks
        .iter()
        .find(|block| block.start == graph.entry)?;
    let first_record = entry_block.instructions.first()?;
    if first_record.address != graph.entry {
        return None;
    }
    let mut guard_records = entry_block.instructions.as_slice();
    let compare_address = if first_record.bytes == "f30f1efa" && first_record.size == 4 {
        guard_records = &guard_records[1..];
        graph.entry.checked_add(4)?
    } else {
        graph.entry
    };
    let [compare_record, branch_record] = guard_records else {
        return None;
    };
    infer_guarded(
        image,
        graph,
        &[],
        compare_record,
        branch_record,
        compare_address,
        graph.entry,
        false,
    )
}

/// Every guarded dispatch in the function: any block that ends in the bounds
/// comparison and its branch, followed by the dispatch sequence. The caller
/// verifies that nothing reaches the dispatch except through its guard.
///
/// Besides the sequence [`infer`] accepts, the forms GCC and Clang emit in
/// distribution binaries are recognised here:
///
/// * the indirect jump carries the CET `notrack` prefix (`3E FF /4`), which
///   changes indirect-branch tracking and not the target;
/// * the comparison is on a byte register and the index is its
///   zero-extension (`cmp al, N` ... `movzx eax, al`);
/// * the index is the compared register itself, with no copy, when the
///   guard's block shows that its upper half is zero: the last write to the
///   register before the comparison has the 32-bit register as its
///   destination, which in 64-bit mode clears bits 63:32 (Intel SDM volume
///   1, section 3.4.1.1).
///
/// `forms` admits the dispatch forms only some profiles read (see
/// [`DispatchForms`]), so the graphs of saved sweeps keep the tables they
/// were made with. A masked dispatch is taken only at a jump no guarded
/// form resolves.
pub(crate) fn infer_all(
    image: &Image,
    graph: &FunctionGraph,
    allow_prospero: bool,
    pe_profile: PeSwitchProfile,
    pe_unwind: crate::image::PeUnwindRule,
    forms: DispatchForms,
) -> Vec<Dispatch> {
    let read = match image.info.format.as_str() {
        "elf" | "pe" => true,
        "macho" => forms.macho,
        _ => false,
    };
    if !read || image.info.architecture != "x86_64" {
        return Vec::new();
    }
    if !may_have_dispatch(graph) {
        return Vec::new();
    }
    let unoptimized = forms.unoptimized;
    let prospero = allow_prospero && image.is_sectionless_prospero_elf();
    let pe_profile = if image.info.format == "pe" {
        pe_profile
    } else {
        PeSwitchProfile::Original
    };
    // The register facts of the whole function. Few blocks get as far as to
    // ask for them.
    let facts = LazyCell::new(|| general::Facts::compute(image, graph, prospero, pe_profile));
    // The whole-function maps of the bounds proof, built once for every
    // guard candidate of this graph (P2-M7).
    let mut bounds_maps = None;
    let mut found: Vec<Dispatch> = graph
        .blocks
        .iter()
        .filter_map(|block| {
            let [before @ .., compare, branch] = block.instructions.as_slice() else {
                return None;
            };
            let above = may_be_ja(branch);
            if above
                && !prospero
                && let Some(dispatch) = infer_guarded(
                    image,
                    graph,
                    before,
                    compare,
                    branch,
                    compare.address,
                    compare.address,
                    true,
                )
            {
                return Some(dispatch);
            }
            let general = if above {
                general::infer(
                    image,
                    graph,
                    &facts,
                    block,
                    prospero,
                    pe_profile,
                    unoptimized,
                )
            } else {
                None
            };
            general.or_else(|| {
                if pe_profile == PeSwitchProfile::Bounds {
                    bounds::infer(image, graph, block, &mut bounds_maps, pe_unwind)
                } else {
                    None
                }
            })
        })
        .collect();
    if forms.masked && !prospero {
        let masked: Vec<Dispatch> = graph
            .blocks
            .iter()
            .filter_map(|block| {
                general::infer_masked(image, &facts, block, pe_profile, forms.scheduled_masked)
            })
            .filter(|table| {
                !found
                    .iter()
                    .any(|guarded| guarded.jump_address == table.jump_address)
            })
            .collect();
        found.extend(masked);
    }
    if forms.shifted && !prospero {
        let shifted: Vec<Dispatch> = graph
            .blocks
            .iter()
            .filter_map(|block| {
                let [before @ .., compare, branch] = block.instructions.as_slice() else {
                    return None;
                };
                if !may_be_ja(branch) {
                    return None;
                }
                shifted::infer(
                    image,
                    graph,
                    before,
                    compare,
                    branch,
                    forms.legacy_shifted_immediates,
                    &|jump| found.iter().any(|known| known.jump_address == jump),
                )
            })
            .collect();
        found.extend(shifted);
    }
    if forms.unguarded && matches!(image.info.format.as_str(), "elf" | "macho") && !prospero {
        // Last, so that a jump any other form resolves keeps the rows it
        // proves.
        for block in &graph.blocks {
            let Some(jump) = block.instructions.last() else {
                continue;
            };
            if jump.flow == "indirect_branch"
                && !found.iter().any(|known| known.jump_address == jump.address)
                && let Some(dispatch) = unguarded::infer(image, graph, block, &facts)
            {
                found.push(dispatch);
            }
        }
    }
    found
}

/// Every form in `infer_all` requires a block ending in JMP r/m64 (FF /4).
/// Check that necessary condition before computing register facts over the
/// whole graph. Revisit this check if a new form can end any other way.
/// Some readers use only the bytes, so a flow label cannot rule a jump out.
/// Look anywhere in the record to admit every prefix and addressing mode.
/// An incidental match in a displacement just leaves the readers to decide.
fn may_have_dispatch(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .any(may_be_dispatch_jump)
}

/// Whether a record can be JMP r/m64, by its bytes alone.
fn may_be_dispatch_jump(record: &InstructionRecord) -> bool {
    let bytes = record.bytes.as_slice();
    if !(1..=15).contains(&bytes.len()) || bytes.len() != record.size as usize {
        return true;
    }
    bytes
        .windows(2)
        .any(|pair| pair[0] == 0xff && pair[1] & 0x38 == 0x20)
}

/// Whether a record can be JA (77 or 0F 87), which guards every form but those
/// of `bounds`: a look at the bytes, before a reader decodes it.
fn may_be_ja(record: &InstructionRecord) -> bool {
    let bytes = record.bytes.as_slice();
    bytes.contains(&0x77) || bytes.contains(&0x87)
}

/// The dispatch forms that only some analysis profiles read, besides the
/// forms every profile since sweep v46 reads (`analysis::infer_dispatches`).
/// Each is tried only at a jump the other forms leave unresolved, so a
/// graph whose every indirect jump was resolved without them is the graph
/// they make too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DispatchForms {
    /// The sequences GCC and Clang emit without optimization
    /// (`jump_table_general`): ELF x86-64 (one-function commands and sweep
    /// v137) and PE x64 (one-function commands and sweep v138).
    pub unoptimized: bool,
    /// A table whose selector is bounded by masking it to its low bits, with
    /// no guard (`general::infer_masked`): PE x64 (one-function commands and
    /// sweep v138).
    pub masked: bool,
    /// Current PE analysis also follows a computed target across scheduled
    /// straight-line instructions. Saved sweep profiles keep the short window.
    pub scheduled_masked: bool,
    /// A guarded table whose row is a shifted or masked copy of the value
    /// the guard bounds, checked value by value (`shifted::infer`, GCC's
    /// `switch (x >> 3)`): ELF x86-64 and PE x64 under
    /// sweeps v144 and v145 onward.
    pub shifted: bool,
    /// Preserve v144/v145, which did not sign extend imm8.
    pub legacy_shifted_immediates: bool,
    /// The hardened tables Clang emits for arm64e, which bound their row
    /// with `cmp x16, #N; csel x16, x16, xzr, ls`
    /// (`aarch64_jump_table::infer_clamped`): Mach-O arm64 under
    /// `AnalysisProfile::Current` itself (one-function commands, sweeps
    /// v152 and v153).
    pub clamped: bool,
    /// A table with no guard before its jump whose selector a mask bounds,
    /// wherever the base of the table is set, every row the mask admits
    /// leading to a case of the function (`unguarded::infer`, a Rust
    /// `match`): ELF x86-64 under `AnalysisProfile::Current` itself
    /// (one-function commands, sweep v191), and Mach-O x86-64 from 0.2.5 on.
    pub unguarded: bool,
    /// The tables of Mach-O x86-64 code, in every form an ELF image's are
    /// read in: from 0.2.5 on (`analysis::reads_intel_macho_tables`). No
    /// earlier plan reads one.
    pub macho: bool,
}

#[path = "jump_table_bounds.rs"]
mod bounds;
#[path = "jump_table_constant.rs"]
mod constant;
#[path = "jump_table_general.rs"]
mod general;
#[path = "jump_table_reentry.rs"]
pub(crate) mod reentry;
#[path = "jump_table_remap.rs"]
mod remap;
#[path = "jump_table_shifted.rs"]
mod shifted;
#[path = "jump_table_unguarded.rs"]
mod unguarded;
pub(crate) use general::{MAX_DISPATCH_INSTRUCTIONS, MAX_ENTRIES as MAX_GUARDED_ENTRIES};
pub use reentry::ReentryGuardEvidence;
pub(crate) use remap::rows as remapped_rows;
#[cfg(test)]
pub(crate) use unguarded::tests::elf_fixture as unguarded_elf_fixture;

#[cfg(test)]
#[path = "../tests/fixtures/macho_fixups/builder.rs"]
mod macho_fixture_builder;
#[cfg(test)]
#[path = "jump_table_macho_tests.rs"]
pub(crate) mod macho_tests;

/// The bytes of a guarded table. Compilers put the tables of Mach-O code into
/// the code section, behind the function. They are read like those of a PE
/// file, from read-only bytes the decoded fixups show dyld leaves alone.
fn guarded_table_bytes(image: &Image, address: u64, length: usize) -> Option<(u64, Vec<u8>)> {
    if image.info.format == "macho" {
        image.read_static_dispatch_table(address, length).ok()
    } else {
        image.read_static_jump_table(address, length).ok()
    }
}

pub(crate) fn replays_guarded_setup(graph: &FunctionGraph, table: &Dispatch) -> bool {
    general::replay_from_guard(graph, table).is_some()
}

/// Whether the last write to the 64-bit register that holds `register` (a
/// 32-bit register) in `before`, the straight-line instructions that lead to
/// the comparison, wrote the 32-bit register as an instruction's
/// destination. Such a write zero-extends into the 64-bit register. A call
/// in between, an unreadable instruction, a write of another width or no
/// write at all leaves the upper half unknown.
fn upper_half_is_zero(before: &[InstructionRecord], register: Register) -> bool {
    let mut factory = InstructionInfoFactory::new();
    for record in before.iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            return false;
        }
        let Some(instruction) = decode_any(record) else {
            return false;
        };
        let info = factory.info(&instruction);
        let writes = info.used_registers().iter().any(|used| {
            used.register().full_register() == register.full_register()
                && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
        });
        if writes {
            return instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == register
                && matches!(info.op0_access(), OpAccess::Write | OpAccess::ReadWrite);
        }
    }
    false
}

/// Recover the table behind one guard. Destinations may not lie between
/// `guarded_start` and the end of the dispatch sequence, and the range after
/// `guarded_start` is the one no other transfer may enter. `before` holds
/// the instructions of the guard's block ahead of the comparison. `relaxed`
/// admits the additional forms described at [`infer_all`]; without it only
/// the sequence profiles up to v45 recovered is accepted.
#[allow(clippy::too_many_arguments)]
fn infer_guarded(
    image: &Image,
    graph: &FunctionGraph,
    before: &[InstructionRecord],
    compare_record: &InstructionRecord,
    branch_record: &InstructionRecord,
    compare_address: u64,
    guarded_start: u64,
    relaxed: bool,
) -> Option<Dispatch> {
    let compare = decode(compare_record)?;
    let byte_compare = relaxed && matches!(compare.code(), Code::Cmp_rm8_imm8 | Code::Cmp_AL_imm8);
    if compare.ip() != compare_address
        || !(byte_compare
            || matches!(
                compare.code(),
                Code::Cmp_rm32_imm8 | Code::Cmp_rm32_imm32 | Code::Cmp_EAX_imm32
            ))
        || compare.op0_kind() != OpKind::Register
    {
        return None;
    }
    let selector = compare.op0_register();
    let upper = if byte_compare {
        u32::from(compare.immediate(1) as u8)
    } else {
        compare.immediate(1) as u32
    };
    let count = upper.checked_add(1).filter(|count| *count <= MAX_ENTRIES)?;
    let branch = decode(branch_record)?;
    if !matches!(branch.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
        || compare.next_ip() != branch.ip()
    {
        return None;
    }

    let default_address = branch.near_branch_target();
    let fallthrough = branch.next_ip();
    let dispatch_block = graph
        .blocks
        .iter()
        .find(|block| block.start == fallthrough)?;
    let [setup @ .., load, add, jump] = dispatch_block.instructions.as_slice() else {
        return None;
    };
    if setup.len() > 2 || (!relaxed && setup.len() != 2) {
        return None;
    }
    let setup: Vec<Instruction> = setup.iter().map(decode).collect::<Option<_>>()?;
    let load = decode(load)?;
    let add = decode(add)?;
    let jump = if relaxed {
        decode_jump(jump)?
    } else {
        decode(jump)?
    };
    // The sequence is contiguous from the guard's fallthrough to the jump.
    let mut expected = fallthrough;
    for instruction in setup.iter().chain([&load, &add, &jump]) {
        if instruction.ip() != expected {
            return None;
        }
        expected = instruction.next_ip();
    }
    let is_lea = |instruction: &Instruction| instruction.code() == Code::Lea_r64_m;
    let lea = *setup.iter().find(|instruction| is_lea(instruction))?;
    if lea.memory_base() != Register::RIP {
        return None;
    }
    let copy = match setup.as_slice() {
        [_] => None,
        [first, second] => Some(if is_lea(first) { *second } else { *first }),
        _ => return None,
    };
    let base = lea.op0_register();
    let index = match copy {
        Some(copy) => {
            let zero_extends = if byte_compare {
                copy.code() == Code::Movzx_r32_rm8
            } else {
                matches!(copy.code(), Code::Mov_rm32_r32 | Code::Mov_r32_rm32)
            };
            if !zero_extends || !register_operands(&copy) || copy.op1_register() != selector {
                return None;
            }
            if lea.ip() < copy.ip() && base == selector.full_register() {
                return None;
            }
            copy.op0_register().full_register()
        }
        // The compared register indexes the table directly.
        None if !byte_compare && upper_half_is_zero(before, selector) => selector.full_register(),
        None => return None,
    };
    if base == index {
        return None;
    }
    let target = load.op0_register();
    if load.code() != Code::Movsxd_r64_rm32
        || load.op1_kind() != OpKind::Memory
        || load.memory_base() != base
        || load.memory_index() != index
        || load.memory_index_scale() != ENTRY_BYTES as u32
        || load.memory_displ_size() != 0
        || target == base
        || !matches!(add.code(), Code::Add_rm64_r64 | Code::Add_r64_rm64)
        || !register_operands(&add)
        || add.op0_register() != target
        || add.op1_register() != base
        || jump.code() != Code::Jmp_rm64
        || jump.op0_kind() != OpKind::Register
        || jump.op0_register() != target
    {
        return None;
    }

    let dispatch_end = jump.ip().checked_add(jump.len() as u64)?;
    let valid_destination = |address| {
        !(guarded_start..dispatch_end).contains(&address) && image.is_executable_address(address)
    };
    if !valid_destination(default_address) {
        return None;
    }
    let table_address = lea.ip_rel_memory_address();
    // Require the row alignment emitted by Clang/LLD for this PE pattern.
    if image.info.format == "pe" && table_address % ENTRY_BYTES as u64 != 0 {
        return None;
    }
    let (table_file_offset, bytes) =
        guarded_table_bytes(image, table_address, count as usize * ENTRY_BYTES)?;
    let mut entries = Vec::with_capacity(count as usize);
    for index in 0..count {
        let offset = index as usize * ENTRY_BYTES;
        let row: [u8; ENTRY_BYTES] = bytes.get(offset..offset + ENTRY_BYTES)?.try_into().ok()?;
        let target_address = table_address.checked_add_signed(i32::from_le_bytes(row).into())?;
        if !valid_destination(target_address) {
            return None;
        }
        entries.push(JumpTableEntry {
            index,
            entry_address: table_address.checked_add(offset as u64)?,
            file_offset: table_file_offset.checked_add(offset as u64)?,
            bytes: format!("{:08x}", u32::from_be_bytes(row)),
            target_address,
        });
    }

    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: guarded_start.checked_add(1)?,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: "x86_64_rip_relative_i32".to_owned(),
            selector: format!("{selector:?}").to_ascii_lowercase(),
            guard_address: branch.ip(),
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

fn register_operands(instruction: &Instruction) -> bool {
    instruction.op0_kind() == OpKind::Register && instruction.op1_kind() == OpKind::Register
}

fn record_bytes(record: &InstructionRecord) -> Option<([u8; 15], usize)> {
    let size = record.size as usize;
    let mut bytes = [0; 15];
    if record.bytes.byte_len() != size {
        return None;
    }
    bytes
        .get_mut(..size)?
        .copy_from_slice(record.bytes.as_slice());
    Some((bytes, size))
}

/// Whether `bytes` start with nothing but an optional REX prefix. Legacy
/// prefixes can change the addressing, segment base, or control-transfer
/// semantics.
fn plain_prefixes(bytes: &[u8]) -> bool {
    let opcode = match bytes {
        [0x40..=0x4f, opcode, ..] => *opcode,
        [opcode, ..] => *opcode,
        [] => return false,
    };
    !matches!(
        opcode,
        0x26 | 0x2e | 0x36 | 0x3e | 0x40..=0x4f | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
    )
}

fn decode_bytes(record: &InstructionRecord, bytes: &[u8]) -> Option<Instruction> {
    let instruction = crate::analysis::decode_x86(64, bytes, record.address);
    (!instruction.is_invalid()
        && instruction.len() == bytes.len()
        && record.address.checked_add(bytes.len() as u64).is_some())
    .then_some(instruction)
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    plain_prefixes(&bytes[..size]).then(|| decode_bytes(record, &bytes[..size]))?
}

/// As [`decode`], for the indirect jump of a dispatch: one `notrack` prefix
/// (3E) is allowed in front. On `JMP r/m64` with a register operand it
/// exempts the jump from CET indirect-branch tracking and has no other
/// effect (Intel SDM volume 1, section 17.3.8).
fn decode_jump(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    let bytes = &bytes[..size];
    let rest = bytes.strip_prefix(&[0x3e]).unwrap_or(bytes);
    plain_prefixes(rest).then(|| decode_bytes(record, bytes))?
}

/// Decode a record whatever its prefixes, to find out what it writes.
fn decode_any(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    decode_bytes(record, &bytes[..size])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Limits, RecordBytes, analyze_function, test_x64_graph};
    use iced_x86::{Decoder, DecoderOptions};

    #[test]
    fn dispatch_check_agrees_with_the_decoder_for_every_ff_modrm() {
        // Keep the return's flow label to exercise readers that rely on bytes alone.
        let mut graph = test_x64_graph(&[0xc3], 0x1000, 0x1000);
        for prefix in [&[][..], &[0x41], &[0x3e], &[0x3e, 0x4f], &[0x67]] {
            let mut jumps = 0;
            for modrm in 0..=u8::MAX {
                // Zero padding supplies any SIB and displacement the decoder consumes.
                let mut bytes = [0u8; 15];
                bytes[..prefix.len()].copy_from_slice(prefix);
                bytes[prefix.len()..prefix.len() + 2].copy_from_slice(&[0xff, modrm]);
                let record = &mut graph.blocks[0].instructions[0];
                let instruction =
                    Decoder::with_ip(64, &bytes, record.address, DecoderOptions::NONE).decode();
                record.bytes = RecordBytes::new(&bytes[..instruction.len()]);
                record.size = instruction.len() as u32;
                let jump = decode_any(record).is_some_and(|op| op.code() == Code::Jmp_rm64);
                assert_eq!(
                    may_have_dispatch(&graph),
                    jump,
                    "{prefix:x?} ff {modrm:02x}"
                );
                jumps += usize::from(jump);
            }
            assert_eq!(jumps, 32);
        }
    }

    #[test]
    fn dispatch_check_keeps_a_masked_table_and_its_resolved_jump() -> anyhow::Result<()> {
        let image =
            Image::open_snapshot_bytes("switch.elf".as_ref(), unguarded_elf_fixture().into())?;
        let graph = analyze_function(
            &image,
            0x40_1000,
            Limits {
                max_instructions: 256,
                max_blocks: 64,
            },
        )?;
        let jump = graph
            .blocks
            .iter()
            .filter_map(|block| block.instructions.last())
            .find(|record| record.address == 0x40_1013)
            .expect("jump through the table");
        assert_eq!(jump.jump_table.as_ref().unwrap().entries.len(), 4);
        assert!(may_have_dispatch(&graph));
        Ok(())
    }

    #[test]
    fn dispatch_check_uses_only_block_ends_and_defers_uncertain_records() {
        // jz ret; mov eax, 0xe0ff; ret; ret. Only the interior mov contains FF /4.
        let code = [0x74, 6, 0xb8, 0xff, 0xe0, 0, 0, 0xc3, 0xc3];
        let mut graph = test_x64_graph(&code, 0x1000, 0x1000);
        assert!(graph.blocks.len() > 1);
        assert!(!may_have_dispatch(&graph));
        for (bytes, size) in [(&code[2..7], 5), (&[0xc3], 2), (&[0; 16], 16), (&[], 0)] {
            let last = graph
                .blocks
                .last_mut()
                .unwrap()
                .instructions
                .last_mut()
                .unwrap();
            last.bytes = RecordBytes::new(bytes);
            last.size = size;
            assert!(decode_any(last).is_none_or(|op| op.code() != Code::Jmp_rm64));
            assert!(may_have_dispatch(&graph));
        }
    }
}
