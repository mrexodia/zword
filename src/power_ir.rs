//! PowerPC semantics for zword IR, from the Power ISA Version 3.1, Book I.
//!
//! Exact effects describe successful execution of the modelled fixed-point
//! instructions: arithmetic (with the carry bit XER[CA] where an instruction
//! sets it), logical, rotate-and-mask, shifts, extensions, compares (which
//! write their condition-register field), condition-register logic and
//! moves, special-register moves of LR, CTR and XER, loads and stores of
//! general registers (with update forms, byte-reversed forms and load and
//! store multiple) and 64-bit floating-point register moves, branches,
//! calls and returns. Memory is little-endian in zword's IR: a big-endian
//! access is a byte swap of the little-endian access, which keeps every
//! consumer exact.
//!
//! Calls through `bl`, `bctrl` and `blrl` are summarized under the image's
//! calling convention (an assumption about the callee, so `partial`).
//! Division and the multiply-high word forms are `partial` (the
//! architecture leaves some results undefined). Everything else
//! (floating-point arithmetic, vector and VSX instructions, conditional
//! returns, store-conditional, system calls, traps and other special
//! registers) is an explicit opaque effect whose reason names the
//! instruction.
//!
//! Conditional branches on a condition-register bit that a compare (or a
//! record form) of the same block set are lifted as a compare-and-branch on
//! the compare's own operands when no register those operands read was
//! written in between: the branch outcome is the same value, and the
//! pseudocode reads `if (a < b)` instead of a test of a CR bit.

use crate::analysis::{Block, InstructionRecord};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, PackedBinaryOp, PowerFloatOp,
    RegisterSlice, SelectCondition, Value, opaque,
};
use crate::power::{Insn, Op, Variant, decode_words, record_words};

/// Condition-register bits, one 1-bit root each, by CR bit number (CR0 LT
/// is bit 0): a compare writes four of them and a branch reads one, so a
/// test of a bit set in another block still reads as a comparison.
pub(crate) const CR_BITS: [&str; 32] = [
    "ppc_cr0_lt",
    "ppc_cr0_gt",
    "ppc_cr0_eq",
    "ppc_cr0_so",
    "ppc_cr1_lt",
    "ppc_cr1_gt",
    "ppc_cr1_eq",
    "ppc_cr1_so",
    "ppc_cr2_lt",
    "ppc_cr2_gt",
    "ppc_cr2_eq",
    "ppc_cr2_so",
    "ppc_cr3_lt",
    "ppc_cr3_gt",
    "ppc_cr3_eq",
    "ppc_cr3_so",
    "ppc_cr4_lt",
    "ppc_cr4_gt",
    "ppc_cr4_eq",
    "ppc_cr4_so",
    "ppc_cr5_lt",
    "ppc_cr5_gt",
    "ppc_cr5_eq",
    "ppc_cr5_so",
    "ppc_cr6_lt",
    "ppc_cr6_gt",
    "ppc_cr6_eq",
    "ppc_cr6_so",
    "ppc_cr7_lt",
    "ppc_cr7_gt",
    "ppc_cr7_eq",
    "ppc_cr7_so",
];
/// XER's summary-overflow and carry bits, 1-bit roots.
pub(crate) const SO: &str = "ppc_so";
pub(crate) const CA: &str = "ppc_ca";
/// XER's other bits (32 bits held; the SO and CA positions of this root
/// are not used).
pub(crate) const XER: &str = "ppc_xer";
const XER_SO_BIT: u32 = 31;
const XER_CA_BIT: u32 = 29;

/// Width of the PowerPC 1-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_bit_root(root: &str) -> bool {
    root == SO || root == CA || (root.starts_with("ppc_cr") && root.len() == 10)
}

/// Register root names of one variant.
#[derive(Clone, Copy)]
pub(crate) struct Names {
    pub bits: u8,
    pub gpr: [&'static str; 32],
    pub lr: &'static str,
    pub ctr: &'static str,
}

macro_rules! gprs {
    ($prefix:literal) => {
        [
            concat!($prefix, "0"),
            concat!($prefix, "1"),
            concat!($prefix, "2"),
            concat!($prefix, "3"),
            concat!($prefix, "4"),
            concat!($prefix, "5"),
            concat!($prefix, "6"),
            concat!($prefix, "7"),
            concat!($prefix, "8"),
            concat!($prefix, "9"),
            concat!($prefix, "10"),
            concat!($prefix, "11"),
            concat!($prefix, "12"),
            concat!($prefix, "13"),
            concat!($prefix, "14"),
            concat!($prefix, "15"),
            concat!($prefix, "16"),
            concat!($prefix, "17"),
            concat!($prefix, "18"),
            concat!($prefix, "19"),
            concat!($prefix, "20"),
            concat!($prefix, "21"),
            concat!($prefix, "22"),
            concat!($prefix, "23"),
            concat!($prefix, "24"),
            concat!($prefix, "25"),
            concat!($prefix, "26"),
            concat!($prefix, "27"),
            concat!($prefix, "28"),
            concat!($prefix, "29"),
            concat!($prefix, "30"),
            concat!($prefix, "31"),
        ]
    };
}

pub(crate) const NAMES64: Names = Names {
    bits: 64,
    gpr: gprs!("ppc_r"),
    lr: "ppc_lr",
    ctr: "ppc_ctr",
};

pub(crate) const NAMES32: Names = Names {
    bits: 32,
    gpr: gprs!("ppc32_r"),
    lr: "ppc32_lr",
    ctr: "ppc32_ctr",
};

pub(crate) const FPRS: [&str; 32] = gprs!("ppc_f");
pub(crate) const VRS: [&str; 32] = gprs!("ppc_v");
pub(crate) const VRSAVE: &str = "ppc_vrsave";

pub(crate) fn names(variant: Variant) -> &'static Names {
    if variant.wide() { &NAMES64 } else { &NAMES32 }
}

/// The calling convention of an image's code.
pub(crate) fn convention(variant: Variant) -> CallConvention {
    match variant {
        Variant::Ppc32 | Variant::Espresso => CallConvention::Ppc32Sysv,
        Variant::Ppc64 => CallConvention::Ppc64ElfV1,
        Variant::Ppc64Le => CallConvention::Ppc64ElfV2,
        Variant::CellPpu => CallConvention::CellPpuIlp32,
    }
}

/// A compare whose condition-register field result a later branch may use
/// directly: `left` against `right`, both read before the compare.
#[derive(Clone)]
struct Compared {
    signed: bool,
    left: Value,
    right: Value,
    /// Register roots the operands read.
    reads: Vec<&'static str>,
}

struct Lifter {
    variant: Variant,
    names: &'static Names,
    bits: u16,
    fields: [Option<Compared>; 8],
    /// The function's entry address.
    entry: u64,
    /// Last constant loaded into `r11` within the current straight-line run
    /// (used to size PS3 Cell LV2 `sc` syscall operand lists without
    /// hallucinating unused incoming registers).
    last_r11_imm: Option<u32>,
    /// True when the enclosing function never touches XER[SO] (`mtxer`,
    /// `mfxer`, `mcrxr`, or `OE=1` arithmetic), so architected `CR[SO]`
    /// copies from `XER[SO]` are constant zero rather than an unknown read.
    assume_xer_so_zero: bool,
}

/// Recognized out-of-line PowerPC/SNC prologue callee-save millicode
/// (`_savegpr0_N`, `_savegpr1_N`, `_savefpr_N`): saves `first_reg..=31` to
/// `-8*(32-r)(base_reg)` (and optionally `r0` to `16(r1)`), then `blr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerSaveMillicode {
    pub base_reg: u8,
    pub fpr: bool,
    pub first_reg: u8,
    pub saves_lr: bool,
}

/// Scans executable segments of a big-endian 64-bit PowerPC / Cell PPU image
/// for unnamed out-of-line save millicode tables (`std rN..r31, -8*(32-N)(r1|r12)`
/// or `stfd fN..f31, -8*(32-N)(r1|r12)` followed by optional `std r0, 16(r1)`
/// and `blr`).
pub(crate) fn scan_save_millicode(image: &crate::image::Image) -> Vec<(u64, PowerSaveMillicode)> {
    if !matches!(
        Variant::for_architecture(&image.info.architecture),
        Some(Variant::Ppc64 | Variant::CellPpu)
    ) {
        return Vec::new();
    }
    let mut found = Vec::new();
    const CHUNK: u64 = crate::image::MAX_MAPPED_BYTE_READ as u64;
    const OVERLAP: u64 = 96; // 24 words covers max 18 saves + std r0 + blr
    let mut seen = std::collections::HashSet::new();
    for seg in &image.info.segments {
        if !seg.executable {
            continue;
        }
        let total = seg.file_size.min(seg.memory_size);
        if total < 8 || total > 64 * 1024 * 1024 {
            continue;
        }
        let mut off = 0u64;
        while off < total {
            let chunk_start = off.saturating_sub(OVERLAP) & !3;
            let chunk_end = (off + CHUNK).min(total) & !3;
            if chunk_end <= chunk_start + 4 {
                break;
            }
            let chunk_len = (chunk_end - chunk_start).min(CHUNK) as usize;
            if let Ok(read) = image.read_mapped_bytes(seg.address + chunk_start, chunk_len) {
                let bytes = read.bytes.as_slice();
                let nwords = bytes.len() / 4;
                let word_at = |idx: usize| -> u32 {
                    let o = idx * 4;
                    u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                };
                for i in 1..nwords {
                    if word_at(i) != 0x4e80_0020 {
                        continue;
                    }
                    let (last_save_idx, saves_lr) = if i >= 2 && word_at(i - 1) == 0xf801_0010 {
                        (i - 2, true)
                    } else {
                        (i - 1, false)
                    };
                    let last_w = word_at(last_save_idx);
                    // Save helpers (`_savegpr0`, `_savegpr1`, `_savefpr`) and
                    // `bl`-called restore helpers (`_restgpr1`, `_restfpr1` off
                    // `r12` without LR reload, which return to the caller's
                    // epilogue right before `b _restfpr_M`).
                    let (base_reg, fpr, op_hi) = match last_w {
                        0xfbe1_fff8 => (1u8, false, 62u32 << 26), // std  r31, -8(r1)
                        0xfbec_fff8 => (12u8, false, 62u32 << 26), // std  r31, -8(r12)
                        0xdbe1_fff8 => (1u8, true, 54u32 << 26),  // stfd f31, -8(r1)
                        0xdbec_fff8 => (12u8, true, 54u32 << 26), // stfd f31, -8(r12)
                        0xebec_fff8 if !saves_lr => (12u8, false, 58u32 << 26), // ld  r31, -8(r12)
                        0xcbec_fff8 if !saves_lr => (12u8, true, 50u32 << 26), // lfd f31, -8(r12)
                        _ => continue,
                    };
                    let mut reg_num = 31u8;
                    let mut cur = last_save_idx;
                    loop {
                        let entry_addr = seg.address + chunk_start + (cur as u64) * 4;
                        if seen.insert(entry_addr) {
                            found.push((
                                entry_addr,
                                PowerSaveMillicode {
                                    base_reg,
                                    fpr,
                                    first_reg: reg_num,
                                    saves_lr,
                                },
                            ));
                        }
                        if reg_num <= 14 || cur == 0 {
                            break;
                        }
                        reg_num -= 1;
                        cur -= 1;
                        let expected_disp = (-8i16 * i16::from(32 - reg_num)) as u16;
                        let expected = op_hi
                            | (u32::from(reg_num) << 21)
                            | (u32::from(base_reg) << 16)
                            | u32::from(expected_disp);
                        if word_at(cur) != expected {
                            break;
                        }
                    }
                }
            }
            off += CHUNK - OVERLAP;
        }
    }
    found
}

/// Replaces direct calls to PowerPC out-of-line callee-save prologue millicode
/// (`_savegpr0_*`, `_savegpr1_*`, `_savefpr_*`) with `Effect::Nop` so all
/// incoming argument registers (`r3..r10`, `f1..f13`, `v2..v13`), `r0`, `r1`,
/// `r2`, and `r13` flow cleanly across the prologue without bogus call clobbers.
pub(crate) fn rewrite_save_millicode_calls(
    ir: &mut crate::ir::FunctionIr,
    lookup: impl Fn(u64) -> Option<PowerSaveMillicode>,
) {
    for block in &mut ir.blocks {
        for insn in &mut block.instructions {
            let target = insn.effects.iter().find_map(|eff| match eff {
                Effect::AbiCall {
                    target: ControlTarget::Direct { address },
                    convention: CallConvention::Ppc64ElfV1 | CallConvention::CellPpuIlp32,
                    ..
                } => Some(*address),
                _ => None,
            });
            if target.and_then(&lookup).is_some() {
                insn.status = LiftStatus::Exact;
                insn.effects = vec![Effect::Nop];
            }
        }
    }
}

/// Extracts the constant prologue stack-frame allocation (`frame_size > 0`)
/// from a PowerPC / Cell PPU function's entry block (`stdu r1, -frame(r1)`,
/// `stwu r1, -frame(r1)`, `addi r1, r1, -frame`, or `addis/ori r0; stdux r1,
/// r1, r0`). Used to convert post-prologue `r1`-based DWARF frame slots
/// (`DW_OP_bregx(r1, +off)` / `DW_OP_fbreg` with `DW_AT_frame_base = r1`) into
/// entry-SP offsets (`off - frame_size`).
pub fn power_prologue_frame_size(graph: &crate::analysis::FunctionGraph) -> Option<u64> {
    let entry = graph.blocks.iter().find(|b| b.start == graph.entry)?;
    let mut const_regs = [None::<i64>; 32];
    for rec in entry.instructions.iter().take(24) {
        if rec.size != 4 || rec.bytes.byte_len() != 4 {
            break;
        }
        let mut raw = [0u8; 4];
        if crate::ir::decode_hex_into(&rec.bytes, &mut raw) != Some(4) {
            break;
        }
        let word = u32::from_be_bytes(raw);
        let op = word >> 26;
        let rt = ((word >> 21) & 0x1f) as usize;
        let ra = ((word >> 16) & 0x1f) as usize;
        match op {
            // stdu r1, ds(r1) -> op=62, rt=1, ra=1, xo=1
            62 if rt == 1 && ra == 1 && (word & 3) == 1 => {
                let ds = ((word & 0xfffc) as i16) as i64;
                if ds < 0 {
                    return Some((-ds) as u64);
                }
            }
            // stwu r1, d(r1) -> op=37, rt=1, ra=1
            37 if rt == 1 && ra == 1 => {
                let d = ((word & 0xffff) as i16) as i64;
                if d < 0 {
                    return Some((-d) as u64);
                }
            }
            // addi r1, r1, -frame -> op=14, rt=1, ra=1
            14 if rt == 1 && ra == 1 => {
                let d = ((word & 0xffff) as i16) as i64;
                if d < 0 {
                    return Some((-d) as u64);
                }
            }
            // lis / addis rD, 0, imm (for large frames > 32 KiB)
            15 if ra == 0 => {
                let imm = (((word & 0xffff) as i16) as i64) << 16;
                const_regs[rt] = Some(imm);
            }
            // li / addi rD, 0, imm
            14 if ra == 0 => {
                const_regs[rt] = Some(((word & 0xffff) as i16) as i64);
            }
            // ori rA, rS, uimm
            24 => {
                let rs = rt;
                let uimm = (word & 0xffff) as i64;
                const_regs[ra] = const_regs[rs].map(|v| v | uimm);
            }
            // stdux r1, r1, rB (op=31, xo=181) or stwux r1, r1, rB (op=31, xo=183)
            31 if rt == 1 && ra == 1 => {
                let xo = (word >> 1) & 0x3ff;
                let rb = ((word >> 11) & 0x1f) as usize;
                if (xo == 181 || xo == 183)
                    && let Some(delta) = const_regs[rb]
                    && delta < 0
                {
                    return Some((-delta) as u64);
                }
            }
            _ => {}
        }
    }
    None
}

fn ppc_gpr_index(root: &str) -> Option<usize> {
    let rest = root.strip_prefix("ppc_r")?;
    let n: usize = rest.parse().ok()?;
    (n < 32).then_some(n)
}

fn substitute_toc_in_ea(ea: &mut EffectiveAddress, toc: u64, const_regs: &[Option<u64>; 32]) {
    let Some(base_slice) = ea.base.as_ref() else {
        return;
    };
    let Some(idx) = ppc_gpr_index(base_slice.root.as_str()) else {
        return;
    };
    let base_val = if idx == 2 { Some(toc) } else { const_regs[idx] };
    let Some(base_val) = base_val else {
        return;
    };
    let addr = base_val.wrapping_add_signed(ea.displacement);
    ea.base = None;
    if ea.index.is_none() {
        ea.displacement = 0;
        ea.absolute = Some(addr);
    } else {
        ea.displacement = addr as i64;
    }
}

fn substitute_toc_in_value(
    value: &mut Value,
    toc: u64,
    const_regs: &[Option<u64>; 32],
    read_u32: &impl Fn(u64) -> Option<u32>,
    read_u64: &impl Fn(u64) -> Option<u64>,
) {
    match value {
        Value::Read { location } => match location.as_mut() {
            Location::Register { slice } => {
                if slice.root.as_str() == "ppc_r2" && slice.low_bit == 0 {
                    *value = constant(toc, u16::from(slice.bits));
                }
            }
            Location::Memory { address, .. } => {
                substitute_toc_in_ea(address, toc, const_regs);
            }
        },
        Value::ReadMemoryLanes { address, .. } => {
            substitute_toc_in_ea(address, toc, const_regs);
        }
        Value::Address { address, bits } => {
            substitute_toc_in_ea(address, toc, const_regs);
            if let Some(abs) = address.absolute {
                *value = constant(abs, *bits);
            }
        }
        Value::Binary {
            op,
            left,
            right,
            bits,
        } => {
            substitute_toc_in_value(left, toc, const_regs, read_u32, read_u64);
            substitute_toc_in_value(right, toc, const_regs, read_u32, read_u64);
            if *op == BinaryOp::Add
                && let (Value::Constant { value: a, .. }, Value::Constant { value: b, .. }) =
                    (left.as_ref(), right.as_ref())
            {
                let sum = a.wrapping_add(*b);
                let masked = if *bits == 32 { sum & 0xffff_ffff } else { sum };
                *value = constant(masked, *bits);
            }
        }
        Value::CountLeadingZeros { value: inner, .. }
        | Value::RepeatLane { value: inner, .. }
        | Value::PackedShiftLeft { value: inner, .. } => {
            substitute_toc_in_value(inner, toc, const_regs, read_u32, read_u64);
        }
        Value::ByteSwap {
            value: inner,
            bits,
            lane_bits,
        } => {
            substitute_toc_in_value(inner, toc, const_regs, read_u32, read_u64);
            // Fold big-endian static `.got` / `.toc` pointer loads directly
            // into exact address constants.
            if *bits == *lane_bits
                && let Value::Read { location } = inner.as_ref()
                && let Location::Memory {
                    address,
                    bits: mem_bits,
                } = location.as_ref()
                && *mem_bits == *bits
                && let Some(slot) = address.absolute
            {
                if *bits == 32
                    && let Some(v) = read_u32(slot)
                {
                    *value = constant(u64::from(v), 32);
                } else if *bits == 64
                    && let Some(v) = read_u64(slot)
                {
                    *value = constant(v, 64);
                }
            }
        }
        Value::Extend {
            value: inner,
            bits,
            signed,
        } => {
            substitute_toc_in_value(inner, toc, const_regs, read_u32, read_u64);
            if let Value::Constant {
                value: v,
                bits: src_bits,
            } = inner.as_ref()
            {
                let ext = if *signed {
                    match *src_bits {
                        8 => (*v as u8 as i8 as i64) as u64,
                        16 => (*v as u16 as i16 as i64) as u64,
                        32 => (*v as u32 as i32 as i64) as u64,
                        _ => *v,
                    }
                } else {
                    *v
                };
                *value = constant(ext, *bits);
            }
        }
        Value::MultiplyHigh { left, right, .. }
        | Value::MipsDivide { left, right, .. }
        | Value::PackedBinary { left, right, .. } => {
            substitute_toc_in_value(left, toc, const_regs, read_u32, read_u64);
            substitute_toc_in_value(right, toc, const_regs, read_u32, read_u64);
        }
        Value::Select {
            condition,
            when_true,
            when_false,
            ..
        } => {
            if let crate::ir::SelectCondition::Compare { operands, .. } = condition {
                substitute_toc_in_value(&mut operands[0], toc, const_regs, read_u32, read_u64);
                substitute_toc_in_value(&mut operands[1], toc, const_regs, read_u32, read_u64);
            }
            substitute_toc_in_value(when_true, toc, const_regs, read_u32, read_u64);
            substitute_toc_in_value(when_false, toc, const_regs, read_u32, read_u64);
        }
        Value::Constant { .. } => {}
        _ => {}
    }
}

/// Resolves fixed-TOC (`ppc_r2`) addresses and static `.got`/`.toc` pointer
/// slots in a Cell PPU `FunctionIr`, turning `*(uint32_t*)(ppc_r2 + disp)`
/// into exact target constants (globals, strings, vtables, float literals)
/// and eliding descriptor TOC reloads (`lwz r2, 4(rX)` before `bctrl`).
pub(crate) fn resolve_cell_ppu_toc(
    ir: &mut crate::ir::FunctionIr,
    toc: u64,
    read_u32: impl Fn(u64) -> Option<u32>,
    read_u64: impl Fn(u64) -> Option<u64>,
) {
    for block in &mut ir.blocks {
        let mut const_regs: [Option<u64>; 32] = [None; 32];
        const_regs[2] = Some(toc);
        for insn in &mut block.instructions {
            // Descriptor indirect calls reload `ppc_r2` right before `bctrl`
            // (paired with elided `std/ld r2, 0x28(r1)`). In a static executable
            // TOC is constant, so elide the dead descriptor reload of `ppc_r2`.
            let writes_only_r2 = !insn.effects.is_empty()
                && insn.effects.iter().all(|e| {
                    matches!(
                        e,
                        Effect::Write {
                            destination: Location::Register { slice },
                            ..
                        } if slice.root.as_str() == "ppc_r2"
                    )
                });
            if writes_only_r2 {
                insn.effects = vec![Effect::Nop];
                continue;
            }
            for eff in &mut insn.effects {
                match eff {
                    Effect::Write {
                        destination, value, ..
                    } => {
                        substitute_toc_in_value(value, toc, &const_regs, &read_u32, &read_u64);
                        if let Location::Memory { address, .. } = destination {
                            substitute_toc_in_ea(address, toc, &const_regs);
                        }
                        if let Location::Register { slice } = destination
                            && let Some(idx) = ppc_gpr_index(slice.root.as_str())
                        {
                            if idx == 2 {
                                const_regs[2] = Some(toc);
                            } else if let Value::Constant { value: v, .. } = value {
                                const_regs[idx] = Some(*v);
                            } else {
                                const_regs[idx] = None;
                            }
                        }
                    }
                    Effect::PowerFloat { operands, .. } | Effect::PowerVector { operands, .. } => {
                        for op in operands {
                            substitute_toc_in_value(op, toc, &const_regs, &read_u32, &read_u64);
                        }
                    }
                    Effect::AbiCall { .. } => {
                        // Calls preserve r14..r31 + r1/r2/r13; invalidate volatile r0, r3..r12.
                        const_regs[0] = None;
                        for r in &mut const_regs[3..=12] {
                            *r = None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn value_reads_reg(value: &Value, root: &str) -> bool {
    match value {
        Value::Read { location } => match location.as_ref() {
            Location::Register { slice } => slice.root.as_str() == root,
            Location::Memory { address, .. } => {
                address
                    .base
                    .as_ref()
                    .is_some_and(|s| s.root.as_str() == root)
                    || address
                        .index
                        .as_ref()
                        .is_some_and(|s| s.root.as_str() == root)
            }
        },
        Value::ReadMemoryLanes { address, .. } | Value::Address { address, .. } => {
            address
                .base
                .as_ref()
                .is_some_and(|s| s.root.as_str() == root)
                || address
                    .index
                    .as_ref()
                    .is_some_and(|s| s.root.as_str() == root)
        }
        Value::Extend { value: v, .. }
        | Value::ByteSwap { value: v, .. }
        | Value::CountLeadingZeros { value: v, .. }
        | Value::RepeatLane { value: v, .. }
        | Value::PackedShiftLeft { value: v, .. } => value_reads_reg(v, root),
        Value::Binary { left, right, .. }
        | Value::MultiplyHigh { left, right, .. }
        | Value::MipsDivide { left, right, .. }
        | Value::PackedBinary { left, right, .. } => {
            value_reads_reg(left, root) || value_reads_reg(right, root)
        }
        Value::Select {
            condition,
            when_true,
            when_false,
            ..
        } => {
            let cond_reads = match condition {
                crate::ir::SelectCondition::Compare { operands, .. } => {
                    value_reads_reg(&operands[0], root) || value_reads_reg(&operands[1], root)
                }
                _ => false,
            };
            cond_reads || value_reads_reg(when_true, root) || value_reads_reg(when_false, root)
        }
        _ => false,
    }
}

/// Extracts `(dest_gpr_idx, src_value)` from a single-effect `cntlzw rA, rS`
/// (`rA = Extend(CountLeadingZeros(src, 32), 64, false)`).
fn match_cntlzw_write(effects: &[Effect]) -> Option<(usize, Value)> {
    let [
        Effect::Write {
            destination: Location::Register { slice: dest },
            value:
                Value::Extend {
                    value: inner,
                    bits: 64,
                    signed: false,
                },
            ..
        },
    ] = effects
    else {
        return None;
    };
    let Value::CountLeadingZeros {
        value: src,
        bits: 32,
    } = inner.as_ref()
    else {
        return None;
    };
    Some((ppc_gpr_index(dest.root.as_str())?, src.as_ref().clone()))
}

/// Extracts `(dest_gpr_idx, src_gpr_idx)` from a single-effect `srwi rB, rA, 5`
/// (`rlwinm rB, rA, 27, 31, 31`).
fn match_srwi5_write(effects: &[Effect]) -> Option<(usize, usize)> {
    let [
        Effect::Write {
            destination: Location::Register { slice: dest },
            value:
                Value::Extend {
                    value: inner,
                    bits: 64,
                    signed: false,
                },
            ..
        },
    ] = effects
    else {
        return None;
    };
    let Value::Binary {
        op: BinaryOp::And,
        left,
        right,
        bits: 32,
    } = inner.as_ref()
    else {
        return None;
    };
    if !matches!(right.as_ref(), Value::Constant { value: 1, .. }) {
        return None;
    }
    let src = match left.as_ref() {
        Value::Binary {
            op: BinaryOp::RotateLeft,
            left: src,
            right: amount,
            bits: 32,
        } if matches!(amount.as_ref(), Value::Constant { value: 27, .. }) => src,
        Value::Binary {
            op: BinaryOp::ShiftRight,
            left: src,
            right: amount,
            bits: 32,
        } if matches!(amount.as_ref(), Value::Constant { value: 5, .. }) => src,
        _ => return None,
    };
    let Value::Read { location } = src.as_ref() else {
        return None;
    };
    let Location::Register { slice: s } = location.as_ref() else {
        return None;
    };
    Some((
        ppc_gpr_index(dest.root.as_str())?,
        ppc_gpr_index(s.root.as_str())?,
    ))
}

/// Folds canonical branchless PowerPC `cntlzw rA, rS; srwi rB, rA, 5` into
/// `(rS == 0)`, soundly handling both `rB == rA` (including `cntlzw r6, r6;
/// srwi r6, r6, 5`) and `rB != rA` (when `rA` does not overwrite `rS`).
fn fold_block_idioms(instructions: &mut [InstructionIr]) {
    let len = instructions.len();
    let mut i = 0;
    while i + 1 < len {
        if let Some((clz_dst, orig_src)) = match_cntlzw_write(&instructions[i].effects)
            && let Some((srwi_dst, srwi_src)) = match_srwi5_write(&instructions[i + 1].effects)
            && srwi_src == clz_dst
        {
            let eq_zero = Value::Select {
                condition: crate::ir::SelectCondition::Compare {
                    predicate: crate::ir::MipsPredicate::Eq,
                    operands: Box::new([orig_src.clone(), constant(0, 32)]),
                },
                when_true: Box::new(constant(1, 64)),
                when_false: Box::new(constant(0, 64)),
                bits: 64,
            };
            if srwi_dst == clz_dst {
                // `cntlzw rA, rS; srwi rA, rA, 5`: `rA` is dead after `i+1`,
                // so evaluate `orig_src == 0` at `i` (before `rA` overwrites
                // `rS` when `rA == rS`) and elide `i+1`.
                if let [Effect::Write { value, .. }] = instructions[i].effects.as_mut_slice() {
                    *value = eq_zero;
                }
                instructions[i + 1].effects = vec![Effect::Nop];
                i += 2;
                continue;
            } else if !value_reads_reg(&orig_src, NAMES64.gpr[clz_dst]) {
                // `rB != rA` and `rA` did not clobber `rS`: rewrite `i+1`
                // directly while preserving `rA` in case it is still live.
                if let [Effect::Write { value, .. }] = instructions[i + 1].effects.as_mut_slice() {
                    *value = eq_zero;
                }
                i += 2;
                continue;
            }
        }
        i += 1;
    }
}

pub(crate) fn fold_power_idioms(ir: &mut crate::ir::FunctionIr) {
    for block in &mut ir.blocks {
        fold_block_idioms(&mut block.instructions);
    }
}

/// Whether any instruction in `graph` reads or writes `XER[SO]` (`mtxer`,
/// `mfxer`, `mcrxr`, or an `OE=1` overflow-setting fixed-point op).
pub(crate) fn graph_uses_xer_so(graph: &crate::analysis::FunctionGraph, variant: Variant) -> bool {
    for block in &graph.blocks {
        for record in &block.instructions {
            let Some((word, _)) = record_words(variant, &record.bytes.as_str()) else {
                continue;
            };
            if (word >> 26) != 31 {
                continue;
            }
            let xo = (word >> 1) & 0x3ff;
            match xo {
                // mfxer / mtxer (SPR 1)
                339 | 467 => {
                    let spr = ((word >> 16) & 31) | (((word >> 11) & 31) << 5);
                    if spr == 1 {
                        return true;
                    }
                }
                // mcrxr
                512 => return true,
                // OE=1 fixed-point overflow-setting forms (xo = base | 512)
                520 | 522 | 552 | 616 | 648 | 650 | 712 | 714 | 744 | 745 | 746 | 747 | 778
                | 969 | 971 | 1001 | 1003 => return true,
                _ => {}
            }
        }
    }
    false
}

/// Lift every record of a block in order. `entry` is the function's entry
/// address: on 64-bit ELFv2 code, r12 holds it there by the ABI.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by block-level unit tests")
)]
pub(crate) fn lift_block(block: &Block, variant: Variant, entry: u64) -> Vec<InstructionIr> {
    lift_block_with_xer_so(block, variant, entry, false)
}

/// Like [`lift_block`], with function-level `assume_xer_so_zero` knowledge.
pub(crate) fn lift_block_with_xer_so(
    block: &Block,
    variant: Variant,
    entry: u64,
    assume_xer_so_zero: bool,
) -> Vec<InstructionIr> {
    let mut lifter = Lifter {
        variant,
        names: names(variant),
        bits: u16::from(names(variant).bits),
        fields: Default::default(),
        entry,
        last_r11_imm: None,
        assume_xer_so_zero,
    };
    let mut previous_end = None;
    block
        .instructions
        .iter()
        .map(|record| {
            if previous_end != Some(record.address) {
                lifter.fields = Default::default();
                lifter.last_r11_imm = None;
            }
            previous_end = record.address.checked_add(u64::from(record.size));
            match decode(record, variant) {
                Some(instruction) => lifter.lift(record, &instruction),
                None => {
                    lifter.fields = Default::default();
                    opaque(record, "invalid or unrecognized PowerPC instruction bytes")
                }
            }
        })
        .collect()
}

fn decode(record: &InstructionRecord, variant: Variant) -> Option<Insn> {
    if !record.address.is_multiple_of(4) || record.flow == "invalid" {
        return None;
    }
    let (word, next) = record_words(variant, &record.bytes.as_str())?;
    let instruction = decode_words(variant, word, next, record.address)?;
    (u32::from(instruction.len) == record.size).then_some(instruction)
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1 << bits) - 1)
    };
    Value::Constant { value, bits }
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

/// A value of `bits` bits as a 64-bit value.
fn to64(value: Value, bits: u16, signed: bool) -> Value {
    if bits >= 64 {
        value
    } else {
        extend(value, 64, signed)
    }
}

fn select(
    predicate: MipsPredicate,
    left: Value,
    right: Value,
    yes: Value,
    no: Value,
    bits: u16,
) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(yes),
        when_false: Box::new(no),
        bits,
    }
}

fn slice(root: &str, low_bit: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    }
}

fn reg(root: &str, low_bit: u8, bits: u8) -> Location {
    Location::Register {
        slice: slice(root, low_bit, bits),
    }
}

fn read_loc(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write_loc(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

fn exact(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Exact, effects))
}

fn partial(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Partial, effects))
}

/// Register operand numbers of a decoded instruction, in order.
fn regs(instruction: &Insn) -> Vec<u8> {
    instruction
        .operands()
        .iter()
        .filter_map(|op| match op {
            Op::R(n) => Some(*n),
            _ => None,
        })
        .collect()
}

fn imm(instruction: &Insn, index: usize) -> Option<i64> {
    instruction
        .operands()
        .iter()
        .filter_map(|op| match op {
            Op::Imm(v) => Some(*v),
            _ => None,
        })
        .nth(index)
}

fn mem(instruction: &Insn) -> Option<(i64, u8)> {
    instruction.operands().iter().find_map(|op| match op {
        Op::Mem(d, b) => Some((*d, *b)),
        _ => None,
    })
}

/// Fields of the raw word.
fn rt(word: u32) -> u8 {
    ((word >> 21) & 31) as u8
}
fn ra(word: u32) -> u8 {
    ((word >> 16) & 31) as u8
}
fn rb(word: u32) -> u8 {
    ((word >> 11) & 31) as u8
}

/// Mask with bits `mb..=me` set in IBM numbering of a `width`-bit word.
fn mask(mb: u32, me: u32, width: u32) -> u64 {
    let ones = |from: u32, to: u32| -> u64 {
        // IBM bits from..=to of a width-bit value, as LSB-numbered bits.
        let high = width - 1 - from;
        let low = width - 1 - to;
        let span = high - low + 1;
        let bits = if span >= 64 {
            u64::MAX
        } else {
            (1u64 << span) - 1
        };
        bits << low
    };
    if mb <= me {
        ones(mb, me)
    } else {
        ones(0, me) | ones(mb, width - 1)
    }
}

impl Lifter {
    fn gpr_root(&self, n: u8) -> &'static str {
        self.names.gpr[usize::from(n & 31)]
    }

    fn gpr(&self, n: u8) -> Location {
        reg(self.gpr_root(n), 0, self.names.bits)
    }

    fn read(&self, n: u8) -> Value {
        read_loc(self.gpr(n))
    }

    /// The low 32 bits of a register.
    fn read32(&self, n: u8) -> Value {
        read_loc(reg(self.gpr_root(n), 0, 32))
    }

    /// RA, or zero for register 0 (the `(RA|0)` operand).
    fn read_or_zero(&self, n: u8) -> Value {
        if n == 0 {
            constant(0, self.bits)
        } else {
            self.read(n)
        }
    }

    fn write(&self, n: u8, value: Value) -> Effect {
        write_loc(self.gpr(n), value)
    }

    fn c(&self, value: u64) -> Value {
        constant(value, self.bits)
    }

    fn bin(&self, op: BinaryOp, left: Value, right: Value) -> Value {
        binary(op, left, right, self.bits)
    }

    /// A 32-bit value widened to the register (unsigned unless asked).
    fn widen(&self, value: Value, signed: bool) -> Value {
        if self.bits == 32 {
            value
        } else {
            extend(value, self.bits, signed)
        }
    }

    /// Effective address `(RA|0) + D` of a D-form access.
    fn address(&self, base: u8, displacement: i64) -> EffectiveAddress {
        let (base, absolute, displacement) = if base == 0 {
            (None, Some(self.variant.wrap(displacement as u64)), 0)
        } else {
            (
                Some(slice(self.gpr_root(base), 0, self.names.bits)),
                None,
                displacement,
            )
        };
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base,
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: self.names.bits,
            absolute,
        })
    }

    /// Effective address `(RA|0) + RB` of an X-form access.
    fn indexed(&self, base: u8, index: u8) -> EffectiveAddress {
        let index_slice = slice(self.gpr_root(index), 0, self.names.bits);
        if base == 0 {
            return EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: Some(index_slice),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: 0,
                address_bits: self.names.bits,
                absolute: None,
            });
        }
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: Some(slice(self.gpr_root(base), 0, self.names.bits)),
            index: Some(index_slice),
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: self.names.bits,
            absolute: None,
        })
    }

    /// A memory value in the image's byte order.
    fn load(&self, address: EffectiveAddress, bits: u16, reversed: bool) -> Value {
        let raw = read_loc(Location::Memory { address, bits });
        // Little-endian IR memory: swap for big-endian data, or for a
        // byte-reversed access in a little-endian image.
        if bits > 8 && (self.variant.little_endian() == reversed) {
            Value::ByteSwap {
                value: Box::new(raw),
                bits,
                lane_bits: bits,
            }
        } else {
            raw
        }
    }

    fn store(&self, address: EffectiveAddress, bits: u16, value: Value, reversed: bool) -> Effect {
        let value = if bits > 8 && (self.variant.little_endian() == reversed) {
            Value::ByteSwap {
                value: Box::new(value),
                bits,
                lane_bits: bits,
            }
        } else {
            value
        };
        write_loc(Location::Memory { address, bits }, value)
    }

    fn cr_bit(bit: u8) -> Location {
        reg(CR_BITS[usize::from(bit & 31)], 0, 1)
    }

    /// The writes of CR field `field` by comparing `left` with `right`: LT,
    /// GT and EQ from the comparison, SO copied from XER.
    fn compare_bits(&self, field: u8, signed: bool, left: Value, right: Value) -> Vec<Effect> {
        let bit = |predicate, a: Value, b: Value| {
            select(predicate, a, b, constant(1, 1), constant(0, 1), 1)
        };
        let (lt, gt) = if signed {
            (
                bit(MipsPredicate::Lt, left.clone(), right.clone()),
                bit(MipsPredicate::Gt, left.clone(), right.clone()),
            )
        } else {
            // a >u b is b <u a.
            (
                bit(MipsPredicate::Ltu, left.clone(), right.clone()),
                bit(MipsPredicate::Ltu, right.clone(), left.clone()),
            )
        };
        let eq = bit(MipsPredicate::Eq, left, right);
        let base = 4 * (field & 7);
        let so = if self.assume_xer_so_zero {
            constant(0, 1)
        } else {
            read_loc(reg(SO, 0, 1))
        };
        vec![
            write_loc(Self::cr_bit(base), lt),
            write_loc(Self::cr_bit(base + 1), gt),
            write_loc(Self::cr_bit(base + 2), eq),
            write_loc(Self::cr_bit(base + 3), so),
        ]
    }

    /// Record form: CR0 from the signed comparison of the result with zero.
    fn record_cr0(&self, result: Value, bits: u16) -> Vec<Effect> {
        let zero = constant(0, bits);
        self.compare_bits(0, true, result, zero)
    }

    fn lift(&mut self, record: &InstructionRecord, instruction: &Insn) -> InstructionIr {
        let mut compared = None;
        let lifted = self.lift_one(record, instruction, &mut compared);
        let (status, effects) = lifted.unwrap_or_else(|| {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: format!("PowerPC {} is not modelled", full_mnemonic(instruction)),
                }],
            )
        });
        self.update_fields(&effects, compared);
        let word = instruction.word;
        if instruction.len == 4 {
            match word >> 26 {
                14 if rt(word) == 11 && ra(word) == 0 => {
                    self.last_r11_imm = u32::try_from(i64::from(word as u16 as i16)).ok();
                }
                15 if rt(word) == 11 && ra(word) == 0 => {
                    self.last_r11_imm = Some(u32::from(word as u16) << 16);
                }
                24 if ra(word) == 11 && rt(word) == 11 => {
                    self.last_r11_imm = self.last_r11_imm.map(|v| v | u32::from(word as u16));
                }
                16 | 17 | 18 | 19 => self.last_r11_imm = None,
                _ if rt(word) == 11 || (matches!(word >> 26, 20..=31) && ra(word) == 11) => {
                    self.last_r11_imm = None;
                }
                _ => {}
            }
        }
        InstructionIr {
            address: record.address,
            size: record.size,
            bytes: record.bytes.as_str().into(),
            status,
            effects,
            pe_import: None,
        }
    }

    /// Forget fused compares whose operands this instruction's effects may
    /// change, then remember the compare this instruction made.
    fn update_fields(&mut self, effects: &[Effect], compared: Option<(u8, Compared)>) {
        let mut written: Vec<&str> = Vec::new();
        let mut everything = false;
        for effect in effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    ..
                } => written.push(slice.root.as_str()),
                Effect::Write { .. } | Effect::Nop | Effect::RiscvBranch { .. } => {}
                Effect::Branch { .. } => {}
                Effect::Aarch64Divide { destination, .. } => {
                    written.push(destination.root.as_str())
                }
                _ => everything = true,
            }
        }
        let condition_written = written.iter().any(|root| CR_BITS.contains(root));
        if everything || (condition_written && compared.is_none()) {
            self.fields = Default::default();
        } else {
            for field in &mut self.fields {
                if field
                    .as_ref()
                    .is_some_and(|c| c.reads.iter().any(|root| written.contains(root)))
                {
                    *field = None;
                }
            }
        }
        if let Some((field, compared)) = compared {
            self.fields[usize::from(field & 7)] = Some(compared);
        }
    }

    fn lift_one(
        &mut self,
        record: &InstructionRecord,
        instruction: &Insn,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let word = instruction.word;
        let pc = record.address;
        let next = self
            .variant
            .wrap(pc.wrapping_add(u64::from(instruction.len)));
        let bits = self.bits;
        let r = regs(instruction);
        let m = instruction.mnemonic;
        if instruction.len == 8 {
            return self.prefixed(instruction, pc);
        }
        match word >> 26 {
            2 | 3 if rt(word) == 31 => {
                // Unconditional trap immediate (`twi 31, ...` / `tdi 31, ...`).
                return exact(vec![Effect::Aarch64Trap {
                    trap: crate::ir::Aarch64TrapKind::Breakpoint,
                    immediate: (word & 0xffff) as u16,
                }]);
            }
            2 | 3 => {
                // Conditional trap immediate (`twi`/`tdi`): on the non-trapping
                // fallthrough path, architectural state is unchanged.
                return exact(vec![Effect::Nop]);
            }
            4 => return self.vmx(word, instruction),
            7 => {
                // mulli
                let value = self.bin(
                    BinaryOp::Multiply,
                    self.read(ra(word)),
                    self.c(i64::from(word as u16 as i16) as u64),
                );
                return exact(vec![self.write(rt(word), value)]);
            }
            8 => return self.subfic(word),
            10 | 11 => return self.compare_immediate(word, compared),
            12 | 13 => return self.addic(word, word >> 26 == 13, compared),
            // ELFv2 global entry: `addis r2,r12,hi` as the function's first
            // instruction. The ABI has the caller put the global entry
            // address in r12, so the TOC pointer is a constant.
            15 if pc == self.entry && self.bits == 64 && ra(word) == 12 && rt(word) == 2 => {
                let simm = i64::from(word as u16 as i16);
                return exact(vec![
                    self.write(2, self.c(pc.wrapping_add_signed(simm << 16))),
                ]);
            }
            14 | 15 => {
                let simm = i64::from(word as u16 as i16);
                let value = if word >> 26 == 15 { simm << 16 } else { simm };
                let value = if ra(word) == 0 {
                    self.c(value as u64)
                } else {
                    self.bin(BinaryOp::Add, self.read(ra(word)), self.c(value as u64))
                };
                return exact(vec![self.write(rt(word), value)]);
            }
            16 => return self.branch_conditional(word, pc, next, record),
            17 if self.variant == Variant::CellPpu => return self.cell_lv2_syscall(),
            18 => {
                let target = instruction.target?;
                return self.transfer(
                    word & 1 != 0,
                    ControlTarget::Direct { address: target },
                    next,
                    record,
                );
            }
            19 if matches!(instruction.mnemonic, "bclr" | "bclrl" | "bcctr" | "bcctrl")
                && !crate::power::decode::bo_always(rt(word)) =>
            {
                return self.branch_conditional(word, pc, next, record);
            }
            19 => return self.op19(word, instruction, next, compared),
            20 | 21 | 23 => return self.rotate_word(word, compared),
            24..=29 => {
                if word == 0x6000_0000 {
                    return exact(vec![Effect::Nop]);
                }
                let ui = u64::from(word as u16);
                let (op, value) = match word >> 26 {
                    24 => (BinaryOp::Or, ui),
                    25 => (BinaryOp::Or, ui << 16),
                    26 => (BinaryOp::Xor, ui),
                    27 => (BinaryOp::Xor, ui << 16),
                    28 => (BinaryOp::And, ui),
                    _ => (BinaryOp::And, ui << 16),
                };
                let result = self.bin(op, self.read(rt(word)), self.c(value));
                let mut effects = vec![self.write(ra(word), result.clone())];
                if word >> 26 >= 28 {
                    effects.extend(self.record_cr0(result.clone(), bits));
                    *compared = Some((0, self.zero_compare(ra(word))));
                }
                return exact(effects);
            }
            30 => return self.rotate_double(word, compared),
            31 => return self.op31(word, instruction, compared),
            32..=45 | 58 | 62 => return self.memory_d(word, instruction),
            46 | 47 => return self.multiple(word),
            48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 => return self.float_memory(word, instruction),
            59 => return self.float_op(word, instruction, true),
            63 => return self.float_op(word, instruction, false),
            _ => {}
        }
        let _ = (r, m);
        None
    }

    fn zero_compare(&self, register: u8) -> Compared {
        Compared {
            signed: true,
            left: self.read(register),
            right: self.c(0),
            reads: vec![self.gpr_root(register)],
        }
    }

    fn subfic(&self, word: u32) -> Lifted {
        // RT = ~RA + SI + 1 = SI - RA; CA = carry of that addition.
        let si = self.c(i64::from(word as u16 as i16) as u64);
        let a = self.read(ra(word));
        let result = self.bin(BinaryOp::Subtract, si.clone(), a.clone());
        // Carry of ~a + si + 1 is set when a <=u si (no borrow).
        let ca = select(MipsPredicate::Ltu, si, a, constant(0, 1), constant(1, 1), 1);
        exact(vec![
            self.write(rt(word), result),
            write_loc(reg(CA, 0, 1), ca),
        ])
    }

    fn addic(&self, word: u32, record: bool, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let si = self.c(i64::from(word as u16 as i16) as u64);
        let a = self.read(ra(word));
        let result = self.bin(BinaryOp::Add, a.clone(), si);
        // Unsigned overflow of the sum: result <u a.
        let ca = select(
            MipsPredicate::Ltu,
            result.clone(),
            a,
            constant(1, 1),
            constant(0, 1),
            1,
        );
        let mut effects = vec![
            self.write(rt(word), result.clone()),
            write_loc(reg(CA, 0, 1), ca),
        ];
        if record {
            effects.extend(self.record_cr0(result, self.bits));
            *compared = Some((0, self.zero_compare(rt(word))));
        }
        exact(effects)
    }

    fn compare_operands(&self, wide: bool, register: u8) -> Value {
        if wide || self.bits == 32 {
            self.read(register)
        } else {
            self.read32(register)
        }
    }

    fn compare_immediate(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let signed = word >> 26 == 11;
        let wide = word & (1 << 21) != 0;
        if wide && self.bits == 32 {
            return None; // 64-bit compares are not 32-bit code.
        }
        let cmp_bits: u16 = if wide || self.bits == 32 {
            self.bits
        } else {
            32
        };
        let left = self.compare_operands(wide, ra(word));
        let value = if signed {
            i64::from(word as u16 as i16) as u64
        } else {
            u64::from(word as u16)
        };
        let right = constant(value, cmp_bits);
        let field = ((word >> 23) & 7) as u8;
        *compared = Some((
            field,
            Compared {
                signed,
                left: left.clone(),
                right: right.clone(),
                reads: vec![self.gpr_root(ra(word))],
            },
        ));
        exact(self.compare_bits(field, signed, left, right))
    }

    fn compare_register(
        &self,
        word: u32,
        signed: bool,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let wide = word & (1 << 21) != 0;
        if wide && self.bits == 32 {
            return None;
        }
        let left = self.compare_operands(wide, ra(word));
        let right = self.compare_operands(wide, rb(word));
        let field = ((word >> 23) & 7) as u8;
        *compared = Some((
            field,
            Compared {
                signed,
                left: left.clone(),
                right: right.clone(),
                reads: vec![self.gpr_root(ra(word)), self.gpr_root(rb(word))],
            },
        ));
        exact(self.compare_bits(field, signed, left, right))
    }

    /// `bl`, `b`: a call with the link (under the image's convention) or a
    /// branch.
    fn transfer(
        &self,
        link: bool,
        target: ControlTarget,
        next: u64,
        record: &InstructionRecord,
    ) -> Lifted {
        if !link {
            return exact(vec![Effect::Branch {
                target,
                condition: None,
            }]);
        }
        // `bl .+4` (or `bcl 20,31,.+4`) reads the PC into LR. The graph has a
        // `bl .+4` for a call where the image declares a function there.
        if record.flow != "call"
            && matches!(target, ControlTarget::Direct { address } if address == next)
        {
            return exact(vec![
                write_loc(reg(self.names.lr, 0, self.names.bits), self.c(next)),
                Effect::Branch {
                    target,
                    condition: None,
                },
            ]);
        }
        partial(vec![Effect::AbiCall {
            target,
            convention: convention(self.variant),
            link_address: Some(next),
            go_evidence: None,
        }])
    }

    fn branch_conditional(
        &self,
        word: u32,
        pc: u64,
        next: u64,
        record: &InstructionRecord,
    ) -> Lifted {
        let bo = rt(word);
        let bi = ra(word);
        let link = word & 1 != 0;
        let target = if word >> 26 == 19 {
            // A conditional `bclr`: the analysis gave its taken path the
            // address of a `blr`, whose execution is the same return. A
            // conditional `bcctr` likewise has that of a `bctr`, where the
            // graph knows one; its BH field is a hint.
            let returns = (word >> 1) & 0x3ff == 16;
            if link || returns && (word >> 11) & 3 != 0 || crate::power::decode::bo_always(bo) {
                return None;
            }
            record
                .successors
                .iter()
                .copied()
                .find(|&successor| successor != next)?
        } else {
            crate::power::decode::decode(word, None, pc, self.variant.wide())?.target?
        };
        if crate::power::decode::bo_always(bo) {
            return self.transfer(
                link,
                ControlTarget::Direct { address: target },
                next,
                record,
            );
        }
        if link {
            return None; // A conditional call is not modelled.
        }
        let ctr_test = bo & 4 == 0;
        let cr_test = bo & 16 == 0;
        let mut effects = Vec::new();
        let condition = match (ctr_test, cr_test) {
            (true, false) => {
                let ctr = read_loc(reg(self.names.ctr, 0, self.names.bits));
                let decremented = self.bin(BinaryOp::Subtract, ctr, self.c(1));
                effects.push(write_loc(
                    reg(self.names.ctr, 0, self.names.bits),
                    decremented.clone(),
                ));
                // BO bit 1 (value 2): branch when the new CTR is zero.
                let predicate = if bo & 2 != 0 {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                (predicate, decremented, self.c(0))
            }
            (false, true) => self.cr_condition(bi, bo & 8 != 0),
            _ => return None, // Combined CTR and CR conditions are not modelled.
        };
        effects.push(Effect::RiscvBranch {
            target,
            predicate: condition.0,
            left: condition.1,
            right: Box::new(condition.2),
        });
        exact(effects)
    }

    /// The branch condition "CR bit `bi` equals `sense`", on the operands of
    /// the compare that set it when this block shows that compare.
    fn cr_condition(&self, bi: u8, sense: bool) -> (MipsPredicate, Value, Value) {
        let field = bi / 4;
        let bit = bi % 4;
        if bit < 3
            && let Some(compared) = &self.fields[usize::from(field)]
        {
            let (left, right) = (compared.left.clone(), compared.right.clone());
            use MipsPredicate::*;
            return match (bit, sense, compared.signed) {
                (0, true, true) => (Lt, left, right),
                (0, false, true) => (Ge, left, right),
                (1, true, true) => (Gt, left, right),
                (1, false, true) => (Le, left, right),
                (0, true, false) => (Ltu, left, right),
                (0, false, false) => (Geu, left, right),
                // a >u b is b <u a; a <=u b is b >=u a.
                (1, true, false) => (Ltu, right, left),
                (1, false, false) => (Geu, right, left),
                (_, true, _) => (Eq, left, right),
                (_, false, _) => (Ne, left, right),
            };
        }
        let value = read_loc(Self::cr_bit(bi));
        let predicate = if sense {
            MipsPredicate::Ne
        } else {
            MipsPredicate::Eq
        };
        (predicate, extend(value, 32, false), constant(0, 32))
    }

    fn op19(
        &self,
        word: u32,
        instruction: &Insn,
        next: u64,
        compared: &mut Option<(u8, Compared)>,
    ) -> Lifted {
        let _ = compared;
        let lr = || reg(self.names.lr, 0, self.names.bits);
        let ctr = || reg(self.names.ctr, 0, self.names.bits);
        let aligned = |location: Location| self.bin(BinaryOp::And, read_loc(location), self.c(!3));
        match instruction.mnemonic {
            "blr" => exact(vec![Effect::RegisterReturn {
                target: aligned(lr()),
            }]),
            "bctr" => exact(vec![Effect::Branch {
                target: ControlTarget::Indirect {
                    value: aligned(ctr()),
                },
                condition: None,
            }]),
            "bctrl" | "blrl" => {
                let source = if instruction.mnemonic == "bctrl" {
                    ctr()
                } else {
                    lr()
                };
                partial(vec![Effect::AbiCall {
                    target: ControlTarget::Indirect {
                        value: aligned(source),
                    },
                    convention: convention(self.variant),
                    link_address: Some(next),
                    go_evidence: None,
                }])
            }
            "bcctrl" if crate::power::decode::bo_always(rt(word)) => {
                partial(vec![Effect::AbiCall {
                    target: ControlTarget::Indirect {
                        value: aligned(ctr()),
                    },
                    convention: convention(self.variant),
                    link_address: Some(next),
                    go_evidence: None,
                }])
            }
            "bclrl" if crate::power::decode::bo_always(rt(word)) => {
                partial(vec![Effect::AbiCall {
                    target: ControlTarget::Indirect {
                        value: aligned(lr()),
                    },
                    convention: convention(self.variant),
                    link_address: Some(next),
                    go_evidence: None,
                }])
            }
            "bcctr" if crate::power::decode::bo_always(rt(word)) => exact(vec![Effect::Branch {
                target: ControlTarget::Indirect {
                    value: aligned(ctr()),
                },
                condition: None,
            }]),
            "bclr" if crate::power::decode::bo_always(rt(word)) => {
                exact(vec![Effect::RegisterReturn {
                    target: aligned(lr()),
                }])
            }
            "isync" => exact(vec![Effect::Nop]),
            "mcrf" => {
                let to = 4 * ((word >> 23) & 7) as u8;
                let from = 4 * ((word >> 18) & 7) as u8;
                exact(
                    (0..4)
                        .map(|bit| {
                            write_loc(Self::cr_bit(to + bit), read_loc(Self::cr_bit(from + bit)))
                        })
                        .collect(),
                )
            }
            "crnor" | "crandc" | "crxor" | "crnand" | "crand" | "creqv" | "crorc" | "cror"
            | "crset" | "crclr" | "crmove" | "crnot" => {
                // Self-move `cror bt, bt, bt` (e.g. SN Systems Cell PPU CallProf
                // `0x4e108382` = `cror 16, 16, 16`) is a pure architectural NOP.
                if (word >> 1) & 0x3ff == 449 && rt(word) == ra(word) && ra(word) == rb(word) {
                    return exact(vec![Effect::Nop]);
                }
                let a = read_loc(Self::cr_bit(ra(word)));
                let b = read_loc(Self::cr_bit(rb(word)));
                let not = |v| binary(BinaryOp::Xor, v, constant(1, 1), 1);
                let and = |x, y| binary(BinaryOp::And, x, y, 1);
                let or = |x, y| binary(BinaryOp::Or, x, y, 1);
                let xor = |x, y| binary(BinaryOp::Xor, x, y, 1);
                let value = match (word >> 1) & 0x3ff {
                    33 => not(or(a, b)),
                    129 => and(a, not(b)),
                    193 => xor(a, b),
                    225 => not(and(a, b)),
                    257 => and(a, b),
                    289 => not(xor(a, b)),
                    417 => or(a, not(b)),
                    449 => or(a, b),
                    _ => return None,
                };
                exact(vec![write_loc(Self::cr_bit(rt(word)), value)])
            }
            _ => None,
        }
    }

    /// The rotated low word, duplicated into both halves on 64-bit code
    /// (ROTL32), masked by `mask`.
    fn rotated_word(&self, source: u8, amount: Value, mb: u32, me: u32) -> Value {
        let rotated = binary(BinaryOp::RotateLeft, self.read32(source), amount, 32);
        let low_mask = mask(mb, me, 32);
        if self.bits == 32 || mb <= me {
            let value = binary(BinaryOp::And, rotated, constant(low_mask, 32), 32);
            return self.widen(value, false);
        }
        // A wrapping mask on 64-bit code keeps bits of the copy in the
        // upper word: MASK(mb+32, me+32) of rotl32 || rotl32.
        let full = mask(mb + 32, me + 32, 64);
        let wide = extend(rotated, 64, false);
        let doubled = binary(
            BinaryOp::Or,
            binary(BinaryOp::ShiftLeft, wide.clone(), constant(32, 64), 64),
            wide,
            64,
        );
        binary(BinaryOp::And, doubled, constant(full, 64), 64)
    }

    fn rotate_word(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let rs = rt(word);
        let dest = ra(word);
        let sh = u32::from(rb(word));
        let mb = (word >> 6) & 31;
        let me = (word >> 1) & 31;
        let value = match word >> 26 {
            21 => {
                // Readable forms of the common aliases.
                if mb == 0 && me == 31 - sh {
                    self.widen(
                        binary(
                            BinaryOp::ShiftLeft,
                            self.read32(rs),
                            constant(sh.into(), 32),
                            32,
                        ),
                        false,
                    )
                } else if sh != 0 && mb == 32 - sh && me == 31 {
                    self.widen(
                        binary(
                            BinaryOp::ShiftRight,
                            self.read32(rs),
                            constant(mb.into(), 32),
                            32,
                        ),
                        false,
                    )
                } else if sh == 0 && mb <= me {
                    self.widen(
                        binary(
                            BinaryOp::And,
                            self.read32(rs),
                            constant(mask(mb, me, 32), 32),
                            32,
                        ),
                        false,
                    )
                } else if sh != 0 && mb <= me && 32 - sh <= mb {
                    // Non-wrapping right-shift + mask (e.g. `(x >> 5) & 1`).
                    let shifted = binary(
                        BinaryOp::ShiftRight,
                        self.read32(rs),
                        constant((32 - sh).into(), 32),
                        32,
                    );
                    self.widen(
                        binary(BinaryOp::And, shifted, constant(mask(mb, me, 32), 32), 32),
                        false,
                    )
                } else if sh != 0 && mb <= me && me <= 31 - sh {
                    // Non-wrapping left-shift + mask (e.g. `(x << 2) & 0x3fc`).
                    let shifted = binary(
                        BinaryOp::ShiftLeft,
                        self.read32(rs),
                        constant(sh.into(), 32),
                        32,
                    );
                    self.widen(
                        binary(BinaryOp::And, shifted, constant(mask(mb, me, 32), 32), 32),
                        false,
                    )
                } else {
                    self.rotated_word(rs, constant(sh.into(), 32), mb, me)
                }
            }
            23 => {
                let amount = binary(BinaryOp::And, self.read32(rb(word)), constant(31, 32), 32);
                self.rotated_word(rs, amount, mb, me)
            }
            _ => {
                // rlwimi: insert under the mask.
                let m = if self.bits == 32 || mb <= me {
                    mask(mb, me, 32)
                } else {
                    mask(mb + 32, me + 32, 64)
                };
                let rotated = self.rotated_word(rs, constant(sh.into(), 32), mb, me);
                let kept = self.bin(BinaryOp::And, self.read(dest), self.c(!m));
                self.bin(BinaryOp::Or, rotated, kept)
            }
        };
        let mut effects = vec![self.write(dest, value.clone())];
        if word & 1 != 0 {
            effects.extend(self.record_cr0(value, self.bits));
            *compared = Some((0, self.zero_compare(dest)));
        }
        exact(effects)
    }

    fn rotate_double(&self, word: u32, compared: &mut Option<(u8, Compared)>) -> Lifted {
        if self.bits == 32 {
            return None;
        }
        let rs = rt(word);
        let dest = ra(word);
        let sh = u32::from(rb(word)) | (((word >> 1) & 1) << 5);
        let mbe = ((word >> 6) & 31) | (((word >> 5) & 1) << 5);
        let source = self.read(rs);
        let rotl = |amount: Value| binary(BinaryOp::RotateLeft, source.clone(), amount, 64);
        let and = |value: Value, m: u64| binary(BinaryOp::And, value, constant(m, 64), 64);
        let value = match (word >> 2) & 7 {
            // rldicl: rotate, keep bits mb..63.
            0 => {
                let m = mask(mbe, 63, 64);
                if sh == 0 {
                    and(source.clone(), m)
                } else if sh + mbe == 64 {
                    // srdi
                    binary(
                        BinaryOp::ShiftRight,
                        source.clone(),
                        constant(mbe.into(), 64),
                        64,
                    )
                } else if sh != 0 && 64 - sh <= mbe {
                    let shifted = binary(
                        BinaryOp::ShiftRight,
                        source.clone(),
                        constant((64 - sh).into(), 64),
                        64,
                    );
                    and(shifted, m)
                } else if mbe == 0 {
                    rotl(constant(sh.into(), 64))
                } else {
                    and(rotl(constant(sh.into(), 64)), m)
                }
            }
            // rldicr: rotate, keep bits 0..me.
            1 => {
                let m = mask(0, mbe, 64);
                if mbe + sh == 63 {
                    binary(
                        BinaryOp::ShiftLeft,
                        source.clone(),
                        constant(sh.into(), 64),
                        64,
                    )
                } else if sh != 0 && mbe <= 63 - sh {
                    let shifted = binary(
                        BinaryOp::ShiftLeft,
                        source.clone(),
                        constant(sh.into(), 64),
                        64,
                    );
                    and(shifted, m)
                } else {
                    and(rotl(constant(sh.into(), 64)), m)
                }
            }
            // rldic: rotate, keep bits mb..63-sh.
            2 => {
                let m = mask(mbe, 63 - sh, 64);
                if sh != 0 && mbe <= 63 - sh {
                    let shifted = binary(
                        BinaryOp::ShiftLeft,
                        source.clone(),
                        constant(sh.into(), 64),
                        64,
                    );
                    and(shifted, m)
                } else {
                    and(rotl(constant(sh.into(), 64)), m)
                }
            }
            // rldimi: insert under MASK(mb, 63-sh).
            3 => {
                let m = mask(mbe, 63 - sh, 64);
                let inserted = and(rotl(constant(sh.into(), 64)), m);
                binary(BinaryOp::Or, inserted, and(self.read(dest), !m), 64)
            }
            4 => {
                let amount = binary(BinaryOp::And, self.read(rb(word)), constant(63, 64), 64);
                let m = if (word >> 1) & 1 == 0 {
                    mask(mbe, 63, 64)
                } else {
                    mask(0, mbe, 64)
                };
                and(rotl(amount), m)
            }
            _ => return None,
        };
        let mut effects = vec![self.write(dest, value.clone())];
        if word & 1 != 0 {
            effects.extend(self.record_cr0(value, 64));
            *compared = Some((0, self.zero_compare(dest)));
        }
        exact(effects)
    }

    fn memory_d(&self, word: u32, instruction: &Insn) -> Lifted {
        // PS3 Cell PPU ABI TOC save/restore boilerplate (`std r2, 0x28(r1)` /
        // `ld r2, 0x28(r1)`) around indirect calls and PRX stubs.
        if self.variant == Variant::CellPpu && matches!(word, 0xf841_0028 | 0xe841_0028) {
            return exact(vec![Effect::Nop]);
        }
        let (displacement, base) = mem(instruction)?;
        let target = rt(word);
        let address = self.address(base, displacement);
        let update = matches!(
            instruction.mnemonic,
            "lwzu" | "lbzu" | "stwu" | "stbu" | "lhzu" | "lhau" | "sthu" | "ldu" | "stdu"
        );
        let mut effects = Vec::new();
        let load = |bits: u16, signed: bool| {
            let value = self.load(address.clone(), bits, false);
            if bits == self.bits {
                value
            } else {
                extend(value, self.bits, signed)
            }
        };
        let source = |bits: u8| read_loc(reg(self.gpr_root(target), 0, bits));
        match instruction.mnemonic {
            "lwz" | "lwzu" => effects.push(self.write(target, load(32, false))),
            "lbz" | "lbzu" => effects.push(self.write(target, load(8, false))),
            "lhz" | "lhzu" => effects.push(self.write(target, load(16, false))),
            "lha" | "lhau" => effects.push(self.write(target, load(16, true))),
            "lwa" if self.bits == 64 => effects.push(self.write(target, load(32, true))),
            "ld" | "ldu" if self.bits == 64 => effects.push(self.write(target, load(64, false))),
            "stw" | "stwu" => effects.push(self.store(address.clone(), 32, source(32), false)),
            "stb" | "stbu" => effects.push(self.store(address.clone(), 8, source(8), false)),
            "sth" | "sthu" => effects.push(self.store(address.clone(), 16, source(16), false)),
            "std" | "stdu" if self.bits == 64 => {
                // On PS3 Cell PPU, `stdu r1, -frame(r1)` allocates the stack
                // frame and writes the ABI backchain pointer to `[new_sp]`.
                // Emit only the SP update so every frame prologue isn't
                // polluted with `*(uint64_t*)(ppc_r1 - frame) = ppc_r1;`.
                if !(instruction.mnemonic == "stdu"
                    && self.variant == Variant::CellPpu
                    && target == 1
                    && base == 1
                    && displacement < 0)
                {
                    effects.push(self.store(address.clone(), 64, source(64), false));
                }
            }
            _ => return None,
        }
        if update {
            effects.push(self.write(
                base,
                self.bin(BinaryOp::Add, self.read(base), self.c(displacement as u64)),
            ));
        }
        exact(effects)
    }

    /// lmw / stmw: registers RT..31 at consecutive words.
    fn multiple(&self, word: u32) -> Lifted {
        let first = rt(word);
        let base = ra(word);
        let displacement = i64::from(word as u16 as i16);
        let mut effects = Vec::new();
        for (index, register) in (first..32).enumerate() {
            let address = self.address(base, displacement + 4 * index as i64);
            if word >> 26 == 46 {
                effects
                    .push(self.write(register, self.widen(self.load(address, 32, false), false)));
            } else {
                effects.push(self.store(address, 32, self.read32(register), false));
            }
        }
        exact(effects)
    }

    // PS3 CellOS LV2 syscall table (names and known argument counts).
    /// Opcode 17 on PS3 Cell LV2: `sc` system call (`r11` = syscall number,
    /// `r3..r10` = arguments, `r3` = return value; preserves callee-saved regs).
    fn cell_lv2_syscall(&self) -> Lifted {
        if let Some(num) = self.last_r11_imm
            && let Some((name, arity)) = Self::cell_lv2_syscall_info(num)
        {
            let mut operands = Vec::with_capacity(usize::from(arity.unwrap_or(0)));
            if let Some(n) = arity {
                for reg_idx in 0..n.min(8) {
                    operands.push(self.read(3 + reg_idx));
                }
            }
            return exact(vec![Effect::PowerVector {
                op: name.to_owned(),
                operands,
                destination: Some(slice(self.gpr_root(3), 0, self.names.bits)),
                writes_memory: true,
                cr6: false,
            }]);
        }
        exact(vec![Effect::PowerVector {
            op: "lv2_syscall".to_owned(),
            operands: vec![self.read(11)],
            destination: Some(slice(self.gpr_root(3), 0, self.names.bits)),
            writes_memory: true,
            cr6: false,
        }])
    }

    /// PS3 CellOS LV2 syscall name and known argument count (when fixed).
    fn cell_lv2_syscall_info(num: u32) -> Option<(&'static str, Option<u8>)> {
        Some(match num {
            // Process
            1 => ("sys_process_getpid", Some(0)),
            2 => ("sys_process_wait_for_child", Some(3)),
            3 => ("sys_process_exit3", Some(1)),
            4 => ("sys_process_get_status", Some(1)),
            5 => ("sys_process_detach_child", Some(1)),
            12 => ("sys_process_get_number_of_object", Some(2)),
            13 => ("sys_process_get_id", Some(4)),
            14 => ("sys_process_is_spu_lock_line_reservation_address", Some(2)),
            18 => ("sys_process_getppid", Some(0)),
            19 => ("sys_process_kill", Some(1)),
            22 => ("sys_process_exit", Some(1)),
            23 => ("sys_process_wait_for_child2", Some(6)),
            25 => ("sys_process_get_sdk_version", Some(2)),
            26 => ("sys_process_exit2", Some(1)),
            30 => ("sys_process_get_paramsfo", Some(1)),
            31 => ("sys_process_get_ppu_guid", Some(0)),
            // PPU threads
            41 => ("sys_ppu_thread_exit", Some(1)),
            43 => ("sys_ppu_thread_yield", Some(0)),
            44 => ("sys_ppu_thread_join", Some(2)),
            45 => ("sys_ppu_thread_detach", Some(1)),
            46 => ("sys_ppu_thread_get_join_state", Some(1)),
            47 => ("sys_ppu_thread_set_priority", Some(2)),
            48 => ("sys_ppu_thread_get_priority", Some(2)),
            49 => ("sys_ppu_thread_get_stack_information", Some(1)),
            52 => ("sys_ppu_thread_create", Some(7)),
            53 => ("sys_ppu_thread_start", Some(1)),
            56 => ("sys_ppu_thread_rename", Some(2)),
            57 => ("sys_ppu_thread_recover_page_fault", Some(1)),
            58 => ("sys_ppu_thread_get_page_fault_context", Some(2)),
            // Trace, timers, interrupts, event flags
            70 => ("sys_timer_create", Some(1)),
            71 => ("sys_timer_destroy", Some(1)),
            72 => ("sys_timer_get_information", Some(2)),
            73 => ("sys_timer_start", Some(3)),
            74 => ("sys_timer_stop", Some(1)),
            75 => ("sys_timer_connect_event_queue", Some(5)),
            76 => ("sys_timer_disconnect_event_queue", Some(1)),
            80 => ("sys_interrupt_tag_create", Some(3)),
            81 => ("sys_interrupt_tag_destroy", Some(1)),
            82 => ("sys_event_flag_create", Some(3)),
            83 => ("sys_event_flag_destroy", Some(1)),
            84 => ("sys_interrupt_thread_establish", Some(5)),
            85 => ("sys_event_flag_wait", Some(5)),
            86 => ("sys_event_flag_trywait", Some(4)),
            87 => ("sys_event_flag_set", Some(2)),
            88 => ("sys_interrupt_thread_eoi", Some(0)),
            89 => ("sys_interrupt_thread_disestablish", Some(2)),
            // Semaphores, mutexes, conditions, rwlocks
            90 => ("sys_semaphore_create", Some(4)),
            91 => ("sys_semaphore_destroy", Some(1)),
            92 => ("sys_semaphore_wait", Some(2)),
            93 => ("sys_semaphore_trywait", Some(1)),
            94 => ("sys_semaphore_post", Some(2)),
            100 => ("sys_mutex_create", Some(2)),
            101 => ("sys_mutex_destroy", Some(1)),
            102 => ("sys_mutex_lock", Some(2)),
            103 => ("sys_mutex_trylock", Some(1)),
            104 => ("sys_mutex_unlock", Some(1)),
            105 => ("sys_cond_create", Some(3)),
            106 => ("sys_cond_destroy", Some(1)),
            107 => ("sys_cond_wait", Some(2)),
            108 => ("sys_cond_signal", Some(1)),
            109 => ("sys_cond_signal_all", Some(1)),
            110 => ("sys_cond_signal_to", Some(2)),
            114 => ("sys_semaphore_get_value", Some(2)),
            118 => ("sys_event_flag_clear", Some(2)),
            120 => ("sys_rwlock_create", Some(2)),
            121 => ("sys_rwlock_destroy", Some(1)),
            122 => ("sys_rwlock_rlock", Some(2)),
            123 => ("sys_rwlock_tryrlock", Some(1)),
            124 => ("sys_rwlock_runlock", Some(1)),
            125 => ("sys_rwlock_wlock", Some(2)),
            127 => ("sys_rwlock_wunlock", Some(1)),
            // Event queues, ports, time
            128 => ("sys_event_queue_create", Some(4)),
            129 => ("sys_event_queue_destroy", Some(2)),
            130 => ("sys_event_queue_receive", Some(3)),
            131 => ("sys_event_queue_tryreceive", Some(4)),
            132 => ("sys_event_flag_cancel", Some(2)),
            133 => ("sys_event_queue_drain", Some(1)),
            134 => ("sys_event_port_create", Some(3)),
            135 => ("sys_event_port_destroy", Some(1)),
            136 => ("sys_event_port_connect_local", Some(2)),
            137 => ("sys_event_port_disconnect", Some(1)),
            138 => ("sys_event_port_send", Some(4)),
            139 => ("sys_event_flag_get", Some(2)),
            140 => ("sys_event_port_connect_ipc", Some(2)),
            141 => ("sys_timer_usleep", Some(1)),
            142 => ("sys_timer_sleep", Some(1)),
            145 => ("sys_time_get_current_time", Some(2)),
            146 => ("sys_time_set_current_time", Some(2)),
            147 => ("sys_time_get_timebase_frequency", Some(0)),
            148 => ("sys_rwlock_trywlock", Some(1)),
            // SPU
            150 => ("sys_spu_create_interrupt_tag", Some(4)),
            151 => ("sys_spu_set_int_mask", Some(3)),
            152 => ("sys_spu_get_int_mask", Some(3)),
            153 => ("sys_spu_set_int_stat", Some(3)),
            154 => ("sys_spu_get_int_stat", Some(3)),
            156 => ("sys_spu_image_open", Some(2)),
            160 => ("sys_spu_create", Some(2)),
            161 => ("sys_spu_destroy", Some(1)),
            163 => ("sys_spu_read_puint_mb", Some(2)),
            165 => ("sys_spu_thread_get_exit_status", Some(2)),
            166 => ("sys_spu_thread_set_argument", Some(2)),
            169 => ("sys_spu_initialize", Some(2)),
            170 => ("sys_spu_thread_group_create", Some(4)),
            171 => ("sys_spu_thread_group_destroy", Some(1)),
            172 => ("sys_spu_thread_initialize", Some(6)),
            173 => ("sys_spu_thread_group_start", Some(1)),
            174 => ("sys_spu_thread_group_suspend", Some(1)),
            175 => ("sys_spu_thread_group_resume", Some(1)),
            176 => ("sys_spu_thread_group_yield", Some(1)),
            177 => ("sys_spu_thread_group_terminate", Some(2)),
            178 => ("sys_spu_thread_group_join", Some(3)),
            179 => ("sys_spu_thread_group_set_priority", Some(2)),
            180 => ("sys_spu_thread_group_get_priority", Some(2)),
            181 => ("sys_spu_thread_write_ls", Some(4)),
            182 => ("sys_spu_thread_read_ls", Some(4)),
            184 => ("sys_spu_thread_write_snr", Some(3)),
            185 => ("sys_spu_thread_group_connect_event", Some(3)),
            186 => ("sys_spu_thread_group_disconnect_event", Some(2)),
            187 => ("sys_spu_thread_set_spu_cfg", Some(2)),
            188 => ("sys_spu_thread_get_spu_cfg", Some(2)),
            190 => ("sys_spu_thread_write_spu_mb", Some(2)),
            191 => ("sys_spu_thread_connect_event", Some(4)),
            192 => ("sys_spu_thread_disconnect_event", Some(3)),
            193 => ("sys_spu_thread_bind_queue", Some(3)),
            194 => ("sys_spu_thread_unbind_queue", Some(2)),
            196 => ("sys_spu_set_spu_cfg", Some(2)),
            197 => ("sys_spu_get_spu_cfg", Some(2)),
            198 => ("sys_spu_thread_recover_page_fault", Some(1)),
            199 => ("sys_spu_recover_page_fault", Some(1)),
            251 => ("sys_spu_thread_group_connect_event_all_threads", Some(4)),
            252 => ("sys_spu_thread_group_disconnect_event_all_threads", Some(2)),
            260 => ("sys_spu_image_open_by_fd", Some(3)),
            // Memory & VM
            300 => ("sys_vm_memory_map", Some(6)),
            301 => ("sys_vm_unmap", Some(1)),
            302 => ("sys_vm_append_memory", Some(2)),
            303 => ("sys_vm_return_memory", Some(2)),
            304 => ("sys_vm_lock", Some(2)),
            305 => ("sys_vm_unlock", Some(2)),
            306 => ("sys_vm_touch", Some(2)),
            307 => ("sys_vm_flush", Some(2)),
            308 => ("sys_vm_invalidate", Some(2)),
            309 => ("sys_vm_store", Some(2)),
            310 => ("sys_vm_sync", Some(2)),
            311 => ("sys_vm_test", Some(3)),
            312 => ("sys_vm_get_statistics", Some(2)),
            324 => ("sys_memory_container_create", Some(2)),
            325 => ("sys_memory_container_destroy", Some(1)),
            330 => ("sys_mmapper_allocate_address", Some(4)),
            331 => ("sys_mmapper_free_address", Some(1)),
            337 => ("sys_mmapper_search_and_map", Some(4)),
            343 => ("sys_memory_container_get_size", Some(2)),
            348 => ("sys_memory_allocate", Some(3)),
            349 => ("sys_memory_free", Some(1)),
            350 => ("sys_memory_allocate_from_container", Some(4)),
            351 => ("sys_memory_get_page_attribute", Some(2)),
            352 => ("sys_memory_get_user_memory_size", Some(1)),
            // TTY
            402 => ("sys_tty_read", Some(4)),
            403 => ("sys_tty_write", Some(4)),
            // PRX
            461 => ("sys_prx_get_module_id_by_address", Some(1)),
            482 => ("sys_prx_stop_module", Some(3)),
            // Filesystem
            801 => ("sys_fs_open", Some(6)),
            802 => ("sys_fs_read", Some(4)),
            803 => ("sys_fs_write", Some(4)),
            804 => ("sys_fs_close", Some(1)),
            805 => ("sys_fs_opendir", Some(2)),
            806 => ("sys_fs_readdir", Some(3)),
            807 => ("sys_fs_closedir", Some(1)),
            808 => ("sys_fs_stat", Some(2)),
            809 => ("sys_fs_fstat", Some(2)),
            810 => ("sys_fs_link", Some(2)),
            811 => ("sys_fs_mkdir", Some(2)),
            812 => ("sys_fs_rename", Some(2)),
            813 => ("sys_fs_rmdir", Some(1)),
            814 => ("sys_fs_unlink", Some(1)),
            815 => ("sys_fs_utime", Some(2)),
            818 => ("sys_fs_lseek", Some(4)),
            820 => ("sys_fs_fsync", Some(1)),
            831 => ("sys_fs_truncate", Some(2)),
            832 => ("sys_fs_ftruncate", Some(2)),
            _ => return None,
        })
    }

    /// 32-bit and 64-bit floating-point loads and stores (`lfs[u]`, `lfd[u]`,
    /// `stfs[u]`, `stfd[u]`). Single-precision loads widen IEEE-754 f32 to f64
    /// in `ppc_fN`; single-precision stores narrow/store the 32-bit float word.
    fn float_memory(&self, word: u32, instruction: &Insn) -> Lifted {
        let (displacement, base) = mem(instruction)?;
        let t = usize::from(rt(word));
        let fpr = reg(FPRS[t], 0, 64);
        let fpr_slice = slice(FPRS[t], 0, 64);
        let address = self.address(base, displacement);
        let mut effects = match instruction.mnemonic {
            "lfd" | "lfdu" => vec![write_loc(fpr, self.load(address, 64, false))],
            "stfd" | "stfdu" => vec![self.store(address, 64, read_loc(fpr), false)],
            "lfs" | "lfsu" => vec![Effect::PowerFloat {
                op: PowerFloatOp::SingleToDouble,
                single: true,
                operands: vec![self.load(address, 32, false)],
                destination: Some(fpr_slice),
                cr_field: None,
            }],
            "stfs" | "stfsu" => vec![self.store(address, 32, read_loc(reg(FPRS[t], 0, 32)), false)],
            _ => return None,
        };
        if instruction.mnemonic.ends_with('u') {
            effects.push(self.write(
                base,
                self.bin(BinaryOp::Add, self.read(base), self.c(displacement as u64)),
            ));
        }
        exact(effects)
    }

    /// Scalar PowerPC floating-point arithmetic, conversions, and comparisons
    /// (`op 59` single-precision, `op 63` double-precision).
    fn float_op(&self, word: u32, instruction: &Insn, single: bool) -> Lifted {
        let m = instruction.mnemonic;
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let c = ((word >> 6) & 31) as u8;
        let f = |r: u8| read_loc(reg(FPRS[usize::from(r)], 0, 64));
        let dst = slice(FPRS[usize::from(t)], 0, 64);
        let dst_loc = reg(FPRS[usize::from(t)], 0, 64);
        let rc = instruction.rc;

        // Exact bitwise sign/move forms on 64-bit FPRs (independent of FPSCR).
        if !rc {
            match m {
                "fmr" => return exact(vec![write_loc(dst_loc, f(b))]),
                "fneg" => {
                    return exact(vec![write_loc(
                        dst_loc,
                        binary(BinaryOp::Xor, f(b), constant(1u64 << 63, 64), 64),
                    )]);
                }
                "fabs" => {
                    return exact(vec![write_loc(
                        dst_loc,
                        binary(BinaryOp::And, f(b), constant(!(1u64 << 63), 64), 64),
                    )]);
                }
                "fnabs" => {
                    return exact(vec![write_loc(
                        dst_loc,
                        binary(BinaryOp::Or, f(b), constant(1u64 << 63, 64), 64),
                    )]);
                }
                _ => {}
            }
        }

        let cr1 = rc.then_some(1u8);
        match m {
            "fcmpu" | "fcmpo" => {
                let bf = ((word >> 23) & 7) as u8;
                let op = if m == "fcmpu" {
                    PowerFloatOp::CompareUnordered
                } else {
                    PowerFloatOp::CompareOrdered
                };
                exact(vec![Effect::PowerFloat {
                    op,
                    single: false,
                    operands: vec![f(a), f(b)],
                    destination: None,
                    cr_field: Some(bf),
                }])
            }
            "fadd" | "fadds" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Add,
                single,
                operands: vec![f(a), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fsub" | "fsubs" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Subtract,
                single,
                operands: vec![f(a), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fmul" | "fmuls" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Multiply,
                single,
                operands: vec![f(a), f(c)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fdiv" | "fdivs" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Divide,
                single,
                operands: vec![f(a), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fmadd" | "fmadds" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::MultiplyAdd,
                single,
                operands: vec![f(a), f(c), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fmsub" | "fmsubs" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::MultiplySubtract,
                single,
                operands: vec![f(a), f(c), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fnmadd" | "fnmadds" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::NegatedMultiplyAdd,
                single,
                operands: vec![f(a), f(c), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fnmsub" | "fnmsubs" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::NegatedMultiplySubtract,
                single,
                operands: vec![f(a), f(c), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fsqrt" | "fsqrts" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::SquareRoot,
                single,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fre" | "fres" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Reciprocal,
                single,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "frsqrte" | "frsqrtes" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::ReciprocalSqrt,
                single,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fsel" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::Select,
                single: false,
                operands: vec![f(a), f(c), f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "frsp" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::RoundToSingle,
                single: true,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fcfid" | "fcfids" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::FromSignedInt64,
                single,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fcfidu" | "fcfidus" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::FromUnsignedInt64,
                single,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fctid" | "fctidz" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::ToSignedInt64,
                single: false,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "fctidu" | "fctiduz" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::ToUnsignedInt64,
                single: false,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            // DECR-1400A [HW]: Cell PPU sign-extends the 32-bit signed result
            // into bits 0..31 of the 64-bit FPR (`EXTS32((int32)FRB)`); generic
            // PowerPC leaves bits 0..31 undefined (`Partial`).
            "fctiw" | "fctiwz" => {
                let status = if self.variant == Variant::CellPpu {
                    LiftStatus::Exact
                } else {
                    LiftStatus::Partial
                };
                Some((
                    status,
                    vec![Effect::PowerFloat {
                        op: PowerFloatOp::ToSignedInt32,
                        single: false,
                        operands: vec![f(b)],
                        destination: Some(dst),
                        cr_field: cr1,
                    }],
                ))
            }
            "fctiwu" | "fctiwuz" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::ToUnsignedInt32,
                single: false,
                operands: vec![f(b)],
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "mffs" | "mffsl" | "mffsce" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::MoveFromFpscr,
                single: false,
                operands: Vec::new(),
                destination: Some(dst),
                cr_field: cr1,
            }]),
            "mtfsf" | "mtfsfi" | "mtfsb0" | "mtfsb1" => exact(vec![Effect::PowerFloat {
                op: PowerFloatOp::MoveToFpscr,
                single: false,
                operands: if m == "mtfsf" { vec![f(b)] } else { Vec::new() },
                destination: None,
                cr_field: cr1,
            }]),
            _ => None,
        }
    }

    /// PowerPC / Cell PPU VMX (AltiVec) vector operations (`op 4`).
    fn vmx(&self, word: u32, instruction: &Insn) -> Lifted {
        let m = instruction.mnemonic;
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let vr = |r: u8| read_loc(reg(VRS[usize::from(r)], 0, 128));
        let dst_loc = reg(VRS[usize::from(t)], 0, 128);

        // Exact 128-bit moves, zeroing idioms, bitwise logic, and packed integer add/sub.
        // Inverted 128-bit forms (`vnot`, `vnor`, `vandc`, `vorc`, `vnand`, `veqv`)
        // fall through to `Effect::PowerVector` so all 128 bits stay exact.
        match m {
            "vmr" => return exact(vec![write_loc(dst_loc, vr(a))]),
            "vor" => {
                return exact(vec![write_loc(
                    dst_loc,
                    binary(BinaryOp::Or, vr(a), vr(b), 128),
                )]);
            }
            "vxor" if a == b => return exact(vec![write_loc(dst_loc, constant(0, 128))]),
            "vxor" => {
                return exact(vec![write_loc(
                    dst_loc,
                    binary(BinaryOp::Xor, vr(a), vr(b), 128),
                )]);
            }
            "vand" => {
                return exact(vec![write_loc(
                    dst_loc,
                    binary(BinaryOp::And, vr(a), vr(b), 128),
                )]);
            }
            "vaddubm" | "vadduhm" | "vadduwm" | "vsububm" | "vsubuhm" | "vsubuwm" => {
                let op = if m.starts_with("vadd") {
                    PackedBinaryOp::Add
                } else {
                    PackedBinaryOp::Subtract
                };
                let lane_bits = match m.as_bytes()[4] {
                    b'b' => 8,
                    b'h' => 16,
                    _ => 32,
                };
                return exact(vec![write_loc(
                    dst_loc,
                    Value::PackedBinary {
                        op,
                        lane_bits,
                        left: Box::new(vr(a)),
                        right: Box::new(vr(b)),
                        bits: 128,
                    },
                )]);
            }
            _ => {}
        }

        // General VMX / AltiVec instruction: collect all decoded source vector/GPR/imm
        // operands in order and write destination vector register (plus CR6 if `.`).
        let ops = instruction.operands();
        let (destination, src_start) = match ops.first() {
            Some(Op::V(d)) if m != "mtvscr" => (Some(slice(VRS[usize::from(*d)], 0, 128)), 1),
            _ => (None, 0),
        };
        let mut operands = Vec::with_capacity(ops.len());
        for op in &ops[src_start..] {
            match *op {
                Op::V(r) => operands.push(vr(r)),
                Op::R(r) => operands.push(self.read(r)),
                Op::Imm(v) => operands.push(constant(v as u64, 32)),
                _ => {}
            }
        }
        exact(vec![Effect::PowerVector {
            op: m.to_owned(),
            operands,
            destination,
            writes_memory: false,
            cr6: instruction.rc,
        }])
    }

    fn op31(&self, word: u32, instruction: &Insn, compared: &mut Option<(u8, Compared)>) -> Lifted {
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let rc = word & 1 != 0;
        let bits = self.bits;
        let m = instruction.mnemonic;
        let ca_loc = || reg(CA, 0, 1);
        let ca = || extend(read_loc(ca_loc()), bits, false);
        // Destination is RA for logical, shift and extension forms.
        let logical = |value: Value| -> Lifted {
            let mut effects = vec![self.write(a, value.clone())];
            if rc {
                effects.extend(self.record_cr0(value, bits));
            }
            exact(effects)
        };
        let arithmetic = |value: Value| -> Lifted {
            if instruction.oe {
                return None; // XER[OV] and XER[SO] updates are not modelled.
            }
            let mut effects = vec![self.write(t, value.clone())];
            if rc {
                effects.extend(self.record_cr0(value, bits));
            }
            exact(effects)
        };
        let set_rc = |compared: &mut Option<(u8, Compared)>, register: u8| {
            if rc {
                *compared = Some((0, self.zero_compare(register)));
            }
        };
        let lifted = match m {
            "cmpw" | "cmpd" => return self.compare_register(word, true, compared),
            "cmplw" | "cmpld" => return self.compare_register(word, false, compared),
            "mr" => logical(self.read(t)),
            "and" => logical(self.bin(BinaryOp::And, self.read(t), self.read(b))),
            "or" => logical(self.bin(BinaryOp::Or, self.read(t), self.read(b))),
            "xor" => logical(self.bin(BinaryOp::Xor, self.read(t), self.read(b))),
            "andc" => logical(self.bin(
                BinaryOp::And,
                self.read(t),
                self.bin(BinaryOp::Xor, self.read(b), self.c(u64::MAX)),
            )),
            "orc" => logical(self.bin(
                BinaryOp::Or,
                self.read(t),
                self.bin(BinaryOp::Xor, self.read(b), self.c(u64::MAX)),
            )),
            "nand" | "nor" | "eqv" | "not" => {
                let inner = match m {
                    "nand" => BinaryOp::And,
                    "eqv" => BinaryOp::Xor,
                    _ => BinaryOp::Or,
                };
                let right = if m == "not" {
                    self.read(t)
                } else {
                    self.read(b)
                };
                logical(self.bin(
                    BinaryOp::Xor,
                    self.bin(inner, self.read(t), right),
                    self.c(u64::MAX),
                ))
            }
            "extsb" | "extsh" | "extsw" => {
                let from = match m {
                    "extsb" => 8,
                    "extsh" => 16,
                    _ => 32,
                };
                if from == bits {
                    return None;
                }
                logical(extend(
                    read_loc(reg(self.gpr_root(t), 0, from as u8)),
                    bits,
                    true,
                ))
            }
            "cntlzw" => logical(self.widen(
                Value::CountLeadingZeros {
                    value: Box::new(self.read32(t)),
                    bits: 32,
                },
                false,
            )),
            "cntlzd" if bits == 64 => logical(Value::CountLeadingZeros {
                value: Box::new(self.read(t)),
                bits: 64,
            }),
            "slw" | "srw" | "sraw" => {
                let op = match m {
                    "slw" => BinaryOp::ShiftLeft,
                    "srw" => BinaryOp::ShiftRight,
                    _ => BinaryOp::ShiftArithmeticRight,
                };
                let count = binary(BinaryOp::And, self.read32(b), constant(63, 32), 32);
                if m == "sraw" {
                    let result =
                        self.widen_signed(binary(op, self.read32(t), count.clone(), 32), 32);
                    return self.arithmetic_shift_carry(a, result, self.read32(t), count, 32, rc);
                }
                logical(self.widen(binary(op, self.read32(t), count, 32), false))
            }
            "srad" if bits == 64 => {
                let count = binary(BinaryOp::And, self.read(b), constant(127, 64), 64);
                let result = binary(
                    BinaryOp::ShiftArithmeticRight,
                    self.read(t),
                    count.clone(),
                    64,
                );
                return self.arithmetic_shift_carry(a, result, self.read(t), count, 64, rc);
            }
            "sld" | "srd" if bits == 64 => {
                let op = if m == "sld" {
                    BinaryOp::ShiftLeft
                } else {
                    BinaryOp::ShiftRight
                };
                let count = binary(BinaryOp::And, self.read(b), constant(127, 64), 64);
                logical(binary(op, self.read(t), count, 64))
            }
            "srawi" | "sradi" => {
                let (width, shift) = if m == "srawi" {
                    (32_u16, u64::from(b))
                } else {
                    if bits != 64 {
                        return None;
                    }
                    (64, imm(instruction, 0)? as u64)
                };
                let source = if width == 32 {
                    self.read32(t)
                } else {
                    self.read(t)
                };
                let result = self.widen_signed(
                    binary(
                        BinaryOp::ShiftArithmeticRight,
                        source.clone(),
                        constant(shift, width),
                        width,
                    ),
                    width,
                );
                // CA: the source is negative and a one bit was shifted out.
                let lost = binary(
                    BinaryOp::And,
                    source.clone(),
                    constant(
                        if shift >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << shift) - 1
                        },
                        width,
                    ),
                    width,
                );
                let negative = select(
                    MipsPredicate::Lt,
                    to64(source, width, true),
                    constant(0, 64),
                    constant(1, 1),
                    constant(0, 1),
                    1,
                );
                let carry = select(
                    MipsPredicate::Ne,
                    to64(lost, width, false),
                    constant(0, 64),
                    negative,
                    constant(0, 1),
                    1,
                );
                let mut effects = vec![self.write(a, result.clone()), write_loc(ca_loc(), carry)];
                if rc {
                    effects.extend(self.record_cr0(result, bits));
                }
                exact(effects)
            }
            "add" => arithmetic(self.bin(BinaryOp::Add, self.read(a), self.read(b))),
            // subf RT,RA,RB (printed sub RT,RB,RA): RB - RA.
            "sub" => arithmetic(self.bin(BinaryOp::Subtract, self.read(b), self.read(a))),
            "neg" => arithmetic(self.bin(BinaryOp::Subtract, self.c(0), self.read(a))),
            "mullw" => arithmetic(if bits == 32 {
                binary(BinaryOp::Multiply, self.read(a), self.read(b), 32)
            } else {
                binary(
                    BinaryOp::Multiply,
                    extend(self.read32(a), 64, true),
                    extend(self.read32(b), 64, true),
                    64,
                )
            }),
            "mulld" if bits == 64 => {
                arithmetic(self.bin(BinaryOp::Multiply, self.read(a), self.read(b)))
            }
            "mulhd" | "mulhdu" if bits == 64 => arithmetic(Value::MultiplyHigh {
                left: Box::new(self.read(a)),
                right: Box::new(self.read(b)),
                signed: m == "mulhd",
            }),
            "mulhw" | "mulhwu" => {
                // High 32 bits of the 64-bit product. DECR-1400A [HW] / Cell PPU:
                // `mulhw` sign-extends the 32-bit high word to 64 bits
                // (`ArithmeticShiftRight`), while `mulhwu` zero-extends it
                // (`ShiftRight`). Generic 64-bit PowerPC leaves bits 0..31
                // architecturally undefined (`Partial`).
                let signed = m == "mulhw";
                let product = binary(
                    BinaryOp::Multiply,
                    extend(self.read32(a), 64, signed),
                    extend(self.read32(b), 64, signed),
                    64,
                );
                let shift_op = if signed {
                    BinaryOp::ShiftArithmeticRight
                } else {
                    BinaryOp::ShiftRight
                };
                let high = binary(shift_op, product, constant(32, 64), 64);
                let value = if bits == 32 {
                    // A Binary keeps the low `bits` of its result: the
                    // high word, truncated to the 32-bit register.
                    binary(BinaryOp::Or, high, constant(0, 32), 32)
                } else {
                    high
                };
                if rc {
                    return None;
                }
                let status = if bits == 32 || self.variant == Variant::CellPpu {
                    LiftStatus::Exact
                } else {
                    LiftStatus::Partial
                };
                Some((status, vec![self.write(t, value)]))
            }
            "divw" | "divwu" | "divd" | "divdu" => {
                if rc || instruction.oe {
                    return None;
                }
                let width: u16 = if m.starts_with("divw") { 32 } else { 64 };
                if width > bits {
                    return None;
                }
                // DECR-1400A [HW] / Cell PPU: `divw`/`divwu` zero-extend the
                // 32-bit quotient into bits 0..31 of the 64-bit GPR (`bits: 32`
                // on `Effect::Aarch64Divide`), and `decompile::eval` refuses to
                // constant-fold divide-by-zero or signed MIN / -1 on `ppc_*`.
                if self.variant == Variant::CellPpu {
                    let operand = |n| {
                        if width == 32 {
                            self.read32(n)
                        } else {
                            self.read(n)
                        }
                    };
                    return exact(vec![Effect::Aarch64Divide {
                        destination: slice(self.gpr_root(t), 0, width as u8),
                        dividend: operand(a),
                        divisor: Box::new(operand(b)),
                        bits: width,
                        signed: !m.ends_with('u'),
                    }]);
                }
                // Generic PowerPC: the quotient on the defined domain; a zero
                // divisor and the signed overflow pair leave RT undefined
                // (partial), exactly the domain of `Value::MipsDivide` for words.
                if width == 32 {
                    return partial(vec![self.write(
                        t,
                        self.widen(
                            Value::MipsDivide {
                                left: Box::new(self.read32(a)),
                                right: Box::new(self.read32(b)),
                                signed: !m.ends_with('u'),
                                remainder: false,
                            },
                            false,
                        ),
                    )]);
                }
                let operand = |n| self.read(n);
                partial(vec![Effect::Aarch64Divide {
                    destination: slice(self.gpr_root(t), 0, width as u8),
                    dividend: operand(a),
                    divisor: Box::new(operand(b)),
                    bits: width,
                    signed: !m.ends_with('u'),
                }])
            }
            "modsw" | "moduw" => {
                // The remainder on the defined domain (partial outside it).
                partial(vec![self.write(
                    t,
                    self.widen(
                        Value::MipsDivide {
                            left: Box::new(self.read32(a)),
                            right: Box::new(self.read32(b)),
                            signed: m == "modsw",
                            remainder: true,
                        },
                        false,
                    ),
                )])
            }
            "subc" => {
                if instruction.oe || rc {
                    return None;
                }
                // subfc RT,RA,RB (printed subc RT,RB,RA) = RB - RA; CA = (RB >=u RA).
                let left = self.read(b);
                let right = self.read(a);
                let sum = self.bin(BinaryOp::Subtract, left.clone(), right.clone());
                let carry = select(
                    MipsPredicate::Ltu,
                    left,
                    right,
                    constant(0, 1),
                    constant(1, 1),
                    1,
                );
                exact(vec![self.write(t, sum), write_loc(ca_loc(), carry)])
            }
            "addc" | "adde" | "subfe" | "addze" | "subfze" | "addme" | "subfme" => {
                if instruction.oe || rc {
                    return None;
                }
                // Sum = x + y + carry_in; CA = carry out of the register width.
                let not = |v: Value| self.bin(BinaryOp::Xor, v, self.c(u64::MAX));
                let (x, y, carry_in): (Value, Value, Option<Value>) = match m {
                    "addc" => (self.read(a), self.read(b), None),
                    "adde" => (self.read(a), self.read(b), Some(ca())),
                    "subfe" => (not(self.read(a)), self.read(b), Some(ca())),
                    "addze" => (self.read(a), self.c(0), Some(ca())),
                    "subfze" => (not(self.read(a)), self.c(0), Some(ca())),
                    "addme" => (self.read(a), self.c(u64::MAX), Some(ca())),
                    _ => (not(self.read(a)), self.c(u64::MAX), Some(ca())),
                };
                let partial_sum = self.bin(BinaryOp::Add, x.clone(), y);
                let first = select(
                    MipsPredicate::Ltu,
                    partial_sum.clone(),
                    x,
                    constant(1, 1),
                    constant(0, 1),
                    1,
                );
                let (sum, carry) = match carry_in {
                    None => (partial_sum, first),
                    Some(carry_in) => {
                        let sum = self.bin(BinaryOp::Add, partial_sum.clone(), carry_in);
                        let second = select(
                            MipsPredicate::Ltu,
                            sum.clone(),
                            partial_sum,
                            constant(1, 1),
                            constant(0, 1),
                            1,
                        );
                        (sum, binary(BinaryOp::Or, first, second, 1))
                    }
                };
                exact(vec![self.write(t, sum), write_loc(ca_loc(), carry)])
            }
            "isel" | "iseleq" | "isellt" | "iselgt" => {
                let bc = ((word >> 6) & 31) as u8;
                let (predicate, left, right) = self.cr_condition(bc, true);
                exact(vec![self.write(
                    t,
                    select(
                        predicate,
                        left,
                        right,
                        self.read_or_zero(a),
                        self.read(b),
                        bits,
                    ),
                )])
            }
            "mflr" => exact(vec![
                self.write(t, read_loc(reg(self.names.lr, 0, self.names.bits))),
            ]),
            "mfctr" => exact(vec![
                self.write(t, read_loc(reg(self.names.ctr, 0, self.names.bits))),
            ]),
            "mtlr" => exact(vec![write_loc(
                reg(self.names.lr, 0, self.names.bits),
                self.read(t),
            )]),
            "mtctr" => exact(vec![write_loc(
                reg(self.names.ctr, 0, self.names.bits),
                self.read(t),
            )]),
            "mfcr" => {
                // CR bit n is bit 31-n of the 32-bit image.
                let value = (0..32_u8).fold(constant(0, 32), |acc, bit| {
                    let placed = binary(
                        BinaryOp::ShiftLeft,
                        extend(read_loc(Self::cr_bit(bit)), 32, false),
                        constant(u64::from(31 - bit), 32),
                        32,
                    );
                    binary(BinaryOp::Or, acc, placed, 32)
                });
                exact(vec![self.write(t, self.widen(value, false))])
            }
            "mfocrf" => {
                // Move from one CR field selected by FXM (bits 12..19; bit 7-k selects CRk).
                let fields = (word >> 12) & 255;
                let value = (0..32_u8)
                    .filter(|&bit| fields & (0x80 >> (bit / 4)) != 0)
                    .fold(constant(0, 32), |acc, bit| {
                        let placed = binary(
                            BinaryOp::ShiftLeft,
                            extend(read_loc(Self::cr_bit(bit)), 32, false),
                            constant(u64::from(31 - bit), 32),
                            32,
                        );
                        binary(BinaryOp::Or, acc, placed, 32)
                    });
                exact(vec![self.write(t, self.widen(value, false))])
            }
            "mtcr" | "mtcrf" | "mtocrf" => {
                let fields = (word >> 12) & 255;
                let source = self.read32(t);
                let mut effects = Vec::new();
                for bit in 0..32_u8 {
                    // FXM bit 7-k selects CR field k.
                    if fields & (0x80 >> (bit / 4)) == 0 {
                        continue;
                    }
                    let value = binary(
                        BinaryOp::And,
                        binary(
                            BinaryOp::ShiftRight,
                            source.clone(),
                            constant(u64::from(31 - bit), 32),
                            32,
                        ),
                        constant(1, 32),
                        32,
                    );
                    effects.push(write_loc(
                        Self::cr_bit(bit),
                        select(
                            MipsPredicate::Ne,
                            value,
                            constant(0, 32),
                            constant(1, 1),
                            constant(0, 1),
                            1,
                        ),
                    ));
                }
                if effects.is_empty() {
                    effects.push(Effect::Nop);
                }
                exact(effects)
            }
            "lbzx" | "lhzx" | "lhax" | "lwzx" | "lwax" | "ldx" | "lbzux" | "lhzux" | "lhaux"
            | "lwzux" | "lwaux" | "ldux" | "stbx" | "sthx" | "stwx" | "stdx" | "stbux"
            | "sthux" | "stwux" | "stdux" | "lwbrx" | "lhbrx" | "ldbrx" | "stwbrx" | "sthbrx"
            | "stdbrx" | "lwarx" | "ldarx" | "lbarx" | "lharx" => {
                return self.memory_x(word, instruction);
            }
            "lfdx" | "stfdx" | "lfdux" | "stfdux" | "lfsx" | "stfsx" | "lfsux" | "stfsux"
            | "stfiwx" => {
                let fpr = reg(FPRS[usize::from(t)], 0, 64);
                let fpr_slice = slice(FPRS[usize::from(t)], 0, 64);
                let address = self.indexed(a, b);
                let mut effects = match m {
                    "lfdx" | "lfdux" => vec![write_loc(fpr, self.load(address, 64, false))],
                    "stfdx" | "stfdux" => vec![self.store(address, 64, read_loc(fpr), false)],
                    "lfsx" | "lfsux" => vec![Effect::PowerFloat {
                        op: PowerFloatOp::SingleToDouble,
                        single: true,
                        operands: vec![self.load(address, 32, false)],
                        destination: Some(fpr_slice),
                        cr_field: None,
                    }],
                    "stfsx" | "stfsux" | "stfiwx" => vec![self.store(
                        address,
                        32,
                        read_loc(reg(FPRS[usize::from(t)], 0, 32)),
                        false,
                    )],
                    _ => return None,
                };
                if m.ends_with("ux") {
                    effects
                        .push(self.write(a, self.bin(BinaryOp::Add, self.read(a), self.read(b))));
                }
                exact(effects)
            }
            "lvx" | "lvxl" | "lvebx" | "lvehx" | "lvewx" | "lvlx" | "lvlxl" | "lvrx" | "lvrxl"
            | "lvsl" | "lvsr" => {
                let addr = self.bin(BinaryOp::Add, self.read_or_zero(a), self.read(b));
                let mem_bits = match m {
                    "lvebx" => 8,
                    "lvehx" => 16,
                    "lvewx" => 32,
                    _ => 128,
                };
                let operands = if matches!(m, "lvsl" | "lvsr") {
                    vec![addr]
                } else if mem_bits < 128 {
                    vec![self.load(self.indexed(a, b), mem_bits, false)]
                } else {
                    vec![read_loc(Location::Memory {
                        address: self.indexed(a, b),
                        bits: mem_bits,
                    })]
                };
                exact(vec![Effect::PowerVector {
                    op: m.to_owned(),
                    operands,
                    destination: Some(slice(VRS[usize::from(t)], 0, 128)),
                    writes_memory: false,
                    cr6: false,
                }])
            }
            "stvx" | "stvxl" | "stvebx" | "stvehx" | "stvewx" | "stvlx" | "stvlxl" | "stvrx"
            | "stvrxl" => {
                let addr = self.bin(BinaryOp::Add, self.read_or_zero(a), self.read(b));
                let src = read_loc(reg(VRS[usize::from(t)], 0, 128));
                exact(vec![Effect::PowerVector {
                    op: m.to_owned(),
                    operands: vec![addr, src],
                    destination: None,
                    writes_memory: true,
                    cr6: false,
                }])
            }
            "dcbz" => {
                let addr = self.bin(BinaryOp::Add, self.read_or_zero(a), self.read(b));
                exact(vec![Effect::PowerVector {
                    op: "dcbz".to_owned(),
                    operands: vec![addr],
                    destination: None,
                    writes_memory: true,
                    cr6: false,
                }])
            }
            "mftb" | "mftbu" => {
                // PowerPC / Cell PPU timebase read (`mftb rt, 268` / `mftbu rt, 269`).
                let op = if m == "mftbu" { "mftbu" } else { "mftb" };
                exact(vec![Effect::PowerVector {
                    op: op.to_owned(),
                    operands: Vec::new(),
                    destination: Some(slice(self.gpr_root(t), 0, self.names.bits)),
                    writes_memory: false,
                    cr6: false,
                }])
            }
            "mfspr" if matches!(((word >> 16) & 31) | (((word >> 11) & 31) << 5), 268 | 269) => {
                let spr = ((word >> 16) & 31) | (((word >> 11) & 31) << 5);
                let op = if spr == 269 { "mftbu" } else { "mftb" };
                exact(vec![Effect::PowerVector {
                    op: op.to_owned(),
                    operands: Vec::new(),
                    destination: Some(slice(self.gpr_root(t), 0, self.names.bits)),
                    writes_memory: false,
                    cr6: false,
                }])
            }
            "mfspr" if ((word >> 16) & 31) | (((word >> 11) & 31) << 5) == 256 => exact(vec![
                self.write(t, self.widen(read_loc(reg(VRSAVE, 0, 32)), false)),
            ]),
            "stwcx" | "stwcx." | "stdcx" | "stdcx." => {
                // Store-conditional (atomic reservation): model the successful
                // store path and set CR0 = (LT=0, GT=0, EQ=1, SO=XER.SO).
                let width: u16 = if m.starts_with("std") { 64 } else { 32 };
                let src = if width == 64 {
                    self.read(t)
                } else {
                    self.read32(t)
                };
                let address = self.indexed(a, b);
                return exact(vec![
                    self.store(address, width, src, false),
                    write_loc(Self::cr_bit(0), constant(0, 1)),
                    write_loc(Self::cr_bit(1), constant(0, 1)),
                    write_loc(Self::cr_bit(2), constant(1, 1)),
                    write_loc(
                        Self::cr_bit(3),
                        if self.assume_xer_so_zero {
                            constant(0, 1)
                        } else {
                            read_loc(reg(SO, 0, 1))
                        },
                    ),
                ]);
            }
            "tw" | "td" | "twu" | "trap" if rt(word) == 31 => {
                // Unconditional trap (`tw 31, r0, r0` = 0x7fe00008, SNC assert / unreachable).
                return exact(vec![Effect::Aarch64Trap {
                    trap: crate::ir::Aarch64TrapKind::Breakpoint,
                    immediate: 0,
                }]);
            }
            "tw" | "td" | "twu" | "twlgt" | "twllt" | "tweq" | "twlge" | "twlle" | "twgt"
            | "twlt" | "twge" | "twle" | "twne" | "twlng" | "twnl" | "tdlgt" | "tdllt" | "tdeq"
            | "tdlge" | "tdlle" | "tdgt" | "tdlt" | "tdge" | "tdle" | "tdne"
                if rt(word) != 31 =>
            {
                // Conditional register trap: fallthrough path leaves state unchanged.
                return exact(vec![Effect::Nop]);
            }
            "mtspr" if ((word >> 16) & 31) | (((word >> 11) & 31) << 5) == 256 => {
                exact(vec![write_loc(reg(VRSAVE, 0, 32), self.read32(t))])
            }
            "sync" | "lwsync" | "ptesync" | "eieio" | "dcbt" | "dcbtst" | "dcbf" | "dcbfl"
            | "dcbflp" | "dcbst" | "icbi" | "dcba" | "dst" | "dstt" | "dstst" | "dststt"
            | "dss" | "dssall" => {
                // Ordering and cache/stream hints change no register or memory
                // value of a single thread.
                exact(vec![Effect::Nop])
            }
            "mfxer" => {
                let flag = |root, position: u32| {
                    binary(
                        BinaryOp::ShiftLeft,
                        extend(read_loc(reg(root, 0, 1)), 32, false),
                        constant(u64::from(position), 32),
                        32,
                    )
                };
                let others = binary(
                    BinaryOp::And,
                    read_loc(reg(XER, 0, 32)),
                    constant(!((1 << XER_SO_BIT) | (1 << XER_CA_BIT)) & 0xffff_ffff, 32),
                    32,
                );
                let value = binary(
                    BinaryOp::Or,
                    others,
                    binary(BinaryOp::Or, flag(SO, XER_SO_BIT), flag(CA, XER_CA_BIT), 32),
                    32,
                );
                exact(vec![self.write(t, self.widen(value, false))])
            }
            "mtxer" => {
                let source = self.read32(t);
                let flag = |position: u32| {
                    select(
                        MipsPredicate::Ne,
                        binary(
                            BinaryOp::And,
                            source.clone(),
                            constant(1 << position, 32),
                            32,
                        ),
                        constant(0, 32),
                        constant(1, 1),
                        constant(0, 1),
                        1,
                    )
                };
                exact(vec![
                    write_loc(reg(XER, 0, 32), source.clone()),
                    write_loc(reg(SO, 0, 1), flag(XER_SO_BIT)),
                    write_loc(reg(CA, 0, 1), flag(XER_CA_BIT)),
                ])
            }
            _ => None,
        };
        if lifted.is_some() {
            match m {
                "mr" | "and" | "or" | "xor" | "andc" | "orc" | "nand" | "nor" | "eqv" | "not"
                | "extsb" | "extsh" | "extsw" | "cntlzw" | "cntlzd" | "slw" | "srw" | "sld"
                | "srd" | "srawi" | "sradi" => set_rc(compared, a),
                "add" | "sub" | "neg" | "mullw" | "mulld" | "mulhd" | "mulhdu" => {
                    set_rc(compared, t)
                }
                _ => {}
            }
        }
        lifted
    }

    /// `sraw`/`srad`: RA receives `result`; CA is set when `source` is
    /// negative and a one bit is shifted out (every bit when the count is at
    /// least the width).
    fn arithmetic_shift_carry(
        &self,
        destination: u8,
        result: Value,
        source: Value,
        count: Value,
        width: u16,
        record: bool,
    ) -> Lifted {
        // The bits shifted out: source & ((1 << count) - 1) on 64 bits. A
        // count of 64 or more shifts the one out, and the mask wraps to all
        // ones, as every bit is then shifted out.
        let wide = |value: Value| {
            if width == 64 {
                value
            } else {
                extend(value, 64, false)
            }
        };
        let lost_mask = binary(
            BinaryOp::Subtract,
            binary(BinaryOp::ShiftLeft, constant(1, 64), wide(count), 64),
            constant(1, 64),
            64,
        );
        let lost = binary(BinaryOp::And, wide(source.clone()), lost_mask, 64);
        let negative = select(
            MipsPredicate::Lt,
            to64(source, width, true),
            constant(0, 64),
            constant(1, 1),
            constant(0, 1),
            1,
        );
        let carry = select(
            MipsPredicate::Ne,
            lost,
            constant(0, 64),
            negative,
            constant(0, 1),
            1,
        );
        let mut effects = vec![
            self.write(destination, result.clone()),
            write_loc(reg(CA, 0, 1), carry),
        ];
        if record {
            effects.extend(self.record_cr0(result, self.bits));
        }
        exact(effects)
    }

    fn widen_signed(&self, value: Value, width: u16) -> Value {
        if width == self.bits {
            value
        } else {
            extend(value, self.bits, true)
        }
    }

    fn memory_x(&self, word: u32, instruction: &Insn) -> Lifted {
        let t = rt(word);
        let a = ra(word);
        let b = rb(word);
        let m = instruction.mnemonic;
        let address = self.indexed(a, b);
        let reversed = m.contains("brx");
        let reservation = m.ends_with("arx");
        let width: u16 = match m.as_bytes()[..2] {
            [b'l', b'b'] | [b's', b't'] if m.starts_with("lb") || m.starts_with("stb") => 8,
            _ if m.starts_with("lh") || m.starts_with("sth") => 16,
            _ if m.starts_with("lw") || m.starts_with("stw") => 32,
            _ => 64,
        };
        if width > self.bits {
            return None;
        }
        let load = m.starts_with('l');
        let signed = m.starts_with("lha") || m.starts_with("lwa") && !reservation;
        let mut effects = Vec::new();
        if load {
            let value = self.load(address, width, reversed);
            let value = if width == self.bits {
                value
            } else {
                extend(value, self.bits, signed)
            };
            effects.push(self.write(t, value));
        } else {
            let source = read_loc(reg(self.gpr_root(t), 0, width as u8));
            effects.push(self.store(address, width, source, reversed));
        }
        if m.ends_with("ux") {
            effects.push(self.write(a, self.bin(BinaryOp::Add, self.read(a), self.read(b))));
        }
        // A reserving load (lwarx, ldarx) loads exactly; the reservation
        // it sets is consumed by a store-conditional, which stays opaque.
        exact(effects)
    }

    /// Power10 prefixed loads, stores and immediates.
    fn prefixed(&self, instruction: &Insn, pc: u64) -> Lifted {
        if self.bits != 64 {
            return None;
        }
        let r = regs(instruction);
        let target = *r.first()?;
        match instruction.mnemonic {
            "pli" => exact(vec![
                self.write(target, self.c(imm(instruction, 0)? as u64)),
            ]),
            "paddi" => {
                let value = imm(instruction, 0)?;
                let relative = imm(instruction, 1)? == 1;
                let result = if relative {
                    self.c(pc.wrapping_add_signed(value))
                } else {
                    let base = r.get(1).copied();
                    match base {
                        Some(base) => {
                            self.bin(BinaryOp::Add, self.read(base), self.c(value as u64))
                        }
                        None => self.c(value as u64),
                    }
                };
                exact(vec![self.write(target, result)])
            }
            "pld" | "plwz" | "plwa" | "plhz" | "plha" | "plbz" | "pstd" | "pstw" | "psth"
            | "pstb" => {
                let (displacement, base) = mem(instruction)?;
                let relative = imm(instruction, 0)? == 1;
                let address = if relative {
                    self.address(0, pc.wrapping_add_signed(displacement) as i64)
                } else {
                    self.address(base, displacement)
                };
                let (width, signed): (u16, bool) = match instruction.mnemonic {
                    "pld" | "pstd" => (64, false),
                    "plwz" | "pstw" => (32, false),
                    "plwa" => (32, true),
                    "plhz" | "psth" => (16, false),
                    "plha" => (16, true),
                    _ => (8, false),
                };
                if instruction.mnemonic.starts_with("pl") {
                    let value = self.load(address, width, false);
                    let value = if width == 64 {
                        value
                    } else {
                        extend(value, 64, signed)
                    };
                    exact(vec![self.write(target, value)])
                } else {
                    let source = read_loc(reg(self.gpr_root(target), 0, width as u8));
                    exact(vec![self.store(address, width, source, false)])
                }
            }
            _ => None,
        }
    }
}

/// The mnemonic as printed, with its `o` and `.` suffixes.
fn full_mnemonic(instruction: &Insn) -> String {
    let mut text = instruction.mnemonic.to_owned();
    if instruction.oe {
        text.push('o');
    }
    if instruction.rc {
        text.push('.');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(address: u64, word: u32, variant: Variant, flow: &str) -> InstructionRecord {
        let bytes = if variant.little_endian() {
            word.to_le_bytes()
        } else {
            word.to_be_bytes()
        };
        InstructionRecord {
            address,
            size: 4,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: flow.to_owned().into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn lift_words(variant: Variant, words: &[(u32, &str)]) -> Vec<InstructionIr> {
        let block = Block {
            start: 0x1000,
            instructions: words
                .iter()
                .enumerate()
                .map(|(index, (word, flow))| {
                    record(0x1000 + 4 * index as u64, *word, variant, flow)
                })
                .collect(),
            successors: smallvec::SmallVec::new(),
        };
        lift_block(&block, variant, 0x1000)
    }

    #[test]
    fn masks_use_ibm_bit_numbering() {
        assert_eq!(mask(0, 31, 32), 0xffff_ffff);
        assert_eq!(mask(24, 31, 32), 0xff);
        assert_eq!(mask(0, 0, 32), 0x8000_0000);
        assert_eq!(mask(30, 1, 32), 0xc000_0003);
        assert_eq!(mask(0, 63, 64), u64::MAX);
        assert_eq!(mask(61, 63, 64), 7);
    }

    #[test]
    fn lifts_immediates_loads_and_byte_order() {
        // li r3, -1 (ppc64le)
        let lifted = lift_words(Variant::Ppc64Le, &[(0x3860_ffff, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(
            lifted[0].effects,
            [write_loc(reg("ppc_r3", 0, 64), constant(u64::MAX, 64))]
        );
        // lwz r3, 8(r4) little-endian: no swap, zero extension.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x8064_0008, "next")]);
        let Effect::Write { value, .. } = &lifted[0].effects[0] else {
            panic!("write")
        };
        assert!(matches!(value, Value::Extend { signed: false, .. }));
        // The same word big-endian swaps the loaded bytes.
        let lifted = lift_words(Variant::Ppc64, &[(0x8064_0008, "next")]);
        let Effect::Write {
            value: Value::Extend { value, .. },
            ..
        } = &lifted[0].effects[0]
        else {
            panic!("write")
        };
        assert!(matches!(value.as_ref(), Value::ByteSwap { bits: 32, .. }));
        // ppc32: stwu r1, -16(r1) writes memory and the base.
        let lifted = lift_words(Variant::Ppc32, &[(0x9421_fff0, "next")]);
        assert_eq!(lifted[0].effects.len(), 2);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
    }

    /// A conditional jump through CTR has the condition of its BO and BI
    /// fields and, for the taken path, the `bctr` the graph names. Its hints
    /// (the last bits of BO, and BH) say nothing. Without such a site, or with
    /// the link, it stays opaque.
    #[test]
    fn a_conditional_jump_through_ctr_goes_to_its_site() {
        const SITE: u64 = 0x5000;
        let lift = |variant: Variant, word: u32, successors: &[u64]| {
            // cmpldi r2, 0
            let mut jump = record(0x1004, word, variant, "conditional_branch");
            jump.successors = successors.iter().copied().collect();
            let block = Block {
                start: 0x1000,
                instructions: vec![record(0x1000, 0x2822_0000, variant, "next"), jump],
                successors: successors.iter().copied().collect(),
            };
            lift_block(&block, variant, 0x1000).pop().unwrap()
        };
        for variant in [Variant::Ppc64, Variant::Ppc64Le] {
            for (word, predicate) in [
                // bnectr, with `-` and `+`, and with BH 1 and 3
                (0x4c82_0420, MipsPredicate::Ne),
                (0x4cc2_0420, MipsPredicate::Ne),
                (0x4ce2_0420, MipsPredicate::Ne),
                (0x4c82_0c20, MipsPredicate::Ne),
                (0x4ce2_1c20, MipsPredicate::Ne),
                // beqctr, beqctr+, bltctr
                (0x4d82_0420, MipsPredicate::Eq),
                (0x4de2_0420, MipsPredicate::Eq),
                (0x4d80_0420, MipsPredicate::Ltu),
            ] {
                let lifted = lift(variant, word, &[SITE, 0x1008]);
                assert_eq!(lifted.status, LiftStatus::Exact, "{word:x}");
                assert_eq!(
                    lifted.effects,
                    [Effect::RiscvBranch {
                        target: SITE,
                        predicate,
                        left: read_loc(reg("ppc_r2", 0, 64)),
                        right: Box::new(constant(0, 64)),
                    }],
                    "{word:x}"
                );
                let lifted = lift(variant, word, &[0x1008]);
                assert_ne!(lifted.status, LiftStatus::Exact, "{word:x}");
            }
            // bnectrl+
            let lifted = lift(variant, 0x4ce2_0421, &[SITE, 0x1008]);
            assert_ne!(lifted.status, LiftStatus::Exact);
        }
    }

    #[test]
    fn fuses_compares_with_their_branches() {
        // cmpwi r3, 1 ; bt 1 (gt), +8 : r3 > 1 on the 32-bit values.
        let lifted = lift_words(
            Variant::Ppc32,
            &[(0x2c03_0001, "next"), (0x4181_0008, "conditional_branch")],
        );
        let Effect::RiscvBranch {
            predicate, left, ..
        } = &lifted[1].effects[0]
        else {
            panic!("fused branch: {:?}", lifted[1].effects)
        };
        assert_eq!(*predicate, MipsPredicate::Gt);
        assert_eq!(*left, read_loc(reg("ppc32_r3", 0, 32)));
        // A write of r3 in between keeps the CR-bit test.
        let lifted = lift_words(
            Variant::Ppc32,
            &[
                (0x2c03_0001, "next"),
                (0x3863_0001, "next"),
                (0x4181_0008, "conditional_branch"),
            ],
        );
        let Effect::RiscvBranch { predicate, .. } = &lifted[2].effects[0] else {
            panic!("branch")
        };
        assert_eq!(*predicate, MipsPredicate::Ne);
        // bdnz decrements CTR and tests the new value.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4200_fff8, "conditional_branch")]);
        assert_eq!(lifted[0].effects.len(), 2);
    }

    #[test]
    fn calls_returns_and_unmodelled_instructions() {
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4800_0101, "call")]);
        assert_eq!(lifted[0].status, LiftStatus::Partial);
        assert!(matches!(
            lifted[0].effects[0],
            Effect::AbiCall {
                convention: CallConvention::Ppc64ElfV2,
                ..
            }
        ));
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4e80_0020, "return")]);
        assert!(matches!(
            lifted[0].effects[0],
            Effect::RegisterReturn { .. }
        ));
        // fadd f1, f1, f2 lifts to Effect::PowerFloat.
        let lifted = lift_words(Variant::Ppc64Le, &[(0xfc21_102a, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            lifted[0].effects[0],
            Effect::PowerFloat {
                op: PowerFloatOp::Add,
                single: false,
                ..
            }
        ));
    }

    #[test]
    fn decr1400a_mulhw_sign_extends_mulhwu_zero_extends_and_cntlzw_self_overwrite_folds_soundly() {
        // mulhw r3, r4, r5 = 0x7c64_2896; mulhwu r3, r4, r5 = 0x7c64_2816
        let lifted = lift_words(
            Variant::CellPpu,
            &[(0x7c64_2896, "next"), (0x7c64_2816, "next")],
        );
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[0].effects[0],
            Effect::Write {
                value: Value::Binary {
                    op: BinaryOp::ShiftArithmeticRight,
                    ..
                },
                ..
            }
        ));
        assert_eq!(lifted[1].status, LiftStatus::Exact);
        assert!(matches!(
            &lifted[1].effects[0],
            Effect::Write {
                value: Value::Binary {
                    op: BinaryOp::ShiftRight,
                    ..
                },
                ..
            }
        ));

        // cntlzw r6, r6 = 0x7cc6_0034; srwi r6, r6, 5 (rlwinm r6, r6, 27, 31, 31) = 0x54c6_dffe
        let mut insns = lift_words(
            Variant::CellPpu,
            &[(0x7cc6_0034, "next"), (0x54c6_dffe, "next")],
        );
        fold_block_idioms(&mut insns);
        assert!(matches!(
            &insns[0].effects[0],
            Effect::Write {
                value: Value::Select {
                    condition: crate::ir::SelectCondition::Compare {
                        predicate: crate::ir::MipsPredicate::Eq,
                        ..
                    },
                    ..
                },
                ..
            }
        ));
        assert_eq!(insns[1].effects, vec![Effect::Nop]);
    }

    #[test]
    fn sc_is_opaque_on_generic_ppc64le() {
        // sc (system call) stays explicit opaque and named, not guessed.
        let lifted = lift_words(Variant::Ppc64Le, &[(0x4400_0002, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Opaque);
        assert_eq!(
            lifted[0].effects,
            [Effect::Opaque {
                reason: "PowerPC sc is not modelled".into()
            }]
        );
    }

    #[test]
    fn xer_so_zero_elides_cr_so_read_when_function_never_touches_xer() {
        // cmpwi cr0, r3, 0 = 0x2c03_0000
        let block = Block {
            start: 0x1000,
            instructions: vec![record(0x1000, 0x2c03_0000, Variant::CellPpu, "next")],
            successors: smallvec::SmallVec::new(),
        };
        let lifted_zero = lift_block_with_xer_so(&block, Variant::CellPpu, 0x1000, true);
        assert!(matches!(
            lifted_zero[0].effects.last(),
            Some(Effect::Write {
                destination: Location::Register { slice },
                value: Value::Constant { value: 0, bits: 1 },
                ..
            }) if slice.root == "ppc_cr0_so"
        ));
        let lifted_raw = lift_block_with_xer_so(&block, Variant::CellPpu, 0x1000, false);
        assert!(matches!(
            lifted_raw[0].effects.last(),
            Some(Effect::Write {
                destination: Location::Register { slice },
                value: Value::Read { .. },
                ..
            }) if slice.root == "ppc_cr0_so"
        ));
    }
}
