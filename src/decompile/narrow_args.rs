//! Narrow arguments written over a register a call left unknown.
//!
//! `mov dl, 1` before a call writes only the low byte of RDX. When the
//! register's upper bits are what an earlier call left (unknown under the
//! convention), the argument reads as `(unknown & ~0xff) | 1` although the
//! caller defined exactly one byte. Both x86-64 conventions leave the bits
//! of an argument above its type's width undefined: the Microsoft x64
//! convention says so for every scalar argument, and the System V AMD64
//! ABI for integer arguments narrower than 64 bits (clang extends `bool`
//! and `char` to 32 bits, which a byte write does not do, so a caller that
//! writes one byte passes a byte). A caller that writes only the low bits
//! of an argument register passes an argument of that width, and the
//! callee reads no more of it. The merged value is then the low bits
//! extended with zeroes: a refinement of the machine state, in which the
//! upper bits are not defined, chosen so the text shows the argument the
//! caller wrote. The convention of the call is already an assumption the
//! function's confidence counts.
//!
//! Only a merge read by call arguments alone is rewritten: any other read
//! of the register still sees what the machine holds. Only a merge over
//! what a call left is: over what an unmodeled instruction left unknown the
//! upper bits may be meaningful (`calls::narrow_argument` follows the same
//! rule).

use super::hir::{Function, Op, Terminator, ValueId};
use super::origin::InsnIx;
use crate::ir::BinaryOp;
use crate::ir::CallConvention;

/// Rewrite the narrow argument merges of `function`; returns how many.
pub fn narrow_arguments(function: &mut Function) -> u32 {
    // Most functions have no such merge.
    let merges = |id: ValueId| {
        let Op::Insert { lo: 0, into, v } = function.value(id).op else {
            return false;
        };
        let into = function.value(into);
        matches!(function.value(v).bits, 8 | 16)
            && into.bits == function.value(id).bits
            && matches!(into.op, Op::Phi { .. } | Op::Unknown { .. })
    };
    if !(0..function.values.len()).any(|id| merges(id as ValueId)) {
        return 0;
    }
    function.recount();
    let count = function.values.len();
    // How many times each value is read as a call argument.
    let mut argument_reads = vec![0u32; count];
    let mut count_args = |site: &super::hir::CallSite| {
        let x86_64 = matches!(
            site.convention,
            Some(CallConvention::SysvAmd64 | CallConvention::MicrosoftX64)
        );
        for arg in site.args.iter().filter(|_| x86_64) {
            if let Some(slot) = argument_reads.get_mut(arg.value as usize) {
                *slot += 1;
            }
        }
    };
    for value in &function.values {
        if let Op::Call(site) = &value.op {
            count_args(site);
        }
    }
    for block in &function.blocks {
        if let Terminator::TailCall { site, .. } = &block.term {
            count_args(site);
        }
    }
    // The instructions of the function's calls: an unknown one of them
    // caused is what a call left.
    let calls_at: std::collections::BTreeSet<InsnIx> = function
        .values
        .iter()
        .filter(|value| matches!(value.op, Op::Call(_)))
        .flat_map(|value| function.origins.members(value.origin).iter().copied())
        .collect();
    let mut changed = 0;
    for id in 0..count {
        let value = &function.values[id];
        let Op::Insert { lo: 0, into, v } = value.op else {
            continue;
        };
        // Reads by calls of another convention are not counted, so such a
        // merge is left as it is.
        if value.uses == 0 || argument_reads[id] != value.uses {
            continue;
        }
        let into_value = function.value(into);
        let narrow = function.value(v).bits;
        let call_unknown = |id: ValueId| matches!(function.value(id).op, Op::Unknown { cause, .. } if calls_at.contains(&cause));
        // A join (a loop that writes the low byte before each call) counts
        // when some path brings what a call left and none brings what an
        // unmodeled instruction left.
        // A join counts when every path brings what a call left: a path
        // that brings a value the function knows (its entry value, a
        // constant) passes that value's upper bits too, as the machine does.
        let over_call = match &into_value.op {
            Op::Phi { inputs, .. } => {
                !inputs.is_empty() && inputs.iter().all(|&(_, input)| call_unknown(input))
            }
            _ => call_unknown(into),
        };
        if !over_call
            || into_value.bits != value.bits
            || !matches!(narrow, 8 | 16)
            || narrow >= value.bits
        {
            continue;
        }
        function.values[id].op = Op::Ext {
            signed: false,
            v: v as ValueId,
        };
        changed += 1;
    }
    if changed > 0 {
        function.recount();
    }
    changed
}

/// On ILP32-on-64-bit conventions (`CellPpuIlp32`), 32-bit bitfield insertion
/// (`rlwimi`) into a register clobbered by an earlier call produces
/// `(unknown_from_call & hi_mask) | lo32` where `(hi_mask & 0xffff_ffff) == 0`
/// and `lo32` fits in 32 bits. When that merged value is read only as a call
/// argument, the call-clobbered upper 32 bits are undefined padding and the
/// argument passed is `lo32`.
pub fn narrow_ilp32_call_arguments(function: &mut Function) -> u32 {
    function.recount();
    let count = function.values.len();
    let mut argument_reads = vec![0u32; count];
    let mut count_args = |site: &super::hir::CallSite| {
        if site.convention != Some(CallConvention::CellPpuIlp32) {
            return;
        }
        for arg in &site.args {
            if let Some(slot) = argument_reads.get_mut(arg.value as usize) {
                *slot += 1;
            }
        }
    };
    for value in &function.values {
        if let Op::Call(site) = &value.op {
            count_args(site);
        }
    }
    for block in &function.blocks {
        if let Terminator::TailCall { site, .. } = &block.term {
            count_args(site);
        }
    }
    let calls_at: std::collections::BTreeSet<InsnIx> = function
        .values
        .iter()
        .filter(|value| matches!(value.op, Op::Call(_)))
        .flat_map(|value| function.origins.members(value.origin).iter().copied())
        .collect();

    let call_unknown = |id: ValueId| -> bool {
        matches!(
            function.value(id).op,
            Op::Unknown { cause, .. } if calls_at.contains(&cause)
        )
    };
    let is_hi_masked_call_unknown = |id: ValueId| -> bool {
        let Op::Bin(BinaryOp::And, a, b) = function.value(id).op else {
            return false;
        };
        let (x, c) = match (&function.value(a).op, &function.value(b).op) {
            (_, Op::Const(c)) => (a, c.get()),
            (Op::Const(c), _) => (b, c.get()),
            _ => return false,
        };
        if (c & 0xffff_ffff) != 0 {
            return false;
        }
        match &function.value(x).op {
            Op::Phi { inputs, .. } => {
                !inputs.is_empty() && inputs.iter().all(|&(_, input)| call_unknown(input))
            }
            _ => call_unknown(x),
        }
    };
    let fits_u32 = |id: ValueId| -> bool {
        fn check(function: &Function, id: ValueId, depth: u8) -> bool {
            if depth == 0 {
                return false;
            }
            let val = function.value(id);
            if val.bits <= 32 {
                return true;
            }
            match &val.op {
                Op::Const(c) => c.get() <= 0xffff_ffff,
                Op::Ext { signed: false, v } => function.value(*v).bits <= 32,
                Op::Bin(BinaryOp::And, a, b) => {
                    matches!(function.value(*b).op, Op::Const(c) if c.get() <= 0xffff_ffff)
                        || matches!(function.value(*a).op, Op::Const(c) if c.get() <= 0xffff_ffff)
                }
                Op::Bin(BinaryOp::Or | BinaryOp::Xor, a, b) => {
                    check(function, *a, depth - 1) && check(function, *b, depth - 1)
                }
                _ => false,
            }
        }
        check(function, id, 4)
    };

    let mut rewrites: Vec<(ValueId, ValueId)> = Vec::new();
    for id in 0..count {
        let value = &function.values[id];
        if value.bits != 64 || value.uses == 0 || argument_reads[id] != value.uses {
            continue;
        }
        let Op::Bin(BinaryOp::Or, a, b) = value.op else {
            continue;
        };
        let replacement = if is_hi_masked_call_unknown(a) && fits_u32(b) {
            Some(b)
        } else if is_hi_masked_call_unknown(b) && fits_u32(a) {
            Some(a)
        } else {
            None
        };
        if let Some(lo) = replacement {
            rewrites.push((id as ValueId, lo));
        }
    }
    if rewrites.is_empty() {
        return 0;
    }
    let map: std::collections::HashMap<ValueId, ValueId> = rewrites.iter().copied().collect();
    for value in &mut function.values {
        if let Op::Call(site) = &mut value.op {
            for arg in &mut site.args {
                if let Some(&lo) = map.get(&arg.value) {
                    arg.value = lo;
                }
            }
        }
    }
    for block in &mut function.blocks {
        if let Terminator::TailCall { site, .. } = &mut block.term {
            for arg in &mut site.args {
                if let Some(&lo) = map.get(&arg.value) {
                    arg.value = lo;
                }
            }
        }
    }
    function.recount();
    rewrites.len() as u32
}

#[cfg(test)]
#[path = "narrow_args_tests.rs"]
mod tests;
