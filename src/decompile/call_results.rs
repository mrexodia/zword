//! Results of a call in registers after the first.
//!
//! The builder names what a call leaves in its convention's integer return
//! register as the call's result, and leaves every other register the
//! convention does not preserve unknown. Some conventions return a result
//! in more than one register:
//!
//! - System V AMD64: an integer result of two eightbytes in RAX and RDX
//!   (System V AMD64 psABI, "Returning of Values": the next available
//!   register of the sequence %rax, %rdx).
//! - AAPCS64: a result is returned in the registers that would pass it as
//!   the first argument (AAPCS64, "Result Return"), so a composite of up to
//!   16 bytes in X0 and X1; Swift's convention (swiftcc) returns up to four
//!   words in X0 to X3.
//! - Go's register ABI (`ABIInternal`, Go 1.17 and later): results are
//!   assigned to the integer argument registers in order (X0 to X15 on
//!   arm64; RAX, RBX, RCX, RDI, RSI, R8 to R11 on amd64).
//!
//! The Microsoft x64 convention returns integers in RAX alone.
//!
//! A register of that list that the function reads after the call, before
//! anything else writes it, holds what the callee returned there: the
//! convention defines it as a result exactly as it defines the first one.
//! Such a read is named as a result of the call, printed after the call as
//! `__result_<register>()`, with the same assumption about the callee that
//! the call's convention already is.
//!
//! A direct callee that calls nothing and whose code the analysis read
//! completely (see `crate::callee_effects`) defines every register it
//! writes on its way to a return; the graph lists those. A read of one of
//! them after a call to it is the callee's output and is named the same
//! way. Any other register the call leaves unknown stays unknown.
//!
//! A compiler that has seen the code of the callee may keep a value of the
//! caller in a register that this code does not touch (GCC's `-fipa-ra`). So a
//! read of XMM0 or V0 behind a function that leaves it as it was is no result of
//! the call. XMM1 and V1 to V3 hold a result only behind the one in XMM0 or V0:
//! where the code of the callee, or its declaration, shows none or a single
//! number there, they are none either. Such a read stays unknown
//! ([`no_result`]; the 0.2.5 outputs).
//!
//! D0 of the hard-float AAPCS32 is named later, where the callee is known to
//! return in it (`arm32_float_results::name_results`).

use std::collections::BTreeMap;

use super::arm_vectors::FloatResult;
use super::calls::{CallTable, CalleeSource, ObjcArcRegister};
use super::hir::{
    Arg, ArgLoc, Function, IntrinsicDef, IssueKind, Op, RetLoc, Target, Terminator, Value, ValueId,
    VarId,
};
use super::id_hash::IdMap;
use super::origin::{Basis, InsnIx};
use super::pipeline::GraphSideInfo;
use crate::ir::CallConvention;

/// The integer registers after the first in which `convention` returns
/// results, in order.
///
/// The floating-point and vector return registers count too: a result of
/// class SSE is returned in XMM0 and XMM1 (System V psABI, "Returning of
/// Values"), a floating-point one in XMM0 (Microsoft x64, "Return
/// values"), a floating-point or HFA/HVA result in V0 to V3 (AAPCS64,
/// "Result Return"), and Go's register ABI assigns floating-point results
/// to X0-X14 on amd64 and F0-F15 on arm64.
pub fn extra_result_registers(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::SysvAmd64 => &["rdx", "xmm0", "xmm1"],
        CallConvention::MicrosoftX64 => &["xmm0"],
        // i386: a 64-bit result in EDX:EAX, or floating-point in ST(0) / XMM0.
        CallConvention::I386(_) => &["edx", "st0", "xmm0"],
        CallConvention::Aapcs64 => &["x1", "x2", "x3", "v0", "v1", "v2", "v3"],
        // RISC-V psABI: a 2xXLEN scalar returns in a0 and a1, a
        // floating-point one in fa0 (and fa1 for a pair).
        CallConvention::RiscvLp64 => &["a1", "fa0", "fa1"],
        // PowerPC: a two-register integer result in r3 and r4, a
        // floating-point one in f1 (and f2 for a pair on 64-bit).
        CallConvention::Ppc64ElfV2 | CallConvention::Ppc64ElfV1 => &["ppc_r4", "ppc_f1", "ppc_f2"],
        CallConvention::CellPpuIlp32 => &["ppc_r4", "ppc_f1", "ppc_f2", "ppc_v2"],
        CallConvention::Ppc32Sysv => &["ppc32_r4", "ppc_f1"],
        // SPARC: a two-word integer result in %o0 and %o1 (V8); V9 returns
        // small aggregates in %o0-%o3.
        CallConvention::Sparc32 => &["sparc32_o1"],
        CallConvention::Sparc64 => &["sparc_o1"],
        // 68000 family, GCC: a 64-bit result in D0:D1, a pointer in A0.
        CallConvention::M68kGcc => &["m68k_d1", "m68k_a0"],
        // avr-gcc: a 32-bit result in r22-r25.
        CallConvention::AvrGcc => &["avr_w22"],
        // AAPCS32: a 64-bit integer result in r0 and r1.
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => &["arm_r1"],
        // Xtensa: a two-word result in the next register.
        CallConvention::XtensaCall0 | CallConvention::XtensaWindowed => &["xt_a3"],
        CallConvention::XtensaCall4 => &["xt_a7"],
        CallConvention::XtensaCall8 => &["xt_a11"],
        CallConvention::XtensaCall12 => &["xt_a15"],
        // MIPS: a two-register integer result in $v0 and $v1, a
        // floating-point one in $f0 (and $f2 for a pair on N32/N64).
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => &["mips32_r3", "mips32_f0"],
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => &["mips64_r3", "mips64_f0", "mips64_f2"],
        CallConvention::GoInternalArm64 => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
            "v12", "v13", "v14", "v15",
        ],
        CallConvention::GoInternalAmd64 => &[
            "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3",
            "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
            "xmm14",
        ],
        _ => &[],
    }
}

/// Name every read of a further result register after a call as that
/// call's result. Returns how many unknowns became results.
pub fn name_extra_results(function: &mut Function, side: Option<&GraphSideInfo>) -> u32 {
    name_extra_results_with_objc_arc(function, side, &BTreeMap::new(), None)
}

/// Whether the code of the function called, or its declaration, shows that the
/// floating-point register `var` holds no result behind `call`: the first one,
/// which it leaves as it was, or a later one, where it returns none or a single
/// number.
fn no_result(function: &Function, call: ValueId, var: VarId, callees: &dyn CalleeSource) -> bool {
    let Op::Call(site) = &function.value(call).op else {
        return false;
    };
    let (Some(convention), Target::Direct { address }) = (site.convention, site.target) else {
        return false;
    };
    let registers: &[&str] = match convention {
        CallConvention::SysvAmd64 => &["xmm0", "xmm1"],
        CallConvention::Aapcs64 => &["v0", "v1", "v2", "v3"],
        _ => return false,
    };
    let place = registers
        .iter()
        .position(|register| function.var_is(var, register));
    let Some(place) = place else {
        return false;
    };
    callees
        .vector_argument_reads(address, convention)
        .is_some_and(|reads| match reads.result {
            FloatResult::No if place == 0 => reads.kept,
            FloatResult::No => true,
            FloatResult::One(_) => place != 0,
            FloatResult::Two | FloatResult::Open => false,
        })
}

/// Whether nothing is known of `id`, or of a value that comes together in it.
fn is_unknown(function: &Function, id: ValueId) -> bool {
    const MOST: usize = 32;
    let mut seen: smallvec::SmallVec<[ValueId; 8]> = smallvec::smallvec![id];
    let mut next = 0;
    while let Some(&id) = seen.get(next).filter(|_| next < MOST) {
        next += 1;
        match &function.value(id).op {
            Op::Unknown { .. } => return true,
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs {
                    if !seen.contains(&input) {
                        seen.push(input);
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Take out of the floating-point operations of AArch64 each value that is not
/// known and that they only merge into (`emit_text::merged_register`), which is
/// not printed: it changes no more than the upper half of the result, and that
/// in a mode of the processor alone.
fn forget_merged(function: &mut Function) {
    let merged: IdMap<usize, usize> = function
        .intrinsics
        .iter()
        .enumerate()
        .filter_map(|(id, intrinsic)| {
            let IntrinsicDef::Effect { effect, reads, .. } = intrinsic else {
                return None;
            };
            let root = super::emit_text::merged_register(effect)?;
            let place = reads.iter().position(|&var| function.var_is(var, root))?;
            Some((id, place))
        })
        .collect();
    if merged.is_empty() {
        return;
    }
    let mut changed = false;
    for id in 0..function.values.len() {
        let Op::Intrinsic { name, args } = &function.values[id].op else {
            continue;
        };
        let place = merged.get(&(*name as usize)).copied();
        let Some((place, arg)) = place.and_then(|place| Some((place, *args.get(place)?))) else {
            continue;
        };
        if !is_unknown(function, arg) {
            continue;
        }
        let zero = Value {
            op: Op::constant(0),
            tainted: false,
            rule: None,
            ..function.value(arg).clone()
        };
        let new = function.values.len() as ValueId;
        function.values.push(zero);
        if let Op::Intrinsic { args, .. } = &mut function.values[id].op {
            args[place] = new;
        }
        changed = true;
    }
    if changed {
        function.recount();
    }
}

pub(super) fn name_extra_results_with_objc_arc(
    function: &mut Function,
    side: Option<&GraphSideInfo>,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
    callees: Option<&dyn CalleeSource>,
) -> u32 {
    // The outputs of 0.2.5 alone have the callees.
    if callees.is_some() {
        forget_merged(function);
    }
    let outputs: &[(u64, Vec<String>)] = side.map_or(&[], |side| &side.callee_outputs);
    // By call instruction: the call, its block and the registers it
    // returns results in after the first, those its code is seen to leave last.
    let mut calls: IdMap<InsnIx, (ValueId, usize, Vec<&str>, usize)> = IdMap::default();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let Some(convention) = site.convention else {
                continue;
            };
            let [instruction] = function.origins.members(value.origin) else {
                continue;
            };
            if site.darwin_stack_check(function).is_some()
                || function
                    .insns
                    .get(*instruction as usize)
                    .is_some_and(|insn| objc_arc_calls.contains_key(&insn.address))
            {
                continue;
            }
            let mut registers: Vec<&str> = extra_result_registers(convention).to_vec();
            let of_convention = registers.len();
            if let Target::Direct { address } = site.target
                && let Some((_, written)) = outputs.iter().find(|(callee, _)| *callee == address)
            {
                registers.extend(written.iter().map(String::as_str));
            }
            if registers.is_empty() {
                continue;
            }
            calls.insert(*instruction, (id, index, registers, of_convention));
        }
    }
    if calls.is_empty() {
        return 0;
    }
    let moved = side.is_some_and(|side| side.float_sites.moved_results);
    // Few functions have an unknown that comes this far.
    let read = std::cell::OnceCell::new();
    let unproven = side.map(|side| &side.second_registers);
    let mut not_proven = Vec::new();
    let mut named = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let Op::Unknown { var, cause } = value.op else {
            continue;
        };
        // An unknown that stands for several causes is not one call's.
        if function.origins.members(value.origin) != [cause] {
            continue;
        }
        let Some((call, block, registers, of_convention)) = calls.get(&cause) else {
            continue;
        };
        let whole = function
            .vars
            .get(usize::from(var))
            .is_some_and(|info| info.bits == value.bits && info.class == value.class);
        let result = registers
            .iter()
            .any(|register| function.var_is(var, register));
        // One that only a later call's candidate argument list holds is not
        // read by the function's code: the list ends at it.
        if !whole || !result || !read.get_or_init(|| really_read(function, moved))[id] {
            continue;
        }
        let left = || {
            registers[*of_convention..]
                .iter()
                .any(|register| function.var_is(var, register))
        };
        if callees.is_some_and(|callees| no_result(function, *call, var, callees)) && !left() {
            continue;
        }
        // The second register of the call may hold the caller's own
        // value (`second_registers`): named as before where only the
        // callee's code is not known, left unknown where the callee's
        // declaration has no second half.
        if let (Some(unproven), Some(insn)) = (unproven, function.insns.get(cause as usize)) {
            let undeclared = unproven.undeclared.binary_search(&insn.address).is_ok();
            if undeclared || unproven.unsettled.binary_search(&insn.address).is_ok() {
                not_proven.push(insn.address);
            }
            if undeclared {
                continue;
            }
        }
        named.push((id as ValueId, *call, *block, var));
    }
    not_proven.sort_unstable();
    not_proven.dedup();
    for address in not_proven {
        super::m68k_results::add_issue(function, IssueKind::SecondResultNotProven, address);
    }
    let mut count = 0;
    for (id, call, block, var) in named {
        count += u32::from(make_result(function, block, call, id, var));
    }
    if count > 0 {
        function.recount();
    }
    count
}

/// Promote any remaining `Op::Unknown` of an extra result register (such as
/// `ppc_f1` or `xmm0`) that is read through a settled call argument in `table`.
///
/// Before `calls::recover_with_objc_arc`, `site.args` still holds candidate
/// caller-saved registers so `really_read` intentionally skips them. Once
/// `table` settles each call's real arguments, any unknown extra result
/// reachable from a settled argument is genuinely read by the program.
pub(super) fn name_extra_results_from_table(
    function: &mut Function,
    side: Option<&GraphSideInfo>,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
    table: &CallTable,
) -> u32 {
    let outputs: &[(u64, Vec<String>)] = side.map_or(&[], |side| &side.callee_outputs);
    let mut calls: IdMap<InsnIx, (ValueId, usize, Vec<&str>)> = IdMap::default();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let Some(convention) = site.convention else {
                continue;
            };
            let [instruction] = function.origins.members(value.origin) else {
                continue;
            };
            if site.darwin_stack_check(function).is_some()
                || function
                    .insns
                    .get(*instruction as usize)
                    .is_some_and(|insn| objc_arc_calls.contains_key(&insn.address))
            {
                continue;
            }
            let mut registers: Vec<&str> = extra_result_registers(convention).to_vec();
            if let Target::Direct { address } = site.target
                && let Some((_, written)) = outputs.iter().find(|(callee, _)| *callee == address)
            {
                registers.extend(written.iter().map(String::as_str));
            }
            if registers.is_empty() {
                continue;
            }
            calls.insert(*instruction, (id, index, registers));
        }
    }
    if calls.is_empty() {
        return 0;
    }
    let count = function.values.len();
    let mut read = vec![false; count];
    let mut worklist: Vec<ValueId> = Vec::new();
    for call in &table.calls {
        for arg in &call.args {
            if let Some(slot) = read.get_mut(arg.value as usize)
                && !*slot
            {
                *slot = true;
                worklist.push(arg.value);
            }
        }
    }
    while let Some(id) = worklist.pop() {
        if let Some(value) = function.values.get(id as usize) {
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs {
                        if let Some(slot) = read.get_mut(input as usize)
                            && !*slot
                        {
                            *slot = true;
                            worklist.push(input);
                        }
                    }
                }
                Op::Call(_) => {}
                op => op.for_each_operand(|operand| {
                    if let Some(slot) = read.get_mut(operand as usize)
                        && !*slot
                    {
                        *slot = true;
                        worklist.push(operand);
                    }
                }),
            }
        }
    }
    let mut named = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let Op::Unknown { var, cause } = value.op else {
            continue;
        };
        if cause == InsnIx::MAX {
            continue;
        }
        let Some((call, block, registers)) = calls.get(&cause) else {
            continue;
        };
        let whole = function
            .vars
            .get(var as usize)
            .is_some_and(|info| info.bits == value.bits);
        let result = registers
            .iter()
            .any(|register| function.var_is(var, register));
        if !whole || !result || !read[id] {
            continue;
        }
        named.push((id as ValueId, *call, *block, var));
    }
    let mut promoted = 0;
    for (id, call, block, var) in named {
        promoted += u32::from(make_result(function, block, call, id, var));
    }
    if promoted > 0 {
        function.recount();
    }
    promoted
}

/// Which values something other than a call's candidate argument list
/// reads, directly or through phis. An argument the declaration of the
/// callee may read (`Arg::declared`) counts as read. `moved`: so does one
/// that holds what an earlier call left in another register
/// ([`moved_result`]).
pub(super) fn really_read(function: &Function, moved: bool) -> Vec<bool> {
    let taken = |arg: &Arg| !arg.declared.is_no() || moved && moved_result(function, arg);
    let count = function.values.len();
    let mut read = vec![false; count];
    // Phi inputs, propagated below.
    let mut phi_inputs: Vec<(ValueId, ValueId)> = Vec::new();
    let mark = |operand: ValueId, read: &mut Vec<bool>| {
        if let Some(slot) = read.get_mut(operand as usize) {
            *slot = true;
        }
    };
    for (id, value) in function.values.iter().enumerate() {
        match &value.op {
            Op::Phi { inputs, .. } => {
                phi_inputs.extend(inputs.iter().map(|&(_, input)| (id as ValueId, input)));
            }
            Op::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    mark(value, &mut read);
                }
                mark(site.mem, &mut read);
                for arg in site.args.iter().filter(|arg| taken(arg)) {
                    mark(arg.value, &mut read);
                }
            }
            op => op.for_each_operand(|operand| mark(operand, &mut read)),
        }
    }
    for block in &function.blocks {
        match &block.term {
            // Not its `words`: those are loads of the caller's frame, and what
            // the function wrote there is read by the store.
            Terminator::TailCall { site, values, .. } => {
                if let Target::Indirect { value } = site.target {
                    mark(value, &mut read);
                }
                for arg in site.args.iter().filter(|arg| taken(arg)) {
                    mark(arg.value, &mut read);
                }
                for &(_, value) in values {
                    mark(value, &mut read);
                }
            }
            // The pair-results layer observes the second integer return
            // register at a return without reading it for the text: what
            // a call left there is not made that call's further result
            // for it (`pair_results::settle` shows no such value).
            term @ Terminator::Return { values, .. } => {
                let mut second: Vec<ValueId> = values
                    .iter()
                    .filter(|(loc, _)| matches!(loc, RetLoc::Second(_)))
                    .map(|&(_, value)| value)
                    .collect();
                term.for_each_operand(|operand| {
                    match second.iter().position(|&value| value == operand) {
                        Some(at) => {
                            second.swap_remove(at);
                        }
                        None => mark(operand, &mut read),
                    }
                });
            }
            term => term.for_each_operand(|operand| mark(operand, &mut read)),
        }
    }
    // A phi something reads reads its inputs.
    let mut changed = true;
    while changed {
        changed = false;
        for &(phi, input) in &phi_inputs {
            if read[phi as usize] && !read[input as usize] {
                read[input as usize] = true;
                changed = true;
            }
        }
    }
    read
}

/// The most joined values [`moved_result`] looks at.
const MAX_MOVED: usize = 16;

/// Whether an argument register holds what an earlier call left in another
/// register, on every path that did not give it a value of the function's
/// own: an instruction moved it there (`movapd xmm1, xmm0` between
/// `pow(x, y)` and `f(z, w)`), so the function reads the register the call
/// returned it in. What a call left in the argument register itself was
/// put there by nobody.
fn moved_result(function: &Function, arg: &Arg) -> bool {
    let ArgLoc::Register(register) = arg.loc;
    match function.value(arg.value).op {
        // A join is no write itself: its inputs decide.
        Op::Phi { .. } => {}
        Op::Unknown { var, .. } => return arg.written && var != register,
        _ => return false,
    }
    let mut seen: smallvec::SmallVec<[ValueId; MAX_MOVED]> = smallvec::SmallVec::new();
    let mut work: smallvec::SmallVec<[ValueId; MAX_MOVED]> = smallvec::smallvec![arg.value];
    let mut moved = false;
    while let Some(id) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        if seen.len() == MAX_MOVED {
            return false;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Unknown { var, .. } if *var == register => return false,
            Op::Unknown { .. } => moved = true,
            Op::LiveIn(var) if *var == register => return false,
            Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, input)| input)),
            _ => {}
        }
    }
    moved
}

/// Turn the unknown `id` of register `var` into a result of `call` in
/// `block`, placed after the call and its other results.
pub(super) fn make_result(
    function: &mut Function,
    block: usize,
    call: ValueId,
    id: ValueId,
    var: VarId,
) -> bool {
    let body = &mut function.blocks[block].body;
    let Some(mut at) = body.iter().position(|&value| value == call) else {
        return false;
    };
    at += 1;
    while at < body.len()
        && matches!(&function.values[body[at] as usize].op,
            Op::CallResult { call: of, .. } | Op::Result { of, .. } if *of == call)
    {
        at += 1;
    }
    body.insert(at, id);
    let value = &mut function.values[id as usize];
    value.op = Op::CallResult {
        call,
        // A result after the first: the call's own value is the result
        // in its convention's return register.
        loc: RetLoc::Live(var),
    };
    value.basis = Basis::Assumed;
    true
}

#[cfg(test)]
#[path = "call_results_tests.rs"]
mod tests;
