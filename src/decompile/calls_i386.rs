//! Arguments of a 32-bit x86 Windows call (`CallConvention::I386`, IR
//! schema 49; see `crate::x86_32_abi`).
//!
//! The register arguments are the convention's (ECX for `__thiscall`, ECX
//! and EDX for `__fastcall`). The stack arguments are the words at the
//! stack pointer of the call: the values the last stores to those slots
//! before the call wrote (the pushes that set the call up). When the call's
//! evidence fixes how many words it passes, exactly those are shown, and a
//! word whose store is not found makes the argument list incomplete;
//! without it, the stored words from the stack pointer up are shown as a
//! guess.
//!
//! A function that ends in `jmp [slot]` through an import's slot, with the
//! stack pointer where it was at entry, hands its caller's frame to the
//! import: [`import_tail_calls`]. The import reads its arguments where the
//! function has its own, and returns to the function's caller.
//!
//! A word can also be what an earlier call left there, or four bytes the
//! function pushed to get stack ([`mark_leftovers`]).

use std::collections::BTreeSet;

use crate::ir::{
    BinaryOp, CallConvention, Effect, I386Basis, I386Call, I386Kind, X86Implicit, X86Repeat,
};
use crate::ssa::Variable;
use crate::x86_32_abi::import_evidence;

use super::super::abi::{DataModel, ParamKind};
use super::super::emit::writes_memory;
use super::super::hir::{
    Arg, ArgLoc, Assumption, AssumptionKind, CallSite, Class, Declared, Function, IntrinsicDef,
    Issue, IssueKind, Op, RetLoc, Target, Terminator, Value, ValueId, VarId,
};
use super::super::origin::{AssumptionId, Basis, InsnIx};
use super::super::protos;
use super::super::structure_tail::joined_entry_offset_32;
use super::super::summary::MAX_STACK_PARAMETERS;
use super::{
    ArgPlace, CallTable, Confidence, Frame, MAX_STACK_ARGUMENTS, MAX_STORE_WALK, RecoveredArg,
    RecoveredCall, Source, entry_stack_offset, entry_value, narrow_argument, register,
    unnamed_may_change,
};

/// Most stack words one call with a fixed count shows.
const MAX_STACK_WORDS: usize = 64;

/// The words of the stack the tail call with this `site` hands on.
pub(super) fn handed_words<'a>(function: &'a Function, site: &CallSite) -> &'a [ValueId] {
    let words = function.blocks.iter().find_map(|block| match &block.term {
        Terminator::TailCall {
            site: known, words, ..
        } if std::ptr::eq(&**known, site) => Some(&**words),
        _ => None,
    });
    words.unwrap_or_default()
}

/// `words` are those of a tail call ([`handed_words`]), and empty for any other
/// call.
pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    words: &[ValueId],
    frame: Option<&Frame>,
    call: I386Call,
    calls_at: &BTreeSet<InsnIx>,
) -> (Vec<RecoveredArg>, Source) {
    let source = match (call.basis, call.stack_words) {
        (I386Basis::ImportPrototype, Some(_)) => Source::Prototype,
        (_, Some(_)) => Source::Summary,
        (_, None) => Source::Heuristic,
    };
    let confidence = match call.basis {
        I386Basis::CallerCleanup | I386Basis::CalleeReturns => Confidence::Medium,
        _ => Confidence::High,
    };
    let mut args = Vec::new();
    for root in call
        .kind
        .argument_registers()
        .iter()
        .copied()
        .chain(call.extra_register_names())
    {
        let Some(var) = register(function, root) else {
            return (args, source);
        };
        let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
        else {
            return (args, source);
        };
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            value: narrow_argument(function, arg.value, calls_at),
            confidence,
            float: None,
        });
    }
    let wanted = match call.stack_words {
        Some(words) => usize::from(words).min(MAX_STACK_WORDS),
        None => MAX_STACK_ARGUMENTS,
    };
    if wanted == 0 {
        return (args, source);
    }
    if !words.is_empty() {
        // A tail call: the words are the ones the jump leaves in place.
        args.extend(
            words
                .iter()
                .enumerate()
                .map(|(index, &value)| RecoveredArg {
                    unknown: false,
                    place: ArgPlace::Stack {
                        offset: (4 * index) as u32,
                    },
                    value,
                    confidence,
                    float: None,
                }),
        );
        return (args, source);
    }
    let Some(frame) = frame else {
        return (args, source);
    };
    let Some(sp_arg_val) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .map(|arg| arg.value)
    else {
        return (args, source);
    };
    // Express stack addresses either relative to entry `esp` (normal functions)
    // or relative to the common aligned stack base (MSVC `and esp, -8/-16`
    // dynamic stack-alignment frames where `sp_at_call` is `(esp - c) & ~7 - d`).
    let entry_sp_at_call = entry_stack_offset(function, sp_arg_val, frame.sp);
    let aligned_sp_base = entry_sp_at_call
        .is_none()
        .then(|| split_base_offset(function, sp_arg_val));
    let relative_to_call = |addr: ValueId| -> Option<i64> {
        if let Some(sp_at_call) = entry_sp_at_call {
            return entry_stack_offset(function, addr, frame.sp)
                .map(|off| off.wrapping_sub(sp_at_call));
        }
        let (sp_base, sp_disp) = aligned_sp_base?;
        let (addr_base, addr_disp) = split_base_offset(function, addr);
        (addr_base == sp_base).then(|| addr_disp.wrapping_sub(sp_disp))
    };
    // The last store to each word before the call. The walk ends at the
    // previous call, at a join, or at anything else that is not a store.
    // A store that writes part of a word not yet found leaves that word
    // unknown.
    #[derive(Clone, Copy)]
    enum Slot {
        Open,
        Found(ValueId),
        /// Covered by a preceding wider (8- or 16-byte) aligned stack store
        /// such as `fstp qword ptr [esp]` or `movsd [esp], xmm0`.
        Covered,
        Blocked,
    }
    let mut slots = vec![Slot::Open; wanted];
    let mut memory = site.mem;
    let mut phi_mem: Option<ValueId> = None;
    for _ in 0..MAX_STORE_WALK {
        if slots.iter().all(|s| !matches!(s, Slot::Open)) {
            break;
        }
        if let Some(store) = string_store(function, memory, frame.sp) {
            // `rep movsd` into an argument that is a structure: its words
            // are not what an earlier store left there.
            let Some((offset, bytes)) = store.bytes else {
                break;
            };
            let Some(sp_at_call) = entry_sp_at_call else {
                break;
            };
            let relative = offset.wrapping_sub(sp_at_call);
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = 4 * slot as i64;
                if matches!(found, Slot::Open) && relative < start + 4 && relative + bytes > start {
                    *found = Slot::Blocked;
                }
            }
            memory = store.before;
            continue;
        }
        match function.values.get(memory as usize).map(|value| &value.op) {
            Some(Op::Store { mem_in, addr, v }) => {
                if let Some(relative) = relative_to_call(*addr) {
                    let bytes = i64::from(function.value(*v).bits.div_ceil(8));
                    let aligned_wide =
                        matches!(bytes, 4 | 8 | 16) && relative >= 0 && relative % 4 == 0;
                    for (slot, found) in slots.iter_mut().enumerate() {
                        let start = 4 * slot as i64;
                        if !matches!(found, Slot::Open)
                            || relative >= start + 4
                            || relative + bytes <= start
                        {
                            continue;
                        }
                        if aligned_wide && relative == start {
                            *found = Slot::Found(*v);
                        } else if aligned_wide && relative < start && start + 4 <= relative + bytes
                        {
                            *found = Slot::Covered;
                        } else {
                            *found = Slot::Blocked;
                        }
                    }
                } else if call.stack_words.is_some()
                    && may_alias_outgoing_stack(function, *addr, frame.sp)
                {
                    // Only stop when the unknown store's address could derive
                    // from the current stack frame; heap/object/global writes
                    // scheduled between `push` and `call` cannot overwrite
                    // freshly pushed outgoing arguments.
                    break;
                }
                memory = *mem_in;
            }
            Some(Op::CallResult {
                call: prev_call, ..
            }) => {
                // Arguments for an outer call are sometimes pushed before an
                // interleaved inner call (`push arg2; call helper; push eax; call foo`).
                // Only look past `prev_call` for slots strictly above `prev_call`'s
                // outgoing frame (above `prev_rel + prev_pops`), which `prev_call`
                // cannot overwrite as its own stack frame.
                let Some(Op::Call(prev_site)) =
                    function.values.get(*prev_call as usize).map(|v| &v.op)
                else {
                    break;
                };
                let Some(prev_rel) = prev_site
                    .args
                    .iter()
                    .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
                    .and_then(|arg| relative_to_call(arg.value))
                else {
                    break;
                };
                let prev_pops = match prev_site.convention {
                    Some(CallConvention::I386(c)) => i64::from(c.callee_pops),
                    _ => 0,
                };
                let prev_floor = prev_rel + prev_pops;
                for (slot, found) in slots.iter_mut().enumerate() {
                    let slot_rel = 4 * slot as i64;
                    if matches!(found, Slot::Open) && slot_rel < prev_floor {
                        *found = Slot::Blocked;
                    }
                }
                memory = prev_site.mem;
            }
            Some(Op::Phi { .. }) => {
                phi_mem = Some(memory);
                break;
            }
            _ => break,
        }
    }
    // If an `if/else` diamond sits between an earlier `push` and the `call`,
    // check whether every Phi predecessor agrees on the same pushed ValueId
    // for any remaining open slot.
    if let Some(phi_id) = phi_mem
        && slots.iter().any(|s| matches!(s, Slot::Open))
        && let Some(Op::Phi { inputs, .. }) = function.values.get(phi_id as usize).map(|v| &v.op)
        && !inputs.is_empty()
        && inputs.len() <= 8
    {
        for (slot_idx, found) in slots.iter_mut().enumerate() {
            if !matches!(found, Slot::Open) {
                continue;
            }
            let target_rel = 4 * slot_idx as i64;
            let mut agreed: Option<ValueId> = None;
            let mut ok = true;
            for &(_, pred_mem) in inputs {
                let mut cur = pred_mem;
                let mut hit: Option<ValueId> = None;
                for _ in 0..24 {
                    match function.values.get(cur as usize).map(|v| &v.op) {
                        Some(Op::Store { mem_in, addr, v }) => {
                            if let Some(rel) = relative_to_call(*addr) {
                                let bytes = i64::from(function.value(*v).bits.div_ceil(8));
                                if rel == target_rel && bytes == 4 {
                                    hit = Some(*v);
                                    break;
                                }
                                if rel < target_rel + 4 && rel + bytes > target_rel {
                                    break;
                                }
                            } else if may_alias_outgoing_stack(function, *addr, frame.sp) {
                                break;
                            }
                            cur = *mem_in;
                        }
                        _ => break,
                    }
                }
                match (agreed, hit) {
                    (None, Some(v)) => agreed = Some(v),
                    (Some(a), Some(b)) if a == b => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && let Some(v) = agreed {
                *found = Slot::Found(v);
            }
        }
    }
    let confidence = match call.stack_words {
        Some(_) => confidence,
        None => Confidence::Low,
    };
    for (index, slot) in slots.iter().enumerate() {
        match *slot {
            Slot::Found(value) => {
                // Without a fixed count only words no load reads back are shown.
                if call.stack_words.is_none()
                    && entry_sp_at_call
                        .is_none_or(|sp| !frame.is_outgoing(sp + 4 * index as i64, 4))
                {
                    break;
                }
                args.push(RecoveredArg {
                    unknown: false,
                    place: ArgPlace::Stack {
                        offset: (4 * index) as u32,
                    },
                    value,
                    confidence,
                    float: None,
                });
            }
            Slot::Covered => continue,
            Slot::Open | Slot::Blocked => break,
        }
    }
    (args, source)
}

/// Strip constant `Add`/`Sub` displacements from `id` to recover `(base_id, disp)`.
/// Allows comparing stack addresses in dynamic-alignment frames (`(esp - c) & ~7 - d`).
fn split_base_offset(function: &Function, mut id: ValueId) -> (ValueId, i64) {
    let mut disp: i64 = 0;
    for _ in 0..8 {
        let Some(val) = function.values.get(id as usize) else {
            break;
        };
        match val.op {
            Op::Bin(crate::ir::BinaryOp::Add, a, b) => {
                if let Some(Op::Const(c)) = function.values.get(b as usize).map(|v| &v.op) {
                    disp = disp.wrapping_add(i64::from(c.get() as u32 as i32));
                    id = a;
                    continue;
                }
                if let Some(Op::Const(c)) = function.values.get(a as usize).map(|v| &v.op) {
                    disp = disp.wrapping_add(i64::from(c.get() as u32 as i32));
                    id = b;
                    continue;
                }
                break;
            }
            Op::Bin(crate::ir::BinaryOp::Subtract, a, b) => {
                if let Some(Op::Const(c)) = function.values.get(b as usize).map(|v| &v.op) {
                    disp = disp.wrapping_sub(i64::from(c.get() as u32 as i32));
                    id = a;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    (id, disp)
}

/// Whether `addr` could possibly alias the current function's outgoing stack
/// arguments (`[esp_at_call ..]`). Global constants, pointers loaded from
/// memory, call results, and non-stack incoming registers (`ecx`/`esi`/`edi`/
/// `eax`/`edx`) point outside the caller's newly pushed outgoing argument area.
fn may_alias_outgoing_stack(function: &Function, addr: ValueId, sp: VarId) -> bool {
    let mut stack = vec![(addr, 0u8)];
    let mut visited = 0u8;
    while let Some((id, depth)) = stack.pop() {
        if depth > 12 || visited > 32 {
            return true;
        }
        visited += 1;
        let Some(val) = function.values.get(id as usize) else {
            return true;
        };
        match &val.op {
            Op::Const(_)
            | Op::Load { .. }
            | Op::Result { .. }
            | Op::Call { .. }
            | Op::CallResult { .. } => {}
            Op::LiveIn(var) => {
                if *var == sp || function.var_is(*var, "ebp") || function.var_is(*var, "esp") {
                    return true;
                }
            }
            Op::Bin(_, a, b) => {
                stack.push((*a, depth + 1));
                stack.push((*b, depth + 1));
            }
            Op::Ext { v, .. } | Op::Extract { v, .. } => {
                stack.push((*v, depth + 1));
            }
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter().take(6) {
                    stack.push((input, depth + 1));
                }
            }
            Op::Select { t, f, .. } => {
                stack.push((*t, depth + 1));
                stack.push((*f, depth + 1));
            }
            _ => return true,
        }
    }
    false
}

/// What a string instruction stores.
struct StringStore {
    /// The memory before it.
    before: ValueId,
    /// The offset of its first byte from the stack pointer at entry and the
    /// number of bytes. `None` where the start, the count or the direction
    /// is not known: any byte may then have changed.
    bytes: Option<(i64, i64)>,
}

/// The string instruction that left the memory `memory`.
fn string_store(function: &Function, memory: ValueId, sp: VarId) -> Option<StringStore> {
    let op = |value: ValueId| function.values.get(value as usize).map(|value| &value.op);
    let intrinsic = match op(memory)? {
        Op::Result { of, .. } => op(*of)?,
        other => other,
    };
    let Op::Intrinsic { name, args } = intrinsic else {
        return None;
    };
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let Effect::X86String {
        op: operation,
        element_bits,
        repeat,
        ia32: true,
    } = effect.as_ref()
    else {
        return None;
    };
    if !operation.writes_memory() {
        return None;
    }
    let read = |variable: &Variable| {
        let is_it = |var: &VarId| {
            function
                .vars
                .get(usize::from(*var))
                .is_some_and(|var| var.variable == *variable)
        };
        let index = reads.iter().position(is_it)?;
        args.get(index).copied()
    };
    let register = |register: X86Implicit| {
        read(&Variable::Register {
            root: register.root(true).to_owned(),
        })
    };
    let bytes = || {
        let start = entry_stack_offset(function, register(X86Implicit::Di)?, sp)?;
        let count = match repeat {
            X86Repeat::None => 1,
            _ => match op(register(X86Implicit::C)?)? {
                Op::Const(count) => i64::try_from(count.get()).ok()?,
                _ => return None,
            },
        };
        // The convention has the flag clear at entry, and only `std` and
        // `popf` set it.
        let is_upward = match op(read(&Variable::DirectionFlag)?)? {
            Op::Const(flag) => flag.get() == 0,
            Op::LiveIn(_) => true,
            _ => false,
        };
        let bytes = count.checked_mul(i64::from(*element_bits / 8))?;
        is_upward.then_some((start, bytes))
    };
    Some(StringStore {
        before: read(&Variable::Memory)?,
        bytes: bytes(),
    })
}

/// Mark as a guess each stack argument that is what EAX, ECX or EDX held
/// at the entry of the function, where the callee is not known to read the
/// word (from 0.2.5). `push ecx` in front of `push 1; call f; add esp, 8`
/// may be an argument the callee has no use for, or four bytes of stack:
/// the text shows `/*?*/ ecx`, and the register is no parameter for it
/// ([`only_a_leftover`]). A value the function has computed stays as it is: it was
/// computed to be passed.
///
/// ECX in front of the EDX of a callee that reads EDX alone
/// ([`I386Call::edx_alone`]) is a guess whatever it holds, as on x86-64 a
/// register before the last one the callee reads: it has its place in the
/// list for EDX's sake.
pub(in crate::decompile) fn mark_leftovers(function: &Function, table: &mut CallTable) {
    let volatile = ["eax", "ecx", "edx"].map(|root| register(function, root));
    for call in &mut table.calls {
        let Some(CallConvention::I386(convention)) = call.convention else {
            continue;
        };
        for arg in &mut call.args {
            let guess = match arg.place {
                ArgPlace::Stack { offset } => {
                    matches!(function.value(arg.value).op, Op::LiveIn(var)
                        if volatile.contains(&Some(var)))
                        && !convention.reads_word(offset / 4)
                }
                ArgPlace::Register(var) => convention.edx_alone && volatile[1] == Some(var),
            };
            if guess {
                arg.confidence = Confidence::Low;
            }
        }
    }
}

/// Show the low bits alone of an argument of which the function wrote no
/// more, where the rest is what EAX, ECX or EDX held at its entry and `own`,
/// the function's own convention, does not take that register (from 0.2.5).
/// `mov cx, [eax]; push ecx; call f` passes a 16-bit value: a compiler
/// leaves the upper bits of a narrower argument as they are. The text shows
/// the value and, in a comment, where the upper bits come from. A function
/// that takes the register may have meant them, and keeps the whole
/// expression.
pub(in crate::decompile) fn narrow_leftovers(
    function: &Function,
    table: &mut CallTable,
    own: Option<CallConvention>,
) {
    let taken: &[&str] = match own {
        Some(CallConvention::I386(own)) => own.kind.argument_registers(),
        _ => return,
    };
    let left: Vec<VarId> = ["eax", "ecx", "edx"]
        .into_iter()
        .filter(|root| !taken.contains(root))
        .filter_map(|root| register(function, root))
        .collect();
    for call in &mut table.calls {
        if !matches!(call.convention, Some(CallConvention::I386(_))) {
            continue;
        }
        for arg in &mut call.args {
            if let Op::Insert { lo: 0, into, v } = function.value(arg.value).op
                && let Op::LiveIn(var) = function.value(into).op
                && left.contains(&var)
                && function.value(v).class == Class::Int
            {
                arg.value = v;
                call.narrowed.push((arg.place, var));
            }
        }
    }
}

/// Whether the call `id` shows `operand` only as arguments [`mark_leftovers`]
/// marked: it then does not read the register. Before 0.2.5 a stack argument
/// of a call with a fixed count was never a guess.
pub(in crate::decompile) fn only_a_leftover(
    function: &Function,
    id: ValueId,
    call: &RecoveredCall,
    operand: ValueId,
) -> bool {
    let Some(CallConvention::I386(convention)) = call.convention else {
        return false;
    };
    let called = matches!(&function.value(id).op,
        Op::Call(site) if matches!(site.target, Target::Indirect { value } if value == operand));
    let mut shown = call
        .args
        .iter()
        .filter(|arg| arg.value == operand)
        .peekable();
    convention.stack_words.is_some()
        && !called
        && shown.peek().is_some()
        && shown.all(|arg| {
            arg.confidence == Confidence::Low
                && (convention.edx_alone || matches!(arg.place, ArgPlace::Stack { .. }))
        })
}

/// The calls of a recovered table whose fixed argument count is not all
/// shown, by instruction address, with the reason the function is partial
/// for it: an argument the call passes is not in the text.
pub(in crate::decompile) fn unlocated(
    function: &Function,
    table: &super::CallTable,
) -> Vec<(u64, String)> {
    table
        .calls
        .iter()
        .filter(|call| incomplete(function, call.convention, &call.args))
        .filter_map(|call| {
            let address = function.insns.get(call.instruction as usize)?.address;
            Some((
                address,
                "32-bit call arguments are not all located: a stack word the call passes is not shown"
                    .to_owned(),
            ))
        })
        .collect()
}

/// Whether a call with a fixed number of arguments shows fewer stack words
/// (accounting for wider 8- or 16-byte stack stores like `double`/`__m128`).
pub(super) fn incomplete(
    function: &Function,
    convention: Option<CallConvention>,
    args: &[RecoveredArg],
) -> bool {
    match convention {
        Some(CallConvention::I386(call)) => call.stack_words.is_some_and(|words| {
            let shown_words: usize = args
                .iter()
                .map(|arg| match arg.place {
                    ArgPlace::Stack { .. } => usize::from(
                        function
                            .values
                            .get(arg.value as usize)
                            .map_or(1, |v| v.bits.div_ceil(32).max(1)),
                    ),
                    _ => 1,
                })
                .sum();
            shown_words
                < call.kind.argument_registers().len() + usize::from(words).min(MAX_STACK_WORDS)
        }),
        _ => false,
    }
}

/// The convention of an import a function jumps to, with the number of
/// words it takes from the stack, or why they are not known.
fn tail_convention(function: &Function, import: u32) -> Result<I386Call, String> {
    let target = &function
        .imports
        .get(import as usize)
        .ok_or("the import is not in the function's table")?
        .target;
    let evidence = import_evidence(target)?;
    // A kind names the registers a call passes. One dword of a `__fastcall`
    // is in ECX, as a `this` is, and without any it passes none.
    let kind = match (evidence.kind, evidence.registers.count_ones()) {
        (I386Kind::Fastcall, 0) => I386Kind::Cdecl,
        (I386Kind::Fastcall, 1) => I386Kind::Thiscall,
        (kind, _) => kind,
    };
    match evidence.words {
        Some(words) if usize::from(words) <= MAX_STACK_WORDS => Ok(I386Call {
            kind,
            callee_pops: evidence.pops,
            stack_words: Some(words),
            basis: evidence.basis,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
        }),
        Some(words) => Err(format!("it takes {words} words")),
        None => Err("its declaration does not fix their number".to_owned()),
    }
}

/// Whether `value` is computed from the stack pointer the function was
/// entered with. A pointer that was stored and loaded again is not followed.
fn of_the_stack(function: &Function, value: ValueId, sp: VarId) -> bool {
    let mut seen = BTreeSet::new();
    let mut work = vec![value];
    while let Some(id) = work.pop() {
        if !seen.insert(id) {
            continue;
        }
        let value = function.value(id);
        match &value.op {
            Op::LiveIn(var) if *var == sp => return true,
            Op::Load { .. } | Op::Store { .. } | Op::Call(_) => {}
            // What memory holds is no address, whatever was stored to.
            _ if value.class == Class::Mem => {}
            op => op.for_each_operand(|operand| work.push(operand)),
        }
    }
    false
}

/// Whether the function may have written its return address, the word on top
/// of the stack at its entry, on a way to the end of block `index`: a jump
/// from there then returns to another place (`mov dword ptr [esp], L; jmp
/// [slot]` goes on at `L`). A store through a pointer that is not computed
/// from the stack pointer is taken to write what the pointer is for.
fn may_replace_return_address(function: &Function, index: usize, sp: VarId) -> bool {
    let writes = |id: ValueId| match &function.value(id).op {
        Op::Store { addr, v, .. } => match joined_entry_offset_32(function, *addr, sp) {
            Some(offset) => {
                let bytes = i128::from(function.value(*v).bits.div_ceil(8));
                offset < 4 && offset + bytes > 0
            }
            None => of_the_stack(function, *addr, sp),
        },
        Op::Intrinsic { args, .. } if writes_memory(function, id) => {
            match string_store(function, id, sp).and_then(|store| store.bytes) {
                Some((start, bytes)) => start < 4 && start.saturating_add(bytes) > 0,
                // How much any other operation writes is not known here.
                None => args.iter().any(|&arg| of_the_stack(function, arg, sp)),
            }
        }
        _ => false,
    };
    let mut seen = vec![false; function.blocks.len()];
    let mut work = vec![index];
    while let Some(index) = work.pop() {
        if std::mem::replace(&mut seen[index], true) {
            continue;
        }
        let block = &function.blocks[index];
        if block.body.iter().any(|&id| writes(id)) {
            return true;
        }
        work.extend(block.preds.iter().map(|&pred| pred as usize));
    }
    false
}

/// Turn the jumps of a 32-bit Windows function through an import's slot
/// (`jmp [slot]`, `jmp eax` after a load of it) into the tail calls they
/// are, where the stack pointer is the one the function was entered with and
/// nothing on the way may have written the word it points to. The return
/// address is then on top of the stack, so the import takes the words above
/// it as its arguments and returns to the function's caller.
///
/// The slot and its import are observed. The number of words comes from the
/// name's decoration or the import's declaration; without either the call
/// has no argument list and keeps the function partial
/// ([`unknown_tail_arguments`]). Returns how many jumps changed.
pub(in crate::decompile) fn import_tail_calls(function: &mut Function) -> u32 {
    let mut converted = 0;
    // The variables the builder named: a conversion names more, whose values
    // the other jumps do not list.
    let built = function.vars.len();
    for index in 0..function.blocks.len() {
        let block = &function.blocks[index];
        let Some(last) = (block.first_insn + block.insn_count)
            .checked_sub(1)
            .filter(|_| block.insn_count > 0)
        else {
            continue;
        };
        let Some(insn) = function.insns.get(last as usize) else {
            continue;
        };
        let address = insn.address;
        let (
            Some(import),
            Terminator::IndirectJump {
                target,
                targets,
                values,
            },
        ) = (insn.import, &block.term)
        else {
            continue;
        };
        if !targets.is_empty() {
            continue;
        }
        let (target, values) = (*target, values.clone());
        let Some(mem) = values.iter().find_map(|&(loc, value)| match loc {
            RetLoc::Memory(_) => Some(value),
            _ => None,
        }) else {
            continue;
        };
        // What a register holds at the jump: its value there, or for one the
        // function never names the value at entry, unless something on the way
        // may have changed it.
        let named = |function: &Function, root: &str| {
            register(function, root).is_some_and(|var| usize::from(var) < built)
        };
        let kept = !unnamed_may_change(function, index);
        let held = |function: &mut Function, root: &str| {
            let known = named(function, root);
            let (var, entry) = entry_value(
                function,
                Variable::Register { root: root.into() },
                32,
                Class::Int,
            );
            let value = match known {
                true => values
                    .iter()
                    .find(|(loc, _)| loc.var() == var)
                    .map(|&(_, value)| value),
                false => kept.then_some(entry),
            };
            (var, value, entry)
        };
        let (sp, Some(at_jump), sp_entry) = held(function, "esp") else {
            continue;
        };
        if joined_entry_offset_32(function, at_jump, sp) != Some(0)
            || may_replace_return_address(function, index, sp)
        {
            continue;
        }
        let call = tail_convention(function, import).ok();
        let argument = |loc, value, written| Arg {
            loc: ArgLoc::Register(loc),
            value,
            written,
            spare: false,
            pointer: false,
            declared: Declared::No,
        };
        let mut args = vec![argument(sp, at_jump, false)];
        let mut complete = true;
        for root in call.map_or(&[][..], |call| call.kind.argument_registers()) {
            match held(function, root) {
                (var, Some(value), entry) => args.push(argument(var, value, value != entry)),
                _ => complete = false,
            }
        }
        if !complete {
            continue;
        }
        let origin = function.origins.single(last);
        let mut add = |op: Op, body: bool| -> ValueId {
            function.values.push(Value {
                op,
                bits: 32,
                class: Class::Int,
                origin,
                basis: Basis::Derived,
                uses: 0,
                tainted: false,
                rule: None,
            });
            let id = (function.values.len() - 1) as ValueId;
            if body {
                function.blocks[index].body.push(id);
            }
            id
        };
        let words: Box<[ValueId]> = (0..call.and_then(|call| call.stack_words).unwrap_or(0))
            .map(|word| {
                let offset = add(Op::constant(4 + 4 * u128::from(word)), false);
                let addr = add(Op::Bin(BinaryOp::Add, sp_entry, offset), true);
                add(Op::Load { mem, addr }, true)
            })
            .collect();
        let convention = call.map(CallConvention::I386);
        let kept_by = CallConvention::I386(call.unwrap_or(I386Call {
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: None,
            basis: I386Basis::ImportPrototype,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
        }));
        let preserved = values
            .iter()
            .filter_map(|&(loc, value)| match loc {
                RetLoc::Memory(_) => Some((loc, value)),
                _ => {
                    let var = loc.var();
                    let kept = matches!(
                        function.vars.get(usize::from(var)).map(|var| &var.variable),
                        Some(Variable::Register { root }) if kept_by.preserves_register(root)
                    );
                    kept.then_some((RetLoc::Preserved(var), value))
                }
            })
            .collect();
        let assumption = convention.map(|convention| {
            let kind = AssumptionKind::CallAbi { convention };
            match function.assumptions.iter().find(|known| known.kind == kind) {
                Some(known) => known.id,
                None => {
                    let id = function.assumptions.len() as AssumptionId;
                    function.assumptions.push(Assumption { id, kind });
                    id
                }
            }
        });
        function.blocks[index].term = Terminator::TailCall {
            site: Box::new(CallSite {
                target: Target::Indirect { value: target },
                convention,
                args,
                mem,
                link_address: None,
                assumption,
            }),
            values: preserved,
            words,
        };
        function.issues.retain(|issue| {
            !(matches!(
                issue.kind,
                IssueKind::UnresolvedContinuation | IssueKind::MissingSuccessor
            ) && issue.address == Some(address))
        });
        if convention.is_some() && !function.has_issue(IssueKind::InferredCallAbi) {
            function.issues.push(Issue {
                kind: IssueKind::InferredCallAbi,
                address: None,
            });
            function
                .issues
                .sort_by_key(|issue| (issue.kind, issue.address));
        }
        converted += 1;
    }
    if converted > 0 {
        function.recount();
    }
    converted
}

/// Whether `call` is a tail call of [`import_tail_calls`] whose import takes
/// no argument at all: its empty list is the whole one.
pub(in crate::decompile) fn takes_nothing(call: &RecoveredCall) -> bool {
    call.import.is_some()
        && matches!(call.convention, Some(CallConvention::I386(convention))
            if convention.stack_words == Some(0)
                && convention.kind.argument_registers().is_empty())
}

/// What the declaration of the import `import` says of its values that the
/// text does not show: the header gives the result of a tail call as the 32
/// bits of EAX, and the arguments as the words they fill.
fn unshown_values(function: &Function, import: u32) -> Option<&'static str> {
    let target = &function.imports.get(import as usize)?.target;
    let name = target.name.as_ref()?.text.as_str();
    let prototype = protos::lookup(
        protos::Family::Windows,
        Some(&target.library.text),
        name.strip_prefix("__imp_").unwrap_or(name),
    )?
    .prototype;
    // `results_i386` says it of the calls, from the same table.
    if let Some(returns) = crate::x86_32_results::declared(prototype.return_type()).returns() {
        return Some(returns);
    }
    let floating = |kind| matches!(kind, ParamKind::Float { .. } | ParamKind::LongDouble);
    let mut arguments = prototype.param_kinds(DataModel::Ilp32).into_iter();
    arguments
        .any(floating)
        .then_some("takes a floating-point argument")
}

/// The tail calls [`import_tail_calls`] made, each with the address of its
/// jump and the import.
fn import_tails(function: &Function) -> impl Iterator<Item = (u64, u32, &CallSite)> {
    function.blocks.iter().filter_map(|block| {
        let Terminator::TailCall { site, .. } = &block.term else {
            return None;
        };
        let last = (block.first_insn + block.insn_count).checked_sub(1)?;
        let insn = function.insns.get(last as usize)?;
        Some((insn.address, insn.import?, &**site))
    })
}

/// What the text does not show of the tail calls [`import_tail_calls`] made,
/// by instruction address: the reasons the function is partial for them.
pub(in crate::decompile) fn unknown_tail_arguments(function: &Function) -> Vec<(u64, String)> {
    let mut reasons = Vec::new();
    for (address, import, site) in import_tails(function) {
        let mut add = |reason: String| {
            reasons.push((address, format!("32-bit tail call: {reason}")));
        };
        if site.convention.is_none()
            && let Err(reason) = tail_convention(function, import)
        {
            add(format!(
                "the words the import takes are not known: {reason}"
            ));
        }
        if let Some(values) = unshown_values(function, import) {
            add(format!("the import {values}, which the text does not show"));
        }
        // The words are the function's own parameters, and its header has no
        // more of them.
        let words = handed_words(function, site).len();
        if words > MAX_STACK_PARAMETERS {
            add(format!(
                "the import takes {words} words from the stack, and the header shows \
                 {MAX_STACK_PARAMETERS} at most"
            ));
        }
    }
    if let Some(Err([fewer, more])) = exit_pops(function)
        && let Some((address, ..)) = import_tails(function).next()
    {
        reasons.push((
            address,
            format!(
                "32-bit tail call: the exits of the function remove different numbers of \
                 argument bytes ({fewer} and {more})"
            ),
        ));
    }
    reasons
}

/// Whether `value` holds, on some path, what the register `var` held when
/// the function was entered, or some of its bytes.
fn from_entry(function: &Function, value: ValueId, var: VarId) -> bool {
    let mut seen = BTreeSet::new();
    let mut work = vec![value];
    while let Some(id) = work.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &function.value(id).op {
            Op::LiveIn(known) if *known == var => return true,
            Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, value)| value)),
            Op::Insert { into, .. } => work.push(*into),
            _ => {}
        }
    }
    false
}

/// Whether a tail call of `function` hands on the entry value of the
/// register `root` as an argument: the function takes it from its caller.
fn hands_on(function: &Function, root: &str) -> bool {
    let Some(var) = register(function, root) else {
        return false;
    };
    function.blocks.iter().any(|block| {
        matches!(&block.term, Terminator::TailCall { site, .. }
        if site.args.iter().any(|arg| {
            arg.loc == ArgLoc::Register(var) && from_entry(function, arg.value, var)
        }))
    })
}

/// `own`, the convention of a 32-bit x86 function's own interface as its
/// entry and its returns show it, with what its tail calls add. An import the
/// function jumps to returns to the function's caller, and removes the
/// arguments there; exits that disagree settle nothing
/// ([`unknown_tail_arguments`] says so). A register argument that
/// the import takes, and the function did not set, is the function's own.
pub(in crate::decompile) fn with_tail_pops(
    own: CallConvention,
    function: &Function,
) -> CallConvention {
    let CallConvention::I386(mut call) = own else {
        return own;
    };
    let passed = call.kind.argument_registers();
    let takes = |root| passed.contains(&root) || hands_on(function, root);
    let kind = match (takes("ecx"), takes("edx")) {
        (_, true) => I386Kind::Fastcall,
        (true, false) => I386Kind::Thiscall,
        (false, false) => call.kind,
    };
    if kind != call.kind {
        (call.kind, call.basis) = (kind, I386Basis::OwnEntry);
    }
    let own = CallConvention::I386(call);
    match exit_pops(function) {
        Some(Ok(pops)) if pops != call.callee_pops => CallConvention::I386(I386Call {
            kind: match call.kind {
                I386Kind::Cdecl => I386Kind::Stdcall,
                kind => kind,
            },
            callee_pops: pops,
            ..call
        }),
        _ => own,
    }
}

/// How many bytes of arguments a function with calls of [`import_tail_calls`]
/// removes from its caller's stack: what each exit says that shows it, a
/// return by its instruction and a tail call by its import. A function
/// removes the same number at every exit, so two that differ (the error)
/// contradict each other. `None` for a function without such a call.
fn exit_pops(function: &Function) -> Option<Result<u16, [u16; 2]>> {
    let of_imports = import_tails(function).filter_map(|(.., site)| match site.convention {
        Some(CallConvention::I386(tail)) => Some(tail.callee_pops),
        _ => None,
    });
    let of_returns = function.blocks.iter().filter_map(|block| match block.term {
        Terminator::Return {
            stack_pop_bytes, ..
        } => Some(stack_pop_bytes),
        _ => None,
    });
    let mut exits = of_imports.peekable();
    let first = *exits.peek()?;
    let other = exits.chain(of_returns).find(|&pops| pops != first);
    Some(match other {
        Some(other) => Err([first.min(other), first.max(other)]),
        None => Ok(first),
    })
}
