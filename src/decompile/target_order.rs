//! Values that big-endian code stores.
//!
//! The memory of the IR is little-endian. The lifters of big-endian code
//! wrap each access in a byte swap of the whole value, and the text, whose
//! accesses are in the byte order of the target, shows a store of `swap(x)`
//! as a store of `x`.
//!
//! Value numbering makes one swap of all the swaps of one value. Kept in a
//! variable of its own, it stood in the text where the value belongs: a run
//! of stores named the variable (`*a = *b = v2;` with `v2 =
//! __byte_swap_lane_bits64_64(v1);`), and so did a call for an argument on
//! the stack. A single store printed the expression under the swap again,
//! at its own place, where a load can read another value than it did.
//!
//! Under `PassSet::OUTPUTS_025_LATER` each store has a swap of its own
//! right before it ([`separate_swaps`]), and the planner of the text gives
//! the value under the swap a variable where that has several readers. A
//! swap has one only where the store is too long for one expression, or
//! where a variable of the value is assigned between the swap and the
//! store. No text but that of stores reads it then ([`stored_alone`]), and
//! it is shown as a variable of the value itself.

use std::collections::BTreeSet;

use super::calls::{ArgPlace, CallTable, stack_argument_slot_bytes};
use super::emit::{big_endian_memory, printed_operands, terminator_operands, whole_byte_swap};
use super::hir::{Function, IssueKind, Op, ValueId};
use super::limits::MAX_VALUES;
use crate::ir::CallConvention;

/// Whether the lifter of an architecture keeps big-endian memory under a
/// calling convention, so that [`big_endian_memory`] holds for its functions.
pub(super) fn applies(architecture: &str) -> bool {
    matches!(
        architecture,
        crate::power::PPC32_ARCHITECTURE
            | crate::power::ESPRESSO_ARCHITECTURE
            | crate::power::PPC64_ARCHITECTURE
            | crate::sparc::SPARC32_ARCHITECTURE
            | crate::sparc::SPARC64_ARCHITECTURE
            | crate::mips64::MIPS32_ARCHITECTURE
            | crate::mips64::MIPSN32_ARCHITECTURE
            | crate::mips64::MIPS64_ARCHITECTURE
            | crate::m68k::M68000_GCC_ARCHITECTURE
            | crate::m68k::M68020_GCC_ARCHITECTURE
    )
}

/// If `id` is an inline memory load of `bits` in the target's byte order
/// (unwrapping a whole-value `ByteSwap` on big-endian targets), return its
/// address operand.
pub(crate) fn unwrap_load_address(
    function: &Function,
    id: ValueId,
    bits: u16,
    convention: Option<CallConvention>,
    has_var: impl Fn(ValueId) -> bool,
) -> Option<ValueId> {
    let inner = if bits > 8 && big_endian_memory(convention) {
        whole_byte_swap(function, id).filter(|&v| !has_var(v))?
    } else {
        id
    };
    if has_var(inner) {
        return None;
    }
    match function.value(inner).op {
        Op::Load { addr, .. } if function.value(inner).bits == bits => Some(addr),
        _ => None,
    }
}

/// The swap a store writes, when it writes one.
fn stored_swap(function: &Function, store: ValueId) -> Option<ValueId> {
    match function.value(store).op {
        Op::Store { v, .. } => whole_byte_swap(function, v).map(|_| v),
        _ => None,
    }
}

/// Give each store of a byte swap a swap of its own, right before it, where
/// the swap has another reader, or an effect or a block border lies between
/// the two.
pub(super) fn separate_swaps(function: &mut Function) {
    let count = function.values.len();
    // The effects that ran before a value, counted over the whole function
    // so that no two blocks share a number.
    let mut before = vec![u32::MAX; count];
    let mut stores = vec![0u32; count];
    let mut apart = vec![false; count];
    let mut effects = 0;
    for block in &function.blocks {
        effects += 1;
        for &id in &block.body {
            before[id as usize] = effects;
            effects += u32::from(function.is_root(id));
        }
    }
    for block in &function.blocks {
        for &id in &block.body {
            if let Some(swap) = stored_swap(function, id) {
                stores[swap as usize] += 1;
                apart[swap as usize] |= before[swap as usize] != before[id as usize];
            }
        }
    }
    let mut readers = vec![0u32; count];
    for value in &function.values {
        value
            .op
            .for_each_operand(|operand| readers[operand as usize] += 1);
    }
    for block in &function.blocks {
        block
            .term
            .for_each_operand(|operand| readers[operand as usize] += 1);
    }
    // The swap of a load with another reader is the loaded value itself, in
    // the order of the target. A store of it (`stwbrx`) writes the bytes in
    // the other order, and says so.
    let loaded = |swap: usize| {
        readers[swap] > stores[swap]
            && whole_byte_swap(function, swap as ValueId)
                .is_some_and(|inner| matches!(function.value(inner).op, Op::Load { .. }))
    };
    let shared: Vec<bool> = (0..count)
        .map(|swap| stores[swap] != 0 && (readers[swap] > 1 || apart[swap]) && !loaded(swap))
        .collect();
    // A swap that nothing but stores reads moves to the first of them.
    let moves = |swap: usize| shared[swap] && readers[swap] == stores[swap];
    let added: usize = (0..count)
        .filter(|&swap| shared[swap])
        .map(|swap| stores[swap] as usize - usize::from(moves(swap)))
        .sum();
    if !shared.contains(&true) || count.saturating_add(added) > MAX_VALUES {
        return;
    }
    let mut moved = vec![false; count];
    for index in 0..function.blocks.len() {
        let changes = function.blocks[index].body.iter().any(|&id| {
            moves(id as usize)
                || stored_swap(function, id).is_some_and(|swap| shared[swap as usize])
        });
        if !changes {
            continue;
        }
        let body = std::mem::take(&mut function.blocks[index].body);
        let mut fresh = Vec::with_capacity(body.len() + 4);
        for id in body {
            if moves(id as usize) {
                continue;
            }
            if let Some(swap) = stored_swap(function, id).filter(|&swap| shared[swap as usize]) {
                let own = if moves(swap as usize)
                    && !std::mem::replace(&mut moved[swap as usize], true)
                {
                    swap
                } else {
                    let copy = function.value(swap).clone();
                    function.values.push(copy);
                    (function.values.len() - 1) as ValueId
                };
                if let Op::Store { v, .. } = &mut function.values[id as usize].op {
                    *v = own;
                }
                fresh.push(own);
            }
            fresh.push(id);
        }
        function.blocks[index].body = fresh;
    }
    function.recount();
}

/// The whole swaps with a variable (`kept`) that nothing but the stores of
/// them reads, in ascending order.
pub(super) fn stored_alone(
    function: &Function,
    calls: &CallTable,
    kept: impl Fn(ValueId) -> bool,
) -> Vec<ValueId> {
    let alone = read_by_stores(function, &kept);
    #[cfg(test)]
    assert_same_without_counts(function, calls, &kept, &alone);
    if alone.is_empty() {
        return Vec::new();
    }
    #[cfg(test)]
    WALKS.set(WALKS.get() + 1);
    unread_by_the_text(function, calls, alone)
}

#[cfg(test)]
thread_local! {
    /// How often [`stored_alone`] asked for the operands of the text.
    pub(super) static WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The counts only spare the walk: from all swaps with a variable it comes to
/// the same values.
#[cfg(test)]
fn assert_same_without_counts(
    function: &Function,
    calls: &CallTable,
    kept: &impl Fn(ValueId) -> bool,
    alone: &BTreeSet<ValueId>,
) {
    let all = (0..function.values.len() as ValueId)
        .filter(|&id| kept(id) && matches!(function.value(id).bits, 16 | 32 | 64))
        .filter(|&id| whole_byte_swap(function, id).is_some())
        .collect();
    assert_eq!(
        unread_by_the_text(function, calls, alone.clone()),
        unread_by_the_text(function, calls, all)
    );
}

/// The whole swaps with a variable that no value and no terminator but the
/// stores of them reads. A load of big-endian code is a swap as well, with
/// other readers. Going by the counts leaves the walk over the operands of
/// the text to the few functions that have such a swap.
fn read_by_stores(function: &Function, kept: &impl Fn(ValueId) -> bool) -> BTreeSet<ValueId> {
    let mut stored: Vec<ValueId> = function
        .values
        .iter()
        .filter_map(|value| match value.op {
            Op::Store { v, .. } => Some(v),
            _ => None,
        })
        .collect();
    stored.sort_unstable();
    let unread = (0..function.values.len() as ValueId).filter(|&id| function.value(id).uses == 0);
    stored
        .chunk_by(|a, b| a == b)
        .filter(|stores| function.value(stores[0]).uses as usize == stores.len())
        .map(|stores| stores[0])
        .chain(unread)
        .filter(|&id| kept(id) && matches!(function.value(id).bits, 16 | 32 | 64))
        .filter(|&id| whole_byte_swap(function, id).is_some())
        .collect()
}

/// What is left of `alone` without the values the text reads elsewhere than
/// in a store of them.
fn unread_by_the_text(
    function: &Function,
    calls: &CallTable,
    mut alone: BTreeSet<ValueId>,
) -> Vec<ValueId> {
    let mut operands = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        if let Op::Store { addr, .. } = value.op {
            alone.remove(&addr);
            continue;
        }
        value.op.for_each_operand(|operand| {
            alone.remove(&operand);
        });
        printed_operands(function, calls, id as ValueId, &mut operands);
        for operand in &operands {
            alone.remove(operand);
        }
    }
    for (block, source) in function.blocks.iter().enumerate() {
        source.term.for_each_operand(|operand| {
            alone.remove(&operand);
        });
        terminator_operands(function, calls, block as u32, &mut operands);
        for operand in &operands {
            alone.remove(operand);
        }
    }
    alone.into_iter().collect()
}

/// Show for each argument on the stack of a big-endian call the value its
/// store writes, not the swap of it. A store narrower than a slot is no
/// argument: at the first byte of the slot it writes the high bytes. The
/// call then shows the arguments before it and says that some are missing,
/// and the function is partial. The recovery of 68000-family calls does
/// this itself.
pub(super) fn show_stack_arguments(function: &mut Function, table: &mut CallTable) {
    for call in &mut table.calls {
        let Some(convention) = call.convention.filter(|&convention| {
            big_endian_memory(Some(convention)) && convention != CallConvention::M68kGcc
        }) else {
            continue;
        };
        let slot = stack_argument_slot_bytes(convention) * 8;
        let mut kept = call.args.len();
        for (index, arg) in call.args.iter_mut().enumerate() {
            if !matches!(arg.place, ArgPlace::Stack { .. }) {
                continue;
            }
            match whole_byte_swap(function, arg.value)
                .filter(|&inner| i64::from(function.value(inner).bits) >= slot)
            {
                Some(inner) => arg.value = inner,
                None => {
                    kept = index;
                    break;
                }
            }
        }
        if kept < call.args.len() {
            call.args.truncate(kept);
            call.incomplete_arguments = true;
            if let Some(address) = function
                .insns
                .get(call.instruction as usize)
                .map(|instruction| instruction.address)
            {
                super::m68k_results::add_issue(function, IssueKind::NarrowStackArgument, address);
            }
        }
    }
}
