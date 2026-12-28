//! Affine stack-frame address analysis and CFG stack-slot reaching definitions.
//!
//! Resolves HIR `ValueId`s to canonical `(StackBase, offset)` slots across
//! entry-SP frames (`sp_0 + off`), dynamically aligned frames
//! (`((sp_0 + c1) & -align) + c2`, e.g. MSVC SSE/AVX `and esp, -16`), and
//! uniform `Op::Phi` joins; tracks non-escaping vs. escaping stack slots; and
//! computes a forward CFG fixed point of reaching stack-slot stores with exact
//! byte-range overlap invalidation.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::ir::{BinaryOp, CallConvention};

use super::hir::{BlockId, Function, Op, ValueId, VarId};

/// Canonical anchor of a stack-frame address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum StackBase {
    /// Entry stack pointer (`esp_0`, `rsp_0`, `ppc_r1_0`, `sp_0`).
    EntrySp,
    /// Dynamically aligned frame anchor (`(base + pre) & -align`).
    Aligned { anchor: ValueId, align: u64 },
}

/// A constant-offset byte slot relative to a [`StackBase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct StackSlot {
    pub base: StackBase,
    pub offset: i64,
}

/// Abstract reaching definition of a stack byte slot at a program point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotState {
    /// Exact single `ValueId` of width `bytes` stored at this slot's start.
    Def { value: ValueId, bytes: u16 },
    /// Covered by a wider store starting at `start_offset < offset`.
    CoveredBy { start_offset: i64, bytes: u16 },
    /// Multiple distinct values reach from different predecessors of this block.
    Merged,
    /// Clobbered by an aliasing write or call, or never defined on some path.
    Top,
}

/// Query result for an outgoing stack-argument slot right before a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedSlot {
    Value { value: ValueId, bytes: u16 },
    Covered,
    Phi(Vec<(BlockId, ValueId)>),
    Unknown,
}

type SlotMap = BTreeMap<StackSlot, SlotState>;

/// Whole-function affine stack-frame analysis + CFG reaching definitions.
pub(crate) struct StackFrame {
    sp: VarId,
    ptr_bits: u16,
    addrs: Vec<Option<StackSlot>>,
    /// Bases with a dynamic index (`base + non_const`) — any slot on these
    /// bases may be read/written by an unknown offset.
    dynamic_bases: HashSet<StackBase>,
    /// Individual slots whose address escapes (passed to a call, stored to
    /// memory, or fed to an opaque/unknown intrinsic).
    escaping_slots: HashSet<StackSlot>,
    /// Pre-block reaching-definition states (indexed by `BlockId`).
    block_in: Vec<SlotMap>,
    /// Post-block reaching-definition states (indexed by `BlockId`).
    block_out: Vec<SlotMap>,
}

impl StackFrame {
    /// Run affine stack-address resolution, escape analysis, and CFG forward
    /// stack-slot dataflow for `function` with stack pointer `sp`.
    pub(crate) fn analyze(function: &Function, sp: VarId) -> Self {
        let ptr_bits = function
            .values
            .iter()
            .find_map(|v| match v.op {
                Op::LiveIn(var) if var == sp => Some(v.bits),
                _ => None,
            })
            .unwrap_or(64);
        let addrs = resolve_stack_addresses(function, sp, ptr_bits);
        let (dynamic_bases, escaping_slots) = collect_escapes(function, &addrs);
        let mut frame = Self {
            sp,
            ptr_bits,
            addrs,
            dynamic_bases,
            escaping_slots,
            block_in: vec![SlotMap::new(); function.blocks.len()],
            block_out: vec![SlotMap::new(); function.blocks.len()],
        };
        frame.solve_dataflow(function);
        frame
    }

    /// Affine stack slot of `id`, if statically known.
    pub(crate) fn slot(&self, id: ValueId) -> Option<StackSlot> {
        self.addrs.get(id as usize).copied().flatten()
    }

    /// Whether `slot` is provably non-escaping (its address never leaves
    /// direct load/store offsets and its base has no dynamic index).
    #[allow(dead_code)]
    pub(crate) fn is_non_escaping(&self, slot: StackSlot) -> bool {
        !self.dynamic_bases.contains(&slot.base) && !self.escaping_slots.contains(&slot)
    }

    /// Conservative alias check: can `addr` point into the local stack frame?
    pub(crate) fn may_alias_stack(&self, function: &Function, addr: ValueId) -> bool {
        if let Some(slot) = self.slot(addr) {
            return !(slot.base == StackBase::EntrySp && slot.offset >= 0);
        }
        let mut work = vec![(addr, 0u8)];
        let mut seen: Vec<ValueId> = Vec::new();
        while let Some((id, depth)) = work.pop() {
            if seen.contains(&id) {
                continue;
            }
            if depth > 10 || seen.len() >= 32 {
                return true;
            }
            seen.push(id);
            let Some(val) = function.values.get(id as usize) else {
                return true;
            };
            match &val.op {
                Op::Const(_)
                | Op::Load { .. }
                | Op::Call(_)
                | Op::CallResult { .. }
                | Op::Result { .. } => {}
                Op::LiveIn(var) => {
                    if *var == self.sp
                        || function.var_is(*var, "ebp")
                        || function.var_is(*var, "rbp")
                        || function.var_is(*var, "esp")
                        || function.var_is(*var, "rsp")
                    {
                        return true;
                    }
                }
                Op::Bin(_, a, b) => {
                    work.push((*a, depth + 1));
                    work.push((*b, depth + 1));
                }
                Op::Ext { v, .. } | Op::Extract { v, .. } | Op::Neg(v) | Op::Not(v) => {
                    work.push((*v, depth + 1));
                }
                Op::Select { t, f, .. } => {
                    work.push((*t, depth + 1));
                    work.push((*f, depth + 1));
                }
                Op::Phi { inputs, .. } => {
                    for &(_, v) in inputs {
                        work.push((v, depth + 1));
                    }
                }
                _ => return true,
            }
        }
        false
    }

    /// Resolve the value reaching `target` immediately before `call_id` in
    /// `block_id`. Handles arbitrarily long store chains, non-aliasing stores,
    /// dynamic stack alignment, and multi-block predecessor joins (`Phi`).
    pub(crate) fn resolve_at_call(
        &self,
        function: &Function,
        block_id: BlockId,
        call_id: ValueId,
        target: StackSlot,
    ) -> ResolvedSlot {
        let Some(block) = function.blocks.get(block_id as usize) else {
            return ResolvedSlot::Unknown;
        };
        let mut state = self.block_in[block_id as usize].clone();
        for &vid in &block.body {
            if vid == call_id {
                break;
            }
            self.transfer_value(function, vid, &mut state);
        }
        match state.get(&target).copied() {
            Some(SlotState::Def { value, bytes }) if matches!(bytes, 4 | 8 | 16) => {
                ResolvedSlot::Value { value, bytes }
            }
            Some(SlotState::CoveredBy { .. }) => ResolvedSlot::Covered,
            Some(SlotState::Merged) => {
                // Only valid to materialize a Phi at `block_id` if no store or
                // clobber in `block_id` before `call_id` touched `target` —
                // which is guaranteed because `state[target]` is still `Merged`
                // (any local store overwrites `Merged` with `Def`/`Top`).
                let preds = &block.preds;
                if preds.len() < 2 || preds.len() > 32 {
                    return ResolvedSlot::Unknown;
                }
                let mut inputs: Vec<(BlockId, ValueId)> = Vec::with_capacity(preds.len());
                let mut expected_bytes: Option<u16> = None;
                for &pred in preds {
                    match self.block_out[pred as usize].get(&target).copied() {
                        Some(SlotState::Def { value, bytes }) if matches!(bytes, 4 | 8 | 16) => {
                            if let Some(prev_b) = expected_bytes {
                                if prev_b != bytes {
                                    return ResolvedSlot::Unknown;
                                }
                            } else {
                                expected_bytes = Some(bytes);
                            }
                            inputs.push((pred, value));
                        }
                        _ => return ResolvedSlot::Unknown,
                    }
                }
                if inputs.is_empty() {
                    return ResolvedSlot::Unknown;
                }
                let first = inputs[0].1;
                if inputs.iter().all(|&(_, v)| v == first) {
                    return ResolvedSlot::Value {
                        value: first,
                        bytes: expected_bytes.unwrap_or(4),
                    };
                }
                ResolvedSlot::Phi(inputs)
            }
            _ => ResolvedSlot::Unknown,
        }
    }

    fn solve_dataflow(&mut self, function: &Function) {
        // Bound work on pathological huge CFGs so analysis stays linear-time.
        let n = function.blocks.len();
        if n == 0 || n > 4096 {
            return;
        }
        let entry_bid: BlockId = 0;
        let mut visited = vec![false; n];
        let mut work: VecDeque<BlockId> = VecDeque::new();
        let mut in_queue = vec![false; n];
        work.push_back(entry_bid);
        in_queue[entry_bid as usize] = true;
        let mut visits = 0usize;
        let max_visits = n.saturating_mul(8).max(64);
        while let Some(bid) = work.pop_front() {
            in_queue[bid as usize] = false;
            visits += 1;
            if visits > max_visits {
                break;
            }
            let incoming = if bid == entry_bid {
                SlotMap::new()
            } else {
                let mut active_preds = function.blocks[bid as usize]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&p| (p as usize) < n && visited[p as usize]);
                let Some(first) = active_preds.next() else {
                    continue;
                };
                let mut joined = self.block_out[first as usize].clone();
                for pred in active_preds {
                    join_slot_maps(&mut joined, &self.block_out[pred as usize]);
                }
                joined
            };
            self.block_in[bid as usize] = incoming.clone();
            let mut state = incoming;
            for &vid in &function.blocks[bid as usize].body {
                self.transfer_value(function, vid, &mut state);
            }
            let first_visit = !visited[bid as usize];
            visited[bid as usize] = true;
            if first_visit || state != self.block_out[bid as usize] {
                self.block_out[bid as usize] = state;
                for &succ in &function.blocks[bid as usize].succs {
                    if (succ as usize) < n && !in_queue[succ as usize] {
                        in_queue[succ as usize] = true;
                        work.push_back(succ);
                    }
                }
            }
        }
    }

    fn transfer_value(&self, function: &Function, vid: ValueId, state: &mut SlotMap) {
        let Some(val) = function.values.get(vid as usize) else {
            return;
        };
        match &val.op {
            Op::Store { addr, v, .. } => {
                let bytes = function.value(*v).bits.div_ceil(8).max(1);
                if let Some(slot) = self.slot(*addr) {
                    // Kill any existing slot overlapping `[slot.offset .. slot.offset + bytes)`.
                    invalidate_range(state, slot.base, slot.offset, i64::from(bytes));
                    state.insert(slot, SlotState::Def { value: *v, bytes });
                    // Mark 4-byte aligned interior words of wider (8/16-byte) stores as CoveredBy.
                    if matches!(bytes, 8 | 16) {
                        for extra in (4..i64::from(bytes)).step_by(4) {
                            state.insert(
                                StackSlot {
                                    base: slot.base,
                                    offset: slot.offset.wrapping_add(extra),
                                },
                                SlotState::CoveredBy {
                                    start_offset: slot.offset,
                                    bytes,
                                },
                            );
                        }
                    }
                } else if self.may_alias_stack(function, *addr) {
                    // Unknown stack-derived store: invalidate all slots on
                    // dynamic bases and any escaping slots (conservative: clear all).
                    state.clear();
                }
            }
            Op::Call(site) => {
                // Outgoing arguments below `sp_at_call + callee_pops` are
                // consumed/clobbered by the call; escaping slots may also be
                // written through pointer arguments.
                let call_sp = site
                    .args
                    .iter()
                    .find(|a| a.loc == super::hir::ArgLoc::Register(self.sp))
                    .and_then(|a| self.slot(a.value));
                let callee_pops = match site.convention {
                    Some(CallConvention::I386(c)) => i64::from(c.callee_pops),
                    _ => 0,
                };
                if let Some(sp_slot) = call_sp {
                    let floor = sp_slot.offset.wrapping_add(callee_pops);
                    state.retain(|slot, _| {
                        if self.dynamic_bases.contains(&slot.base)
                            || self.escaping_slots.contains(slot)
                        {
                            return false;
                        }
                        if slot.base == sp_slot.base && slot.offset < floor {
                            return false;
                        }
                        true
                    });
                } else {
                    state.clear();
                }
            }
            Op::OpaqueEffect { memory: true, .. } => {
                state.clear();
            }
            Op::Intrinsic { name, .. } => {
                // Conservative: any memory-writing intrinsic clears escaping /
                // all stack slots unless it is a pure value op.
                if let Some(super::hir::IntrinsicDef::Effect { .. }) =
                    function.intrinsics.get(*name as usize)
                {
                    state.clear();
                }
            }
            _ => {}
        }
    }

    /// Pointer width in bits for this function's stack pointer.
    #[allow(dead_code)]
    pub(crate) fn ptr_bits(&self) -> u16 {
        self.ptr_bits
    }
}

fn invalidate_range(state: &mut SlotMap, base: StackBase, start: i64, len: i64) {
    let end = start.wrapping_add(len);
    state.retain(|slot, st| {
        if slot.base != base {
            return true;
        }
        let (s_start, s_end) = match *st {
            SlotState::Def { bytes, .. } => {
                (slot.offset, slot.offset.wrapping_add(i64::from(bytes)))
            }
            SlotState::CoveredBy {
                start_offset,
                bytes,
            } => (start_offset, start_offset.wrapping_add(i64::from(bytes))),
            SlotState::Merged | SlotState::Top => (slot.offset, slot.offset.wrapping_add(4)),
        };
        s_end <= start || s_start >= end
    });
}

fn join_slot_maps(acc: &mut SlotMap, other: &SlotMap) {
    let mut keys: Vec<StackSlot> = acc.keys().copied().collect();
    keys.retain(|k| other.contains_key(k));
    acc.retain(|k, _| other.contains_key(k));
    for k in keys {
        let a = acc[&k];
        let b = other[&k];
        let joined = match (a, b) {
            (x, y) if x == y => x,
            (SlotState::Top, _) | (_, SlotState::Top) => SlotState::Top,
            (SlotState::Def { bytes: ba, .. }, SlotState::Def { bytes: bb, .. }) if ba == bb => {
                SlotState::Merged
            }
            (SlotState::Merged, SlotState::Def { .. })
            | (SlotState::Def { .. }, SlotState::Merged)
            | (SlotState::Merged, SlotState::Merged) => SlotState::Merged,
            _ => SlotState::Top,
        };
        if joined == SlotState::Top {
            acc.remove(&k);
        } else {
            acc.insert(k, joined);
        }
    }
}

fn signed_const(value: u128, bits: u16) -> i64 {
    match bits {
        0..=8 => value as i8 as i64,
        9..=16 => value as i16 as i64,
        17..=32 => value as i32 as i64,
        _ => value as i64,
    }
}

/// Detect alignment masks `-align` (where `align` is a power of 2 in `4..=4096`).
fn alignment_mask(value: u128, bits: u16) -> Option<u64> {
    let signed = signed_const(value, bits);
    if signed >= 0 {
        return None;
    }
    let align = signed.unsigned_abs();
    if align.is_power_of_two() && (4..=4096).contains(&align) {
        Some(align)
    } else {
        None
    }
}

fn resolve_stack_addresses(
    function: &Function,
    sp: VarId,
    ptr_bits: u16,
) -> Vec<Option<StackSlot>> {
    let n = function.values.len();
    let mut addrs: Vec<Option<StackSlot>> = vec![None; n];
    // Fixed-point iteration (usually converges in 2 passes in SSA order).
    for _ in 0..4 {
        let mut changed = false;
        for (idx, val) in function.values.iter().enumerate() {
            let id = idx as ValueId;
            let next = match &val.op {
                Op::LiveIn(var) if *var == sp => Some(StackSlot {
                    base: StackBase::EntrySp,
                    offset: 0,
                }),
                Op::Bin(BinaryOp::Add, a, b) => {
                    if let (Some(slot), Some(Op::Const(c))) = (
                        addrs[*a as usize],
                        function.values.get(*b as usize).map(|v| &v.op),
                    ) {
                        let d = signed_const(c.get(), val.bits.min(ptr_bits));
                        Some(StackSlot {
                            base: slot.base,
                            offset: slot.offset.wrapping_add(d),
                        })
                    } else if let (Some(Op::Const(c)), Some(slot)) = (
                        function.values.get(*a as usize).map(|v| &v.op),
                        addrs[*b as usize],
                    ) {
                        let d = signed_const(c.get(), val.bits.min(ptr_bits));
                        Some(StackSlot {
                            base: slot.base,
                            offset: slot.offset.wrapping_add(d),
                        })
                    } else {
                        None
                    }
                }
                Op::Bin(BinaryOp::Subtract, a, b) => {
                    if let (Some(slot), Some(Op::Const(c))) = (
                        addrs[*a as usize],
                        function.values.get(*b as usize).map(|v| &v.op),
                    ) {
                        let d = signed_const(c.get(), val.bits.min(ptr_bits));
                        Some(StackSlot {
                            base: slot.base,
                            offset: slot.offset.wrapping_sub(d),
                        })
                    } else {
                        None
                    }
                }
                Op::Bin(BinaryOp::And, a, b) => {
                    if addrs[*a as usize].is_some()
                        && let Some(Op::Const(c)) = function.values.get(*b as usize).map(|v| &v.op)
                        && let Some(align) = alignment_mask(c.get(), val.bits.min(ptr_bits))
                    {
                        Some(StackSlot {
                            base: StackBase::Aligned { anchor: id, align },
                            offset: 0,
                        })
                    } else if addrs[*b as usize].is_some()
                        && let Some(Op::Const(c)) = function.values.get(*a as usize).map(|v| &v.op)
                        && let Some(align) = alignment_mask(c.get(), val.bits.min(ptr_bits))
                    {
                        Some(StackSlot {
                            base: StackBase::Aligned { anchor: id, align },
                            offset: 0,
                        })
                    } else {
                        None
                    }
                }
                Op::Ext { v, .. } | Op::Extract { lo: 0, v } if val.bits >= ptr_bits => {
                    addrs[*v as usize]
                }
                Op::Phi { inputs, .. } => {
                    let mut agreed: Option<StackSlot> = None;
                    let mut ok = !inputs.is_empty();
                    for &(_, inp) in inputs {
                        if inp == id {
                            continue;
                        }
                        let Some(slot) = addrs[inp as usize] else {
                            ok = false;
                            break;
                        };
                        match agreed {
                            None => agreed = Some(slot),
                            Some(prev) if prev == slot => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok { agreed } else { None }
                }
                _ => None,
            };
            if next != addrs[idx] {
                addrs[idx] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    addrs
}

fn collect_escapes(
    function: &Function,
    addrs: &[Option<StackSlot>],
) -> (HashSet<StackBase>, HashSet<StackSlot>) {
    let mut dynamic_bases = HashSet::new();
    let mut escaping_slots = HashSet::new();
    for val in &function.values {
        match &val.op {
            // Direct loads and store-address uses do NOT escape the slot.
            Op::Load { .. } => {}
            Op::Store { v, .. } => {
                // Storing a stack address *as a value* escapes that slot.
                if let Some(slot) = addrs.get(*v as usize).copied().flatten() {
                    escaping_slots.insert(slot);
                }
            }
            Op::Call(site) => {
                for arg in &site.args {
                    // Skip the SP register itself (always passed in `site.args`).
                    let super::hir::ArgLoc::Register(var) = arg.loc;
                    if function.var_is(var, "esp")
                        || function.var_is(var, "rsp")
                        || function.var_is(var, "ppc_r1")
                        || function.var_is(var, "sp")
                    {
                        continue;
                    }
                    if let Some(slot) = addrs.get(arg.value as usize).copied().flatten() {
                        escaping_slots.insert(slot);
                    }
                }
            }
            Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b) => {
                let a_slot = addrs.get(*a as usize).copied().flatten();
                let b_slot = addrs.get(*b as usize).copied().flatten();
                let a_const = matches!(
                    function.values.get(*a as usize).map(|v| &v.op),
                    Some(Op::Const(_))
                );
                let b_const = matches!(
                    function.values.get(*b as usize).map(|v| &v.op),
                    Some(Op::Const(_))
                );
                if let Some(slot) = a_slot
                    && !b_const
                {
                    dynamic_bases.insert(slot.base);
                }
                if let Some(slot) = b_slot
                    && !a_const
                {
                    dynamic_bases.insert(slot.base);
                }
            }
            Op::Intrinsic { args, .. } => {
                for &a in args {
                    if let Some(slot) = addrs.get(a as usize).copied().flatten() {
                        escaping_slots.insert(slot);
                    }
                }
            }
            _ => {}
        }
    }
    (dynamic_bases, escaping_slots)
}

/// Map `call_id -> containing BlockId` once per function for O(1) lookup.
pub(crate) fn value_blocks(function: &Function) -> HashMap<ValueId, BlockId> {
    let mut map = HashMap::new();
    for (bid, block) in function.blocks.iter().enumerate() {
        for &vid in &block.body {
            if matches!(function.value(vid).op, Op::Call(_)) {
                map.insert(vid, bid as BlockId);
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::ssa_build::tests::{block, function, location};
    use crate::ir::{BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, Location, Value};

    fn sp_mem(disp: i64, bits: u16) -> Location {
        Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                base: Some(crate::ir::RegisterSlice {
                    root: crate::ir::RegisterName::new("esp"),
                    low_bit: 0,
                    bits: 32,
                }),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: disp,
                address_bits: 32,
                linear_bits: None,
                absolute: None,
            }),
            bits,
        }
    }

    #[test]
    fn resolves_aligned_frame_and_multi_pred_join() {
        // Block 0: esp = (esp & -16) - 16; branch to block 1 or block 2
        // Block 1: [esp + 0] = 11; jump block 3
        // Block 2: [esp + 0] = 22; jump block 3
        // Block 3: call 0x402000; ret
        let esp = location("esp", 0, 32);
        let esp_val = Value::Read {
            location: Box::new(esp.clone()),
        };
        let aligned = Value::Binary {
            op: BinaryOp::And,
            left: Box::new(esp_val.clone()),
            right: Box::new(Value::Constant {
                value: 0xffff_fff0,
                bits: 32,
            }),
            bits: 32,
        };
        let sub16 = Value::Binary {
            op: BinaryOp::Subtract,
            left: Box::new(aligned),
            right: Box::new(Value::Constant {
                value: 16,
                bits: 32,
            }),
            bits: 32,
        };
        let ir = function(vec![
            block(
                0,
                &[0x10, 0x20],
                vec![
                    Effect::Write {
                        destination: esp.clone(),
                        value: sub16,
                        zero_extend_upper: false,
                    },
                    Effect::Branch {
                        target: crate::ir::ControlTarget::Direct { address: 0x10 },
                        condition: Some("e".to_owned()),
                    },
                ],
            ),
            block(
                0x10,
                &[0x30],
                vec![Effect::Write {
                    destination: sp_mem(0, 32),
                    value: Value::Constant {
                        value: 11,
                        bits: 32,
                    },
                    zero_extend_upper: false,
                }],
            ),
            block(
                0x20,
                &[0x30],
                vec![Effect::Write {
                    destination: sp_mem(0, 32),
                    value: Value::Constant {
                        value: 22,
                        bits: 32,
                    },
                    zero_extend_upper: false,
                }],
            ),
            block(
                0x30,
                &[],
                vec![
                    Effect::AbiCall {
                        target: crate::ir::ControlTarget::Direct { address: 0x402000 },
                        convention: CallConvention::I386(crate::ir::I386Call {
                            kind: crate::ir::I386Kind::Cdecl,
                            callee_pops: 0,
                            stack_words: Some(1),
                            basis: crate::ir::I386Basis::CallerCleanup,
                            extra_regs: 0,
                            edx_alone: false,
                            kept_regs: 0,
                            reads: None,
                        }),
                        link_address: Some(0x35),
                        go_evidence: None,
                    },
                    Effect::Return { stack_pop_bytes: 0 },
                ],
            ),
        ]);
        let mut hir =
            super::super::ssa_build::build(&ir, &super::super::ssa_build::BuildOptions::default())
                .unwrap()
                .function;
        super::super::simplify::run(&mut hir, &super::super::simplify::Options::default());

        let sp = (0..hir.vars.len())
            .find(|&i| hir.var_is(i as VarId, "esp"))
            .map(|i| i as VarId)
            .expect("esp var");
        let frame = StackFrame::analyze(&hir, sp);
        let (call_id, call_bid, sp_at_call) = hir
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bid, b)| {
                b.body.iter().copied().find_map(|vid| {
                    if let Op::Call(site) = &hir.value(vid).op {
                        let sp_v = site
                            .args
                            .iter()
                            .find(|a| a.loc == super::super::hir::ArgLoc::Register(sp))
                            .map(|a| a.value)?;
                        Some((vid, bid as BlockId, sp_v))
                    } else {
                        None
                    }
                })
            })
            .expect("call found");
        let slot = frame.slot(sp_at_call).expect("aligned sp resolved");
        assert!(matches!(slot.base, StackBase::Aligned { align: 16, .. }));
        assert_eq!(slot.offset, -16);
        let resolved = frame.resolve_at_call(&hir, call_bid, call_id, slot);
        assert!(
            matches!(resolved, ResolvedSlot::Phi(ref inputs) if inputs.len() == 2),
            "expected 2-predecessor Phi on aligned stack slot, got {resolved:?}"
        );
    }
}
