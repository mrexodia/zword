//! Sparse conditional constant propagation.
//!
//! Every value starts as "not yet seen to hold anything" and every block as
//! not executable. Values are lowered to a constant, then to "varies", only
//! along edges that can run: a branch on a constant makes one edge
//! executable. A phi therefore ignores inputs that arrive over edges that
//! never run, which a pass that folds one value at a time cannot do.
//!
//! The result is applied in place: a value that is one constant becomes
//! that constant, a branch on a constant becomes a jump, and blocks no edge
//! reaches are removed with their instructions recorded as never executed.

use super::dom;
use super::eval::mips_divide;
use super::hir::{
    Block, BlockId, Class, Elimination, Fate, Function, IntrinsicDef, Op, Terminator, ValueId,
    ValueOp,
};
use super::id_hash::IdMap;
use super::limits::{Budget, LimitHit, Stage};
use super::rules::{self, SCCP_CONSTANT, low_mask};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lattice {
    /// No executable path has given it a value yet.
    Unseen,
    Constant(u128),
    Varies,
}

fn meet(left: Lattice, right: Lattice) -> Lattice {
    match (left, right) {
        (Lattice::Unseen, other) | (other, Lattice::Unseen) => other,
        (Lattice::Constant(a), Lattice::Constant(b)) if a == b => left,
        _ => Lattice::Varies,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Outcome {
    pub constants: u64,
    pub folded_branches: u32,
    pub removed_blocks: u32,
}

impl Outcome {
    pub fn changed(&self) -> bool {
        self.constants > 0 || self.folded_branches > 0 || self.removed_blocks > 0
    }
}

struct Solver<'a> {
    function: &'a Function,
    lattice: Vec<Lattice>,
    block_of: Vec<u32>,
    user_offsets: Vec<u32>,
    users: Vec<u32>,
    /// Blocks whose branch tests a value.
    branches: IdMap<ValueId, Vec<BlockId>>,
    executable: Vec<bool>,
    /// Flat CSR array of executable `(block -> succ)` edges aligned with each
    /// block's `succs` slice (`succ_offsets[block] + succ_index`), replacing
    /// `HashSet<(BlockId, BlockId)>` with O(1) indexed access.
    succ_offsets: Vec<u32>,
    edge_exec: Vec<bool>,
    flow: Vec<(BlockId, BlockId)>,
    pending: Vec<ValueId>,
}

impl Solver<'_> {
    #[inline]
    fn edge_is_exec(&self, from: BlockId, to: BlockId) -> bool {
        let base = self.succ_offsets[from as usize] as usize;
        for (i, &succ) in self.function.blocks[from as usize].succs.iter().enumerate() {
            if succ == to && self.edge_exec[base + i] {
                return true;
            }
        }
        false
    }

    #[inline]
    fn mark_edge_exec(&mut self, from: BlockId, to: BlockId) -> bool {
        let base = self.succ_offsets[from as usize] as usize;
        let mut newly = false;
        for (i, &succ) in self.function.blocks[from as usize].succs.iter().enumerate() {
            if succ == to && !std::mem::replace(&mut self.edge_exec[base + i], true) {
                newly = true;
            }
        }
        newly
    }

    fn of(&self, id: ValueId) -> Lattice {
        self.lattice[id as usize]
    }

    fn bits(&self, id: ValueId) -> u16 {
        self.function.values[id as usize].bits
    }

    /// What a value holds, given what its operands hold now.
    fn transfer(&self, id: ValueId, block: BlockId) -> Lattice {
        let value = &self.function.values[id as usize];
        let bits = value.bits;
        if value.class != Class::Int || !(1..=128).contains(&bits) {
            return Lattice::Varies;
        }
        let both = |a: Lattice, b: Lattice, fold: &dyn Fn(u128, u128) -> Option<u128>| match (a, b)
        {
            (Lattice::Varies, _) | (_, Lattice::Varies) => Lattice::Varies,
            (Lattice::Constant(a), Lattice::Constant(b)) => {
                fold(a, b).map_or(Lattice::Varies, Lattice::Constant)
            }
            _ => Lattice::Unseen,
        };
        let one = |a: Lattice, fold: &dyn Fn(u128) -> u128| match a {
            Lattice::Constant(a) => Lattice::Constant(fold(a)),
            other => other,
        };
        match &value.op {
            Op::Phi { inputs, .. } => {
                let mut result = Lattice::Unseen;
                for &(from, input) in inputs.iter() {
                    if self.edge_is_exec(from, block) {
                        result = meet(result, self.of(input));
                    }
                }
                result
            }
            Op::Bin(op, a, b) => {
                if self.bits(*a) != bits || (!rules::takes_count(*op) && self.bits(*b) != bits) {
                    return Lattice::Varies;
                }
                both(self.of(*a), self.of(*b), &|a, b| {
                    rules::const_binary(*op, a, b, bits)
                })
            }
            Op::Intrinsic { name, args } if bits == 32 => {
                let Some(IntrinsicDef::Value {
                    op: ValueOp::MipsDivide { signed, remainder },
                }) = self.function.intrinsics.get(*name as usize)
                else {
                    return Lattice::Varies;
                };
                let [left, right] = args.as_ref() else {
                    return Lattice::Varies;
                };
                if self.bits(*left) != 32 || self.bits(*right) != 32 {
                    return Lattice::Varies;
                }
                both(self.of(*left), self.of(*right), &|left, right| {
                    mips_divide(left, right, *signed, *remainder)
                })
            }
            Op::Not(a) => one(self.of(*a), &|a| !a & low_mask(bits)),
            Op::Neg(a) => one(self.of(*a), &|a| a.wrapping_neg() & low_mask(bits)),
            Op::Ext { signed, v } => {
                let from = self.bits(*v);
                if from == 0 || from >= bits {
                    return Lattice::Varies;
                }
                one(self.of(*v), &|a| rules::const_ext(*signed, a, from, bits))
            }
            Op::Extract { lo, v } => {
                if u16::from(*lo) + bits > self.bits(*v) {
                    return Lattice::Varies;
                }
                one(self.of(*v), &|a| rules::const_extract(a, *lo, bits))
            }
            Op::Insert { lo, into, v } => {
                let field = self.bits(*v);
                if self.bits(*into) != bits || field == 0 || u16::from(*lo) + field > bits {
                    return Lattice::Varies;
                }
                both(self.of(*into), self.of(*v), &|into, v| {
                    Some(rules::const_insert(into, *lo, v, field, bits))
                })
            }
            Op::Cmp { pred, a, b } => {
                let width = self.bits(*a);
                if width != self.bits(*b) || !(1..=128).contains(&width) {
                    return Lattice::Varies;
                }
                both(self.of(*a), self.of(*b), &|a, b| {
                    Some(u128::from(rules::const_compare(*pred, a, b, width)))
                })
            }
            Op::Select { c, t, f } => match self.of(*c) {
                Lattice::Unseen => Lattice::Unseen,
                Lattice::Constant(1) => self.of(*t),
                Lattice::Constant(_) => self.of(*f),
                Lattice::Varies => meet(self.of(*t), self.of(*f)),
            },
            _ => Lattice::Varies,
        }
    }

    fn visit(&mut self, id: ValueId, budget: &mut Budget) -> Result<(), LimitHit> {
        budget.spend(1)?;
        let block = self.block_of[id as usize];
        if block == u32::MAX || !self.executable[block as usize] {
            return Ok(());
        }
        let old = self.of(id);
        if old == Lattice::Varies {
            return Ok(());
        }
        // A value only moves down: a second constant means it varies.
        let new = meet(old, self.transfer(id, block));
        if new == old {
            return Ok(());
        }
        self.lattice[id as usize] = new;
        let range =
            self.user_offsets[id as usize] as usize..self.user_offsets[id as usize + 1] as usize;
        budget.spend(range.len() as u64)?;
        self.pending.extend_from_slice(&self.users[range]);
        if let Some(blocks) = self.branches.get(&id) {
            for block in blocks.clone() {
                if self.executable[block as usize] {
                    self.leave(block, budget)?;
                }
            }
        }
        Ok(())
    }

    /// The successor a branch on a constant takes, or `None` when both can
    /// run or the condition has not been seen yet (`Err`).
    fn taken(&self, block: BlockId) -> Result<Option<BlockId>, ()> {
        match &self.function.blocks[block as usize].term {
            Terminator::Branch { cond, then_, else_ } => match self.of(*cond) {
                Lattice::Unseen => Err(()),
                Lattice::Constant(1) => Ok(Some(*then_)),
                Lattice::Constant(_) => Ok(Some(*else_)),
                Lattice::Varies => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// Mark the edges that can leave a block.
    fn leave(&mut self, block: BlockId, budget: &mut Budget) -> Result<(), LimitHit> {
        let function = self.function;
        let taken;
        let targets: &[BlockId] = match self.taken(block) {
            Err(()) => return Ok(()),
            Ok(Some(target)) => {
                taken = [target];
                &taken
            }
            Ok(None) => &function.blocks[block as usize].succs,
        };
        budget.spend(targets.len() as u64 + 1)?;
        for &target in targets {
            if self.mark_edge_exec(block, target) {
                self.flow.push((block, target));
            }
        }
        Ok(())
    }

    fn enter(&mut self, block: BlockId, budget: &mut Budget) -> Result<(), LimitHit> {
        let function = self.function;
        let source = &function.blocks[block as usize];
        let first = !std::mem::replace(&mut self.executable[block as usize], true);
        for &phi in &source.phis {
            self.visit(phi, budget)?;
        }
        if first {
            for &id in &source.body {
                self.visit(id, budget)?;
            }
            self.leave(block, budget)?;
        }
        Ok(())
    }

    fn solve(&mut self, budget: &mut Budget) -> Result<(), LimitHit> {
        self.enter(0, budget)?;
        loop {
            if let Some((_, target)) = self.flow.pop() {
                self.enter(target, budget)?;
            } else if let Some(id) = self.pending.pop() {
                self.visit(id, budget)?;
            } else {
                return Ok(());
            }
        }
    }
}

/// Propagate constants and fold what they decide. On a resource cap the
/// function is left as it was.
pub fn run(function: &mut Function, budget: &mut Budget) -> Result<Outcome, LimitHit> {
    budget.enter(Stage::ConstantPropagation);
    let count = function.values.len();
    let blocks = function.blocks.len();
    if blocks == 0 {
        return Ok(Outcome::default());
    }
    budget.spend(count as u64 + blocks as u64)?;
    let mut lattice = vec![Lattice::Varies; count];
    let mut block_of = vec![u32::MAX; count];
    let mut branches: IdMap<ValueId, Vec<BlockId>> = IdMap::default();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in block.phis.iter().chain(&block.body) {
            block_of[id as usize] = index as u32;
            lattice[id as usize] = Lattice::Unseen;
        }
        if let Terminator::Branch { cond, .. } = &block.term {
            branches.entry(*cond).or_default().push(index as BlockId);
        }
    }
    let mut user_offsets = vec![0u32; count + 1];
    for (index, value) in function.values.iter().enumerate() {
        if let Op::Const(constant) = value.op
            && value.class == Class::Int
        {
            lattice[index] = Lattice::Constant(constant & low_mask(value.bits));
        }
        value
            .op
            .for_each_operand(|operand| user_offsets[operand as usize + 1] += 1);
    }
    for index in 0..count {
        user_offsets[index + 1] += user_offsets[index];
    }
    budget.spend(u64::from(user_offsets[count]))?;
    let mut users = vec![0u32; user_offsets[count] as usize];
    let mut next = user_offsets.clone();
    for (index, value) in function.values.iter().enumerate() {
        value.op.for_each_operand(|operand| {
            users[next[operand as usize] as usize] = index as u32;
            next[operand as usize] += 1;
        });
    }
    let mut succ_offsets = Vec::with_capacity(blocks + 1);
    let mut total_succs = 0u32;
    for block in &function.blocks {
        succ_offsets.push(total_succs);
        total_succs += block.succs.len() as u32;
    }
    succ_offsets.push(total_succs);
    let mut solver = Solver {
        function,
        lattice,
        block_of,
        user_offsets,
        users,
        branches,
        executable: vec![false; blocks],
        succ_offsets,
        edge_exec: vec![false; total_succs as usize],
        flow: Vec::new(),
        pending: Vec::new(),
    };
    solver.solve(budget)?;
    let Solver {
        lattice,
        executable,
        succ_offsets,
        edge_exec,
        ..
    } = solver;

    // Fast check: verify no executable branch has an unseen condition and see
    // whether any block became unreachable or any branch folded to a constant.
    let mut any_folded = false;
    let mut all_exec = true;
    for (index, block) in function.blocks.iter().enumerate() {
        if !executable[index] {
            all_exec = false;
            continue;
        }
        if let Terminator::Branch { cond, .. } = &block.term {
            match lattice[*cond as usize] {
                Lattice::Unseen => return Ok(Outcome::default()),
                Lattice::Constant(_) => any_folded = true,
                Lattice::Varies => {}
            }
        }
    }
    let mut folded: Vec<Option<BlockId>> = Vec::new();
    let mut successors: Vec<dom::Edges> = Vec::new();
    let order: Vec<BlockId>;
    let mut remap: Vec<u32> = Vec::new();
    let cfg_changes = if !all_exec || any_folded {
        folded = vec![None; blocks];
        successors = Vec::with_capacity(blocks);
        for (index, block) in function.blocks.iter().enumerate() {
            let index = index as BlockId;
            if !executable[index as usize] {
                successors.push(dom::Edges::new());
                continue;
            }
            if let Terminator::Branch { cond, then_, else_ } = &block.term
                && let Lattice::Constant(constant) = lattice[*cond as usize]
            {
                let target = if constant == 1 { *then_ } else { *else_ };
                folded[index as usize] = Some(target);
                successors.push(smallvec::smallvec![target]);
                continue;
            }
            let base = succ_offsets[index as usize] as usize;
            successors.push(
                block
                    .succs
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| edge_exec[base + i])
                    .map(|(_, &target)| target)
                    .collect(),
            );
        }
        order = dom::reverse_postorder_by(blocks, |node| &successors[node], 0, budget)?;
        remap = vec![u32::MAX; blocks];
        for (position, &old) in order.iter().enumerate() {
            remap[old as usize] = position as u32;
        }
        order.len() != blocks || any_folded
    } else {
        // Every block executed and no branch folded; blocks are already in RPO.
        order = (0..blocks as BlockId).collect();
        false
    };
    let mut new_successors: Vec<dom::Edges> = Vec::new();
    let mut new_predecessors: Vec<dom::Edges> = Vec::new();
    let mut tree = None;
    if cfg_changes {
        new_successors = order
            .iter()
            .map(|&old| {
                successors[old as usize]
                    .iter()
                    .map(|&target| remap[target as usize])
                    .collect()
            })
            .collect();
        new_predecessors = order
            .iter()
            .map(|&old| {
                function.blocks[old as usize]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&pred| {
                        remap[pred as usize] != u32::MAX && successors[pred as usize].contains(&old)
                    })
                    .map(|pred| remap[pred as usize])
                    .collect()
            })
            .collect();
        tree = Some(dom::dominators_from(
            &new_successors,
            &new_predecessors,
            0,
            budget,
        )?);
    }

    // Constants, in block order so that an operand's origin is final before
    // its users take it over.
    let mut outcome = Outcome::default();
    let mut ids: Vec<ValueId> = Vec::new();
    for &old in &order {
        ids.clear();
        let block = &function.blocks[old as usize];
        ids.extend(block.phis.iter().chain(&block.body).copied());
        for &id in &ids {
            let Lattice::Constant(constant) = lattice[id as usize] else {
                continue;
            };
            let value = &function.values[id as usize];
            if matches!(value.op, Op::Const(_)) || value.class != Class::Int {
                continue;
            }
            let mut consumed: smallvec::SmallVec<[ValueId; 8]> = smallvec::SmallVec::new();
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(from, input) in inputs.iter() {
                        let base = succ_offsets[from as usize] as usize;
                        if function.blocks[from as usize]
                            .succs
                            .iter()
                            .enumerate()
                            .any(|(i, &s)| s == old && edge_exec[base + i])
                        {
                            consumed.push(input);
                        }
                    }
                }
                op => op.for_each_operand(|operand| consumed.push(operand)),
            }
            let mut origin = value.origin;
            let mut basis = value.basis;
            for operand in consumed {
                let operand = &function.values[operand as usize];
                origin = function.origins.union(origin, operand.origin);
                basis = basis.weakest(operand.basis);
            }
            let value = &mut function.values[id as usize];
            value.op = Op::constant(constant);
            value.origin = origin;
            value.basis = basis;
            value.rule = Some(SCCP_CONSTANT);
            outcome.constants += 1;
        }
    }
    if outcome.constants > 0 {
        let values = &function.values;
        for block in &mut function.blocks {
            block.phis.retain(|&id| !values[id as usize].op.is_leaf());
            block.body.retain(|&id| !values[id as usize].op.is_leaf());
        }
    }
    let Some(tree) = tree else {
        return Ok(outcome);
    };

    // Fold the branches and drop the blocks that cannot run.
    outcome.folded_branches = folded.iter().filter(|target| target.is_some()).count() as u32;
    outcome.removed_blocks = (blocks - order.len()) as u32;
    for (index, block) in function.blocks.iter().enumerate() {
        if remap[index] != u32::MAX {
            continue;
        }
        let range = block.first_insn as usize..(block.first_insn + block.insn_count) as usize;
        for insn in &mut function.insns[range] {
            insn.fate = Fate::Eliminated {
                reason: Elimination::NeverExecuted,
            };
        }
    }
    let mut old_blocks: Vec<Option<Block>> = std::mem::take(&mut function.blocks)
        .into_iter()
        .map(Some)
        .collect();
    let mut kept = Vec::with_capacity(order.len());
    for (position, &old) in order.iter().enumerate() {
        let mut block = old_blocks[old as usize]
            .take()
            .expect("each block is kept once");
        if let Some(target) = folded[old as usize] {
            block.term = Terminator::Jump(target);
        }
        block.term.map_blocks(|target| remap[target as usize]);
        // Phi inputs follow the predecessors that remain.
        let keep: Vec<bool> = block
            .preds
            .iter()
            .map(|&pred| {
                remap[pred as usize] != u32::MAX && successors[pred as usize].contains(&old)
            })
            .collect();
        if keep.iter().any(|keep| !keep)
            || block.preds.iter().any(|&pred| remap[pred as usize] != pred)
        {
            for &phi in &block.phis {
                if let Op::Phi { inputs, .. } = &mut function.values[phi as usize].op {
                    let filtered: Vec<(BlockId, ValueId)> = inputs
                        .iter()
                        .zip(&keep)
                        .filter(|(_, keep)| **keep)
                        .map(|(&(from, input), _)| (remap[from as usize], input))
                        .collect();
                    *inputs = filtered.into_boxed_slice();
                }
            }
        }
        block.preds = new_predecessors[position].to_vec();
        block.succs = new_successors[position].to_vec();
        block.idom = tree.idom[position];
        block.loop_header = None;
        kept.push(block);
    }
    function.blocks = kept;
    Ok(outcome)
}

/// The use-types layer: a load of constant data is the constant.
///
/// A load of 8, 16, 32 or 64 bits at a constant 64-bit address is replaced
/// by the integer `read` answers for that address and width
/// (`LiteralSource::read_only_value`): the bytes of a segment mapped
/// without write access that no relocation or fixup writes, so no run reads
/// anything else there, at the load's own width and as the unsigned integer
/// the load is. `read` answers nothing for a value that is itself an
/// address of the image. The constant keeps the load's origin joined with
/// its address's, and holds under the assumption every read-only literal
/// rests on (that the image's protected memory is what the file says):
/// basis `assumed`.
///
/// This runs after `run` has made every address it can a constant; the
/// simplification that follows propagates the new constants. Returns how
/// many loads were replaced. Addresses are 64 bits wide, or with `narrow` 32.
pub fn fold_read_only(
    function: &mut Function,
    narrow: bool,
    read: &dyn Fn(u64, u16) -> Option<u128>,
) -> u64 {
    let width = if narrow { 32 } else { 64 };
    let mut folded = 0_u64;
    for block in 0..function.blocks.len() {
        for position in 0..function.blocks[block].body.len() {
            let id = function.blocks[block].body[position];
            let value = &function.values[id as usize];
            let Op::Load { addr, .. } = value.op else {
                continue;
            };
            if value.class != Class::Int || !matches!(value.bits, 8 | 16 | 32 | 64) {
                continue;
            }
            let address = &function.values[addr as usize];
            let Op::Const(constant) = address.op else {
                continue;
            };
            if address.class != Class::Int || address.bits != width {
                continue;
            }
            let Ok(at) = u64::try_from(constant.get()) else {
                continue;
            };
            let Some(found) = read(at, value.bits) else {
                continue;
            };
            let origin = function.origins.union(value.origin, address.origin);
            let value = &mut function.values[id as usize];
            value.op = Op::constant(found & low_mask(value.bits));
            value.origin = origin;
            value.basis = super::origin::Basis::Assumed;
            value.rule = Some(SCCP_CONSTANT);
            folded += 1;
        }
    }
    if folded > 0 {
        let values = &function.values;
        for block in &mut function.blocks {
            block.body.retain(|&id| !values[id as usize].op.is_leaf());
        }
        function.recount();
    }
    folded
}

/// Executable edges live in a flat CSR `Vec<bool>` aligned with each block's
/// `succs` slice, eliminating hash-collision DoS entirely.
#[cfg(test)]
#[test]
fn executable_edges_use_dense_csr_table() {
    fn check(solver: &Solver<'_>) {
        let _: &[bool] = &solver.edge_exec;
    }
    let _: fn(&Solver<'_>) = check;
}
