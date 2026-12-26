//! Functions that do not return, settled over the image's direct-call graph.
//!
//! A function all of whose paths end in a call to a function that does not
//! return does not return either. [`super::proves_no_return`] follows that
//! rule a fixed number of calls deep (`MAX_NORETURN_DEPTH`), so a chain one
//! call longer (`die_oom` calls `die_msg` calls `leave` calls `exit`) went
//! unproven and the caller's text ran on past the call (issue #24). Here the
//! rule is applied to a fixed point instead.
//!
//! The answer for a function depends on the answers for the functions it
//! calls directly, so the functions reachable from the one asked about are
//! visited depth first and settled one strongly connected component of the
//! call graph at a time, callees first (Tarjan's algorithm, with an explicit
//! stack). Within a component every member starts as "may return" and all
//! members are examined again, each against the answers of the round
//! before, until a round changes nothing: the least fixed point, so
//! functions that only call each other are not proven by each other. A
//! component that has not settled after [`MAX_ROUNDS`] rounds is left
//! unproven.
//!
//! Every answer is a function of the image and the address alone: the edges
//! of a function are the direct calls of its own traversal, a component is
//! evaluated in address order, and nothing depends on which function was
//! asked about first or on what is already remembered. That keeps a
//! function's graph, and so its stored artifact, the same in every sweep
//! order. Remembered answers are shared through the image
//! ([`Image::noreturn_closure_proof`]).
//!
//! Bounds: traversals of at most [`super::NORETURN_PROOF_LIMITS`], two per
//! function and one more per round after the first, and [`MAX_ROUNDS`]
//! rounds per component. One question visits every function its answer
//! depends on, each once, and what it settles is remembered, so over a
//! whole image the work is that of two traversals per function. The image
//! remembers at most 1,048,576 answers and one search holds at most
//! [`MAX_OPEN`] unsettled functions; an image past either bound closes its
//! closure: functions not settled by then are answered "may return", which
//! is the answer that ends no path, and which of them were settled before
//! can then depend on what was asked first. The path of a search is kept
//! in pieces and the traversals of at most [`KEPT_GRAPHS`] functions are
//! held at once, so a call chain of any depth asks for no large
//! allocation.

use std::collections::{BTreeMap, HashMap};

use super::{
    FunctionGraph, InstructionSet, NoReturnProof, closure_limits, direct_record_target,
    examine_no_return, hybrid_scope, named_noreturn_target, noreturn_calls_by, proof_evidence,
    proof_graph, stub_slot,
};
use crate::image::Image;

/// Rounds in which the members of one component are examined again.
const MAX_ROUNDS: usize = 8;
/// Functions one search may hold unsettled: on its depth-first path, or
/// left by it and waiting for their component.
const MAX_OPEN: usize = 1 << 19;
/// Functions on the path whose traversal is kept for their examination;
/// the others are traversed again then.
const KEPT_GRAPHS: usize = 64;
/// Entries in one piece of a [`Pieces`] stack.
const PIECE: usize = 1024;

/// Whether the closure answers for this image and instruction set: an
/// A64 or x86-64 function outside an ARM64X scope. The caller decides
/// which images use it at all (`AnalysisProfile::Current` on ELF).
pub(super) fn applies(isa: InstructionSet) -> bool {
    matches!(
        isa,
        InstructionSet::X86
            | InstructionSet::Aarch64
            | InstructionSet::Power(_)
            | InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu)
    ) && !hybrid_scope::active()
}

/// Calls in `graph` that evidence says do not return, as
/// [`super::noreturn_calls`] reports them, with callee proofs taken from
/// the closure.
pub(super) fn calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    noreturn_calls_by(image, graph, isa, true, &mut |target| {
        target_evidence(image, target, isa)
    })
    .into_iter()
    .map(|(address, evidence, _)| (address, evidence))
    .collect()
}

/// Why a call to `target` does not return, and whether that also needs
/// evidence at the call site: a well-known name, or the closure's proof.
fn target_evidence(image: &Image, target: u64, isa: InstructionSet) -> Option<(String, bool)> {
    named_noreturn_target(image, target, isa)
        .or_else(|| proof(image, target, isa).map(proof_evidence))
}

/// The closure's proof that the function at `target` does not return.
pub(super) fn proof(image: &Image, target: u64, isa: InstructionSet) -> Option<NoReturnProof> {
    let limits = closure_limits::active();
    // Mach-O varies by the treatment of truncated traversals, ELF by
    // whether a system call continues. Each image has only one format,
    // so its two existing slots suffice. The latter never changes limits.
    let slot = limits || super::linux_syscalls::active();
    if let Some(known) = image.noreturn_closure_proof(target, slot) {
        return known;
    }
    if image.noreturn_closure_closed(slot) || !is_candidate(image, target, isa) {
        return None;
    }
    let mut search = Search {
        image,
        isa,
        limits,
        slot,
        unstored: HashMap::new(),
        open: HashMap::new(),
        callees: Vec::new(),
        visited: 0,
        kept: 0,
    };
    search.settle(target);
    search.known(target).flatten()
}

/// Whether `target` can be examined at all.
fn is_candidate(image: &Image, target: u64, isa: InstructionSet) -> bool {
    isa.is_aligned(target) && image.is_executable_address(target)
}

/// Whether `target` is a stub that jumps through an import slot. A call to
/// one returns unless the import's name says otherwise
/// ([`named_noreturn_target`]): nothing in the image can prove more about
/// the function another image provides.
fn is_import_stub(image: &Image, target: u64, isa: InstructionSet) -> bool {
    stub_slot(image, target, isa).is_some()
}

/// A stack kept in pieces of [`PIECE`] entries, so that a deep path does
/// not ask for one large allocation.
struct Pieces<T> {
    /// No piece is empty.
    pieces: Vec<Vec<T>>,
    len: usize,
}

impl<T> Pieces<T> {
    fn new() -> Self {
        Self {
            pieces: Vec::new(),
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, value: T) {
        if self.pieces.last().is_none_or(|piece| piece.len() == PIECE) {
            self.pieces.push(Vec::with_capacity(PIECE));
        }
        if let Some(piece) = self.pieces.last_mut() {
            piece.push(value);
            self.len += 1;
        }
    }

    fn pop(&mut self) -> Option<T> {
        let piece = self.pieces.last_mut()?;
        let value = piece.pop();
        if piece.is_empty() {
            self.pieces.pop();
        }
        self.len -= usize::from(value.is_some());
        value
    }

    fn last_mut(&mut self) -> Option<&mut T> {
        self.pieces.last_mut()?.last_mut()
    }
}

/// One function on the depth-first path.
struct Frame {
    target: u64,
    /// Its traversal with every call falling through, when it is kept.
    graph: Option<Box<FunctionGraph>>,
    /// How many functions were waiting for their component when this one
    /// was entered: the ones after them were reached from it.
    waiting: usize,
    /// Where the functions it calls directly, that its answer may depend
    /// on, start in [`Search::callees`]; they end where its first entered
    /// callee's start, or at the end while it is the last of the path.
    callees: usize,
    /// The next of them to visit.
    next: usize,
    /// Visit number, and the lowest visit number reachable from it.
    index: usize,
    low: usize,
}

struct Search<'a> {
    image: &'a Image,
    isa: InstructionSet,
    /// Whether to examine truncated Mach-O traversals.
    limits: bool,
    /// The cache slot for this image and proof setting.
    slot: bool,
    /// Answers the image did not take because its closure closed during
    /// this search (see the module's bounds): kept so that the search ends
    /// with what it found.
    unstored: HashMap<u64, Option<NoReturnProof>>,
    /// Visit numbers of the functions on the path or in a component that
    /// is not settled yet.
    open: HashMap<u64, usize>,
    /// The callees of the functions on the path, each function's after its
    /// caller's.
    callees: Vec<u64>,
    visited: usize,
    /// Traversals held by the path and the waiting functions.
    kept: usize,
}

impl Search<'_> {
    fn known(&self, target: u64) -> Option<Option<NoReturnProof>> {
        self.unstored
            .get(&target)
            .copied()
            .or_else(|| self.image.noreturn_closure_proof(target, self.slot))
    }

    /// Settle the answers of one component and remember them for the
    /// image, together. The image refuses once its closure is closed: an
    /// answer settled after that may be "may return" only because the
    /// search stopped looking.
    fn conclude(&mut self, answers: &[(u64, Option<NoReturnProof>)]) {
        if !self
            .image
            .record_noreturn_closure_proofs(answers, self.slot)
        {
            self.unstored.extend(answers.iter().copied());
        }
    }

    /// Whether a direct call to `callee` certainly returns as far as this
    /// image can tell: see [`is_import_stub`].
    fn returns(&self, callee: u64) -> bool {
        is_import_stub(self.image, callee, self.isa)
            && named_noreturn_target(self.image, callee, self.isa).is_none()
    }

    /// Whether the indirect call at `index` of `block` is a call of PE code
    /// through an import slot whose well-known name says it does not
    /// return (`ExitProcess`, `abort`, ...): PE code calls an import
    /// through its slot, where ELF code calls a PLT stub directly. Only PE
    /// images ask, so the answers for ELF images stay as they were.
    fn ends_through_slot(&self, block: &super::Block, index: usize) -> bool {
        self.image.info.format == "pe"
            && crate::pe_import_calls::find_slot(self.isa, block, index)
                .is_some_and(|slot| self.image.noreturn_slot_name(slot.slot_address).is_some())
    }

    /// Start on `target`: a frame when its answer depends on its callees,
    /// none when it is settled at once.
    fn enter(&mut self, target: u64, waiting: usize) -> Option<Frame> {
        if self.open.len() >= MAX_OPEN {
            self.image.close_noreturn_closure(self.slot);
        }
        if self.image.noreturn_closure_closed(self.slot) {
            self.unstored.insert(target, None);
            return None;
        }
        self.visited += 1;
        let graph = proof_graph(self.image, target, self.isa, &BTreeMap::new())
            .ok()
            .filter(|graph| {
                // A Mach-O arm64 path also ends at a branch to the stub of
                // an import that does not return (`super::darwin_ends`).
                let ends = super::darwin_ends::Ends::of(self.image, self.isa, graph);
                !returns_whatever_its_callees_do(
                    graph,
                    self.isa,
                    self.limits && stopped_at_limit(graph),
                    |callee| self.returns(callee),
                    |block, index| {
                        self.ends_through_slot(block, index)
                            || ends.enters_stub(self.isa, &block.instructions[index])
                    },
                )
            });
        let Some(graph) = graph else {
            self.conclude(&[(target, None)]);
            return None;
        };
        let start = self.callees.len();
        self.callees.extend(
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter(|record| record.flow == "call")
                .filter_map(|record| direct_record_target(self.isa, record)),
        );
        self.callees[start..].sort_unstable();
        let mut kept = start;
        for at in start..self.callees.len() {
            let callee = self.callees[at];
            if (kept == start || self.callees[kept - 1] != callee)
                && is_candidate(self.image, callee, self.isa)
                && named_noreturn_target(self.image, callee, self.isa).is_none()
                && !is_import_stub(self.image, callee, self.isa)
            {
                self.callees[kept] = callee;
                kept += 1;
            }
        }
        self.callees.truncate(kept);
        let index = self.visited;
        self.open.insert(target, index);
        let graph = (self.kept < KEPT_GRAPHS).then(|| {
            self.kept += 1;
            Box::new(graph)
        });
        Some(Frame {
            target,
            graph,
            waiting,
            callees: start,
            next: start,
            index,
            low: index,
        })
    }

    /// Settle `root` and everything its answer depends on.
    fn settle(&mut self, root: u64) {
        let mut path: Pieces<Frame> = Pieces::new();
        // Functions left by the path whose component is not settled yet,
        // in the order they were left.
        let mut pending: Pieces<(u64, Option<Box<FunctionGraph>>)> = Pieces::new();
        if let Some(frame) = self.enter(root, 0) {
            path.push(frame);
        }
        while let Some(frame) = path.last_mut() {
            if let Some(&callee) = self.callees.get(frame.next) {
                frame.next += 1;
                if self.known(callee).is_some() {
                    continue;
                }
                if let Some(&index) = self.open.get(&callee) {
                    frame.low = frame.low.min(index);
                    continue;
                }
                if let Some(entered) = self.enter(callee, pending.len()) {
                    path.push(entered);
                }
                continue;
            }
            let Some(frame) = path.pop() else {
                break;
            };
            self.callees.truncate(frame.callees);
            if let Some(caller) = path.last_mut() {
                caller.low = caller.low.min(frame.low);
            }
            pending.push((frame.target, frame.graph));
            if frame.low == frame.index {
                // The first function of its component to be entered: the
                // members are the functions reached from it that no
                // component has taken, all left by the path before it.
                let mut members = Vec::new();
                while pending.len() > frame.waiting {
                    members.extend(pending.pop());
                }
                members.sort_unstable_by_key(|(target, _)| *target);
                self.evaluate(&members);
                for (target, graph) in &members {
                    self.open.remove(target);
                    self.kept -= usize::from(graph.is_some());
                }
            }
        }
    }

    /// Settle the members of one component, callees of other components
    /// being settled already.
    fn evaluate(&mut self, members: &[(u64, Option<Box<FunctionGraph>>)]) {
        let mut facts: BTreeMap<u64, Option<NoReturnProof>> =
            members.iter().map(|(target, _)| (*target, None)).collect();
        let mut settled = false;
        for _ in 0..MAX_ROUNDS {
            let mut asked_member = false;
            let next: BTreeMap<u64, Option<NoReturnProof>> = members
                .iter()
                .map(|(target, kept)| {
                    let again;
                    let graph = match kept {
                        Some(graph) => Some(&**graph),
                        None => {
                            again = proof_graph(self.image, *target, self.isa, &BTreeMap::new());
                            again.as_ref().ok()
                        }
                    };
                    let proof = graph
                        .and_then(|graph| self.examine(*target, graph, &facts, &mut asked_member));
                    (*target, proof)
                })
                .collect();
            // A round that asked about no member cannot change with them.
            settled = next == facts || !asked_member;
            facts = next;
            if settled {
                break;
            }
        }
        let answers: Vec<(u64, Option<NoReturnProof>)> = facts
            .into_iter()
            .map(|(target, proof)| (target, proof.filter(|_| settled)))
            .collect();
        self.conclude(&answers);
    }

    /// Examine one function with the answers of `facts` for the members of
    /// its own component and the settled answers for every other callee.
    fn examine(
        &self,
        target: u64,
        graph: &FunctionGraph,
        facts: &BTreeMap<u64, Option<NoReturnProof>>,
        asked_member: &mut bool,
    ) -> Option<NoReturnProof> {
        let (image, isa) = (self.image, self.isa);
        // A PE x64 callee is grounded only where no handler covers it
        // (`handler_free`): a call in it that raises (`_CxxThrowException`)
        // then leaves it as surely as one that exits, and counts. ELF
        // callees keep the rule they had.
        let catchable_weak = image.info.format != "pe";
        let strengths = noreturn_calls_by(image, graph, isa, catchable_weak, &mut |callee| {
            named_noreturn_target(image, callee, isa).or_else(|| {
                let proof = match facts.get(&callee) {
                    Some(fact) => {
                        *asked_member = true;
                        *fact
                    }
                    None => self.known(callee).flatten(),
                };
                proof.map(proof_evidence)
            })
        });
        // Only a Mach-O arm64 image of `AnalysisProfile::Current` (or
        // `PreSystemSummaries`, `PreCalleeKeeps`, `PreClosureLimits` or
        // `PreTindexChanges`) settles its calls over
        // the closure, and it also ends a path at the Darwin ends of
        // `super::darwin_ends`.
        let darwin_ends = image.info.format == "macho";
        examine_no_return(
            image,
            target,
            isa,
            graph,
            strengths,
            darwin_ends,
            |judged| handler_free(image, target, judged),
        )
    }
}

/// Whether no exception handler covers the function at `target` or any
/// call of `graph`: each lies in a frame description entry without a
/// language-specific data area, or in none, by an unwind index that was
/// read (see [`crate::unwind_fragments::UnwindCover`]); on PE x64, in a
/// row of the exception directory whose `UNWIND_INFO` declares no handler
/// and no chain, or in none (`Image::pe_x64_handler_cover`). What a call
/// raises then leaves the function, so no landing pad or exception filter
/// of its own can turn a path that ends in a call that does not return
/// into one that returns.
fn handler_free(image: &Image, target: u64, graph: &FunctionGraph) -> bool {
    let Some(cover) = image
        .unwind_cover()
        .or_else(|| image.pe_x64_handler_cover().map(|pe| &pe.cover))
    else {
        return false;
    };
    cover.handler_free(target)
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
            .all(|record| cover.handler_free(record.address))
}

/// Whether the traversal of `graph` stopped at its limits, leaving
/// successors it did not decode.
fn stopped_at_limit(graph: &FunctionGraph) -> bool {
    graph.warnings.iter().any(|warning| {
        warning.starts_with("instruction limit ") || warning.starts_with("block limit ")
    })
}

/// Whether `graph`, a traversal with every call falling through, reaches
/// something other than a call that could end a path, without a direct
/// call on the way that might not return: a return, a jump the traversal
/// did not resolve, a successor outside the graph. No answer about a callee
/// removes such a path, so the function is not proven whatever its callees
/// do, and they need not be visited for it. `returns` names the direct
/// call targets known to return; `ends` names the indirect calls and the
/// direct branches (by block and index) whose own evidence ends a path.
///
/// Under [`closure_limits`] (`truncated`, the traversal stopped at its
/// limits) a successor the traversal did not decode is no such path: it
/// may lie past a call that does not return, as it does for dyld's
/// `__assert_rtn`, whose first traversal spends the limit in the functions
/// after it. The examination then decides, on a traversal whose proven
/// calls end their paths; it proves nothing unless that traversal is
/// complete. Earlier profiles take such a function to return.
fn returns_whatever_its_callees_do(
    graph: &FunctionGraph,
    isa: InstructionSet,
    truncated: bool,
    returns: impl Fn(u64) -> bool,
    ends: impl Fn(&super::Block, usize) -> bool,
) -> bool {
    let block_at = |address: u64| {
        graph
            .blocks
            .binary_search_by_key(&address, |block| block.start)
            .ok()
    };
    let Some(entry) = block_at(graph.entry) else {
        return true;
    };
    let mut seen = vec![false; graph.blocks.len()];
    let mut work = vec![entry];
    seen[entry] = true;
    while let Some(index) = work.pop() {
        let block = &graph.blocks[index];
        let mut ended = false;
        for (index, record) in block.instructions.iter().enumerate() {
            match record.flow.as_str() {
                "indirect_call" | "branch" if ends(block, index) => {
                    ended = true;
                    break;
                }
                "next" | "indirect_call" | "conditional_branch" | "branch" => {}
                // A direct call may be one that does not return, unless
                // its target is known to return.
                "call" => match direct_record_target(isa, record) {
                    Some(callee) if returns(callee) => {}
                    Some(_) => {
                        ended = true;
                        break;
                    }
                    None => return true,
                },
                // Whether a trap ends the path for good is for the
                // examination to say.
                "trap" => {
                    ended = true;
                    break;
                }
                _ => return true,
            }
        }
        if ended {
            continue;
        }
        for &successor in &block.successors {
            let Some(next) = block_at(successor) else {
                if truncated {
                    continue;
                }
                return true;
            };
            if !seen[next] {
                seen[next] = true;
                work.push(next);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::{AnalysisProfile, Limits, analyze_function_with_profile};
    use super::*;
    use crate::strings::{fixtures, import_fixture};

    const LEAF: u64 = 0x1000;
    /// `CHAIN[n]` calls `CHAIN[n - 1]`; `CHAIN[0]` calls `LEAF`.
    const CHAIN: [u64; 5] = [0x1010, 0x1020, 0x1030, 0x1040, 0x1050];
    const MUTUAL: [u64; 2] = [0x1060, 0x1070];
    const RECURSIVE: u64 = 0x1080;
    const RETURNS: u64 = 0x1090;
    const LIMITS: Limits = Limits {
        max_instructions: 64,
        max_blocks: 16,
    };

    /// x86-64 code at 0x1000, one function every 16 bytes:
    ///
    /// - `LEAF`: `ud2`, which nothing returns from;
    /// - `CHAIN[n]`: `call` the one before, then `int3`: it does not return
    ///   exactly when its callee does not (an `int3` can be continued, so
    ///   it proves nothing by itself, but it shows at the call site that
    ///   nothing was meant to run after the call);
    /// - `MUTUAL`: two such functions that call each other;
    /// - `RECURSIVE`: `call` itself, then `ret`;
    /// - `RETURNS`: `call CHAIN[4]` behind a conditional jump, then `ret`.
    fn code() -> Vec<u8> {
        let mut code = vec![0x90_u8; 0xa0];
        let at = |address: u64| (address - 0x1000) as usize;
        let call = |code: &mut Vec<u8>, from: u64, to: u64, then: &[u8]| {
            let start = at(from);
            code[start] = 0xe8;
            let relative = (to as i64 - (from as i64 + 5)) as i32;
            code[start + 1..start + 5].copy_from_slice(&relative.to_le_bytes());
            code[start + 5..start + 5 + then.len()].copy_from_slice(then);
        };
        code[at(LEAF)..at(LEAF) + 2].copy_from_slice(&[0x0f, 0x0b]);
        call(&mut code, CHAIN[0], LEAF, &[0xcc]);
        for pair in CHAIN.windows(2) {
            call(&mut code, pair[1], pair[0], &[0xcc]);
        }
        call(&mut code, MUTUAL[0], MUTUAL[1], &[0xcc]);
        call(&mut code, MUTUAL[1], MUTUAL[0], &[0xcc]);
        call(&mut code, RECURSIVE, RECURSIVE, &[0xc3]);
        // je +5; call CHAIN[4]; ret
        let returns = at(RETURNS);
        code[returns..returns + 2].copy_from_slice(&[0x74, 0x05]);
        call(&mut code, RETURNS + 2, CHAIN[4], &[0xc3]);
        code
    }

    fn with_image<T>(name: &str, test: impl FnOnce(&Image) -> T) -> T {
        let root = fixtures::Scratch::new(name);
        let binary_id = import_fixture(&root.0, &fixtures::elf64_code(&code()));
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        test(&image)
    }

    /// Every answer of the closure for the test image, asked in `order`.
    fn answers(name: &str, order: &[u64]) -> BTreeMap<u64, Option<NoReturnProof>> {
        with_image(name, |image| {
            order
                .iter()
                .map(|&target| (target, proof(image, target, InstructionSet::X86)))
                .collect()
        })
    }

    fn all() -> Vec<u64> {
        let mut all = vec![LEAF, RECURSIVE, RETURNS];
        all.extend(CHAIN);
        all.extend(MUTUAL);
        all.sort_unstable();
        all
    }

    /// A chain of any length is settled: each function's one path ends in a
    /// call to a function already proven. Functions that only call each
    /// other are not proven by each other, and neither is a function with
    /// a path to a return.
    #[test]
    fn a_chain_is_proven_to_its_end_and_a_cycle_is_not() {
        let found = answers("closure-chain", &all());
        let leaf = found[&LEAF].expect("ud2 does not return");
        assert!(leaf.call_free && leaf.stands_alone());
        for link in CHAIN {
            let proof = found[&link].unwrap_or_else(|| panic!("0x{link:x} is not proven"));
            // The call alone: its fallthrough, the int3, is not reached.
            assert_eq!(proof.instructions, 1, "0x{link:x}");
            // No unwind index says that no handler covers the function, so
            // the proof needs the call site to agree.
            assert!(!proof.call_free && !proof.grounded, "0x{link:x}");
        }
        for unproven in [MUTUAL[0], MUTUAL[1], RECURSIVE, RETURNS] {
            assert_eq!(found[&unproven], None, "0x{unproven:x}");
        }
    }

    /// The answers do not depend on which function is asked about first:
    /// a graph, and so a stored artifact, is the same in every sweep order.
    #[test]
    fn the_answers_are_the_same_in_any_order() {
        let ascending = all();
        let mut descending = ascending.clone();
        descending.reverse();
        let mut inside_out = vec![MUTUAL[1], CHAIN[2], RETURNS, CHAIN[4], MUTUAL[0]];
        inside_out.extend(ascending.iter().copied());
        let first = answers("closure-ascending", &ascending);
        assert_eq!(first, answers("closure-descending", &descending));
        assert_eq!(first, answers("closure-inside-out", &inside_out));
        // Asked alone, with nothing remembered.
        for &target in &ascending {
            let alone = answers(&format!("closure-alone-{target:x}"), &[target]);
            assert_eq!(alone[&target], first[&target], "0x{target:x}");
        }
    }

    /// `Current` cuts the call at the end of the chain, five calls from the
    /// `ud2`; the profile of sweeps before v130 looks two calls deep, falls
    /// through into the `int3` as it always did, and keeps its graph.
    #[test]
    fn only_current_graphs_use_the_closure() {
        with_image("closure-profiles", |image| {
            let graph = |profile| {
                analyze_function_with_profile(image, CHAIN[4], LIMITS, profile, None).unwrap()
            };
            let current = graph(AnalysisProfile::Current);
            assert_eq!(current.noreturn_calls(), [CHAIN[4]]);
            assert_eq!(current.instruction_count, 1);
            assert!(
                current.warnings.iter().any(|warning| warning
                    == "noreturn: call at 0x1050 to 0x1040: none of the 1 instructions \
                        reachable from it returns, and a trap follows the call at 0x1055"),
                "{:?}",
                current.warnings
            );
            for earlier in [
                AnalysisProfile::PreXbeKernelImports,
                AnalysisProfile::PrePeUnwindInCode,
            ] {
                let earlier = graph(earlier);
                assert!(earlier.noreturn_calls().is_empty());
                assert_eq!(earlier.instruction_count, 2);
            }
            // Two calls from the `ud2` both rules agree.
            for profile in [
                AnalysisProfile::Current,
                AnalysisProfile::PreXbeKernelImports,
            ] {
                let near =
                    analyze_function_with_profile(image, CHAIN[1], LIMITS, profile, None).unwrap();
                assert_eq!(near.noreturn_calls(), [CHAIN[1]]);
            }
            // A call to a proven function that the caller can skip.
            let returns = analyze_function_with_profile(
                image,
                RETURNS,
                LIMITS,
                AnalysisProfile::Current,
                None,
            )
            .unwrap();
            assert!(
                returns.noreturn_calls().is_empty(),
                "no trap follows that call"
            );
        });
    }

    /// A closed closure settles nothing more: a function it had not settled
    /// is answered "may return", which ends no path, and a settled answer
    /// stays.
    #[test]
    fn a_closed_closure_answers_may_return_for_what_it_had_not_settled() {
        with_image("closure-closed", |image| {
            assert!(proof(image, CHAIN[0], InstructionSet::X86).is_some());
            image.close_noreturn_closure(false);
            assert!(image.noreturn_closure_closed(false));
            // Settled before: remembered.
            assert!(proof(image, CHAIN[0], InstructionSet::X86).is_some());
            assert!(proof(image, LEAF, InstructionSet::X86).is_some());
            // Not settled before: not proven now, and nothing is recorded.
            assert_eq!(proof(image, CHAIN[4], InstructionSet::X86), None);
            assert_eq!(image.noreturn_closure_proof(CHAIN[4], false), None);
            assert!(!image.record_noreturn_closure_proofs(&[(CHAIN[4], None)], false));
            let graph = analyze_function_with_profile(
                image,
                CHAIN[4],
                LIMITS,
                AnalysisProfile::Current,
                None,
            )
            .unwrap();
            assert!(graph.noreturn_calls().is_empty());
            assert_eq!(graph.instruction_count, 2);
        });
    }

    /// The pieces of a deep path behave as one stack.
    #[test]
    fn a_stack_in_pieces_pops_what_was_pushed_across_its_pieces() {
        let mut stack = Pieces::new();
        assert_eq!((stack.len(), stack.pop()), (0, None::<usize>));
        let count = 2 * PIECE + 3;
        for value in 0..count {
            stack.push(value);
        }
        assert_eq!(stack.len(), count);
        assert_eq!(stack.last_mut().copied(), Some(count - 1));
        for value in (PIECE - 1..count).rev() {
            assert_eq!(stack.pop(), Some(value));
        }
        assert_eq!(stack.len(), PIECE - 1);
        stack.push(7);
        assert_eq!(stack.pop(), Some(7));
        for value in (0..PIECE - 1).rev() {
            assert_eq!(stack.pop(), Some(value));
        }
        assert_eq!((stack.len(), stack.pop()), (0, None));
        assert!(stack.last_mut().is_none());
    }

    /// A Mach-O arm64 image whose `__text` (0x100000300 to 0x1000013c0)
    /// holds:
    ///
    /// - `_main` (`NEVER`, 0x100000300): `brk #1`, which nothing returns
    ///   from;
    /// - `_local_helper` (`CALLER`, 0x100000304): `bl TRUNCATED; brk #1`;
    /// - `TRUNCATED` (0x10000030c): `cbnz x0, 0x100000314; nop;
    ///   bl _main`, then 300 `nop`s and `ret`.
    ///
    /// The first traversal of `TRUNCATED`, every call falling through,
    /// follows the taken branch first and runs on through the `nop`s past
    /// `NORETURN_PROOF_LIMITS` before it decodes the `nop` at 0x100000310,
    /// as the one of dyld's `__assert_rtn` does.
    fn truncated_image_bytes() -> Vec<u8> {
        const TEXT_END: usize = 0x13c0;
        const LINKEDIT: usize = 0x1400;
        let put32 = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let put64 = |bytes: &mut [u8], at: usize, value: u64| {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        };
        let mut bytes = fixtures::macho64();
        let linkedit_data = bytes[0x400..0x500].to_vec();
        bytes.resize(LINKEDIT + 0x100, 0);
        bytes[0x300..LINKEDIT].fill(0);
        bytes[LINKEDIT..].copy_from_slice(&linkedit_data);
        put32(&mut bytes, 4, 0x0100_000c); // CPU_TYPE_ARM64
        put32(&mut bytes, 8, 0); // CPU_SUBTYPE_ARM64_ALL
        // __TEXT: vmsize and filesize; __text and __cstring.
        let text = 0x20;
        put64(&mut bytes, text + 32, 0x2000);
        put64(&mut bytes, text + 48, LINKEDIT as u64);
        put64(&mut bytes, text + 72 + 40, (TEXT_END - 0x300) as u64);
        put64(&mut bytes, text + 152 + 32, 0x1_0000_0000 + TEXT_END as u64);
        put32(&mut bytes, text + 152 + 48, TEXT_END as u32);
        // __LINKEDIT and the symbol and string tables in it.
        let linkedit = text + 232;
        put64(&mut bytes, linkedit + 24, 0x1_0000_2000);
        put64(&mut bytes, linkedit + 40, LINKEDIT as u64);
        let symtab = linkedit + 72;
        put32(&mut bytes, symtab + 8, LINKEDIT as u32);
        put32(&mut bytes, symtab + 16, LINKEDIT as u32 + 0x40);
        // _local_helper's n_value.
        put64(&mut bytes, LINKEDIT + 8, CALLER);
        let at = |address: u64| (address - 0x1_0000_0000) as usize;
        let bl =
            |from: u64, to: u64| 0x9400_0000 | ((to.wrapping_sub(from) >> 2) as u32 & 0x03ff_ffff);
        put32(&mut bytes, at(NEVER), 0xd420_0020);
        put32(&mut bytes, at(CALLER), bl(CALLER, TRUNCATED));
        put32(&mut bytes, at(CALLER) + 4, 0xd420_0020);
        put32(&mut bytes, at(TRUNCATED), 0xb500_0040); // cbnz x0, +8
        put32(&mut bytes, at(TRUNCATED) + 4, 0xd503_201f);
        put32(&mut bytes, at(TRUNCATED) + 8, bl(TRUNCATED + 8, NEVER));
        for index in 0..300 {
            put32(&mut bytes, at(TRUNCATED) + 12 + index * 4, 0xd503_201f);
        }
        put32(&mut bytes, at(TRUNCATED) + 12 + 300 * 4, 0xd65f_03c0);
        bytes
    }

    const NEVER: u64 = 0x1_0000_0300;
    const CALLER: u64 = 0x1_0000_0304;
    const TRUNCATED: u64 = 0x1_0000_030c;

    /// The no-return warnings of `_local_helper`'s graph.
    fn caller_noreturn(image: &Image, profile: AnalysisProfile) -> Vec<String> {
        analyze_function_with_profile(image, CALLER, LIMITS, profile, None)
            .unwrap()
            .warnings
            .into_iter()
            .filter(|warning| warning.starts_with("noreturn: "))
            .collect()
    }

    /// Under `Current` (sweeps from v158) the truncated first traversal of
    /// `TRUNCATED` is examined, and its cut traversal (the `nop`, then the
    /// call of `_main`, which ends the path) proves it does not return;
    /// `PreClosureLimits` (sweeps v156 and v157) took it to return. One
    /// image asked under both, in either order, answers each as a fresh
    /// image does: the image keeps the closure of each setting apart.
    #[test]
    fn a_truncated_first_traversal_is_examined_only_under_current() {
        let with_macho = |name: &str, test: &mut dyn FnMut(&Image)| {
            let root = fixtures::Scratch::new(name);
            let binary_id = import_fixture(&root.0, &truncated_image_bytes());
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            test(&Image::open(&snapshot).unwrap());
        };
        let profiles = [AnalysisProfile::PreClosureLimits, AnalysisProfile::Current];
        let mut fresh = Vec::new();
        for profile in profiles {
            with_macho("closure-limits-fresh", &mut |image| {
                fresh.push(caller_noreturn(image, profile));
            });
        }
        assert!(fresh[0].is_empty(), "{fresh:?}");
        assert_eq!(fresh[1].len(), 1, "{fresh:?}");
        assert!(
            fresh[1][0].starts_with(&format!(
                "noreturn: call at 0x{CALLER:x} to 0x{TRUNCATED:x}: "
            )),
            "{fresh:?}"
        );
        for order in [[0, 1, 0, 1], [1, 0, 1, 0]] {
            with_macho("closure-limits-shared", &mut |image| {
                for index in order {
                    assert_eq!(caller_noreturn(image, profiles[index]), fresh[index]);
                }
            });
        }
    }
}
