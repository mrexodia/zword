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
//! stack). Within a component every member starts as "may return", and
//! members are examined against the answers found so far until none
//! changes: the least fixed point, so functions that only call each other
//! are not proven by each other.
//!
//! There is one such point, and every order of examination reaches it,
//! because an examination under more answers never finds less. An answer has
//! three values: no proof, a proof that needs the call site, and one that
//! stands alone ([`NoReturnProof::stands_alone`]). For a direct call to `C`:
//!
//! - Where the site shows that nothing continues ([`super::dead_fallthrough`])
//!   the call ends its path if `C` is proven at all, and a proof that is to
//!   be grounded has to have a `C` that stands alone there. Rising from no
//!   proof to a weak one cuts the path; it takes nothing away, since a call
//!   not proven at such a site already denied the ground.
//! - Elsewhere the path runs on unless `C` stands alone, which cuts it.
//!
//! So a higher answer only ever cuts, and of less code more is true: that it
//! holds no return, no trap (or, in Mach-O code from 0.2.7 on, none that a call
//! leads to without a condition, [`super::every_trap_is_decided`]), no indirect
//! transfer, no call that denies the ground and no call a handler covers. What
//! a proof needs besides, a call that is reached and stands alone, is only lost
//! where another such call cut the way to it. The evidence of names and of the
//! code before a call is read from the first traversal and stays the same
//! throughout. Whether the function makes a call at all (`call_free`) does too:
//! a cut leaves its call in the graph. And a cut traversal cannot reach a limit
//! that a larger, proven one did not: a proven graph has no indirect jump, so
//! each later one is a part of it.
//!
//! In Mach-O code (x86-64 from 0.2.6 on, AArch64 from 0.2.7 on,
//! [`super::landing_pad_proofs`]) the functions with an exception table
//! are examined with their landing pads: each is a further entry of the
//! traversal, and every rule above holds for the code it reaches as well.
//! Elsewhere a call in such a function never gives a proof that stands alone
//! ([`handler_free`]), because what the call raises may be caught there. Here a
//! handler that returns is a path to a return like any other, and one that
//! resumes the unwinding or ends the process is none. Every pad of the table
//! is taken, whichever calls it is for. Where not all are known
//! ([`Search::landing_pads`]) the function may return.
//!
//! And a component of such an image takes the greatest solution, not the least:
//! every member starts as one that never returns, and those whose examination
//! does not bear that out are dropped until none is left to drop. Landing pads
//! make cycles that need it. In Rust's core library `panic_nounwind_fmt` has a
//! pad that calls `panic_cannot_unwind`, which calls `panic_nounwind`, which
//! calls `panic_nounwind_fmt`, and 17 more functions of the standard library
//! that never return rest on these three. The greatest solution is no less a
//! proof. Say a member returned, and take the first return of any member. Its
//! function ran to a return instruction from its entry or a landing pad. The
//! graph it was examined on holds no such path, so the path passed a call that
//! is cut there, and the callee returned before. That callee is a member that
//! returned earlier, or one of another component that was proven not to
//! return.
//!
//! There is one greatest solution, by the same argument as for the least one:
//! an examination under fewer answers never finds more. But the answers on the
//! way to it are no proofs. Where the bound on the later rounds is reached, the
//! least solution is taken instead.
//!
//! A component is settled only up to a size, and what the rounds after the
//! first may traverse is bounded. Past either limit a member without a proof
//! is answered "may return", which ends no path.
//!
//! The size ([`MAX_CYCLE_WORK`]) is the work of the first round, which
//! examines every member once. It is counted while the component is
//! collected, and of one past the limit no member is examined. The members
//! and the work of each are read from the image alone, so this answer too is
//! the same wherever a search enters. The number of functions a search holds
//! open would not do for a limit: it depends on where the search began.
//!
//! The later rounds are bounded by [`MAX_REPEATED_WORK`]. A member is
//! examined again in every round after one in which a callee of it rose in a
//! way that matters to it, so in a component where each has 30 calls that
//! nothing continues behind, each could be examined 30 times. Before the
//! round that would pass the bound the search stops: the proofs found by
//! then stay.
//!
//! - Every proof is valid when it is made. An examination takes a callee
//!   without an answer for one that may return, so it rests on what is
//!   proven already, and the rounds that are left out could only add to
//!   that. What is lost is a proof, or the strength of one.
//! - Every search stops before the same round. The members and their calls
//!   are read from the image alone, and the answers of all other callees are
//!   settled before (and are the same by this argument). So each round, whose
//!   members and answers follow from those of the round before, is the same,
//!   and so is its work: a member counts with the traversals an examination
//!   makes that kept none of them, also where the search has kept them. Which
//!   ones it kept is the one thing that depends on where it entered the
//!   component.
//!
//! The bound is a multiple of what the first round traversed, so it grows
//! with the component. A fixed number would have to be large enough for the
//! largest one, and a file of many components that each reach it would take
//! as many times as long. And since a round examines a member at most once,
//! a component that settles in [`MAX_REPEATED_WORK`] rounds after the first
//! never reaches it.
//!
//! Before 0.2.5 ([`super::call_cycles`] off) all members were examined in
//! every round, a component that had not settled after [`MAX_ROUNDS`]
//! rounds was left unproven, and a call not proven yet was followed into the
//! function after it, whose calls then counted for or against the ground.
//! That rule can stop at a point above the least one, or at none; saved
//! plans keep it.
//!
//! Every answer is a function of the image and the address alone: the edges
//! of a function are the direct calls of its own traversal, a component is
//! evaluated in address order, and nothing depends on which function was
//! asked about first or on what is already remembered. That keeps a
//! function's graph, and so its stored artifact, the same in every sweep
//! order. Remembered answers are shared through the image
//! ([`Image::noreturn_closure_proof`]), also between threads that settle
//! the same component at the same time. A component is remembered in one
//! step, so while a search holds some of its members open another can
//! settle all of it, and the search then finds the callees it had not
//! visited yet remembered and passes them by. What it collects is still
//! part of that one component (a missed edge can only split one), so when a
//! member of it is remembered by then all are, and it takes those answers
//! instead of evaluating the part alone.
//!
//! In ARM32 code (from 0.2.5 on) a function is proven only for calls from its
//! own instruction set: one that changes it (`BLX`) enters code that a
//! traversal made for the caller's does not read, and a veneer ends in a jump
//! through a register. A conditional call ends no path. A function that only
//! weak symbols name proves nothing, since another definition may take its
//! place. What a call runs on into there is mostly the constants of the
//! function itself, so a site also shows that nothing continues where a
//! constant that the function loads stands behind the call
//! ([`super::Literals`]).
//!
//! A first traversal follows every call into the code after it, so behind a
//! call of `exit` it can spend its limits in the functions laid out next,
//! before it comes to the function's own other paths. From 0.2.5 on one that
//! stops at its limits is therefore made again, ending at the calls a
//! well-known name says do not return ([`Search::traverse`]). Only at those:
//! what a name says never changes, where an answer of the closure may still
//! rise, and the first traversal has to be the same for every answer. A
//! function whose limits are spent behind any other call stays unproven.
//!
//! Bounds: traversals of at most [`super::NORETURN_PROOF_LIMITS`], three per
//! function ([`MAX_NAMED_ROUNDS`] more where the first stops at its limits, and
//! where landing pads are read then one with [`super::WIDE_PROOF_LIMITS`] and the
//! examination too, and those again where they were not kept), and in the later rounds of a
//! component [`MAX_REPEATED_WORK`] times what its first round makes of them,
//! which is at most [`MAX_CYCLE_WORK`] instructions. That also bounds the
//! list of the calls between the members, one entry of eight bytes for each.
//! One question visits every function its answer depends on, each once, and
//! what it settles is remembered, so these are also the bounds for a whole
//! image. The image remembers at most 1,048,576 answers and one search holds
//! at most [`MAX_OPEN`] unsettled functions; an image past either bound closes its
//! closure: functions not settled by then are answered "may return", which
//! is the answer that ends no path, and which of them were settled before
//! can then depend on what was asked first. The path of a search is kept
//! in pieces and the traversals of at most [`KEPT_GRAPHS`] functions, of at most
//! [`KEPT_INSTRUCTIONS`] instructions together, are held at once, so a call chain
//! of any depth asks for no large allocation.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use super::{
    FunctionGraph, InstructionRecord, InstructionSet, Limits, Literals, NoReturnProof, Reach,
    called_function, closure_limits, examine_no_return, hybrid_scope, is_conditional_arm_call,
    named_noreturn_target, noreturn_calls_by, observed_arm_mode_with, proof_evidence, proof_graph,
    record_reads_own_address, record_target, stays_in_isa, stub_slot,
};
use crate::arm32::ArmMode;
use crate::image::{ClosureSlot, Image};

/// Rounds in which the members of one component are examined again, for
/// the plans of releases before 0.2.5.
const MAX_ROUNDS: usize = 8;
/// How often a traversal that stops at its limits is made again to end at
/// the calls known by name that the one before it met.
const MAX_NAMED_ROUNDS: usize = 4;
/// The largest component that is settled, by the work of its first round in
/// instructions (see the module's text). The largest in 64 real files, 57
/// functions of Lua, takes 19,870.
const MAX_CYCLE_WORK: usize = 1 << 19;
/// How many times the work of its first round the later rounds of a
/// component may do together (see the module's text). The most in the same
/// files is 2.43 times.
const MAX_REPEATED_WORK: usize = 8;
/// Functions one search may hold unsettled: on its depth-first path, or
/// left by it and waiting for their component. No more can be open than an
/// image has functions that are called directly: 16,750 in the largest of
/// the same files. Past it the answers depend on what was asked first.
const MAX_OPEN: usize = 1 << 19;
/// Functions on the path whose traversal is kept for their examination;
/// the others are traversed again then.
const KEPT_GRAPHS: usize = 64;
/// Instructions of the traversals kept at once: what [`KEPT_GRAPHS`] of them can
/// have within [`super::NORETURN_PROOF_LIMITS`]. One within
/// [`super::WIDE_PROOF_LIMITS`] can have four times as many, and every worker of a
/// sweep has a search of its own.
const KEPT_INSTRUCTIONS: usize = 16_384;
// Only the wide limits reach the total. Raised, the others would make ELF and PE
// code traverse functions again that it has kept so far.
const _: () =
    assert!(KEPT_GRAPHS * super::NORETURN_PROOF_LIMITS.max_instructions <= KEPT_INSTRUCTIONS);
/// Entries in one piece of a [`Pieces`] stack.
const PIECE: usize = 1024;

/// Whether the closure answers for this image and instruction set: an
/// A64, x86-64, i386, RISC-V, PowerPC or ARM32 function outside an ARM64X
/// scope. The caller decides which images use it at all
/// (`AnalysisProfile::Current` on ELF; those neither x86-64 nor AArch64 from
/// 0.2.5 on, [`super::settles_later_elf_calls`] and
/// [`super::settles_arm32_calls`]; Mach-O x86-64 from 0.2.6 on,
/// [`super::takes_outputs_026`]), or 16-bit x86 of a DOS program, not of an
/// NE module.
pub(super) fn applies(isa: InstructionSet) -> bool {
    match isa {
        InstructionSet::X86
        | InstructionSet::X86_32
        | InstructionSet::X86_16
        | InstructionSet::Aarch64
        | InstructionSet::Riscv(_)
        | InstructionSet::Power(_)
        | InstructionSet::Arm32(_)
        | InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu) => !hybrid_scope::active(),
        _ => false,
    }
}

/// Calls in `graph` that evidence says do not return, as
/// [`super::noreturn_calls`] reports them, with callee proofs taken from
/// the closure.
pub(super) fn calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    noreturn_calls_by(image, graph, isa, true, &mut |target, call| {
        target_evidence(image, target, isa, call)
    })
    .into_iter()
    .map(|(address, evidence, _)| (address, evidence))
    .collect()
}

/// Why `call`, which enters `target`, does not return, and whether that also
/// needs evidence at the call site: a well-known name, or the closure's proof.
fn target_evidence(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    call: &InstructionRecord,
) -> Option<(String, bool)> {
    let slot = slot(image, isa);
    // Only a function that no name decides is ever settled (this is where
    // every search starts, and [`Search::enter`] visits no other), so the name
    // of a settled one is not looked for again: most calls are to one, and the
    // code at a target has to be read to know that it is no import stub.
    if let Some(known) = image.noreturn_closure_proof(target, slot)
        && stays_in_isa(isa, call)
    {
        return known.map(|proof| proof_evidence(image, proof));
    }
    named_noreturn_target(image, target, isa).or_else(|| {
        stays_in_isa(isa, call)
            .then(|| proof(image, target, isa))
            .flatten()
            .map(|proof| proof_evidence(image, proof))
    })
}

/// Where the image keeps the closure's answers for what this thread analyzes.
fn slot(image: &Image, isa: InstructionSet) -> ClosureSlot {
    // Mach-O varies by the treatment of truncated traversals, ELF by
    // whether a system call continues, ARM32 by the instruction set. Each
    // image has only one format and machine, so one bit of the slot serves
    // all of them. The latter two never change limits.
    ClosureSlot {
        traversal: match isa {
            InstructionSet::Arm32(mode) => mode == ArmMode::Thumb,
            _ => closure_limits::active() || super::linux_syscalls::active(),
        },
        cycles: super::call_cycles::active(),
        pads: super::landing_pad_proofs::active(),
        traps: super::decides_by_traps(image),
    }
}

/// The closure's proof that the function at `target` does not return.
pub(super) fn proof(image: &Image, target: u64, isa: InstructionSet) -> Option<NoReturnProof> {
    let slot = slot(image, isa);
    if let Some(known) = image.noreturn_closure_proof(target, slot) {
        return known;
    }
    if image.noreturn_closure_closed(slot) || !is_candidate(image, target, isa) {
        return None;
    }
    let mut search = Search {
        image,
        isa,
        limits: closure_limits::active(),
        slot,
        cycles: slot.cycles,
        unstored: HashMap::new(),
        open: HashMap::new(),
        kinds: RefCell::default(),
        callees: Vec::new(),
        visited: 0,
        kept: 0,
        kept_instructions: 0,
    };
    search.settle(target);
    debug_assert_eq!((search.kept, search.kept_instructions), (0, 0));
    search.known(target).flatten()
}

/// Whether `target` can be examined at all, as code of the instruction set
/// `isa`. An ARM32 function that the image declares to be of the other one
/// cannot, and one that only weak symbols name proves nothing: another
/// definition may take its place.
fn is_candidate(image: &Image, target: u64, isa: InstructionSet) -> bool {
    isa.is_aligned(target)
        && image.is_executable_address(target)
        && match isa {
            InstructionSet::Arm32(mode) => {
                observed_arm_mode_with(image, target, true).is_none_or(|declared| declared == mode)
                    && !image.arm32_weak_function(target)
            }
            _ => true,
        }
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

/// What a function's callees and its examination are read from
/// ([`Search::traverse`]).
struct Traversal {
    /// The code reached from the function and its landing pads, every call
    /// falling through but those of `named`.
    graph: FunctionGraph,
    /// See [`Search::landing_pads`].
    pads: Option<Box<[u64]>>,
    /// The bounds of `graph`, and of the traversals cut out of it.
    limits: Limits,
    /// The calls known by name that end their paths in `graph`, as
    /// [`noreturn_calls_by`] reports them; none where the first traversal
    /// kept within its limits.
    named: Vec<(u64, String, bool)>,
    /// The instructions an examination traverses that did not keep `graph`:
    /// those of each traversal up to it, and as many as the graph that is
    /// judged, which is cut out of it, can have.
    work: usize,
}

impl Traversal {
    fn reach(&self) -> Reach<'_> {
        Reach {
            pads: self.pads.as_deref(),
            limits: self.limits,
        }
    }
}

/// What the code and the name at the target of a call say of it by themselves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A well-known name, its own or that of the import behind it, says that
    /// it does not return ([`named_noreturn_target`]).
    Named,
    /// Another import stub ([`is_import_stub`]).
    Stub,
    /// A function whose answer is in its code.
    Function,
}

/// The [`Kind`] of each target asked about, two bits for every address of a
/// stretch of 32: calls lie as close as four bytes, and so can their targets.
#[derive(Default)]
struct Kinds(HashMap<u64, u64>);

impl Kinds {
    fn get(&self, target: u64) -> Option<Kind> {
        let row = self.0.get(&(target / 32))?;
        match row >> (target % 32 * 2) & 3 {
            1 => Some(Kind::Named),
            2 => Some(Kind::Stub),
            3 => Some(Kind::Function),
            _ => None,
        }
    }

    fn keep(&mut self, target: u64, kind: Kind) {
        let bits = match kind {
            Kind::Named => 1,
            Kind::Stub => 2,
            Kind::Function => 3,
        };
        *self.0.entry(target / 32).or_default() |= bits << (target % 32 * 2);
    }
}

/// One function on the depth-first path.
struct Frame {
    target: u64,
    /// Its first traversal, when it is kept.
    graph: Option<Box<Traversal>>,
    /// How many functions were waiting for their component when this one
    /// was entered: the ones after them were reached from it.
    waiting: u32,
    /// Its [`Traversal::work`], and that of those of them that are left.
    work: u32,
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
    slot: ClosureSlot,
    /// Whether the search settles as 0.2.5 does ([`super::call_cycles`]).
    cycles: bool,
    /// Answers the image did not take because its closure closed during
    /// this search (see the module's bounds): kept so that the search ends
    /// with what it found.
    unstored: HashMap<u64, Option<NoReturnProof>>,
    /// Visit numbers of the functions on the path or in a component that
    /// is not settled yet.
    open: HashMap<u64, usize>,
    /// The kinds of the targets asked about: the traversals of neighbours
    /// overlap, and every caller of a function asks the same of it.
    kinds: RefCell<Kinds>,
    /// The callees of the functions on the path, each function's after its
    /// caller's.
    callees: Vec<u64>,
    visited: usize,
    /// Traversals held by the path and the waiting functions, and the
    /// instructions of them all.
    kept: usize,
    kept_instructions: usize,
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

    /// The [`Kind`] of `callee`, read from the image once in a search.
    fn kind(&self, callee: u64) -> Kind {
        if let Some(kind) = self.kinds.borrow().get(callee) {
            return kind;
        }
        let kind = if named_noreturn_target(self.image, callee, self.isa).is_some() {
            Kind::Named
        } else if is_import_stub(self.image, callee, self.isa) {
            Kind::Stub
        } else {
            Kind::Function
        };
        self.kinds.borrow_mut().keep(callee, kind);
        kind
    }

    /// [`named_noreturn_target`], looked for only where there is one.
    fn named(&self, callee: u64) -> Option<(String, bool)> {
        (self.kind(callee) == Kind::Named)
            .then(|| named_noreturn_target(self.image, callee, self.isa))
            .flatten()
    }

    /// Whether a direct call to `callee` certainly returns as far as this
    /// image can tell: see [`is_import_stub`]. One of `error` does not where
    /// its status is a constant other than zero, which the examination reads
    /// (`super::exiting_error`). Before 0.2.5 a function whose last call is
    /// such a one was never examined for it.
    fn returns(&self, callee: u64) -> bool {
        self.kind(callee) == Kind::Stub
            && !(self.cycles
                && super::exiting_error::import(self.image, callee, self.isa).is_some())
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

    /// Whether evidence that names a routine that raises leaves a proof
    /// weak. A PE x64 callee, and a Mach-O one where landing pads are read, is
    /// grounded only where no handler covers it ([`handler_free`]): a call in it
    /// that raises (`_CxxThrowException`, `__cxa_throw`) then leaves it as surely
    /// as one that exits, and counts. ELF callees, and those of Mach-O arm64
    /// before 0.2.7, keep the rule they had.
    fn catchable_weak(&self) -> bool {
        self.image.info.format != "pe" && !self.slot.pads
    }

    /// The landing pads of the function at `target`, from which code of it runs
    /// that its entry need not reach; none where nothing says that it has an
    /// exception table. Only Mach-O images are asked, x86-64 ones and from 0.2.7
    /// on AArch64 ones. An error where it has a table and its pads are not all
    /// known: such a function may return.
    fn landing_pads(&self, target: u64) -> Result<Option<Box<[u64]>>, &'static str> {
        if !self.slot.pads {
            return Ok(None);
        }
        let row = (self.image.macho_handlers(true)).and_then(|tables| tables.handled(target));
        let Some(row) = row else {
            return Ok(None);
        };
        let table = row.table.ok_or("its exception table is not known")?;
        if row.range.start != target {
            return Err("its unwind row starts in front of it");
        }
        let pads =
            crate::decompile::unwind_parts::all_landing_pads(self.image, table, row.range.clone())?;
        if pads.iter().all(|&pad| self.isa.is_aligned(pad)) {
            Ok(Some(pads))
        } else {
            Err("a landing pad is no address of an instruction")
        }
    }

    /// The traversal of `target` that its callees and its examination are
    /// read from. Every call falls through, so that no answer of the closure
    /// is in it and it is the same for all of them.
    ///
    /// From 0.2.5 on a traversal that stops at its limits is made again, now
    /// ending at the calls it met that are known by name (see the module's
    /// text), until it keeps within them or meets no more such calls. An end
    /// has the strength the same call has in a traversal that kept within its
    /// limits: one that raises something stays weak on ELF, and the
    /// examination judges the ends that a path still reaches. The call of a
    /// failed stack check alone is no reason to look again. Any function may
    /// make it, and one that does nearly always has a path that returns.
    ///
    /// Where landing pads are read, one that still stops is made once more with
    /// [`super::WIDE_PROOF_LIMITS`], if no return was met.
    ///
    /// A traversal that stops at its limits all the same says so, and
    /// [`examine_no_return`] proves nothing from one that is not whole.
    fn traverse(&self, target: u64) -> Option<Traversal> {
        let (image, isa) = (self.image, self.isa);
        let pads = self.landing_pads(target).ok()?;
        let entries = pads.as_deref().unwrap_or_default();
        let mut reach = Reach {
            pads: pads.as_deref(),
            ..Reach::default()
        };
        let mut graph = proof_graph(image, target, reach, isa, &BTreeMap::new()).ok()?;
        let mut work = graph.instruction_count;
        let mut named: Vec<(u64, String, bool)> = Vec::new();
        let ends = |named: &[(u64, String, bool)]| -> BTreeMap<u64, String> {
            named
                .iter()
                .map(|(address, evidence, _)| (*address, evidence.clone()))
                .collect()
        };
        // Earlier releases neither made it again nor counted its work.
        let mut stopped = self.cycles && stopped_at_limit(&graph);
        for _ in 0..MAX_NAMED_ROUNDS {
            if !stopped || self.returns_anyway(&graph, entries, true) {
                break;
            }
            let met = noreturn_calls_by(
                image,
                &graph,
                isa,
                self.catchable_weak(),
                &mut |callee, _| self.named(callee),
            );
            if met
                .iter()
                .all(|(_, evidence, _)| evidence.contains("__stack_chk_fail"))
            {
                break;
            }
            named.extend(met);
            graph = proof_graph(image, target, reach, isa, &ends(&named)).ok()?;
            work += graph.instruction_count;
            stopped = stopped_at_limit(&graph);
        }
        if stopped && self.slot.pads && !self.returns_anyway(&graph, entries, true) {
            reach.limits = super::WIDE_PROOF_LIMITS;
            graph = proof_graph(image, target, reach, isa, &ends(&named)).ok()?;
            work += graph.instruction_count;
            stopped = stopped_at_limit(&graph);
        }
        let limits = reach.limits;
        // A traversal that stopped can lack the path that makes the status
        // of an `error` unknown.
        if !named.is_empty() {
            let ends = named
                .iter()
                .map(|(address, evidence, _)| (*address, &**evidence));
            if !super::ends_without_ground(image, &graph, isa, ends).is_empty() {
                return None;
            }
        }
        // Cut at an end proven later, a traversal that stopped at its limits
        // can hold other code than before.
        work += if stopped {
            limits.max_instructions
        } else {
            graph.instruction_count
        };
        Some(Traversal {
            graph,
            pads,
            limits,
            named,
            work,
        })
    }

    /// [`returns_whatever_its_callees_do`] for a traversal of this search.
    fn returns_anyway(&self, graph: &FunctionGraph, pads: &[u64], truncated: bool) -> bool {
        // A Mach-O arm64 path also ends at a branch to the stub of an
        // import that does not return (`super::darwin_ends`).
        let ends = super::darwin_ends::Ends::of(self.image, self.isa, graph);
        returns_whatever_its_callees_do(
            graph,
            pads,
            self.isa,
            |record| record_target(self.image, self.isa, record),
            truncated,
            |record, callee| {
                self.returns(callee) || record_reads_own_address(self.image, record, callee)
            },
            |block, index| {
                self.ends_through_slot(block, index)
                    || ends.enters_stub(self.isa, &block.instructions[index])
            },
        )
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
        let traversal = self.traverse(target).filter(|first| {
            let stopped = self.limits && stopped_at_limit(&first.graph);
            !self.returns_anyway(
                &first.graph,
                first.pads.as_deref().unwrap_or_default(),
                stopped,
            )
        });
        let Some(traversal) = traversal else {
            self.conclude(&[(target, None)]);
            return None;
        };
        let start = self.callees.len();
        self.callees.extend(
            traversal
                .graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .filter(|record| {
                    if record.flow == "call" {
                        stays_in_isa(self.isa, record)
                    } else if record.flow == "branch" && !record.successors.is_empty() {
                        // External tail-call branch cut at a symbol/function boundary.
                        record.successors.iter().all(|succ| {
                            traversal
                                .graph
                                .blocks
                                .binary_search_by_key(succ, |b| b.start)
                                .is_err()
                        })
                    } else {
                        false
                    }
                })
                .filter_map(|record| called_function(self.image, self.isa, record)),
        );
        self.callees[start..].sort_unstable();
        let mut kept = start;
        for at in start..self.callees.len() {
            let callee = self.callees[at];
            // One that is settled is not visited.
            if (kept == start || self.callees[kept - 1] != callee)
                && self.known(callee).is_none()
                && is_candidate(self.image, callee, self.isa)
                && self.kind(callee) == Kind::Function
            {
                self.callees[kept] = callee;
                kept += 1;
            }
        }
        self.callees.truncate(kept);
        let index = self.visited;
        self.open.insert(target, index);
        let work = traversal.work as u32;
        let instructions = self.kept_instructions + traversal.graph.instruction_count;
        let graph = (self.kept < KEPT_GRAPHS && instructions <= kept_instructions()).then(|| {
            self.kept += 1;
            self.kept_instructions = instructions;
            #[cfg(test)]
            tests::KEPT_MOST.with(|most| most.set(most.get().max(instructions)));
            Box::new(traversal)
        });
        Some(Frame {
            target,
            graph,
            // At most [`MAX_OPEN`].
            waiting: waiting as u32,
            work,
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
        let mut pending: Pieces<(u64, Option<Box<Traversal>>)> = Pieces::new();
        if let Some(frame) = self.enter(root, 0) {
            path.push(frame);
            #[cfg(test)]
            tests::entered(self.image, root);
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
                    #[cfg(test)]
                    tests::entered(self.image, callee);
                }
                continue;
            }
            let Some(frame) = path.pop() else {
                break;
            };
            self.callees.truncate(frame.callees);
            if let Some(caller) = path.last_mut() {
                caller.low = caller.low.min(frame.low);
                // What is left waiting is of the caller's component, as far
                // as that is known.
                if frame.low < frame.index {
                    caller.work = caller.work.saturating_add(frame.work);
                }
            }
            pending.push((frame.target, frame.graph));
            if frame.low == frame.index {
                // The first function of its component to be entered: the
                // members are the functions reached from it that no
                // component has taken, all left by the path before it.
                let mut members = Vec::new();
                while pending.len() > frame.waiting as usize {
                    members.extend(pending.pop());
                }
                members.sort_unstable_by_key(|(target, _)| *target);
                // Another search may have settled the component meanwhile
                // (see the module's text): its answers stand.
                if members
                    .iter()
                    .all(|(target, _)| self.known(*target).is_none())
                {
                    if self.cycles {
                        self.settle_component(&members, frame.work as usize);
                    } else {
                        self.evaluate(&members);
                    }
                }
                for (target, graph) in &members {
                    self.open.remove(target);
                    if let Some(first) = graph {
                        self.kept -= 1;
                        self.kept_instructions -= first.graph.instruction_count;
                    }
                }
            }
        }
    }

    /// Settle the members of one component, callees of other components
    /// being settled already ([`least_answers`], or where landing pads are read
    /// [`greatest_answers`]). `work` is that of its first round, and one past
    /// [`MAX_CYCLE_WORK`] is not examined at all.
    fn settle_component(&mut self, members: &[(u64, Option<Box<Traversal>>)], work: usize) {
        #[cfg(test)]
        tests::EVALUATED.with(|count| count.set(count.get() + 1));
        if work > max_cycle_work() {
            self.conclude(
                &members
                    .iter()
                    .map(|(target, _)| (*target, None))
                    .collect::<Vec<_>>(),
            );
            return;
        }
        let targets: Vec<u64> = members.iter().map(|(target, _)| *target).collect();
        // Only landing pads make the cycles that need it (see the module's text).
        let settled = if self.slot.pads {
            greatest_answers
        } else {
            least_answers
        };
        let answers = settled(&targets, &mut |index, facts, asked| {
            let (target, kept) = &members[index];
            let again;
            let first = match kept {
                Some(first) => Some(&**first),
                None => {
                    again = self.traverse(*target);
                    again.as_ref()
                }
            };
            first.map_or((None, 0), |first| {
                (self.examine(*target, first, facts, asked), first.work)
            })
        });
        #[cfg(test)]
        assert_eq!(tests::WORK.get().0, work);
        self.conclude(&answers.into_iter().collect::<Vec<_>>());
    }

    /// [`Self::settle_component`] as releases before 0.2.5 did it, for the
    /// plans they saved: at most [`MAX_ROUNDS`] rounds over all members, and
    /// no proof in a component that has not settled by then.
    fn evaluate(&mut self, members: &[(u64, Option<Box<Traversal>>)]) {
        #[cfg(test)]
        tests::EVALUATED.with(|count| count.set(count.get() + 1));
        let mut facts: BTreeMap<u64, Option<NoReturnProof>> =
            members.iter().map(|(target, _)| (*target, None)).collect();
        let mut settled = false;
        for _ in 0..MAX_ROUNDS {
            let mut asked_member = false;
            let next: BTreeMap<u64, Option<NoReturnProof>> = members
                .iter()
                .map(|(target, kept)| {
                    let again;
                    let first = match kept {
                        Some(first) => Some(&**first),
                        None => {
                            again = self.traverse(*target);
                            again.as_ref()
                        }
                    };
                    let proof = first.and_then(|first| {
                        self.examine(*target, first, &facts, &mut |_, _| asked_member = true)
                    });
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
    /// `asked_member` is told each member asked about, and can ask whether
    /// code goes on behind the call.
    fn examine(
        &self,
        target: u64,
        first: &Traversal,
        facts: &BTreeMap<u64, Option<NoReturnProof>>,
        asked_member: &mut Asked<'_>,
    ) -> Option<NoReturnProof> {
        let (image, isa) = (self.image, self.isa);
        let Traversal { graph, named, .. } = first;
        let literals = Literals::default();
        let mut strengths = noreturn_calls_by(
            image,
            graph,
            isa,
            self.catchable_weak(),
            &mut |callee, call| {
                self.named(callee).or_else(|| {
                    if !stays_in_isa(isa, call) {
                        return None;
                    }
                    let proof = match facts.get(&callee) {
                        Some(fact) => {
                            asked_member(callee, &|| {
                                literals.continues_after(image, graph, isa, call)
                            });
                            *fact
                        }
                        None => self.known(callee).flatten(),
                    };
                    proof.map(|proof| proof_evidence(image, proof))
                })
            },
        );
        // The ends of the traversal have no successor in it, so the calls
        // above are others. Without any, the traversal that ends at all of
        // them is this one.
        let ended = strengths.is_empty();
        strengths.extend(named.iter().cloned());
        // A Mach-O arm64 image also ends a path at the Darwin ends of
        // `super::darwin_ends`, which finds none in x86-64 code.
        let darwin_ends = image.info.format == "macho";
        examine_no_return(
            image,
            target,
            first.reach(),
            isa,
            graph,
            ended,
            strengths,
            self.cycles,
            darwin_ends,
            |judged| handler_free(image, target, judged),
        )
    }
}

/// The answers of a component's members, by address.
type Answers = BTreeMap<u64, Option<NoReturnProof>>;

/// Gives the proof of one member, by index, under the given answers, and its
/// work.
type Examine<'a> =
    dyn FnMut(usize, &Answers, &mut Asked<'_>) -> (Option<NoReturnProof>, usize) + 'a;

/// Told a member that is asked about, with whether code goes on behind the
/// call that asks.
type Asked<'a> = dyn FnMut(u64, &dyn Fn() -> bool) + 'a;

/// How much a proof lets a caller conclude: nothing, that the call ends its
/// path where the call site agrees, or that it always does.
fn rank(proof: Option<NoReturnProof>) -> u8 {
    proof.map_or(0, |proof| 1 + u8::from(proof.stands_alone()))
}

/// [`KEPT_INSTRUCTIONS`], which a test may lower.
fn kept_instructions() -> usize {
    #[cfg(test)]
    return tests::KEPT_LIMIT.get();
    #[cfg(not(test))]
    KEPT_INSTRUCTIONS
}

/// [`MAX_CYCLE_WORK`], which a test may lower.
fn max_cycle_work() -> usize {
    #[cfg(test)]
    return tests::CYCLE_WORK.get();
    #[cfg(not(test))]
    MAX_CYCLE_WORK
}

/// Marks a call in [`least_answers`] that code continues behind. The other
/// calls of the same member sort before it.
const CONTINUES: u32 = 1 << 31;

/// Settle a component of `members`, sorted by address: the least solution
/// (see the module's text).
///
/// Every member starts as "may return". A rank never falls and rises twice at
/// most, so the rounds of [`answers_from`] end by themselves, after one
/// examination for each member and at most two for each member it calls. Where
/// they end at the limit of their work instead, the answers of the round
/// before are the result: valid, but not all there are.
fn least_answers(members: &[u64], examine: &mut Examine<'_>) -> Answers {
    answers_from(members, None, examine).0
}

/// Settle a component of `members`, sorted by address: the greatest solution
/// (see the module's text).
///
/// Every member starts as one that never returns, and a rank only falls. The
/// answers of a round are no proof before the rounds have ended by themselves,
/// so past the limit of their work the least solution is the result.
fn greatest_answers(members: &[u64], examine: &mut Examine<'_>) -> Answers {
    let never = NoReturnProof {
        instructions: 0,
        call_free: false,
        grounded: true,
        traps: false,
        landing_pads: false,
        ends_program: false,
    };
    let (answers, stopped) = answers_from(members, Some(never), examine);
    if stopped {
        least_answers(members, examine)
    } else {
        answers
    }
}

/// Examine the members of a component, sorted by address, until no answer
/// changes, and say whether the limit of the work came first. All answers are
/// `start` before the first round. `examine` names every member it asks about
/// with whether code goes on behind the call; neither its work nor these calls
/// depend on the answers.
///
/// The first round examines all of them, a later one those that a member whose
/// [`rank`] changed in the round before is news to. That is every member that
/// calls it, once its proof stands alone or where it stood alone before. While
/// it rises and needs the call site, it is only those with a call that nothing
/// continues behind: at any other it is no evidence ([`noreturn_calls_by`]), as
/// before the proof. Nothing else an examination reads has changed, so each
/// proof left at the end is that of an examination with the final answers.
///
/// The rounds also end before one with which the work of all later rounds
/// would pass [`MAX_REPEATED_WORK`] times that of the first.
fn answers_from(
    members: &[u64],
    start: Option<NoReturnProof>,
    examine: &mut Examine<'_>,
) -> (Answers, bool) {
    let falls = start.is_some();
    let mut answers: Answers = members.iter().map(|&target| (target, start)).collect();
    // Each member called and the member that calls it, by index, with
    // [`CONTINUES`] in the latter; sorted. A search holds fewer functions
    // than that bit ([`MAX_OPEN`]).
    let mut callers: Vec<(u32, u32)> = Vec::new();
    let mut found = Vec::with_capacity(members.len());
    let mut work = Vec::with_capacity(members.len());
    for index in 0..members.len() {
        let (proof, traversed) = examine(index, &answers, &mut |callee, continues| {
            if let Ok(callee) = members.binary_search(&callee) {
                let mark = if continues() { CONTINUES } else { 0 };
                callers.push((callee as u32, index as u32 | mark));
            }
        });
        found.push((index, proof));
        work.push(traversed);
    }
    callers.sort_unstable();
    callers.dedup();
    let first: usize = work.iter().sum();
    let limit = first.saturating_mul(MAX_REPEATED_WORK);
    let mut repeated = 0;
    loop {
        let mut due = Vec::new();
        for (index, proof) in found.drain(..) {
            let target = members[index];
            let before = rank(answers.insert(target, proof).flatten());
            debug_assert!(
                rank(proof) == before || (rank(proof) < before) == falls,
                "0x{target:x} changed its proof the wrong way"
            );
            if rank(proof) != before {
                let changed = index as u32;
                let start = callers.partition_point(|&(callee, _)| callee < changed);
                let end = if !falls && rank(proof) == 1 {
                    callers.partition_point(|&call| call < (changed, CONTINUES))
                } else {
                    callers.partition_point(|&(callee, _)| callee <= changed)
                };
                due.extend(
                    callers[start..end]
                        .iter()
                        .map(|&(_, caller)| (caller & !CONTINUES) as usize),
                );
                #[cfg(test)]
                tests::PASSED_BY.with(|count| {
                    let all = callers.partition_point(|&(callee, _)| callee <= changed);
                    count.set(count.get() + all - end);
                });
            }
        }
        due.sort_unstable();
        due.dedup();
        let round: usize = due.iter().map(|&index| work[index]).sum();
        let stopped = round > limit - repeated;
        if due.is_empty() || stopped {
            #[cfg(test)]
            tests::WORK.set((first, repeated, stopped));
            return (answers, stopped);
        }
        repeated += round;
        for index in due {
            let (proof, _) = examine(index, &answers, &mut |_, _| {});
            found.push((index, proof));
        }
    }
}

/// Whether no exception handler covers the function at `target` or any
/// call of `graph`: each lies in a frame description entry without a
/// language-specific data area, or in none, by an unwind index that was
/// read (see [`crate::unwind_fragments::UnwindCover`]); on PE x64, in a
/// row of the exception directory whose `UNWIND_INFO` declares no handler
/// and no chain, or in none (`Image::pe_x64_handler_cover`); in Mach-O code
/// (AArch64 from 0.2.5 on, x86-64 from 0.2.6 on), in rows of its unwind tables
/// that name no exception table, for a function that `LC_FUNCTION_STARTS`
/// lists (`Image::macho_handlers`). What a call
/// raises then leaves the function, so no landing pad or exception filter
/// of its own can turn a path that ends in a call that does not return
/// into one that returns. Where landing pads are read, those of the function
/// itself are entries of `graph`, and its own table counts, too.
fn handler_free(image: &Image, target: u64, graph: &FunctionGraph) -> bool {
    let mut calls = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
        .map(|record| record.address);
    if image.info.format == "macho" {
        return super::call_cycles::active()
            && image
                .macho_handlers(super::landing_pad_proofs::active())
                .is_some_and(|tables| tables.covers(target, calls));
    }
    let Some(cover) = image
        .unwind_cover()
        .or_else(|| image.pe_x64_handler_cover().map(|pe| &pe.cover))
    else {
        return image.cell_ppu_without_unwind_tables();
    };
    cover.handler_free(target) && calls.all(|address| cover.handler_free(address))
}

/// Whether the traversal of `graph` stopped at its limits, leaving
/// successors it did not decode.
pub(super) fn stopped_at_limit(graph: &FunctionGraph) -> bool {
    graph.warnings.iter().any(|warning| {
        warning.starts_with("instruction limit ") || warning.starts_with("block limit ")
    })
}

/// Whether `graph`, a traversal with every call falling through, reaches from
/// its entry or one of the landing pads `pads` something other than a call
/// that could end a path, without a direct call on the way that might not
/// return: a return, a jump the traversal did not resolve, a successor
/// outside the graph. No answer about a callee removes such a path, so the
/// function is not proven whatever its callees do, and they need not be
/// visited for it. `target` gives the target of a direct
/// call; `returns` names the direct
/// calls known to return, by record and target; `ends` names the indirect
/// calls and the direct branches (by block and index) whose own evidence
/// ends a path.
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
    pads: &[u64],
    isa: InstructionSet,
    target: impl Fn(&InstructionRecord) -> Option<u64>,
    truncated: bool,
    returns: impl Fn(&InstructionRecord, u64) -> bool,
    ends: impl Fn(&super::Block, usize) -> bool,
) -> bool {
    let block_at = |address: u64| {
        graph
            .blocks
            .binary_search_by_key(&address, |block| block.start)
            .ok()
    };
    let mut seen = vec![false; graph.blocks.len()];
    let mut work = Vec::new();
    for &entry in [graph.entry].iter().chain(pads) {
        let Some(entry) = block_at(entry) else {
            return true;
        };
        seen[entry] = true;
        work.push(entry);
    }
    while let Some(index) = work.pop() {
        let block = &graph.blocks[index];
        let mut ended = false;
        for (index, record) in block.instructions.iter().enumerate() {
            match record.flow.as_str() {
                "indirect_call" | "branch" if ends(block, index) => {
                    ended = true;
                    break;
                }
                // External tail-call branch (target outside this graph's blocks):
                // behaves like a tail call to `callee` rather than an unknown escape.
                "branch"
                    if !record.successors.is_empty()
                        && record.successors.iter().all(|s| block_at(*s).is_none()) =>
                {
                    match direct_record_target(isa, record) {
                        Some(callee) if returns(record, callee) => return true,
                        Some(_) => {
                            ended = true;
                            break;
                        }
                        None => return true,
                    }
                }
                "next" | "indirect_call" | "conditional_branch" | "branch" => {}
                // One that a condition can pass over ends no path.
                "call" if is_conditional_arm_call(isa, record) => {}
                // A direct call may be one that does not return, unless
                // its target is known to return.
                "call" => match target(record) {
                    Some(callee) if returns(record, callee) => {}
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
    use std::cell::Cell;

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

    /// What a search on this thread does once it has opened a function.
    type Hook = fn(&Image);

    thread_local! {
        static HOOK: Cell<Option<(u64, Hook)>> = const { Cell::new(None) };
        /// Components evaluated on this thread.
        pub(super) static EVALUATED: Cell<usize> = const { Cell::new(0) };
        /// The last component this thread settled by [`least_answers`]: the
        /// work of its first round, that of the later ones, and whether they
        /// stopped at the bound.
        pub(super) static WORK: Cell<(usize, usize, bool)> = const { Cell::new((0, 0, false)) };
        /// The limit on the work of a component's first round on this thread.
        pub(super) static CYCLE_WORK: Cell<usize> = const { Cell::new(MAX_CYCLE_WORK) };
        /// The limit on the instructions of the traversals a search on this thread
        /// keeps, and the most that one has kept.
        pub(super) static KEPT_LIMIT: Cell<usize> = const { Cell::new(KEPT_INSTRUCTIONS) };
        pub(super) static KEPT_MOST: Cell<usize> = const { Cell::new(0) };
        /// Calls [`least_answers`] passed by on this thread because their
        /// callee's proof is no evidence where they stand.
        pub(super) static PASSED_BY: Cell<usize> = const { Cell::new(0) };
    }

    /// Called with every function a search has opened.
    pub(super) fn entered(image: &Image, target: u64) {
        if let Some((at, hook)) = HOOK.get()
            && at == target
        {
            HOOK.set(None);
            hook(image);
        }
    }

    /// The slots of an ELF x86-64 or PE x64 image, before 0.2.5 and since.
    const OLD: ClosureSlot = ClosureSlot {
        traversal: false,
        cycles: false,
        pads: false,
        traps: false,
    };
    const NEW: ClosureSlot = ClosureSlot {
        traversal: false,
        cycles: true,
        pads: false,
        traps: false,
    };

    /// The slot of the rule that is in force on this thread.
    fn slot() -> ClosureSlot {
        if super::super::call_cycles::active() {
            NEW
        } else {
            OLD
        }
    }

    const RING: u64 = 0x1000;
    const RING_LENGTH: u64 = 12;

    fn ring() -> Vec<u8> {
        ring_of(RING_LENGTH)
    }

    /// A cycle of `length` functions, one every 16 bytes at `RING`: the
    /// first is `je +5; call LAST; ud2`, which returns on no path whatever
    /// its callee does, and every other one calls the one before it, then
    /// `int3`.
    fn ring_of(length: u64) -> Vec<u8> {
        let mut code = vec![0x90_u8; length as usize * 16];
        let call = |code: &mut Vec<u8>, at: usize, to: u64| {
            code[at] = 0xe8;
            let relative = (to as i64 - (RING as i64 + at as i64 + 5)) as i32;
            code[at + 1..at + 5].copy_from_slice(&relative.to_le_bytes());
        };
        code[..2].copy_from_slice(&[0x74, 0x05]);
        call(&mut code, 2, RING + (length - 1) * 16);
        code[7..9].copy_from_slice(&[0x0f, 0x0b]);
        for index in 1..length as usize {
            call(&mut code, index * 16, RING + (index as u64 - 1) * 16);
            code[index * 16 + 5] = 0xcc;
        }
        code
    }

    fn with_ring<T>(name: &str, test: impl FnOnce(&Image) -> T) -> T {
        let root = fixtures::Scratch::new(name);
        let binary_id = import_fixture(&root.0, &fixtures::elf64_code(&ring()));
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        test(&Image::open(&snapshot).unwrap())
    }

    fn ring_answers(image: &Image) -> Vec<Option<NoReturnProof>> {
        (0..RING_LENGTH)
            .map(|index| proof(image, RING + index * 16, InstructionSet::X86))
            .collect()
    }

    /// Two searches in one cycle at a time: while the first holds only
    /// `target` open, the second settles the whole cycle, as another worker
    /// of a sweep can. The first then takes those answers. It used to pass
    /// by the callee it found settled, evaluate what it had opened as a
    /// component of its own, and overwrite the cycle's answer. The rule of
    /// 0.2.4 gives this cycle up, and the one of 0.2.5 proves all of it.
    #[test]
    fn a_component_another_search_settled_meanwhile_keeps_its_answers() {
        for cycles in [false, true] {
            let _scope = super::super::call_cycles::enter(cycles);
            let alone = with_ring("closure-ring", ring_answers);
            assert!(alone.iter().all(|proof| proof.is_some() == cycles));
            for target in (0..RING_LENGTH).map(|index| RING + index * 16) {
                with_ring(&format!("closure-ring-{target:x}"), |image| {
                    HOOK.set(Some((target, |image| {
                        proof(image, RING, InstructionSet::X86);
                        assert!(image.noreturn_closure_proof(RING, slot()).is_some());
                    })));
                    EVALUATED.set(0);
                    let asked = proof(image, target, InstructionSet::X86);
                    assert!(HOOK.get().is_none(), "the second search ran");
                    assert_eq!(
                        asked,
                        alone[((target - RING) / 16) as usize],
                        "0x{target:x}"
                    );
                    assert_eq!(ring_answers(image), alone, "0x{target:x}");
                    assert_eq!(
                        EVALUATED.get(),
                        1,
                        "0x{target:x}: only the second evaluates"
                    );
                });
            }
        }
    }

    /// An answer that is remembered is not replaced.
    #[test]
    fn a_remembered_answer_stays() {
        with_image("closure-stays", |image| {
            let first = proof(image, CHAIN[0], InstructionSet::X86);
            assert!(first.is_some());
            assert!(
                image.record_noreturn_closure_proofs(&[(CHAIN[0], None), (RETURNS, None)], OLD)
            );
            assert_eq!(image.noreturn_closure_proof(CHAIN[0], OLD), Some(first));
            assert_eq!(image.noreturn_closure_proof(RETURNS, OLD), Some(None));
        });
    }

    const BASE: u64 = 0x1_4000_0000;
    const SLOT: usize = 32;

    /// The address of function `index` of [`Code`].
    fn at(index: usize) -> u64 {
        BASE + 0x1000 + (index * SLOT) as u64
    }

    /// x86-64 functions, one every [`SLOT`] bytes, for a PE image whose
    /// exception directory declares each of them, up to its last byte and
    /// without a handler. NOPs follow, so a call at the end of one has the
    /// declared start of the next after its padding.
    #[derive(Default, Clone)]
    struct Code {
        functions: Vec<Vec<u8>>,
        /// The code of one more function, of any length, after the others.
        tail: Vec<u8>,
    }

    /// `je +N` over the code of `then`.
    fn maybe(then: Vec<u8>) -> Vec<u8> {
        let mut code = vec![0x74, then.len() as u8];
        code.extend(then);
        code
    }

    impl Code {
        /// The next function, of `parts`; each is given its own address.
        fn function(&mut self, parts: &[&dyn Fn(u64) -> Vec<u8>]) -> &mut Self {
            let start = at(self.functions.len());
            let mut code = Vec::new();
            for part in parts {
                code.extend(part(start + code.len() as u64));
            }
            // The last call stands at the end of the padding `dead_fallthrough`
            // skips.
            assert!(code.len() <= SLOT, "{code:02x?}");
            self.functions.push(code);
            self
        }

        fn image(&self, name: &str, handler_at: Option<u64>) -> (fixtures::Scratch, Image) {
            self.image_importing(name, handler_at, "KERNEL32.dll", "ExitProcess")
        }

        /// [`Self::image`] with another import behind [`leave`].
        fn image_importing(
            &self,
            name: &str,
            handler_at: Option<u64>,
            library: &str,
            import: &str,
        ) -> (fixtures::Scratch, Image) {
            use super::super::pe_noreturn_closure_tests::image_of;
            let mut text = vec![0x90_u8; self.functions.len() * SLOT];
            let mut rows = Vec::new();
            for (index, code) in self.functions.iter().enumerate() {
                // Right-aligned padding: nothing between the code and the
                // next start but NOPs.
                text[index * SLOT..index * SLOT + code.len()].copy_from_slice(code);
                let start = 0x1000 + (index * SLOT) as u32;
                rows.push((start, start + code.len() as u32));
            }
            if !self.tail.is_empty() {
                let start = 0x1000 + text.len() as u32;
                rows.push((start, start + self.tail.len() as u32));
                text.extend(&self.tail);
            }
            open(name, &image_of(&text, &rows, handler_at, library, import))
        }
    }

    fn open(name: &str, bytes: &[u8]) -> (fixtures::Scratch, Image) {
        let scratch = fixtures::Scratch::new(name);
        let path = fixtures::write(&scratch.0, bytes);
        let image = Image::open(&path).unwrap();
        (scratch, image)
    }

    fn call(to: usize) -> impl Fn(u64) -> Vec<u8> {
        call_to(at(to))
    }

    fn call_to(to: u64) -> impl Fn(u64) -> Vec<u8> {
        move |from| {
            let relative = to.wrapping_sub(from + 5) as i32;
            let mut code = vec![0xe8];
            code.extend(relative.to_le_bytes());
            code
        }
    }

    /// `call [ExitProcess]`.
    fn leave(from: u64) -> Vec<u8> {
        let slot = BASE + u64::from(super::super::pe_noreturn_closure_tests::IAT);
        let mut code = vec![0xff, 0x15];
        code.extend((slot.wrapping_sub(from + 6) as i32).to_le_bytes());
        code
    }

    /// NOPs, so that the function ends 16 bytes before the next.
    fn pad(count: usize) -> impl Fn(u64) -> Vec<u8> {
        move |_| vec![0x90; count]
    }

    fn bytes(code: &'static [u8]) -> impl Fn(u64) -> Vec<u8> {
        move |_| code.to_vec()
    }

    /// The closure's answer under the rule of 0.2.5.
    fn settled(image: &Image, target: u64) -> Option<NoReturnProof> {
        let _scope = super::super::call_cycles::enter(true);
        proof(image, target, InstructionSet::X86)
    }

    fn settled_before(image: &Image, target: u64) -> Option<NoReturnProof> {
        proof(image, target, InstructionSet::X86)
    }

    /// Lua's `luaG_typeerror`: it ends in a call to `luaG_runerror`, and the
    /// function after it, `luaG_concaterror`, calls it. The first traversal
    /// runs on into that function. Its call used to weaken the proof, which
    /// was never made again, though `luaG_runerror` ends the process.
    #[test]
    fn a_call_in_the_function_after_it_does_not_weaken_a_proof() {
        let mut code = Code::default();
        let ud2 = bytes(&[0x0f, 0x0b]);
        code.function(&[&pad(16), &call(2)])
            .function(&[&call(0), &ud2])
            .function(&[&|at| maybe(call(1)(at + 2)), &pad(8), &leave]);
        let (_scratch, image) = code.image("closure-foreign-call", None);
        let before = settled_before(&image, at(0)).unwrap();
        assert!(!before.stands_alone(), "{before:?}");
        for target in [at(0), at(1), at(2)] {
            let proof = settled(&image, target).unwrap();
            assert!(proof.grounded, "0x{target:x}: {proof:?}");
        }
        // The answer of each setting is its own.
        assert_eq!(settled_before(&image, at(0)), Some(before));
    }

    /// F is `call C`, directly followed by the declared start of a function
    /// that leaves the process. C ends in a trap after a call, so its proof
    /// needs the call site. While C is unproven the traversal of F runs on
    /// into the other function, which says nothing about F: its proof is as
    /// weak as C's, however many rounds C takes.
    #[test]
    fn the_function_after_a_call_does_not_ground_its_caller() {
        let ud2 = bytes(&[0x0f, 0x0b]);
        for links in [0_usize, 5] {
            let mut code = Code::default();
            code.function(&[&pad(16), &call(2)]);
            code.function(&[&leave]);
            // C, or the chain that ends in it: each needs the one after it.
            for link in 0..links {
                code.function(&[&call(link + 3), &bytes(&[0xcc])]);
            }
            code.function(&[&|at| maybe(call(0)(at + 2)), &ud2]);
            let (_scratch, image) = code.image("closure-ground", None);
            for target in 2..links + 3 {
                let proof = settled(&image, at(target)).unwrap();
                assert!(!proof.stands_alone(), "{links} {target}: {proof:?}");
            }
            let caller = settled(&image, at(0)).unwrap();
            assert!(!caller.stands_alone(), "{links}: {caller:?}");
            // The proof was counted with the final answers: the call ends
            // the path, after sixteen NOPs.
            assert_eq!(caller.instructions, 17, "{links}");
        }
        // A callee that is never proven, and an indirect call that nothing
        // names, deny it as well.
        let call_rax = bytes(&[0xff, 0xd0]);
        let returns = bytes(&[0xc3]);
        let mut code = Code::default();
        code.function(&[&pad(16), &call(2)])
            .function(&[&leave])
            .function(&[&returns]);
        code.function(&[&pad(16), &call_rax]).function(&[&leave]);
        let (_scratch, image) = code.image("closure-ground-never", None);
        assert!(settled_before(&image, at(0)).unwrap().grounded);
        assert!(!settled(&image, at(0)).unwrap().stands_alone());
        assert!(!settled(&image, at(3)).unwrap().stands_alone());
        assert!(settled(&image, at(4)).unwrap().grounded);
    }

    /// A cycle settles however many rounds it takes: a chain of calls back
    /// into its own start was left unproven when it was longer than
    /// [`MAX_ROUNDS`]. One round proves one more function here. The first
    /// traversal of a function runs on through all that follow it, so more
    /// of them would not fit in [`super::super::NORETURN_PROOF_LIMITS`].
    #[test]
    fn the_kinds_of_neighbours_are_kept_apart() {
        let mut kinds = Kinds::default();
        let kind = |at: u64| match at % 5 {
            0 => Some(Kind::Named),
            1 => Some(Kind::Stub),
            2 | 3 => Some(Kind::Function),
            _ => None,
        };
        let targets = || (0x1000..0x1100).chain(u64::MAX - 70..=u64::MAX);
        for target in targets() {
            assert!(kinds.get(target).is_none());
            if let Some(kind) = kind(target) {
                kinds.keep(target, kind);
            }
        }
        for target in targets() {
            assert!(kinds.get(target) == kind(target), "0x{target:x}");
        }
    }

    #[test]
    fn code_at_a_target_is_read_once_whoever_calls_it() {
        // Every function runs on through the calls of all the functions behind
        // it, so the traversals of neighbours hold the same calls.
        const COUNT: usize = 400;
        let mut code: Vec<u8> = Vec::new();
        for index in 0..COUNT {
            let to = (index * 149 + 7) % COUNT;
            code.push(0xe8);
            code.extend((5 * to as i32 - 5 * (index as i32 + 1)).to_le_bytes());
        }
        code.push(0xc3);
        let bytes = fixtures::elf64_code(&code);
        let (_scratch, image) = open("closure-many-calls", &bytes);
        let (reads, looks) = super::super::CALL_READS.replace((0, 0));
        let graph = analyze_function_with_profile(
            &image,
            0x1000,
            Limits {
                max_instructions: 1024,
                max_blocks: 1024,
            },
            AnalysisProfile::Current,
            None,
        )
        .unwrap();
        let (own_reads, own_looks) = super::super::CALL_READS.replace((reads, looks));
        assert!(graph.instruction_count > 0 && own_reads >= COUNT / 2);
        // Before, 150,000 and more: once for every call of every traversal.
        assert!(own_reads <= 4 * COUNT, "{own_reads} reads of targets");
        // Behind a call the graphs look once in each round, not twice.
        assert!(own_looks <= 80_000, "{own_looks} reads behind calls");
    }

    #[test]
    fn a_long_cycle_settles() {
        const LENGTH: usize = MAX_ROUNDS + 1;
        let mut code = Code::default();
        code.function(&[&|at| maybe(call(LENGTH - 1)(at + 2)), &pad(4), &leave]);
        for index in 1..LENGTH {
            code.function(&[&pad(16), &call(index - 1)]);
        }
        let (_scratch, image) = code.image("closure-long", None);
        for index in 0..LENGTH {
            assert_eq!(settled_before(&image, at(index)), None, "{index}");
            assert!(settled(&image, at(index)).unwrap().grounded, "{index}");
        }
    }

    /// The same far past that bound, and past the traversals a search keeps
    /// ([`KEPT_GRAPHS`]): each round proves one more function, for as many
    /// rounds as there are functions. Without an unwind index the proofs
    /// need their call sites.
    #[test]
    fn a_cycle_of_thousands_settles() {
        const LENGTH: u64 = 3000;
        const { assert!(LENGTH as usize > 40 * KEPT_GRAPHS && KEPT_GRAPHS > MAX_ROUNDS) };
        let bytes = fixtures::elf64_code(&ring_of(LENGTH));
        let (_scratch, image) = open("closure-thousands", &bytes);
        // Asked in the middle: the whole cycle is one component.
        EVALUATED.set(0);
        settled(&image, RING + LENGTH / 2 * 16).unwrap();
        for index in 0..LENGTH {
            let proof = settled(&image, RING + index * 16)
                .unwrap_or_else(|| panic!("{index} is not proven"));
            assert!(!proof.stands_alone(), "{index}: {proof:?}");
            // `je; call; ud2`, and the one call of each of the others.
            let instructions = if index == 0 { 3 } else { 1 };
            assert_eq!(proof.instructions, instructions, "{index}");
        }
        assert_eq!(EVALUATED.get(), 1);
        // Each is examined once more, when the one it calls is proven.
        let (first, repeated, stopped) = WORK.get();
        assert!(first > 0 && repeated == first && !stopped);
    }

    /// A cycle of `length` functions, one right behind the other from
    /// `RING` on, and their addresses. Each calls the `calls` after it, the
    /// next one last, then `int3`; the last is `je +5; call FIRST; ud2`. The
    /// proofs need their call sites, and travel from the last one back.
    ///
    /// With `apart` each call has a path of its own, `je +6; call; int3`: a
    /// function is proven when all it calls are, and it is examined again
    /// when any of them is. Without, only the last call has the `int3`
    /// behind it, and the function is proven when the next one is.
    fn dense_of(length: usize, calls: usize, apart: bool) -> (Vec<u8>, Vec<u64>) {
        let called = |index: usize| calls.min(length - 1 - index);
        let mut starts = vec![RING];
        for index in 0..length - 1 {
            let before = (called(index) as u64 - 1) * if apart { 8 } else { 5 };
            starts.push(starts[index] + before + 6);
        }
        let mut code = Vec::new();
        for index in 0..length - 1 {
            assert_eq!(RING + code.len() as u64, starts[index]);
            for step in (1..=called(index)).rev() {
                if apart && step > 1 {
                    code.extend([0x74, 6]);
                }
                let from = RING + code.len() as u64;
                code.extend(call_to(starts[index + step])(from));
                if apart || step == 1 {
                    code.push(0xcc);
                }
            }
        }
        code.extend(maybe(call_to(starts[0])(starts[length - 1] + 2)));
        code.extend([0x0f, 0x0b]);
        (code, starts)
    }

    /// Functions of a dense cycle, more than a search keeps traversals of,
    /// and calls of each, more than the bound lets it be examined for.
    const DENSE: (usize, usize) = (100, 2 * MAX_REPEATED_WORK + 4);

    /// A cycle whose later rounds reach [`MAX_REPEATED_WORK`] keeps the
    /// proofs it has, and has the same ones wherever it is entered, although
    /// other traversals of it are kept each time. The work, that of the
    /// traversals made again included, ends less than one round below the
    /// bound.
    #[test]
    fn a_dense_cycle_stops_at_the_same_place_from_everywhere() {
        const { assert!(DENSE.0 > KEPT_GRAPHS && DENSE.1 < DENSE.0) };
        let (code, starts) = dense_of(DENSE.0, DENSE.1, true);
        let bytes = fixtures::elf64_code(&code);
        // A round examines the functions that call one: `calls` at most, of
        // as many calls with a jump and an `int3`, but no jump before the
        // last, each traversed twice.
        let round = DENSE.1 * 2 * (3 * DENSE.1 - 1);
        let mut expected: Option<(Vec<Option<NoReturnProof>>, usize, usize)> = None;
        for entry in (0..DENSE.0).step_by(9) {
            let (_scratch, image) = open("closure-dense", &bytes);
            EVALUATED.set(0);
            settled(&image, starts[entry]);
            let (first, repeated, stopped) = WORK.get();
            let limit = first * MAX_REPEATED_WORK;
            assert!(stopped && repeated <= limit, "{entry}: {repeated} {limit}");
            assert!(repeated + round > limit, "{entry}: {repeated} {limit}");
            let found: Vec<_> = starts.iter().map(|&start| settled(&image, start)).collect();
            assert_eq!(EVALUATED.get(), 1, "{entry}");
            // Proven from the end on, one more in each round.
            let proven = found.iter().filter(|proof| proof.is_some()).count();
            assert!(proven > MAX_REPEATED_WORK && proven < DENSE.0, "{proven}");
            assert!(found[DENSE.0 - proven..].iter().all(Option::is_some));
            let found = (found, first, repeated);
            assert_eq!(
                *expected.get_or_insert_with(|| found.clone()),
                found,
                "{entry}"
            );
        }
    }

    /// The same whatever the traversals may have together that a search keeps
    /// ([`KEPT_INSTRUCTIONS`]): those that it does not keep are made again, and the
    /// work counts all of them as if they were.
    #[test]
    fn a_dense_cycle_stops_at_the_same_place_whatever_is_kept() {
        let (code, starts) = dense_of(DENSE.0, DENSE.1, true);
        let bytes = fixtures::elf64_code(&code);
        let mut expected = None;
        for limit in [KEPT_INSTRUCTIONS, 2000, 300, 0] {
            for entry in [0, 45, 99] {
                let (_scratch, image) = open("closure-dense-kept", &bytes);
                KEPT_LIMIT.set(limit);
                KEPT_MOST.set(0);
                settled(&image, starts[entry]);
                let (work, most) = (WORK.get(), KEPT_MOST.get());
                KEPT_LIMIT.set(KEPT_INSTRUCTIONS);
                assert!(work.2 && most <= limit, "{limit} {entry}: {most}");
                assert_eq!(most == 0, limit == 0, "{limit} {entry}");
                let found: Vec<_> = starts.iter().map(|&start| settled(&image, start)).collect();
                let found = (found, work);
                assert_eq!(
                    *expected.get_or_insert_with(|| found.clone()),
                    found,
                    "{limit} {entry}"
                );
            }
        }
    }

    /// Functions of Mac code that are looked at with [`super::super::WIDE_PROOF_LIMITS`],
    /// fewer than a search may keep traversals of, but with more instructions
    /// together than it may keep: they never pass that, and the answers and the
    /// work are the same wherever the cycle of them is entered.
    #[test]
    fn the_traversals_of_long_functions_are_kept_within_a_total() {
        const COUNT: usize = 40;
        const LONG: usize = 602;
        const { assert!(COUNT < KEPT_GRAPHS && COUNT * LONG > KEPT_INSTRUCTIONS) };
        const { assert!(LONG > super::super::NORETURN_PROOF_LIMITS.max_instructions) };
        const { assert!(LONG < super::super::WIDE_PROOF_LIMITS.max_instructions) };
        let start = |index: usize| NEVER + ((index % COUNT) * LONG * 4) as u64;
        // Each: 600 times nop, a call of the next one, and brk #1.
        let mut code = Vec::new();
        for index in 0..COUNT {
            let call = start(index) + (LONG as u64 - 2) * 4;
            let words = std::iter::repeat_n(0xd503_201f, LONG - 2)
                .chain([bl(call, start(index + 1)), 0xd420_0020]);
            code.extend(words.flat_map(u32::to_le_bytes));
        }
        let mut bytes = mac_image_bytes(true, code.len());
        bytes[0x300..0x300 + code.len()].copy_from_slice(&code);
        let limits = Limits {
            max_instructions: 1024,
            max_blocks: 64,
        };
        let mut expected = None;
        for limit in [KEPT_INSTRUCTIONS, LONG, 0] {
            for entry in [0, 13, 39] {
                let (_scratch, image) = open("closure-long-kept", &bytes);
                let ends = |index| {
                    let profile = AnalysisProfile::Current;
                    analyze_function_with_profile(&image, start(index), limits, profile, None)
                        .unwrap()
                        .noreturn_calls()
                };
                KEPT_LIMIT.set(limit);
                KEPT_MOST.set(0);
                ends(entry);
                let (work, most) = (WORK.get(), KEPT_MOST.get());
                KEPT_LIMIT.set(KEPT_INSTRUCTIONS);
                // As many of them as there is room for.
                assert_eq!(most, limit / LONG * LONG, "{limit} {entry}");
                assert!(work.0 > COUNT * LONG, "{limit} {entry}: {work:?}");
                let found: Vec<_> = (0..COUNT).map(ends).collect();
                assert!(found.iter().all(|calls| calls.len() == 1), "{found:?}");
                let found = (found, work);
                assert_eq!(
                    *expected.get_or_insert_with(|| found.clone()),
                    found,
                    "{limit} {entry}"
                );
            }
        }
    }

    /// A cycle almost as dense as the bound allows is settled to the end: no
    /// function is examined again more often than it has calls.
    #[test]
    fn a_dense_cycle_below_the_bound_is_settled_to_the_end() {
        let (code, starts) = dense_of(DENSE.0, MAX_REPEATED_WORK, true);
        let (_scratch, image) = open("closure-dense-below", &fixtures::elf64_code(&code));
        for &start in &starts {
            assert!(settled(&image, start).is_some(), "0x{start:x}");
        }
        let (first, repeated, stopped) = WORK.get();
        assert!(!stopped && repeated <= first * MAX_REPEATED_WORK);
        assert!(
            repeated > first * MAX_REPEATED_WORK / 2,
            "{first} {repeated}"
        );
    }

    /// A proof that needs the call site is news only to a call that nothing
    /// continues behind. Where that is one call of each function, every
    /// function is examined once more, however many others it calls, and the
    /// whole cycle is settled.
    #[test]
    fn a_proof_is_no_news_to_a_call_with_code_behind_it() {
        let (code, starts) = dense_of(DENSE.0, DENSE.1, false);
        let (_scratch, image) = open("closure-no-news", &fixtures::elf64_code(&code));
        PASSED_BY.set(0);
        for &start in &starts {
            let proof = settled(&image, start).unwrap();
            assert!(!proof.stands_alone(), "0x{start:x}");
        }
        let (first, repeated, stopped) = WORK.get();
        assert!(first > 0 && repeated == first && !stopped);
        // Of all calls only the last of each function was looked at again.
        let calls: usize = (1..DENSE.0).map(|after| after.min(DENSE.1)).sum();
        assert_eq!(PASSED_BY.get(), calls - (DENSE.0 - 1));
    }

    /// A cycle is settled when its first round is just within
    /// [`MAX_CYCLE_WORK`], and one instruction past it none of its functions
    /// is, whichever is asked first; what it calls is settled either way,
    /// and what calls it takes the answer.
    #[test]
    fn a_cycle_past_the_limit_is_unproven_from_everywhere() {
        // Function 0 leaves the process. 1 to 9 are a cycle, each calling
        // the one before it or function 0, the first of them the last. 10
        // calls the cycle.
        const LAST: usize = 9;
        let mut code = Code::default();
        code.function(&[&leave]);
        code.function(&[&|at| maybe(call(LAST)(at + 2)), &call(0)]);
        for index in 2..=LAST {
            code.function(&[&|at| maybe(call(index - 1)(at + 2)), &call(0)]);
        }
        code.function(&[&pad(16), &call(LAST)]);
        let all = LAST + 2;
        let (_scratch, image) = code.image("closure-limit", None);
        assert!(settled(&image, at(LAST)).is_some());
        let (work, ..) = WORK.get();
        assert!(work > LAST && work < MAX_CYCLE_WORK);
        for (limit, within) in [(work, true), (work - 1, false)] {
            CYCLE_WORK.set(limit);
            for entry in 0..all {
                let (_scratch, image) = code.image("closure-limit-entry", None);
                for index in (entry..all).chain(0..entry) {
                    let proven = settled(&image, at(index)).is_some();
                    assert_eq!(proven, within || index == 0, "{limit} {entry} {index}");
                }
            }
        }
        CYCLE_WORK.set(MAX_CYCLE_WORK);
    }

    /// The bound holds for the work as the examinations themselves count
    /// it, and by the same factor for a cycle of any length, so a larger file
    /// takes longer by its size only.
    #[test]
    fn the_repeated_work_of_a_cycle_grows_with_its_first_round() {
        const CALLS: usize = 250;
        for length in [200_usize, 800, 3200] {
            let members: Vec<u64> = (0..length as u64).collect();
            let mut examined = vec![false; length];
            let mut work = [0_usize; 2];
            // Nothing continues behind any call.
            let answers = least_answers(&members, &mut |index, answers, asked| {
                let called = CALLS.min(length - 1 - index);
                for step in 1..=called {
                    asked((index + step) as u64, &|| false);
                }
                let again = std::mem::replace(&mut examined[index], true);
                work[usize::from(again)] += called + 1;
                let proven = index + 1 == length || answers[&(index as u64 + 1)].is_some();
                let proof = NoReturnProof {
                    instructions: called + 1,
                    call_free: false,
                    grounded: false,
                    traps: false,
                    landing_pads: false,
                    ends_program: false,
                };
                (proven.then_some(proof), called + 1)
            });
            let [first, repeated] = work;
            let limit = first * MAX_REPEATED_WORK;
            assert_eq!(WORK.get(), (first, repeated, true), "{length}");
            assert!(repeated <= limit, "{length}: {repeated} {limit}");
            assert!(
                repeated + CALLS * (CALLS + 1) > limit,
                "{length}: {repeated}"
            );
            let proven = answers.values().filter(|proof| proof.is_some()).count();
            assert!(proven > 1 && proven < length, "{length}: {proven}");
        }
    }

    /// `greatest_answers` or `least_answers` for members that never return if
    /// one of the members `callees` names for them does not.
    fn solved(greatest: bool, callees: &[Vec<u64>]) -> Vec<bool> {
        let strong = NoReturnProof {
            instructions: 1,
            call_free: false,
            grounded: true,
            traps: false,
            landing_pads: false,
            ends_program: false,
        };
        let members: Vec<u64> = (0..callees.len() as u64).collect();
        let mut examine = |index: usize, answers: &Answers, asked: &mut Asked<'_>| {
            let mut proven = false;
            for &callee in &callees[index] {
                asked(callee, &|| true);
                proven |= rank(answers[&callee]) == 2;
            }
            (proven.then_some(strong), callees[index].len())
        };
        let answers = if greatest {
            greatest_answers(&members, &mut examine)
        } else {
            least_answers(&members, &mut examine)
        };
        answers.values().map(Option::is_some).collect()
    }

    /// Only the greatest solution proves a ring, and it drops each member that
    /// rests on one that can return.
    #[test]
    fn the_greatest_solution_proves_a_ring_and_nothing_that_can_return() {
        // 0, 1 and 2 are a ring, 3 calls it, and 4 can return.
        let ring = [vec![1], vec![2], vec![0], vec![0], vec![]];
        assert_eq!(solved(true, &ring), [true, true, true, true, false]);
        assert_eq!(solved(false, &ring), [false; 5]);
        // Each member of the chain rests on the next, and the last can return.
        let mut chain: Vec<Vec<u64>> = (1..100).map(|next| vec![next]).collect();
        chain.push(Vec::new());
        assert_eq!(solved(true, &chain), [false; 100]);
        assert_eq!(WORK.get(), (99, 99, false));
    }

    /// Past the bound on the later rounds the least solution is the answer: the
    /// answers on the way to the greatest one are no proofs.
    #[test]
    fn past_its_bound_the_greatest_solution_is_the_least_one() {
        const LENGTH: usize = 40;
        // Every member of the chain names all behind it, so that one that is
        // dropped has every member before it examined again. They are proven as
        // long as a single one is left, so the chain drops from its end.
        let mut members: Vec<Vec<u64>> = (0..LENGTH)
            .map(|index| (index as u64 + 1..LENGTH as u64).rev().collect())
            .collect();
        members.push(vec![LENGTH as u64]);
        let answers = solved(true, &members);
        let (first, repeated, stopped) = WORK.get();
        assert_eq!(
            (repeated, stopped),
            (0, false),
            "the least solution, {first}"
        );
        assert_eq!(answers, [false; LENGTH + 1]);
        // Alone, the member that calls itself is proven.
        assert_eq!(solved(true, &[vec![0]]), [true]);
    }

    /// And for proofs that stand alone: `exit`, then 300 functions in a
    /// cycle, the first `je +5; call LAST; call exit` and every other one
    /// `call` the one before, `int3`, in an image whose unwind index says
    /// that no handler covers them.
    #[test]
    fn a_cycle_of_hundreds_stands_alone() {
        use crate::discovery::unwind_row_tests::{TEXT, elf_with_rows};
        const LENGTH: usize = 300;
        const { assert!(LENGTH > 4 * KEPT_GRAPHS) };
        let start = |index: usize| match index {
            0 => TEXT + 2,
            index => TEXT + 2 + 12 + (index as u64 - 1) * 6,
        };
        let mut code = vec![0x0f, 0x0b];
        code.extend(maybe(call_to(start(LENGTH - 1))(start(0) + 2)));
        code.extend(call_to(TEXT)(start(0) + 7));
        for index in 1..LENGTH {
            assert_eq!(TEXT + code.len() as u64, start(index));
            code.extend(call_to(start(index - 1))(start(index)));
            code.push(0xcc);
        }
        let no_rules: &[u8] = &[];
        let rows = [(TEXT, TEXT + 2, no_rules)];
        let bytes = elf_with_rows(&code, &rows, &[("exit", TEXT, 2)], None);
        let (_scratch, image) = open("closure-hundreds", &bytes);
        assert_eq!(settled_before(&image, start(LENGTH / 2)), None);
        for index in 0..LENGTH {
            let proof =
                settled(&image, start(index)).unwrap_or_else(|| panic!("{index} is not proven"));
            assert!(proof.grounded, "{index}: {proof:?}");
        }
    }

    /// A handler over one function of a cycle may catch what is raised below
    /// it and return, so it is not grounded, and neither is a caller whose
    /// path ends in the call to it. It is the same whether the function at
    /// the end of the cycle leaves the process or raises.
    #[test]
    fn a_handler_in_a_cycle_denies_the_ground() {
        let mut code = Code::default();
        code.function(&[&pad(16), &call(1)])
            .function(&[&pad(16), &call(2)])
            .function(&[&|at| maybe(call(0)(at + 2)), &pad(8), &leave]);
        for (library, import) in [
            ("KERNEL32.dll", "ExitProcess"),
            ("VCRUNTIME140.dll", "_CxxThrowException"),
        ] {
            for (handler, grounded) in [
                (None, [true, true, true]),
                (Some(at(1)), [false, false, true]),
                (Some(at(2)), [false, false, false]),
            ] {
                let (_scratch, image) =
                    code.image_importing("closure-handler", handler, library, import);
                let found = [0, 1, 2].map(|index| settled(&image, at(index)).unwrap().grounded);
                assert_eq!(found, grounded, "{import} {handler:x?}");
            }
        }
    }

    /// `cld` often enough to spend [`super::super::NORETURN_PROOF_LIMITS`],
    /// then `ret`.
    fn long() -> Vec<u8> {
        let mut code = vec![0xfc; super::super::NORETURN_PROOF_LIMITS.max_instructions + 44];
        code.push(0xc3);
        code
    }

    /// x86-64 functions for an ELF image, each directly behind the last
    /// instruction of the one before it. Each has a symbol and an unwind row
    /// without a handler.
    #[derive(Default)]
    struct Packed {
        code: Vec<u8>,
        symbols: Vec<(&'static str, u64, u64)>,
    }

    impl Packed {
        /// The next function, and its address.
        fn function(&mut self, name: &'static str, parts: &[&dyn Fn(u64) -> Vec<u8>]) -> u64 {
            use crate::discovery::unwind_row_tests::TEXT;
            let start = TEXT + self.code.len() as u64;
            for part in parts {
                let code = part(TEXT + self.code.len() as u64);
                self.code.extend(code);
            }
            let size = TEXT + self.code.len() as u64 - start;
            self.symbols.push((name, start, size));
            start
        }

        fn image(&self, name: &str) -> (fixtures::Scratch, Image) {
            let rows: Vec<(u64, u64, &[u8])> = self
                .symbols
                .iter()
                .map(|&(_, start, size)| (start, start + size, &[][..]))
                .collect();
            let bytes = crate::discovery::unwind_row_tests::elf_with_rows(
                &self.code,
                &rows,
                &self.symbols,
                None,
            );
            open(name, &bytes)
        }
    }

    /// `call F; ret` for the function that `body` gives, which calls a
    /// function named `ends` and one that returns: the address of F and of
    /// that caller. `next` follows F.
    fn called(
        ends: &'static str,
        next: Vec<u8>,
        body: impl Fn(u64, u64) -> Vec<Box<dyn Fn(u64) -> Vec<u8>>>,
    ) -> (Packed, u64, u64) {
        let mut code = Packed::default();
        let ends = code.function(ends, &[&bytes(&[0x0f, 0x0b])]);
        let report = code.function("report", &[&bytes(&[0xc3])]);
        let parts = body(ends, report);
        let parts: Vec<&dyn Fn(u64) -> Vec<u8>> = parts.iter().map(|part| &**part).collect();
        let function = code.function("function", &parts);
        code.function("next", &[&|_| next.clone()]);
        let caller = code.function("caller", &[&call_to(function), &bytes(&[0xc3])]);
        (code, function, caller)
    }

    /// Whether the graph of `caller` ends at its call.
    fn call_ends(image: &Image, caller: u64, profile: AnalysisProfile) -> bool {
        let graph = analyze_function_with_profile(image, caller, LIMITS, profile, None).unwrap();
        assert!(graph.noreturn_calls().iter().all(|&call| call == caller));
        !graph.noreturn_calls().is_empty()
    }

    /// `je +5; call report; call exit`: bzip2's `ioError` and `panic`, which
    /// report on one path and leave on both.
    fn reports(ends: u64, report: u64) -> Vec<Box<dyn Fn(u64) -> Vec<u8>>> {
        vec![
            Box::new(move |at| maybe(call_to(report)(at + 2))),
            Box::new(call_to(ends)),
        ]
    }

    /// The first traversal takes the branch, runs on through the call of
    /// `exit` and spends its limits in the function behind it, before it has
    /// decoded the other path: that one used to count as a path that
    /// returns. A short function in the same place never hid it, and the
    /// proof is the same with either.
    #[test]
    fn a_long_function_behind_an_exit_does_not_hide_the_other_path() {
        let mut found = Vec::new();
        for next in [vec![0xc3], long()] {
            let hides = next.len() > 1;
            let (code, function, caller) = called("exit", next, reports);
            let (_scratch, image) = code.image("closure-behind-exit");
            let proof = settled(&image, function).unwrap();
            assert!(proof.grounded, "{proof:?}");
            assert_eq!(proof.instructions, 3);
            found.push(proof);
            assert!(call_ends(&image, caller, AnalysisProfile::Current));
            // The plans of earlier releases keep what they had.
            assert_eq!(settled_before(&image, function).is_none(), hides);
            assert_eq!(
                call_ends(&image, caller, AnalysisProfile::PreOutputs025),
                !hides
            );
        }
        assert_eq!(found[0], found[1]);
    }

    /// A program's own `abort` or `exit` that returns is no reason to end a
    /// path. The name counts where the code does not reach a return for
    /// certain, and that of `__stack_chk_fail` always.
    #[test]
    fn a_name_does_not_outweigh_the_code_of_the_function() {
        const RET: &[u8] = &[0xc3];
        // je +2; ud2; ret
        const CHECKS: &[u8] = &[0x74, 0x02, 0x0f, 0x0b, 0xc3];
        // call rax; ret
        const THROUGH: &[u8] = &[0xff, 0xd0, 0xc3];
        const STOPS: &[u8] = &[0x0f, 0x0b];
        for (name, code, returns) in [
            ("abort", RET, true),
            ("exit", CHECKS, true),
            ("exit", THROUGH, false),
            ("abort", STOPS, false),
            ("__stack_chk_fail", RET, false),
            ("longjmp", RET, false),
        ] {
            let mut image = Packed::default();
            let own = image.function(name, &[&bytes(code)]);
            let caller = image.function("caller", &[&call_to(own), &bytes(RET)]);
            // One that calls a function that returns, and then returns.
            let helper = image.function("helper", &[&bytes(RET)]);
            let second = image.function("quick_exit", &[&call_to(helper), &bytes(RET)]);
            let other = image.function("other", &[&call_to(second), &bytes(RET)]);
            // One whose only return is that of the function behind it.
            let last = image.function("_exit", &[&call_to(own)]);
            image.function("behind", &[&bytes(RET)]);
            let leaves = image.function("leaves", &[&call_to(last), &bytes(RET)]);
            let (_scratch, image) = image.image("closure-own-names");
            let current = AnalysisProfile::Current;
            assert_eq!(call_ends(&image, caller, current), !returns, "{name}");
            assert!(!call_ends(&image, other, current), "{name}");
            assert!(call_ends(&image, leaves, current), "{name}");
            for site in [caller, other, leaves] {
                assert!(call_ends(&image, site, AnalysisProfile::PreOutputs025));
            }
        }
    }

    /// Each traversal shows one more call of `exit` with a long stretch of
    /// code behind it: `jz far; call report; call exit; cld ...; ret;
    /// far: call exit`.
    #[test]
    fn a_traversal_is_made_again_for_every_exit_it_meets() {
        let (code, function, _) = called("exit", long(), |exit, report| {
            vec![
                Box::new(|_| {
                    let mut code = vec![0x0f, 0x84];
                    code.extend((10 + long().len() as i32).to_le_bytes());
                    code
                }),
                Box::new(call_to(report)),
                Box::new(call_to(exit)),
                Box::new(|_| long()),
                Box::new(call_to(exit)),
            ]
        });
        let (_scratch, image) = code.image("closure-behind-exits");
        let proof = settled(&image, function).unwrap();
        assert!(proof.grounded, "{proof:?}");
        assert_eq!(proof.instructions, 4);
    }

    /// What the first traversal of a function does not come to.
    #[derive(Clone, Copy, PartialEq)]
    enum Missed {
        Nothing,
        /// A path to a call of `exit`.
        Path,
        /// Two such paths, behind a call of `report`, which returns.
        BehindACall,
    }

    /// One path spends the limits behind a call of `leaves`, which the
    /// closure proves; every other ends at `exit`. The first one tried is a
    /// call of `exit` with a `ret` behind it, so that the code behind a call
    /// known by name is no more than that.
    fn spends_the_limits_behind_a_proven_call(missed: Missed) -> (Packed, u64, u64) {
        let limit = super::super::NORETURN_PROOF_LIMITS.max_instructions;
        let jz = |to: i32| {
            let mut code = vec![0x0f, 0x84];
            code.extend(to.to_le_bytes());
            code
        };
        let mut code = Packed::default();
        let exit = code.function("exit", &[&bytes(&[0x0f, 0x0b])]);
        let leaves = code.function("leaves", &[&call_to(exit)]);
        let report = code.function("report", &[&bytes(&[0xc3])]);
        // call leaves; cld ...; jz +1; ret; ret
        let long = |from: u64, before: usize| {
            let mut code = call_to(leaves)(from);
            code.extend(vec![0xfc; limit - before - 2]);
            code.extend([0x74, 0x01, 0xc3, 0xc3]);
            code
        };
        let own = |from: u64| {
            let mut code;
            if missed == Missed::BehindACall {
                // jz P; jz B; jmp Q; B: call report; jmp C; C: jz X;
                // call exit; X: call exit; ret; P: call exit; cld; cld; ret;
                // Q: long
                code = jz(38);
                code.extend(jz(5));
                code.push(0xe9);
                code.extend(35_i32.to_le_bytes());
                code.extend(call_to(report)(from + code.len() as u64));
                code.extend([0xe9, 0, 0, 0, 0]);
                code.extend(jz(5));
                for after in [&[][..], &[0xc3], &[0xfc, 0xfc, 0xc3]] {
                    code.extend(call_to(exit)(from + code.len() as u64));
                    code.extend(after);
                }
                code.extend(long(from + code.len() as u64, 10));
            } else if missed == Missed::Path {
                // jz P; jz Q; call exit; P: call exit; ret; Q: long
                code = jz(6 + 5);
                code.extend(jz(5 + 6));
                code.extend(call_to(exit)(from + code.len() as u64));
                code.extend(call_to(exit)(from + code.len() as u64));
                code.push(0xc3);
                code.extend(long(from + code.len() as u64, 4));
            } else {
                // jz P; jz B; jmp Q; B: call exit; P: call exit; ret; Q: long
                code = jz(6 + 5 + 5);
                code.extend(jz(5));
                code.push(0xe9);
                code.extend(11_i32.to_le_bytes());
                code.extend(call_to(exit)(from + code.len() as u64));
                code.extend(call_to(exit)(from + code.len() as u64));
                code.push(0xc3);
                code.extend(long(from + code.len() as u64, 6));
            }
            code
        };
        let function = code.function("function", &[&own]);
        let caller = code.function("caller", &[&call_to(function), &bytes(&[0xc3])]);
        (code, function, caller)
    }

    /// The proof is that of the first traversal, whose own calls end the
    /// paths that spent the limits.
    #[test]
    fn a_traversal_that_stops_again_keeps_the_proof_of_the_first() {
        let (code, function, caller) = spends_the_limits_behind_a_proven_call(Missed::Nothing);
        let (_scratch, image) = code.image("closure-stops-again");
        let proof = settled(&image, function).unwrap();
        assert!(proof.grounded, "{proof:?}");
        assert_eq!(proof.instructions, 6);
        assert_eq!(settled_before(&image, function).unwrap().instructions, 6);
        assert!(call_ends(&image, caller, AnalysisProfile::Current));
    }

    /// The other path is one the first traversal did not decode. The next one
    /// stops, too, as the code behind the call of `leaves` does not fit the
    /// limits, but it has the call the proof needs.
    #[test]
    fn a_path_the_first_traversal_missed_is_seen_by_one_that_stops_again() {
        let (code, function, caller) = spends_the_limits_behind_a_proven_call(Missed::Path);
        let (_scratch, image) = code.image("closure-stops-again-last");
        let proof = settled(&image, function).unwrap();
        assert!(proof.grounded, "{proof:?}");
        assert_eq!(proof.instructions, 5);
        assert_eq!(settled_before(&image, function), None);
        assert!(call_ends(&image, caller, AnalysisProfile::Current));
    }

    /// The same behind a call of a function that returns: whether it does is
    /// not known when the traversal is made again.
    #[test]
    fn a_path_missed_behind_a_call_that_returns_is_seen_too() {
        let (code, function, caller) = spends_the_limits_behind_a_proven_call(Missed::BehindACall);
        let (_scratch, image) = code.image("closure-stops-again-behind");
        let proof = settled(&image, function).unwrap();
        assert!(proof.grounded, "{proof:?}");
        assert_eq!(proof.instructions, 10);
        assert_eq!(settled_before(&image, function), None);
        assert!(call_ends(&image, caller, AnalysisProfile::Current));
    }

    /// A function with a path that returns and one that ends at a call: the
    /// closure proves nothing about it, so its caller goes on, and its own
    /// graph still ends at that call, before the code of the next function.
    #[test]
    fn a_function_that_returns_still_ends_a_path_at_its_call() {
        for known_by_name in [true, false] {
            let mut code = Packed::default();
            let exit = code.function("exit", &[&bytes(&[0x0f, 0x0b])]);
            let leaves = code.function("leaves", &[&call_to(exit)]);
            let ends = if known_by_name { exit } else { leaves };
            // jne +1; ret; call ends
            let function =
                code.function("function", &[&bytes(&[0x75, 0x01, 0xc3]), &call_to(ends)]);
            code.function("next", &[&|_| long()]);
            let caller = code.function("caller", &[&call_to(function), &bytes(&[0xc3])]);
            let (_scratch, image) = code.image("closure-one-path-returns");
            assert_eq!(settled(&image, function), None);
            assert!(!call_ends(&image, caller, AnalysisProfile::Current));
            let graph = analyze_function_with_profile(
                &image,
                function,
                LIMITS,
                AnalysisProfile::Current,
                None,
            )
            .unwrap();
            assert_eq!(graph.instruction_count, 3, "{:?}", graph.warnings);
            assert_eq!(graph.noreturn_calls(), [function + 3]);
        }
    }

    /// A traversal made again ends at the calls known by name already. Where
    /// no other call ends a path it is judged itself, and where one does the
    /// examination makes one more, as it does for a traversal made once.
    #[test]
    fn a_traversal_made_again_is_judged_itself() {
        // je +5; call `report`, which leaves here, too; call exit
        for (report, made) in [(&[0xc3][..], 2), (&[0x0f, 0x0b][..], 3)] {
            let mut code = Packed::default();
            let exit = code.function("exit", &[&bytes(&[0x0f, 0x0b])]);
            let report = code.function("report", &[&|_| report.to_vec()]);
            let parts = reports(exit, report);
            let parts: Vec<&dyn Fn(u64) -> Vec<u8>> = parts.iter().map(|part| &**part).collect();
            let function = code.function("function", &parts);
            code.function("next", &[&|_| long()]);
            let (_scratch, image) = code.image("closure-judged-itself");
            // Its answer is known already, and so is what `exit` does here.
            settled(&image, report);
            {
                let _scope = super::super::call_cycles::enter(true);
                let isa = InstructionSet::X86;
                assert_eq!(super::super::own_names::returning(&image, exit, isa), None);
            }
            super::super::PROOF_GRAPHS.set(0);
            let proof = settled(&image, function).unwrap();
            assert!(proof.grounded, "{proof:?}");
            assert_eq!(proof.instructions, 3);
            assert_eq!(super::super::PROOF_GRAPHS.get(), made);
        }
    }

    /// What a traversal did not see proves nothing: a function whose return
    /// lies behind its limits is not taken for one that does not return,
    /// also where the only calls it met end their paths.
    #[test]
    fn a_return_behind_the_limits_is_never_left_out() {
        type Body = fn(u64, u64) -> Vec<Box<dyn Fn(u64) -> Vec<u8>>>;
        // je +5; call exit; cld ...; ret
        let last: Body = |exit, _| {
            vec![
                Box::new(move |at| maybe(call_to(exit)(at + 2))),
                Box::new(|_| long()),
            ]
        };
        // jz far; cld ...; ret; far: call exit
        let first: Body = |exit, _| {
            vec![
                Box::new(|_| {
                    let mut code = vec![0x0f, 0x84];
                    code.extend((long().len() as i32).to_le_bytes());
                    code
                }),
                Box::new(|_| long()),
                Box::new(call_to(exit)),
            ]
        };
        for (body, next) in [
            (last, vec![0xc3]),
            (last, long()),
            (first, vec![0xc3]),
            (first, long()),
        ] {
            let (code, function, caller) = called("exit", next, body);
            let (_scratch, image) = code.image("closure-return-behind");
            assert_eq!(settled(&image, function), None);
            assert_eq!(settled_before(&image, function), None);
            assert!(!call_ends(&image, caller, AnalysisProfile::Current));
        }
        // Mach-O arm64 examines a traversal that stopped, too: `cbnz x0,
        // +8; bl _main`, then the `nop`s and the `ret`.
        let mut bytes = truncated_image_bytes(true, 0);
        let at = (TRUNCATED - 0x1_0000_0000) as usize + 4;
        let never = 0x9400_0000 | ((NEVER.wrapping_sub(TRUNCATED + 4) >> 2) as u32 & 0x03ff_ffff);
        bytes[at..at + 4].copy_from_slice(&never.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&0xd503_201f_u32.to_le_bytes());
        let (_scratch, image) = open("closure-return-behind-macho", &bytes);
        assert_eq!(
            caller_noreturn(&image, AnalysisProfile::Current),
            [""; 0],
            "the callee returns after 300 instructions"
        );
    }

    /// A call that raises ends its path, but a handler further up may catch
    /// what it raises, so the function that makes it is proven only as far
    /// as its call sites agree. That the traversal was made again to end at
    /// the call does not change that. On PE x64, where the closure knows
    /// that no handler covers the function, the call counts as it does
    /// anywhere else, and a handler over the function denies it.
    #[test]
    fn a_call_that_raises_stays_catchable_where_a_traversal_ends_at_it() {
        for raises in [
            "__cxa_throw",
            "__cxa_rethrow",
            "_ZSt17__throw_bad_allocv",
            "_ZSt20__throw_length_errorPKc",
            "_Unwind_Resume",
        ] {
            let [short, behind_limits] = [vec![0xc3], long()].map(|next| {
                let (code, function, caller) = called(raises, next, reports);
                let (_scratch, image) = code.image("closure-raises");
                let proof = settled(&image, function).unwrap();
                assert!(!proof.stands_alone(), "{raises}: {proof:?}");
                assert_eq!(proof.instructions, 3, "{raises}");
                // Its caller goes on after the call, where a handler returns.
                assert!(
                    !call_ends(&image, caller, AnalysisProfile::Current),
                    "{raises}"
                );
                proof
            });
            assert_eq!(short, behind_limits, "{raises}");
        }
        for tail in [vec![0xc3], long()] {
            let mut code = Code::default();
            code.function(&[&bytes(&[0xc3])]).function(&[
                &pad(16),
                &|at| maybe(call(0)(at + 2)),
                &leave,
            ]);
            code.tail = tail;
            for (handler, grounded) in [(None, true), (Some(at(1)), false)] {
                let (_scratch, image) = code.image_importing(
                    "closure-raises-pe",
                    handler,
                    "VCRUNTIME140.dll",
                    "_CxxThrowException",
                );
                let proof = settled(&image, at(1)).unwrap();
                assert_eq!(proof.stands_alone(), grounded, "{handler:x?}: {proof:?}");
            }
        }
    }

    /// The call of a failed stack check says nothing about the function that
    /// makes it, which returns when the check passes. Where the traversal
    /// spends its limits behind that call and has met no other end, it is
    /// not made again, and the function stays unproven.
    #[test]
    fn a_failed_stack_check_is_no_evidence_for_its_function() {
        const FAIL: &str = "__stack_chk_fail";
        for next in [vec![0xc3], long()] {
            // je +1; ret; call __stack_chk_fail
            let (code, function, caller) = called(FAIL, next, |fail, _| {
                vec![
                    Box::new(bytes(&[0x74, 0x01, 0xc3])),
                    Box::new(call_to(fail)),
                ]
            });
            let (_scratch, image) = code.image("closure-stack-check");
            assert_eq!(settled(&image, function), None);
            assert!(!call_ends(&image, caller, AnalysisProfile::Current));
        }
        let (code, function, _) = called(FAIL, long(), reports);
        let (_scratch, image) = code.image("closure-stack-check-alone");
        assert_eq!(settled(&image, function), None);
        assert_eq!(settled_before(&image, function), None);
    }

    /// A small generator (xorshift), so that the graphs below are the same
    /// in every run.
    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }
    }

    /// Functions of up to two calls, conditional or not, and one of several
    /// ends, that call each other at random.
    fn random_code(random: &mut Random, count: usize) -> Code {
        let mut code = Code::default();
        for _ in 0..count {
            let mut parts: Vec<Box<dyn Fn(u64) -> Vec<u8>>> = Vec::new();
            for _ in 0..random.below(3) {
                let to = random.below(count);
                parts.push(match random.below(4) {
                    0 => Box::new(call(to)),
                    1 | 2 => Box::new(move |at| maybe(call(to)(at + 2))),
                    _ => Box::new(|at| maybe(leave(at + 2))),
                });
            }
            let to = random.below(count);
            match random.below(12) {
                0..5 => parts.push(Box::new(call(to))),
                5..8 => parts.push(Box::new(leave)),
                8 => parts.push(Box::new(bytes(&[0x0f, 0x0b]))),
                9 => parts.push(Box::new(bytes(&[0xcc]))),
                10 => parts.push(Box::new(bytes(&[0xff, 0xd0]))),
                _ => parts.push(Box::new(bytes(&[0xc3]))),
            }
            // Half of them end where the next one starts, within the
            // padding a call site is judged by.
            if random.below(2) == 0 {
                parts.insert(0, Box::new(pad(8)));
            }
            let parts: Vec<&dyn Fn(u64) -> Vec<u8>> = parts.iter().map(|part| &**part).collect();
            code.function(&parts);
        }
        code
    }

    thread_local! {
        /// The function [`meanwhile`] asks about.
        static MEANWHILE: Cell<u64> = const { Cell::new(0) };
    }

    /// What another worker may settle while a search holds functions open.
    fn meanwhile(image: &Image) {
        proof(image, MEANWHILE.get(), InstructionSet::X86);
    }

    /// The closure finds the least solution of the whole image, whatever is
    /// asked first and whatever another search settles meanwhile: it is the
    /// one that full rounds over all functions without a bound arrive at,
    /// and that examining every function again and again in any order does,
    /// and no examination on the way takes an answer back. Whether a
    /// function makes a call at all is the same in every examination: that
    /// of its first traversal.
    ///
    /// In half the images a long function follows the others, so that the
    /// traversals that run on into it stop at their limits. In a third a
    /// handler covers one function.
    ///
    /// The closure leaves out the examinations a proof is no news to, the
    /// full rounds do not. And with a limit on the size of a cycle that some
    /// pass and some do not, every order still gives the same answers, none
    /// of them more than without.
    #[test]
    fn every_order_reaches_the_answers_of_the_closure() {
        let mut random = Random(0x5a77_0d15_ca11_ab1e);
        let _scope = super::super::call_cycles::enter(true);
        let isa = InstructionSet::X86;
        let mut seen = [0_usize; 3];
        let (mut call_free, mut made_again) = (0, 0);
        let (mut given_up, mut limited) = (0, 0);
        PASSED_BY.set(0);
        for case in 0..150 {
            let count = 2 + random.below(11);
            let mut code = random_code(&mut random, count);
            if random.below(2) == 0 {
                code.tail = long();
            }
            let handler = (random.below(3) == 0).then(|| at(random.below(count)));
            let (_scratch, image) = code.image("closure-random", handler);
            let search = Search {
                image: &image,
                isa,
                limits: false,
                slot: NEW,
                cycles: true,
                unstored: HashMap::new(),
                open: HashMap::new(),
                kinds: RefCell::default(),
                callees: Vec::new(),
                visited: 0,
                kept: 0,
                kept_instructions: 0,
            };
            // A function that returns whatever its callees do is settled
            // before any of them is asked about (`Search::enter`).
            let firsts: Vec<Option<Traversal>> = (0..count)
                .map(|index| search.traverse(at(index)).unwrap())
                .map(|first| {
                    made_again += usize::from(!first.named.is_empty());
                    (!search.returns_anyway(&first.graph, &[], false)).then_some(first)
                })
                .collect();
            let examine = |index: usize, answers: &Answers| -> Option<NoReturnProof> {
                let first = firsts[index].as_ref()?;
                let found = search.examine(at(index), first, answers, &mut |_, _| {})?;
                let calls = first
                    .graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .any(|record| matches!(record.flow.as_str(), "call" | "indirect_call"));
                assert_eq!(found.call_free, !calls, "case {case}, {index}");
                Some(found)
            };
            let none: Answers = (0..count).map(|index| (at(index), None)).collect();
            // Full rounds, each read from the one before.
            let mut expected = none.clone();
            for round in 0.. {
                // An answer rises twice at most.
                assert!(round <= 2 * count + 1, "case {case}");
                let next: Answers = (0..count)
                    .map(|index| (at(index), examine(index, &expected)))
                    .collect();
                if next == expected {
                    break;
                }
                expected = next;
            }
            for _ in 0..3 {
                let mut answers = none.clone();
                let mut quiet = 0;
                while quiet < 8 * count {
                    let index = random.below(count);
                    let found = examine(index, &answers);
                    let before = answers.insert(at(index), found).unwrap();
                    assert!(rank(found) >= rank(before), "case {case}, {index}");
                    quiet = if found == before { quiet + 1 } else { 0 };
                }
                // Every function once more, in case one was not drawn.
                for index in 0..count {
                    let found = examine(index, &answers);
                    assert_eq!(answers[&at(index)], found, "case {case}, {index}");
                }
                assert_eq!(answers, expected, "case {case}");
            }
            for forced in [false, false, true, true, true, true] {
                let (_scratch, fresh) = code.image("closure-random-fresh", handler);
                if forced {
                    MEANWHILE.set(at(random.below(count)));
                    HOOK.set(Some((at(random.below(count)), meanwhile)));
                }
                let first = random.below(count);
                for index in (first..count).chain(0..first) {
                    let found = proof(&fresh, at(index), isa);
                    assert_eq!(found, expected[&at(index)], "case {case}, {index}");
                }
                HOOK.set(None);
            }
            // Limits around the work of the cycles of these images.
            CYCLE_WORK.set(8 + random.below(120));
            let mut within: Option<Answers> = None;
            for forced in [false, false, true, true] {
                let (_scratch, fresh) = code.image("closure-random-limit", handler);
                if forced {
                    MEANWHILE.set(at(random.below(count)));
                    HOOK.set(Some((at(random.below(count)), meanwhile)));
                }
                let first = random.below(count);
                let found: Answers = (first..count)
                    .chain(0..first)
                    .map(|index| (at(index), proof(&fresh, at(index), isa)))
                    .collect();
                HOOK.set(None);
                for (target, proof) in &found {
                    let without = rank(expected[target]);
                    assert!(rank(*proof) <= without, "case {case}, 0x{target:x}");
                }
                let first = within.get_or_insert_with(|| found.clone());
                assert_eq!(*first, found, "case {case}");
            }
            CYCLE_WORK.set(MAX_CYCLE_WORK);
            if within.as_ref() == Some(&expected) {
                limited += 1;
            } else {
                given_up += 1;
            }
            for proof in expected.values() {
                seen[usize::from(rank(*proof))] += 1;
                call_free += usize::from(proof.is_some_and(|proof| proof.call_free));
            }
        }
        // The graphs exercise all three answers, functions without a call
        // among them, and traversals that are made again.
        assert!(seen.iter().all(|&count| count > 100), "{seen:?}");
        assert!(
            call_free > 10 && made_again > 10,
            "{call_free} {made_again}"
        );
        assert!(PASSED_BY.get() > 100, "{}", PASSED_BY.get());
        assert!(given_up > 10 && limited > 10, "{given_up} {limited}");
    }

    /// Workers that share an image settle its components at the same time,
    /// each beginning somewhere else, and all find what one search finds.
    #[test]
    fn many_searches_at_once_find_the_answers_of_one() {
        const WORKERS: usize = 8;
        let check =
            |name: &str, image: &dyn Fn(&str) -> (fixtures::Scratch, Image), all: &[u64]| {
                let (_scratch, alone) = image(name);
                let expected: Vec<_> = all.iter().map(|&target| settled(&alone, target)).collect();
                let (_scratch, shared) = image(name);
                let start = std::sync::Barrier::new(WORKERS);
                std::thread::scope(|scope| {
                    for worker in 0..WORKERS {
                        let (shared, expected, start) = (&shared, &expected, &start);
                        let limit = CYCLE_WORK.get();
                        scope.spawn(move || {
                            CYCLE_WORK.set(limit);
                            let first = worker * all.len() / WORKERS;
                            start.wait();
                            for index in (first..all.len()).chain(0..first) {
                                let found = settled(shared, all[index]);
                                assert_eq!(found, expected[index], "{name}: {index}");
                            }
                        });
                    }
                });
            };
        let mut random = Random(0x0dd5_eed5_0f7e_4d5a);
        for _ in 0..40 {
            let mut code = random_code(&mut random, 12);
            code.tail = long();
            let all: Vec<u64> = (0..12).map(at).collect();
            check("closure-threads", &|name| code.image(name, None), &all);
        }
        let ring = fixtures::elf64_code(&ring_of(400));
        let all: Vec<u64> = (0..400).map(|index| RING + index * 16).collect();
        check("closure-threads-ring", &|name| open(name, &ring), &all);
        // And stop at the same place where the bound ends the search.
        let (dense, all) = dense_of(DENSE.0, DENSE.1, true);
        let dense = fixtures::elf64_code(&dense);
        check("closure-threads-dense", &|name| open(name, &dense), &all);
        let (first, _, stopped) = WORK.get();
        assert!(stopped);
        // And where the cycle is just within, or past, the limit.
        for limit in [first, first - 1] {
            CYCLE_WORK.set(limit);
            check("closure-threads-limit", &|name| open(name, &dense), &all);
        }
        CYCLE_WORK.set(MAX_CYCLE_WORK);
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

    /// The code at a landing pad is read with the `Current` of the release
    /// that made the plan, whatever the plan's own analyzer is. The chain of
    /// [`code`] tells the `Current` of 0.2.4 from a profile without the
    /// closure, and the cycle of [`ring`] tells it from the `Current` of
    /// 0.2.5. Both pads stand five calls from the `ud2`, out of reach of the
    /// bounded proof.
    #[test]
    fn a_landing_pad_is_read_as_its_plan_was_made() {
        use crate::decompile::callee_reads::{StoredReads, plan_analysis};
        let mut stores = Vec::new();
        for (name, code, pad) in [
            ("closure-pad-chain", code(), CHAIN[4]),
            ("closure-pad-ring", ring(), RING + 5 * 16),
        ] {
            let root = fixtures::Scratch::new(name);
            let binary_id = import_fixture(&root.0, &fixtures::elf64_code(&code));
            let reads = StoredReads::new(root.0.clone(), binary_id);
            stores.push((reads, pad, root));
        }
        let ends = || -> Vec<bool> {
            stores
                .iter()
                .map(|(reads, pad, _)| {
                    let graph = reads.landing_pad_graph(*pad).unwrap();
                    graph.noreturn_calls() == [*pad]
                })
                .collect()
        };
        assert_eq!(ends(), [true, true]);
        for (analysis, outputs_025, expected) in [
            (AnalysisProfile::Current, true, [true, true]),
            (AnalysisProfile::PreXbeKernelImports, true, [true, true]),
            (AnalysisProfile::PreOutputs025, false, [true, false]),
            (AnalysisProfile::PreXbeKernelImports, false, [true, false]),
        ] {
            let _plan = plan_analysis(analysis).made_with_outputs_025(outputs_025);
            assert_eq!(ends(), expected, "{outputs_025}");
            {
                // A plan that does not say is one of an earlier release.
                let _nested = plan_analysis(analysis);
                assert_eq!(ends(), [true, false]);
            }
            assert_eq!(ends(), expected, "{outputs_025}");
        }
        assert_eq!(ends(), [true, true]);
    }

    /// The same for Mach-O code. That of x86-64 has its calls settled over the
    /// closure from 0.2.6 on: `calls_dies` of the C++ fixture calls a function
    /// that ends in `abort`, and code follows its call. That of AArch64 has them
    /// settled by landing pads from 0.2.7 on: `calls_dies_guarded` calls one that
    /// has such a pad.
    #[test]
    fn a_landing_pad_of_mac_code_is_read_as_its_plan_was_made() {
        use crate::decompile::callee_reads::{StoredReads, plan_analysis};
        let intel = &include_bytes!("../../tests/fixtures/noreturn/mac-x64-clang-O1.macho")[..];
        let arm64 = &include_bytes!("../../tests/fixtures/noreturn/mac-a64-clang-O1.macho")[..];
        for (file, caller, at_026) in [(intel, 0x1_0000_0a00, 1), (arm64, 0x1_0000_0ae0, 0)] {
            let root = fixtures::Scratch::new("closure-pad-mac");
            let binary_id = import_fixture(&root.0, file);
            let reads = StoredReads::new(root.0.clone(), binary_id);
            let ends = || {
                let graph = reads.landing_pad_graph(caller).unwrap();
                graph.noreturn_calls().len()
            };
            assert_eq!(ends(), 1);
            for (analysis, [outputs_026, outputs_027], expected) in [
                (AnalysisProfile::Current, [true, true], 1),
                (AnalysisProfile::PreOutputs027, [true, false], at_026),
                (AnalysisProfile::PreOutputs026, [false, false], 0),
            ] {
                let _plan = plan_analysis(analysis)
                    .made_with_outputs_025(true)
                    .made_with_outputs_026(outputs_026)
                    .made_with_outputs_027(outputs_027);
                assert_eq!(ends(), expected, "0x{caller:x} {outputs_026} {outputs_027}");
            }
        }
    }

    /// A closed closure settles nothing more: a function it had not settled
    /// is answered "may return", which ends no path, and a settled answer
    /// stays.
    #[test]
    fn a_closed_closure_answers_may_return_for_what_it_had_not_settled() {
        with_image("closure-closed", |image| {
            assert!(proof(image, CHAIN[0], InstructionSet::X86).is_some());
            for slot in [OLD, NEW] {
                image.close_noreturn_closure(slot);
                assert!(image.noreturn_closure_closed(slot));
            }
            // Settled before: remembered.
            assert!(proof(image, CHAIN[0], InstructionSet::X86).is_some());
            assert!(proof(image, LEAF, InstructionSet::X86).is_some());
            // Not settled before: not proven now, and nothing is recorded.
            assert_eq!(proof(image, CHAIN[4], InstructionSet::X86), None);
            assert_eq!(image.noreturn_closure_proof(CHAIN[4], OLD), None);
            assert!(!image.record_noreturn_closure_proofs(&[(CHAIN[4], None)], OLD));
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

    /// A Mach-O arm64 or x86-64 image whose `__text` (0x100000300 to
    /// 0x100001bc0) holds:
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
    /// as the one of dyld's `__assert_rtn` does. The x86-64 code is the same,
    /// with `ud2`, `call` and `jne`. `TRUNCATED` begins with `front` more
    /// `nop`s.
    fn truncated_image_bytes(arm64: bool, front: usize) -> Vec<u8> {
        let mut bytes = mac_image_bytes(arm64, 0x18c0);
        let put32 = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let at = |address: u64| (address - 0x1_0000_0000) as usize;
        if !arm64 {
            let trap = [0x0f, 0x0b];
            let caller = [&call_to(TRUNCATED)(CALLER)[..], &trap].concat();
            let call = call_to(NEVER)(TRUNCATED + front as u64 + 3);
            let front = vec![0x90; front];
            let truncated = [&front, &[0x75, 1, 0x90][..], &call, &[0x90; 300], &[0xc3]].concat();
            for (start, code) in [
                (NEVER, &trap[..]),
                (CALLER, &caller),
                (TRUNCATED, &truncated),
            ] {
                bytes[at(start)..at(start) + code.len()].copy_from_slice(code);
            }
            return bytes;
        }
        put32(&mut bytes, at(NEVER), 0xd420_0020);
        put32(&mut bytes, at(CALLER), bl(CALLER, TRUNCATED));
        put32(&mut bytes, at(CALLER) + 4, 0xd420_0020);
        for index in 0..front {
            put32(&mut bytes, at(TRUNCATED) + index * 4, 0xd503_201f);
        }
        let truncated = TRUNCATED + front as u64 * 4;
        put32(&mut bytes, at(truncated), 0xb500_0040); // cbnz x0, +8
        put32(&mut bytes, at(truncated) + 4, 0xd503_201f);
        put32(&mut bytes, at(truncated) + 8, bl(truncated + 8, NEVER));
        for index in 0..300 {
            put32(&mut bytes, at(truncated) + 12 + index * 4, 0xd503_201f);
        }
        put32(&mut bytes, at(truncated) + 12 + 300 * 4, 0xd65f_03c0);
        bytes
    }

    /// A Mach-O arm64 or x86-64 image with room for `code` bytes in its `__text`,
    /// which starts at `NEVER` (0x100000300). `_main` is there, and
    /// `_local_helper` at `CALLER`.
    fn mac_image_bytes(arm64: bool, code: usize) -> Vec<u8> {
        let text_end = 0x300 + code;
        let link = (text_end + 0x40).next_multiple_of(0x100);
        let memory = link.next_multiple_of(0x1000);
        let put32 = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let put64 = |bytes: &mut [u8], at: usize, value: u64| {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        };
        let mut bytes = fixtures::macho64();
        let linkedit_data = bytes[0x400..0x500].to_vec();
        bytes.resize(link + 0x100, 0);
        bytes[0x300..link].fill(0);
        bytes[link..].copy_from_slice(&linkedit_data);
        if arm64 {
            put32(&mut bytes, 4, 0x0100_000c); // CPU_TYPE_ARM64
            put32(&mut bytes, 8, 0); // CPU_SUBTYPE_ARM64_ALL
        }
        // __TEXT: vmsize and filesize; __text and __cstring.
        let text = 0x20;
        put64(&mut bytes, text + 32, memory as u64);
        put64(&mut bytes, text + 48, link as u64);
        put64(&mut bytes, text + 72 + 40, (text_end - 0x300) as u64);
        put64(&mut bytes, text + 152 + 32, 0x1_0000_0000 + text_end as u64);
        put32(&mut bytes, text + 152 + 48, text_end as u32);
        // __LINKEDIT and the symbol and string tables in it.
        let linkedit = text + 232;
        put64(&mut bytes, linkedit + 24, 0x1_0000_0000 + memory as u64);
        put64(&mut bytes, linkedit + 40, link as u64);
        let symtab = linkedit + 72;
        put32(&mut bytes, symtab + 8, link as u32);
        put32(&mut bytes, symtab + 16, link as u32 + 0x40);
        // _local_helper's n_value.
        put64(&mut bytes, link + 8, CALLER);
        bytes
    }

    /// `bl to` at `from`.
    fn bl(from: u64, to: u64) -> u32 {
        0x9400_0000 | ((to.wrapping_sub(from) >> 2) as u32 & 0x03ff_ffff)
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
            let binary_id = import_fixture(&root.0, &truncated_image_bytes(true, 0));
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

    /// The same traversal in x86-64 code. Releases before 0.2.6 looked two
    /// calls deep there and proved this one, so it must stay proven where the
    /// calls are settled over the closure.
    #[test]
    fn a_truncated_first_traversal_is_examined_in_intel_mac_code() {
        for profile in [AnalysisProfile::PreOutputs026, AnalysisProfile::Current] {
            let root = fixtures::Scratch::new("closure-limits-intel");
            let binary_id = import_fixture(&root.0, &truncated_image_bytes(false, 0));
            let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
            let found = caller_noreturn(&Image::open(&snapshot).unwrap(), profile);
            assert_eq!(found.len(), 1, "{found:?}");
            let call = format!("noreturn: call at 0x{CALLER:x} to 0x{TRUNCATED:x}: ");
            assert!(found[0].starts_with(&call), "{found:?}");
        }
    }

    /// A function of its own instructions past the limits of the first traversal
    /// is looked at with wider ones, and one past those is not proven.
    #[test]
    fn a_long_function_of_mac_code_is_examined_to_its_end() {
        for arm64 in [false, true] {
            let found = |front: usize, profile| {
                let root = fixtures::Scratch::new("closure-limits-wide");
                let binary_id = import_fixture(&root.0, &truncated_image_bytes(arm64, front));
                let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
                caller_noreturn(&Image::open(&snapshot).unwrap(), profile).len()
            };
            let narrow = super::super::NORETURN_PROOF_LIMITS.max_instructions;
            let wide = super::super::WIDE_PROOF_LIMITS.max_instructions;
            assert_eq!(found(narrow, AnalysisProfile::Current), 1, "{arm64}");
            assert_eq!(found(narrow, AnalysisProfile::PreOutputs026), 0, "{arm64}");
            assert_eq!(found(wide - 4, AnalysisProfile::Current), 1, "{arm64}");
            assert_eq!(found(wide, AnalysisProfile::Current), 0, "{arm64}");
        }
    }

    /// The same for the proofs of functions that branch to a trap: from 0.2.7 on
    /// they stand alone, in the code of both machines. `dies_or_traps` traps if
    /// its argument is negative and ends in `abort` otherwise. No ELF image has
    /// the rule, whatever its plan.
    #[test]
    fn an_image_of_mac_code_keeps_the_proofs_by_traps_apart() {
        let intel = &include_bytes!("../../tests/fixtures/noreturn/mac-x64-traps-O1.macho")[..];
        let arm64 = &include_bytes!("../../tests/fixtures/noreturn/mac-a64-traps-O1.macho")[..];
        let profiles = [
            AnalysisProfile::PreOutputs026,
            AnalysisProfile::PreOutputs027,
            AnalysisProfile::Current,
        ];
        for (file, caller, call) in [
            (intel, 0x1_0000_06f0, 0x1_0000_06ff),
            (arm64, 0x1_0000_06ac, 0x1_0000_06c8),
        ] {
            let ends = |image: &Image, profile| {
                analyze_function_with_profile(image, caller, LIMITS, profile, None)
                    .unwrap()
                    .noreturn_calls()
            };
            for order in [[0, 1, 2, 1], [2, 1, 0, 2], [1, 2, 1, 0]] {
                let (_scratch, image) = open("closure-traps", file);
                for index in order {
                    let expected = if index == 2 { vec![call] } else { vec![] };
                    assert_eq!(ends(&image, profiles[index]), expected, "{order:?} {index}");
                }
            }
        }
        with_image("closure-traps-elf", |image| {
            let _scope = super::super::outputs_027::enter(true);
            assert!(!super::super::decides_by_traps(image));
        });
    }

    /// Two functions of a PE image that only call each other prove nothing about
    /// each other, under the rules of 0.2.7 as under the earlier ones. Only
    /// Mach-O images take the greatest solution of such a cycle, for the landing
    /// pads that are read there ([`super::super::landing_pad_proofs`]).
    #[test]
    fn a_cycle_of_calls_in_a_windows_program_is_not_proven() {
        const ENTRY: u64 = 0x1_4000_1000;
        // Each: call <the function>; int3. The first calls the second, and the
        // second and the third call each other.
        let bytes = crate::discovery::padding_tests::pe_with_code(&[
            (0, &[0xe8, 0x0b, 0, 0, 0]),
            (0x10, &[0xe8, 0x0b, 0, 0, 0]),
            (0x20, &[0xe8, 0xeb, 0xff, 0xff, 0xff]),
        ]);
        for profile in [AnalysisProfile::PreOutputs027, AnalysisProfile::Current] {
            let image =
                Image::open_snapshot_bytes("cycle.exe".as_ref(), bytes.clone().into()).unwrap();
            assert_eq!(image.info.entry, Some(ENTRY));
            let graph =
                analyze_function_with_profile(&image, ENTRY, LIMITS, profile, None).unwrap();
            assert!(graph.noreturn_calls().is_empty());
        }
    }

    /// One image answers a plan of 0.2.6 and a new one, in either order, as a
    /// fresh image does: the proofs that rest on landing pads are kept apart, and
    /// so are the summaries of the registers a callee keeps, which are read from
    /// its graph under the same rule. `calls_dies_guarded` of the C++ fixture
    /// calls a function that ends in `abort` and runs a destructor when what it
    /// calls throws.
    #[test]
    fn an_image_of_arm64_mac_code_keeps_the_proofs_by_landing_pads_apart() {
        const CALLS_DIES_GUARDED: u64 = 0x1_0000_0ae0;
        const CALL: u64 = 0x1_0000_0afc;
        let file = include_bytes!("../../tests/fixtures/noreturn/mac-a64-clang-O1.macho");
        let profiles = [
            AnalysisProfile::PreOutputs025,
            AnalysisProfile::PreOutputs026,
            AnalysisProfile::Current,
        ];
        let graph = |image: &Image, profile| {
            analyze_function_with_profile(image, CALLS_DIES_GUARDED, LIMITS, profile, None).unwrap()
        };
        let fresh = profiles.map(|profile| {
            let (_scratch, image) = open("closure-pads-fresh", file);
            graph(&image, profile)
        });
        let ends = fresh.each_ref().map(FunctionGraph::noreturn_calls);
        assert_eq!(ends, [vec![], vec![], vec![CALL]]);
        let evidence = &fresh[2].warnings;
        assert!(
            evidence.iter().any(|warning| warning
                .ends_with("; LC_FUNCTION_STARTS lists it, and its exception table was read")),
            "{evidence:?}"
        );
        for order in [[0, 1, 2, 1], [2, 1, 0, 2], [1, 2, 1, 0]] {
            let (_scratch, image) = open("closure-pads-shared", file);
            for index in order {
                assert!(
                    crate::graph_codec::same_graph(
                        &graph(&image, profiles[index]),
                        &fresh[index],
                        true
                    ),
                    "{order:?} {index}"
                );
            }
        }
    }
}
