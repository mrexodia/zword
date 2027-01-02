//! 32-bit x86 Windows calling conventions (PE i386 graphs, IR schema 49).
//!
//! A 32-bit call passes its arguments on the stack, and under `__stdcall`,
//! `__fastcall` and `__thiscall` the callee removes them itself with
//! `ret N` ("Argument passing and naming conventions", Microsoft Learn).
//! The stack pointer after a call therefore depends on the callee, and no
//! value of it can be assumed without evidence. This module reads that
//! evidence, labels where it came from, and models a call only when it
//! fixes the bytes the callee pops:
//!
//! - the callee's own code (observed, [`I386Basis::CalleeCode`]): every
//!   `ret N` of a direct callee with its stack pointer back at the return
//!   address, followed through the callee's pushes, pops, frame pointer and
//!   its own calls, and the registers ECX and EDX it reads before writing
//!   them (`__thiscall`, `__fastcall`). [`annotate`] records it in the
//!   caller's graph as `i386 callee stack:` warnings;
//! - matching near returns after an unresolved call (inferred, PE i386
//!   sweep v187). [`infer_return_pops`] checks a possible stack balance.
//!   A call relying on that balance keeps the decompilation partial;
//! - an `@N` decoration of an import name (observed, [`I386Basis::Decoration`]);
//! - the declared prototype of an import (`WINAPI` is `__stdcall`; inferred
//!   from the prototype database, [`I386Basis::ImportPrototype`]);
//! - the caller removing the bytes it passed right after the call
//!   (`add esp, N`, `pop ecx`; inferred `__cdecl`, [`I386Basis::CallerCleanup`]).
//!
//! The same register evidence fixes a function's own interface: a function
//! whose entry reads ECX or EDX before writing them is `__thiscall` or
//! `__fastcall` (see [`own_convention`]), so its parameter list names those
//! registers and not only the stack words its returns pop. From 0.2.5 a
//! register the function pushes counts by what becomes of the word
//! (`x86_32_words.rs`). A body that
//! reads another register at entry, which no 32-bit convention passes,
//! keeps the convention its returns show; a read of the frame pointer EBP
//! is no such register, because a prologue helper may set it.
//!
//! Where none applies, or the evidence disagrees, the call keeps its opaque
//! effect with a reason saying which. A modeled call is `Effect::AbiCall`
//! under [`CallConvention::I386`], followed, when the callee pops bytes, by
//! the write `esp = esp + N` (see `callee_effects::kept_call`). The caller's
//! stack depth is then followed over its graph with the modeled calls: a
//! return whose stack pointer is not the one at entry, or a join whose paths
//! disagree about it, puts every call of the function back.
//!
//! [`annotate`] also attributes calls and jumps through import address
//! table slots (`call [__imp__X]`, and `call esi` after `mov esi,
//! [__imp__X]` on every path), as the x86-64 graph annotation does for
//! RIP-relative slots.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{
    AnalysisProfile, FunctionGraph, InstructionRecord, Limits, i386_table_scope,
};
use crate::image::Image;
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, IrBlock, LiftStatus, Location, RegisterSlice,
    Value,
};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::PeImportTarget;
use crate::x86_32_results::{self, Leaves, Results};

/// Prefix of the graph warning that lists, per direct callee, what its
/// code shows about its stack and register interface.
pub const CALLEE_STACK_WARNING_PREFIX: &str = "i386 callee stack: ";

/// The convention of one modeled call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Kind {
    /// Arguments on the stack, removed by the caller.
    Cdecl,
    /// Arguments on the stack, removed by the callee.
    Stdcall,
    /// The first two arguments in ECX and EDX, the rest on the stack,
    /// removed by the callee.
    Fastcall,
    /// `this` in ECX, the arguments on the stack, removed by the callee.
    Thiscall,
    /// The MSVC stack probe (`_alloca_probe`, `__chkstk`): it moves the
    /// stack pointer down by EAX bytes and returns.
    StackProbe,
}

impl I386Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cdecl => "i386_cdecl",
            Self::Stdcall => "i386_stdcall",
            Self::Fastcall => "i386_fastcall",
            Self::Thiscall => "i386_thiscall",
            Self::StackProbe => "i386_stack_probe",
        }
    }

    /// The registers a call reads: the stack pointer and the register
    /// arguments.
    pub const fn input_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall => &["esp"],
            Self::Fastcall => &["esp", "ecx", "edx"],
            Self::Thiscall => &["esp", "ecx"],
            Self::StackProbe => &["esp", "eax"],
        }
    }

    /// Integer argument registers in parameter order.
    pub const fn argument_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall | Self::StackProbe => &[],
            Self::Fastcall => &["ecx", "edx"],
            Self::Thiscall => &["ecx"],
        }
    }
}

/// What fixed the convention of a call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Basis {
    /// The callee's returns, read from its code (observed).
    CalleeCode,
    /// The return immediate is observed. The position of the return
    /// address after an inner call is inferred.
    CalleeReturns,
    /// The `@N` of the import's decorated name (observed).
    Decoration,
    /// The import's declared prototype (inferred from the database).
    ImportPrototype,
    /// The caller removes the pushed arguments right after the call
    /// (inferred `__cdecl`).
    CallerCleanup,
    /// The function's own returns (its own interface).
    OwnReturns,
    /// The registers the function's own entry reads (its own interface):
    /// ECX for `__thiscall`, ECX and EDX for `__fastcall`.
    OwnEntry,
    /// The Control Flow Guard check slot the load configuration declares
    /// (observed): `__guard_check_icall_fptr`, called with the target in
    /// ECX and removing nothing.
    GuardCheck,
}

impl I386Basis {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CalleeCode => "callee ret",
            Self::CalleeReturns => "callee ret, depth unproven",
            Self::Decoration => "decorated name",
            Self::ImportPrototype => "import prototype",
            Self::CallerCleanup => "caller cleanup",
            Self::OwnReturns => "own returns",
            Self::OwnEntry => "own entry registers",
            Self::GuardCheck => "load config guard check",
        }
    }
}

const fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

/// Register names for a non-standard entry-register bitmask (`I386Call::extra_regs`).
pub(crate) fn extra_register_names(mask: u8) -> impl Iterator<Item = &'static str> {
    const EXTRA: [(u8, &str); 5] = [
        (1 << 0, "eax"),
        (1 << 3, "ebx"),
        (1 << 5, "ebp"),
        (1 << 6, "esi"),
        (1 << 7, "edi"),
    ];
    EXTRA
        .into_iter()
        .filter_map(move |(bit, name)| (mask & bit != 0).then_some(name))
}

/// A modeled 32-bit call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct I386Call {
    pub kind: I386Kind,
    /// Bytes of arguments the callee removes when it returns (`ret N`).
    pub callee_pops: u16,
    /// Stack argument words the call passes, when the evidence fixes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_words: Option<u8>,
    pub basis: I386Basis,
    /// The stack argument words that the code of a direct callee is seen to
    /// read, as a mask (bit 0 is the first): one that is missing is not
    /// known to be read. `None` for every other call, and in a graph made
    /// before 0.2.5, which does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reads: Option<u32>,
    /// The code of a direct callee is seen to read EDX at entry and not ECX
    /// (from 0.2.5): ECX has its place in front of an argument, and what the
    /// caller has in it need not be meant for the call.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edx_alone: bool,
    /// Extra non-standard registers read at entry by a direct callee whose
    /// stack pop is proven (e.g. MSVC CRT `__aullshr` reading `eax`, or LTCG
    /// custom-register helpers reading `eax`/`ebx`/`ebp`/`esi`/`edi`).
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub extra_regs: u8,
    /// Caller-saved registers (`bit 0 = ecx`, `bits 1..=7 = xmm1..=xmm7`)
    /// proven untouched across every execution path of a direct callee (e.g.
    /// MSVC `/GL` `/LTCG` interprocedural register allocation).
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub kept_regs: u8,
}

impl I386Call {
    pub(crate) fn extra_register_names(self) -> impl Iterator<Item = &'static str> {
        extra_register_names(self.extra_regs)
    }

    /// Whether `root` is a caller-saved register proven preserved by this
    /// callee's own machine instructions (`kept_regs`).
    pub(crate) fn keeps_register(self, root: &str) -> bool {
        if self.kept_regs == 0 {
            return false;
        }
        let bit = match root {
            "ecx" => 1 << 0,
            "xmm1" => 1 << 1,
            "xmm2" => 1 << 2,
            "xmm3" => 1 << 3,
            "xmm4" => 1 << 4,
            "xmm5" => 1 << 5,
            "xmm6" => 1 << 6,
            "xmm7" => 1 << 7,
            _ => return false,
        };
        (self.kept_regs & bit) != 0
    }
}

// ---------------------------------------------------------------------------
// Evidence about a callee
// ---------------------------------------------------------------------------

/// What a callee's code shows about its interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalleeStack {
    /// The `N` of every return, when all agree and each finds the stack
    /// pointer at the return address; otherwise why not.
    pub pops: Result<u16, String>,
    /// A conditional cleanup when `pops` is still `depth-unknown`.
    /// Keep it separate so a nested walk cannot use it as a proven depth
    /// for stack reads, frame restoration or a tail transfer.
    pub inferred_pops: Option<u16>,
    /// v188 can use independently witnessed caller cleanup for a
    /// conditional plain return. Older graph pins lack this word.
    caller_cleanup_first: bool,
    /// A nested walk saw a nonreturning import (possibly via a thunk).
    /// Only used to veto inference in enclosing walks, never serialized.
    noreturn_import: bool,
    /// ECX or EDX read before the callee writes it.
    pub ecx: bool,
    pub edx: bool,
    /// A register outside the conventions' inputs read before it is
    /// written (EAX, EBX, ESI, EDI, EBP), other than to save it. The first
    /// such register, named in the call-site messages; [`Self::others`] has
    /// the whole set.
    pub other: Option<&'static str>,
    /// Every register outside the conventions' inputs read before it is
    /// written, by [`REGISTERS`] bit. The walk fills it; the warning text
    /// names only [`Self::other`], so [`Self::parse`] leaves it empty.
    pub others: u8,
    /// Bytes of stack arguments the callee reads above its return address.
    pub stack_read: u16,
    /// Which of the first 32 stack argument words its code is seen to read,
    /// as a mask (bit 0 is the first): one that is missing is not known to
    /// be read. `None` in a graph made before 0.2.5, which does not say.
    pub reads: Option<u32>,
    /// The address of an argument slot is used as a value: the callee may
    /// read any number of arguments (a variadic callee, a `va_list`).
    pub escapes: bool,
    /// The depth at the returns is only known from the registers the callee
    /// gives back ([`restores`]). What it reads through the stack pointer
    /// behind a call nothing is known of has no known place, and `escapes`
    /// says so.
    pub restored: bool,
    /// The callee is the MSVC stack probe.
    pub probe: bool,
    /// The code of a callee that is one block without branches or calls
    /// ending in its return (observed bytes): a call to it can be composed
    /// exactly (`inline::compose`) when no convention describes it.
    pub straight: Option<Vec<u8>>,
    /// The address is the load configuration's guard check slot (the
    /// entry is a slot, not a callee).
    pub guard: bool,
    /// What the callee leaves for its caller beside EAX, by its code
    /// (`x86_32_results`). Only the 0.2.5 outputs read it.
    pub leaves: Option<Leaves>,
    /// The XMM registers in which its code takes a value (`x86_32_results`),
    /// bit 0 for XMM0. Only the 0.2.5 outputs read it.
    pub taken: u8,
    /// Number of x87 stack inputs the callee reads/pops at entry:
    /// `0` = none, `1` = `st(0)` (`_ftol2`, `__CIsin`, `__CIcos`, etc.),
    /// `2` = `st(0)` and `st(1)` (`__CIfmod`, `__CIpow`, `__CIatan2`).
    pub consumes_st0: u8,
    /// Caller-saved registers (`bit 0 = ecx`, `bits 1..=7 = xmm1..=xmm7`)
    /// proven untouched across every path of this callee.
    pub kept_regs: u8,
}

impl Default for CalleeStack {
    fn default() -> Self {
        Self {
            pops: Err("not analyzed".to_owned()),
            inferred_pops: None,
            caller_cleanup_first: false,
            noreturn_import: false,
            ecx: false,
            edx: false,
            other: None,
            others: 0,
            stack_read: 0,
            reads: None,
            escapes: false,
            restored: false,
            probe: false,
            straight: None,
            guard: false,
            leaves: None,
            taken: 0,
            consumes_st0: 0,
            kept_regs: 0,
        }
    }
}

#[path = "x86_32_inline.rs"]
mod inline;
#[path = "x86_32_restores.rs"]
mod restores;
#[path = "x86_32_words.rs"]
mod words;

use restores::{Pointers, Restores, Saves};
use words::{FrameWords, Takes};

/// Distinct callees summarized per function.
const MAX_SUMMARIZED_CALLEES: usize = 128;
/// Levels of nested direct callees a summary follows.
const NESTED_DEPTH: u32 = 2;
/// Bounds of one callee's traversal.
const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};
/// Summaries kept per image (large enough for whole-image SCC precomputation).
const MAX_CACHED: usize = 1 << 18;
/// Most stack argument words a call is shown with.
const MAX_STACK_WORDS: u16 = 64;

/// The callee summaries one thread keeps for the image it is analysing.
///
/// `image` is that image's [`Image::pe32_evidence_id`], which no other
/// binary has: a thread that goes on to another binary starts over, also
/// when the two have the same layout and entry bytes.
#[derive(Default)]
struct SummaryCache {
    image: u64,
    summaries: HashMap<SummaryKey, CalleeStack>,
    noreturn_slots: HashMap<u64, bool>,
}

/// The entry of a callee, how deep its own callees are read, the analyzer, and
/// whether that follows jump tables.
type SummaryKey = (u64, u32, AnalysisProfile, bool);

thread_local! {
    static CACHE: RefCell<SummaryCache> = RefCell::new(SummaryCache::default());
}

/// Precompute 32-bit x86 `CalleeStack` summaries bottom-up across the
/// whole-image call-graph SCCs and populate `image.pe32_summaries()`.
/// Eliminates the `NESTED_DEPTH = 2` horizon on deep call chains and converges
/// mutually recursive SCCs before parallel decompilation starts.
/// Public wrapper that precomputes whole-image 32-bit x86 `CalleeStack`
/// summaries bottom-up across call-graph SCCs under the current profile.
pub fn precompute_i386_scc_summaries(image: &Image, graphs: &[(u64, FunctionGraph)]) -> usize {
    precompute_scc_summaries(image, graphs, AnalysisProfile::I386Outputs025)
}

pub(crate) fn precompute_scc_summaries(
    image: &Image,
    graphs: &[(u64, FunctionGraph)],
    profile: AnalysisProfile,
) -> usize {
    if graphs.is_empty() {
        return 0;
    }
    let tables = i386_table_scope::active();
    let shared = image.pe32_summaries();
    let call_graph = crate::decompile::interproc::CallGraph::from_graphs(graphs);
    let graph_by_addr: HashMap<u64, &FunctionGraph> = graphs.iter().map(|(a, g)| (*a, g)).collect();
    let imports = pe32_imports(image);
    let outputs_025 = profile == AnalysisProfile::I386Outputs025;
    let is_slot = |slot: u64| imports.is_some_and(|index| index.contains_key(&slot));
    let import_of = |slot: u64| {
        let import = imports?.get(&slot)?;
        import_evidence(&import).ok()
    };
    let noreturn_slot = |slot: u64| {
        imports
            .and_then(|index| index.get(&slot))
            .is_some_and(|import| noreturn_import(&import))
    };

    // Seed stack probes and `__security_check_cookie` stubs directly so callers
    // inside SCCs see them immediately.
    let mut seeds: HashMap<u64, CalleeStack> = HashMap::new();
    for (addr, _) in graphs {
        if image
            .read_code(*addr, PROBE.len())
            .is_ok_and(|bytes| is_stack_probe(&bytes))
        {
            seeds.insert(
                *addr,
                CalleeStack {
                    probe: true,
                    pops: Ok(0),
                    ..CalleeStack::default()
                },
            );
        } else if image.read_code(*addr, 16).is_ok_and(|bytes| {
            cookie_check(*addr, &bytes, outputs_025).is_some_and(|compared| {
                !outputs_025
                    || image
                        .pe32_security_cookie()
                        .is_none_or(|cookie| cookie == compared)
            })
        }) {
            seeds.insert(
                *addr,
                CalleeStack {
                    guard: true,
                    pops: Ok(0),
                    ecx: true,
                    ..CalleeStack::default()
                },
            );
        }
    }

    let solved = call_graph.solve_bottom_up(seeds, 4, |addr, cur| {
        let graph = graph_by_addr.get(&addr)?;
        let mut nested_of = |target: u64| -> CalleeStack {
            if let Some(known) = cur.get(&target) {
                return known.clone();
            }
            if let Some((known, _)) = shared.get(target, NESTED_DEPTH, profile, tables) {
                return known;
            }
            CalleeStack {
                pops: Err("unknown".to_owned()),
                ..CalleeStack::default()
            }
        };
        let mut summary = if profile == AnalysisProfile::I386Abi {
            let rule = ReadRule::for_graphs(profile);
            summarize_graph(rule, graph, &is_slot, &import_of, &mut nested_of)
        } else {
            summarize_with_returns(
                profile,
                graph,
                &is_slot,
                &import_of,
                &mut nested_of,
                &noreturn_slot,
            )
        };
        if summary.pops.is_err() || summary.other.is_some() {
            summary.straight = straight_code(graph);
        }
        if outputs_025 {
            let (results, taken) = Results::of_callee_with_st0(graph, &mut |_, instruction| {
                if let Some(slot) = absolute_slot(instruction) {
                    let leaves = imports
                        .and_then(|map| map.get(&slot))
                        .and_then(|import| x86_32_results::left_by_import(&import));
                    return (leaves, 0);
                }
                let direct = instruction.op0_kind() == OpKind::NearBranch32
                    && instruction.near_branch_target() != instruction.next_ip();
                if direct {
                    let nested = nested_of(instruction.near_branch_target());
                    (nested.leaves, nested.consumes_st0)
                } else {
                    (None, 0)
                }
            });
            summary.leaves = results.leaves;
            summary.taken = taken;
            summary.consumes_st0 = callee_consumes_st0(graph);
            if summary.pops.is_ok() && !summary.probe && !summary.guard {
                summary.kept_regs = callee_kept_regs(graph, &mut nested_of);
            }
        }
        Some(summary)
    });
    let mut stored = 0usize;
    for (addr, summary) in solved {
        shared.keep((addr, profile, tables), &summary, 0);
        stored += 1;
    }
    stored
}

/// The callee summaries of one image, for all its threads.
#[derive(Default)]
pub(crate) struct Summaries {
    /// Those that took in every callee below: as good at any depth from that
    /// many levels on.
    whole: std::sync::Mutex<HashMap<WholeKey, (CalleeStack, u32)>>,
    /// Those that stopped at their depth, each for that depth alone.
    cut: std::sync::RwLock<HashMap<SummaryKey, CalleeStack>>,
}

/// A [`SummaryKey`] without the depth.
type WholeKey = (u64, AnalysisProfile, bool);

/// What a summary holds for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// Any depth from this many levels of callees below the function on: these
    /// were all it has.
    Whole(u32),
    /// The depth it was read to, where the reading stopped.
    Cut,
    /// This thread alone: a failed read or a cancellation cut it, or one of a
    /// callee, short.
    Alone,
}

impl Reach {
    /// What the summary of a caller holds for that has taken in one of a direct
    /// callee.
    fn with_callee(self, below: Self) -> Self {
        match (self, below) {
            (Self::Alone, _) | (_, Self::Alone) => Self::Alone,
            (Self::Cut, _) | (_, Self::Cut) => Self::Cut,
            (Self::Whole(own), Self::Whole(below)) => Self::Whole(own.max(below + 1)),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How many bodies this thread has summarized.
    static SUMMARIZED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Summaries {
    fn held(&self) -> std::sync::MutexGuard<'_, HashMap<WholeKey, (CalleeStack, u32)>> {
        self.whole.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn get(
        &self,
        target: u64,
        depth: u32,
        profile: AnalysisProfile,
        tables: bool,
    ) -> Option<(CalleeStack, u32)> {
        let held = self.held();
        let known = held.get(&(target, profile, tables))?;
        (known.1 <= depth).then(|| known.clone())
    }

    fn keep(&self, key: WholeKey, summary: &CalleeStack, levels: u32) {
        let mut held = self.held();
        crate::decompile::id_hash::keep(&mut held, MAX_CACHED, key, (summary.clone(), levels));
    }

    fn get_cut(&self, key: &SummaryKey) -> Option<CalleeStack> {
        let held = self.cut.read().unwrap_or_else(|error| error.into_inner());
        held.get(key).cloned()
    }

    fn keep_cut(&self, key: SummaryKey, summary: &CalleeStack) {
        let mut held = self.cut.write().unwrap_or_else(|error| error.into_inner());
        crate::decompile::id_hash::keep(&mut held, MAX_CACHED, key, summary.clone());
    }
}

use crate::pe_metadata::PeImportIndex;

/// The import slots of a PE32 image, read once per image
/// ([`Image::pe32_import_index`]).
pub(crate) fn pe32_imports(image: &Image) -> Option<&PeImportIndex> {
    image.pe32_import_index().map(|index| &**index)
}

impl CalleeStack {
    pub(crate) fn words(&self) -> Vec<String> {
        let mut words = Vec::new();
        if self.probe {
            words.push("probe".to_owned());
            return words;
        }
        if self.guard {
            words.push("guard".to_owned());
            return words;
        }
        match &self.pops {
            Ok(pops) => words.push(format!("ret={pops}")),
            Err(reason) => words.push(format!("unknown={reason}")),
        }
        if let Some(bytes) = self.inferred_pops {
            words.push(format!("unproven={bytes}"));
            if self.caller_cleanup_first {
                words.push("caller-cleanup-first".to_owned());
            }
        }
        if self.ecx {
            words.push("ecx".to_owned());
        }
        if self.edx {
            words.push("edx".to_owned());
        }
        if let Some(other) = self.other {
            words.push(format!("in={other}"));
            let mut emitted = register_bit(other);
            for &(bit, name) in &[
                (1u8 << 0, "eax"),
                (1u8 << 3, "ebx"),
                (1u8 << 5, "ebp"),
                (1u8 << 6, "esi"),
                (1u8 << 7, "edi"),
            ] {
                if self.others & bit != 0 && emitted & bit == 0 {
                    words.push(format!("in={name}"));
                    emitted |= bit;
                }
            }
        }
        if self.stack_read > 0 {
            words.push(format!("args={}", self.stack_read));
        }
        if let Some(reads) = self.reads {
            words.push(format!("reads={reads:#x}"));
        }
        if self.escapes {
            words.push("escapes".to_owned());
        }
        if self.restored {
            words.push("restored".to_owned());
        }
        if let Some(code) = &self.straight {
            words.push(format!(
                "code={}",
                code.iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            ));
        }
        if let Some(leaves) = self.leaves {
            words.push(format!("leaves={}", leaves.word()));
        }
        if self.taken != 0 {
            words.push(format!("xmm={:#x}", self.taken));
        }
        match self.consumes_st0 {
            1 => words.push("st0-in".to_owned()),
            2 => words.push("st0-in2".to_owned()),
            _ => {}
        }
        if self.kept_regs != 0 {
            words.push(format!("keeps={:#x}", self.kept_regs));
        }
        words
    }

    fn parse(words: &[String]) -> Option<Self> {
        let mut summary = Self::default();
        for word in words {
            match word.as_str() {
                "probe" => summary.probe = true,
                "guard" => summary.guard = true,
                "ecx" => summary.ecx = true,
                "edx" => summary.edx = true,
                "escapes" => summary.escapes = true,
                "st0-in" => summary.consumes_st0 = 1,
                "st0-in2" => summary.consumes_st0 = 2,
                "restored" => summary.restored = true,
                "caller-cleanup-first" => summary.caller_cleanup_first = true,
                word => {
                    if let Some(pops) = word.strip_prefix("ret=") {
                        summary.pops = Ok(pops.parse().ok()?);
                    } else if let Some(reason) = word.strip_prefix("unknown=") {
                        summary.pops = Err(reason.to_owned());
                    } else if let Some(bytes) = word.strip_prefix("unproven=") {
                        let bytes = bytes.parse::<u16>().ok()?;
                        if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 {
                            return None;
                        }
                        summary.inferred_pops = Some(bytes);
                    } else if let Some(register) = word.strip_prefix("in=") {
                        let name = register_name(register)?;
                        if let Some(first) = summary.other {
                            summary.others |= register_bit(first) | register_bit(name);
                        } else {
                            summary.other = Some(name);
                        }
                    } else if let Some(bytes) = word.strip_prefix("args=") {
                        summary.stack_read = bytes.parse().ok()?;
                    } else if let Some(mask) = word.strip_prefix("reads=0x") {
                        summary.reads = Some(u32::from_str_radix(mask, 16).ok()?);
                    } else if let Some(hex) = word.strip_prefix("code=") {
                        let code = crate::ir::decode_hex(hex)?;
                        if code.is_empty() || code.len() > inline::MAX_HELPER_BYTES {
                            return None;
                        }
                        summary.straight = Some(code);
                    } else if let Some(leaves) = word.strip_prefix("leaves=") {
                        summary.leaves = Some(Leaves::from_word(leaves)?);
                    } else if let Some(taken) = word.strip_prefix("xmm=0x") {
                        summary.taken = u8::from_str_radix(taken, 16).ok()?;
                    } else if let Some(keeps) = word.strip_prefix("keeps=0x") {
                        summary.kept_regs = u8::from_str_radix(keeps, 16).ok()?;
                    } else {
                        return None;
                    }
                }
            }
        }
        if summary.caller_cleanup_first && summary.inferred_pops != Some(0) {
            return None;
        }
        if summary.inferred_pops.is_some()
            && !matches!(
                &summary.pops,
                Err(reason) if reason == "depth-unknown" || reason == "tail"
            )
        {
            return None;
        }
        Some(summary)
    }
}

fn register_name(name: &str) -> Option<&'static str> {
    REGISTERS
        .iter()
        .map(|(_, name)| *name)
        .find(|known| *known == name)
}

fn register_bit(name: &str) -> u8 {
    REGISTERS
        .iter()
        .enumerate()
        .find_map(|(idx, (_, known))| (*known == name).then_some(1u8 << idx))
        .unwrap_or(0)
}

/// The general registers, in the order of [`State::entry`]'s bits.
const REGISTERS: [(Register, &str); 8] = [
    (Register::EAX, "eax"),
    (Register::ECX, "ecx"),
    (Register::EDX, "edx"),
    (Register::EBX, "ebx"),
    (Register::ESP, "esp"),
    (Register::EBP, "ebp"),
    (Register::ESI, "esi"),
    (Register::EDI, "edi"),
];
const ECX: usize = 1;
const EDX: usize = 2;
const ESP: usize = 4;
const EBP: usize = 5;
/// EAX, ECX and EDX: what a call under every convention may change.
const VOLATILE: u8 = 0b111;

fn is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    )
}

/// The bytes of a register root an 8-, 16- or 32-bit access covers: bit 0
/// is the low byte, bit 1 the high byte (AH, CH, DH, BH).
fn byte_mask(register: Register) -> u8 {
    if is_high_byte(register) {
        return 0b0010;
    }
    match register.size() {
        1 => 0b0001,
        2 => 0b0011,
        _ => 0b1111,
    }
}

fn index_of(register: Register) -> Option<usize> {
    if register == Register::None || !register.is_gpr() {
        return None;
    }
    let full = register.full_register32();
    REGISTERS.iter().position(|(known, _)| *known == full)
}

// ---------------------------------------------------------------------------
// Graph annotation (analysis)
// ---------------------------------------------------------------------------

/// Attribute the import slots of a PE i386 graph's calls and jumps, and
/// record what the code of each direct callee shows about its interface.
/// The warnings are evidence, not gaps: they mark nothing partial.
pub(crate) fn annotate(image: &Image, graph: &mut FunctionGraph, profile: AnalysisProfile) {
    if graph.format != "pe" || graph.architecture != "i386" {
        return;
    }
    if let Some(imports) = pe32_imports(image) {
        attribute_import_slots(graph, imports);
    }
    let guard = image.pe32_guard_check_slot();
    let mut targets = BTreeSet::new();
    // Where jumps leave the function for another one, whose result is this
    // one's too.
    let mut continued = BTreeSet::new();
    let outputs_025 = profile == AnalysisProfile::I386Outputs025;
    let mut guarded = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let Some(instruction) = decode(record) else {
            continue;
        };
        if record.flow == "call" && instruction.op0_kind() == OpKind::NearBranch32 {
            let target = instruction.near_branch_target();
            if target != instruction.next_ip() && image.is_executable_address(target) {
                targets.insert(target);
            }
        }
        if outputs_025 && record.flow == "branch" && instruction.op0_kind() == OpKind::NearBranch32
        {
            let target = instruction.near_branch_target();
            if !graph.blocks.iter().any(|block| block.start == target)
                && image.is_executable_address(target)
            {
                continued.insert(target);
            }
        }
        if record.flow == "indirect_call" && guard.is_some() && absolute_slot(&instruction) == guard
        {
            guarded = true;
        }
    }
    if targets.is_empty() && !guarded && continued.is_empty() {
        return;
    }
    let caller_needed = if outputs_025 {
        caller_post_call_reads(graph)
    } else {
        0
    };
    let mut summaries: BTreeMap<u64, Vec<String>> = targets
        .into_iter()
        .take(MAX_SUMMARIZED_CALLEES)
        .map(|target| {
            let mut summary = summarize(image, target, NESTED_DEPTH, profile);
            summary.kept_regs &= caller_needed;
            (target, summary.words())
        })
        .collect();
    for target in continued.into_iter().take(MAX_SUMMARIZED_CALLEES) {
        let mut summary = summarize(image, target, NESTED_DEPTH, profile);
        summary.kept_regs &= caller_needed;
        if summary.leaves.is_some() || summary.taken != 0 {
            summaries.entry(target).or_insert_with(|| summary.words());
        }
    }
    if let Some(slot) = guard.filter(|_| guarded) {
        summaries.insert(
            slot,
            CalleeStack {
                guard: true,
                ..CalleeStack::default()
            }
            .words(),
        );
    }
    for warning in crate::callee_effects::warnings(CALLEE_STACK_WARNING_PREFIX, &summaries) {
        if !graph.warnings.contains(&warning) {
            graph.warnings.push(warning);
        }
    }
}

/// The callee summaries a graph's warnings record.
pub(crate) fn callee_summaries(graph: &FunctionGraph) -> HashMap<u64, CalleeStack> {
    graph
        .warnings
        .iter()
        .flat_map(|warning| {
            crate::callee_effects::parse_warning(CALLEE_STACK_WARNING_PREFIX, warning)
        })
        .filter_map(|(target, words)| Some((target, CalleeStack::parse(&words)?)))
        .collect()
}

/// Attach the import a call or jump goes through: `call [slot]`, `jmp
/// [slot]`, or `call reg` / `jmp reg` where every path loads the register
/// from the slot (`mov reg, [slot]`) and nothing writes it since.
fn attribute_import_slots(graph: &mut FunctionGraph, imports: &crate::pe_metadata::PeImportIndex) {
    let is_slot = |address: u64| imports.contains_key(&address) || imports.unread(address);
    let mut unread = Vec::new();
    // The register facts at each instruction, from the stack walk.
    let mut loaded: HashMap<u64, (u64, u64)> = HashMap::new();
    let _ = walk(
        ReadRule::Before025,
        graph,
        &mut |_, _, _| CallStep::Unknown,
        &mut |record, instruction, state| {
            if !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
                || instruction.op0_kind() != OpKind::Register
            {
                return;
            }
            if let Some(index) = index_of(instruction.op0_register())
                && let Some((slot, load)) = state.slots[index]
                && is_slot(slot)
            {
                loaded.insert(record.address, (slot, load));
            } else {
                loaded.remove(&record.address);
            }
        },
        &is_slot,
        None,
    );
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        if record.pe_import.is_some()
            || !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
        {
            continue;
        }
        let Some(instruction) = decode(record) else {
            continue;
        };
        let use_site = match absolute_slot(&instruction) {
            Some(slot) => Some(PeImportUse {
                slot_address: slot,
                load_address: record.address,
                setup_address: None,
            }),
            None => loaded
                .get(&record.address)
                .map(|&(slot, load)| PeImportUse {
                    slot_address: slot,
                    load_address: load,
                    setup_address: None,
                }),
        };
        let Some(use_site) = use_site else {
            continue;
        };
        if let Some(target) = imports.get(&use_site.slot_address) {
            record.pe_import = Some(Box::new(PeImportTransfer { use_site, target }));
        } else if imports.unread(use_site.slot_address) {
            unread.push((record.address, use_site.slot_address));
        }
    }
    if let Some(warning) = imports.unread_warning(&unread) {
        graph.warnings.push(warning);
    }
}

/// The import slot a PE i386 transfer's annotation names, when the graph's
/// bytes show it as [`attribute_import_slots`] found it: `call` / `jmp
/// dword ptr [slot]` at the transfer itself, or `call reg` / `jmp reg`
/// with `mov reg, [slot]` at the annotation's load address. A stored
/// annotation that the bytes do not show gives `None`.
pub(crate) fn witnessed_import_slot(
    blocks: &[crate::analysis::Block],
    record: &InstructionRecord,
) -> Option<u64> {
    let annotation = record.pe_import.as_ref()?;
    let slot = annotation.use_site.slot_address;
    if annotation.target.slot_address != slot || annotation.use_site.setup_address.is_some() {
        return None;
    }
    let transfer = decode(record)?;
    if !matches!(transfer.code(), Code::Call_rm32 | Code::Jmp_rm32) {
        return None;
    }
    match transfer.op0_kind() {
        OpKind::Memory => (absolute_slot(&transfer) == Some(slot)
            && annotation.use_site.load_address == record.address)
            .then_some(slot),
        OpKind::Register => {
            let load = blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find(|load| load.address == annotation.use_site.load_address)?;
            let mov = decode(load)?;
            (mov.mnemonic() == Mnemonic::Mov
                && mov.op0_kind() == OpKind::Register
                && mov.op0_register() == transfer.op0_register()
                && mov.op1_kind() == OpKind::Memory
                && absolute_operand(&mov) == Some(slot))
            .then_some(slot)
        }
        _ => None,
    }
}

/// The slot of `call dword ptr [slot]` / `jmp dword ptr [slot]` (an
/// absolute address with no segment override).
pub(crate) fn absolute_slot(instruction: &Instruction) -> Option<u64> {
    if !matches!(instruction.code(), Code::Call_rm32 | Code::Jmp_rm32)
        || instruction.op0_kind() != OpKind::Memory
    {
        return None;
    }
    absolute_operand(instruction)
}

pub(crate) fn absolute_operand(instruction: &Instruction) -> Option<u64> {
    (instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && instruction.memory_size().size() == 4
        && matches!(instruction.segment_prefix(), Register::None | Register::DS)
        && instruction.memory_displ_size() == 4)
        .then(|| u64::from(instruction.memory_displacement32()))
}

pub(crate) fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let mut bytes = [0; 15];
    let length = crate::ir::decode_hex_into(&record.bytes, &mut bytes)?;
    if length == 0 || length != record.size as usize {
        return None;
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid() && instruction.len() == length).then_some(instruction)
}

/// The summary of the callee at `target`, `depth` levels into its own
/// direct callees.
fn summarize(image: &Image, target: u64, depth: u32, profile: AnalysisProfile) -> CalleeStack {
    summarize_levels(image, target, depth, profile).0
}

/// [`summarize`], with what the summary holds for.
fn summarize_levels(
    image: &Image,
    target: u64,
    depth: u32,
    profile: AnalysisProfile,
) -> (CalleeStack, Reach) {
    let key = image.pe32_evidence_id();
    // A thread can alternate between saved v128, v187 and v188 plans and a
    // new sweep, which alone follows the jump tables of a callee.
    let tables = i386_table_scope::active();
    let shared = image.pe32_summaries();
    if let Some((summary, levels)) = shared.get(target, depth, profile, tables) {
        return (summary, Reach::Whole(levels));
    }
    let cache_key = (target, depth, profile, tables);
    if let Some(summary) = shared.get_cut(&cache_key) {
        return (summary, Reach::Cut);
    }
    let cached = CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.image != key {
            cache.image = key;
            cache.summaries.clear();
            cache.noreturn_slots.clear();
        }
        cache.summaries.get(&cache_key).cloned()
    });
    if let Some(summary) = cached {
        return (summary, Reach::Alone);
    }
    // A summary in progress answers as unknown to a recursive call.
    CACHE.with(|cache| {
        cache.borrow_mut().summaries.insert(
            cache_key,
            CalleeStack {
                pops: Err("recursive".to_owned()),
                ..CalleeStack::default()
            },
        );
    });
    let (summary, mut reach) = summarize_uncached(image, target, depth, profile);
    // What a failed read or a cancellation cut short is this thread's alone.
    if image.capture_failure().is_some() || crate::decompile::cancel::requested() {
        reach = Reach::Alone;
    }
    match reach {
        Reach::Whole(levels) => shared.keep((target, profile, tables), &summary, levels),
        Reach::Cut => shared.keep_cut(cache_key, &summary),
        Reach::Alone => {}
    }
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if reach != Reach::Alone {
            cache.summaries.remove(&cache_key);
            return;
        }
        crate::decompile::id_hash::keep(
            &mut cache.summaries,
            MAX_CACHED,
            cache_key,
            summary.clone(),
        );
    });
    (summary, reach)
}

fn summarize_uncached(
    image: &Image,
    target: u64,
    depth: u32,
    profile: AnalysisProfile,
) -> (CalleeStack, Reach) {
    #[cfg(test)]
    SUMMARIZED.with(|count| count.set(count.get() + 1));
    let alone = |summary: CalleeStack| (summary, Reach::Whole(0));
    if image
        .read_code(target, PROBE.len())
        .is_ok_and(|bytes| is_stack_probe(&bytes))
    {
        return alone(CalleeStack {
            probe: true,
            pops: Ok(0),
            ..CalleeStack::default()
        });
    }
    // The outputs before 0.2.5 take any address for the cookie's.
    let outputs_025 = profile == AnalysisProfile::I386Outputs025;
    if image.read_code(target, 16).is_ok_and(|bytes| {
        match cookie_check(target, &bytes, outputs_025) {
            Some(compared) => {
                !outputs_025
                    || image
                        .pe32_security_cookie()
                        .is_none_or(|cookie| cookie == compared)
            }
            None => false,
        }
    }) {
        // `__security_check_cookie`: under the assumption that the cookie
        // is intact (as on x86-64), it returns at once with ECX read.
        return alone(CalleeStack {
            pops: Ok(0),
            ecx: true,
            leaves: outputs_025.then_some(Leaves::Kept),
            ..CalleeStack::default()
        });
    }
    let _ends = crate::pe_import_calls::pe32_ends::enter(outputs_025);
    let Ok(code) = crate::analysis::analyze_callee_code(
        image,
        target,
        SUMMARY_LIMITS,
        AnalysisProfile::PreXbeKernelImports,
    ) else {
        return alone(CalleeStack {
            pops: Err("unanalyzed".to_owned()),
            reads: ReadRule::for_graphs(profile).no_words_read(),
            ..CalleeStack::default()
        });
    };
    let graph = code.to_lift();
    let imports = pe32_imports(image);
    let is_slot = |address: u64| imports.is_some_and(|imports| imports.contains_key(&address));
    let guard = image.pe32_guard_check_slot();
    let import_of = |slot: u64| {
        if guard == Some(slot) {
            return Some(ImportEvidence::GUARD_CHECK);
        }
        import_evidence(&imports?.get(&slot)?).ok()
    };
    let mut nested: HashMap<u64, CalleeStack> = HashMap::new();
    let mut reach = Reach::Whole(0);
    let mut nested_of = |address: u64| -> CalleeStack {
        nested
            .entry(address)
            .or_insert_with(|| {
                if depth == 0 {
                    reach = reach.with_callee(Reach::Cut);
                    return CalleeStack {
                        pops: Err("depth".to_owned()),
                        ..CalleeStack::default()
                    };
                }
                let (summary, below) = summarize_levels(image, address, depth - 1, profile);
                reach = reach.with_callee(below);
                summary
            })
            .clone()
    };
    let mut summary = if profile == AnalysisProfile::I386Abi {
        let rule = ReadRule::for_graphs(profile);
        summarize_graph(rule, graph, &is_slot, &import_of, &mut nested_of)
    } else {
        summarize_with_returns(
            profile,
            graph,
            &is_slot,
            &import_of,
            &mut nested_of,
            &|slot| {
                let Some(imports) = imports.filter(|index| index.contains_key(&slot)) else {
                    return false;
                };
                // An import's no-return contract is shared by all callers and
                // profiles of this image. Avoid repeating prototype lookups.
                CACHE.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if cache.noreturn_slots.len() >= MAX_CACHED {
                        cache.noreturn_slots.clear();
                    }
                    *cache.noreturn_slots.entry(slot).or_insert_with(|| {
                        imports
                            .get(&slot)
                            .is_some_and(|import| noreturn_import(&import))
                    })
                })
            },
        )
    };
    if summary.pops.is_err() || summary.other.is_some() {
        summary.straight = straight_code(graph);
    }
    if outputs_025 {
        let (results, taken) = Results::of_callee_with_st0(graph, &mut |_, instruction| {
            if let Some(slot) = absolute_slot(instruction) {
                let leaves = imports
                    .and_then(|map| map.get(&slot))
                    .and_then(|import| x86_32_results::left_by_import(&import));
                return (leaves, 0);
            }
            let direct = instruction.op0_kind() == OpKind::NearBranch32
                && instruction.near_branch_target() != instruction.next_ip();
            if direct {
                let nested = nested_of(instruction.near_branch_target());
                (nested.leaves, nested.consumes_st0)
            } else {
                (None, 0)
            }
        });
        summary.leaves = results.leaves;
        summary.taken = taken;
        summary.consumes_st0 = callee_consumes_st0(graph);
        if summary.pops.is_ok() && !summary.probe && !summary.guard {
            summary.kept_regs = callee_kept_regs(graph, &mut nested_of);
        }
    }
    (summary, reach)
}

/// Bitmask of caller-saved registers (`bit 0 = ecx`, `bits 1..=7 = xmm1..=xmm7`)
/// that `graph` reads without a prior local write in some block after a direct
/// call (or in any successor block reachable after a call). Masking callee
/// `kept_regs` with this avoids emitting `keeps=` noise on ordinary functions.
fn caller_post_call_reads(graph: &FunctionGraph) -> u8 {
    let mut needed: u8 = 0;
    let mut factory = InstructionInfoFactory::new();
    let mut any_call = false;
    for block in &graph.blocks {
        let mut saw_call = block.start != graph.entry && any_call;
        let mut written_since_call: u8 = 0;
        for record in &block.instructions {
            let Some(insn) = decode(record) else {
                continue;
            };
            if matches!(
                insn.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                any_call = true;
                saw_call = true;
                written_since_call = 0;
                continue;
            }
            if !saw_call {
                continue;
            }
            let info = factory.info(&insn);
            for used in info.used_registers() {
                let bit = match used.register().full_register32() {
                    Register::ECX => 1 << 0,
                    Register::XMM1 => 1 << 1,
                    Register::XMM2 => 1 << 2,
                    Register::XMM3 => 1 << 3,
                    Register::XMM4 => 1 << 4,
                    Register::XMM5 => 1 << 5,
                    Register::XMM6 => 1 << 6,
                    Register::XMM7 => 1 << 7,
                    _ => 0,
                };
                if bit == 0 {
                    continue;
                }
                if matches!(
                    used.access(),
                    OpAccess::Read
                        | OpAccess::CondRead
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && (written_since_call & bit) == 0
                {
                    needed |= bit;
                }
                if matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite) {
                    written_since_call |= bit;
                }
            }
        }
    }
    needed
}

/// Bitmask of caller-saved registers (`bit 0 = ecx`, `bits 1..=7 = xmm1..=xmm7`)
/// proven untouched on every execution path of `graph`.
fn callee_kept_regs(graph: &FunctionGraph, nested_of: &mut dyn FnMut(u64) -> CalleeStack) -> u8 {
    if graph.blocks.is_empty()
        || graph
            .warnings
            .iter()
            .any(|w| w.starts_with("unresolved indirect ") || w.starts_with("analysis limit"))
    {
        return 0;
    }
    let mut kept: u8 = 0xff;
    let mut factory = InstructionInfoFactory::new();
    for block in &graph.blocks {
        for record in &block.instructions {
            let Some(insn) = decode(record) else {
                return 0;
            };
            match insn.flow_control() {
                FlowControl::IndirectCall | FlowControl::IndirectBranch => return 0,
                FlowControl::Call => {
                    if insn.op0_kind() != OpKind::NearBranch32 {
                        return 0;
                    }
                    let target = insn.near_branch_target();
                    if target != insn.next_ip() {
                        let nested = nested_of(target);
                        if nested.probe {
                            // `__chkstk` preserves ecx and xmm1..xmm7.
                        } else {
                            kept &= nested.kept_regs;
                            if kept == 0 {
                                return 0;
                            }
                        }
                    }
                }
                FlowControl::UnconditionalBranch => {
                    // Direct tail jump outside this graph: intersect callee's kept mask.
                    if insn.op0_kind() == OpKind::NearBranch32 {
                        let target = insn.near_branch_target();
                        if !graph.blocks.iter().any(|b| b.start == target) {
                            kept &= nested_of(target).kept_regs;
                            if kept == 0 {
                                return 0;
                            }
                        }
                    }
                }
                _ => {
                    let info = factory.info(&insn);
                    for used in info.used_registers() {
                        if !matches!(
                            used.access(),
                            OpAccess::Write
                                | OpAccess::CondWrite
                                | OpAccess::ReadWrite
                                | OpAccess::ReadCondWrite
                        ) {
                            continue;
                        }
                        let bit = match used.register().full_register32() {
                            Register::ECX => 1 << 0,
                            Register::XMM1 => 1 << 1,
                            Register::XMM2 => 1 << 2,
                            Register::XMM3 => 1 << 3,
                            Register::XMM4 => 1 << 4,
                            Register::XMM5 => 1 << 5,
                            Register::XMM6 => 1 << 6,
                            Register::XMM7 => 1 << 7,
                            _ => 0,
                        };
                        kept &= !bit;
                        if kept == 0 {
                            return 0;
                        }
                    }
                }
            }
        }
    }
    kept
}

/// How many x87 stack inputs the callee reads/pops at entry without any
/// preceding push (`fld`/`fild`):
/// - `2`: 2-arg MSVC CRT intrinsic (`__CIfmod`, `__CIpow`, `__CIatan2`) whose
///   entry reads `st(1)` via `fxch` before any `fld`.
/// - `1`: 1-arg MSVC CRT helper (`_ftol`, `_ftol2`, `_ftol2_sse`, `__CIsin`,
///   `__CIcos`, `__CIsqrt`, etc.) whose entry reads/pops `st(0)` via
///   `fst`/`fstp`/`fistp`/`fisttp` or unary x87 op before any `fld`.
/// - `0`: ordinary callee.
fn callee_consumes_st0(graph: &FunctionGraph) -> u8 {
    let mut visited = 0usize;
    for block in graph.blocks.iter().take(6) {
        for record in &block.instructions {
            visited += 1;
            if visited > 96 {
                return 0;
            }
            let Some(insn) = decode(record) else {
                continue;
            };
            match insn.mnemonic() {
                Mnemonic::Fld
                | Mnemonic::Fild
                | Mnemonic::Fldz
                | Mnemonic::Fld1
                | Mnemonic::Fldpi
                | Mnemonic::Fldl2t
                | Mnemonic::Fldl2e
                | Mnemonic::Fldlg2
                | Mnemonic::Fldln2 => return 0,
                Mnemonic::Fxch => return 2,
                Mnemonic::Fst
                | Mnemonic::Fstp
                | Mnemonic::Fistp
                | Mnemonic::Fisttp
                | Mnemonic::Fabs
                | Mnemonic::Fchs
                | Mnemonic::Fsqrt
                | Mnemonic::Fsin
                | Mnemonic::Fcos
                | Mnemonic::Fsincos
                | Mnemonic::Fptan
                | Mnemonic::Ftst
                | Mnemonic::Fxam => return 1,
                _ => {}
            }
        }
    }
    0
}

/// The bytes of a graph that is one block, entered at its start, with no
/// branch or call before the return that ends it.
fn straight_code(graph: &FunctionGraph) -> Option<Vec<u8>> {
    let [block] = graph.blocks.as_slice() else {
        return None;
    };
    if block.start != graph.entry
        || !block.successors.is_empty()
        || block.instructions.len() > inline::MAX_HELPER_INSTRUCTIONS
        || block.instructions.last()?.flow != "return"
    {
        return None;
    }
    let mut code = Vec::new();
    let mut next = graph.entry;
    for record in &block.instructions {
        if record.address != next || !matches!(record.flow.as_str(), "next" | "return") {
            return None;
        }
        code.extend(crate::ir::decode_hex(&record.bytes)?);
        next = record.address + u64::from(record.size);
    }
    (code.len() <= inline::MAX_HELPER_BYTES).then_some(code)
}

fn call_slot(instruction: &Instruction, state: &State) -> Option<u64> {
    if instruction.op0_kind() == OpKind::Register {
        let index = index_of(instruction.op0_register())?;
        return state.slots[index].map(|(slot, _)| slot);
    }
    absolute_slot(instruction)
}

/// Which reads of a register say nothing of its value ([`reads_not_counted`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadRule {
    /// The rule of the plans made before 0.2.5: `or ecx, -1` and
    /// `lea ecx, [ecx]` read ECX, and a pushed register is not followed.
    Before025,
    /// They do not: the first sets a constant, the second is a filler. What
    /// a push stores counts where the word is read or a call takes it
    /// ([`words`]).
    Outputs025,
}

impl ReadRule {
    /// The rule of a function's own text, by whether its profile has the
    /// output changes of 0.2.5.
    pub(crate) fn for_outputs_025(outputs_025: bool) -> Self {
        match outputs_025 {
            true => Self::Outputs025,
            false => Self::Before025,
        }
    }

    /// The rule of the callee summaries in a graph made under `profile`.
    fn for_graphs(profile: AnalysisProfile) -> Self {
        Self::for_outputs_025(profile == AnalysisProfile::I386Outputs025)
    }

    /// [`CalleeStack::reads`] of a callee whose code is not seen to read a
    /// stack argument.
    fn no_words_read(self) -> Option<u32> {
        (self == Self::Outputs025).then_some(0)
    }
}

/// The summary of one traversed callee. `import_of` gives what is known of
/// an import slot's callee, `nested_of` the summary of a direct callee.
pub(crate) fn summarize_graph(
    rule: ReadRule,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> CalleeStack {
    let mut summarize = |restores: Option<&Restores>| {
        let modeled = HashMap::new();
        summarize_calls(
            rule, graph, is_slot, import_of, nested_of, &modeled, restores,
        )
    };
    let summary = summarize(None);
    if rule == ReadRule::Outputs025
        && matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
        && let Some(restores) = Restores::of(graph)
    {
        let restored = summarize(Some(&restores));
        if restored.pops.is_ok() {
            return CalleeStack {
                restored: true,
                ..restored
            };
        }
    }
    summary
}

/// [`summarize_graph`], with what the calls in `modeled` take, by address, and
/// the stack pointer at the pops of `restores`.
fn summarize_calls(
    rule: ReadRule,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    modeled: &HashMap<u64, Takes>,
    restores: Option<&Restores>,
) -> CalleeStack {
    let mut summary = CalleeStack {
        reads: rule.no_words_read(),
        ..CalleeStack::default()
    };
    // The entry values of ECX and EDX a body hands on to its callees.
    let mut handed_on = 0;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        rule,
        graph,
        &mut |record, instruction, state| {
            let takes = if let Some(takes) = modeled.get(&record.address) {
                *takes
            } else if let Some(import) = call_slot(instruction, state).and_then(import_of) {
                Takes::import(rule, &import)
            } else if instruction.op0_kind() != OpKind::NearBranch32 {
                Takes::UNKNOWN
            } else if instruction.near_branch_target() == instruction.next_ip() {
                Takes::NEXT_ADDRESS
            } else {
                Takes::callee(rule, &nested_of(instruction.near_branch_target()))
            };
            handed_on |= takes.entry_values(rule, state);
            takes.step
        },
        &mut |record, instruction, state| {
            // Every path counts, one that never returns too: what an abort
            // reads is an input of the call.
            observe_body(rule, &mut summary, &mut factory, record, instruction, state);
            summary.escapes |= restores.is_some()
                && state.esp.is_none()
                && restores::uses_stack_pointer(instruction);
        },
        is_slot,
        restores,
    );
    summary.ecx |= handed_on & (1 << ECX) != 0;
    summary.edx |= handed_on & (1 << EDX) != 0;
    let mut pops: Option<u16> = None;
    let mut problem: Option<&str> = None;
    if report.conflict {
        problem = Some("join");
    }
    for exit in &report.exits {
        let found = match exit.kind {
            ExitKind::Return(bytes) => Some(bytes),
            ExitKind::TailImport(slot) => {
                // The import reads arguments this body does not: how many
                // is not known here.
                summary.escapes = true;
                let import = import_of(slot);
                if let (Some(reads), Some(import)) = (&mut summary.reads, &import) {
                    *reads |= exit.arguments_left(import.reads);
                    let taken = exit.entry_values(import.registers);
                    summary.ecx |= taken & (1 << ECX) != 0;
                    summary.edx |= taken & (1 << EDX) != 0;
                }
                import.map(|import| import.pops)
            }
            ExitKind::TailDirect(address) => {
                // What the function jumped to reads is read by this one.
                let tail = nested_of(address);
                summary.stack_read = summary.stack_read.max(tail.stack_read);
                summary.escapes |= tail.escapes || tail.pops.is_err();
                if let Some(reads) = &mut summary.reads {
                    // What it reads and this function has set is no input.
                    *reads |= exit.arguments_left(tail.reads.unwrap_or(0));
                    let registers = u8::from(tail.ecx) << ECX | u8::from(tail.edx) << EDX;
                    let taken = exit.entry_values(registers | tail.others);
                    summary.ecx |= taken & (1 << ECX) != 0;
                    summary.edx |= taken & (1 << EDX) != 0;
                    let others = taken & !(1 << ECX | 1 << EDX);
                    summary.others |= others;
                    if summary.other.is_none() && others != 0 {
                        summary.other = Some(REGISTERS[others.trailing_zeros() as usize].1);
                    }
                } else {
                    summary.ecx |= tail.ecx;
                    summary.edx |= tail.edx;
                    if summary.other.is_none() {
                        summary.other = tail.other;
                    }
                    summary.others |= tail.others;
                }
                if matches!(&tail.pops, Err(reason) if reason == "no-return") {
                    continue;
                }
                tail.pops.ok()
            }
            ExitKind::Unresolved => None,
        };
        let Some(found) = found else {
            problem.get_or_insert("tail");
            continue;
        };
        match exit.esp {
            Some(0) => {}
            Some(_) => {
                problem.get_or_insert("unbalanced");
            }
            None => {
                problem.get_or_insert("depth-unknown");
            }
        }
        match pops {
            Some(known) if known != found => {
                problem.get_or_insert("mixed-returns");
            }
            _ => pops = Some(found),
        }
    }
    // C++ thin virtual-dispatch wrappers (`if (p) return p->vfunc(...); return 0;`):
    // every observed `ret N` agrees on `N` at `esp == 0`, and the only other
    // exit(s) are indirect tail jumps at `esp == 0` (which must share the same
    // calling convention and `ret N` to return cleanly to the caller).
    if rule == ReadRule::Outputs025
        && problem == Some("tail")
        && let Some(bytes) = pops
        && bytes % 4 == 0
        && bytes <= MAX_STACK_WORDS * 4
        && !report.conflict
        && report.exits.iter().all(|exit| {
            exit.esp == Some(0) && matches!(exit.kind, ExitKind::Return(_) | ExitKind::Unresolved)
        })
    {
        problem = None;
    }
    summary.pops = match (problem, pops) {
        (Some(problem), _) => Err(problem.to_owned()),
        (None, Some(pops)) => Ok(pops),
        (None, None) => Err("no-return".to_owned()),
    };
    summary
}

/// Keep the first walk's evidence intact. In particular, replacing a
/// nonreturning import's conventional pop with an unknown value could
/// hide a conflicting join. Veto the retry instead, also through thunks.
fn summarize_with_returns(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    noreturn_slot: &dyn Fn(u64) -> bool,
) -> CalleeStack {
    let blocked = std::cell::Cell::new(false);
    let mut summary = summarize_graph(
        ReadRule::for_graphs(profile),
        graph,
        is_slot,
        &|slot| {
            if noreturn_slot(slot) {
                blocked.set(true);
            }
            import_of(slot)
        },
        &mut |target| {
            let nested = nested_of(target);
            if nested.noreturn_import {
                blocked.set(true);
            }
            nested
        },
    );
    summary.noreturn_import = blocked.get();
    if !summary.noreturn_import && matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
    {
        let (inferred, proven_balanced) =
            infer_return_pops_with_proof(profile, graph, is_slot, import_of, nested_of);
        if profile == AnalysisProfile::I386Outputs025
            && let Some(bytes) = inferred
            && (proven_balanced || (bytes == 0 && summary.ecx))
        {
            summary.pops = Ok(bytes);
        } else {
            summary.inferred_pops = inferred;
            summary.caller_cleanup_first = profile.tells_i386_caller_cleanup()
                && summary.inferred_pops == Some(0)
                && !summary.ecx
                && !summary.edx;
        }
    }
    summary
}

/// Retry only a depth-unknown summary, without collecting argument reads
/// at guessed offsets. A normal near return from the original address slot
/// removes its immediate from the caller's arguments. Check that *one*
/// conventional interpretation balances every path: unresolved indirect
/// calls return with no cleanup, and nested conditional summaries remove their
/// stated bytes. Never invent a pop to rescue an unmatched push.
///
/// This is a consistency check. We cannot prove an indirect call returns,
/// preserves the return slot or even follows a standard convention.
#[cfg(test)]
fn infer_return_pops(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> Option<u16> {
    infer_return_pops_with_proof(profile, graph, is_slot, import_of, nested_of).0
}

fn infer_return_pops_with_proof(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> (Option<u16>, bool) {
    // The analyzer marks ordinary indirect calls partial. Any further
    // gap could hide a different exit or a nonreturning call.
    if (graph.status != crate::analysis::AnalysisStatus::Complete && graph.warnings.is_empty())
        || graph
            .warnings
            .iter()
            .any(|warning| !warning.starts_with("unresolved indirect call at "))
    {
        return (None, false);
    }
    let has_ebp_frame = graph
        .blocks
        .iter()
        .find(|b| b.start == graph.entry)
        .is_some_and(|entry| {
            let mut saw_push_ebp = false;
            for record in entry.instructions.iter().take(6) {
                let Some(insn) = decode(record) else {
                    break;
                };
                if insn.code() == Code::Push_r32 && insn.op0_register() == Register::EBP {
                    saw_push_ebp = true;
                } else if saw_push_ebp
                    && insn.mnemonic() == Mnemonic::Mov
                    && insn.op0_kind() == OpKind::Register
                    && insn.op0_register() == Register::EBP
                    && insn.op1_kind() == OpKind::Register
                    && insn.op1_register() == Register::ESP
                {
                    return true;
                }
            }
            false
        });
    let mut valid = true;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        ReadRule::for_graphs(profile),
        graph,
        &mut |_, instruction, state| {
            match instruction.code() {
                Code::Call_rm32 => {
                    if let Some(slot) = call_slot(instruction, state) {
                        if let Some(import) = import_of(slot) {
                            return CallStep::Pops(i64::from(import.pops));
                        }
                        if is_slot(slot) {
                            return CallStep::Unknown;
                        }
                    }
                    CallStep::Pops(0)
                }
                Code::Call_rel32_32 => {
                    let target = instruction.near_branch_target();
                    if target == instruction.next_ip() {
                        return CallStep::Pops(-4);
                    }
                    let nested = nested_of(target);
                    if nested.probe {
                        return CallStep::Unknown;
                    }
                    match (nested.pops, nested.inferred_pops) {
                        (Ok(bytes), _) | (_, Some(bytes)) => CallStep::Pops(i64::from(bytes)),
                        (Err(reason), _) if reason == "no-return" => CallStep::NoReturn,
                        // Only v187 assumed a zero pop at the nesting
                        // limit. This direct target was never checked for
                        // probes or noreturn thunks. Enclosing retries
                        // must not inherit a result based on that guess.
                        (Err(reason), _)
                            if reason == "depth" && profile == AnalysisProfile::I386Returns =>
                        {
                            CallStep::Pops(0)
                        }
                        _ => CallStep::Unknown,
                    }
                }
                _ => CallStep::Unknown,
            }
        },
        &mut |_, instruction, state| {
            // Leaving the tracked frame, even transiently, can move the
            // return address. Reject visible writes overlapping its slot.
            // The ordinary frame transfer models only 32-bit ENTER/LEAVE.
            if state.esp.is_none_or(|esp| esp > 0 || esp % 4 != 0)
                || matches!(instruction.code(), Code::Enterw_imm16_imm8 | Code::Leavew)
                // POPAD restores registers from memory, including a
                // possible frame pointer whose value the walk has lost.
                || (profile.tells_i386_caller_cleanup()
                    && matches!(instruction.code(), Code::Pushad | Code::Popad))
            {
                valid = false;
            }
            for memory in factory.info(instruction).used_memory() {
                if matches!(
                    memory.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(offset) =
                    frame_offset(state, memory.base(), memory.index(), memory.displacement())
                    && offset < 4
                    && offset + memory.memory_size().size() as i64 > 0
                {
                    valid = false;
                }
            }
        },
        is_slot,
        None,
    );
    let check_exits = |valid: bool, report: &Report| -> Option<u16> {
        if !valid || report.conflict {
            return None;
        }
        let mut pops = None;
        for exit in &report.exits {
            let (ExitKind::Return(bytes), Some(0)) = (exit.kind, exit.esp) else {
                return None;
            };
            if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 || pops.is_some_and(|n| n != bytes) {
                return None;
            }
            pops = Some(bytes);
        }
        pops
    };
    if let Some(pops) = check_exits(valid, &report) {
        return (Some(pops), has_ebp_frame);
    }
    // Under Outputs025, retry once estimating unresolved indirect calls' popped
    // bytes from their local outgoing pushes (common for MSVC `__thiscall` /
    // `__stdcall` virtual calls inside callees like `push ...; call eax; ... pop; ret N`),
    // still requiring full global stack balance to `esp == 0` at every exit.
    if profile != AnalysisProfile::I386Outputs025 {
        return (None, false);
    }
    let indirect_pops = estimate_indirect_pops_for_callee(graph, is_slot);
    if indirect_pops.is_empty() || indirect_pops.values().all(|&p| p == 0) {
        return (None, false);
    }
    let mut valid2 = true;
    let report2 = walk(
        ReadRule::for_graphs(profile),
        graph,
        &mut |record, instruction, state| match instruction.code() {
            Code::Call_rm32 => {
                if let Some(slot) = call_slot(instruction, state) {
                    if let Some(import) = import_of(slot) {
                        return CallStep::Pops(i64::from(import.pops));
                    }
                    if is_slot(slot) {
                        return CallStep::Unknown;
                    }
                }
                CallStep::Pops(i64::from(*indirect_pops.get(&record.address).unwrap_or(&0)))
            }
            Code::Call_rel32_32 => {
                let target = instruction.near_branch_target();
                if target == instruction.next_ip() {
                    return CallStep::Pops(-4);
                }
                let nested = nested_of(target);
                if nested.probe {
                    return CallStep::Unknown;
                }
                match (nested.pops, nested.inferred_pops) {
                    (Ok(bytes), _) | (_, Some(bytes)) => CallStep::Pops(i64::from(bytes)),
                    (Err(reason), _) if reason == "no-return" => CallStep::NoReturn,
                    _ => CallStep::Unknown,
                }
            }
            _ => CallStep::Unknown,
        },
        &mut |_, instruction, state| {
            if state.esp.is_none_or(|esp| esp > 0 || esp % 4 != 0)
                || matches!(
                    instruction.code(),
                    Code::Enterw_imm16_imm8 | Code::Leavew | Code::Pushad | Code::Popad
                )
            {
                valid2 = false;
            }
            for memory in factory.info(instruction).used_memory() {
                if matches!(
                    memory.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(offset) =
                    frame_offset(state, memory.base(), memory.index(), memory.displacement())
                    && offset < 4
                    && offset + memory.memory_size().size() as i64 > 0
                {
                    valid2 = false;
                }
            }
        },
        is_slot,
        None,
    );
    let pops = check_exits(valid2, &report2);
    (pops, pops.is_some())
}

/// Estimate outgoing argument bytes popped by each non-import indirect call
/// inside a callee graph, using local pushes and post-call `add esp` cleanup.
fn estimate_indirect_pops_for_callee(
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
) -> HashMap<u64, u16> {
    let mut popped_saved: u8 = 0;
    for block in &graph.blocks {
        for record in &block.instructions {
            if let Some(insn) = decode(record)
                && insn.code() == Code::Pop_r32
                && let Some(idx) = index_of(insn.op0_register())
                && matches!(idx, 3 | 5 | 6 | 7)
            {
                popped_saved |= 1 << idx;
            }
        }
    }
    let mut entry_saved: u8 = 0;
    if let Some(entry_block) = graph.blocks.iter().find(|b| b.start == graph.entry) {
        for record in entry_block.instructions.iter().take(12) {
            let Some(insn) = decode(record) else { break };
            if insn.code() == Code::Push_r32
                && let Some(idx) = index_of(insn.op0_register())
                && matches!(idx, 3 | 6 | 7)
                && (popped_saved & (1 << idx)) != 0
            {
                entry_saved |= 1 << idx;
                continue;
            }
            if matches!(
                insn.flow_control(),
                FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::Return
                    | FlowControl::ConditionalBranch
                    | FlowControl::UnconditionalBranch
                    | FlowControl::IndirectBranch
            ) {
                break;
            }
        }
    }
    let block_index: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.start, i))
        .collect();
    let mut block_in_saved: Vec<Option<u8>> = vec![None; graph.blocks.len()];
    if let Some(&e_idx) = block_index.get(&graph.entry) {
        block_in_saved[e_idx] = Some(0);
        let mut work = vec![e_idx];
        let mut budget = graph.blocks.len().saturating_mul(8).max(64);
        while let Some(b_idx) = work.pop() {
            if budget == 0 {
                break;
            }
            budget -= 1;
            let block = &graph.blocks[b_idx];
            let mut saved = block_in_saved[b_idx].unwrap_or(0);
            for record in &block.instructions {
                let Some(insn) = decode(record) else { continue };
                if insn.code() == Code::Push_r32
                    && let Some(idx) = index_of(insn.op0_register())
                    && matches!(idx, 3 | 6 | 7)
                    && (popped_saved & (1 << idx)) != 0
                    && (saved & (1 << idx)) == 0
                {
                    saved |= 1 << idx;
                } else if insn.code() == Code::Pop_r32
                    && let Some(idx) = index_of(insn.op0_register())
                    && matches!(idx, 3 | 6 | 7)
                {
                    saved &= !(1 << idx);
                }
            }
            for &succ in &block.successors {
                let Some(&s_idx) = block_index.get(&succ) else {
                    continue;
                };
                let merged = match block_in_saved[s_idx] {
                    None => saved,
                    Some(prev) => prev & saved,
                };
                if block_in_saved[s_idx] != Some(merged) {
                    block_in_saved[s_idx] = Some(merged);
                    work.push(s_idx);
                }
            }
        }
    }

    let mut out = HashMap::new();
    for (b_idx, block) in graph.blocks.iter().enumerate() {
        let is_entry = block.start == graph.entry;
        let is_block_prologue = !is_entry && starts_with_ebp_prologue(block);
        let mut pending: i64 = 0;
        let mut in_prologue = is_entry || is_block_prologue;
        let mut has_ebp_frame = false;
        let mut saved_seen: u8 = if is_entry {
            0
        } else {
            block_in_saved[b_idx].unwrap_or(entry_saved)
        };
        for (index, record) in block.instructions.iter().enumerate() {
            let Some(insn) = decode(record) else {
                pending = 0;
                in_prologue = false;
                continue;
            };
            let mnem = insn.mnemonic();
            if in_prologue {
                let is_pro_push = insn.code() == Code::Push_r32
                    && index_of(insn.op0_register()).is_some_and(|idx| {
                        idx == 5
                            || (matches!(idx, 3 | 6 | 7)
                                && (popped_saved & (1 << idx)) != 0
                                && (saved_seen & (1 << idx)) == 0)
                    });
                if is_pro_push {
                    if let Some(idx) = index_of(insn.op0_register()) {
                        saved_seen |= 1 << idx;
                    }
                    continue;
                }
                // MSVC 1-byte `push ecx` / `push eax` / `push edx` right after
                // `mov ebp, esp` allocates a 4-byte local stack slot (`sub esp, 4`).
                if has_ebp_frame
                    && insn.code() == Code::Push_r32
                    && matches!(
                        insn.op0_register(),
                        Register::EAX | Register::ECX | Register::EDX
                    )
                {
                    continue;
                }
                let is_frame = matches!(
                    (mnem, insn.op0_kind(), insn.op0_register()),
                    (
                        Mnemonic::Mov,
                        OpKind::Register,
                        Register::EBP | Register::EBX
                    ) | (
                        Mnemonic::Sub | Mnemonic::And | Mnemonic::Add,
                        OpKind::Register,
                        Register::ESP
                    )
                );
                if is_frame {
                    if mnem == Mnemonic::Mov
                        && insn.op0_register() == Register::EBP
                        && insn.op1_kind() == OpKind::Register
                        && insn.op1_register() == Register::ESP
                    {
                        has_ebp_frame = true;
                    }
                    continue;
                }
                in_prologue = false;
            }
            if insn.code() == Code::Call_rm32 {
                if absolute_slot(&insn).is_some_and(is_slot) {
                    pending = 0;
                    continue;
                }
                let has_cleanup = caller_cleanup(graph, block, index).is_some();
                let pops = if has_cleanup {
                    0
                } else if (0..=64).contains(&pending) && pending % 4 == 0 {
                    pending as u16
                } else {
                    0
                };
                out.insert(record.address, pops);
                pending = 0;
                continue;
            }
            if insn.flow_control() == FlowControl::Call {
                pending = 0;
                continue;
            }
            let sp_inc = i64::from(insn.stack_pointer_increment());
            if sp_inc < 0 {
                let is_save = insn.code() == Code::Push_r32
                    && index_of(insn.op0_register()).is_some_and(|idx| {
                        matches!(idx, 3 | 6 | 7)
                            && (popped_saved & (1 << idx)) != 0
                            && (saved_seen & (1 << idx)) == 0
                    });
                if is_save {
                    if let Some(idx) = index_of(insn.op0_register()) {
                        saved_seen |= 1 << idx;
                    }
                } else {
                    pending += -sp_inc;
                }
            } else if sp_inc > 0 {
                if insn.code() == Code::Pop_r32
                    && let Some(idx) = index_of(insn.op0_register())
                    && matches!(idx, 3 | 6 | 7)
                {
                    saved_seen &= !(1 << idx);
                }
                pending = (pending - sp_inc).max(0);
            } else if insn.op_count() > 0
                && insn.op0_kind() == OpKind::Register
                && insn.op0_register() == Register::ESP
            {
                match (mnem, insn.op1_kind()) {
                    (Mnemonic::Add, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                        pending = (pending - i64::from(insn.immediate(1) as i32)).max(0);
                    }
                    (Mnemonic::Sub, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                        let bytes = i64::from(insn.immediate(1) as i32);
                        if bytes > 0 && bytes <= 64 && sub_esp_is_arg_alloc(block, index) {
                            pending += bytes;
                        }
                    }
                    _ => pending = 0,
                }
            }
        }
    }
    out
}

/// What one instruction of a summarized body reads.
fn observe_body(
    rule: ReadRule,
    summary: &mut CalleeStack,
    factory: &mut InstructionInfoFactory,
    _record: &InstructionRecord,
    instruction: &Instruction,
    state: &State,
) {
    let info = factory.info(instruction);
    // Registers read before any write on some path.
    let skipped = reads_not_counted(rule, instruction);
    for used in info.used_registers() {
        if !matches!(
            used.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        ) {
            continue;
        }
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        if index == ESP || skipped == Some(index) || state.holds[index] == 0 {
            continue;
        }
        // Bytes the body wrote itself on every path.
        let read = byte_mask(used.register());
        let counted = match rule {
            ReadRule::Before025 => read,
            // `mov cl, [eax]; lea edx, [ecx - 1]` computes with the byte that
            // the body wrote. That the rest is what the register had is how a
            // compiler works with bytes, not an argument.
            ReadRule::Outputs025 => read & read.wrapping_neg(),
        };
        if counted & !state.written_bytes[index] == 0 {
            continue;
        }
        // The register itself, or ECX or EDX behind a pop.
        let held = state.holds[index];
        summary.ecx |= held & (1 << ECX) != 0;
        summary.edx |= held & (1 << EDX) != 0;
        if held & !(1 << ECX | 1 << EDX) != 0 {
            summary.others |= 1 << index;
            summary.other.get_or_insert(REGISTERS[index].1);
        }
    }
    // Stack arguments read, and argument addresses used as values.
    for memory in info.used_memory() {
        let Some(offset) =
            frame_offset(state, memory.base(), memory.index(), memory.displacement())
        else {
            continue;
        };
        let read = matches!(
            memory.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        );
        if let Some(reads) = &mut summary.reads
            && read
            && words::reads_memory(instruction)
        {
            let size = memory.memory_size().size() as i64;
            *reads |= state.frame.arguments_read(offset, size);
            let held = state.frame.held(offset, size);
            summary.ecx |= held & (1 << ECX) != 0;
            summary.edx |= held & (1 << EDX) != 0;
        }
        if offset < 4 {
            continue;
        }
        if read {
            let end = offset + memory.memory_size().size() as i64 - 4;
            let end = end.clamp(0, i64::from(MAX_STACK_WORDS) * 4) as u16;
            summary.stack_read = summary.stack_read.max(end);
        }
    }
    match instruction.mnemonic() {
        Mnemonic::Lea => {
            if let Some(offset) = frame_offset(
                state,
                instruction.memory_base(),
                instruction.memory_index(),
                u64::from(instruction.memory_displacement32()),
            ) && offset >= 4
            {
                summary.escapes = true;
            }
        }
        Mnemonic::Mov
            if instruction.op1_kind() == OpKind::Register
                && (instruction.op1_register() == Register::ESP
                    || instruction.op1_register() == Register::EBP && state.ebp.is_some())
                && !matches!(instruction.op0_register(), Register::ESP | Register::EBP) =>
        {
            summary.escapes = true;
        }
        Mnemonic::Push
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == Register::ESP =>
        {
            summary.escapes = true;
        }
        _ => {}
    }
}

/// The register an instruction reads without depending on its value: a
/// push (a save, or `push ecx` to make room for a local), a zeroing idiom,
/// `mov edi, edi`, and under [`ReadRule::Outputs025`] also what
/// [`sets_constant`] and [`filler`] know.
fn reads_not_counted(rule: ReadRule, instruction: &Instruction) -> Option<usize> {
    let same = instruction.op_count() == 2
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == instruction.op1_register();
    match instruction.mnemonic() {
        Mnemonic::Push if instruction.op0_kind() == OpKind::Register => {
            index_of(instruction.op0_register())
        }
        Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Mov if same => {
            index_of(instruction.op0_register())
        }
        Mnemonic::And | Mnemonic::Or | Mnemonic::Lea
            if rule == ReadRule::Outputs025
                && (sets_constant(instruction) || filler(instruction)) =>
        {
            index_of(instruction.op0_register())
        }
        _ => None,
    }
}

/// `or reg, -1`, `and reg, 0` and the same on a word of memory: shorter than
/// a `mov` of the constant, and the result is the constant whatever was there.
fn sets_constant(instruction: &Instruction) -> bool {
    let size = match instruction.op0_kind() {
        OpKind::Register => instruction.op0_register().size(),
        OpKind::Memory => instruction.memory_size().size(),
        _ => 0,
    };
    if !matches!(size, 1 | 2 | 4)
        || !matches!(
            instruction.op1_kind(),
            OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
        )
    {
        return false;
    }
    let ones = u64::MAX >> (64 - 8 * size);
    match instruction.mnemonic() {
        Mnemonic::Or => instruction.immediate(1) & ones == ones,
        Mnemonic::And => instruction.immediate(1) & ones == 0,
        _ => false,
    }
}

/// `lea ecx, [ecx]`, also with a displacement of zero written out: the bytes
/// a compiler puts in front of a loop to align it.
fn filler(instruction: &Instruction) -> bool {
    instruction.mnemonic() == Mnemonic::Lea
        && instruction.memory_index() == Register::None
        && instruction.memory_displacement32() == 0
        && instruction.memory_base() == instruction.op0_register()
}

/// The entry-relative offset of `[base + index + displacement]` when its
/// base is the stack pointer, frame pointer, or aligned-stack save register
/// (`ebx`) at a known depth.
fn frame_offset(state: &State, base: Register, index: Register, displacement: u64) -> Option<i64> {
    offset_in_frame_with_ebx(state.esp, state.ebp, state.ebx, base, index, displacement)
}

/// [`frame_offset`] with the stack and the frame pointer at `esp` and `ebp`.
fn offset_in_frame(
    esp: Option<i64>,
    ebp: Option<i64>,
    base: Register,
    index: Register,
    displacement: u64,
) -> Option<i64> {
    offset_in_frame_with_ebx(esp, ebp, None, base, index, displacement)
}

fn offset_in_frame_with_ebx(
    esp: Option<i64>,
    ebp: Option<i64>,
    ebx: Option<i64>,
    base: Register,
    index: Register,
    displacement: u64,
) -> Option<i64> {
    if index != Register::None {
        return None;
    }
    let displacement = i64::from(displacement as u32 as i32);
    match base {
        Register::ESP => esp.map(|esp| esp + displacement),
        Register::EBP => ebp.map(|ebp| ebp + displacement),
        Register::EBX => ebx.map(|ebx| ebx + displacement),
        _ => None,
    }
}

/// The MSVC stack probe, `_alloca_probe` / `__chkstk` (chkstk.asm): it
/// moves the stack pointer down by EAX bytes, touching each page, and
/// returns. Compared byte for byte, with an optional `bnd` prefix on the
/// branch and the return.
const PROBE: [u8; 40] = [
    0x51, // push ecx
    0x8d, 0x4c, 0x24, 0x04, // lea ecx, [esp+4]
    0x2b, 0xc8, // sub ecx, eax
    0x1b, 0xc0, // sbb eax, eax
    0xf7, 0xd0, // not eax
    0x23, 0xc8, // and ecx, eax
    0x8b, 0xc4, // mov eax, esp
    0x25, 0x00, 0xf0, 0xff, 0xff, // and eax, 0FFFFF000h
    0x3b, 0xc8, // cmp ecx, eax
    0x72, 0x0a, // jb cs30
    0x8b, 0xc1, // mov eax, ecx
    0x59, // pop ecx
    0x94, // xchg eax, esp
    0x8b, 0x00, // mov eax, [eax]
    0x89, 0x04, 0x24, // mov [esp], eax
    0xc3, // ret
    0x2d, 0x00, 0x10, 0x00, 0x00, // sub eax, 1000h
    0x85, // test [eax], eax (first byte)
];

/// MSVC's `__security_check_cookie`: `cmp ecx, [__security_cookie]`, a
/// `jne` to the failure report, and `ret` (each branch and the return
/// optionally with a `bnd` prefix). Newer compilers write the return as
/// `ret 0`, which removes nothing from the stack either; it counts with
/// `zero_pop` (`AnalysisProfile::I386Outputs025`). Returns the address of the
/// word compared with: any function may compare ECX with one, so the caller
/// asks whether it is the cookie the load configuration names.
fn cookie_check(address: u64, bytes: &[u8], zero_pop: bool) -> Option<u64> {
    let mut decoder = Decoder::with_ip(32, bytes, address, DecoderOptions::NONE);
    let compare = decoder.decode();
    let branch = decoder.decode();
    let ret = decoder.decode();
    let known = compare.code() == Code::Cmp_r32_rm32
        && compare.op0_register() == Register::ECX
        && compare.op1_kind() == OpKind::Memory
        && matches!(branch.code(), Code::Jne_rel8_32 | Code::Jne_rel32_32)
        && (ret.code() == Code::Retnd
            || zero_pop && ret.code() == Code::Retnd_imm16 && ret.immediate16() == 0);
    known.then(|| absolute_operand(&compare)).flatten()
}

fn is_stack_probe(bytes: &[u8]) -> bool {
    // The `bnd` forms add one F2 byte before the branch and the return,
    // and the branch then skips one byte more.
    let mut bnd = Vec::with_capacity(PROBE.len() + 2);
    bnd.extend_from_slice(&PROBE[..22]);
    bnd.extend_from_slice(&[0xf2, 0x72, 0x0b]);
    bnd.extend_from_slice(&PROBE[24..33]);
    bnd.extend_from_slice(&[0xf2, 0xc3]);
    bnd.extend_from_slice(&PROBE[34..]);
    bytes.starts_with(&PROBE) || bytes.starts_with(&bnd[..PROBE.len()])
}

// ---------------------------------------------------------------------------
// The stack walk
// ---------------------------------------------------------------------------

/// The state the walk follows at one instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct State {
    /// The stack pointer, relative to its value at entry.
    esp: Option<i64>,
    /// The frame pointer, when it holds an entry-relative stack address.
    ebp: Option<i64>,
    /// Callee-saved `ebx` when it holds an entry-relative stack address
    /// (MSVC dynamic stack-alignment prologue: `push ebx; mov ebx, esp; and esp, -16`).
    ebx: Option<i64>,
    /// Which registers' values from entry each register may hold (a bit per
    /// [`REGISTERS`] entry): its own until it is written, and what a pop
    /// loads ([`words::follow`]).
    holds: [u8; 8],
    /// Bytes of each register written on every path, by [`byte_mask`]: a
    /// read of only those bytes reads no entry value. `mov cl, ...` marks
    /// the low byte, `mov ch, ...` the high one, `mov cx, ...` both.
    written_bytes: [u8; 8],
    /// The import slot each register was loaded from on every path, and
    /// the address of the load.
    slots: [Option<(u64, u64)>; 8],
    /// The words of the frame ([`ReadRule::Outputs025`]).
    frame: FrameWords,
    /// Where the caller's registers are, in a walk with [`Restores`].
    saves: Option<Box<Saves>>,
}

impl State {
    fn entry() -> Self {
        Self {
            esp: Some(0),
            ebp: None,
            ebx: None,
            holds: std::array::from_fn(|index| 1 << index),
            written_bytes: [0; 8],
            slots: [None; 8],
            frame: FrameWords::default(),
            saves: None,
        }
    }

    /// The join of two states, and whether their stack pointers are both
    /// known and differ.
    fn join(&self, other: &Self) -> (Self, bool) {
        let conflict = matches!((self.esp, other.esp), (Some(a), Some(b)) if a != b);
        let same = |a: Option<i64>, b: Option<i64>| if a == b { a } else { None };
        let mut slots = [None; 8];
        let mut written_bytes = [0; 8];
        let mut holds = self.holds;
        for index in 0..8 {
            holds[index] |= other.holds[index];
            if self.slots[index] == other.slots[index] {
                slots[index] = self.slots[index];
            }
            written_bytes[index] = self.written_bytes[index] & other.written_bytes[index];
        }
        let mut joined = Self {
            esp: same(self.esp, other.esp),
            ebp: same(self.ebp, other.ebp),
            ebx: same(self.ebx, other.ebx),
            holds,
            written_bytes,
            slots,
            frame: self.frame.join(&other.frame),
            saves: (self.saves.as_ref().zip(other.saves.as_ref()))
                .map(|(saves, other)| Box::new(saves.join(other))),
        };
        if joined.esp.is_none() {
            joined.frame.forget();
        }
        (joined, conflict)
    }
}

/// How a call changes the stack pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallStep {
    /// The stack pointer after the call is the one before it plus this
    /// (the bytes the callee pops; -4 for a call to the next instruction).
    Pops(i64),
    /// A frame helper: the stack pointer after the call is the one before
    /// it plus `esp`, the frame pointer that plus `ebp` (unknown for `None`).
    Frame { esp: i64, ebp: Option<i64> },
    /// A call that does not return: execution does not continue past it.
    NoReturn,
    /// The stack pointer after the call is not known to the walk.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExitKind {
    Return(u16),
    TailImport(u64),
    TailDirect(u64),
    Unresolved,
}

#[derive(Debug, Clone)]
struct Exit {
    kind: ExitKind,
    esp: Option<i64>,
    /// The state before the return or the jump.
    holds: [u8; 8],
    written_bytes: [u8; 8],
    frame: FrameWords,
}

impl Exit {
    fn new(kind: ExitKind, state: &State) -> Self {
        Self {
            kind,
            esp: state.esp,
            holds: state.holds,
            written_bytes: state.written_bytes,
            frame: state.frame.clone(),
        }
    }

    /// Of `reads`, stack arguments the function jumped to reads, the ones
    /// this function still has as its caller left them.
    fn arguments_left(&self, reads: u32) -> u32 {
        match self.esp {
            Some(0) => reads & self.frame.arguments_read(4, 32 * 4),
            _ => 0,
        }
    }

    /// The registers whose entry value the function jumped to takes, of the
    /// `registers` it reads.
    fn entry_values(&self, registers: u8) -> u8 {
        (0..8)
            .filter(|index| registers & (1 << index) != 0 && self.written_bytes[*index] == 0)
            .fold(0, |taken, index| taken | self.holds[index])
    }
}

#[derive(Debug, Default)]
struct Report {
    exits: Vec<Exit>,
    /// Paths that join disagree about a known stack pointer.
    conflict: bool,
    /// Returns found, by address, with the stack pointer there.
    returns: BTreeMap<u64, Option<i64>>,
}

/// Follow the stack pointer, the frame pointer, entry values and loaded
/// import slots over the graph from its entry. `call_step` says what each
/// call does to the stack pointer; `visit` sees every instruction with the
/// state before it, the last time with the final one. At the pops of `restores`
/// the stack pointer is at the word the register was saved in.
fn walk(
    rule: ReadRule,
    graph: &FunctionGraph,
    call_step: &mut dyn FnMut(&InstructionRecord, &Instruction, &State) -> CallStep,
    visit: &mut dyn FnMut(&InstructionRecord, &Instruction, &State),
    is_slot: &dyn Fn(u64) -> bool,
    restores: Option<&Restores>,
) -> Report {
    let mut report = Report::default();
    let starts: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&entry) = starts.get(&graph.entry) else {
        report.conflict = true;
        return report;
    };
    let decoded: Vec<Vec<Option<Instruction>>> = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode).collect())
        .collect();
    let mut factory = InstructionInfoFactory::new();
    let mut states: Vec<Option<State>> = vec![None; graph.blocks.len()];
    states[entry] = Some(State {
        saves: restores.map(|_| Box::new(Saves::entry())),
        ..State::entry()
    });
    let mut work = vec![entry];
    let mut exits: BTreeMap<u64, Exit> = BTreeMap::new();
    // Each block's state can only lose information, a bounded number of
    // times; the bound guards the loop all the same.
    let mut budget = graph.blocks.len().saturating_mul(64).max(1024);
    while let Some(block_index) = work.pop() {
        if budget == 0 {
            report.conflict = true;
            break;
        }
        budget -= 1;
        let block = &graph.blocks[block_index];
        let Some(mut state) = states[block_index].clone() else {
            continue;
        };
        let mut last: Option<(&InstructionRecord, Instruction)> = None;
        let mut noreturn_terminated = false;
        for (record, instruction) in block.instructions.iter().zip(&decoded[block_index]) {
            let Some(instruction) = instruction else {
                // An instruction that does not decode: nothing is known
                // after it.
                state.esp = None;
                state.ebp = None;
                state.ebx = None;
                state.slots = [None; 8];
                state.frame.forget();
                state.saves = None;
                last = None;
                continue;
            };
            if restores.is_some_and(|restores| restores.is_last(record.address))
                && let Some(word) = state
                    .saves
                    .as_ref()
                    .and_then(|saves| saves.word_of(instruction))
            {
                report.conflict |= state.esp.is_some_and(|esp| esp != word);
                state.esp = Some(word);
            }
            visit(record, instruction, &state);
            let step = if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                Some(call_step(record, instruction, &state))
            } else {
                None
            };
            if instruction.flow_control() == FlowControl::Return {
                let kind = match instruction.code() {
                    Code::Retnd => ExitKind::Return(0),
                    Code::Retnd_imm16 => ExitKind::Return(instruction.immediate16()),
                    _ => ExitKind::Unresolved,
                };
                exits.insert(record.address, Exit::new(kind, &state));
                report.returns.insert(record.address, state.esp);
            }
            if step == Some(CallStep::NoReturn) {
                noreturn_terminated = true;
                break;
            }
            transfer(
                rule,
                &mut factory,
                &mut state,
                instruction,
                step,
                is_slot,
                record.address,
            );
            last = Some((record, *instruction));
        }
        if noreturn_terminated {
            continue;
        }
        // A jump that leaves the graph: a tail call.
        if let Some((record, instruction)) = &last
            && matches!(
                instruction.flow_control(),
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            )
            && !block
                .successors
                .iter()
                .any(|successor| starts.contains_key(successor))
        {
            let kind = if let Some(slot) = absolute_slot(instruction) {
                ExitKind::TailImport(slot)
            } else if instruction.op0_kind() == OpKind::NearBranch32 {
                ExitKind::TailDirect(instruction.near_branch_target())
            } else if record.pe_import.is_some() {
                ExitKind::TailImport(
                    record
                        .pe_import
                        .as_ref()
                        .map_or(0, |import| import.use_site.slot_address),
                )
            } else {
                ExitKind::Unresolved
            };
            // The stack pointer before the jump: the jump does not move it.
            exits.insert(record.address, Exit::new(kind, &state));
        }
        for successor in &block.successors {
            let Some(&next) = starts.get(successor) else {
                continue;
            };
            let joined = match &states[next] {
                None => Some(state.clone()),
                Some(existing) => {
                    let (joined, conflict) = existing.join(&state);
                    report.conflict |= conflict;
                    (joined != *existing).then_some(joined)
                }
            };
            if let Some(joined) = joined {
                states[next] = Some(joined);
                work.push(next);
            }
        }
    }
    report.exits = exits.into_values().collect();
    report
}

/// The state after one instruction.
fn transfer(
    rule: ReadRule,
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    let before = words::Before::from(&*state);
    let pointers = |state: &State| Pointers {
        esp: state.esp,
        ebp: state.ebp,
    };
    let pointers_before = pointers(state);
    transfer_registers(rule, factory, state, instruction, step, is_slot, address);
    if rule == ReadRule::Outputs025 {
        words::follow(state, before, factory, instruction, step);
    }
    let around = (pointers_before, pointers(state));
    if let Some(saves) = &mut state.saves {
        saves.follow(factory, around, instruction, step);
    }
}

/// What one instruction does to the registers.
fn transfer_registers(
    rule: ReadRule,
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    let info = factory.info(instruction);
    // Entry values and loaded slots of the registers written.
    let mut written: u8 = 0;
    let mut partly: u8 = 0;
    for used in info.used_registers() {
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        match used.access() {
            OpAccess::Write | OpAccess::ReadWrite => {
                if used.register().size() == 4 {
                    written |= 1 << index;
                } else {
                    partly |= 1 << index;
                    state.written_bytes[index] |= byte_mask(used.register());
                }
            }
            // `bsr eax, ecx` leaves EAX as it was only for a zero, which the
            // code around it has ruled out.
            OpAccess::CondWrite
                if rule == ReadRule::Outputs025
                    && matches!(instruction.mnemonic(), Mnemonic::Bsr | Mnemonic::Bsf) =>
            {
                written |= 1 << index;
            }
            OpAccess::CondWrite | OpAccess::ReadCondWrite => partly |= 1 << index,
            _ => {}
        }
    }
    if let Some(index) = reads_not_counted(rule, instruction)
        && matches!(instruction.mnemonic(), Mnemonic::Mov | Mnemonic::Lea)
    {
        // `mov edi, edi` and `lea ecx, [ecx]` change nothing.
        written &= !(1 << index);
    }
    if step.is_some() {
        written |= VOLATILE;
    }
    for index in 0..8 {
        if written & (1 << index) != 0 {
            state.holds[index] = 0;
            // No byte of the entry value is left on this path. The mask
            // must say so too: paths join it with AND, and a partly
            // written path on the other side would otherwise restore a
            // byte that this path overwrote whole.
            state.written_bytes[index] = 0b1111;
        }
        if (written | partly) & (1 << index) != 0 {
            state.slots[index] = None;
        }
    }
    if instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Memory
        && let Some(index) = index_of(instruction.op0_register())
        && instruction.op0_register().size() == 4
        && let Some(slot) = absolute_operand(instruction)
        && is_slot(slot)
    {
        state.slots[index] = Some((slot, address));
    }

    // The stack, frame, and dynamic-alignment (`ebx`) pointers.
    let esp_before = state.esp;
    let ebp_before = state.ebp;
    let ebx_before = state.ebx;
    if let Some(step) = step {
        state.esp = match step {
            CallStep::Pops(pops) => esp_before.map(|esp| esp + pops),
            CallStep::Frame { esp, ebp } => {
                state.ebp = ebp.and_then(|ebp| esp_before.map(|before| before + ebp));
                esp_before.map(|before| before + esp)
            }
            CallStep::NoReturn | CallStep::Unknown => None,
        };
        return;
    }
    match instruction.mnemonic() {
        Mnemonic::Leave => {
            state.esp = ebp_before.map(|ebp| ebp + 4);
            state.ebp = None;
            return;
        }
        Mnemonic::Enter => {
            if instruction.immediate8_2nd() == 0 {
                let frame = esp_before.map(|esp| esp - 4);
                state.ebp = frame;
                state.esp = frame.map(|frame| frame - i64::from(instruction.immediate16()));
            } else {
                state.esp = None;
                state.ebp = None;
            }
            return;
        }
        _ => {}
    }
    let destination = (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register)
        .then(|| instruction.op0_register());
    let writes_esp = written & (1 << ESP) != 0 || partly & (1 << ESP) != 0;
    let writes_ebp = written & (1 << 5) != 0 || partly & (1 << 5) != 0;
    let writes_ebx = written & (1 << 3) != 0 || partly & (1 << 3) != 0;
    let explicit_esp = destination == Some(Register::ESP) && writes_esp;
    let explicit_ebp = destination == Some(Register::EBP) && writes_ebp;
    let explicit_ebx = destination == Some(Register::EBX) && writes_ebx;
    let source_register =
        (instruction.op1_kind() == OpKind::Register).then(|| instruction.op1_register());
    let immediate = match instruction.op1_kind() {
        OpKind::Immediate8to32 | OpKind::Immediate32 | OpKind::Immediate8 => {
            Some(i64::from(instruction.immediate(1) as i32))
        }
        _ => None,
    };
    let lea_base = |state_esp: Option<i64>, state_ebp: Option<i64>, state_ebx: Option<i64>| {
        if instruction.mnemonic() != Mnemonic::Lea || instruction.memory_index() != Register::None {
            return None;
        }
        let displacement = i64::from(instruction.memory_displacement32() as i32);
        match instruction.memory_base() {
            Register::ESP => state_esp.map(|esp| esp + displacement),
            Register::EBP => state_ebp.map(|ebp| ebp + displacement),
            Register::EBX => state_ebx.map(|ebx| ebx + displacement),
            _ => None,
        }
    };
    if explicit_esp {
        state.esp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Add, None, Some(value)) => esp_before.map(|esp| esp + value),
            (Mnemonic::Sub, None, Some(value)) => esp_before.map(|esp| esp - value),
            (Mnemonic::Mov, Some(Register::EBP), _) => ebp_before,
            (Mnemonic::Mov, Some(Register::EBX), _) => ebx_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before, ebx_before),
            _ => None,
        };
    } else if writes_esp {
        // Pushes, pops and the other implicit stack operations. A pop of
        // ESP itself replaces it.
        let increment = i64::from(instruction.stack_pointer_increment());
        state.esp = if increment != 0 && destination != Some(Register::ESP) {
            esp_before.map(|esp| esp + increment)
        } else {
            None
        };
    }
    if explicit_ebp {
        state.ebp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Mov, Some(Register::ESP), _) => esp_before,
            (Mnemonic::Mov, Some(Register::EBX), _) => ebx_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before, ebx_before),
            (Mnemonic::Add, None, Some(value)) => ebp_before.map(|ebp| ebp + value),
            (Mnemonic::Sub, None, Some(value)) => ebp_before.map(|ebp| ebp - value),
            _ => None,
        };
    } else if writes_ebp {
        state.ebp = None;
    }
    if explicit_ebx {
        state.ebx = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Mov, Some(Register::ESP), _) => esp_before,
            (Mnemonic::Mov, Some(Register::EBP), _) => ebp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before, ebx_before),
            (Mnemonic::Add, None, Some(value)) => ebx_before.map(|ebx| ebx + value),
            (Mnemonic::Sub, None, Some(value)) => ebx_before.map(|ebx| ebx - value),
            _ => None,
        };
    } else if writes_ebx {
        state.ebx = None;
    }
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

fn noreturn_import(import: &PeImportTarget) -> bool {
    use crate::decompile::protos::{self, Family, NoReturn};

    import.name.as_ref().is_some_and(|name| {
        crate::analysis::is_noreturn_name(&name.text, false)
            || protos::lookup(Family::Windows, Some(&import.library.text), &name.text)
                .is_some_and(|found| found.prototype.noreturn() == NoReturn::Never)
    })
}

/// What an import's name or prototype says about calls to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImportEvidence {
    pub kind: I386Kind,
    pub pops: u16,
    pub words: Option<u8>,
    pub basis: I386Basis,
    /// ECX and EDX, by their bits of [`REGISTERS`], where the name says that
    /// arguments come in them.
    pub registers: u8,
    /// The stack words its name or prototype counts, as a mask: of a
    /// variadic function the ones it declares.
    reads: u32,
}

impl ImportEvidence {
    /// The load configuration's guard check: the target in ECX, nothing on
    /// the stack.
    const GUARD_CHECK: Self = Self {
        kind: I386Kind::Thiscall,
        pops: 0,
        words: Some(0),
        basis: I386Basis::GuardCheck,
        registers: 1 << ECX,
        reads: 0,
    };
}

/// Fixed Windows SDK ordinals for standard system DLLs (`WS2_32`, `OLEAUT32`,
/// `COMCTL32`) whose ordinal numbers are part of the Win32 ABI contract.
fn known_windows_ordinal_name(library: &str, ordinal: u16) -> Option<&'static str> {
    let lib = library
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(library)
        .to_ascii_lowercase();
    let stem = lib.strip_suffix(".dll").unwrap_or(&lib);
    match (stem, ordinal) {
        // WS2_32.dll (WinSock2 fixed ABI ordinals)
        ("ws2_32" | "wsock32", 1) => Some("accept"),
        ("ws2_32" | "wsock32", 2) => Some("bind"),
        ("ws2_32" | "wsock32", 3) => Some("closesocket"),
        ("ws2_32" | "wsock32", 4) => Some("connect"),
        ("ws2_32" | "wsock32", 5) => Some("getpeername"),
        ("ws2_32" | "wsock32", 6) => Some("getsockname"),
        ("ws2_32" | "wsock32", 7) => Some("getsockopt"),
        ("ws2_32" | "wsock32", 8) => Some("htonl"),
        ("ws2_32" | "wsock32", 9) => Some("htons"),
        ("ws2_32" | "wsock32", 10) => Some("ioctlsocket"),
        ("ws2_32" | "wsock32", 11) => Some("inet_addr"),
        ("ws2_32" | "wsock32", 12) => Some("inet_ntoa"),
        ("ws2_32" | "wsock32", 13) => Some("listen"),
        ("ws2_32" | "wsock32", 14) => Some("ntohl"),
        ("ws2_32" | "wsock32", 15) => Some("ntohs"),
        ("ws2_32" | "wsock32", 16) => Some("recv"),
        ("ws2_32" | "wsock32", 17) => Some("recvfrom"),
        ("ws2_32" | "wsock32", 18) => Some("select"),
        ("ws2_32" | "wsock32", 19) => Some("send"),
        ("ws2_32" | "wsock32", 20) => Some("sendto"),
        ("ws2_32" | "wsock32", 21) => Some("setsockopt"),
        ("ws2_32" | "wsock32", 22) => Some("shutdown"),
        ("ws2_32" | "wsock32", 23) => Some("socket"),
        ("ws2_32" | "wsock32", 51) => Some("gethostbyaddr"),
        ("ws2_32" | "wsock32", 52) => Some("gethostbyname"),
        ("ws2_32" | "wsock32", 53) => Some("getprotobyname"),
        ("ws2_32" | "wsock32", 54) => Some("getprotobynumber"),
        ("ws2_32" | "wsock32", 55) => Some("getservbyname"),
        ("ws2_32" | "wsock32", 56) => Some("getservbyport"),
        ("ws2_32" | "wsock32", 57) => Some("gethostname"),
        ("ws2_32" | "wsock32", 101) => Some("WSAAsyncSelect"),
        ("ws2_32" | "wsock32", 102) => Some("WSAAsyncGetHostByAddr"),
        ("ws2_32" | "wsock32", 103) => Some("WSAAsyncGetHostByName"),
        ("ws2_32" | "wsock32", 104) => Some("WSAAsyncGetProtoByNumber"),
        ("ws2_32" | "wsock32", 105) => Some("WSAAsyncGetProtoByName"),
        ("ws2_32" | "wsock32", 106) => Some("WSAAsyncGetServByPort"),
        ("ws2_32" | "wsock32", 107) => Some("WSAAsyncGetServByName"),
        ("ws2_32" | "wsock32", 108) => Some("WSACancelAsyncRequest"),
        ("ws2_32" | "wsock32", 109) => Some("WSASetBlockingHook"),
        ("ws2_32" | "wsock32", 110) => Some("WSAUnhookBlockingHook"),
        ("ws2_32" | "wsock32", 111) => Some("WSAGetLastError"),
        ("ws2_32" | "wsock32", 112) => Some("WSASetLastError"),
        ("ws2_32" | "wsock32", 113) => Some("WSACancelBlockingCall"),
        ("ws2_32" | "wsock32", 114) => Some("WSAIsBlocking"),
        ("ws2_32" | "wsock32", 115) => Some("WSAStartup"),
        ("ws2_32" | "wsock32", 116) => Some("WSACleanup"),
        ("ws2_32" | "wsock32", 151) => Some("__WSAFDIsSet"),
        // OLEAUT32.dll fixed COM Automation ordinals
        ("oleaut32", 2) => Some("SysAllocString"),
        ("oleaut32", 4) => Some("SysAllocStringLen"),
        ("oleaut32", 6) => Some("SysFreeString"),
        ("oleaut32", 7) => Some("SysStringLen"),
        ("oleaut32", 8) => Some("VariantInit"),
        ("oleaut32", 9) => Some("VariantClear"),
        ("oleaut32", 10) => Some("VariantCopy"),
        ("oleaut32", 11) => Some("VariantCopyInd"),
        ("oleaut32", 12) => Some("VariantChangeType"),
        ("oleaut32", 147) => Some("VariantChangeTypeEx"),
        ("oleaut32", 149) => Some("SysStringByteLen"),
        ("oleaut32", 150) => Some("SysAllocStringByteLen"),
        // COMCTL32.dll fixed subclass ordinals
        ("comctl32", 410) => Some("SetWindowSubclass"),
        ("comctl32", 411) => Some("GetWindowSubclass"),
        ("comctl32", 412) => Some("RemoveWindowSubclass"),
        ("comctl32", 413) => Some("DefSubclassProc"),
        // XINPUT1_3 / XINPUT1_4 / XINPUT9_1_0 fixed DirectX SDK ordinals
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 2) => Some("XInputGetState"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 3) => Some("XInputSetState"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 4) => Some("XInputGetCapabilities"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 5) => Some("XInputEnable"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 6) => Some("XInputGetDSoundAudioDeviceGuids"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 7) => Some("XInputGetBatteryInformation"),
        ("xinput1_3" | "xinput1_4" | "xinput9_1_0", 8) => Some("XInputGetKeystroke"),
        _ => None,
    }
}

/// The convention of calls to an import, from an `@N` decoration of its
/// name or its declared prototype.
pub(crate) fn import_evidence(import: &PeImportTarget) -> Result<ImportEvidence, String> {
    let ordinal_name = import
        .ordinal
        .and_then(|ord| known_windows_ordinal_name(&import.library.text, ord));
    let Some(name) = import
        .name
        .as_ref()
        .map(|name| name.text.as_str())
        .or(ordinal_name)
    else {
        return Err("an import by ordinal has no prototype".to_owned());
    };
    let name = name.strip_prefix("__imp_").unwrap_or(name);
    // `@name@N`: __fastcall, N bytes of arguments, the first two dwords
    // in ECX and EDX.
    if let Some(rest) = name.strip_prefix('@')
        && let Some((_, bytes)) = rest.rsplit_once('@')
        && let Ok(bytes) = bytes.parse::<u16>()
    {
        if bytes > 8 || bytes % 4 != 0 {
            return Err(format!(
                "fastcall import {name}: which of its {bytes} argument bytes are on the stack is not known"
            ));
        }
        return Ok(ImportEvidence {
            kind: I386Kind::Fastcall,
            pops: 0,
            words: Some(0),
            basis: I386Basis::Decoration,
            registers: match bytes {
                0 => 0,
                1..=4 => 1 << ECX,
                _ => 1 << ECX | 1 << EDX,
            },
            reads: 0,
        });
    }
    // `_name@N` / `name@N`: __stdcall.
    if let Some((_, bytes)) = name.rsplit_once('@')
        && !bytes.is_empty()
        && bytes.len() <= 5
        && bytes.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(bytes) = bytes.parse::<u16>()
        && bytes % 4 == 0
    {
        return Ok(ImportEvidence {
            kind: I386Kind::Stdcall,
            pops: bytes,
            words: u8::try_from(bytes / 4).ok(),
            basis: I386Basis::Decoration,
            registers: 0,
            reads: words::first_words(u32::from(bytes / 4)),
        });
    }
    use crate::decompile::abi::DeclaredConvention;
    let Some(lookup) = crate::decompile::protos::lookup(
        crate::decompile::protos::Family::Windows,
        Some(&import.library.text),
        name,
    ) else {
        // Common 32-bit Win32 / DirectX stdcall exports absent from the
        // x64-derived prototype table (x86 kernel32 Interlocked* intrinsics,
        // D3D9 / D3DX9 / DirectInput8 / XInput).
        let stdcall_words: Option<u16> = match name {
            "InterlockedIncrement"
            | "InterlockedDecrement"
            | "D3DPERF_SetOptions"
            | "Direct3DCreate9"
            | "XInputEnable" => Some(1),
            "InterlockedExchange"
            | "InterlockedExchangeAdd"
            | "XInputGetState"
            | "XInputSetState" => Some(2),
            "InterlockedCompareExchange"
            | "XInputGetCapabilities"
            | "XInputGetDSoundAudioDeviceGuids"
            | "XInputGetBatteryInformation"
            | "XInputGetKeystroke" => Some(3),
            "D3DXSaveTextureToFileA" | "D3DXSaveTextureToFileW" => Some(4),
            "D3DXSaveSurfaceToFileA" | "D3DXSaveSurfaceToFileW" | "DirectInput8Create" => Some(5),
            _ => None,
        };
        if let Some(n) = stdcall_words {
            return Ok(ImportEvidence {
                kind: I386Kind::Stdcall,
                pops: n * 4,
                words: Some(n as u8),
                basis: I386Basis::ImportPrototype,
                registers: 0,
                reads: words::first_words(u32::from(n)),
            });
        }
        return Err(format!("import {name} has no decoration or prototype"));
    };
    let prototype = lookup.prototype;
    if prototype.is_unprototyped() {
        return Err(format!("import {name} is declared without parameters"));
    }
    let bytes = prototype.stdcall_argument_bytes();
    let reads = words::first_words(prototype.declared_argument_bytes().unwrap_or(0) / 4);
    match (prototype.convention(), prototype.is_variadic()) {
        (DeclaredConvention::C, true) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: None,
            basis: I386Basis::ImportPrototype,
            registers: 0,
            reads,
        }),
        (DeclaredConvention::C, false) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: bytes.and_then(|bytes| u8::try_from(bytes / 4).ok()),
            basis: I386Basis::ImportPrototype,
            registers: 0,
            reads,
        }),
        (DeclaredConvention::Stdcall, false) => match bytes {
            Some(bytes) => Ok(ImportEvidence {
                kind: I386Kind::Stdcall,
                pops: u16::try_from(bytes).map_err(|_| "too many argument bytes".to_owned())?,
                words: u8::try_from(bytes / 4).ok(),
                basis: I386Basis::ImportPrototype,
                registers: 0,
                reads,
            }),
            None => Err(format!(
                "stdcall import {name}: a parameter's stack size is not known"
            )),
        },
        (convention, _) => Err(format!(
            "import {name} is declared {}, which is not modeled",
            convention.name()
        )),
    }
}

// ---------------------------------------------------------------------------
// Modeling calls (IR)
// ---------------------------------------------------------------------------

/// The opaque reason a call keeps when its convention is not fixed.
fn unmodeled(reason: impl Into<String>) -> Effect {
    Effect::Opaque {
        reason: format!("32-bit call stack effect is not known: {}", reason.into()),
    }
}

/// Model the calls of a lifted PE i386 function (see the module
/// documentation). `blocks` are the lifted blocks of `graph`, one
/// instruction per record.
pub(crate) fn model_calls(
    graph: &FunctionGraph,
    blocks: &mut [IrBlock],
    schema_version: u32,
) -> usize {
    if graph.format != "pe" || graph.blocks.len() != blocks.len() {
        return 0;
    }
    let callees = callee_summaries(graph);
    let mut decisions: HashMap<u64, Result<Decision, String>> = HashMap::new();
    let mut noreturn_calls: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // The constants the pushes right before each call left at the call's
    // stack pointer, by offset.
    let mut pushed: HashMap<u64, Vec<(i64, u32)>> = HashMap::new();
    for (block, lifted) in graph.blocks.iter().zip(blocks.iter()) {
        if block.instructions.len() != lifted.instructions.len() {
            return 0;
        }
        // Track uncleaned `__cdecl` calls within the block so MSVC's coalesced
        // `add esp, N` after back-to-back `__cdecl` calls is split per call
        // rather than attributing the entire sum to the final call.
        let mut uncleaned_cdecl = false;
        let mut local_pushed_bytes: u16 = 0;
        for (index, (record, instruction)) in block
            .instructions
            .iter()
            .zip(&lifted.instructions)
            .enumerate()
        {
            let target = match instruction.effects.as_slice() {
                [Effect::Call { target }, Effect::Opaque { .. }]
                    if instruction.status == LiftStatus::Partial =>
                {
                    target
                }
                _ => {
                    if let Some(insn) = decode(record) {
                        let sp_inc = i64::from(insn.stack_pointer_increment());
                        if sp_inc < 0 {
                            local_pushed_bytes =
                                local_pushed_bytes.saturating_add((-sp_inc) as u16);
                        } else if sp_inc > 0 {
                            local_pushed_bytes = local_pushed_bytes.saturating_sub(sp_inc as u16);
                        } else if insn.op_count() > 0
                            && insn.op0_kind() == OpKind::Register
                            && insn.op0_register() == Register::ESP
                        {
                            match (insn.mnemonic(), insn.op1_kind()) {
                                (Mnemonic::Add, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                                    let b = insn.immediate(1) as i32;
                                    if b > 0 {
                                        uncleaned_cdecl = false;
                                        local_pushed_bytes =
                                            local_pushed_bytes.saturating_sub(b as u16);
                                    }
                                }
                                (Mnemonic::Lea, OpKind::Memory)
                                    if insn.memory_base() == Register::ESP
                                        && insn.memory_index() == Register::None =>
                                {
                                    let b = insn.memory_displacement32() as i32;
                                    if b > 0 {
                                        uncleaned_cdecl = false;
                                        local_pushed_bytes =
                                            local_pushed_bytes.saturating_sub(b as u16);
                                    }
                                }
                                (Mnemonic::Sub, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                                    let b = insn.immediate(1) as i32;
                                    if b > 0 && b <= 64 && sub_esp_is_arg_alloc(block, index) {
                                        local_pushed_bytes =
                                            local_pushed_bytes.saturating_add(b as u16);
                                    }
                                }
                                _ => {
                                    uncleaned_cdecl = false;
                                    local_pushed_bytes = 0;
                                }
                            }
                        }
                    }
                    continue;
                }
            };
            let next = instruction
                .address
                .wrapping_add(u64::from(instruction.size));
            if matches!(target, ControlTarget::Direct { address } if *address == next) {
                // A call to the next instruction pushes its address: it is
                // no call, and stays as it is.
                local_pushed_bytes = local_pushed_bytes.saturating_add(4);
                continue;
            }
            let raw_cleanup = caller_cleanup(graph, block, index);
            let cleanup = match raw_cleanup {
                Some(bytes)
                    if uncleaned_cdecl && local_pushed_bytes > 0 && local_pushed_bytes < bytes =>
                {
                    Some(local_pushed_bytes)
                }
                other => other,
            };
            let returns = index + 1 < block.instructions.len() || !block.successors.is_empty();
            // A frame helper no convention describes (stack delta unproven):
            // its effect is composed from its code instead.
            let straight = match target {
                ControlTarget::Direct { address } if record.pe_import.is_none() => callees
                    .get(address)
                    .filter(|callee| !callee.probe && callee.pops.is_err())
                    .and_then(|callee| callee.straight.clone())
                    .map(|code| (*address, code)),
                _ => None,
            };
            if let ControlTarget::Direct { address } = target
                && record.pe_import.is_none()
                && callees
                    .get(address)
                    .is_some_and(|callee| matches!(&callee.pops, Err(r) if r == "no-return"))
            {
                noreturn_calls.insert(record.address);
            } else if let Some(import) = &record.pe_import
                && noreturn_import(&import.target)
            {
                noreturn_calls.insert(record.address);
            }
            let decision = match straight {
                Some((entry, code)) if returns => Ok(Decision::Inline(entry, code)),
                _ => decide(target, record, &callees, cleanup, returns).map(Decision::Call),
            };
            if matches!(decision, Ok(Decision::Inline(..))) {
                pushed.insert(record.address, pushes_before(block, index));
            }
            match &decision {
                Ok(Decision::Call(c)) if c.callee_pops == 0 && raw_cleanup.is_none() => {
                    if local_pushed_bytes > 0 {
                        uncleaned_cdecl = true;
                    }
                    local_pushed_bytes = 0;
                }
                Err(_) if raw_cleanup.is_none() => {
                    if local_pushed_bytes > 0 {
                        uncleaned_cdecl = true;
                    }
                    local_pushed_bytes = 0;
                }
                _ => {
                    if raw_cleanup.is_some() {
                        uncleaned_cdecl = false;
                    }
                    local_pushed_bytes = 0;
                }
            }
            decisions.insert(record.address, decision);
        }
    }
    if decisions.is_empty() {
        return 0;
    }
    // Recover callee-clean (`__thiscall` / `__stdcall`) or 0-arg indirect call
    // and virtual tail-thunk stack deltas when no explicit post-call `add esp`
    // was present, then verify the result under the full stack-balance and
    // join-consistency walk.
    let inferred_indirect = infer_indirect_calls(graph, &callees, &mut decisions);
    // Follow the stack with the modeled calls: every return must find the
    // stack pointer at the return address, and joins must agree. A frame
    // helper's call is composed with what the walk knows at it.
    let run_verify = |decisions: &HashMap<u64, Result<Decision, String>>| {
        let mut composed: HashMap<u64, Result<Vec<Effect>, String>> = HashMap::new();
        let report = walk(
            ReadRule::Before025,
            graph,
            &mut |record, instruction, state| {
                if noreturn_calls.contains(&record.address) {
                    return CallStep::NoReturn;
                }
                match decisions.get(&record.address) {
                    Some(Ok(Decision::Call(call))) if call.kind == I386Kind::StackProbe => {
                        CallStep::Unknown
                    }
                    Some(Ok(Decision::Call(call))) => CallStep::Pops(i64::from(call.callee_pops)),
                    Some(Ok(Decision::Inline(entry, code))) => {
                        let site = inline::CallSite {
                            ebp: state.esp.zip(state.ebp).map(|(esp, ebp)| ebp - esp),
                            pushed: pushed.get(&record.address).cloned().unwrap_or_default(),
                        };
                        match inline::compose(
                            *entry,
                            code,
                            record.address,
                            record.size,
                            &site,
                            schema_version,
                        ) {
                            Ok((effects, esp, ebp)) => {
                                composed.insert(record.address, Ok(effects));
                                CallStep::Frame { esp, ebp }
                            }
                            Err(reason) => {
                                composed.insert(record.address, Err(reason));
                                CallStep::Unknown
                            }
                        }
                    }
                    None if instruction.op0_kind() == OpKind::NearBranch32
                        && instruction.near_branch_target() == instruction.next_ip() =>
                    {
                        CallStep::Pops(-4)
                    }
                    _ => CallStep::Unknown,
                }
            },
            &mut |_, _, _| {},
            &|_| false,
            None,
        );
        (report, composed)
    };
    let (mut report, mut composed) = run_verify(&decisions);
    let mut unbalanced = report
        .returns
        .values()
        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
    // If an inferred indirect call caused a join conflict or unbalanced return,
    // first check if a single residual return delta uniquely pins it; otherwise
    // revert the inferred indirect calls so proven direct calls stay intact.
    if !inferred_indirect.is_empty() && (report.conflict || unbalanced) {
        let mut fixed = false;
        if inferred_indirect.len() == 1 && !report.conflict {
            let addr = inferred_indirect[0].0;
            let deltas: Vec<i64> = report
                .returns
                .values()
                .filter_map(|&esp| esp.filter(|&d| d != 0))
                .collect();
            if !deltas.is_empty()
                && deltas.iter().all(|&d| d == deltas[0])
                && let Some(Ok(Decision::Call(call))) = decisions.get_mut(&addr)
            {
                let adjusted = i64::from(call.callee_pops) - deltas[0];
                if (0..=64).contains(&adjusted) && adjusted % 4 == 0 {
                    let prev = *call;
                    call.callee_pops = adjusted as u16;
                    call.stack_words = u8::try_from(adjusted / 4).ok();
                    if adjusted == 0 && call.kind == I386Kind::Stdcall {
                        call.kind = I386Kind::Cdecl;
                    }
                    let (retry_report, retry_composed) = run_verify(&decisions);
                    let retry_unbalanced = retry_report
                        .returns
                        .values()
                        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
                    if !retry_report.conflict && !retry_unbalanced {
                        report = retry_report;
                        composed = retry_composed;
                        unbalanced = false;
                        fixed = true;
                    } else if let Some(Ok(Decision::Call(c))) = decisions.get_mut(&addr) {
                        *c = prev;
                    }
                }
            }
        }
        if !fixed {
            // First try adjusting a single inferred call with `callee_pops > 0`
            // down to `callee_pops = 0` (e.g. an interleaved 0-arg virtual getter
            // whose preceding pushes belonged to an outer call). Only if that
            // does not balance, try reverting one ambiguous site to its original
            // error before falling back to reverting all inferred sites.
            if inferred_indirect.len() <= 24 {
                for (addr, _) in &inferred_indirect {
                    let prev = match decisions.get(addr) {
                        Some(Ok(Decision::Call(c))) if c.callee_pops > 0 => *c,
                        _ => continue,
                    };
                    let mut zeroed = prev;
                    zeroed.callee_pops = 0;
                    zeroed.stack_words = Some(0);
                    if zeroed.kind == I386Kind::Stdcall {
                        zeroed.kind = I386Kind::Cdecl;
                    }
                    decisions.insert(*addr, Ok(Decision::Call(zeroed)));
                    let (r, c) = run_verify(&decisions);
                    let u = r
                        .returns
                        .values()
                        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
                    if !r.conflict && !u {
                        report = r;
                        composed = c;
                        unbalanced = false;
                        fixed = true;
                        break;
                    }
                    decisions.insert(*addr, Ok(Decision::Call(prev)));
                }
            }
            if !fixed && inferred_indirect.len() <= 24 {
                for (addr, orig_err) in &inferred_indirect {
                    let backup = decisions.get(addr).cloned();
                    decisions.insert(*addr, Err(orig_err.clone()));
                    let (r, c) = run_verify(&decisions);
                    let u = r
                        .returns
                        .values()
                        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
                    if !r.conflict && !u {
                        report = r;
                        composed = c;
                        unbalanced = false;
                        fixed = true;
                        break;
                    }
                    if let Some(b) = backup {
                        decisions.insert(*addr, b);
                    }
                }
            }
            if !fixed {
                for (addr, orig_err) in inferred_indirect {
                    decisions.insert(addr, Err(orig_err));
                }
                let (retry_report, retry_composed) = run_verify(&decisions);
                report = retry_report;
                composed = retry_composed;
                unbalanced = report
                    .returns
                    .values()
                    .any(|esp| matches!(esp, Some(esp) if *esp != 0));
            }
        }
    }
    let failure = if report.conflict {
        Some("the stack depth disagrees where paths join under the modeled calls")
    } else if unbalanced {
        Some(
            "a return does not find the stack pointer at the return address under the modeled calls",
        )
    } else {
        None
    };
    let mut exact = 0;
    for lifted in blocks.iter_mut() {
        for instruction in &mut lifted.instructions {
            let Some(decision) = decisions.get(&instruction.address) else {
                continue;
            };
            let [Effect::Call { target }, Effect::Opaque { .. }] = instruction.effects.as_slice()
            else {
                continue;
            };
            let target = target.clone();
            instruction.effects = match (decision, failure) {
                (Ok(_), Some(failure)) => vec![Effect::Call { target }, unmodeled(failure)],
                (Err(reason), _) => vec![Effect::Call { target }, unmodeled(reason.clone())],
                (Ok(Decision::Call(call)), None) => modeled(target, *call),
                (Ok(Decision::Inline(entry, _)), None) => {
                    match composed.get(&instruction.address) {
                        Some(Ok(effects)) => {
                            instruction.status = LiftStatus::Exact;
                            exact += 1;
                            effects.clone()
                        }
                        Some(Err(reason)) => vec![
                            Effect::Call { target },
                            unmodeled(format!(
                                "the frame helper 0x{entry:x} cannot be composed: {reason}"
                            )),
                        ],
                        None => vec![
                            Effect::Call { target },
                            unmodeled(format!("the frame helper 0x{entry:x} is not reached")),
                        ],
                    }
                }
            };
        }
    }
    exact
}

/// How one call is modeled.
#[derive(Debug, Clone)]
enum Decision {
    Call(I386Call),
    /// A frame helper at this entry, with its code, composed exactly.
    Inline(u64, Vec<u8>),
}

/// Whether a block begins with a fresh `push ebp; mov ebp, esp` prologue
/// (typical of a tail-followed callee inside the same CFG).
fn starts_with_ebp_prologue(block: &crate::analysis::Block) -> bool {
    let Some(first) = block.instructions.first().and_then(decode) else {
        return false;
    };
    let Some(second) = block.instructions.get(1).and_then(decode) else {
        return false;
    };
    first.code() == Code::Push_r32
        && first.op0_register() == Register::EBP
        && second.mnemonic() == Mnemonic::Mov
        && second.op0_kind() == OpKind::Register
        && second.op0_register() == Register::EBP
        && second.op1_kind() == OpKind::Register
        && second.op1_register() == Register::ESP
}

/// Whether `sub esp, N` at `index` in `block` allocates outgoing call-argument
/// space (e.g. `sub esp, 8; fstp qword ptr [esp]; call` or `sub esp, 54h; mov ecx, esp; call`)
/// rather than a local stack frame (`sub esp, 10h; push edi`).
fn sub_esp_is_arg_alloc(block: &crate::analysis::Block, index: usize) -> bool {
    let mut saw_esp_use = false;
    for later in &block.instructions[index + 1..] {
        let Some(next) = decode(later) else { break };
        match next.flow_control() {
            FlowControl::Call | FlowControl::IndirectCall => return saw_esp_use,
            FlowControl::Return
            | FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch => return false,
            _ => {}
        }
        // Writing through `[esp + ...]` or taking `esp` as a pointer (`mov reg, esp` / `lea reg, [esp...]`).
        if next.op_count() > 0
            && next.op0_kind() == OpKind::Memory
            && next.memory_base() == Register::ESP
        {
            saw_esp_use = true;
        } else if next.mnemonic() == Mnemonic::Mov
            && next.op_count() >= 2
            && next.op0_kind() == OpKind::Register
            && next.op1_kind() == OpKind::Register
            && next.op1_register() == Register::ESP
            && !matches!(next.op0_register(), Register::EBP | Register::EBX)
        {
            saw_esp_use = true;
        } else if next.mnemonic() == Mnemonic::Lea
            && next.op_count() >= 2
            && next.op1_kind() == OpKind::Memory
            && next.memory_base() == Register::ESP
        {
            saw_esp_use = true;
        }
    }
    false
}

/// Net outgoing stack bytes needed by subsequent ALREADY-KNOWN `callee_pops > 0`
/// calls in the same block beyond the pushes occurring between `index` and
/// those calls. Handles MSVC's right-to-left evaluation of `obj->Get()->Foo(a, b)`
/// (`push b; push a; call vgetter; mov ecx, eax; call Foo_ret8`), preventing the
/// 0-arg virtual getter from stealing `Foo`'s pushed arguments.
fn subsequent_known_call_deficit(
    block: &crate::analysis::Block,
    index: usize,
    decisions: &HashMap<u64, Result<Decision, String>>,
    unresolved: &HashMap<u64, String>,
) -> i64 {
    let mut added_pushes: i64 = 0;
    let mut max_deficit: i64 = 0;
    let mut cum_pops: i64 = 0;
    for (offset, later) in block.instructions[index + 1..].iter().enumerate() {
        let Some(next) = decode(later) else { break };
        match next.flow_control() {
            FlowControl::Return
            | FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch => break,
            FlowControl::Call | FlowControl::IndirectCall => {
                if unresolved.contains_key(&later.address) {
                    break;
                }
                match decisions.get(&later.address) {
                    Some(Ok(Decision::Call(c))) if c.callee_pops > 0 => {
                        cum_pops += i64::from(c.callee_pops);
                        let deficit = cum_pops - added_pushes;
                        if deficit > max_deficit {
                            max_deficit = deficit;
                        }
                    }
                    _ => break,
                }
                continue;
            }
            _ => {}
        }
        let sp_inc = i64::from(next.stack_pointer_increment());
        if sp_inc < 0 {
            added_pushes += -sp_inc;
        } else if sp_inc > 0 {
            break;
        } else if next.op_count() > 0
            && next.op0_kind() == OpKind::Register
            && next.op0_register() == Register::ESP
        {
            match (next.mnemonic(), next.op1_kind()) {
                (Mnemonic::Sub, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                    let b = i64::from(next.immediate(1) as i32);
                    if b > 0 && b <= 64 && sub_esp_is_arg_alloc(block, index + 1 + offset) {
                        added_pushes += b;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
    max_deficit
}

/// Infer callee-clean (`__thiscall` / `__stdcall`) or 0-arg stack deltas for
/// indirect calls and direct virtual tail-call thunks that had no explicit
/// post-call `add esp, N`. Returns `(call_address, original_error)` pairs so
/// the caller can verify them globally under `walk()` and safely revert on any
/// conflict.
fn infer_indirect_calls(
    graph: &FunctionGraph,
    callees: &HashMap<u64, CalleeStack>,
    decisions: &mut HashMap<u64, Result<Decision, String>>,
) -> Vec<(u64, String)> {
    let mut unresolved: HashMap<u64, String> = HashMap::new();
    for (&addr, res) in decisions.iter() {
        if let Err(msg) = res
            && (msg == "an indirect call with no evidence of who removes its arguments"
                || msg.ends_with("returns are not understood (tail)")
                || msg.ends_with("returns are not understood (depth-unknown)"))
        {
            unresolved.insert(addr, msg.clone());
        }
    }
    if unresolved.is_empty() {
        return Vec::new();
    }
    // Find which callee-saved registers are restored with `pop` before a return
    // so we never mistake prologue register saves for call argument pushes.
    let mut popped_saved: u8 = 0;
    for block in &graph.blocks {
        for record in &block.instructions {
            if let Some(insn) = decode(record)
                && insn.code() == Code::Pop_r32
                && let Some(idx) = index_of(insn.op0_register())
                && matches!(idx, 3 | 5 | 6 | 7)
            {
                popped_saved |= 1 << idx;
            }
        }
    }

    // Pre-scan the entry block's leading prologue to know which callee-saved
    // registers (`ebx`/`esi`/`edi`) were ALREADY pushed at entry.
    let mut entry_saved: u8 = 0;
    if let Some(entry_block) = graph.blocks.iter().find(|b| b.start == graph.entry) {
        for record in entry_block.instructions.iter().take(12) {
            let Some(insn) = decode(record) else { break };
            if insn.code() == Code::Push_r32
                && let Some(idx) = index_of(insn.op0_register())
                && matches!(idx, 3 | 6 | 7)
                && (popped_saved & (1 << idx)) != 0
            {
                entry_saved |= 1 << idx;
                continue;
            }
            if matches!(
                insn.flow_control(),
                FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::Return
                    | FlowControl::ConditionalBranch
                    | FlowControl::UnconditionalBranch
                    | FlowControl::IndirectBranch
            ) {
                break;
            }
        }
    }

    // Propagate pending outgoing argument bytes AND saved callee-register masks
    // across block edges via a forward CFG worklist so:
    // 1. Ternary/branch argument pushes arrive with their exact byte count.
    // 2. Deferred callee-saved pushes (`push ebx/esi/edi` in a non-entry block)
    //    are recorded once on the path from entry, so later argument pushes of
    //    those registers in successor/loop blocks are counted accurately.
    let block_index: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.start, i))
        .collect();
    let mut block_in_pending: Vec<Option<i64>> = vec![None; graph.blocks.len()];
    let mut block_in_conflict: Vec<bool> = vec![false; graph.blocks.len()];
    let mut block_in_ecx: Vec<bool> = vec![false; graph.blocks.len()];
    let mut block_in_saved: Vec<Option<u8>> = vec![None; graph.blocks.len()];
    if let Some(&e_idx) = block_index.get(&graph.entry) {
        block_in_pending[e_idx] = Some(0);
        block_in_saved[e_idx] = Some(0);
        let mut work = vec![e_idx];
        let mut budget = graph.blocks.len().saturating_mul(12).max(96);
        while let Some(b_idx) = work.pop() {
            if budget == 0 {
                break;
            }
            budget -= 1;
            let block = &graph.blocks[b_idx];
            let is_entry = block.start == graph.entry;
            let is_block_prologue = !is_entry && starts_with_ebp_prologue(block);
            let mut pending = if block_in_conflict[b_idx] {
                0
            } else {
                block_in_pending[b_idx].unwrap_or(0)
            };
            let mut in_pro = is_entry || is_block_prologue;
            let mut has_ebp_frame = false;
            let mut saved = if is_entry {
                0
            } else {
                block_in_saved[b_idx].unwrap_or(entry_saved)
            };
            let mut ecx_set = block_in_ecx[b_idx];
            for (index, record) in block.instructions.iter().enumerate() {
                let Some(insn) = decode(record) else {
                    pending = 0;
                    in_pro = false;
                    ecx_set = false;
                    continue;
                };
                let mnem = insn.mnemonic();
                if in_pro {
                    let is_pro_push = insn.code() == Code::Push_r32
                        && index_of(insn.op0_register()).is_some_and(|idx| {
                            idx == 5
                                || (matches!(idx, 3 | 6 | 7)
                                    && (popped_saved & (1 << idx)) != 0
                                    && (saved & (1 << idx)) == 0)
                        });
                    if is_pro_push {
                        if let Some(idx) = index_of(insn.op0_register()) {
                            saved |= 1 << idx;
                        }
                        continue;
                    }
                    if has_ebp_frame
                        && insn.code() == Code::Push_r32
                        && matches!(
                            insn.op0_register(),
                            Register::EAX | Register::ECX | Register::EDX
                        )
                    {
                        continue;
                    }
                    let is_frame = matches!(
                        (mnem, insn.op0_kind(), insn.op0_register()),
                        (
                            Mnemonic::Mov,
                            OpKind::Register,
                            Register::EBP | Register::EBX
                        ) | (
                            Mnemonic::Sub | Mnemonic::And | Mnemonic::Add,
                            OpKind::Register,
                            Register::ESP
                        )
                    ) || (mnem == Mnemonic::Mov
                        && insn.op0_kind() == OpKind::Register
                        && insn.op1_kind() == OpKind::Register
                        && insn.op0_register() == insn.op1_register())
                        || (mnem == Mnemonic::Mov
                            && insn.op0_kind() == OpKind::Register
                            && matches!(
                                insn.op0_register(),
                                Register::ESI | Register::EDI | Register::EBX
                            )
                            && insn.op1_kind() == OpKind::Register
                            && insn.op1_register() == Register::ECX);
                    if is_frame {
                        if mnem == Mnemonic::Mov
                            && insn.op0_register() == Register::EBP
                            && insn.op1_kind() == OpKind::Register
                            && insn.op1_register() == Register::ESP
                        {
                            has_ebp_frame = true;
                        }
                        continue;
                    }
                    in_pro = false;
                }
                if matches!(
                    insn.flow_control(),
                    FlowControl::Call | FlowControl::IndirectCall
                ) {
                    if unresolved.contains_key(&record.address) {
                        let deficit =
                            subsequent_known_call_deficit(block, index, decisions, &unresolved);
                        pending = deficit.min(pending);
                    } else if let Some(Ok(Decision::Call(c))) = decisions.get(&record.address) {
                        if c.callee_pops > 0 {
                            pending = (pending - i64::from(c.callee_pops)).max(0);
                        } else if c.stack_words != Some(0) {
                            pending = 0;
                        }
                    } else {
                        pending = 0;
                    }
                    ecx_set = false;
                    continue;
                }
                if insn.op_count() > 0
                    && insn.op0_kind() == OpKind::Register
                    && insn.op0_register() == Register::ECX
                    && matches!(
                        mnem,
                        Mnemonic::Mov | Mnemonic::Lea | Mnemonic::Xor | Mnemonic::Pop
                    )
                {
                    ecx_set = true;
                }
                let sp_inc = i64::from(insn.stack_pointer_increment());
                if sp_inc < 0 {
                    let is_save = insn.code() == Code::Push_r32
                        && index_of(insn.op0_register()).is_some_and(|idx| {
                            matches!(idx, 3 | 6 | 7)
                                && (popped_saved & (1 << idx)) != 0
                                && (saved & (1 << idx)) == 0
                        });
                    if is_save {
                        if let Some(idx) = index_of(insn.op0_register()) {
                            saved |= 1 << idx;
                        }
                    } else {
                        pending += -sp_inc;
                    }
                } else if sp_inc > 0 {
                    if insn.code() == Code::Pop_r32
                        && let Some(idx) = index_of(insn.op0_register())
                        && matches!(idx, 3 | 6 | 7)
                    {
                        saved &= !(1 << idx);
                    }
                    pending = (pending - sp_inc).max(0);
                } else if insn.op_count() > 0
                    && insn.op0_kind() == OpKind::Register
                    && insn.op0_register() == Register::ESP
                {
                    match (mnem, insn.op1_kind()) {
                        (Mnemonic::Add, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                            pending = (pending - i64::from(insn.immediate(1) as i32)).max(0);
                        }
                        (Mnemonic::Sub, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                            let bytes = i64::from(insn.immediate(1) as i32);
                            if bytes > 0 && bytes <= 64 && sub_esp_is_arg_alloc(block, index) {
                                pending += bytes;
                            }
                        }
                        _ => pending = 0,
                    }
                }
            }
            for &succ in &block.successors {
                let Some(&s_idx) = block_index.get(&succ) else {
                    continue;
                };
                let mut changed = false;
                let merged_saved = match block_in_saved[s_idx] {
                    None => saved,
                    Some(prev) => prev & saved,
                };
                if block_in_saved[s_idx] != Some(merged_saved) {
                    block_in_saved[s_idx] = Some(merged_saved);
                    changed = true;
                }
                if !block_in_conflict[s_idx] {
                    let p_changed = match block_in_pending[s_idx] {
                        None => {
                            block_in_pending[s_idx] = Some(pending);
                            block_in_ecx[s_idx] = ecx_set;
                            true
                        }
                        Some(prev) if prev == pending => {
                            let new_ecx = block_in_ecx[s_idx] || ecx_set;
                            let c = new_ecx != block_in_ecx[s_idx];
                            block_in_ecx[s_idx] = new_ecx;
                            c
                        }
                        Some(_) => {
                            block_in_conflict[s_idx] = true;
                            block_in_pending[s_idx] = Some(0);
                            true
                        }
                    };
                    changed |= p_changed;
                }
                if changed {
                    work.push(s_idx);
                }
            }
        }
    }

    let mut updated = Vec::new();
    for (b_idx, block) in graph.blocks.iter().enumerate() {
        let is_entry = block.start == graph.entry;
        let is_block_prologue = !is_entry && starts_with_ebp_prologue(block);
        // Track pending argument push bytes since the last steady point
        // (seeded from CFG predecessors when they agree).
        let mut pending_push_bytes: i64 = if block_in_conflict[b_idx] {
            0
        } else {
            block_in_pending[b_idx].unwrap_or(0)
        };
        let mut in_prologue = is_entry || is_block_prologue;
        let mut has_ebp_frame = false;
        let mut saved_seen: u8 = if is_entry {
            0
        } else {
            block_in_saved[b_idx].unwrap_or(entry_saved)
        };
        let mut ecx_loaded_since_steady = block_in_ecx[b_idx];

        for (index, record) in block.instructions.iter().enumerate() {
            let Some(insn) = decode(record) else {
                pending_push_bytes = 0;
                in_prologue = false;
                ecx_loaded_since_steady = false;
                continue;
            };
            let mnem = insn.mnemonic();
            // Skip prologue frame setup and callee-saved register pushes at the
            // start of the entry block (or a tail-inlined callee prologue).
            if in_prologue {
                let is_pro_push = insn.code() == Code::Push_r32
                    && index_of(insn.op0_register()).is_some_and(|idx| {
                        idx == 5
                            || (matches!(idx, 3 | 6 | 7)
                                && (popped_saved & (1 << idx)) != 0
                                && (saved_seen & (1 << idx)) == 0)
                    });
                if is_pro_push {
                    if let Some(idx) = index_of(insn.op0_register()) {
                        saved_seen |= 1 << idx;
                    }
                    continue;
                }
                if has_ebp_frame
                    && insn.code() == Code::Push_r32
                    && matches!(
                        insn.op0_register(),
                        Register::EAX | Register::ECX | Register::EDX
                    )
                {
                    continue;
                }
                let is_frame = matches!(
                    (mnem, insn.op0_kind(), insn.op0_register()),
                    (
                        Mnemonic::Mov,
                        OpKind::Register,
                        Register::EBP | Register::EBX
                    ) | (
                        Mnemonic::Sub | Mnemonic::And | Mnemonic::Add,
                        OpKind::Register,
                        Register::ESP
                    )
                ) || (mnem == Mnemonic::Mov
                    && insn.op0_kind() == OpKind::Register
                    && insn.op1_kind() == OpKind::Register
                    && insn.op0_register() == insn.op1_register())
                    || (mnem == Mnemonic::Mov
                        && insn.op0_kind() == OpKind::Register
                        && matches!(
                            insn.op0_register(),
                            Register::ESI | Register::EDI | Register::EBX
                        )
                        && insn.op1_kind() == OpKind::Register
                        && insn.op1_register() == Register::ECX);
                if is_frame {
                    if mnem == Mnemonic::Mov
                        && insn.op0_register() == Register::EBP
                        && insn.op1_kind() == OpKind::Register
                        && insn.op1_register() == Register::ESP
                    {
                        has_ebp_frame = true;
                    }
                    continue;
                }
                in_prologue = false;
            }

            if matches!(
                insn.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                if let Some(orig_err) = unresolved.get(&record.address).cloned() {
                    // Preserve known register inputs when inferring a direct
                    // tail-call forwarding thunk (`callee.ecx` / `callee.edx`).
                    let direct_callee = (insn.op0_kind() == OpKind::NearBranch32)
                        .then(|| insn.near_branch_target())
                        .and_then(|t| callees.get(&t));
                    let known_ecx = direct_callee.is_some_and(|c| c.ecx);
                    let known_edx = direct_callee.is_some_and(|c| c.edx);
                    let use_ecx = known_ecx || ecx_loaded_since_steady;

                    // Check for a deferred `add esp, M` within the next few
                    // non-call instructions in this block (MSVC sometimes moves
                    // `eax` or tests a flag before cleaning up a cdecl call).
                    let mut deferred_cleanup: Option<u16> = None;
                    for later in block.instructions[index + 1..].iter().take(4) {
                        let Some(next) = decode(later) else { break };
                        if matches!(
                            next.flow_control(),
                            FlowControl::Call
                                | FlowControl::IndirectCall
                                | FlowControl::Return
                                | FlowControl::ConditionalBranch
                                | FlowControl::UnconditionalBranch
                                | FlowControl::IndirectBranch
                        ) {
                            break;
                        }
                        if next.mnemonic() == Mnemonic::Push {
                            break;
                        }
                        if next.mnemonic() == Mnemonic::Add
                            && next.op0_kind() == OpKind::Register
                            && next.op0_register() == Register::ESP
                            && matches!(
                                next.op1_kind(),
                                OpKind::Immediate8to32 | OpKind::Immediate32
                            )
                        {
                            let bytes = next.immediate(1) as i32;
                            if bytes > 0 && bytes % 4 == 0 {
                                deferred_cleanup = Some(bytes as u16);
                            }
                            break;
                        }
                    }

                    let deficit =
                        subsequent_known_call_deficit(block, index, decisions, &unresolved);
                    let own_pending = (pending_push_bytes - deficit).max(0);
                    let kind_for_inferred = |pops: u16| match (use_ecx, known_edx) {
                        (true, true) | (false, true) => I386Kind::Fastcall,
                        (true, false) => I386Kind::Thiscall,
                        (false, false) if pops > 0 => I386Kind::Stdcall,
                        (false, false) => I386Kind::Cdecl,
                    };

                    let call = if let Some(clean) = deferred_cleanup {
                        let words = u8::try_from(clean / 4).ok();
                        I386Call {
                            kind: kind_for_inferred(0),
                            callee_pops: 0,
                            stack_words: words,
                            basis: I386Basis::CallerCleanup,
                            reads: None,
                            edx_alone: false,
                            extra_regs: 0,
                            kept_regs: 0,
                        }
                    } else if own_pending >= 0 && own_pending % 4 == 0 && own_pending <= 64 {
                        let pops = own_pending as u16;
                        let words = u8::try_from(pops / 4).ok();
                        I386Call {
                            kind: kind_for_inferred(pops),
                            callee_pops: pops,
                            stack_words: words,
                            basis: I386Basis::CallerCleanup,
                            reads: None,
                            edx_alone: false,
                            extra_regs: 0,
                            kept_regs: 0,
                        }
                    } else {
                        pending_push_bytes = 0;
                        ecx_loaded_since_steady = false;
                        continue;
                    };
                    decisions.insert(record.address, Ok(Decision::Call(call)));
                    updated.push((record.address, orig_err));
                    pending_push_bytes = deficit.min(pending_push_bytes);
                    ecx_loaded_since_steady = false;
                    continue;
                }
                // Any other call consumes its pushed arguments; a known
                // 0-stack-argument call (`__thiscall` getter, etc.) leaves any
                // outer-call pushes on the stack intact.
                match decisions.get(&record.address) {
                    Some(Ok(Decision::Call(c))) if c.callee_pops > 0 => {
                        pending_push_bytes = (pending_push_bytes - i64::from(c.callee_pops)).max(0);
                    }
                    Some(Ok(Decision::Call(c))) if c.stack_words == Some(0) => {}
                    _ => {
                        pending_push_bytes = 0;
                    }
                }
                ecx_loaded_since_steady = false;
                continue;
            }

            if insn.op_count() > 0
                && insn.op0_kind() == OpKind::Register
                && insn.op0_register() == Register::ECX
                && matches!(
                    mnem,
                    Mnemonic::Mov | Mnemonic::Lea | Mnemonic::Xor | Mnemonic::Pop
                )
            {
                ecx_loaded_since_steady = true;
            }

            let sp_inc = i64::from(insn.stack_pointer_increment());
            if sp_inc < 0 {
                // Skip deferred callee-saved register saves (`push ebx/esi/edi`
                // in a non-entry block matched by a `pop` before return).
                let is_deferred_save = insn.code() == Code::Push_r32
                    && index_of(insn.op0_register()).is_some_and(|idx| {
                        matches!(idx, 3 | 6 | 7)
                            && (popped_saved & (1 << idx)) != 0
                            && (saved_seen & (1 << idx)) == 0
                    });
                if is_deferred_save {
                    if let Some(idx) = index_of(insn.op0_register()) {
                        saved_seen |= 1 << idx;
                    }
                } else {
                    // `push ...` adds `-sp_inc` argument bytes.
                    pending_push_bytes += -sp_inc;
                }
            } else if sp_inc > 0 {
                if insn.code() == Code::Pop_r32
                    && let Some(idx) = index_of(insn.op0_register())
                    && matches!(idx, 3 | 6 | 7)
                {
                    saved_seen &= !(1 << idx);
                }
                pending_push_bytes = (pending_push_bytes - sp_inc).max(0);
            } else if insn.op_count() > 0
                && insn.op0_kind() == OpKind::Register
                && insn.op0_register() == Register::ESP
            {
                match (mnem, insn.op1_kind()) {
                    (Mnemonic::Add, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                        let bytes = i64::from(insn.immediate(1) as i32);
                        pending_push_bytes = (pending_push_bytes - bytes).max(0);
                    }
                    (Mnemonic::Sub, OpKind::Immediate8to32 | OpKind::Immediate32) => {
                        // Stack-slot argument passing (`sub esp, N; mov [esp], ...` / `fstp [esp]`).
                        let bytes = i64::from(insn.immediate(1) as i32);
                        if bytes > 0 && bytes <= 64 && sub_esp_is_arg_alloc(block, index) {
                            pending_push_bytes += bytes;
                        }
                    }
                    _ => {
                        pending_push_bytes = 0;
                    }
                }
            }
        }
    }
    updated
}

/// The constants the `push imm` instructions before the call at `index`
/// leave at the call's stack pointer, by offset from it. Non-stack-modifying
/// instructions such as `mov eax, offset __ehhandler` (MSVC `__EH_prolog3`)
/// are skipped while walking backwards within the same block.
fn pushes_before(block: &crate::analysis::Block, index: usize) -> Vec<(i64, u32)> {
    let mut pushed = Vec::new();
    let mut offset = 0;
    for record in block.instructions[..index].iter().rev().take(16) {
        let Some(instruction) = decode(record) else {
            break;
        };
        if matches!(instruction.code(), Code::Pushd_imm32 | Code::Pushd_imm8) {
            pushed.push((offset, instruction.immediate(0) as u32));
            offset += 4;
            continue;
        }
        if matches!(
            instruction.flow_control(),
            FlowControl::Call
                | FlowControl::IndirectCall
                | FlowControl::Return
                | FlowControl::ConditionalBranch
                | FlowControl::UnconditionalBranch
                | FlowControl::IndirectBranch
        ) {
            break;
        }
        let sp_inc = i64::from(instruction.stack_pointer_increment());
        if sp_inc < 0 {
            // Non-immediate push: advance offset past its slot and keep scanning.
            offset += -sp_inc;
            continue;
        }
        if sp_inc > 0 {
            break;
        }
        // Stop if the instruction modifies ESP directly.
        if instruction.op_count() > 0
            && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register() == Register::ESP
            && !matches!(instruction.mnemonic(), Mnemonic::Cmp | Mnemonic::Test)
        {
            break;
        }
    }
    pushed
}

/// The effects of a modeled call.
fn modeled(target: ControlTarget, call: I386Call) -> Vec<Effect> {
    let mut effects = vec![Effect::AbiCall {
        target,
        convention: CallConvention::I386(call),
        link_address: None,
        go_evidence: None,
    }];
    let esp = || Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    let read = |location: Location| Value::Read {
        location: Box::new(location),
    };
    if call.kind == I386Kind::StackProbe {
        let eax = Location::Register {
            slice: RegisterSlice {
                root: "eax".into(),
                low_bit: 0,
                bits: 32,
            },
        };
        effects.push(Effect::Write {
            destination: esp(),
            value: Value::Binary {
                op: BinaryOp::Subtract,
                left: Box::new(read(esp())),
                right: Box::new(read(eax)),
                bits: 32,
            },
            zero_extend_upper: false,
        });
    } else if call.callee_pops > 0 {
        effects.push(stack_pop(call.callee_pops));
    }
    effects
}

/// `esp = esp + bytes`: the bytes a callee removes from the stack.
pub(crate) fn stack_pop(bytes: u16) -> Effect {
    let esp = Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    Effect::Write {
        destination: esp.clone(),
        value: Value::Binary {
            op: BinaryOp::Add,
            left: Box::new(Value::Read {
                location: Box::new(esp),
            }),
            right: Box::new(Value::Constant {
                value: u64::from(bytes),
                bits: 32,
            }),
            bits: 32,
        },
        zero_extend_upper: false,
    }
}

/// Whether an effect is one [`modeled`] adds after a call: the stack
/// pointer moved by a constant or, after a stack probe, down by EAX.
pub(crate) fn is_stack_adjustment(effect: &Effect) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            },
        zero_extend_upper: false,
    } = effect
    else {
        return false;
    };
    let is = |value: &Value, root: &str| {
        matches!(value, Value::Read { location } if matches!(location.as_ref(),
            Location::Register { slice } if slice.root == root && slice.low_bit == 0 && slice.bits == 32))
    };
    slice.root == "esp"
        && slice.low_bit == 0
        && slice.bits == 32
        && is(left, "esp")
        && match op {
            BinaryOp::Add => matches!(right.as_ref(), Value::Constant { bits: 32, .. }),
            BinaryOp::Subtract => is(right, "eax"),
            _ => false,
        }
}

/// The bytes the caller removes from the stack right after the call:
/// `add esp, N`, `lea esp, [esp+N]`, or one or two `pop` of a volatile
/// register. The next instruction is the one after the call in its block,
/// or the first of its only successor.
fn caller_cleanup(
    graph: &FunctionGraph,
    block: &crate::analysis::Block,
    index: usize,
) -> Option<u16> {
    let following: Vec<&InstructionRecord> = if index + 1 < block.instructions.len() {
        block.instructions[index + 1..].iter().take(6).collect()
    } else {
        match block.successors.as_slice() {
            [next] => graph
                .blocks
                .iter()
                .find(|other| other.start == *next)
                .map(|other| other.instructions.iter().take(6).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    };
    let first = decode(following.first()?)?;
    let is_pop_volatile = |instruction: &Instruction| {
        instruction.code() == Code::Pop_r32
            && matches!(
                instruction.op0_register(),
                Register::ECX | Register::EDX | Register::EAX
            )
    };
    if is_pop_volatile(&first) {
        // `pop ecx` removes one argument; a second pop right after a second.
        let second = following.get(1).and_then(|record| decode(record));
        return Some(if second.as_ref().is_some_and(is_pop_volatile) {
            8
        } else {
            4
        });
    }
    // Scan up to 6 non-call, non-push, non-branch instructions after the call
    // for `add esp, N` or `lea esp, [esp + N]`: MSVC frequently schedules 1..4
    // register moves (`mov esi, eax; mov ecx, [edi+14h]`) before cleaning up
    // a `__cdecl` call.
    for record in &following {
        let Some(insn) = decode(record) else {
            break;
        };
        match (insn.mnemonic(), insn.op0_kind(), insn.op0_register()) {
            (Mnemonic::Add, OpKind::Register, Register::ESP)
                if matches!(
                    insn.op1_kind(),
                    OpKind::Immediate8to32 | OpKind::Immediate32
                ) =>
            {
                let bytes = insn.immediate(1) as i32;
                return (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16);
            }
            (Mnemonic::Lea, OpKind::Register, Register::ESP)
                if insn.memory_base() == Register::ESP && insn.memory_index() == Register::None =>
            {
                let bytes = insn.memory_displacement32() as i32;
                return (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16);
            }
            _ => {}
        }
        if matches!(
            insn.flow_control(),
            FlowControl::Call
                | FlowControl::IndirectCall
                | FlowControl::Return
                | FlowControl::ConditionalBranch
                | FlowControl::UnconditionalBranch
                | FlowControl::IndirectBranch
        ) || insn.stack_pointer_increment() != 0
            || (insn.op_count() > 0
                && insn.op0_kind() == OpKind::Register
                && insn.op0_register() == Register::ESP)
        {
            break;
        }
    }
    None
}

/// The convention of one call, or why it is not fixed.
fn decide(
    target: &ControlTarget,
    record: &InstructionRecord,
    callees: &HashMap<u64, CalleeStack>,
    cleanup: Option<u16>,
    returns: bool,
) -> Result<I386Call, String> {
    let words = |bytes: u16| u8::try_from(bytes / 4).ok();
    // An import, from its name or prototype.
    if let Some(import) = &record.pe_import {
        let evidence = import_evidence(&import.target)?;
        if evidence.pops > 0 && cleanup.is_some_and(|bytes| bytes == evidence.pops) {
            return Err(format!(
                "the {} says the callee removes {} bytes, and the caller removes them too",
                evidence.basis.name(),
                evidence.pops
            ));
        }
        return Ok(I386Call {
            kind: evidence.kind,
            callee_pops: evidence.pops,
            stack_words: evidence.words,
            basis: evidence.basis,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        });
    }
    if let ControlTarget::Direct { address } = target {
        let Some(callee) = callees.get(address) else {
            return Err(format!("no evidence about the callee 0x{address:x}"));
        };
        if callee.probe {
            return Ok(I386Call {
                kind: I386Kind::StackProbe,
                callee_pops: 0,
                stack_words: Some(0),
                basis: I386Basis::CalleeCode,
                reads: None,
                edx_alone: false,
                extra_regs: 0,
                kept_regs: 0,
            });
        }
        // Extra non-standard entry registers (`eax` for MSVC CRT `__aullshr` /
        // `__allshl` / `__ftol2`, or `esi`/`edi`/`ebx`/`ebp` for LTCG custom
        // calling conventions). Whenever the callee's stack pop is known, pass
        // them explicitly instead of poisoning `esp` across the caller.
        let extra_regs = if callee.others != 0 {
            callee.others
        } else {
            callee.other.map_or(0, register_bit)
        };
        // A graph made before 0.2.5 has no word on what is read.
        let edx_alone = callee.reads.is_some() && callee.edx && !callee.ecx;
        let kind_for = |pops: u16| match (callee.ecx, callee.edx) {
            (true, true) => I386Kind::Fastcall,
            (true, false) => I386Kind::Thiscall,
            (false, true) => I386Kind::Fastcall,
            (false, false) if pops > 0 => I386Kind::Stdcall,
            (false, false) => I386Kind::Cdecl,
        };
        match &callee.pops {
            Ok(pops) => {
                let kind = kind_for(*pops);
                // Stack words: what the callee pops, or for a caller-clean
                // callee what it reads.
                let read = (!callee.escapes)
                    .then(|| words(callee.stack_read.div_ceil(4) * 4))
                    .flatten();
                let stack_words = if *pops > 0 {
                    words(*pops)
                } else if callee.restored {
                    // The caller's own cleanup says how many there are.
                    cleanup.and_then(words).or(read)
                } else {
                    read
                };
                return Ok(I386Call {
                    kind,
                    callee_pops: *pops,
                    stack_words,
                    basis: I386Basis::CalleeCode,
                    reads: callee.reads,
                    edx_alone,
                    extra_regs,
                    kept_regs: callee.kept_regs,
                });
            }
            Err(reason) if reason == "no-return" || !returns => {
                // A callee that never returns: what it pops is never seen.
                return Ok(I386Call {
                    kind: kind_for(0),
                    callee_pops: 0,
                    stack_words: (!callee.escapes)
                        .then(|| words(callee.stack_read.div_ceil(4) * 4))
                        .flatten(),
                    basis: I386Basis::CalleeCode,
                    reads: callee.reads,
                    edx_alone,
                    extra_regs,
                    kept_regs: 0,
                });
            }
            Err(reason) => {
                // A plain return and independently observed caller cleanup
                // describe the same stack effect. The caller's evidence
                // suffices unless the convention needs register arguments.
                let caller_cleanup = cleanup.filter(|_| !callee.ecx && !callee.edx);
                let use_cleanup = callee.caller_cleanup_first && caller_cleanup.is_some();
                if let Some(bytes) = callee.inferred_pops
                    && !use_cleanup
                {
                    // As for a decorated import, do not count the same
                    // cleanup twice, even if a frame reset would hide it.
                    if bytes > 0 && cleanup == Some(bytes) {
                        return Err(format!(
                            "the callee 0x{address:x}'s ret {bytes} (depth unproven) conflicts with caller cleanup"
                        ));
                    }
                    // Reads after an unknown call can be missing. For
                    // caller-clean returns only use the caller's evidence.
                    return Ok(I386Call {
                        kind: kind_for(bytes),
                        callee_pops: bytes,
                        stack_words: if bytes == 0 {
                            cleanup
                                .and_then(words)
                                .or_else(|| (callee.ecx || callee.edx).then_some(0))
                        } else {
                            words(bytes)
                        },
                        basis: I386Basis::CalleeReturns,
                        reads: callee.reads,
                        edx_alone,
                        extra_regs,
                        kept_regs: 0,
                    });
                }
                if let Some(bytes) = caller_cleanup {
                    return Ok(I386Call {
                        kind: I386Kind::Cdecl,
                        callee_pops: 0,
                        stack_words: words(bytes),
                        basis: I386Basis::CallerCleanup,
                        reads: callee.reads,
                        edx_alone,
                        extra_regs,
                        kept_regs: 0,
                    });
                }
                return Err(format!(
                    "the callee 0x{address:x}'s returns are not understood ({reason})"
                ));
            }
        }
    }
    // The load configuration's guard check: the target in ECX, nothing on
    // the stack.
    if let Some(slot) = decode(record).as_ref().and_then(absolute_slot)
        && callees.get(&slot).is_some_and(|callee| callee.guard)
    {
        return Ok(I386Call {
            kind: I386Kind::Thiscall,
            callee_pops: 0,
            stack_words: Some(0),
            basis: I386Basis::GuardCheck,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        });
    }
    if !returns {
        return Ok(I386Call {
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: None,
            basis: I386Basis::CallerCleanup,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        });
    }
    match cleanup {
        Some(bytes) => Ok(I386Call {
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: words(bytes),
            basis: I386Basis::CallerCleanup,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        }),
        None => Err("an indirect call with no evidence of who removes its arguments".to_owned()),
    }
}

/// The `// assumes:` text for the conventions of a function's calls when
/// the first is a 32-bit x86 one: each convention with its number of calls
/// and what fixed it, `i386_stdcall 3 (callee ret 2, import prototype 1),
/// i386_cdecl 1 (caller cleanup 1)`. `None` for any other first call, whose
/// line stays as it was.
pub(crate) fn header_conventions(
    conventions: impl Iterator<Item = Option<CallConvention>>,
) -> Option<String> {
    let mut first = true;
    // Kind, then basis, in order of first appearance, with counts.
    let mut kinds: Vec<(I386Kind, usize, Vec<(I386Basis, usize)>)> = Vec::new();
    for convention in conventions {
        let call = match convention {
            Some(CallConvention::I386(call)) => call,
            _ if first => return None,
            _ => continue,
        };
        first = false;
        // The name `@Foo@4` is a `__fastcall`'s, also where the call has the
        // kind that passes ECX alone, or no register (see `tail_convention`).
        let shown = match (call.kind, call.basis) {
            (I386Kind::Stdcall, _) => I386Kind::Stdcall,
            (_, I386Basis::Decoration) => I386Kind::Fastcall,
            (kind, _) => kind,
        };
        let position = match kinds.iter().position(|(kind, ..)| *kind == shown) {
            Some(position) => position,
            None => {
                kinds.push((shown, 0, Vec::new()));
                kinds.len() - 1
            }
        };
        let (_, count, bases) = &mut kinds[position];
        *count += 1;
        match bases.iter_mut().find(|(basis, _)| *basis == call.basis) {
            Some((_, count)) => *count += 1,
            None => bases.push((call.basis, 1)),
        }
    }
    if first {
        return None;
    }
    Some(
        kinds
            .iter()
            .map(|(kind, count, bases)| {
                let bases: Vec<String> = bases
                    .iter()
                    .map(|(basis, count)| format!("{} {count}", basis.name()))
                    .collect();
                format!("{} {count} ({})", kind.name(), bases.join(", "))
            })
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// The convention a PE i386 function's own interface is summarised under:
/// `__fastcall` or `__thiscall` when its entry reads ECX or EDX before
/// writing them, otherwise `__cdecl` or `__stdcall` after its own returns.
///
/// A function that reads ECX at entry takes it as `this` (`__thiscall`) or
/// as its first argument (`__fastcall`); one that reads EDX too takes both
/// as arguments. A body whose entry reads another register, which no 32-bit
/// convention passes, keeps the convention its returns show: the register
/// evidence is not enough to pick one, and guessing would put an argument
/// list on a function that does not have it. The frame pointer EBP is
/// excepted: a prologue helper may set it without this walk modelling the
/// helper's write.
///
/// Several layers ask for the convention of the function at hand; `known` keeps
/// the answer of the last one.
pub(crate) fn own_convention(
    rule: ReadRule,
    ir: &crate::ir::FunctionIr,
    known: &KnownConvention,
) -> CallConvention {
    let mut pops: Option<u16> = None;
    let mut mixed = false;
    for effect in ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
    {
        if let Effect::Return { stack_pop_bytes } = effect {
            match pops {
                Some(known) if known != *stack_pop_bytes => mixed = true,
                _ => pops = Some(*stack_pop_bytes),
            }
        }
    }
    let pops = if mixed { 0 } else { pops.unwrap_or(0) };
    let by_returns = if pops > 0 {
        I386Kind::Stdcall
    } else {
        I386Kind::Cdecl
    };
    let modeled = match rule {
        ReadRule::Before025 => Vec::new(),
        ReadRule::Outputs025 => modeled_calls(ir),
    };
    let from = AskedOf {
        rule,
        code: code_of(ir),
        pops,
        modeled,
    };
    if let Some(found) = known.of(&from) {
        return found;
    }
    let modeled = from.modeled.iter().copied().collect();
    let (kind, basis) = match entry_registers(rule, ir, &modeled) {
        Some((true, true)) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        Some((true, false)) => (I386Kind::Thiscall, I386Basis::OwnEntry),
        // EDX without ECX: the second register argument is read, as a
        // callee's summary reads it (see `decide`'s `kind_for`).
        Some((false, true)) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        Some((false, false)) | None => (by_returns, I386Basis::OwnReturns),
    };
    let found = CallConvention::I386(I386Call {
        kind,
        callee_pops: pops,
        stack_words: None,
        basis,
        reads: None,
        edx_alone: false,
        extra_regs: 0,
        kept_regs: 0,
    });
    known.keep(from, found);
    found
}

/// The last answer of [`own_convention`] about one graph, for the next layer
/// that asks.
#[derive(Debug, Default)]
pub(crate) struct KnownConvention(std::sync::Mutex<Option<(AskedOf, CallConvention)>>);

/// All that [`own_convention`] reads of a lift.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AskedOf {
    rule: ReadRule,
    code: u64,
    pops: u16,
    modeled: Vec<(u64, Takes)>,
}

impl KnownConvention {
    fn held(&self) -> std::sync::MutexGuard<'_, Option<(AskedOf, CallConvention)>> {
        self.0.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn of(&self, from: &AskedOf) -> Option<CallConvention> {
        let held = self.held();
        held.as_ref()
            .filter(|(known, _)| known == from)
            .map(|(_, found)| *found)
    }

    fn keep(&self, from: AskedOf, found: CallConvention) {
        *self.held() = Some((from, found));
    }
}

impl Clone for KnownConvention {
    fn clone(&self) -> Self {
        Self(std::sync::Mutex::new(self.held().clone()))
    }
}

/// A number for the instructions of `ir` and the ways between them. It tells
/// lifts of one graph apart, whose bytes are the same at the same address, so
/// where the blocks begin and end and a plain mix of the words do: it is asked
/// for more often than the answer it stands for is worked out.
fn code_of(ir: &crate::ir::FunctionIr) -> u64 {
    let mut code = 0_u64;
    let mut add = |word: u64| {
        code = (code.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    };
    add(ir.entry);
    for block in &ir.blocks {
        add(block.start);
        add(block.successors.len() as u64);
        block.successors.iter().copied().for_each(&mut add);
        add(block.instructions.len() as u64);
        add(block.instructions.last().map_or(0, |last| last.address));
    }
    code
}

/// The entry values of ECX and EDX that the function's own body reads,
/// followed exactly as a callee's interface is (see [`summarize_graph`]): a
/// push or zeroing idiom only saves a register, a write of some of the
/// register's bytes leaves the others an entry value, and a call clobbers
/// the volatile registers. Under [`ReadRule::Outputs025`] a call also reads
/// what it takes of the entry values, in a register or in a pushed word, by
/// the convention the lifter gave it ([`Takes::modeled`]). `None` when the
/// body reads another register at entry, or an instruction does not decode:
/// its interface is then not one the model understands. EBP alone is no such
/// register (see below).
fn entry_registers(
    rule: ReadRule,
    ir: &crate::ir::FunctionIr,
    modeled: &HashMap<u64, Takes>,
) -> Option<(bool, bool)> {
    let graph = own_graph(ir)?;
    let mut unknown = |_| CalleeStack {
        pops: Err("depth".to_owned()),
        ..CalleeStack::default()
    };
    let summary = summarize_calls(
        rule,
        &graph,
        &|_| false,
        &|_| None,
        &mut unknown,
        modeled,
        None,
    );
    // EBP is the frame pointer. A prologue helper (MSVC's __SEH_prolog4,
    // __EH_prolog3) sets it with a call the walk does not model, so a read
    // of EBP is no evidence against the register arguments. Any other
    // register read at entry is outside every 32-bit convention here.
    if (summary.others & !(1 << EBP)) != 0 {
        return None;
    }
    Some((summary.ecx, summary.edx))
}

/// What each modeled call of a lifted function takes, with its address.
fn modeled_calls(ir: &crate::ir::FunctionIr) -> Vec<(u64, Takes)> {
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| {
            let call = instruction.effects.iter().find_map(|effect| match effect {
                Effect::AbiCall {
                    convention: CallConvention::I386(call),
                    ..
                } => Some(call),
                _ => None,
            })?;
            let import = instruction
                .pe_import
                .as_ref()
                .and_then(|import| import_evidence(&import.target).ok());
            Some((instruction.address, Takes::modeled(call, import.as_ref())))
        })
        .collect()
}

/// The instructions of a lifted function as the graph the summary walk
/// reads: the same blocks, successors and bytes, with no imports (a call to
/// an import is opaque to the walk, as it is to an unknown callee).
pub(crate) fn own_graph(ir: &crate::ir::FunctionIr) -> Option<FunctionGraph> {
    let mut blocks = Vec::with_capacity(ir.blocks.len());
    for block in &ir.blocks {
        let mut instructions = Vec::with_capacity(block.instructions.len());
        for instruction in &block.instructions {
            let record = InstructionRecord {
                address: instruction.address,
                size: instruction.size,
                bytes: crate::analysis::RecordBytes::from_hex(instruction.bytes.as_str())?,
                text: String::new(),
                flow: crate::analysis::Flow::default(),
                successors: crate::analysis::Successors::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: instruction.pe_import.clone(),
                xbe_kernel_import: None,
            };
            // An instruction whose bytes do not decode may read any
            // register, so the walks cannot claim the body ignores one.
            decode(&record)?;
            instructions.push(record);
        }
        blocks.push(crate::analysis::Block {
            start: block.start,
            instructions,
            successors: block.successors.as_slice().into(),
        });
    }
    Some(FunctionGraph {
        schema_version: ir.source_schema_version,
        stage: "lifted".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: ir.entry,
        limits: SUMMARY_LIMITS,
        status: ir.status,
        boundary_confidence: ir.boundary_confidence,
        instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
        blocks,
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    })
}

#[cfg(test)]
#[path = "x86_32_abi_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "x86_32_abi_cache_tests.rs"]
mod cache_tests;
