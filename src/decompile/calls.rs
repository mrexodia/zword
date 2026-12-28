//! Call-site recovery over HIR.
//!
//! Two steps bracket simplification. `prepare` runs on the HIR as built: a
//! jump through an observed import slot becomes a tail call, so the state
//! only that jump's unknown continuation could observe is free to be
//! removed. `recover` runs on the simplified HIR and decides, for every
//! call, the name it is printed under and the arguments it shows.
//!
//! Nothing here is observed in the callee. The convention is the one the
//! lifter inferred from the image, and the argument count is a heuristic
//! over the caller's own instructions unless a prototype source supplies
//! one. Each call therefore records where its convention and arity came
//! from, and each argument carries a confidence.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, FunctionIr, InstructionIr,
    Location, Value as IrValue,
};
use crate::pe_metadata::PeImportTarget;
use crate::ssa::Variable;

use super::abi::{AbiId, MIPS_O32};
use super::confidence::Confidence;
use super::hir::{
    Arg, ArgLoc, Assumption, AssumptionKind, BlockId, BlockKind, CallSite, Class, Declared,
    Function, Issue, IssueKind, Op, RetLoc, Target, Terminator, Value, ValueId, Var, VarId,
};
use super::id_hash::IdMap;
use super::origin::{AssumptionId, Basis, EMPTY_ORIGIN, InsnIx};
use super::pipeline::GraphSideInfo;
use super::profile::SemanticProfile;
use super::shown_arguments;
use super::ssa_build::integer_return_register;
use super::stack_arguments::StackWidths;

#[path = "calls_arm.rs"]
pub(crate) mod arm;
#[path = "calls_i386.rs"]
pub(super) mod i386;
#[path = "calls_x64.rs"]
pub(crate) mod x64;

/// Most stack arguments one call shows.
pub const MAX_STACK_ARGUMENTS: usize = 12;
/// Stores walked back from a call while looking for its stack arguments.
const MAX_STORE_WALK: usize = 256;
/// Longest callee name printed.
const MAX_NAME_BYTES: usize = 160;
/// The MSVC runtime's frame cookie check, which a call of the shape
/// [`is_stack_check`] tests for goes to.
pub const SECURITY_CHECK_COOKIE: &str = "__security_check_cookie";

/// A routine of the Microsoft x64 C runtime that is linked into the image
/// without a name and recognised from its code
/// (`CalleeSource::msvc_x64_helper`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MsvcX64Helper {
    /// The stack probe (`__chkstk`, also `_alloca_probe`): it is handed a
    /// size in RAX, touches every page between the stack pointer and the
    /// stack pointer less that size, and returns with every register,
    /// RAX and the stack pointer included, as it found it. The caller
    /// subtracts RAX from the stack pointer itself.
    StackProbe,
    /// The comparison of RCX with the image's stack cookie
    /// (`__security_check_cookie`).
    CookieCheck,
    /// The routine a stack-cookie language handler hands its cookie record
    /// to (`__GSHandlerCheckCommon`).
    GsHandlerCheckCommon,
    /// A stack-cookie language handler the exception directory declares:
    /// `__GSHandlerCheck`, and in front of the C, C++ and FH4 handlers
    /// `__GSHandlerCheck_SEH`, `__GSHandlerCheck_EH`, `__GSHandlerCheck_EH4`.
    GsHandlerCheck,
    GsHandlerCheckSeh,
    GsHandlerCheckEh,
    GsHandlerCheckEh4,
}

impl MsvcX64Helper {
    const ALL: [Self; 7] = [
        Self::StackProbe,
        Self::CookieCheck,
        Self::GsHandlerCheckCommon,
        Self::GsHandlerCheck,
        Self::GsHandlerCheckSeh,
        Self::GsHandlerCheckEh,
        Self::GsHandlerCheckEh4,
    ];

    /// The name the C runtime's sources give the routine.
    pub const fn name(self) -> &'static str {
        match self {
            Self::StackProbe => "__chkstk",
            Self::CookieCheck => SECURITY_CHECK_COOKIE,
            Self::GsHandlerCheckCommon => "__GSHandlerCheckCommon",
            Self::GsHandlerCheck => "__GSHandlerCheck",
            Self::GsHandlerCheckSeh => "__GSHandlerCheck_SEH",
            Self::GsHandlerCheckEh => "__GSHandlerCheck_EH",
            Self::GsHandlerCheckEh4 => "__GSHandlerCheck_EH4",
        }
    }

    /// The rule that recognised it, as a call's `inferred` evidence
    /// (`libid:<rule>`, like the names of `crate::libid`).
    pub const fn evidence(self) -> &'static str {
        match self {
            Self::StackProbe => "libid:msvc_x64_stack_probe",
            Self::CookieCheck => "libid:msvc_x64_gs_cookie_check",
            Self::GsHandlerCheckCommon => "libid:msvc_x64_gs_handler_common",
            Self::GsHandlerCheck
            | Self::GsHandlerCheckSeh
            | Self::GsHandlerCheckEh
            | Self::GsHandlerCheckEh4 => "libid:msvc_x64_gs_handler",
        }
    }

    /// The handler of this C runtime name, when it is one of the family.
    pub fn handler_named(name: &str) -> Option<Self> {
        Self::ALL[3..]
            .iter()
            .copied()
            .find(|helper| helper.name() == name)
    }

    /// The stored form: a small number, stable across builds.
    pub const fn code(self) -> u8 {
        match self {
            Self::StackProbe => 1,
            Self::CookieCheck => 2,
            Self::GsHandlerCheckCommon => 3,
            Self::GsHandlerCheck => 4,
            Self::GsHandlerCheckSeh => 5,
            Self::GsHandlerCheckEh => 6,
            Self::GsHandlerCheckEh4 => 7,
        }
    }

    pub fn of_code(code: u8) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|helper| helper.code() == code)
    }
}

/// Where a fact about a call came from.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A declared prototype of the callee.
    Prototype,
    /// A summary of the callee's own body.
    Summary,
    /// The convention's rules alone.
    AbiDefault,
    /// A guess from the caller's instructions.
    Heuristic,
    Unknown,
}

/// A specific declaration backing a recovered argument count. This says
/// nothing about the call's inferred ABI effects or dynamic target address.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SignatureEvidence {
    /// Exact libobjc import binding plus Clang/LLVM ARC runtime declaration.
    ObjcArcRuntimeContract,
    /// Exact libSystem import binding plus an Apple C declaration.
    DarwinRuntimeDeclaration,
    /// A system library's documented declaration the prototype database
    /// has no row for (`library_types::declared`), for a call bound to
    /// that library: the use-types layer only.
    DocumentedDeclaration,
}

/// What a callee is known by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Callee<'a> {
    Import {
        library: &'a str,
        name: Option<&'a str>,
        ordinal: Option<u16>,
    },
    Address(u64),
    /// A pointer slot the call loads its target from, named by a table
    /// other than the PE import table the lifter annotates (a PE
    /// delay-load or IAT slot read by a separate load, an ELF GOT entry, a
    /// Mach-O symbol pointer).
    Slot(u64),
}

/// A declared signature, as far as call recovery uses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prototype {
    /// Fixed parameters, in convention order.
    pub parameters: u8,
    pub variadic: bool,
    /// Row of the prototype database, or a reserved value for a separately
    /// documented runtime contract (see `callees::objc_arc_runtime_prototype`).
    pub row: u32,
}

/// A register-specific Objective-C ARC helper imported through a verified
/// Mach-O stub. The written integer result is only modeled for retain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjcArcRegister {
    pub index: u8,
    pub retain: bool,
}

impl ObjcArcRegister {
    pub(crate) fn register(self) -> Option<&'static str> {
        match self.index {
            0..=15 | 19..=28 => Some(AARCH64_REGISTER_NAMES[usize::from(self.index)]),
            _ => None,
        }
    }

    pub(crate) fn from_symbol(raw: &str) -> Option<Self> {
        let (suffix, retain) = match raw.strip_prefix("_objc_retain_x") {
            Some(suffix) => (suffix, true),
            None => (raw.strip_prefix("_objc_release_x")?, false),
        };
        let index = suffix.parse::<u8>().ok()?;
        let contract = Self { index, retain };
        let register = contract.register()?;
        (register.strip_prefix('x') == Some(suffix)).then_some(contract)
    }
}

const AARCH64_REGISTER_NAMES: [&str; 29] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28",
];

pub(super) fn objc_arc_direct_target(instruction: &InstructionIr) -> Option<u64> {
    match instruction.effects.as_slice() {
        [
            Effect::AbiCall {
                target: ControlTarget::Direct { address },
                convention: CallConvention::Aapcs64,
                ..
            },
        ] => Some(*address),
        _ => None,
    }
}

pub(super) fn objc_arc_calls(
    ir: &FunctionIr,
    callees: &dyn CalleeSource,
) -> BTreeMap<u64, ObjcArcRegister> {
    let mut targets = BTreeMap::new();
    for insn in ir.blocks.iter().flat_map(|block| &block.instructions) {
        if let Some(address) = objc_arc_direct_target(insn)
            && let Some(contract) = callees.objc_arc_register(address)
            && contract.register().is_some()
        {
            targets.insert(insn.address, contract);
        }
    }
    targets
}

/// The answer of [`CalleeSource::caller_structs`]: for each integer argument
/// position, the prototype row and parameter index of a known prototype
/// parameter whose pointee names the structure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CallerStructs(pub [Option<(u32, u8)>; 6]);

impl CallerStructs {
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }
}

/// An answer of [`CalleeSource::used_reads`]: argument registers of the
/// convention as masks, each as far as the code of the function was followed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UsedReads {
    /// It reads them. Those of `open` are not among them.
    pub registers: u32,
    /// In ARM32 and 32-bit PowerPC code, `registers` without those it only
    /// stores as received, in a push that may make room or for `va_arg`
    /// (`BodyReads::kept`).
    pub used: u32,
    /// It moves them for a call (`BodyReads::moved`).
    pub moved: u32,
    /// It hands them on through a pointer as received (`BodyReads::through`).
    pub through: u32,
    /// ARM32 code pushes them, and nothing but this is open: whether a call in
    /// it takes the word from the stack (`BodyReads::open`).
    /// `CalleeSource::argument_reads` has them, too.
    pub open: u32,
}

/// The seam through which facts from outside the function reach call
/// recovery: symbol names and declared prototypes. The default knows
/// nothing, so a function decompiled without any index gets the same
/// output wherever it is decompiled.
pub trait CalleeSource {
    /// The image is a linked ARM ELF that declares the hard-float AAPCS32
    /// (`Image::arm32_vfp_arguments`): its ARM32 functions pass and return
    /// floating-point values in VFP registers (semantic row 85 only).
    fn arm32_vfp_arguments(&self) -> bool {
        false
    }

    /// A separate positive check of the ARM32 ELF argument layout for
    /// local output pointers. A VFP declaration alone cannot exclude Go.
    fn arm32_output_layout(&self) -> bool {
        false
    }

    /// The image's data symbols name the globals of its ARM32 functions
    /// (`CallTable::global_names`): a PlayStation Vita module, whose
    /// imported variables have no other name in the text.
    fn names_globals(&self) -> bool {
        false
    }

    /// The imported variable `address` is of, in an image where zword gave
    /// each one an address of its own, and the offset from its start. Only an
    /// image that `names_globals` has any.
    fn imported_place(&self, _address: u64) -> Option<(String, i64)> {
        None
    }

    /// The answer to `arm32_vfp_arguments` is zword's assumption: the image
    /// does not say how floating-point arguments are passed.
    fn assumes_vfp_arguments(&self) -> bool {
        false
    }

    /// The name of the function that starts at `address`.
    fn name(&self, _address: u64) -> Option<String> {
        None
    }

    /// A name inferred for the function at `address` rather than read from
    /// a name table (a PE vtable slot, `callees::vtable_slots`). It labels
    /// the call only: the callee stays an address, and nothing else that
    /// [`name`](Self::name) decides (tail calls, conventions) follows it.
    fn inferred_name(&self, _address: u64) -> Option<String> {
        None
    }

    /// The name of the import bound to the pointer slot at `slot`.
    fn slot_name(&self, _slot: u64) -> Option<String> {
        None
    }

    /// A Control Flow Guard dispatch the load configuration does not name
    /// starts at `address`: a routine that is `jmp rax`, or a `jmp [slot]`
    /// thunk through a [`guard_dispatch_slot`](Self::guard_dispatch_slot).
    /// Only semantic row 81 and later ask.
    fn guard_dispatch_start(&self, _address: u64) -> bool {
        false
    }

    /// A read-only pointer slot whose file value is the address of a
    /// routine that is `jmp rax`: `__guard_dispatch_icall_fptr` in an image
    /// without a load configuration (bootmgfw.efi). Only row 81 and later.
    fn guard_dispatch_slot(&self, _slot: u64) -> bool {
        false
    }

    /// The import a PE32 i386 thunk at `address` reaches: the thunk is one
    /// `jmp dword ptr [slot]` (`FF 25` with the slot's absolute address)
    /// through a slot of the image's 4-byte import address table, ordinary
    /// or delay-load. For an AArch64 PE image, the import a stub at
    /// `address` reaches (`analysis::import_stub_slot`). Only semantic row
    /// 84 asks for the first and only bit 60 for the second
    /// (`super::pe32_thunks::Pe32ImportThunks`).
    fn pe32_import_thunk(&self, _address: u64) -> Option<Pe32ImportThunk> {
        None
    }

    /// The routine of the Microsoft x64 C runtime that the code at
    /// `address` of a PE x86-64 image is, when its code shows exactly that
    /// (`callees::Builder::msvc_x64_helpers`): the stack probe by its whole
    /// body, the stack-cookie routines by the language handler the
    /// exception directory declares and the routines it reaches. The name
    /// is an inference from code. Only the use-types layer asks.
    fn msvc_x64_helper(&self, _address: u64) -> Option<MsvcX64Helper> {
        None
    }

    /// A loader-authenticated Mach-O slot names the exact Darwin ARM64
    /// stack-check import and supports its documented return contract.
    fn darwin_stack_check_slot(&self, _slot: u64) -> bool {
        false
    }

    /// What an inferred name of the function at `address`
    /// ([`inferred_name`](Self::inferred_name)) rests on: `vtable_slot`,
    /// `entry_argument`, or `libid:<rule>` for a routine identified from
    /// its code. Bit 103 additionally asks for evidence of an observed,
    /// unaliased ELF export or its PLT slot (callees::EXACT_ELF_EXPORT
    /// and callees::plt_slot_evidence).
    fn name_evidence(&self, _address: u64) -> Option<String> {
        None
    }

    /// The function's own name, when a table that names functions (a
    /// symbol table, the export directory, Go's function table,
    /// Objective-C metadata) gives it one; not the name a stub or thunk
    /// forwards to, and not an inferred one. The definition is printed
    /// under it.
    fn defined_name(&self, _address: u64) -> Option<String> {
        None
    }

    /// The delay-load import reached by a jump to `merge` with the
    /// address of the import's address table row `row` in rax, when
    /// `merge` is a module's tail-merge routine (see
    /// `callees::Builder::pe_delay_thunks`).
    fn delay_target(&self, _merge: u64, _row: u64) -> Option<String> {
        None
    }

    /// The tail merge and the address table row of the delay-load thunk
    /// that starts at `entry` (decoded by the name source).
    fn delay_thunk(&self, _entry: u64) -> Option<(u64, u64)> {
        None
    }

    /// The imported data object bound to the pointer slot at `slot` (an
    /// ELF `STT_OBJECT` import): the slot holds the variable's address.
    fn data_slot_name(&self, _slot: u64) -> Option<String> {
        None
    }

    fn prototype(&self, _callee: &Callee<'_>) -> Option<Prototype> {
        None
    }

    /// The declaration of an x86-64 library function that fixes the
    /// register or stack slot of every parameter (`x64::fixed`). In a PE
    /// image it is that of a function which the image binds to a library
    /// that exports it; a matching name alone gives none. In an ELF or
    /// Mach-O image it is that of an import with the name, as for
    /// [`Self::prototype`]. `floats`: only a declaration with a parameter
    /// in an XMM register under this convention, for which
    /// [`Self::prototype`] has no answer. In an ELF image of the base AAPCS32
    /// the parameters are the words of the declared ones (`arm::core_words`).
    /// Asked under bit 60 only.
    fn fixed_prototype(
        &self,
        _callee: &Callee<'_>,
        _floats: Option<CallConvention>,
    ) -> Option<Prototype> {
        None
    }

    /// A signature solely for a register-forwarding tail jump. A matching
    /// pair of ELF declarations can supply this without promoting a
    /// symbol-name match to a library binding.
    fn forwarding_prototype(&self, entry: u64, _target: Option<u64>) -> Option<Prototype> {
        self.prototype(&Callee::Address(entry))
    }

    /// A declaration pair proved by an ELF export and its PLT binding.
    /// Unlike a forwarding prototype alone this describes both endpoints.
    fn plt_forwarded_rows(
        &self,
        _entry: u64,
        _stub: u64,
    ) -> Option<(super::protos::RowId, super::protos::RowId)> {
        None
    }

    /// Where the image defines the symbol of the PLT stub at `_stub`, as the
    /// evidence of the graph says.
    fn export_definition(&self, _stub: u64) -> Option<u64> {
        None
    }

    /// A documented void result of an exactly bound runtime import. The
    /// caller's return register is still clobbered, but it is not a value
    /// returned by the callee.
    fn returns_void(&self, _callee: &Callee<'_>) -> bool {
        false
    }

    /// Whether the name a table gives `callee`, an address or a slot, is that
    /// of a function declared without a result (`void_callees::is_declared`).
    fn declared_void(&self, _callee: &Callee<'_>) -> bool {
        false
    }

    /// Whether `callee`, an address or a slot, is an import that the headers of
    /// the Apple, Swift or C++ runtime declare without a result
    /// (`protos::returns_nothing`). Asked since the outputs of 0.2.7.
    fn runtime_void(&self, _callee: &Callee<'_>) -> bool {
        false
    }

    /// What is in the integer result register behind a call of the function at
    /// `address`, where its code shows that it sets no result there
    /// (`void_callees::resolve`) and nothing else says that it has one. What
    /// functions without a result left there is no declaration: a caller that
    /// reads the register knows better. With `runtime` the functions that
    /// [`Self::runtime_void`] names count as declared so. The answer must be a
    /// function of the image and the two alone.
    fn no_result(&self, _address: u64, _runtime: bool) -> Option<super::void_callees::NoResult> {
        None
    }

    /// Whether [`Self::no_result`] is [`NoResult::Kept`]. That can be asked at
    /// less cost.
    ///
    /// [`NoResult::Kept`]: super::void_callees::NoResult::Kept
    fn keeps_result(&self, address: u64, runtime: bool) -> bool {
        self.no_result(address, runtime) == Some(super::void_callees::NoResult::Kept)
    }

    /// Which of the registers `asked` the function at `address` leaves as they
    /// are, by its code and that of all functions it calls
    /// (`void_callees::resolve`). Each bit stands for a register of
    /// `callee_effects::candidates`. Where that is not known, the register is not
    /// among them. Asked since the outputs of 0.2.7.
    fn keeps_registers(&self, _address: u64, _asked: u32) -> u32 {
        0
    }

    /// An original Mach-O stub's verified binding to a libobjc ARC helper.
    fn objc_arc_register(&self, _address: u64) -> Option<ObjcArcRegister> {
        None
    }

    /// What the tables say starts at `address`, for deciding whether a jump
    /// there leaves the function (see `tailcall::trim`). By default every
    /// named start is a function under the image's convention.
    fn start(&self, address: u64) -> Option<Start> {
        self.name(address).map(|_| Start::Function)
    }

    /// Is this an ordinary, sized ELF i386 function definition, distinct
    /// from the process entry? Only the incoming stack-word layer asks,
    /// for the graph's own verified entry. This says nothing about an ABI.
    fn elf_i386_stack_entry(&self, _entry: u64) -> bool {
        false
    }

    /// Whether a direct call of the ARM32 image (`BL`, or `BLX` with an
    /// immediate) enters `address` in `mode` (`arm32_calls`): a function
    /// start by the call's evidence, which the called-starts layer lets
    /// decide a jump there as a named start would (see `tailcall::trim`).
    /// Only that layer asks.
    fn called_start(&self, _address: u64, _mode: crate::arm32::ArmMode) -> bool {
        false
    }

    /// Whether reachable ARM32 ELF discovery inferred a tail-jump start at
    /// this address, in this instruction set. The tail-entry layer asks.
    fn discovered_arm32_tail_entry(&self, _address: u64, _mode: crate::arm32::ArmMode) -> bool {
        false
    }

    /// What the image's unwind tables say about the code at the function
    /// start `entry` (`unwind_parts`), when they say something its text
    /// must account for: the row there is a part of another function (an
    /// ELF frame description that starts in a frame entered elsewhere, an
    /// x64 PE chained unwind record), or its exception table names landing
    /// pads. Only the unwind-parts layer asks.
    fn unwind_entry(
        &self,
        _entry: u64,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        None
    }

    /// Whether to apply the x86-64 evidence layer to ELF landing-pad
    /// ownership and split headers. Replay already holds the selected answer.
    fn unwind_entry_for(
        &self,
        entry: u64,
        _x64_evidence: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.unwind_entry(entry)
    }

    /// As `unwind_entry_for`; with `branch_owner`, an x86-64 ELF part also
    /// says which function row's direct jumps enter it (the unwind-owners
    /// rules, profile bit 110). Replay already holds the selected answer.
    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        _branch_owner: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.unwind_entry_for(entry, x64_evidence)
    }

    /// What the exception table of the function start `entry` of an x86-64
    /// ELF image says that has frame descriptions but no index of them.
    /// Asked with semantic bit 60, where `unwind_entry_with` has no answer.
    ///
    /// With semantic bit 88 it is asked of an x86-64 Mach-O image, too, in the
    /// place of `unwind_entry_with`: a table that the compact-unwind index and
    /// the frame description of a function name differently is one not read.
    /// Replay already holds the selected answer.
    fn unwind_entry_later(
        &self,
        _entry: u64,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        None
    }

    /// The ELF unwind row that covers `address`, when it is not itself a
    /// part of another function (`unwind_parts`): the function a part's
    /// jump out of it continues in. Only the unwind-parts layer asks.
    fn unwind_owner(&self, _address: u64) -> Option<super::unwind_parts::OwnerRow> {
        None
    }

    /// The code at `pad`, a landing pad an exception table names
    /// (`unwind_parts`), decoded from the image as a routine of its own:
    /// what the unwinder enters when a call raises. Only the unwind-parts
    /// layer asks, to show the pad after the function's body.
    fn landing_pad_graph(
        &self,
        _pad: u64,
    ) -> Option<std::sync::Arc<crate::analysis::FunctionGraph>> {
        None
    }

    /// Whether a table the loader reads exports the function at `entry` to
    /// other modules (`Image::exported_entries`: an ELF dynamic symbol of
    /// default or protected visibility, a PE export): callers outside the
    /// image may call it and read its result, so the call sites the image
    /// shows are not all of its callers. Only the call-boundaries layer
    /// asks.
    fn exported_entry(&self, _entry: u64) -> bool {
        false
    }

    /// The argument registers and the incoming stack parameter slots the
    /// function of the image at `address` reads under `convention`
    /// (`stack_arguments::StackReads`), following direct tail jumps that
    /// hand its stack on unchanged and the PLT stubs of the image's own
    /// exports. A lower bound, as `argument_reads` is. Only the
    /// call-boundaries layer asks, for an x86-64 call whose caller stored
    /// to its outgoing-argument area right before it.
    fn stack_argument_reads(
        &self,
        _address: u64,
        _convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        None
    }

    /// Bit 75 counts every slot touched by a wide store. A recorded
    /// answer already reflects its originating profile.
    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: CallConvention,
        _cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.stack_argument_reads(address, convention)
    }

    /// Bit 76 asks for the byte extent of incoming stack reads, including
    /// reads that extend past a single word.
    fn stack_argument_widths(
        &self,
        _address: u64,
        _convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        None
    }

    /// The first stack slot from which on the function at `address` is known
    /// to read none, at most `MAX_STACK_ARGUMENTS`
    /// (`stack_arguments::end_of_reads`). Asked about a function with an answer
    /// of [`Self::stack_argument_widths`], for a push that may only make room.
    fn stack_arguments_end(&self, _address: u64, _convention: CallConvention) -> Option<u8> {
        None
    }

    /// The floating-point argument registers the function of the image at
    /// `address` reads under `convention` before writing them, as a mask
    /// (bit `i` for XMM `i`), following the PLT stubs of the image's own
    /// exports: a lower bound, as `argument_reads` is. A register whose
    /// entry value only a scalar conversion's lane-preserving destination
    /// reads is not counted. Only the floats-and-saves layer asks, for a
    /// System V AMD64 call (`float_calls`).
    fn float_argument_reads(&self, _address: u64, _convention: CallConvention) -> Option<u8> {
        None
    }

    /// The vector argument registers the function at `address` reads under
    /// AAPCS64, the hard-float AAPCS32 or System V AMD64, those it may read
    /// and what it leaves in the first (`arm_vectors::Reads`), following
    /// the functions it hands its own arguments on to. `None` when nothing
    /// is known of it.
    fn vector_argument_reads(
        &self,
        _address: u64,
        _convention: CallConvention,
    ) -> Option<super::arm_vectors::Reads> {
        None
    }

    /// Whether the function at `address` is seen to take or to return a
    /// floating-point value under a convention of `float_look`: whether
    /// [`Self::vector_argument_reads`] has anything to say that the
    /// integer argument registers do not. Asked of every direct call, so
    /// that a function without floating-point calls asks nothing more.
    fn passes_floats(&self, address: u64, convention: CallConvention) -> bool {
        self.vector_argument_reads(address, convention)
            .is_some_and(|reads| reads.passes())
    }

    /// Exact bitmask of GPR argument slots (`argument_registers(convention)`)
    /// read by `callee`, when known from debug info or interprocedural summary.
    /// Allows positional-slot ABIs (such as PowerPC64 / Cell PPU) to skip GPR
    /// slots consumed by floating-point or vector parameters.
    fn parameter_gpr_mask(&self, _callee: &Callee<'_>) -> Option<u16> {
        None
    }

    /// Whether `callee`'s return-void fact is explicitly known (either `Some(true)`
    /// for void or `Some(false)` for non-void), distinguishing known non-void
    /// functions from unknown functions in stripped/DWARF summaries.
    fn known_returns_void(&self, _callee: &Callee<'_>) -> Option<bool> {
        None
    }

    /// The XMM registers the x64 PE unwind codes of the function at
    /// `entry` save (`UWOP_SAVE_XMM128`, `UWOP_SAVE_XMM128_FAR`), bit `i`
    /// for XMM `i`, when an exception directory entry starts there; `None`
    /// when none does. Only the floats-and-saves layer asks, for a
    /// Microsoft x64 function that stores XMM6-XMM15 in its frame.
    fn saved_vector_registers(&self, _entry: u64) -> Option<u16> {
        None
    }

    /// What the AArch64 function at `address` does with the X8 its caller sets
    /// (`result_addresses`, `PassSet::OUTPUTS_025_LATER`), the register of the
    /// address a large result is written to. Asked for every direct call, and
    /// with `own` for the function that is decompiled, where the answer also
    /// says whether a caller may read its X0. The answer must be a function of
    /// the image, the address and `own` alone.
    fn result_address(&self, _address: u64, _own: bool) -> Option<super::result_addresses::Answer> {
        None
    }

    /// The registers the function at `address` reads although `convention`
    /// passes nothing in them (`entry_registers`), and those it leaves changed
    /// for its caller (`left_registers`), under
    /// `PassSet::OUTPUTS_025_LATER`. Asked for every direct call and jump, and
    /// for the function that is decompiled. `None` where there are none, or
    /// where that is not known. The answer must be a function of the image,
    /// the address and the convention alone.
    fn side_registers(
        &self,
        _address: u64,
        _convention: CallConvention,
    ) -> Option<super::entry_registers::SideRegisters> {
        None
    }

    /// The Objective-C selector held by the selector-reference slot at
    /// `slot` (objc-swift track: see `crate::objc`), for printing a message
    /// send with its selector.
    fn objc_selector(&self, _slot: u64) -> Option<String> {
        None
    }

    /// The Objective-C class a class-reference slot names (objc-swift
    /// track), shown beside a runtime call's argument loaded from it.
    fn objc_class_ref(&self, _slot: u64) -> Option<String> {
        None
    }

    /// The argument registers of `convention` that the function of the
    /// image at `address` reads before writing them, as a mask over
    /// [`argument_registers`] (bit `i` for the `i`th register), read from
    /// the callee's own instructions (see `callee_reads`). Asked only for a
    /// direct call under a C convention for which neither a prototype nor
    /// the caller's own writes give an argument.
    fn argument_reads(&self, _address: u64, _convention: CallConvention) -> Option<u32> {
        None
    }

    /// Whether the function at `address` reads the argument register of
    /// `convention` at `place`, or one behind it, by
    /// [`argument_reads`](Self::argument_reads). Its first instructions may
    /// say so already, which costs far less.
    fn reads_argument_from(&self, address: u64, convention: CallConvention, place: usize) -> bool {
        self.argument_reads(address, convention)
            .is_some_and(|mask| mask >> place != 0)
    }

    /// The argument registers the function of the image at `address` reads
    /// (as [`argument_reads`](Self::argument_reads)), when its body and every
    /// body it hands a register on to are closed: each was traversed whole
    /// and every instruction of it is modeled (`callee_reads::analyze_closed`).
    /// Asked only by the valid-C layer, for a direct call under a C
    /// convention that no prototype counts.
    fn closed_argument_reads(&self, _address: u64, _convention: CallConvention) -> Option<u32> {
        None
    }

    /// The argument registers the function of the image at `address` may
    /// read (`may_read`): a register outside the mask is no argument the
    /// callee uses, whatever the caller left in it. `None` where any of them
    /// may be read. Asked under the 0.2.5 outputs, for a direct call that no
    /// prototype counts, where the last argument registers hold what the
    /// function itself uses.
    fn argument_reads_at_most(&self, _address: u64, _convention: CallConvention) -> Option<u32> {
        None
    }

    /// What the function of the image at `address` reads where
    /// [`Self::closed_argument_reads`] does not know it: the argument
    /// registers, and whether it reads no others. A function it hands a
    /// register on to through a PLT stub counts as the image's own definition
    /// of the stub's symbol. Asked under semantic bit 60 alone, for a call
    /// behind which the stack protector left something in an argument
    /// register.
    fn guarded_reads(&self, _address: u64, _convention: CallConvention) -> Option<(u32, bool)> {
        None
    }

    /// What the code of the function at `address` does with its argument
    /// registers ([`UsedReads`]). Asked under the 0.2.5 outputs for a direct
    /// call that no prototype counts and whose list may end too early.
    fn used_reads(&self, _address: u64, _convention: CallConvention) -> Option<UsedReads> {
        None
    }

    /// The arguments that the code of the function at `address` shows for certain
    /// (`shown_arguments`), as a mask over the argument registers. Asked under the
    /// 0.2.7 outputs, for a direct call of ARM64 code whose list may go on
    /// ([`go_on_by_reads`]). None may stand for an answer without any of `wanted`.
    fn list_reads(&self, _address: u64, _convention: CallConvention, _wanted: u32) -> Option<u32> {
        None
    }

    /// Pointer evidence from calls for the function at `address` (bit 123).
    /// The low byte marks its pointer parameters in x86-64 integer argument
    /// register order. The high byte marks the subset known to address
    /// bytes. An unset bit makes no claim about the parameter.
    fn call_pointers(&self, _address: u64) -> u16 {
        0
    }

    /// Bit 113. Arguments addressing byte-string pointers, one bit per
    /// SysV x86-64 integer register. Independent of the two earlier masks.
    fn string_slots(&self, _address: u64) -> u8 {
        0
    }

    /// How much of each integer argument register the function at
    /// `address` and the functions it hands the register to read (bit 124):
    /// two bits per x86-64 argument position, 1, 2 and 3 for at most the
    /// low 8, 16 and 32 bits. Zero makes no claim.
    fn call_widths(&self, _address: u64) -> u16 {
        0
    }

    /// Bit 95. What every direct caller of the ARM32 Thumb function at
    /// `address` (bit 0 set) puts in its argument registers
    /// (`arm32_caller_widths`): two bits per position from R0 up, 1 and 2
    /// for a value of at most the low 8 and 16 bits with zeros above. Zero
    /// makes no claim.
    fn caller_widths(&self, _address: u64) -> u16 {
        0
    }

    /// Bit 108. The structure each x86-64 integer argument position of the
    /// function at `address` points at, as its uses and every possible
    /// caller agree (`return_uses::call_pointers::structs`). Empty makes
    /// no claim.
    fn caller_structs(&self, _address: u64) -> CallerStructs {
        CallerStructs::default()
    }

    /// Bit 96. The pointer type each x86-64 integer argument position of
    /// the function at `address` takes from the prototypes the value is
    /// handed on to unchanged, through any number of local functions, or
    /// from what every possible caller hands it
    /// (`return_uses::call_pointers::pointees`): the prototype row and
    /// parameter index naming it. Empty makes no claim.
    fn forwarded_pointers(&self, _address: u64) -> CallerStructs {
        CallerStructs::default()
    }

    /// The signature the text of the function of the image at `address`
    /// gives itself when it is decompiled on its own under `profile`: the
    /// library types of its parameters and result, and whether it is
    /// declared `void` (the callee-types layer, see
    /// `library_types::BodySignature`). Asked only for a direct call that
    /// no prototype types. The answer must be a function of the image,
    /// the address and the profile alone.
    fn body_signature(
        &self,
        _address: u64,
        _profile: &'static super::profile::SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        None
    }

    /// Whether every caller in the image ignores what the function at
    /// `address` leaves in its result registers (the return-types layer,
    /// see `return_uses`): the call sites and the jumps to its entry when
    /// it does. Asked only under that layer, for a function whose returns
    /// show a value. The answer must be a function of the image and the
    /// address alone.
    fn unread_result(
        &self,
        _address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        None
    }

    /// What the callers in the image do with the second integer return
    /// register (RDX under System V AMD64, X1 under AAPCS64) after a call
    /// of the function at `address` (the pair-results layer, see
    /// `pair_results`). The call-boundaries layer can also ask about
    /// callers that return the register untouched. The image and address
    /// determine the evidence. The answer exposes
    /// [`super::pair_results::SecondResult::Forwarded`] only with
    /// `view.call_boundaries` (semantic profile bit 52),
    /// [`super::pair_results::SecondResult::ReadPastBranch`] only with
    /// `view.past_branches` (semantic profile bit 67) and
    /// [`super::pair_results::SecondResult::ReadThroughExtension`] only with
    /// `view.extensions` (bit 69; see `pair_results::visible_second_result`).
    fn second_result(
        &self,
        _address: u64,
        _view: super::pair_results::SecondResultView,
    ) -> Option<std::sync::Arc<super::pair_results::SecondResult>> {
        None
    }

    /// What the code after a direct call of the AArch64 function at
    /// `address` does first with the X0 the function left there, where it
    /// uses it (the shared-results layer, semantic profile bit 60). The
    /// image and the address determine the answer.
    fn result_read(&self, _address: u64) -> Option<super::pair_results::ResultRead> {
        None
    }

    /// Whether the callers of the function at `address` read its result from
    /// XMM0 and never from RAX, and whether XMM1 may hold a second half of it
    /// (`return_uses::float_results`, `PassSet::OUTPUTS_025_LATER`); `None`
    /// where neither is told. `shown` is what the text of the function shows
    /// without the answer. A function of the image and the arguments alone; the
    /// answers for one address do not contradict each other.
    fn float_result(
        &self,
        _address: u64,
        _shown: super::return_uses::float_results::Shown,
    ) -> Option<super::return_uses::float_results::FloatResult> {
        None
    }

    /// Whether the function at `address`, called as code in `mode`, leaves
    /// the second integer result register of `convention` as its caller set
    /// it, and whether it reads what the caller left there
    /// (`second_registers`, `PassSet::OUTPUTS_025_LATER`). Asked for a
    /// direct call after which the caller reads that register, and for one
    /// that may pass nothing in it. The answer must be a function of the
    /// image, the address and the mode alone.
    fn second_register(
        &self,
        _address: u64,
        _mode: crate::arm32::ArmMode,
        _convention: CallConvention,
    ) -> Option<super::second_registers::SecondRegister> {
        None
    }

    /// As `unread_result`, where a caller that returns the result to its
    /// own callers, all of whom ignore it, does not read it either (the
    /// source-structure layer, `return_uses::CallerIndex::
    /// unread_result_handed_on`). The answer must be a function of the
    /// image and the address alone.
    fn unread_result_handed_on(
        &self,
        _address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        None
    }

    /// `unread_result` with the parts of the answer that `view` reads
    /// (`return_uses::UnreadView`, semantic profile bits 91 and up). Asked
    /// in place of `unread_result` by a profile that reads any of them; a
    /// source that keeps the image's caller index overrides it, since its
    /// `unread_result` answers as it did before those parts existed.
    fn unread_result_viewed(
        &self,
        address: u64,
        _view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.unread_result(address)
    }

    /// `unread_result_handed_on`, as `unread_result_viewed`.
    fn unread_result_handed_on_viewed(
        &self,
        address: u64,
        _view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.unread_result_handed_on(address)
    }

    /// The NUL-terminated string a read-only string section of the image
    /// holds starting at `address` (observed bytes), and whether it is
    /// UTF-16. A call argument equal to the address is printed as the
    /// string's literal.
    fn string_at(&self, _address: u64) -> Option<(String, bool)> {
        None
    }

    /// Whether [`string_at`](Self::string_at) finds a string that is not
    /// UTF-16 at `address`, for a caller that needs no text.
    fn byte_string_at(&self, address: u64) -> bool {
        self.string_at(address).is_some_and(|(_, wide)| !wide)
    }

    /// The name a symbol table gives the data object at `address`, shown
    /// beside a call argument equal to it.
    fn data_name(&self, _address: u64) -> Option<String> {
        None
    }

    /// The function that starts at `address`, for printing a constant
    /// address of code as its name (`literals`, readable-structure layer):
    /// the name to print and whether the start is only inferred (by
    /// discovery, not by a table of the image).
    fn function_start(&self, _address: u64) -> Option<(String, bool)> {
        None
    }

    /// The image's read-only strings and named data, for printing constant
    /// addresses as what they point at (`literals`).
    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        None
    }

    /// What the image holds at `address`, for printing a constant address
    /// no constant-literal rule names (the names layer, `super::names`):
    /// an import thunk, an indirect-branch landing, a constant `CFString`,
    /// or a mapped section that is not executable.
    fn address_name(&self, _address: u64) -> Option<super::names::AddressName> {
        None
    }

    /// The note on the image resource a resource-loading call names, or the
    /// image facts it needs (`resource_calls`; `query` packs kind and IDs).
    fn resource_note(&self, _query: u64) -> Option<String> {
        None
    }

    /// Out-of-line PowerPC / Cell PPU callee-save prologue millicode at `address`.
    fn power_save_millicode(&self, _address: u64) -> Option<crate::power_ir::PowerSaveMillicode> {
        None
    }

    /// Fixed PowerPC64 / Cell PPU TOC pointer (`r2`), when known from the image.
    fn power_toc(&self) -> Option<u64> {
        None
    }

    /// Big-endian 32-bit constant from a static PowerPC `.got`/`.toc` slot.
    fn power_toc_slot_u32(&self, _address: u64) -> Option<u32> {
        None
    }

    /// Big-endian 64-bit constant from a static PowerPC `.got`/`.toc` slot.
    fn power_toc_slot_u64(&self, _address: u64) -> Option<u64> {
        None
    }

    /// Ordered argument registers declared by debug info (e.g. DWARF) for the
    /// function at `address`, resolving mixed-class parameter ordering.
    fn dwarf_parameter_registers(&self, _address: u64) -> Option<Vec<&'static str>> {
        None
    }

    /// Floating-point return classification for `address` when known from
    /// debug info or interprocedural caller analysis:
    /// - `Some(Some(lane))`: returns a scalar float/double of width `lane`.
    /// - `Some(None)`: returns void or an integer/pointer (not a float).
    /// - `None`: unknown; fall back to local CFG analysis.
    fn known_float_return(&self, _address: u64) -> Option<Option<FloatLane>> {
        None
    }

    /// Semantic row 98 only (`itanium_names`). `shown` is the name this
    /// source printed for `which` and it is still a mangled Itanium name:
    /// the answer is the decoded spelling of the table's own name
    /// (`itanium_names::identifier`).
    ///
    /// Only the source can give it. The printed name is the table's name
    /// cut at the name bound and with every byte that is not an
    /// identifier's written `_`, so decoding the printed name can read
    /// another name than the table holds. `None` when `shown` is not what
    /// the source prints there, when the table's name is not kept or was
    /// changed for printing and cannot be told from one that was not, and
    /// when the decoder refuses it: the printed name then stays.
    fn itanium_name(&self, _which: TableName, _shown: &str) -> Option<String> {
        None
    }

    /// Semantic row 98 only (`itanium_names`). An instruction transfers
    /// through the import slot `slot`, and the import is printed under
    /// `symbol`, the name the slot's relocation gives, which is a mangled
    /// Itanium name: the answer is the name the tables print for that
    /// symbol, as [`Self::itanium_name`] gives it for the slot. `None`
    /// from every source but the layer's own: the symbol's name stays.
    fn imported_name(&self, _slot: u64, _symbol: &str) -> Option<String> {
        None
    }

    /// Semantic row 98 only (`itanium_names`). `address` has no name of
    /// the tables or the code and would print as `sub_<address>`: the
    /// answer is the name of its own that the tables give it as a PLT
    /// stub (`run_all_plt`), as [`Self::itanium_name`] gives it for the
    /// generated name. `None` from every source but the layer's own.
    fn stub_name(&self, _address: u64) -> Option<String> {
        None
    }

    /// Semantic row 98 only (`itanium_names`). What the source says once
    /// of the names [`Self::itanium_name`] has an answer for, so that the
    /// layer need not ask about every name. A source that does not know
    /// says nothing, and is asked.
    fn itanium_questions(&self) -> ItaniumQuestions<'_> {
        ItaniumQuestions::default()
    }
}

/// The names [`CalleeSource::itanium_name`] may have an answer for beside
/// the names printed mangled, as far as a source knows it of its tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItaniumQuestions<'a> {
    /// Whether a name the tables print decoded already may have an
    /// answer. False: only a mangled name and the generated name of a
    /// function have one.
    pub released: bool,
    /// The PLT stubs (entry and slot, ascending) where the source knows
    /// them: the generated name of no other address has an answer.
    pub stubs: Option<&'a [(u64, u64)]>,
}

impl Default for ItaniumQuestions<'_> {
    fn default() -> Self {
        Self {
            released: true,
            stubs: None,
        }
    }
}

/// A name of the callee table, by the question that prints it
/// ([`CalleeSource::itanium_name`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableName {
    /// [`CalleeSource::name`], `defined_name`, `function_start` and the
    /// import thunk of `address_name`, by address.
    Function(u64),
    /// [`CalleeSource::slot_name`] and `delay_target` (by its row).
    Slot(u64),
    /// [`CalleeSource::data_name`] and the literals' `data_symbol`.
    Data(u64),
    /// [`CalleeSource::data_slot_name`].
    DataSlot(u64),
}

impl TableName {
    /// The kind as the callee log stores it, and the key.
    pub(crate) fn parts(self) -> (u8, u64) {
        match self {
            Self::Function(key) => (0, key),
            Self::Slot(key) => (1, key),
            Self::Data(key) => (2, key),
            Self::DataSlot(key) => (3, key),
        }
    }
}

/// The import a PE32 i386 jump thunk, an AArch64 PE import stub, or an import
/// stub of an ELF image reaches (`CalleeSource::pe32_import_thunk`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pe32ImportThunk {
    /// The slot the thunk jumps through (observed).
    pub slot: u64,
    /// The library the slot's descriptor names (observed); empty for ELF.
    pub library: String,
    /// The import's name; absent for an import by ordinal.
    pub name: Option<String>,
    pub ordinal: Option<u16>,
}

impl Pe32ImportThunk {
    /// The import, as a question to a callee source.
    pub(crate) fn callee(&self) -> Callee<'_> {
        Callee::Import {
            library: &self.library,
            name: self.name.as_deref(),
            ordinal: self.ordinal,
        }
    }
}

/// What a name table says starts at an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// A function under the image's convention.
    Function,
    /// A function Go's function table lists: compiled Go code, entered
    /// through its register convention.
    Go,
    /// A part of another function the compiler split off under its own
    /// symbol (GCC's and LLVM's `name.cold`): it runs in that function's
    /// frame and jumps back into it, so a jump to it is not a call.
    Fragment,
}

/// Whether a symbol names a part a compiler split off another function:
/// GCC's `f.cold`, `f.cold.N` and LLVM's hot/cold splitting `f.cold.N`.
pub fn is_split_fragment(raw: &str) -> bool {
    raw.split('.').skip(1).any(|part| part == "cold")
}

/// A callee source without names or prototypes.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoCallees;

impl CalleeSource for NoCallees {}

/// The convention the lifter assumes for calls in an image, by format and
/// architecture. It mirrors the IR's own table, which is not exported.
pub fn convention_for_image(format: &str, architecture: &str) -> Option<CallConvention> {
    match (format, architecture) {
        ("elf" | "macho", "x86_64") => Some(CallConvention::SysvAmd64),
        ("pe", "x86_64") => Some(CallConvention::MicrosoftX64),
        ("elf" | "pe" | "macho", isa) if crate::aarch64::is_aarch64(isa) => {
            Some(CallConvention::Aapcs64)
        }
        ("elf", crate::riscv::RV64_ARCHITECTURE) => Some(CallConvention::RiscvLp64),
        ("elf" | "raw_region", architecture) => {
            crate::power::Variant::for_architecture(architecture)
                .map(crate::power_ir::convention)
                .or_else(|| {
                    crate::sparc::Variant::for_architecture(architecture)
                        .map(crate::sparc_ir::convention)
                })
                .or_else(|| {
                    (architecture == crate::avr::ARCHITECTURE).then_some(CallConvention::AvrGcc)
                })
                .or_else(|| {
                    crate::xtensa::is_xtensa(architecture)
                        .then(|| crate::xtensa_ir::convention(architecture))
                })
                .or_else(|| {
                    crate::mips64::Variant::for_architecture(architecture)
                        .map(crate::mips64_ir::convention)
                })
        }
        ("raw_firmware", architecture)
            if crate::m68k::Abi::for_architecture(architecture) == Some(crate::m68k::Abi::Gcc) =>
        {
            Some(CallConvention::M68kGcc)
        }
        _ => None,
    }
}

/// The vector registers a jump out of the function hands to a callee known
/// to read them. The builder names them also where no instruction of the
/// function does: `return exp(g(x));` is `call g; jmp exp`, and the argument
/// is what the first call left in the register.
pub(super) fn jump_inputs(
    ir: &FunctionIr,
    side: Option<&GraphSideInfo>,
    sites: &super::xmm_results::Sites,
) -> Vec<&'static str> {
    if sites.declared.is_empty() && sites.needed.is_empty() {
        return Vec::new();
    }
    let read = ir
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        // A call names them itself.
        .filter(|last| {
            !last
                .effects
                .iter()
                .any(|effect| matches!(effect, Effect::AbiCall { .. }))
        })
        .fold(0, |read, last| {
            let [declared, _] = sites.declared(last.address).to_le_bytes();
            read | declared | sites.needed(last.address)
        });
    let names = side
        .and_then(|side| match side.architecture.as_str() {
            // `needed` is empty where the file is not hard-float.
            "arm" => Some(CallConvention::Aapcs32Vfp),
            isa => convention_for_image(&side.format, isa),
        })
        .and_then(super::ssa_build::float_argument_registers)
        .unwrap_or(&[]);
    names
        .iter()
        .enumerate()
        .filter(|(index, _)| read & (1 << index) != 0)
        .map(|(_, root)| *root)
        .collect()
}

/// The registers a stub of the linker at `entry` hands on, in the order in
/// which its import declares the parameters. `None` where `entry` is no such
/// stub, nothing is declared, or a parameter is not in one register.
pub(super) fn stub_parameters(
    entry: u64,
    side: &GraphSideInfo,
    callees: &dyn CalleeSource,
) -> Option<Vec<&'static str>> {
    if !matches!(side.architecture.as_str(), "x86_64" | "aarch64") {
        return None;
    }
    let abi = AbiId::default_for(&side.format, &side.architecture)?;
    let callee = match callees.pe32_import_thunk(entry) {
        Some(import) => Callee::Slot(import.slot),
        None => Callee::Address(entry),
    };
    let declared = callees.fixed_prototype(&callee, None)?;
    let row = super::protos::by_row_id(super::protos::RowId(declared.row))?;
    let assignment = row
        .assign(abi)
        .filter(|assignment| assignment.status == super::abi::AssignStatus::Complete)?;
    let register = |param: &super::abi::ParamLoc| match &param.place {
        super::abi::Place::Regs(list) if param.certain => match list.as_slice() {
            &[root] => Some(root),
            _ => None,
        },
        _ => None,
    };
    assignment.params.iter().map(register).collect()
}

/// Whether functions of such an image ask what the functions they call read
/// of the vector registers (`CalleeSource::vector_argument_reads`): the
/// System V AMD64 convention, AAPCS64, and ELF ARM32 images that declare the
/// hard-float AAPCS32.
pub(crate) fn asks_vector_reads(format: &str, architecture: &str) -> bool {
    match architecture {
        "arm" => format == "elf",
        "aarch64" | "x86_64" => matches!(
            convention_for_image(format, architecture),
            Some(CallConvention::SysvAmd64 | CallConvention::Aapcs64)
        ),
        _ => false,
    }
}

/// Go's register convention (`ABIInternal`) on an architecture.
pub fn go_register_convention(architecture: &str) -> Option<CallConvention> {
    match architecture {
        "x86_64" => Some(CallConvention::GoInternalAmd64),
        isa if crate::aarch64::is_aarch64(isa) => Some(CallConvention::GoInternalArm64),
        _ => None,
    }
}

/// Whether the Go runtime tables list the function `ir` as the caller of one of
/// its calls. Every layer that asks for the convention of a function comes
/// here, and most functions have no such call, so all of it is looked at each
/// time: plain loops, which builds without optimization run three times as
/// fast as chained iterators.
fn calls_as_go(ir: &FunctionIr) -> bool {
    for block in &ir.blocks {
        for instruction in &block.instructions {
            for effect in &instruction.effects {
                if let Effect::AbiCall {
                    convention: CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64,
                    go_evidence: Some(evidence),
                    ..
                } = effect
                    && evidence.caller_entry == ir.entry
                {
                    return true;
                }
            }
        }
    }
    false
}

/// The convention a function's own interface is summarised under: Go's
/// register convention for a function the Go runtime tables list as the
/// caller of one of its calls, and the image's convention otherwise.
/// `profile` is the one the function is decompiled under.
pub fn function_convention(
    ir: &FunctionIr,
    side: Option<&GraphSideInfo>,
    profile: &SemanticProfile,
) -> Option<CallConvention> {
    let side = side?;
    // This model describes the current MIPS function's interface. Call sites
    // get their convention only from the delayed-transfer lifter, which knows
    // when the target and the entire delay pair support that assumption.
    if ir.schema_version >= crate::ir::MIPS_O32_IR_SCHEMA_VERSION
        && AbiId::default_for(&side.format, &side.architecture) == Some(AbiId::MipsO32)
    {
        return Some(CallConvention::MipsO32);
    }
    let go = go_register_convention(&side.architecture).filter(|_| calls_as_go(ir));
    match go.is_some() {
        true => go,
        false
            if ir.schema_version >= crate::ir::I386_ABI_IR_SCHEMA_VERSION
                && side.format == "pe"
                && side.architecture == "i386" =>
        {
            let rule =
                crate::x86_32_abi::ReadRule::for_outputs_025(profile.has_outputs_025_later());
            Some(crate::x86_32_abi::own_convention(
                rule,
                ir,
                &side.own_convention,
            ))
        }
        false => image_convention(ir.schema_version, side),
    }
}

/// The convention the lifter summarizes the calls of a graph under at IR
/// schema `schema`: [`convention_for_image`], and AAPCS32 for an ARM32
/// graph of a verified mode from IR schema 61 (`crate::ir::aapcs32_graph`),
/// which has no convention without a schema.
pub fn image_convention(schema: u32, side: &GraphSideInfo) -> Option<CallConvention> {
    if schema >= crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION
        && side.architecture == "arm"
        && side.arm_mode.is_some()
        && matches!(
            side.format.as_str(),
            "elf" | "raw_firmware" | "macho" | crate::gba::FORMAT
        )
    {
        return Some(if side.arm32_vfp_arguments {
            CallConvention::Aapcs32Vfp
        } else {
            CallConvention::Aapcs32
        });
    }
    convention_for_image(&side.format, &side.architecture)
}

/// Whether call recovery names what a call under `convention` leaves in
/// its first integer result register as a result of the call: the C
/// conventions' return register, and the first of Go's result registers
/// (see `ssa_build::integer_return_register`, where both are named).
pub fn names_integer_result(convention: CallConvention) -> bool {
    integer_return_register(convention).is_some()
}

/// The hard-float AAPCS32 at every call of an ARM32 function whose image
/// declares it (`GraphSideInfo::arm32_vfp_arguments`): the lift records
/// the integer `Aapcs32`, under which a call reads no VFP register and so
/// leaves no floating-point argument in the text; under `Aapcs32Vfp` it
/// also reads D0-D7. What a call preserves is the same.
pub fn assume_aapcs32_vfp(ir: &mut FunctionIr, side: Option<&GraphSideInfo>) {
    if !side.is_some_and(|side| side.arm32_vfp_arguments) {
        return;
    }
    for effect in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .flat_map(|instruction| &mut instruction.effects)
    {
        if let Effect::AbiCall { convention, .. } = effect
            && *convention == CallConvention::Aapcs32
        {
            *convention = CallConvention::Aapcs32Vfp;
        }
    }
}

/// Whether a call in the text rests on the convention: its arguments are
/// inferred by it, or one of them is in a VFP register.
pub(super) fn passes_vfp_arguments(function: &Function, table: &CallTable) -> bool {
    table.calls.iter().any(|call| {
        call.convention.is_some() && call.assumption.is_some()
            || call.args.iter().any(|argument| {
                matches!(argument.place, ArgPlace::Register(var)
                    if function.var_name(var).starts_with("arm_d"))
            })
    })
}

/// Whether an instruction of an ARM32 function reads or writes a register
/// in which the hard-float AAPCS32 passes arguments and results (D0-D7), or
/// may: what one that is not lifted uses is not known.
pub fn uses_vfp_arguments(ir: &FunctionIr, thumb: bool) -> bool {
    let argument = |variable: &Variable| {
        matches!(variable, Variable::Register { root } if root
            .strip_prefix("arm_d")
            .and_then(|number| number.parse::<u8>().ok())
            .is_some_and(|number| number < 8))
    };
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|instruction| is_vfp_or_neon(&instruction.bytes, thumb))
        .any(|instruction| {
            instruction.status != crate::ir::LiftStatus::Exact
                || instruction.effects.iter().any(|effect| {
                    super::ssa_build::registers_of(effect)
                        .is_none_or(|(reads, writes)| reads.iter().chain(&writes).any(&argument))
                })
        })
}

/// Whether instruction bytes, as hexadecimal text, are of the floating-point
/// or Advanced SIMD extension (Arm ARM, A5.6, A6.3 and A7).
pub(super) fn is_vfp_or_neon(bytes: &str, thumb: bool) -> bool {
    let Some(word) = bytes
        .get(..8)
        .and_then(|text| u32::from_str_radix(text, 16).ok())
    else {
        return false;
    };
    let (first, coprocessor, simd, element) = if thumb {
        let word = word.swap_bytes();
        let (first, second) = (word & 0xffff, word >> 16);
        (
            first & 0xec00 == 0xec00,
            second >> 8 & 0xf,
            first & 0xef00 == 0xef00,
            first & 0xff10 == 0xf900,
        )
    } else {
        let word = word.swap_bytes();
        (
            word >> 28 != 0xf && (word >> 25 & 7 == 6 || word >> 24 & 0xf == 0xe),
            word >> 8 & 0xf,
            word >> 25 == 0x79,
            word & 0xff10_0000 == 0xf400_0000,
        )
    };
    first && matches!(coprocessor, 10 | 11) || simd || element
}

/// The returns of an ARM32 function under the hard-float AAPCS32
/// (`GraphSideInfo::arm32_vfp_arguments`), by address: at each the builder
/// observes D0, where the convention returns a floating-point result, as
/// the floating-point return register (`ssa_build`, `emit::returned_at`).
pub fn arm32_vfp_returns(ir: &FunctionIr, side: Option<&GraphSideInfo>) -> Vec<u64> {
    if !side.is_some_and(|side| side.arm32_vfp_arguments) {
        return Vec::new();
    }
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|instruction| {
            instruction
                .effects
                .iter()
                .any(|effect| matches!(effect, Effect::Arm32Return { .. }))
        })
        .map(|instruction| instruction.address)
        .collect()
}

/// The register a call or a jump to `target` goes through: `bx r3`, `blr x2`,
/// `call rdx`, `jalr a5`. Compilers put a function pointer into the first
/// register no argument needs, often the next argument register. What it
/// holds is the callee's address, so it is no evidence of an argument there
/// or in a register before it, and an argument behind it would need it as
/// well, but for the gap [`arguments`] looks at. A pointer the call loads
/// from memory has none.
///
/// With branch protection an AArch64 tail call has to jump through X16 or
/// X17, so the pointer goes there from the register it was in: `mov x16, x2;
/// br x16`. That one is meant, as long as it still holds the pointer: only
/// this asks for `before`, the instructions in front of the call or jump in
/// its block.
pub(super) fn called_through<'a>(
    target: &'a crate::ir::ControlTarget,
    before: impl FnOnce() -> &'a [crate::ir::InstructionIr],
) -> Option<&'a crate::ir::RegisterName> {
    use crate::ir::{BinaryOp, ControlTarget, InstructionIr, Location, RegisterName, Value};
    /// The register whose copy the last write of `root` in `before` made,
    /// where nothing writes it afterwards.
    fn copied<'a>(before: &'a [InstructionIr], root: &str) -> Option<&'a RegisterName> {
        let mut written = Vec::new();
        for effect in before.iter().flat_map(|one| &one.effects).rev() {
            if let Effect::Write {
                destination: Location::Register { slice },
                value,
                ..
            } = effect
                && slice.root == root
            {
                // `mov x16, x2` is `orr x16, xzr, x2`.
                let source = match value {
                    Value::Binary {
                        op: BinaryOp::Or,
                        left,
                        right,
                        ..
                    } if matches!(left.as_ref(), Value::Constant { value: 0, .. }) => right,
                    value => value,
                };
                let Value::Read { location } = source else {
                    return None;
                };
                return match location.as_ref() {
                    Location::Register { slice } if slice.low_bit == 0 && slice.bits == 64 => {
                        let kept = !written.iter().any(|variable| {
                            matches!(variable, Variable::Register { root } if *root == slice.root)
                        });
                        kept.then_some(&slice.root)
                    }
                    _ => None,
                };
            }
            // A call keeps neither X16 nor X17.
            if matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. }) {
                return None;
            }
            written.extend(super::ssa_build::registers_of(effect)?.1);
        }
        None
    }
    /// The register whose whole value `value` is, but for the low bit a
    /// RISC-V jump clears.
    fn register(value: &Value) -> Option<&crate::ir::RegisterName> {
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } if slice.low_bit == 0 && slice.bits >= 32 => {
                    Some(&slice.root)
                }
                _ => None,
            },
            Value::Binary {
                op: BinaryOp::And,
                left,
                right,
                ..
            } if matches!(right.as_ref(), Value::Constant { .. }) => register(left),
            Value::Binary {
                op: BinaryOp::Add,
                left,
                right,
                ..
            } if matches!(right.as_ref(), Value::Constant { value: 0, .. }) => register(left),
            _ => None,
        }
    }
    let ControlTarget::Indirect { value } = target else {
        return None;
    };
    let root = register(value)?;
    if matches!(root.as_str(), "x16" | "x17") {
        return Some(copied(before(), root).unwrap_or(root));
    }
    Some(root)
}

/// The register each jump out of the function goes through, by its address
/// ([`called_through`]). A jump ends its block, on some CPUs with the
/// instruction in its delay slot behind it. One that leaves the function has
/// no successor, and at most the instruction behind it where it stands under
/// a condition, as `bxne r3` does. (A call does not end a block. The builder
/// asks for its register where it reaches the call.)
pub(super) fn jumps_through(ir: &FunctionIr) -> BTreeMap<u64, crate::ir::RegisterName> {
    let mut through = BTreeMap::new();
    for block in ir.blocks.iter().filter(|one| one.successors.len() < 2) {
        let end = block.instructions.len();
        for (index, instruction) in block.instructions.iter().enumerate().skip(end.max(2) - 2) {
            for effect in &instruction.effects {
                if let Effect::Branch { target, .. } = effect
                    && let Some(root) = called_through(target, || &block.instructions[..index])
                {
                    through.insert(instruction.address, root.clone());
                }
            }
        }
    }
    through
}

/// Which blocks hold Go's stack-growth call (`call runtime.morestack*; jmp
/// entry`), which restarts the function and returns no result: those whose
/// last instruction jumps to the entry, or whose only successor is such a
/// jump alone.
pub(crate) fn restarting_blocks(ir: &FunctionIr) -> Vec<bool> {
    let entry = ir.entry;
    let jumps_to_entry = |instructions: &[crate::ir::InstructionIr]| {
        instructions
            .last()
            .and_then(|last| super::tailcall::jump_destination(&last.effects))
            == Some(entry)
    };
    let alone: BTreeSet<u64> = ir
        .blocks
        .iter()
        .filter(|block| block.instructions.len() == 1 && jumps_to_entry(&block.instructions))
        .map(|block| block.start)
        .collect();
    ir.blocks
        .iter()
        .map(|block| {
            jumps_to_entry(&block.instructions)
                || matches!(block.successors[..], [next] if alone.contains(&next))
        })
        .collect()
}

/// Assume Go's register convention at every call from Go code whose callee
/// the runtime tables do not prove to use it. Returns how many calls
/// changed.
///
/// The lifter proves the convention of a direct call only when the
/// callee's table entry carries argument-liveness data, which the Go
/// compiler emits for few functions; every other call from a function the
/// table lists is `GoUnresolved`, which preserves nothing, not even the
/// stack pointer. The tables the lifter reads exist only from Go 1.18 on,
/// and from Go 1.17 on amd64 and Go 1.18 on arm64 compiled Go code calls
/// every function through its `ABIInternal` entry: an assembly function
/// with the stack convention is reached through a generated wrapper that
/// has the register one, and an indirect call (a closure or an interface
/// method) always uses it. So every such call is taken to follow
/// `ABIInternal`. This is an assumption about the callee, like the C
/// convention assumed in C code: the call keeps its Go evidence, which
/// still has no proven callee, and the built function records the
/// convention as inferred rather than unresolved.
pub fn assume_go_register_abi(ir: &mut FunctionIr, side: Option<&GraphSideInfo>) -> u32 {
    let Some(assumed) = side.and_then(|side| go_register_convention(&side.architecture)) else {
        return 0;
    };
    // Go's stack-growth call stays unresolved, for the builder to treat as
    // the restart it is (see `ssa_build`, `Plan::restarts`).
    let restarting = restarting_blocks(ir);
    let mut changed = 0;
    for (block, restarts) in ir.blocks.iter_mut().zip(restarting) {
        if restarts {
            continue;
        }
        for instruction in &mut block.instructions {
            for effect in &mut instruction.effects {
                if let Effect::AbiCall {
                    convention,
                    go_evidence: Some(_),
                    ..
                } = effect
                    && *convention == CallConvention::GoUnresolved
                {
                    *convention = assumed;
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// Turn the unknown `id` of register `var` into the integer result of the
/// call `call` in block `block`, placed right after the call and its
/// other results. The caller recounts uses.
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
        loc: RetLoc::Integer(var),
    };
    value.basis = Basis::Assumed;
    true
}

/// What a Go runtime routine with its own register contract changes, by
/// the routine's name in Go's function table: the registers it does not
/// preserve and the one it returns its result in.
///
/// The write barrier entry points (`runtime.gcWriteBarrier1` through
/// `runtime.gcWriteBarrier8`, Go 1.21 and later) do not follow the Go ABI:
/// by their own documentation in the runtime's assembly they reserve
/// buffer space for the write barrier and return a pointer to it in R25 on
/// arm64 and R11 on amd64, and clobber no other general-purpose register
/// except R27 on arm64; the call itself clobbers LR. The older single
/// `runtime.gcWriteBarrier` takes the slot and value in registers, returns
/// nothing and clobbers no general-purpose register.
///
/// `name` is the name as a callee source prints it, where the table's
/// `runtime.gcWriteBarrier2` reads `runtime_gcWriteBarrier2` (see
/// `callees::c_identifier`); both spellings are accepted. The caller makes
/// sure the name comes from Go's function table.
fn go_runtime_contract(
    name: &str,
    convention: CallConvention,
) -> Option<(&'static [&'static str], Option<&'static str>)> {
    // `runtime.spillArgs` (asm_arm64.s, asm_amd64.s) stores the integer
    // and floating-point argument registers to the buffer R20 (amd64: R12)
    // points to and changes no register: only the link register the call
    // itself writes.
    let base = name
        .strip_suffix(".abi0")
        .or_else(|| name.strip_suffix("_abi0"))
        .unwrap_or(name);
    if matches!(base, "runtime.spillArgs" | "runtime_spillArgs") {
        return match convention {
            CallConvention::GoInternalArm64 => Some((&["x30"], None)),
            CallConvention::GoInternalAmd64 => Some((&[], None)),
            _ => None,
        };
    }
    let rest = name
        .strip_prefix("runtime.gcWriteBarrier")
        .or_else(|| name.strip_prefix("runtime_gcWriteBarrier"))?;
    let numbered = match rest {
        "" => false,
        digit if digit.len() == 1 && matches!(digit.as_bytes()[0], b'1'..=b'8') => true,
        _ => return None,
    };
    match (convention, numbered) {
        (CallConvention::GoInternalArm64, true) => {
            Some((&["x16", "x17", "x25", "x27", "x30"], Some("x25")))
        }
        (CallConvention::GoInternalArm64, false) => Some((&["x16", "x17", "x30"], None)),
        (CallConvention::GoInternalAmd64, true) => Some((&["r11"], Some("r11"))),
        (CallConvention::GoInternalAmd64, false) => Some((&[], None)),
        _ => None,
    }
}

/// Let the general-purpose registers a Go runtime routine with its own
/// register contract preserves (see [`go_runtime_contract`]) pass through
/// calls to it, and name the register it returns its result in as the
/// call's result. Returns how many calls were treated so.
///
/// The builder left every register the assumed `ABIInternal` does not
/// preserve unknown after such a call, and the first result register as
/// its result. A register the routine preserves holds after the call what
/// it held before, which the call's argument list records for every input
/// register of the convention; reads of the unknown, or of the named
/// result, are replaced by that value. This is an assumption about the
/// callee, as the convention is, read from the routine's name.
pub fn keep_go_runtime_registers(function: &mut Function, callees: &dyn CalleeSource) -> u32 {
    // By call instruction: the call, what each kept register held before
    // it, and the register of its result.
    let mut calls: IdMap<InsnIx, (ValueId, Vec<(VarId, ValueId)>, Option<VarId>)> =
        Default::default();
    let mut blocks: IdMap<ValueId, usize> = IdMap::default();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let (Target::Direct { address }, Some(convention)) = (site.target, site.convention)
            else {
                continue;
            };
            // Only a routine Go's function table names has the runtime's
            // contract.
            if callees.start(address) != Some(Start::Go) {
                continue;
            }
            let Some((clobbered, result)) = callees
                .name(address)
                .and_then(|name| go_runtime_contract(&name, convention))
            else {
                continue;
            };
            let kept: Vec<(VarId, ValueId)> = site
                .args
                .iter()
                .filter_map(|arg| {
                    let ArgLoc::Register(var) = arg.loc;
                    match function.vars.get(usize::from(var)).map(|var| &var.variable) {
                        Some(Variable::Register { root })
                            if !clobbered.contains(&root.as_str())
                                && !root.starts_with("xmm")
                                && root != "rsp"
                                && root != "sp" =>
                        {
                            Some((var, arg.value))
                        }
                        _ => None,
                    }
                })
                .collect();
            let result = result.and_then(|root| register(function, root));
            if let Some(&instruction) = function.origins.members(value.origin).first() {
                calls.insert(instruction, (id, kept, result));
                blocks.insert(id, index);
            }
        }
    }
    if calls.is_empty() {
        return 0;
    }
    let by_call: IdMap<ValueId, InsnIx> = calls
        .iter()
        .map(|(&instruction, (call, _, _))| (*call, instruction))
        .collect();
    let mut forward: IdMap<ValueId, ValueId> = IdMap::default();
    // The named first result of a call, and the unknown of the register
    // the routine really returns in.
    let mut named: IdMap<ValueId, ValueId> = IdMap::default();
    let mut returned: IdMap<ValueId, ValueId> = IdMap::default();
    for (id, value) in function.values.iter().enumerate() {
        let id = id as ValueId;
        let (var, instruction) = match value.op {
            Op::Unknown { var, cause } if function.origins.members(value.origin) == [cause] => {
                (var, cause)
            }
            // A further result of Go's register convention the builder
            // named in a register the routine keeps: the value from before.
            Op::CallResult {
                call,
                loc: RetLoc::Live(var),
            } => match by_call.get(&call) {
                Some(&instruction) => (var, instruction),
                None => continue,
            },
            Op::CallResult {
                call,
                loc: RetLoc::Integer(var),
            } => match by_call.get(&call) {
                Some(&instruction) => {
                    named.insert(call, id);
                    (var, instruction)
                }
                None => continue,
            },
            _ => continue,
        };
        let Some((call, kept, result)) = calls.get(&instruction) else {
            continue;
        };
        if let Some(&(_, before)) = kept.iter().find(|(kept, _)| *kept == var) {
            forward.insert(id, before);
        } else if *result == Some(var) && matches!(value.op, Op::Unknown { .. }) {
            returned.insert(*call, id);
        }
    }
    // A kept register may hold, before one such call, what an earlier one
    // left: follow the chain, a bounded number of steps.
    let resolve = |mut id: ValueId| {
        for _ in 0..MAX_CHECK_CHAIN {
            match forward.get(&id) {
                Some(&next) => id = next,
                None => break,
            }
        }
        id
    };
    for value in &mut function.values {
        value.op.map_operands(resolve);
    }
    for block in &mut function.blocks {
        block.term.map_operands(resolve);
    }
    // The named first result now stands for the register the routine
    // returns in: it takes over that register's unknown.
    let mut renamed: IdMap<ValueId, ValueId> = IdMap::default();
    for (&call, &unknown) in &returned {
        let Op::Unknown { var, .. } = function.value(unknown).op else {
            continue;
        };
        let Some(&result) = named.get(&call) else {
            // Nothing read the first result register: the unknown itself
            // becomes the result.
            if let Some(&block) = blocks.get(&call) {
                make_result(function, block, call, unknown, var);
            }
            continue;
        };
        // The first result can stand for another register only when its
        // own reads were all given the value from before the call.
        if !forward.contains_key(&result) {
            continue;
        }
        function.values[result as usize].op = Op::CallResult {
            call,
            loc: RetLoc::Integer(var),
        };
        renamed.insert(unknown, result);
    }
    if !renamed.is_empty() {
        let rename = |id: ValueId| renamed.get(&id).copied().unwrap_or(id);
        for value in &mut function.values {
            value.op.map_operands(rename);
        }
        for block in &mut function.blocks {
            block.term.map_operands(rename);
        }
    }
    function.recount();
    calls.len() as u32
}

/// The bits of an argument register, for the conventions whose calls say
/// what the parameters are (semantic bits 116, 117, 123 and 124).
pub(super) fn call_evidence_bits(convention: CallConvention) -> Option<u16> {
    match convention {
        CallConvention::SysvAmd64 | CallConvention::MicrosoftX64 | CallConvention::Aapcs64 => {
            Some(64)
        }
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => Some(32),
        _ => None,
    }
}

/// Whether what the calls say of a parameter may type it. A register the
/// function only hands on is a parameter of low confidence. ARM evidence
/// (bits 116 and 117) comes from a callee that reads the register it is
/// handed on in, which settles that.
pub(super) fn call_evidence_types(convention: CallConvention, confidence: Confidence) -> bool {
    match convention {
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp | CallConvention::Aapcs64 => true,
        _ => confidence != Confidence::Low,
    }
}

/// Integer argument registers of a C convention, in parameter order.
pub fn argument_registers(convention: CallConvention) -> &'static [&'static str] {
    match convention {
        CallConvention::SysvAmd64 => &["rdi", "rsi", "rdx", "rcx", "r8", "r9"],
        CallConvention::MicrosoftX64 => &["rcx", "rdx", "r8", "r9"],
        CallConvention::Aapcs64 => &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
        CallConvention::MipsO32 => MIPS_O32.int_args,
        CallConvention::RiscvLp64 => super::abi::RISCV_LP64D.int_args,
        CallConvention::Ppc64ElfV2 => super::abi::PPC64_ELFV2.int_args,
        CallConvention::Ppc64ElfV1 => super::abi::PPC64_ELFV1.int_args,
        CallConvention::CellPpuIlp32 => super::abi::CELL_PPU_ILP32.int_args,
        CallConvention::Ppc32Sysv => super::abi::PPC32_SYSV.int_args,
        CallConvention::Sparc32 => super::abi::SPARC32.int_args,
        CallConvention::Sparc64 => super::abi::SPARC64.int_args,
        CallConvention::XtensaCall0 | CallConvention::XtensaWindowed => {
            &["xt_a2", "xt_a3", "xt_a4", "xt_a5", "xt_a6", "xt_a7"]
        }
        CallConvention::XtensaCall4 => &["xt_a6", "xt_a7", "xt_a8", "xt_a9", "xt_a10", "xt_a11"],
        CallConvention::XtensaCall8 => {
            &["xt_a10", "xt_a11", "xt_a12", "xt_a13", "xt_a14", "xt_a15"]
        }
        CallConvention::XtensaCall12 => &["xt_a14", "xt_a15"],
        // avr-gcc: one pair per argument of up to 16 bits, from r25:r24 down.
        CallConvention::AvrGcc => &[
            "avr_w24", "avr_w22", "avr_w20", "avr_w18", "avr_w16", "avr_w14", "avr_w12", "avr_w10",
            "avr_w8",
        ],
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => super::abi::MIPS32_O32.int_args,
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => super::abi::MIPS_N64.int_args,
        // Go's register ABI (`ABIInternal`, Go 1.17 and later): the integer
        // argument registers in assignment order, as the Go internal ABI
        // specification lists them.
        CallConvention::GoInternalAmd64 => {
            &["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"]
        }
        CallConvention::GoInternalArm64 => &[
            "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15",
        ],
        CallConvention::GoStackI386
        | CallConvention::GoUnresolved
        | CallConvention::GoMorestackAmd64
        | CallConvention::GoMorestackArm64
        | CallConvention::GoWriteBarrierAmd64
        | CallConvention::GoWriteBarrierArm64 => &[],
        CallConvention::I386(call) => call.kind.argument_registers(),
        // 68000 family, GCC: every argument is on the stack.
        CallConvention::M68kGcc => &[],
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => {
            &["arm_r0", "arm_r1", "arm_r2", "arm_r3"]
        }
    }
}

pub fn stack_pointer(convention: CallConvention) -> Option<&'static str> {
    match convention {
        CallConvention::SysvAmd64
        | CallConvention::MicrosoftX64
        | CallConvention::GoInternalAmd64 => Some("rsp"),
        CallConvention::Aapcs64 | CallConvention::GoInternalArm64 => Some("sp"),
        CallConvention::MipsO32 => Some(MIPS_O32.stack_pointer),
        CallConvention::RiscvLp64 => Some("sp"),
        CallConvention::Ppc64ElfV2 | CallConvention::Ppc64ElfV1 | CallConvention::CellPpuIlp32 => {
            Some("ppc_r1")
        }
        CallConvention::Ppc32Sysv => Some("ppc32_r1"),
        CallConvention::Sparc32 => Some(super::abi::SPARC32.stack_pointer),
        CallConvention::Sparc64 => Some(super::abi::SPARC64.stack_pointer),
        CallConvention::AvrGcc => Some("avr_sp"),
        CallConvention::M68kGcc => Some("m68k_sp"),
        CallConvention::XtensaCall0
        | CallConvention::XtensaWindowed
        | CallConvention::XtensaCall4
        | CallConvention::XtensaCall8
        | CallConvention::XtensaCall12 => Some("xt_a1"),
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => Some("mips32_r29"),
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => Some("mips64_r29"),
        CallConvention::I386(_) => Some("esp"),
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => Some("arm_r13"),
        _ => None,
    }
}

/// Offset from the stack pointer at a call instruction to the first
/// stack-passed argument, after any caller-allocated register home space.
pub fn outgoing_stack_base(convention: CallConvention) -> Option<i64> {
    match convention {
        CallConvention::MicrosoftX64 => Some(0x20),
        CallConvention::SysvAmd64 | CallConvention::Aapcs64 | CallConvention::RiscvLp64 => Some(0),
        CallConvention::MipsO32 => Some(i64::from(MIPS_O32.shadow)),
        CallConvention::Ppc64ElfV2
        | CallConvention::Ppc64ElfV1
        | CallConvention::CellPpuIlp32
        | CallConvention::Ppc32Sysv
        | CallConvention::Sparc32
        | CallConvention::Sparc64 => Some(power_stack_base(convention)),
        // AVR pushes post-decrement: the first stack argument is the byte
        // above the free one SP addresses.
        CallConvention::AvrGcc => Some(1),
        // Xtensa: stack arguments start at the stack pointer.
        CallConvention::XtensaCall0
        | CallConvention::XtensaWindowed
        | CallConvention::XtensaCall4
        | CallConvention::XtensaCall8
        | CallConvention::XtensaCall12 => Some(0),
        // MIPS: no pushed return address; O32 keeps a 16-byte home area.
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => {
            Some(i64::from(super::abi::MIPS32_O32.shadow))
        }
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => Some(0),
        // i386: the arguments start at the stack pointer of the call.
        CallConvention::I386(_) => Some(0),
        // 68000 family: likewise.
        CallConvention::M68kGcc => Some(0),
        // AAPCS32: a call pushes nothing; the first stack argument is at SP.
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => Some(0),
        _ => None,
    }
}

/// Offset from the stack pointer at function entry to the first
/// stack-passed parameter. An x86-64 call pushes the return address, and
/// the Microsoft convention's home space follows it. MIPS O32 puts its
/// link address in a register and allocates four words of home space.
pub fn incoming_stack_base(convention: CallConvention) -> Option<i64> {
    match convention {
        CallConvention::MicrosoftX64 => Some(0x28),
        CallConvention::SysvAmd64 => Some(8),
        CallConvention::Aapcs64 | CallConvention::RiscvLp64 => Some(0),
        CallConvention::MipsO32 => Some(i64::from(MIPS_O32.shadow)),
        CallConvention::Ppc64ElfV2
        | CallConvention::Ppc64ElfV1
        | CallConvention::CellPpuIlp32
        | CallConvention::Ppc32Sysv
        | CallConvention::Sparc32
        | CallConvention::Sparc64 => Some(power_stack_base(convention)),
        // Above the two-byte return address the call pushed.
        CallConvention::AvrGcc => Some(3),
        CallConvention::XtensaCall0
        | CallConvention::XtensaWindowed
        | CallConvention::XtensaCall4
        | CallConvention::XtensaCall8
        | CallConvention::XtensaCall12 => Some(0),
        // MIPS: no pushed return address; O32 keeps a 16-byte home area.
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => {
            Some(i64::from(super::abi::MIPS32_O32.shadow))
        }
        CallConvention::MipsN32
        | CallConvention::MipsN32Be
        | CallConvention::MipsN64
        | CallConvention::MipsN64Be => Some(0),
        // i386: above the four-byte return address.
        CallConvention::I386(_) => Some(4),
        // 68000 family: likewise.
        CallConvention::M68kGcc => Some(4),
        // AAPCS32: the return address is in LR, so the first stack
        // parameter is at the entry SP.
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => Some(0),
        _ => None,
    }
}

/// Offset of the first stack-only argument from the stack pointer at the
/// call (PowerPC pushes no return address): the linkage area, then on the
/// 64-bit ABIs the parameter save doublewords of r3-r10.
fn power_stack_base(convention: CallConvention) -> i64 {
    let model = match convention {
        CallConvention::Ppc64ElfV2 => &super::abi::PPC64_ELFV2,
        CallConvention::Ppc64ElfV1 => &super::abi::PPC64_ELFV1,
        CallConvention::CellPpuIlp32 => &super::abi::CELL_PPU_ILP32,
        // SPARC: the register save area and the argument home slots.
        CallConvention::Sparc32 => &super::abi::SPARC32,
        CallConvention::Sparc64 => &super::abi::SPARC64,
        _ => &super::abi::PPC32_SYSV,
    };
    i64::from(model.stack_arg_base) + i64::from(model.shadow)
}

/// Scalar stack argument stride used by the caller and callee heuristics.
pub(crate) fn stack_argument_slot_bytes(convention: CallConvention) -> i64 {
    match convention {
        CallConvention::MipsO32 => i64::from(MIPS_O32.stack_slot),
        CallConvention::Ppc32Sysv => i64::from(super::abi::PPC32_SYSV.stack_slot),
        CallConvention::Sparc32 => i64::from(super::abi::SPARC32.stack_slot),
        CallConvention::AvrGcc => 2,
        CallConvention::XtensaCall0
        | CallConvention::XtensaWindowed
        | CallConvention::XtensaCall4
        | CallConvention::XtensaCall8
        | CallConvention::XtensaCall12 => 4,
        CallConvention::Mips32O32 | CallConvention::Mips32O32Be => {
            i64::from(super::abi::MIPS32_O32.stack_slot)
        }
        CallConvention::I386(_)
        | CallConvention::Aapcs32
        | CallConvention::Aapcs32Vfp
        | CallConvention::M68kGcc => 4,
        _ => 8,
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArgPlace {
    Register(VarId),
    /// Bytes above the stack pointer at the call instruction.
    Stack {
        offset: u32,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveredArg {
    pub place: ArgPlace,
    pub value: ValueId,
    pub confidence: Confidence,
    /// The argument is passed in an XMM register (Microsoft x64, semantic
    /// row 74): what its low lane holds. `value` is then that lane where
    /// the function has it as a value of its own, and otherwise the whole
    /// register, of which the printer shows the lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float: Option<FloatLane>,
    /// The declaration of the callee gives this position a floating-point
    /// parameter, and what the function wrote there is none of that width
    /// (`win64`). The text shows the argument as unknown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unknown: bool,
}

/// What a floating-point argument or return register holds, by the width
/// of the instruction that wrote it. The convention passes a `float` or a
/// `double` in the low lane of an XMM register; which of the two is not
/// recorded anywhere, so it is inferred from the scalar width the function
/// wrote (`ss` forms and 32-bit moves: 32 bits; `sd` forms and 64-bit
/// moves: 64 bits) and not claimed where the function wrote the register
/// some other way.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FloatLane {
    /// The low 32 bits, written by a single-precision instruction.
    Float,
    /// The low 64 bits, written by a double-precision instruction.
    Double,
    /// The whole register: the width of what is passed is not known.
    Register,
}

impl FloatLane {
    pub const fn bits(self) -> u16 {
        match self {
            Self::Float => 32,
            Self::Double => 64,
            Self::Register => 128,
        }
    }

    pub(crate) const fn of_bits(bits: u16) -> Option<Self> {
        match bits {
            32 => Some(Self::Float),
            64 => Some(Self::Double),
            _ => None,
        }
    }
}

/// What the XMM register value `value` holds for the convention: the
/// scalar lane an instruction wrote into its low end, or the register as a
/// whole where the function only hands on what it received (an entry
/// value, what a call left) or a constant. `None` for anything else: the
/// result of a packed instruction, a 128-bit load, a bitwise operation on
/// two such values. That is a vector, which the convention passes no
/// floating-point argument as, and it is not shown as one.
///
/// A bitwise operation (ANDPS, XORPS, ORPS: the idioms for an absolute
/// value and a negation) on a scalar lane and a mask keeps the lane.
///
/// A packed conversion of a register whose low lane alone an instruction
/// wrote converts that scalar, as MSVC does to avoid a dependency on the
/// destination (`cvtpd2ps xmm0, xmm0` for a double to a float, `movd xmm0,
/// eax; cvtdq2pd xmm0, xmm0` for an integer to a double): its low lane is
/// the scalar result. The conversions to integers leave integers.
///
/// Where paths meet, a scalar lane one path wrote is the lane of the join
/// when the other paths hand the register on whole; two different scalar
/// lanes leave the join a register.
///
/// Joins that lead into each other are one ([`super::float_lanes`], semantic
/// profile bit 60). Before, a join was followed on its own, and one that took
/// another one back had no lane.
fn written_lane(function: &Function, value: ValueId, depth: u8) -> Option<FloatLane> {
    match &function.value(value).op {
        Op::Phi { .. } if function.joined_lanes => super::float_lanes::joined_lane(function, value),
        Op::Phi { inputs, .. } if depth < 4 && inputs.len() <= 16 => {
            let mut lane = None;
            for &(_, input) in inputs.iter() {
                if input == value {
                    continue;
                }
                let here = written_lane(function, input, depth + 1)?;
                lane = Some(match lane {
                    Some(FloatLane::Register) | None => here,
                    Some(known) if here == FloatLane::Register || here == known => known,
                    Some(_) => return Some(FloatLane::Register),
                });
            }
            lane
        }
        Op::Phi { .. } => None,
        _ => own_lane(function, value, depth < 4, &mut |value| {
            written_lane(function, value, depth + 1)
        }),
    }
}

/// Whether `value` has a second `float` of its own above the first, put there
/// by a vector instruction (`unpcklps xmm0, xmm1`, `shufps`): a complex number
/// or a structure of two `float` in the low half of XMM0. One element that is
/// moved down is there twice (`shufps xmm0, xmm0, 0x55`), and a sum made
/// behind that writes the first element alone: both are one `float`.
pub(super) fn joins_two_singles(function: &Function, value: ValueId) -> bool {
    /// What is or-ed together below bit 32, and from there on.
    #[derive(Default)]
    struct Halves {
        low: Option<ValueId>,
        high: Option<ValueId>,
    }
    fn collect(function: &Function, value: ValueId, depth: u8, halves: &mut Halves) {
        match &function.value(value).op {
            Op::Bin(BinaryOp::Or, a, b) if depth < 4 => {
                collect(function, *a, depth + 1, halves);
                collect(function, *b, depth + 1, halves);
            }
            Op::Bin(BinaryOp::ShiftLeft, moved, by) => {
                if matches!(&function.value(*by).op, Op::Const(by) if by.get() == 32) {
                    halves.high = Some(*moved);
                }
            }
            _ => halves.low = Some(value),
        }
    }
    let found = function.value(value);
    if found.bits != 128 || !matches!(found.op, Op::Bin(BinaryOp::Or, ..)) {
        return false;
    }
    let mut halves = Halves::default();
    collect(function, value, 0, &mut halves);
    let mut budget = super::switch::MAX_SAME_NODES;
    halves.high.is_some_and(|high| {
        halves
            .low
            .is_none_or(|low| !super::switch::same_value(function, low, high, &mut budget))
    })
}

/// [`written_lane`] of a value that is no join. What it is made of is asked
/// with `lane`, if it is to be `followed`.
pub(super) fn own_lane(
    function: &Function,
    value: ValueId,
    followed: bool,
    lane: &mut dyn FnMut(ValueId) -> Option<FloatLane>,
) -> Option<FloatLane> {
    match &function.value(value).op {
        Op::Ext { signed: false, v } | Op::Insert { lo: 0, v, .. } => {
            FloatLane::of_bits(function.value(*v).bits)
        }
        Op::LiveIn(_) | Op::CallResult { .. } => Some(FloatLane::Register),
        Op::Const(_) => {
            Some(super::left_floats::constant_lane(function, value).unwrap_or(FloatLane::Register))
        }
        Op::Bin(BinaryOp::And | BinaryOp::Or | BinaryOp::Xor, a, b) if followed => {
            let mut scalar =
                |value: ValueId| lane(value).filter(|lane| *lane != FloatLane::Register);
            let found = match (scalar(*a), scalar(*b)) {
                (Some(left), Some(right)) => (left == right).then_some(left),
                (lane, None) | (None, lane) => lane,
            };
            match found {
                Some(FloatLane::Float) if joins_two_singles(function, value) => {
                    Some(FloatLane::Double)
                }
                found => found,
            }
        }
        Op::Result { of, index } => {
            let Op::Intrinsic { name, args } = &function.value(*of).op else {
                return None;
            };
            let super::hir::IntrinsicDef::Effect {
                effect,
                reads,
                writes,
                ..
            } = function.intrinsics.get(*name as usize)?
            else {
                return None;
            };
            let written = writes.get(usize::from(*index))?;
            match effect.as_ref() {
                Effect::X86Float {
                    op, bits, register, ..
                } => {
                    if !function.var_is(*written, &register.root)
                        || op.to_integer()
                        || op.is_comparison()
                    {
                        return None;
                    }
                    if op.is_packed() {
                        use crate::ir::X86FloatOp::{PackedFromSigned, PackedNarrow, PackedWiden};
                        // The lane the scalar idiom converts from.
                        let from = match op {
                            PackedNarrow => FloatLane::Double,
                            PackedWiden | PackedFromSigned => FloatLane::Float,
                            _ => return None,
                        };
                        let source = reads
                            .iter()
                            .zip(args.iter())
                            .find(|&(&var, _)| function.var_name(var).starts_with("xmm"))
                            .map(|(_, &arg)| arg)?;
                        return (followed && lane(source) == Some(from))
                            .then(|| FloatLane::of_bits(*bits))
                            .flatten();
                    }
                    FloatLane::of_bits(*bits)
                }
                // A scalar AArch64 operation writes the low lane of an
                // S/D-sized value into the whole V register; a comparison
                // writes the flags and no register.
                Effect::Aarch64Float {
                    op,
                    bits,
                    destination,
                    ..
                } => {
                    let destination = destination.as_ref()?;
                    (!op.is_comparison() && function.var_is(*written, &destination.root))
                        .then(|| FloatLane::of_bits(*bits))
                        .flatten()
                }
                // The same for an integer it converts, with or without
                // fraction bits.
                Effect::Aarch64FloatFixed {
                    op,
                    destination,
                    floating_bits,
                    ..
                } if function.late_float_results => {
                    let destination = destination.as_ref()?;
                    (op.to_integer_rounding().is_none()
                        && function.var_is(*written, &destination.root))
                    .then(|| FloatLane::of_bits(*floating_bits))
                    .flatten()
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The value shown for the XMM register value `value` as a floating-point
/// argument or return value, and its lane: the lane itself where the
/// register holds it extended with zeroes (a scalar load, a 32- or 64-bit
/// move), which is the same number; otherwise the register.
///
/// `None` when the register holds a vector (see [`written_lane`]) or is
/// not 128 bits wide.
pub(super) fn float_lane(function: &Function, value: ValueId) -> Option<(ValueId, FloatLane)> {
    if function.value(value).bits != 128 || function.value(value).class != Class::Int {
        return None;
    }
    if let Op::Ext { signed: false, v } = &function.value(value).op
        && function.value(*v).class == Class::Int
        && let Some(lane) = FloatLane::of_bits(function.value(*v).bits)
    {
        return Some((*v, lane));
    }
    Some((value, written_lane(function, value, 0)?))
}

/// [`held`] for an XMM argument register: a value the function moved
/// there is set, also when it is what an earlier call returned.
fn float_held(function: &Function, arg: &Arg) -> Held {
    let ArgLoc::Register(var) = arg.loc;
    // Most walks meet a few joins: the lists stay on the stack.
    let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::SmallVec::new();
    let mut work: smallvec::SmallVec<[(ValueId, u8); 16]> = smallvec::smallvec![(arg.value, 0u8)];
    let mut result = Held::Entry;
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Unknown { .. } => return Held::Unknown,
            Op::LiveIn(same) if *same == var => {
                if depth == 0 && arg.written {
                    result = Held::Set;
                }
            }
            Op::Phi { inputs, .. } if depth < 6 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            // A join too deep to follow is not known to be set.
            Op::Phi { .. } => return Held::Unknown,
            _ => result = Held::Set,
        }
    }
    result
}

/// The XMM argument registers of a Microsoft x64 call (bit N for XMM N)
/// whose position is ambiguous: the recovered argument list `args` shows
/// the integer register of that position, which holds what the function
/// received (`this` handed on, say) or a leftover, while an instruction
/// read the XMM register after writing it (`Arg::spare`), so it may be a
/// temporary of that computation or the argument. Either may be the
/// argument; [`float_arguments`] shows the integer register, and the
/// function keeps its floating-point issue. A position past the list
/// needs no argument, and its XMM register is a temporary.
pub(super) fn ambiguous_floats(function: &Function, site: &CallSite, args: &[RecoveredArg]) -> u8 {
    if site.convention != Some(CallConvention::MicrosoftX64) {
        return 0;
    }
    let integers = argument_registers(CallConvention::MicrosoftX64);
    let listed = |root: &str| {
        let var = register(function, root)?;
        site.args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
    };
    let mut mask = 0;
    for (index, root) in super::ssa_build::MICROSOFT_X64_FLOAT_ARGUMENTS
        .iter()
        .enumerate()
    {
        let Some(arg) = listed(root) else {
            continue;
        };
        let Some(integer_root) = integers.get(index) else {
            continue;
        };
        // The list shows the integer register at this position.
        let shown = args.get(index).is_some_and(|shown| {
            shown.float.is_none()
                && matches!(shown.place, ArgPlace::Register(var)
                    if function.var_is(var, integer_root))
        });
        if !shown
            || arg.declared == Declared::Only
            || !arg.spare
            || float_held(function, arg) != Held::Set
            || float_lane(function, arg.value).is_none()
        {
            continue;
        }
        let ambiguous = match listed(integer_root).map(|integer| (integer, held(function, integer)))
        {
            Some((_, Held::Entry)) => true,
            Some((integer, Held::Set)) => leftover(function, integer.value, false),
            _ => false,
        };
        if ambiguous {
            mask |= 1 << index;
        }
    }
    mask
}

/// Whether an instruction of the function reads `value` as an operand:
/// not a candidate argument list, not what an exit observes, not a join.
pub(super) fn read_by_an_instruction(function: &Function, value: ValueId) -> bool {
    function.blocks.iter().any(|block| {
        let target = |site: &CallSite| matches!(site.target, Target::Indirect { value: target } if target == value);
        block.body.iter().any(|&id| match &function.value(id).op {
            Op::Call(site) => target(site),
            Op::Phi { .. } => false,
            op => {
                let mut found = false;
                op.for_each_operand(|operand| found |= operand == value);
                found
            }
        }) || match &block.term {
            Terminator::Branch { cond, .. } => *cond == value,
            Terminator::Switch { sel, .. } => *sel == value,
            Terminator::IndirectJump { target, .. } => *target == value,
            Terminator::TailCall { site, .. } => target(site),
            _ => false,
        }
    })
}

/// Whether what an integer register holds at a call or a return is a
/// leftover of other work and not a value the function made for that
/// place: on every path it is the entry value, what a call or an unmodeled
/// instruction left, or a value an instruction of the function reads. A
/// value nothing reads, a constant and (at a call) the result of an
/// earlier call moved into the register were put there on purpose. At a
/// return, what an earlier call left in the return register and the entry
/// stack pointer (`mov rax, rsp` of a prologue) are leftovers.
pub(super) fn leftover(function: &Function, value: ValueId, at_return: bool) -> bool {
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![(value, 0u8)];
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Phi { inputs, .. } if depth < 6 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            Op::Phi { .. } => return false,
            Op::CallResult { .. } if at_return => {}
            Op::LiveIn(var) if at_return && function.var_is(*var, "rsp") => {}
            // Below a join: a path on which the function did not set the
            // register.
            Op::LiveIn(_) | Op::Unknown { .. } if depth > 0 => {}
            op if op.is_leaf() || matches!(op, Op::CallResult { .. }) => return false,
            _ => {
                if !read_by_an_instruction(function, id) {
                    return false;
                }
            }
        }
    }
    true
}

/// The floating-point arguments of a Microsoft x64 call, by position: the
/// XMM register of a position when the call lists it (the builder does so
/// only where it holds a value nothing else shows, `xmm_results`) and the
/// function set it on every path. The convention passes the argument of a
/// position in its integer register or in its XMM register, never in both
/// (a variadic callee's duplicate aside), so a value written into XMM N
/// and not read again before the call is argument N. Where the function
/// also set the integer register of that position for the call alone, the
/// two contend and neither is taken here: the position keeps its integer
/// register and the function its floating-point issue. A register that
/// holds a vector is not taken either ([`float_lane`]).
///
/// A register an instruction read after writing it (`Arg::spare`) holds an
/// argument or a temporary. It is taken, as uncertain, only where the
/// integer register of its position holds no known value (what a call
/// left there), and it does not extend the argument list. Where the
/// integer register holds the function's entry value (a method hands
/// `this` on in RCX) or a leftover, it is shown instead and the position
/// is ambiguous ([`ambiguous_floats`]).
///
/// Each entry is the register's argument record, the value shown, its
/// lane, and whether it is uncertain.
fn float_arguments<'a>(
    function: &Function,
    site: &'a CallSite,
    convention: CallConvention,
    state: &[Option<(&Arg, Held)>],
) -> Vec<Option<(&'a Arg, ValueId, FloatLane, bool)>> {
    if convention != CallConvention::MicrosoftX64 {
        return Vec::new();
    }
    super::ssa_build::MICROSOFT_X64_FLOAT_ARGUMENTS
        .iter()
        .enumerate()
        .map(|(index, root)| {
            let var = register(function, root)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            // Listed for a declaration that turned out not to apply.
            if arg.declared == Declared::Only || float_held(function, arg) != Held::Set {
                return None;
            }
            let (value, lane) = float_lane(function, arg.value)?;
            // A register that may be a temporary gives way to an integer
            // register the position has at all, also one that still holds
            // the function's entry value (`this` handed on to a method).
            let contended = match state.get(index).copied().flatten() {
                Some((integer, Held::Set)) => {
                    arg.spare || !leftover(function, integer.value, false)
                }
                Some(_) => arg.spare,
                None => false,
            };
            (!contended).then_some((arg, value, lane, arg.spare))
        })
        .collect()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CalleeKind {
    /// An observed import slot names the callee.
    Import,
    /// A symbol names the function at the target address.
    Symbol,
    /// A direct target without a name: printed as `sub_<address>`.
    Address,
    /// The target is a computed value.
    Indirect,
}

/// Why a call has a register beside its arguments
/// ([`RecoveredCall::carried`]), and so where the text shows it.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CarriedAs {
    /// The function set the return register, in which the convention passes
    /// nothing. Shown under its name behind the arguments.
    #[default]
    ReturnRegister,
    /// The address the callee writes its result to. Shown as the first
    /// argument.
    ResultAddress,
    /// The callee reads it, or is taken to, and the convention passes no
    /// argument in it. Shown under its name behind the arguments.
    Input,
}

impl CarriedAs {
    fn is_return_register(&self) -> bool {
        *self == Self::ReturnRegister
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecoveredCall {
    pub instruction: InsnIx,
    pub kind: CalleeKind,
    /// The name the call is printed under. An indirect call has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Index into the function's observed import uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<u64>,
    /// The pointer slot an indirect call loads its target from, when a
    /// table names the import bound to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<CallConvention>,
    pub args: Vec<RecoveredArg>,
    pub arity: Source,
    /// Why a fixed arity is trusted beyond the general prototype database.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_evidence: Option<SignatureEvidence>,
    #[serde(skip)]
    pub(super) incomplete_arguments: bool,
    /// The call's constant format string takes an argument that is not in
    /// `args` ([`report_formats`]).
    #[serde(skip)]
    pub(super) format_unmet: bool,
    /// The declaration of the callee takes a number in core registers (the
    /// base AAPCS32), and not all of the words it asks for are in `args`.
    #[serde(skip)]
    pub(super) words_unmet: bool,
    /// An argument register that the callee's code uses and `args` leaves out,
    /// because what stands there is not known.
    #[serde(skip)]
    pub(super) register_unmet: Option<&'static str>,
    /// What stands in R2 or R3 may be an argument that is not in `args`
    /// ([`arm::Behind::Open`]).
    #[serde(skip)]
    pub(super) pair_unmet: bool,
    /// The callee's code reads a word of the arguments on the stack that is not
    /// in `args` ([`arm::stack_arguments`]).
    #[serde(skip)]
    pub(super) slot_unmet: bool,
    /// System V stack slots the callee reads but mixed integer and XMM
    /// arguments prevented us from placing. Their stores remain visible.
    #[serde(skip)]
    pub(super) unplaced_sysv_slots: u32,
    /// The valid-C layer: the argument count is inferred, from the
    /// registers the caller set or those the callee's own body reads, and
    /// the text says so even when the list is empty.
    #[serde(skip)]
    pub(super) inferred_arity: bool,
    /// XMM argument registers (bit N for XMM N) that hold a value the
    /// function computed and may equally be a temporary, at a position
    /// whose integer register may be the argument instead
    /// ([`ambiguous_floats`]). The text shows neither as the other, and the
    /// function keeps its floating-point issue (`xmm_results::discharge`).
    #[serde(skip)]
    pub(super) float_withheld: u8,
    /// What the text says about the floating-point arguments of an AArch64
    /// or hard-float ARM32 call (`arm::arguments`), or of a System V AMD64
    /// call of a function of the image (`x64::callee_arguments`).
    #[serde(skip)]
    pub(super) arm_floats: arm::Outcome,
    /// Some arguments are shown as ones the callee may not take (`/*?*/`)
    /// because only the state of the registers speaks for them (0.2.5
    /// outputs). They make no parameter of this function
    /// (`summary::real_uses`).
    #[serde(skip)]
    pub(super) marked: bool,
    /// The arguments of which the function wrote only the low bits, each
    /// with the register whose entry value the rest holds
    /// (`i386::narrow_leftovers`). The text says so behind the argument.
    #[serde(skip)]
    pub(super) narrowed: Vec<(ArgPlace, VarId)>,
    #[serde(skip)]
    pub(super) hide_arguments: bool,
    /// A tail call whose result, handed on to this function's caller, is a
    /// floating-point one (`arm32_float_results`). The text says so.
    #[serde(skip)]
    pub(super) float_result: bool,
    /// The integer result is the low 32 of the bits of a floating-point value
    /// of this width (`arm32_float_results`).
    #[serde(skip)]
    pub(super) float_bits: Option<u8>,
    /// The selector stub does not prove the method's full arity, but x0 is
    /// still its receiver. Keep that one observed input in the text.
    #[serde(skip)]
    pub(super) show_objc_receiver: bool,
    /// The value holding the integer result, when the convention names one
    /// and something may read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<ValueId>,
    /// A jump to the callee: it returns to this function's caller.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tail: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumption: Option<AssumptionId>,
    /// What the convention's return register held at the call, when the
    /// function computed it on every path and nothing but the call can
    /// read it. The convention passes nothing there, so a compiler that
    /// sets it for the call contradicts the assumed convention: the callee
    /// reads the register (an indirect-call guard is handed its target
    /// this way, a stack probe its size) or leaves it in place. The value
    /// is shown with the call instead of being dropped as dead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carried: Option<RecoveredArg>,
    #[serde(default, skip_serializing_if = "CarriedAs::is_return_register")]
    pub carried_as: CarriedAs,
    /// The registers the callee reads although the convention passes nothing
    /// in them (`entry_registers`), shown under their names behind the
    /// arguments. They count as none of these.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<RecoveredArg>,
    /// The callee declares the address it writes its result to, and what the
    /// register holds here is not known (`result_addresses`). The text names it
    /// as an unknown in front of the arguments, so that each of these stands
    /// where the callee declares it.
    #[serde(skip)]
    pub(super) address_unknown: bool,
    /// The call has the shape of a stack-cookie check and is taken to
    /// leave the return register as it was: see `keep_checked_results`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keeps_result: bool,
    /// The callee is the Microsoft x64 stack probe, recognised from its
    /// code (`MsvcX64Helper::StackProbe`), and the call was built with the
    /// probe's contract: every register, the return register with the size
    /// included, comes back as it was. `carried` is the size.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stack_probe: bool,
    /// An Objective-C message send whose selector argument (x1 / rsi) is
    /// loaded from a selector reference: the selector it holds (observed).
    /// The argument is printed as the selector's string literal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    /// Arguments of an Objective-C runtime call loaded from a class
    /// reference, by position, with the class it names (observed). Shown as
    /// a comment after the argument.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arg_classes: Vec<(u32, String)>,
    /// The routine the call instruction reaches when the name is that of
    /// the target it forwards to: `_guard_dispatch_icall` for a CFG
    /// dispatch whose target register holds a known callee.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    /// The name is inferred, not read from a table: what it rests on
    /// (`vtable_slot`, `entry_argument`, `libid:<rule>`; see
    /// `CalleeSource::name_evidence`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred: Option<String>,
    /// Constant arguments that point at the start of a string in a
    /// read-only string section, by position: the string (observed bytes)
    /// and whether it is UTF-16. Printed as the literal, with the address
    /// in a comment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arg_strings: Vec<(u32, String, bool)>,
    /// Constant arguments a symbol table names as data, by position: shown
    /// as `/* &name */` after the argument.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arg_symbols: Vec<(u32, String)>,
    /// A Control Flow Guard dispatch whose target no table names (row 81):
    /// `carried` holds the target register, and the call is printed as a
    /// call through it, `name` naming the dispatcher in a note.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cfg_dispatch: bool,
    /// Additional 32-bit stack argument words covered by an in-place C++
    /// constructor initialization (`sub esp, N; mov ecx, esp; call Ctor; call Outer`)
    /// represented by a single pointer argument in `args`.
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub covered_stack_words: u8,
}

fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

impl RecoveredCall {
    /// The address the callee writes its result to (`result_addresses`). It
    /// is no positional argument, and is carried beside them.
    pub(super) fn result_address(&self) -> Option<RecoveredArg> {
        self.carried
            .filter(|_| self.carried_as == CarriedAs::ResultAddress)
    }

    /// What the callee gets in registers that are none of its argument
    /// registers: [`Self::result_address`], and other inputs.
    pub(super) fn register_inputs(&self) -> impl Iterator<Item = RecoveredArg> + '_ {
        let carried = self
            .carried
            .filter(|_| self.carried_as != CarriedAs::ReturnRegister);
        carried.into_iter().chain(self.inputs.iter().copied())
    }

    pub(super) fn displayed_arguments(&self) -> &[RecoveredArg] {
        if self.hide_arguments {
            if self.show_objc_receiver {
                &self.args[..1]
            } else {
                &[]
            }
        } else {
            &self.args
        }
    }

    /// Whether the arguments of an ARM32 call are in R0 and R2, and the list,
    /// which no declaration counted, shows nothing for R1.
    pub(super) fn leaves_second_out(&self, function: &Function) -> bool {
        let arm = matches!(
            self.convention,
            Some(CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp)
        );
        let inferred = matches!(self.arity, Source::Heuristic | Source::Summary);
        let [first, second, ..] = self.displayed_arguments() else {
            return false;
        };
        let holds = |arg: &RecoveredArg, name: &str| matches!(arg.place, ArgPlace::Register(var) if arg.float.is_none() && function.var_is(var, name));
        arm && inferred && holds(first, "arm_r0") && holds(second, "arm_r2")
    }

    pub fn lowest_confidence(&self) -> Option<Confidence> {
        self.args.iter().map(|arg| arg.confidence).min()
    }
}

#[derive(Debug, Clone, Default)]
pub struct CallTable {
    pub calls: Vec<RecoveredCall>,
    /// Graph architecture evidence shared by the printer and its recorded
    /// reprint. Several architectures lift division to the same effect.
    pub(super) aarch64: bool,
    /// The graph is ARM32: its SDIV and UDIV are that same effect.
    pub(super) arm32: bool,
    /// Layout evidence in addition to the hard-float argument convention.
    pub(super) arm32_output_layout: bool,
    /// The data symbols at constant addresses of the function, when the
    /// image names globals by them (`CalleeSource::names_globals`).
    pub(super) global_names: std::collections::BTreeMap<u64, String>,
    /// The function uses registers that pass floating-point arguments or
    /// results only by zword's assumption (`uses_vfp_arguments`).
    pub(super) assumed_floats: bool,
    /// Keep the same grouped frame slots on every printing, including a
    /// recorded reprint of a body that shares its text limit with pads.
    pub(super) compact_frame_declarations: bool,
    /// The AArch64 calls that get an address of the function's own stack in
    /// X8 (`result_addresses`). `None` where there is nothing to say, as in
    /// most functions.
    pub(super) result_addresses: Option<Box<super::result_addresses::ResultAddresses>>,
    /// The registers the function and its callees read although the
    /// convention passes nothing in them (`entry_registers`).
    pub(super) entry_registers: super::entry_registers::EntryRegisters,
    /// The registers the function leaves changed for its caller
    /// (`left_registers`).
    pub(super) left_registers: super::left_registers::LeftRegisters,
    /// The function's own name as the name source gives it for its entry,
    /// and whether it is inferred (a vtable slot) rather than read from a
    /// table. Printed above the definition unless the definition carries
    /// it ([`definition_name`](Self::definition_name)).
    pub own_name: Option<(String, bool)>,
    /// The name the definition is printed under: the function's own name
    /// from a table that names functions (`CalleeSource::defined_name`).
    /// A stub, a thunk or an inferred name keeps `sub_<entry>`.
    pub definition_name: Option<String>,
    /// Constants printed as the strings and data names they point at.
    pub constants: super::literals::Constants,
    /// A value that one argument of a call may only hand on counts as read
    /// where another argument of the call passes it (0.2.5 outputs).
    pub(super) counts_each_argument: bool,
    by_value: IdMap<ValueId, u32>,
    by_block: IdMap<BlockId, u32>,
}

impl CallTable {
    /// The recovered form of a call value.
    pub fn of_value(&self, call: ValueId) -> Option<&RecoveredCall> {
        self.by_value
            .get(&call)
            .and_then(|&index| self.calls.get(index as usize))
    }

    /// Puts in the place of each argument the value that `stands` gives for it,
    /// after the same was done in the function.
    pub(super) fn replace_arguments(&mut self, stands: impl Fn(ValueId) -> ValueId) {
        let arguments = self.calls.iter_mut().flat_map(|call| &mut call.args);
        for argument in arguments {
            argument.value = stands(argument.value);
        }
    }

    /// The place of a call value in [`Self::calls`].
    pub(super) fn place_of_value(&self, call: ValueId) -> Option<usize> {
        self.by_value.get(&call).map(|&index| index as usize)
    }

    /// The place of the tail call that ends a block in [`Self::calls`].
    pub(super) fn place_of_block(&self, block: BlockId) -> Option<usize> {
        self.by_block.get(&block).map(|&index| index as usize)
    }

    /// The recovered form of the tail call that ends a block.
    pub fn of_block(&self, block: BlockId) -> Option<&RecoveredCall> {
        self.by_block
            .get(&block)
            .and_then(|&index| self.calls.get(index as usize))
    }
}

/// A printable name for an import. Import strings come from the image and
/// may hold anything, so only characters that occur in exported C and
/// decorated C++ names are kept.
pub fn import_name(target: &PeImportTarget) -> String {
    match (&target.name, target.ordinal) {
        (Some(name), _) if !name.text.is_empty() => sanitize(&name.text),
        (_, Some(ordinal)) => {
            let library = target
                .library
                .text
                .rsplit_once('.')
                .map_or(target.library.text.as_str(), |(stem, _)| stem);
            // A dotted library stem (`Windows.Storage.dll`) would print a
            // member access; the dots become underscores.
            format!("{}_ordinal_{ordinal}", sanitize(library).replace('.', "_"))
        }
        _ => format!("import_{:x}", target.slot_address),
    }
}

/// The name an import is printed under: the qualified name of a decorated
/// C++ import, which `crate::demangle_msvc` reads from the decoration, and
/// [`import_name`] otherwise. The decorated name stays in the provenance.
pub fn import_display_name(target: &PeImportTarget) -> String {
    target
        .name
        .as_ref()
        .and_then(|name| crate::demangle_msvc::qualified_name(&name.text))
        .map(|qualified| super::callees::c_identifier(&qualified))
        .unwrap_or_else(|| import_name(target))
}

/// The pointer an AArch64 authentication (`AUTIA`, or the check of
/// `BLRAA`/`BLRAAZ`/`BRAA`) produced `value` from: its result is that
/// pointer with the signature removed, under the module's assumption that
/// authentication succeeds (see `pac`). `None` for any other value.
fn authenticated_pointer(function: &Function, value: ValueId) -> Option<ValueId> {
    let Op::Result { of, index } = function.values.get(value as usize)?.op else {
        return None;
    };
    let Op::Intrinsic { name, args } = &function.values.get(of as usize)?.op else {
        return None;
    };
    let Some(crate::decompile::hir::IntrinsicDef::Effect {
        effect,
        reads,
        writes,
        ..
    }) = function.intrinsics.get(*name as usize)
    else {
        return None;
    };
    let crate::ir::Effect::Aarch64PointerAuth {
        op: crate::ir::Aarch64PacOp::Authenticate,
        pointer: crate::ir::Value::Read { location },
        destination: Some(destination),
        ..
    } = effect.as_ref()
    else {
        return None;
    };
    let crate::ir::Location::Register { slice } = location.as_ref() else {
        return None;
    };
    if slice.root != destination.root || slice.bits != 64 || reads.len() != args.len() {
        return None;
    }
    let register = |var: &VarId| {
        matches!(&function.vars.get(*var as usize)?.variable,
            Variable::Register { root } if *root == destination.root)
        .then_some(())
    };
    // The result read is the destination register's new value.
    register(writes.get(usize::from(index))?)?;
    let position = reads.iter().position(|var| register(var).is_some())?;
    args.get(position).copied()
}

/// What a RISC-V `jalr` jumps to before it clears bit 0 of the address.
/// The bit is clear in the address of every function, so a jump through an
/// import slot goes to the import with or without it.
fn without_jump_mask(function: &Function, target: ValueId) -> Option<ValueId> {
    let Op::Bin(BinaryOp::And, a, b) = function.values.get(target as usize)?.op else {
        return None;
    };
    let mask = |id: ValueId| matches!(function.value(id).op, Op::Const(mask) if mask.get() == u128::from(!1_u64));
    match (mask(a), mask(b)) {
        (false, true) => Some(a),
        (true, false) => Some(b),
        _ => None,
    }
}

/// The address of the fixed slot an indirect target is loaded from, also
/// through an authentication of the loaded pointer.
pub(super) fn loaded_slot(function: &Function, target: ValueId) -> Option<u64> {
    let target = authenticated_pointer(function, target).unwrap_or(target);
    let Op::Load { addr, .. } = function.values.get(target as usize)?.op else {
        return None;
    };
    match function.values.get(addr as usize)?.op {
        Op::Const(address) => u64::try_from(address.get()).ok(),
        _ => None,
    }
}

/// Keep identifier characters and the punctuation of decorated names;
/// replace everything else, so a name can neither end a comment nor start
/// another token.
pub fn sanitize(name: &str) -> String {
    let mut text: String = name
        .chars()
        .take(MAX_NAME_BYTES)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '?' | '@' | '$' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if text.is_empty() || text.starts_with(|c: char| c.is_ascii_digit()) {
        text.insert(0, '_');
    }
    text
}

fn register(function: &Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

fn assumption(function: &mut Function, convention: CallConvention) -> AssumptionId {
    let kind = AssumptionKind::CallAbi { convention };
    if let Some(known) = function.assumptions.iter().find(|known| known.kind == kind) {
        return known.id;
    }
    let id = function.assumptions.len() as AssumptionId;
    function.assumptions.push(Assumption { id, kind });
    id
}

/// Turn every jump through an observed import slot into a tail call under
/// the image's convention, on x86-64 also every jump in tail position
/// through a fixed pointer slot, and every direct jump in tail position to
/// the start of another function: one the graph names as a tail jump
/// (`GraphSideInfo::tail_jumps`) or one the decompiler left out of the
/// function (`GraphSideInfo::tail_targets`, see `tailcall::trim`). Returns
/// how many jumps were converted.
///
/// A jump is in tail position when the stack pointer is as at entry and,
/// where the return address is a register, that register still holds the
/// caller's return address (see [`in_tail_position`]). A direct jump to a
/// start the decompiler left out that is not in tail position stays
/// unrecovered; [`refused_tail_targets`] lists such starts, and the
/// pipeline then decompiles them as part of the function again.
///
/// A jump to a start is a tail call under Go's register convention when
/// Go's function table lists the start (`GraphSideInfo::go_tail_targets`)
/// or the function's own calls follow it, under the image's convention
/// otherwise.
///
/// The jump's continuation was unknown, so every register reaching it was
/// observed. A callee under the convention reads its argument registers
/// and memory, and must leave what the convention preserves as this
/// function's caller expects it; nothing else is observed any more.
///
/// `schema` is the IR schema of the function's lift: from schema 61 an
/// ARM32 graph's tail calls are AAPCS32 calls ([`image_convention`]).
pub fn prepare(function: &mut Function, side: Option<&GraphSideInfo>, schema: u32) -> u32 {
    prepare_with(function, side, schema, false, false, false, false)
}

/// [`prepare`], and with `repeated` (semantic profile bit 100,
/// `PassSet::REPEATED_TAIL_JUMPS`) every jump of a function is judged
/// against the function as it was built.
///
/// Converting a jump names the convention's input registers the function
/// never named, the stack pointer among them, with their entry values
/// ([`entry_value`]). Such a register was named by no instruction: it
/// holds its entry value at every jump, and no jump's observed values list
/// it. Without `repeated` the second jump of a function that never names
/// the stack pointer finds the register named, finds no value for it, and
/// is refused; and a jump converted after the first is given none of the
/// entry values the first was given.
///
/// A jump accepted only by this rule must also leave the registers its
/// convention preserves unchanged (`tail_entry`); a jump the
/// rule before it accepted is judged as it was.
///
/// With `mixed` as well (semantic profile bit 101,
/// `PassSet::MIXED_TAIL_JUMPS`) the memory is judged the same way: an
/// x86-64 jump through a register of a function no instruction of which
/// reads or writes memory (`mov rax, rdi; mov edi, esi; jmp rax`) lists no
/// memory state, and is given the memory as it was at entry
/// ([`memory_as_at_entry`]), as a direct jump of such a function is.
///
/// With `frames` (semantic profile bit 97) a jump whose stack pointer is
/// the entry value reloaded from the frame is in tail position too
/// ([`in_tail_position`]).
///
/// With `later` (semantic profile bit 60) the registers are judged with what
/// `tail_entry::Later` says.
pub fn prepare_with(
    function: &mut Function,
    side: Option<&GraphSideInfo>,
    schema: u32,
    repeated: bool,
    mixed: bool,
    frames: bool,
    later: bool,
) -> u32 {
    let Some(image_convention) = side.and_then(|side| image_convention(schema, side)) else {
        return 0;
    };
    // The variables the builder named. One past them is named by this
    // pass, with its entry value.
    let built = repeated.then_some(function.vars.len());
    // A jump to a function start is a tail call under the convention of
    // the function's own calls when those are Go's, under the image's
    // otherwise.
    let direct_convention = function
        .assumptions
        .iter()
        .find_map(|assumption| match assumption.kind {
            AssumptionKind::CallAbi {
                convention:
                    convention @ (CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64),
            } => Some(convention),
            _ => None,
        })
        .unwrap_or(image_convention);
    let tail_targets: &[u64] = side.map_or(&[], |side| &side.tail_targets);
    let tail_jumps: &[u64] = side.map_or(&[], |side| &side.tail_jumps);
    let later = later.then(|| super::tail_entry::Later {
        toc: side.and_then(|side| side.toc_set_at_entry),
    });
    // A start Go's function table lists is entered under Go's convention,
    // whatever this function's own calls show (a wrapper that only jumps
    // has none).
    let go_tail_targets: &[u64] = side.map_or(&[], |side| &side.go_tail_targets);
    let go_convention = side.and_then(|side| go_register_convention(&side.architecture));
    let mut converted = 0;
    let mut left_by_jump = false;
    let x86_64 = matches!(
        image_convention,
        CallConvention::SysvAmd64 | CallConvention::MicrosoftX64
    );
    for index in 0..function.blocks.len() {
        let block = &function.blocks[index];
        if block.insn_count == 0 {
            continue;
        }
        let last = block.first_insn + block.insn_count - 1;
        let Some(insn) = function.insns.get(last as usize) else {
            continue;
        };
        let (target, values, convention, fresh) = match &block.term {
            // A jump through an observed import slot.
            Terminator::IndirectJump {
                target,
                targets,
                values,
            } if targets.is_empty() && insn.import.is_some() => (
                Target::Indirect { value: *target },
                values,
                image_convention,
                false,
            ),
            // An x86-64 jump in tail position to a code pointer that is not
            // computed from an index: one read from a fixed slot (an ELF
            // GOT entry, a PE pointer the loader fills) or through an
            // object, or an entry register.
            Terminator::IndirectJump {
                target,
                targets,
                values,
            } if targets.is_empty()
                && x86_64
                && code_pointer(function, *target)
                // Bit 101: not the entry value of a register outside the
                // convention's parameters (`jmp rax` with RAX untouched).
                && !(mixed
                    && super::structure_tail::target_outside_parameters(
                        function,
                        *target,
                        image_convention,
                    ))
                && in_tail_position(function, values, image_convention, built, frames, later) =>
            {
                (
                    Target::Indirect { value: *target },
                    values,
                    image_convention,
                    true,
                )
            }
            // A direct jump in tail position to the start of another
            // function: one the graph did not follow, or one whose blocks
            // the decompiler left out.
            Terminator::Unrecovered {
                target: Some(destination),
                targets,
                values,
            } if targets.is_empty()
                && (tail_jumps.contains(&insn.address) || tail_targets.contains(destination))
                && in_tail_position(function, values, image_convention, built, frames, later) =>
            {
                (
                    Target::Direct {
                        address: *destination,
                    },
                    values,
                    match go_convention {
                        Some(go) if go_tail_targets.contains(destination) => go,
                        _ => direct_convention,
                    },
                    true,
                )
            }
            _ => continue,
        };
        // Bit 100: a function without a frame restores a register from
        // nowhere, so each of its jumps, whichever is converted first,
        // must leave the registers its convention preserves as the
        // function received them (`tail_entry`).
        if fresh
            && let Some(built) = built
            && super::tail_entry::EntryState::new(function, image_convention, built).frameless()
            && !super::tail_entry::EntryState::new(function, image_convention, built)
                .with_later(later)
                .preserved_kept(values, convention)
        {
            continue;
        }
        let address = insn.address;
        // Without the memory state the call has nothing to read memory
        // through; such a jump through a slot stays as it is (decided
        // before anything is added to the function).
        let has_memory = values
            .iter()
            .any(|(loc, _)| matches!(loc, RetLoc::Memory(_)));
        // Bit 101: a jump through a code pointer, in tail position, of a
        // function that names no memory hands on the memory it received.
        let entry_memory_holds = matches!(target, Target::Direct { .. })
            || (mixed
                && fresh
                && built.is_some_and(|built| memory_as_at_entry(function, index, built)));
        if !has_memory && !entry_memory_holds {
            continue;
        }
        let mut values = values.clone();
        let mut inputs: Vec<VarId> = convention
            .input_registers()
            .iter()
            .filter_map(|root| register(function, root))
            .collect();
        // A jump to a Go function may enter the write barrier's common
        // body, which reads one register outside the convention (see
        // `go_contract_input`): it is a candidate input too.
        let contract = match convention {
            CallConvention::GoInternalArm64 => Some("x25"),
            CallConvention::GoInternalAmd64 => Some("r11"),
            _ => None,
        };
        if let Some(var) = contract.and_then(|root| register(function, root))
            && matches!(target, Target::Direct { .. })
            && !inputs.contains(&var)
        {
            inputs.push(var);
        }
        // What the function jumped to reads beside its arguments
        // (`entry_registers`). A register this one never names is as at the
        // entry, unless a call or an instruction in front may have changed it.
        for root in side
            .and_then(|side| side.float_sites.entry_inputs.get(&address))
            .into_iter()
            .flatten()
        {
            let var = register(function, root);
            let unnamed =
                var.is_none_or(|var| built.is_some_and(|built| usize::from(var) >= built));
            let var = match var {
                Some(var) if !unnamed => var,
                _ if super::entry_registers::is_kept(function, index, convention, root) => {
                    let variable = Variable::Register {
                        root: (*root).into(),
                    };
                    let bits = if root.starts_with("arm_") { 32 } else { 64 };
                    let (var, value) = entry_value(function, variable, bits, Class::Int);
                    if !values.iter().any(|(loc, _)| loc.var() == var) {
                        values.push((RetLoc::Live(var), value));
                    }
                    var
                }
                _ => continue,
            };
            if !inputs.contains(&var) {
                inputs.push(var);
            }
        }
        // The XMM registers that reach the jump with a floating-point
        // value nothing else shows (semantic row 74, `xmm_results`; the
        // floats-and-saves layer's sites name System V AMD64 jumps too).
        let mut spare: Vec<VarId> = Vec::new();
        let declared = side.map_or(0, |side| side.float_sites.declared(address));
        if declared != 0 {
            x64::name_declared_inputs(function, index, declared, built, &mut values, &mut inputs);
        }
        let needed = side.map_or(0, |side| side.float_sites.needed(address));
        if needed != 0 {
            arm::name_inputs(function, index, needed, convention, &mut values);
        }
        if let Some(registers) = super::ssa_build::float_argument_registers(convention)
            && let Some(sites) = side.map(|side| &side.float_sites)
        {
            let mask = sites.listed(address);
            let read = sites.spare.get(&address).copied().unwrap_or(0);
            for (position, root) in registers.iter().enumerate() {
                if mask & (1 << position) != 0
                    && let Some(var) = register(function, root)
                    && !inputs.contains(&var)
                {
                    inputs.push(var);
                    if read & (1 << position) != 0 {
                        spare.push(var);
                    }
                }
            }
        }
        if fresh && !unnamed_may_change(function, index) {
            // An input register the function never names reaches the jump
            // with its entry value; without it, a later argument register
            // the function set could not be placed. After a call or an
            // unmodeled instruction it is not known to (see
            // `unnamed_may_change`).
            for root in convention.input_registers() {
                // Unnamed, or named only by an earlier jump of this pass.
                let unnamed = register(function, root)
                    .is_none_or(|var| built.is_some_and(|built| usize::from(var) >= built));
                if unnamed {
                    let (var, value) = entry_value(
                        function,
                        Variable::Register {
                            root: (*root).into(),
                        },
                        64,
                        Class::Int,
                    );
                    if !values.iter().any(|(loc, _)| loc.var() == var) {
                        values.push((RetLoc::Live(var), value));
                    }
                    if !inputs.contains(&var) {
                        inputs.push(var);
                    }
                }
            }
        }
        // A function that touches no memory before a direct tail jump
        // passes the memory as it was at entry.
        let mem = match values
            .iter()
            .find(|(loc, _)| matches!(loc, RetLoc::Memory(_)))
        {
            Some(&(_, mem)) => mem,
            None if entry_memory_holds => {
                let (var, mem) = entry_memory(function);
                values.push((RetLoc::Memory(var), mem));
                mem
            }
            None => continue,
        };
        let through = side.and_then(|side| side.float_sites.through.get(&address));
        let args: Vec<Arg> = inputs
            .iter()
            .filter_map(|&var| {
                let &(_, value) = values.iter().find(|(loc, _)| loc.var() == var)?;
                // Whether the register was written is not recorded at a
                // jump. A register that still holds its entry value was
                // either never written or restored.
                let written = !matches!(function.value(value).op, Op::LiveIn(same) if same == var);
                Some(Arg {
                    declared: match side {
                        Some(side) if declared != 0 || needed != 0 => side
                            .float_sites
                            .declared_as(address, &function.var_name(var)),
                        _ => Declared::No,
                    },
                    loc: ArgLoc::Register(var),
                    value,
                    written,
                    spare: spare.contains(&var),
                    pointer: through.is_some_and(|root| function.var_is(var, root)),
                })
            })
            .collect();
        let kept: Vec<(RetLoc, ValueId)> = values
            .iter()
            .filter_map(|&(loc, value)| match loc {
                RetLoc::Memory(_) => Some((loc, value)),
                _ => {
                    let var = loc.var();
                    let preserved = matches!(
                        function.vars.get(usize::from(var)).map(|var| &var.variable),
                        Some(Variable::Register { root }) if convention.preserves_register(root)
                    );
                    preserved.then_some((RetLoc::Preserved(var), value))
                }
            })
            .collect();
        left_by_jump |= matches!(target, Target::Direct { .. });
        let assumption = assumption(function, convention);
        function.blocks[index].term = Terminator::TailCall {
            site: Box::new(CallSite {
                target,
                convention: Some(convention),
                args,
                mem,
                link_address: None,
                assumption: Some(assumption),
            }),
            values: kept,
            words: Box::default(),
        };
        function.issues.retain(|issue| {
            !(matches!(
                issue.kind,
                IssueKind::UnresolvedContinuation | IssueKind::MissingSuccessor
            ) && issue.address == Some(address))
        });
        if !function.has_issue(IssueKind::InferredCallAbi) {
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
    // The function-wide note that an edge leaves the recovered blocks
    // stays only while such an edge may: any unrecovered exit (a direct
    // one, a stub of a branch target, or one whose recorded successors
    // are not all blocks) or a jump table whose rows may name a
    // destination outside the blocks keeps it.
    let table_complete = |block: &super::hir::Block, targets: &[BlockId]| {
        let last = (block.first_insn + block.insn_count).checked_sub(1);
        let Some(insn) = last.and_then(|last| function.insns.get(last as usize)) else {
            return false;
        };
        side.and_then(|side| {
            side.jump_tables
                .iter()
                .find(|(address, _)| *address == insn.address)
        })
        .is_some_and(|(_, table)| {
            let rows: std::collections::BTreeSet<u64> = table
                .entries
                .iter()
                .map(|entry| entry.target_address)
                .collect();
            rows.len() == targets.len()
        })
    };
    if left_by_jump
        && !function.blocks.iter().any(|block| {
            block.kind == BlockKind::Leave
                || match &block.term {
                    Terminator::Unrecovered { .. } => true,
                    Terminator::IndirectJump { targets, .. } => {
                        !targets.is_empty() && !table_complete(block, targets)
                    }
                    _ => false,
                }
        })
    {
        function
            .issues
            .retain(|issue| issue.kind != IssueKind::MissingSuccessor);
    }
    if converted > 0 {
        function.recount();
    }
    converted
}

/// Replace a named integer call result with an unknown register value when
/// the exact imported callee has a documented void return. The call stays
/// in the HIR as an effect, and later uses of the clobbered register stay
/// visible without falsely flowing from the call as a returned object.
pub(super) fn forget_void_results(function: &mut Function, callees: &dyn CalleeSource) -> u32 {
    let mut void_calls = HashMap::new();
    for (id, value) in function.values.iter().enumerate() {
        let Op::Call(site) = &value.op else { continue };
        let Target::Direct { address } = site.target else {
            continue;
        };
        if callees.returns_void(&Callee::Address(address))
            && let Some(&cause) = function.origins.members(value.origin).first()
        {
            void_calls.insert(id as ValueId, cause);
        }
    }
    let mut changed = 0;
    for value in &mut function.values {
        let Op::CallResult {
            call,
            loc: RetLoc::Integer(var),
        } = value.op
        else {
            continue;
        };
        let Some(&cause) = void_calls.get(&call) else {
            continue;
        };
        value.op = Op::Unknown { var, cause };
        value.basis = Basis::Unknown;
        changed += 1;
    }
    if changed > 0 {
        function.recount();
    }
    changed
}

/// Give every tail call an argument for each argument register of its
/// convention that the function never names: the register reaches the
/// callee with its entry value, so it is placed and not a gap. Without it,
/// a later argument register the function set could not be shown (a
/// message-send stub sets the selector register and hands the receiver
/// on as it came). Returns how many arguments were added.
pub fn complete_tail_inputs(function: &mut Function) -> u32 {
    let mut added = 0;
    // Most functions end in no tail call of a known convention: then there
    // is nothing to complete.
    if !function.blocks.iter().any(|block| {
        matches!(
            &block.term,
            Terminator::TailCall { site, .. } if site.convention.is_some()
        )
    }) {
        return 0;
    }
    // The registers the function's own body never names, decided before
    // any is added.
    let named: Vec<String> = function
        .vars
        .iter()
        .filter_map(|var| match &var.variable {
            Variable::Register { root } => Some(root.clone()),
            _ => None,
        })
        .collect();
    for index in 0..function.blocks.len() {
        let Terminator::TailCall { site, .. } = &function.blocks[index].term else {
            continue;
        };
        let Some(convention) = site.convention else {
            continue;
        };
        if unnamed_may_change(function, index) {
            continue;
        }
        let missing: Vec<&'static str> = argument_registers(convention)
            .iter()
            .copied()
            .filter(|root| !named.iter().any(|name| name == root))
            .collect();
        for root in missing {
            let (var, value) = entry_value(
                function,
                Variable::Register { root: root.into() },
                64,
                Class::Int,
            );
            if let Terminator::TailCall { site, .. } = &mut function.blocks[index].term
                && !site.args.iter().any(|arg| arg.loc == ArgLoc::Register(var))
            {
                site.args.push(Arg {
                    declared: Declared::No,
                    loc: ArgLoc::Register(var),
                    value,
                    written: false,
                    spare: false,
                    pointer: false,
                });
                added += 1;
            }
        }
    }
    if added > 0 {
        function.recount();
    }
    added
}

/// Whether a register the function never names may hold something other
/// than its entry value at the end of block `index`: a call or an
/// unmodeled instruction lies on some path from the entry to it (the
/// block's own body included). The builder models what a call or an
/// unmodeled instruction changes only over the variables the function
/// names, so a register it never names is not shown as unknown there; it
/// is not known to hold its entry value either.
pub(crate) fn unnamed_may_change(function: &Function, index: usize) -> bool {
    let mut seen = vec![false; function.blocks.len()];
    let mut work = vec![index];
    while let Some(block) = work.pop() {
        let Some(slot) = seen.get_mut(block) else {
            continue;
        };
        if std::mem::replace(slot, true) {
            continue;
        }
        let block = &function.blocks[block];
        let changes = block.body.iter().any(|&id| {
            matches!(
                function.values.get(id as usize).map(|value| &value.op),
                Some(Op::Call(_) | Op::OpaqueEffect { .. })
            )
        });
        if changes {
            return true;
        }
        work.extend(block.preds.iter().map(|&pred| pred as usize));
    }
    false
}

/// Whether a jump with `values` reaching it leaves the function in tail
/// position under the image's convention `convention`: the stack pointer
/// is as at entry, so the jump hands its target the caller's frame, and
/// where the return address is a register (AAPCS64's X30) that register
/// still holds the caller's return address (see
/// `structure_tail::link_is_the_callers`). A function that never names
/// the stack pointer leaves it as it was. `built` is the number of
/// variables the builder named, where the caller has named more since
/// (semantic profile bit 100): a stack pointer past them was named by no
/// instruction either. Under that bit the stack pointer may also reach the
/// jump through a join of paths that all bring its entry value
/// (`structure_tail::joined_entry_offset`), when every register the
/// convention preserves is proven to hold its entry value there, and the
/// link register must hold its entry value, not merely something that is
/// no constant and no call result (`tail_entry`). With `frames` as well
/// (semantic profile bit 97) the stack pointer may be the entry value
/// reloaded from the function's own frame, as the frame restore of the ARM
/// Procedure Call Standard leaves it (`EntryState::stack_reloaded`).
/// `later` is there under semantic profile bit 60.
pub(crate) fn in_tail_position(
    function: &Function,
    values: &[(RetLoc, ValueId)],
    convention: CallConvention,
    built: Option<usize>,
    frames: bool,
    later: Option<super::tail_entry::Later>,
) -> bool {
    let sp = stack_pointer(convention)
        .and_then(|root| register(function, root))
        .filter(|&sp| built.is_none_or(|built| usize::from(sp) < built));
    let Some(built) = built else {
        let stack = match sp {
            None => true,
            Some(sp) => {
                values
                    .iter()
                    .find(|(loc, _)| loc.var() == sp)
                    .and_then(|&(_, value)| sp_entry_offset(function, value, sp))
                    == Some(0)
            }
        };
        return stack && super::structure_tail::link_is_the_callers(function, values, convention);
    };
    let state = super::tail_entry::EntryState::new(function, convention, built).with_later(later);
    let stack = match sp {
        None => true,
        Some(sp) => {
            let at_jump = values.iter().find(|(loc, _)| loc.var() == sp);
            at_jump.and_then(|&(_, value)| sp_entry_offset(function, value, sp)) == Some(0)
                // Paths that each bring the entry stack pointer meet
                // before the jump (one that never had a frame and one that
                // released its own), and each brings every preserved
                // register as the function received it.
                || (at_jump.is_some_and(|&(_, value)| {
                    super::structure_tail::joined_entry_offset(function, value, sp) == Some(0)
                }) && state.preserved_kept(values, convention))
                || (frames
                    && at_jump.is_some_and(|&(_, value)| state.stack_reloaded(value))
                    && state.preserved_kept(values, convention))
        }
    };
    stack && state.link_kept(values)
}

/// The starts the decompiler left out of the function
/// (`GraphSideInfo::tail_targets`) that a direct jump still reaches after
/// [`prepare`]: a jump not in tail position, which is no tail call. The
/// pipeline decompiles their blocks as part of the function again.
pub fn refused_tail_targets(function: &Function, side: Option<&GraphSideInfo>) -> Vec<u64> {
    let Some(side) = side else {
        return Vec::new();
    };
    let mut refused: Vec<u64> = function
        .blocks
        .iter()
        .filter_map(|block| match block.term {
            Terminator::Unrecovered {
                target: Some(destination),
                ..
            } if side.tail_targets.contains(&destination) => Some(destination),
            _ => None,
        })
        .collect();
    refused.sort_unstable();
    refused.dedup();
    refused
}

/// Whether an indirect jump's target is a code pointer as such rather than
/// a destination computed from an index (a dispatch table): a value read
/// from a fixed address or through an object, or a register's entry value,
/// or a join of such values. A call's result is not one: a jump to what a
/// call returned is a resolver thunk's (a delay-load helper's), which
/// forwards arguments it reloads from its own spills and is printed as the
/// jump it is (as `structure_tail` decides for every other shape).
fn code_pointer(function: &Function, target: ValueId) -> bool {
    let op = |value: ValueId| function.values.get(value as usize).map(|value| &value.op);
    // A pointer read from an object: `*p` or `*(p + k)` with `p` itself
    // read from memory or an entry register (a method slot).
    let object = |value: ValueId| matches!(op(value), Some(Op::Load { .. } | Op::LiveIn(_)));
    let field = |addr: ValueId| match op(addr) {
        Some(Op::Bin(BinaryOp::Add, a, b)) => {
            (object(*a) && matches!(op(*b), Some(Op::Const(_))))
                || (object(*b) && matches!(op(*a), Some(Op::Const(_))))
        }
        _ => object(addr),
    };
    let simple = |value: ValueId| match op(value) {
        Some(Op::Load { addr, .. }) => matches!(op(*addr), Some(Op::Const(_))) || field(*addr),
        Some(Op::LiveIn(_)) => true,
        _ => false,
    };
    match function.values.get(target as usize).map(|value| &value.op) {
        Some(Op::Phi { inputs, .. }) => {
            !inputs.is_empty() && inputs.iter().all(|&(_, value)| simple(value))
        }
        Some(_) => simple(target),
        None => false,
    }
}

/// Whether the memory at the end of block `index` is the memory the
/// function was entered with, for a jump whose observed values list no
/// memory state: none of the `built` variables the builder named is the
/// memory, so no instruction of the function reads or writes it (a load, a
/// store, a push, a return through the stack and an effect on memory each
/// name it), and no call or unmodeled instruction, whose changes the
/// builder shows only over the variables the function names, lies on a
/// path from the entry to the jump ([`unnamed_may_change`]).
pub(super) fn memory_as_at_entry(function: &Function, index: usize, built: usize) -> bool {
    !function
        .vars
        .iter()
        .take(built)
        .any(|var| var.variable == Variable::Memory)
        && !unnamed_may_change(function, index)
}

/// The memory variable and its value at entry, added when the function has
/// neither.
pub(super) fn entry_memory(function: &mut Function) -> (VarId, ValueId) {
    entry_value(function, Variable::Memory, 0, Class::Mem)
}

/// A variable and its value at entry, added when the function has neither:
/// state the function never names is as it was at entry.
fn entry_value(
    function: &mut Function,
    variable: Variable,
    bits: u16,
    class: Class,
) -> (VarId, ValueId) {
    let var = match function
        .vars
        .iter()
        .position(|var| var.variable == variable)
    {
        Some(index) => index as VarId,
        None => {
            function.vars.push(Var {
                variable,
                bits,
                class,
            });
            (function.vars.len() - 1) as VarId
        }
    };
    if let Some(index) = function
        .values
        .iter()
        .position(|value| value.op == Op::LiveIn(var))
    {
        return (var, index as ValueId);
    }
    let bits = function.vars[usize::from(var)].bits;
    function.values.push(Value {
        op: Op::LiveIn(var),
        bits,
        class,
        origin: EMPTY_ORIGIN,
        basis: Basis::Derived,
        uses: 0,
        tainted: false,
        rule: None,
    });
    (var, (function.values.len() - 1) as ValueId)
}

/// Most operations followed back from a stack pointer value to its entry
/// value.
const MAX_STACK_CHAIN: usize = 256;

/// `value`, a value of the stack pointer `sp`, as an offset from its value
/// at function entry: a chain of additions and subtractions of constants
/// (pushes, pops, frame allocation and release) ending at the entry value.
pub(super) fn sp_entry_offset(function: &Function, mut value: ValueId, sp: VarId) -> Option<i64> {
    let mut offset: i64 = 0;
    for _ in 0..MAX_STACK_CHAIN {
        let current = function.values.get(value as usize)?;
        let constant = |id: ValueId| match function.values.get(id as usize).map(|v| &v.op) {
            Some(Op::Const(constant)) => match current.bits {
                64 => Some(constant.get() as u64 as i64),
                32 => Some(i64::from(constant.get() as u32 as i32)),
                _ => None,
            },
            _ => None,
        };
        match current.op {
            Op::LiveIn(var) if var == sp => return Some(offset),
            Op::Bin(BinaryOp::Add, a, b) => match (constant(a), constant(b)) {
                (None, Some(c)) => {
                    offset = offset.checked_add(c)?;
                    value = a;
                }
                (Some(c), None) => {
                    offset = offset.checked_add(c)?;
                    value = b;
                }
                _ => return None,
            },
            Op::Bin(BinaryOp::Subtract, a, b) => {
                offset = offset.checked_sub(constant(b)?)?;
                value = a;
            }
            _ => return None,
        }
    }
    None
}

/// `value` as an offset from the stack pointer at function entry.
/// Resolves chained constant `Add`/`Subtract` expressions and uniform-offset
/// `Op::Phi` nodes (such as MSVC switch tail-merges where every branch reaches
/// the shared call at the exact same stack depth).
pub fn entry_stack_offset(function: &Function, value: ValueId, sp: VarId) -> Option<i64> {
    entry_stack_offset_inner(function, value, sp, 0)
}

fn entry_stack_offset_inner(function: &Function, id: ValueId, sp: VarId, depth: u8) -> Option<i64> {
    if depth > 8 {
        return None;
    }
    let value = function.values.get(id as usize)?;
    let signed = |constant: u128| match value.bits {
        64 => Some(constant as u64 as i64),
        32 => Some(i64::from(constant as u32 as i32)),
        _ => None,
    };
    let const_of = |operand: ValueId| match function.values.get(operand as usize).map(|v| &v.op) {
        Some(Op::Const(constant)) => signed(constant.get()),
        _ => None,
    };
    match &value.op {
        Op::LiveIn(var) if *var == sp => Some(0),
        Op::Bin(BinaryOp::Add, a, b) => {
            if let Some(c) = const_of(*b) {
                return entry_stack_offset_inner(function, *a, sp, depth + 1)?.checked_add(c);
            }
            if let Some(c) = const_of(*a) {
                return entry_stack_offset_inner(function, *b, sp, depth + 1)?.checked_add(c);
            }
            None
        }
        Op::Bin(BinaryOp::Subtract, a, b) => {
            let c = const_of(*b)?;
            entry_stack_offset_inner(function, *a, sp, depth + 1)?.checked_sub(c)
        }
        Op::Phi { inputs, .. } if !inputs.is_empty() && inputs.len() <= 32 => {
            let mut agreed: Option<i64> = None;
            for &(_, input) in inputs {
                if input == id {
                    continue;
                }
                let off = entry_stack_offset_inner(function, input, sp, depth + 1)?;
                match agreed {
                    None => agreed = Some(off),
                    Some(prev) if prev == off => {}
                    Some(_) => return None,
                }
            }
            agreed
        }
        _ => None,
    }
}

/// Stack bytes the function itself reads back or whose address it uses as
/// a value. A slot among them is a local, not an outgoing argument.
pub(crate) struct Frame {
    sp: VarId,
    /// Entry-relative offset and width in bytes of every load.
    loaded: Vec<(i64, i64)>,
    /// Entry-relative offsets whose address is used as a value.
    escaped: BTreeSet<i64>,
}

impl Frame {
    /// Whether the address of any of the eight bytes at `offset` is used
    /// as a value.
    pub(crate) fn escapes(&self, offset: i64) -> bool {
        self.escapes_slot(offset, 8)
    }

    fn escapes_slot(&self, offset: i64, bytes: i64) -> bool {
        self.escaped
            .range(offset..offset.saturating_add(bytes))
            .next()
            .is_some()
    }

    pub(crate) fn new(function: &Function, sp: VarId) -> Self {
        let mut frame = Self {
            sp,
            loaded: Vec::new(),
            escaped: BTreeSet::new(),
        };
        let escape = |frame: &mut Self, id: ValueId| {
            if let Some(offset) = entry_stack_offset(function, id, sp)
                && !matches!(function.value(id).op, Op::LiveIn(_))
            {
                frame.escaped.insert(offset);
            }
        };
        for value in &function.values {
            match &value.op {
                Op::Load { addr, .. } => {
                    if let Some(offset) = entry_stack_offset(function, *addr, sp) {
                        frame
                            .loaded
                            .push((offset, i64::from(value.bits.div_ceil(8))));
                    }
                }
                Op::Store { v, .. } => escape(&mut frame, *v),
                Op::Call(site) => {
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        if var != sp {
                            escape(&mut frame, arg.value);
                        }
                    }
                }
                // The parts of a stack address are not uses of it.
                Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                    if matches!(function.value(*b).op, Op::Const(_))
                        || matches!(function.value(*a).op, Op::Const(_)) => {}
                op => op.for_each_operand(|operand| escape(&mut frame, operand)),
            }
        }
        frame
    }

    /// Whether the function reads nothing at the slot and uses no frame
    /// address as a value, so that nothing else can read the slot either.
    pub(crate) fn never_read(&self, offset: i64, bytes: i64) -> bool {
        self.escaped.is_empty() && self.is_outgoing(offset, bytes)
    }

    /// Whether a slot that the function writes in front of a tail call, and may
    /// have read before, is free of escapes and of loads behind the store.
    /// `states` are the memory states from it to the call.
    fn is_handed_on(
        &self,
        function: &Function,
        offset: i64,
        bytes: i64,
        states: &[ValueId],
    ) -> bool {
        let reads = |value: &super::hir::Value| {
            let Op::Load { mem, addr } = &value.op else {
                return false;
            };
            let from = entry_stack_offset(function, *addr, self.sp);
            states.contains(mem)
                && from.is_some_and(|from| {
                    let end = from.saturating_add(i64::from(value.bits.div_ceil(8)));
                    from < offset.saturating_add(bytes) && offset < end
                })
        };
        !self.escapes_slot(offset, bytes) && !function.values.iter().any(reads)
    }

    /// Whether this slot is free of loads and escapes.
    pub(super) fn is_outgoing(&self, offset: i64, bytes: i64) -> bool {
        let end = offset.saturating_add(bytes);
        !self
            .loaded
            .iter()
            .any(|&(start, bytes)| start < end && offset < start.saturating_add(bytes))
            && !self.escapes_slot(offset, bytes)
    }
}

/// The return register of a convention that passes nothing in it.
fn carried_register(function: &Function, convention: CallConvention) -> Option<VarId> {
    let root = integer_return_register(convention)?;
    if convention.input_registers().contains(&root) {
        return None;
    }
    register(function, root)
}

/// Whether a call has the shape of a stack-cookie check: its first
/// argument is a value loaded from memory, combined by exclusive or with
/// the stack pointer or an address at a fixed distance from it. Compilers
/// that protect a frame this way emit the check after the return value is
/// in place and rely on the checking routine to change no register a
/// caller reads; no other callee is handed a loaded value scrambled with
/// the stack pointer. The slot the value is loaded from is not required
/// to be at a known place in the frame: a fragment that starts inside a
/// function addresses it through a frame register it did not set up.
fn is_stack_check(function: &Function, site: &CallSite) -> bool {
    let Some(convention) = site.convention else {
        return false;
    };
    let (Some(first), Some(sp)) = (
        argument_registers(convention)
            .first()
            .and_then(|root| register(function, root)),
        stack_pointer(convention).and_then(|root| register(function, root)),
    ) else {
        return false;
    };
    let Some(argument) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(first))
    else {
        return false;
    };
    let Op::Bin(BinaryOp::Xor, a, b) = function.value(argument.value).op else {
        return false;
    };
    let frame_address = |id: ValueId| entry_stack_offset(function, id, sp).is_some();
    let loaded = |id: ValueId| matches!(function.value(id).op, Op::Load { .. });
    (loaded(a) && frame_address(b)) || (loaded(b) && frame_address(a))
}

/// The return register, at a call that has the shape of a stack-cookie check
/// and so keeps it, under a convention that passes nothing in that register.
pub(super) fn kept_register(function: &Function, site: &CallSite) -> Option<VarId> {
    let var = carried_register(function, site.convention?)?;
    is_stack_check(function, site).then_some(var)
}

/// What the return register held before such a call ([`kept_register`]).
fn kept_through(function: &Function, site: &CallSite) -> Option<ValueId> {
    let var = kept_register(function, site)?;
    site.args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(var))
        .map(|arg| arg.value)
}

/// Let the return register pass through every call that has the shape of
/// a stack-cookie check, under a convention that passes nothing in that
/// register. Returns how many calls were treated so.
///
/// The assumed convention says a call replaces the return register. For
/// this one callee that is known to be false in the way that matters: the
/// function's own return value is already in the register when the check
/// runs. Reading the register after such a call therefore reads what it
/// held before. This is an assumption about the callee, recorded on the
/// call (`keeps_result`) and listed in the output's header.
pub fn keep_checked_results(function: &mut Function) -> u32 {
    let mut forward: IdMap<ValueId, ValueId> = IdMap::default();
    let mut kept: IdMap<ValueId, ValueId> = IdMap::default();
    for block in &function.blocks {
        for &id in &block.body {
            match &function.value(id).op {
                Op::Call(site) => {
                    if let Some(before) = kept_through(function, site) {
                        kept.insert(id, before);
                    }
                }
                Op::CallResult {
                    call,
                    loc: RetLoc::Integer(_),
                } => {
                    if let Some(&before) = kept.get(call) {
                        forward.insert(id, before);
                    }
                }
                _ => {}
            }
        }
    }
    if forward.is_empty() {
        return 0;
    }
    // A result is defined after its call and the value it stands for
    // before it, so the replacement dominates every reader. One check may
    // follow another: each result is resolved through a bounded number of
    // such steps, and one left unresolved is still the result of a check.
    let resolved: IdMap<ValueId, ValueId> = forward
        .iter()
        .map(|(&result, &before)| {
            let mut id = before;
            for _ in 0..MAX_CHECK_CHAIN {
                match forward.get(&id) {
                    Some(&next) => id = next,
                    None => break,
                }
            }
            (result, id)
        })
        .collect();
    let resolve = |id: ValueId| resolved.get(&id).copied().unwrap_or(id);
    for value in &mut function.values {
        value.op.map_operands(resolve);
    }
    for block in &mut function.blocks {
        block.term.map_operands(resolve);
    }
    function.recount();
    forward.len() as u32
}

/// Whether `value`, found in register `var` at a call, was computed by the
/// function on every path: not the register's entry value, not unknown,
/// not the result of an earlier call, and not a join some path reaches
/// with one of those.
fn computed_on_every_path(function: &Function, var: VarId, value: ValueId) -> bool {
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![(value, 0u8)];
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::Unknown { .. } | Op::CallResult { .. } | Op::Result { .. } => return false,
            Op::LiveIn(same) if *same == var => return false,
            _ if function.popped_leftover(id) => return false,
            Op::Phi { inputs, .. } => {
                if depth >= 6 || seen.len() >= 64 {
                    return false;
                }
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            _ => {}
        }
    }
    true
}

/// What an argument register holds before a call, as evidence of an
/// argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Held {
    /// A value the function put there on every path.
    Set,
    /// Such a value on one path, and on another only what a callee without a
    /// result left there (`void_callees`).
    SetOrLeft,
    /// Its entry value, untouched on every path, or set on some.
    Entry,
    /// Unknown on some path: a compiler does not pass that as an argument.
    Unknown,
}

/// Classify the value of an argument register, looking through joins: one
/// path that leaves the register unknown makes the whole value unknown,
/// and otherwise one path that sets it makes it set. A register still
/// holding its entry value was not set unless the builder saw a write
/// reach the call, as when a saved copy is moved back. Nor was one that a
/// pop filled only to drop a stack slot (`made_room`).
pub(super) fn held(function: &Function, arg: &Arg) -> Held {
    held_or_moved(function, arg, false)
}

/// [`held`]; with `moved`, a further result of an earlier call that the
/// function moved to this register is a value it put there: the low word of an
/// 8-byte result in R4 of 32-bit PowerPC, which `mr r3, r4` hands on as an
/// `int`, or both words of one.
fn held_or_moved(function: &Function, arg: &Arg, moved: bool) -> Held {
    let ArgLoc::Register(var) = arg.loc;
    // Most walks meet a few joins: the lists stay on the stack.
    let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::SmallVec::new();
    let mut work: smallvec::SmallVec<[(ValueId, u8); 16]> = smallvec::smallvec![(arg.value, 0u8)];
    let mut result = Held::Entry;
    let mut left = false;
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            op if super::void_callees::is_leftover(function, var, op) => left = true,
            Op::Unknown { .. } => return Held::Unknown,
            Op::LiveIn(same) if *same == var => {
                if depth == 0 && arg.written {
                    result = Held::Set;
                }
            }
            Op::Phi { inputs, .. } if depth < 6 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            // What an earlier Go call left in a further result register is
            // no evidence that this call takes the register: as an unknown
            // would, it ends the list unless a read of this call's own
            // further results asks for more (`arguments`).
            Op::CallResult {
                loc: RetLoc::Live(from),
                ..
            } if !moved || *from == var => return Held::Unknown,
            _ if function.popped_leftover(id) => {}
            _ => result = Held::Set,
        }
    }
    match (result, left) {
        (_, false) => result,
        (Held::Set, true) => Held::SetOrLeft,
        // No path sets it.
        (_, true) => Held::Unknown,
    }
}

/// The argument register at `index` where a call finds only what a callee
/// without a result left there (`void_callees`). It is an argument where the
/// callee reads it, or the function set one behind it for this call.
fn leftover_argument<'a>(
    function: &Function,
    site: &'a CallSite,
    convention: CallConvention,
    index: usize,
) -> Option<&'a Arg> {
    let var = register(function, argument_registers(convention).get(index)?)?;
    let mut args = site.args.iter();
    args.find(|arg| arg.loc == ArgLoc::Register(var))
        .filter(|arg| {
            super::void_callees::is_leftover(function, var, &function.value(arg.value).op)
        })
}

/// The conventions under which a call passes 8 bytes in two registers, the
/// first of which has a fixed place, and leaves one in front of them empty.
fn passes_pairs(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp | CallConvention::Ppc32Sysv
    )
}

/// Whether an argument register holds the further result that an earlier call
/// left in it, and that has a name because the function reads it.
fn holds_further_result(function: &Function, arg: &Arg) -> bool {
    let ArgLoc::Register(var) = arg.loc;
    matches!(
        function.value(arg.value).op,
        Op::CallResult { loc: RetLoc::Live(from), .. } if from == var
    )
}

/// What the code of the callee is seen to do with its argument registers, at
/// the place its symbol has in the file where the call goes through a stub. The
/// most is asked last: following all of that code costs more than finding what
/// it reads at least.
struct Seen<'a> {
    code: Option<u64>,
    convention: CallConvention,
    callees: &'a dyn CalleeSource,
    closed: Option<&'a ClosedReads>,
    least: std::cell::OnceCell<UsedReads>,
    whole: std::cell::OnceCell<Option<u32>>,
}

impl<'a> Seen<'a> {
    fn new(
        site: &CallSite,
        convention: CallConvention,
        callees: &'a dyn CalleeSource,
        closed: Option<&'a ClosedReads>,
    ) -> Self {
        let code = match site.target {
            Target::Direct { address } => Some(address),
            _ => None,
        };
        Self {
            code,
            convention,
            callees,
            closed,
            least: std::cell::OnceCell::new(),
            whole: std::cell::OnceCell::new(),
        }
    }

    fn least(&self) -> UsedReads {
        let ask = |code: u64| {
            let code = self.callees.export_definition(code).unwrap_or(code);
            (self.callees.used_reads(code, self.convention)).unwrap_or_default()
        };
        *self.least.get_or_init(|| match (self.code, self.closed) {
            (None, _) => UsedReads::default(),
            (Some(code), None) => ask(code),
            (Some(code), Some(closed)) => {
                let known = closed.used.borrow().get(&code).copied();
                if let Some((_, used)) = known.filter(|&(under, _)| under == self.convention) {
                    return used;
                }
                let used = ask(code);
                let mut known = closed.used.borrow_mut();
                known.insert(code, (self.convention, used));
                used
            }
        })
    }

    /// The registers it reads, where its code was followed to its end.
    fn whole(&self) -> Option<u32> {
        *self.whole.get_or_init(|| {
            let code = self.code?;
            let code = self.callees.export_definition(code).unwrap_or(code);
            let all = match self.closed {
                Some(closed) => closed.of(self.callees, code, self.convention),
                None => self.callees.closed_argument_reads(code, self.convention),
            };
            all.or_else(|| {
                let (mask, whole) = self.callees.guarded_reads(code, self.convention)?;
                whole.then_some(mask)
            })
        })
    }

    fn reads(&self, index: usize) -> bool {
        self.least().registers & (1 << index) != 0
            || self.whole().is_some_and(|mask| mask & (1 << index) != 0)
    }

    /// Whether it hands the register on through a pointer. This is not asked of
    /// ARM32 code for what the function only received.
    fn hands_through(&self, index: usize) -> bool {
        let arm32 = matches!(
            self.convention,
            CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp
        );
        !arm32 && self.least().through & (1 << index) != 0
    }

    /// Whether it reads the register, or may: not all of its code is known.
    fn may_read(&self, index: usize) -> bool {
        self.least().registers & (1 << index) != 0
            || self.whole().is_none_or(|mask| mask & (1 << index) != 0)
    }

    /// Whether the register is a parameter for certain. A 32-bit PowerPC
    /// function with variable arguments stores the registers up to the last
    /// one, and that says nothing of any.
    fn uses(&self, index: usize) -> bool {
        let last = argument_registers(self.convention).len() - 1;
        let least = self.least();
        (least.used | least.moved) & (1 << index) != 0
            && (self.convention != CallConvention::Ppc32Sysv || least.registers & (1 << last) == 0)
    }

    /// Whether all that speaks for the last argument register is a push that makes
    /// room, or passes it to a call ([`UsedReads::open`]). That shows no argument
    /// behind it on the stack.
    fn only_pushes_last(&self) -> bool {
        let last = argument_registers(self.convention).len() - 1;
        self.least().open & (1 << last) != 0
    }

    /// Whether it is a run-time helper of 32-bit ARM code that divides one word
    /// by another. An import has no code to look at.
    fn divides_words(&self) -> bool {
        let name = self.code.and_then(|code| self.callees.name(code));
        name.is_some_and(|name| {
            matches!(
                name.as_str(),
                "__aeabi_idiv" | "__aeabi_uidiv" | "__aeabi_idivmod" | "__aeabi_uidivmod"
            )
        })
    }
}

/// What stands in an argument register of which a call finds nothing known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lost {
    /// What an earlier call left there, on every path.
    Left,
    /// What the function moved there from another register, on one path at
    /// least, as the second word of an earlier result.
    Moved,
    /// Anything else.
    Other,
}

impl Lost {
    fn of(function: &Function, arg: &Arg, calls_at: &BTreeSet<InsnIx>) -> Self {
        let ArgLoc::Register(var) = arg.loc;
        let mut seen: smallvec::SmallVec<[ValueId; 16]> = smallvec::smallvec![arg.value];
        let mut result = Self::Left;
        let mut at = 0;
        while let Some(&id) = seen.get(at) {
            at += 1;
            match &function.value(id).op {
                Op::Unknown { var: from, .. } if *from != var => return Self::Moved,
                Op::Unknown { cause, .. } if calls_at.contains(cause) => {}
                Op::Phi { inputs, .. } if seen.len() < 64 => {
                    for &(_, input) in inputs {
                        if !seen.contains(&input) {
                            seen.push(input);
                        }
                    }
                }
                _ => result = Self::Other,
            }
        }
        result
    }
}

/// Whether the argument register at `index`, of which the call finds nothing
/// known, is the empty one in front of an argument of 8 bytes. AAPCS32 passes
/// such an argument in an even register and the next one, 32-bit PowerPC in an
/// odd register from R3 on and the next one: behind the one word of `L`,
/// `lua_pushinteger(L, n)` leaves R1, or R4, as an earlier call left it. The
/// function set both registers behind it, up to `count`, and the callee's code
/// reads one of them and not this one. The last argument register is not
/// asked about: a function may push R3 to make room on its stack. Where not all
/// of that code is known, both were set for this call `alone`.
fn is_empty_before_eight_bytes(
    state: &[Option<(&Arg, Held)>],
    index: usize,
    count: usize,
    seen: &Seen<'_>,
    alone: impl Fn(usize) -> bool,
) -> bool {
    let pair = [index + 1, index + 2];
    let holds = |held| {
        let known = |at: usize| state.get(at).copied().flatten();
        pair.into_iter()
            .all(|at| known(at).is_some_and(|(_, known)| known == held))
    };
    // `arguments` counted a pair the function received only with the callee's
    // code.
    let received = holds(Held::Entry);
    if index % 2 == 0 || count < index + 3 || !received && !holds(Held::Set) || seen.reads(index) {
        return false;
    }
    if received {
        return true;
    }
    let read = |at: usize| at + 1 < state.len() && seen.reads(at);
    pair.into_iter().any(read) || pair.into_iter().all(alone) && seen.whole().is_none()
}

/// Decides the registers of `state` in which a call finds a value of the
/// function on one path and what a callee without a result left on another.
/// The value is an argument, and what is left there is none that a compiler
/// passes. Where the whole code of the callee reads no register from there on,
/// neither is one, unless a prototype declares it (`declared` parameters).
/// Otherwise the register stays an argument, and the text says that it is
/// unknown on the other path.
fn without_leftovers<'a>(
    mut state: Vec<Option<(&'a Arg, Held)>>,
    declared: usize,
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> Vec<Option<(&'a Arg, Held)>> {
    let doubtful = |entry: &Option<(&Arg, Held)>| matches!(entry, Some((_, Held::SetOrLeft)));
    let Some(first) = state.iter().position(doubtful) else {
        return state;
    };
    let read = match site.target {
        Target::Direct { address } if first >= declared && reads_are_asked(convention) => {
            callees.closed_argument_reads(address, convention)
        }
        _ => None,
    };
    let unread = read.is_some_and(|mask| mask >> first == 0);
    for entry in &mut state {
        if doubtful(entry) {
            *entry = entry.filter(|_| !unread).map(|(arg, _)| (arg, Held::Set));
        }
    }
    state
}

/// The argument registers that hold a value the function read after it wrote
/// it, and those the stack protector left something in, at the call or jump
/// at an address.
pub(super) type ReadSince<'a> = &'a super::read_since::ReadSince<'a>;

/// [`ReadSince`] at one call.
#[derive(Clone, Copy)]
struct SinceHere<'a> {
    since: ReadSince<'a>,
    address: u64,
}

impl SinceHere<'_> {
    /// None if the one at `last` is not among them (`read_since`).
    fn read(self, convention: CallConvention, last: usize) -> u32 {
        self.since.at(self.address, convention, last)
    }

    fn spent(self, convention: CallConvention) -> u32 {
        self.since.spent(self.address, convention)
    }

    fn brought(self, convention: CallConvention) -> super::read_since::Brought {
        self.since.brought(self.address, convention)
    }

    fn carried(self, convention: CallConvention) -> u32 {
        self.since.carried(self.address, convention)
    }

    fn goes_on_by_reads(self) -> bool {
        self.since.goes_on_by_reads()
    }
}

/// `state` without the registers that hold only what they held in front of an
/// earlier call, whose code leaves them alone (`kept_registers::carried`). The
/// function reads them somewhere itself, and nothing says that this call takes
/// one. Up to the last register that the callee's code reads, or a declaration
/// has, they stay.
fn without_carried<'a>(
    mut state: Vec<Option<(&'a Arg, Held)>>,
    site: &CallSite,
    convention: CallConvention,
    declared: usize,
    prototype: Option<Prototype>,
    callees: &dyn CalleeSource,
    stack: &StackEvidence<'_>,
) -> Vec<Option<(&'a Arg, Held)>> {
    let carried = (stack.read_since)
        .filter(|_| prototype.is_none_or(|prototype| prototype.variadic))
        .map_or(0, |since| since.carried(convention));
    if carried == 0 {
        return state;
    }
    let read = match site.target {
        Target::Direct { address } => callees.argument_reads(address, convention),
        _ => None,
    };
    let taken = declared.max((32 - read.unwrap_or(0).leading_zeros()) as usize);
    for (index, entry) in state.iter_mut().enumerate().skip(taken) {
        if carried & 1 << index != 0 {
            *entry = None;
        }
    }
    state
}

/// Whether the list of a call goes on in an image of this kind where the code of
/// the callee reads more ([`go_on_by_reads`]). Asked under the 0.2.7 outputs.
pub(super) fn goes_on_by_reads(format: &str, architecture: &str) -> bool {
    matches!((format, architecture), ("elf" | "macho" | "pe", "aarch64"))
}

/// Goes on behind the inferred list of a direct call of ARM64 code: `adds(&sum,
/// bytes, count)` in a function that received the last two in the same
/// registers. A compiler leaves such arguments alone, so nothing that the
/// function wrote shows them. The code of the callee does. It is asked where the
/// register behind the list holds on every path what the function received, and
/// the list goes on as far as that is so and the callee reads. A register in
/// front of the last one that the callee does not read is marked (`/*?*/`).
/// Where it reads one behind them, the list has more than it shows, and says so.
/// Nothing is added where the function has no use for a register in front that it
/// received, the first one aside (`shown_arguments`).
fn go_on_by_reads(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
    calls_at: &BTreeSet<InsnIx>,
    args: &mut Vec<RecoveredArg>,
    stack: &mut StackEvidence<'_>,
) {
    let (Target::Direct { address }, Some(convention @ CallConvention::Aapcs64)) =
        (site.target, site.convention)
    else {
        return;
    };
    let in_register =
        |arg: &RecoveredArg| arg.float.is_none() && matches!(arg.place, ArgPlace::Register(_));
    if !stack.read_since.is_some_and(SinceHere::goes_on_by_reads)
        || stack.incomplete
        || !args.iter().all(in_register)
        || args
            .last()
            .is_none_or(|last| shown_arguments::is_number(function, last.value))
    {
        return;
    }
    let registers = argument_registers(convention);
    let listed = args.len();
    let received_in = |root: &&'static str| {
        let var = register(function, root)?;
        let arg = (site.args.iter()).find(|arg| arg.loc == ArgLoc::Register(var))?;
        (held(function, arg) == Held::Entry).then_some((var, arg.value))
    };
    let behind = registers.iter().skip(listed);
    let received: Vec<(VarId, ValueId)> = behind.map_while(received_in).collect();
    if received.is_empty() {
        return;
    }
    // This takes no look at the callee, so it is asked first.
    let closed = stack.closed;
    let used = |index: usize| {
        received_in(&registers[index]).is_some()
            || closed
                .is_some_and(|closed| closed.uses_received(function, registers) >> index & 1 != 0)
    };
    if !(1..listed).all(used) {
        return;
    }
    let wanted = (1u32 << (listed + received.len())) - (1 << listed);
    let read = callees.list_reads(address, convention, wanted).unwrap_or(0) >> listed;
    let reads = |index: usize| read >> index & 1 != 0;
    let Some(last) = (0..received.len()).rev().find(|&index| reads(index)) else {
        return;
    };
    for (index, &(var, value)) in received.iter().enumerate().take(last + 1) {
        stack.marked |= !reads(index);
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, value, calls_at),
            confidence: if reads(index) {
                Confidence::Medium
            } else {
                Confidence::Low
            },
        });
    }
    if let Some(more) = (listed + received.len()..registers.len()).find(|&at| reads(at - listed)) {
        stack.incomplete = true;
        stack.unmet = Some(registers[more]);
    }
}

/// Up to where the registers a function set are arguments of a call
/// ([`settled_arguments`]).
struct Settled {
    count: usize,
    /// The registers behind them may be arguments, too.
    open: bool,
    /// The callee's own code says that it reads none.
    none: bool,
}

/// Up to which of the registers in `state`, the last of which the function
/// set, the call takes arguments. A register the function set and read
/// itself afterwards may hold a temporary: `mov r2, #0; mov r3, #0; strd r2,
/// r3, [sp]` in front of `exp(x)`. That is no evidence of an argument, and so
/// none of one in a register before it that the function never wrote. What
/// the callee reads settles it, where its code says so: a register the
/// function needed for itself and the callee cannot read is no argument.
/// Otherwise the count ends at the last register that holds nothing but an
/// argument where the function never wrote one behind it, and the others may
/// be arguments, too.
///
/// A register that only brought a constant to a floating-point argument register
/// of the call (`ReadSince::brought`) is no argument where no other register
/// the function set stands behind it. Where one does, and where the number is
/// no constant or was converted from an integer on the way, the list is open
/// from there on.
fn settled_arguments(
    state: &[Option<(&Arg, Held)>],
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
    stack: &StackEvidence<'_>,
) -> Settled {
    let settled = |count, open| Settled {
        count,
        open,
        none: false,
    };
    let untouched = |state: &[Option<(&Arg, Held)>]| {
        state
            .iter()
            .any(|entry| matches!(entry, Some((_, Held::Entry))))
    };
    let asked = matches!(
        convention,
        CallConvention::SysvAmd64
            | CallConvention::MicrosoftX64
            | CallConvention::Aapcs64
            | CallConvention::Aapcs32
            | CallConvention::Aapcs32Vfp
            | CallConvention::RiscvLp64
            | CallConvention::Ppc32Sysv
            | CallConvention::Ppc64ElfV1
            | CallConvention::Ppc64ElfV2
    );
    let Some(read_since) = stack.read_since.filter(|_| asked && !state.is_empty()) else {
        return settled(state.len(), false);
    };
    let direct = match site.target {
        Target::Direct { address } => Some(address),
        _ => None,
    };
    let mut state = state;
    let mut read = read_since.read(convention, state.len() - 1);
    // The builder lists the floating-point registers the function wrote behind
    // the others.
    let mut doubtful = 0;
    if read != 0 || site.args.len() > argument_registers(convention).len() {
        let brought = read_since.brought(convention);
        doubtful = brought.moved | brought.doubtful;
        if doubtful != 0 {
            // Up to the last one the callee's code reads they are arguments.
            let mask = direct.and_then(|address| callees.argument_reads(address, convention));
            doubtful &= u32::MAX
                .checked_shl(32 - mask.unwrap_or(0).leading_zeros())
                .unwrap_or(0);
            let moved = brought.moved & doubtful;
            let last = state.iter().enumerate().rposition(|(index, entry)| {
                matches!(entry, Some((_, Held::Set))) && moved & (1 << index) == 0
            });
            let front = last.map_or(0, |last| last + 1);
            if front < state.len() {
                state = &state[..front];
                if state.is_empty() {
                    return settled(0, false);
                }
                read = read_since.read(convention, front - 1);
            }
            doubtful &= !(u32::MAX << state.len());
        }
    }
    let certain = state
        .iter()
        .enumerate()
        .rposition(|(index, entry)| {
            matches!(entry, Some((_, Held::Set))) && read & (1 << index) == 0
        })
        .map_or(0, |last| last + 1)
        .min(match doubtful {
            0 => state.len(),
            doubtful => doubtful.trailing_zeros() as usize,
        });
    if certain == state.len() {
        return settled(certain, false);
    }
    // Where the callee reads the last of them, and the function set them all,
    // they are arguments.
    if doubtful == 0
        && !untouched(&state[certain..])
        && direct.is_some_and(|address| {
            callees.reads_argument_from(address, convention, state.len() - 1)
        })
    {
        return settled(state.len(), false);
    }
    let up_to = |mask: u32| {
        certain
            .max((32 - mask.leading_zeros()) as usize)
            .min(state.len())
    };
    // What it cannot read is no argument. Where its code reads the last of them
    // there is nothing to ask, and that is found sooner.
    let least = direct.and_then(|address| callees.argument_reads(address, convention));
    let state = match direct
        .filter(|_| up_to(least.unwrap_or(0)) < state.len())
        .and_then(|address| callees.argument_reads_at_most(address, convention))
        .map(up_to)
    {
        Some(0) => {
            return Settled {
                count: 0,
                open: false,
                none: true,
            };
        }
        Some(count) => &state[..count],
        None => state,
    };
    let up_to = |mask: u32| up_to(mask).min(state.len());
    if !state.get(certain..).is_some_and(|behind| untouched(behind)) {
        // The function set them all. One it needed for itself, and of which
        // the callee's code shows no read, may be an argument or not. (A
        // body that reads none at all says nothing: a linker stub does not.)
        let count = least
            .filter(|mask| *mask != 0)
            .map_or(if doubtful == 0 { state.len() } else { certain }, up_to);
        return settled(count, count < state.len());
    }
    let Some(address) = direct else {
        return settled(certain, true);
    };
    // As much as the callee's code says, or what it reads at least.
    if let Some(mask) = stack.closed_reads(callees, address, convention) {
        return settled(up_to(mask), false);
    }
    settled(up_to(least.unwrap_or(0)), true)
}

/// The position of the register a call goes through (`called_through`), also
/// where its value is unknown.
fn pointer_position(
    function: &Function,
    site: &CallSite,
    convention: CallConvention,
) -> Option<usize> {
    let arg = site.args.iter().find(|arg| arg.pointer)?;
    let ArgLoc::Register(var) = arg.loc;
    let registers = argument_registers(convention);
    registers.iter().position(|root| function.var_is(var, root))
}

/// The argument registers of a call where the stack protector left something
/// in one or more of them ([`without_spent`]).
#[derive(Default)]
struct BehindGuard<'a> {
    state: Vec<Option<(&'a Arg, Held)>>,
    /// Up to where the callee's own code reads them. They are arguments,
    /// whether the function wrote them or not.
    read_to: usize,
    /// Up to where they may be arguments the function received and never
    /// wrote, since nothing says what the callee reads.
    open_to: usize,
    /// Whether `open_to` is behind a zero that may be an argument.
    doubtful: bool,
}

/// Takes the registers of `spent`, in which the stack protector left
/// something (`guard_registers`), out of `state`, unless they are arguments.
///
/// GCC writes `f(a, 0)` without a zero of its own where the protector has just
/// cleared the register: `ldr x2, [x1]; str x2, [sp, #56]; mov x2, #0`. So the
/// callee is asked, at the place its symbol has in the file where the call
/// goes through a stub. What it reads is an argument, also where it only hands
/// it on to a function that does, and so is every register in front of that. A
/// callee with variable arguments stores all registers
/// behind its named ones, which looks like a read of each: where it reads the
/// last register of the convention, a spent one is only shown as one it may
/// not take, and only if the call sets up all others behind it. (The reads of
/// a System V callee leave such stores out.)
///
/// Of a callee that does not say what it reads, a cleared register is an
/// argument where the function set one behind it for this call. Otherwise the
/// list ends in front of it, and what the function only received there is
/// shown as registers the callee may not take.
fn without_spent<'a>(
    function: &Function,
    mut state: Vec<Option<(&'a Arg, Held)>>,
    spent: u32,
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
    stack: &StackEvidence<'_>,
) -> BehindGuard<'a> {
    let is_spent = |index: usize| spent & (1 << index) != 0;
    let is_set = |entry: &Option<(&Arg, Held)>| matches!(entry, Some((_, Held::Set)));
    let is_zero = |entry: &Option<(&Arg, Held)>| {
        let value = |arg: &Arg| &function.value(arg.value).op;
        entry.is_some_and(|(arg, _)| matches!(value(arg), Op::Const(zero) if zero.get() == 0))
    };
    let (mut read_to, whole) = match site.target {
        Target::Direct { address } if reads_are_asked(convention) => {
            let code = callees.export_definition(address).unwrap_or(address);
            let up_to = |mask: u32| (32 - mask.leading_zeros()) as usize;
            let (mask, whole) = stack
                .closed_reads(callees, code, convention)
                .map(|mask| (mask, true))
                .or_else(|| callees.guarded_reads(code, convention))
                .unwrap_or_default();
            (up_to(mask), whole)
        }
        _ => (0, false),
    };
    let mut open = !whole;
    let mut doubtful = false;
    if read_to >= state.len() && convention != CallConvention::SysvAmd64 {
        doubtful = (spent.trailing_zeros() as usize..state.len()).all(|index| {
            let entry = &state[index];
            if is_spent(index) {
                is_zero(entry)
            } else {
                is_set(entry)
            }
        });
        (read_to, open) = (0, true);
    }
    // The last register the function set for this call. One that an instruction
    // reads in between was needed for that, and says nothing.
    let is_read = |index: usize| {
        let since = stack.read_since;
        since.is_some_and(|since| since.read(convention, index) & (1 << index) != 0)
    };
    let last = (0..pointer_position(function, site, convention).unwrap_or(state.len()))
        .rev()
        .find(|&index| !is_spent(index) && is_set(&state[index]) && !is_read(index))
        .filter(|&last| spent.trailing_zeros() < last as u32);
    let mut open_to = 0;
    for index in (read_to..state.len()).filter(|&index| is_spent(index)) {
        if open && is_zero(&state[index]) && last.is_some_and(|last| index < last) {
            continue;
        }
        if doubtful {
            state[index] = state[index].map(|(arg, _)| (arg, Held::SetOrLeft));
            open_to = state.len();
            continue;
        }
        state[index] = None;
        if open && open_to == 0 {
            open_to = index;
        }
    }
    BehindGuard {
        state,
        read_to,
        open_to,
        doubtful,
    }
}

/// Whether an argument register holds what a pop left there only to drop a
/// stack slot (`made_room`).
fn is_popped(function: &Function, entry: &Option<(&Arg, Held)>) -> bool {
    !function.made_room.is_empty()
        && entry.is_some_and(|(arg, held)| {
            let ArgLoc::Register(var) = arg.loc;
            held == Held::Entry
                && !matches!(function.value(arg.value).op, Op::LiveIn(same) if same == var)
        })
}

/// Whether a register holds what an earlier call returned there, and nothing
/// else.
fn is_left(function: &Function, arg: &Arg) -> bool {
    let ArgLoc::Register(var) = arg.loc;
    matches!(function.value(arg.value).op,
        Op::CallResult { loc: RetLoc::Integer(result), .. } if result == var)
}

/// The registers in front of `end` that the function wrote for a call whose
/// callee does not say what it reads. At a jump out of the function no write
/// is recorded. A register that holds its entry value there has been put back
/// when an earlier call left another argument register unknown, because that
/// call may have changed this one too.
fn restored_arguments(
    function: &Function,
    state: &[Option<(&Arg, Held)>],
    end: usize,
    tail: bool,
    calls_at: &BTreeSet<InsnIx>,
) -> Option<Vec<RecoveredArg>> {
    let put_back = tail && state.iter().any(Option::is_none);
    let written = state.iter().take(end).map_while(|entry| {
        let (arg, _) = (*entry)?;
        let ArgLoc::Register(var) = arg.loc;
        (arg.written || put_back).then(|| RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: Confidence::Medium,
        })
    });
    let args: Vec<RecoveredArg> = written.collect();
    (!args.is_empty()).then_some(args)
}

/// How many arguments reach up to the last register behind the first `set`
/// that a pop filled only to drop a stack slot (`made_room`) and that the
/// callee's own code reads; 0 where there is none. What the callee reads there
/// is what the pop left.
fn popped_and_read(
    function: &Function,
    state: &[Option<(&Arg, Held)>],
    set: usize,
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> usize {
    if !reads_are_asked(convention) {
        return 0;
    }
    let popped = |entry: &Option<(&Arg, Held)>| is_popped(function, entry);
    let Some(last) = state.iter().rposition(popped).filter(|&last| last >= set) else {
        return 0;
    };
    let Target::Direct { address } = site.target else {
        return 0;
    };
    let Some(read) = callees.argument_reads(address, convention) else {
        return 0;
    };
    let mut behind = state.iter().enumerate().take(last + 1).skip(set);
    behind
        .rfind(|(position, entry)| read >> position & 1 != 0 && popped(entry))
        .map_or(0, |(position, _)| position + 1)
}

/// Whether call recovery asks a callee source which argument registers a
/// callee reads, for a call under `convention`: the C conventions, whose
/// callees the image's own code implements.
fn reads_are_asked(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::MicrosoftX64
            | CallConvention::SysvAmd64
            | CallConvention::Aapcs64
            | CallConvention::RiscvLp64
            | CallConvention::Ppc64ElfV2
            | CallConvention::Ppc64ElfV1
            | CallConvention::CellPpuIlp32
            | CallConvention::Ppc32Sysv
            | CallConvention::Sparc32
            | CallConvention::Sparc64
            | CallConvention::AvrGcc
            | CallConvention::XtensaCall0
            | CallConvention::XtensaWindowed
            | CallConvention::XtensaCall4
            | CallConvention::XtensaCall8
            | CallConvention::XtensaCall12
            | CallConvention::Mips32O32
            | CallConvention::Mips32O32Be
            | CallConvention::MipsN32
            | CallConvention::MipsN32Be
            | CallConvention::MipsN64
            | CallConvention::MipsN64Be
            | CallConvention::Aapcs32
            | CallConvention::Aapcs32Vfp
    )
}

/// The argument count a callee's own reads give a call that shows no
/// argument otherwise: up to the last argument register the callee reads,
/// but at most `end`, when the caller hands every register up to it in a
/// known state. The
/// registers the callee reads are `Medium`; one the callee does not read
/// but that comes before one it does is `Low`.
fn read_arguments(
    function: &Function,
    state: &[Option<(&Arg, Held)>],
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
    calls_at: &BTreeSet<InsnIx>,
    end: Option<usize>,
) -> Option<Vec<RecoveredArg>> {
    let Target::Direct { address } = site.target else {
        return None;
    };
    if !reads_are_asked(convention) {
        return None;
    }
    let mask = callees.argument_reads(address, convention)?;
    read_registers(function, state, site, convention, mask, calls_at, end)
}

/// The PLT stub that a call goes to, where the function of the file behind it is
/// asked what it reads (`callee_reads::reads_behind_stubs`).
fn asked_stub(
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> Option<u64> {
    let Target::Direct { address } = site.target else {
        return None;
    };
    let asked = super::callee_reads::looks_behind_stubs(convention);
    (asked && callees.export_definition(address).is_some()).then_some(address)
}

/// Whether a call of the PLT stub at `address` may pass more than the `count`
/// registers that the function behind it is known to read: its code, or that of a
/// function it hands a register on to, was not read whole, or goes on through a
/// pointer. Behind a full set of registers may stand words on the stack.
fn may_take_more(
    count: usize,
    address: u64,
    convention: CallConvention,
    callees: &dyn CalleeSource,
) -> bool {
    let known = callees.argument_reads_at_most(address, convention);
    let words = |words: super::stack_arguments::StackWidths| {
        !words.exact || words.bytes.iter().any(|&bytes| bytes != 0)
    };
    known.is_none_or(|mask| mask >> count != 0)
        || count == argument_registers(convention).len()
            && callees
                .stack_argument_widths(address, convention)
                .is_none_or(words)
}

/// The argument registers up to the last one of `mask`, which the callee reads.
fn read_registers(
    function: &Function,
    state: &[Option<(&Arg, Held)>],
    site: &CallSite,
    convention: CallConvention,
    mask: u32,
    calls_at: &BTreeSet<InsnIx>,
    end: Option<usize>,
) -> Option<Vec<RecoveredArg>> {
    let count = (32 - mask.leading_zeros()) as usize;
    let count = end.map_or(count, |end| count.min(end));
    if count == 0 || count > state.len() {
        return None;
    }
    let mut args = Vec::with_capacity(count);
    for (index, entry) in state.iter().take(count).enumerate() {
        // A register the caller left unknown cannot be shown, but for what a
        // callee without a result left there.
        let arg = entry
            .map(|(arg, _)| arg)
            .or_else(|| leftover_argument(function, site, convention, index))?;
        let ArgLoc::Register(var) = arg.loc;
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: if mask & (1 << index) != 0 {
                Confidence::Medium
            } else {
                Confidence::Low
            },
        });
    }
    Some(args)
}

/// Whether every integer argument register of `convention` holds, at the
/// call, only what an earlier call of the function left unknown (on every
/// path through joins): the caller set none of them and hands on none of
/// its own entry values. Only for the C conventions whose callees are
/// asked. (A floating-point argument the caller set makes the count
/// non-zero before this is asked.)
fn clobbered_arguments(
    function: &Function,
    site: &CallSite,
    convention: CallConvention,
    calls_at: &BTreeSet<InsnIx>,
) -> bool {
    if !reads_are_asked(convention) || is_go_register_convention(convention) {
        return false;
    }
    // Construction drops a candidate argument whose value is an unknown
    // (`drop_unread_unknowns`): without an unmodeled instruction in the
    // function, only a call made it unknown.
    let unmodeled = function
        .issues
        .iter()
        .any(|issue| issue.kind == super::hir::IssueKind::UnmodeledInstruction);
    argument_registers(convention).iter().all(|root| {
        let Some(var) = register(function, root) else {
            // A register the function never names holds its entry value.
            return false;
        };
        let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
        else {
            return !unmodeled;
        };
        if arg.pointer {
            return true;
        }
        let mut work = vec![arg.value];
        let mut seen: Vec<ValueId> = Vec::new();
        while let Some(id) = work.pop() {
            if seen.contains(&id) {
                continue;
            }
            if seen.len() >= 64 {
                return false;
            }
            seen.push(id);
            match &function.value(id).op {
                Op::Unknown { cause, .. } if calls_at.contains(cause) => {}
                Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, input)| input)),
                _ => return false,
            }
        }
        true
    })
}

/// The arguments the callee's closed body reads (the valid-C layer): up to
/// the last argument register its body and the bodies it hands registers
/// on to read (`CalleeSource::closed_argument_reads`), but at most `end`,
/// none when it reads none, when the caller hands every register up to it in
/// a known state.
/// A register the callee reads is `Medium`; one before it that the callee
/// does not read is `Low`. `None` for an indirect call, a convention whose
/// callees are not asked, or a callee whose body is not closed.
#[allow(clippy::too_many_arguments)]
fn closed_arguments(
    function: &Function,
    state: &[Option<(&Arg, Held)>],
    site: &CallSite,
    convention: CallConvention,
    callees: &dyn CalleeSource,
    calls_at: &BTreeSet<InsnIx>,
    end: Option<usize>,
    stack: &StackEvidence<'_>,
) -> Option<Vec<RecoveredArg>> {
    let Target::Direct { address } = site.target else {
        return None;
    };
    if !reads_are_asked(convention) || is_go_register_convention(convention) {
        return None;
    }
    let mask = stack.closed_reads(callees, address, convention)?;
    let count = (32 - mask.leading_zeros()) as usize;
    let count = end.map_or(count, |end| count.min(end));
    if count > state.len() {
        return None;
    }
    let mut args = Vec::with_capacity(count);
    for (index, entry) in state.iter().take(count).enumerate() {
        // A register the caller left unknown cannot be shown, but for what a
        // callee without a result left there.
        let arg = entry
            .map(|(arg, _)| arg)
            .or_else(|| leftover_argument(function, site, convention, index))?;
        let ArgLoc::Register(var) = arg.loc;
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: if mask & (1 << index) != 0 {
                Confidence::Medium
            } else {
                Confidence::Low
            },
        });
    }
    Some(args)
}

/// The arguments a tail call hands on unchanged: the function's own
/// documented parameters, when the first `N` argument registers still hold
/// their entry values at the call. The documentation is one the callee
/// source gives the function's entry (a library row, an export or a
/// stub), so a signature the types store applies at read time is not seen
/// here and that tail call keeps `(?)`. A register the function set or
/// left unknown breaks the forwarding, and no argument is claimed.
fn forwarded_arguments(
    function: &Function,
    site: &CallSite,
    state: &[Option<(&Arg, Held)>],
    callees: &dyn CalleeSource,
) -> Option<Vec<RecoveredArg>> {
    let target = match site.target {
        Target::Direct { address } if site.convention == Some(CallConvention::SysvAmd64) => {
            Some(address)
        }
        _ => None,
    };
    let prototype = callees.forwarding_prototype(function.entry, target)?;
    // Only rows every profile reads are used here. The reserved ARC
    // contract rows are read by the profiles that enable those contracts
    // (the filter `describe` applies), and the libid-identified row counts
    // routines the call path already identifies; this heuristic shows `(?)`
    // for those entries rather than a list a profile without the contracts
    // would not derive.
    if prototype.row >= u32::MAX - 2 || super::library_types::is_entry_row(prototype.row) {
        return None;
    }
    if prototype.variadic {
        return None;
    }
    let count = usize::from(prototype.parameters);
    if count == 0 || count > state.len() {
        return None;
    }
    let mut args = Vec::with_capacity(count);
    for entry in state.iter().take(count) {
        let (arg, held) = (*entry)?;
        if held != Held::Entry {
            return None;
        }
        let ArgLoc::Register(var) = arg.loc;
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: arg.value,
            confidence: Confidence::Low,
        });
    }
    Some(args)
}

/// The argument a register holds when the function set only its low bits
/// over a value an earlier call left unknown (`mov dl, al` after a call):
/// those low bits. The convention leaves a register the earlier call
/// clobbers with no defined upper bits, so a caller that sets only the low
/// bits passes a narrow argument (the callee reads only the parameter's
/// width) and the unknown upper part is no part of what is passed. Over
/// what an unmodeled instruction left unknown the upper bits may be
/// meaningful, so there, as for any other value, the argument is the whole
/// register. `calls_at` holds the instructions of the function's calls.
fn narrow_argument(function: &Function, value: ValueId, calls_at: &BTreeSet<InsnIx>) -> ValueId {
    match function.value(value).op {
        Op::Insert { lo: 0, into, v }
            if matches!(function.value(into).op,
                Op::Unknown { cause, .. } if calls_at.contains(&cause))
                && function.value(v).class == Class::Int =>
        {
            v
        }
        _ => value,
    }
}

/// Whether a convention is Go's register convention (`ABIInternal`).
pub(super) fn is_go_register_convention(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::GoInternalAmd64 | CallConvention::GoInternalArm64
    )
}

/// For each Go call whose further results something reads, how many
/// argument positions reach the last such result register: one more than
/// its position among the convention's argument registers.
fn further_positions(function: &Function) -> IdMap<ValueId, usize> {
    // Only a Go call has further results: a function without one (any
    // function of another language) has nothing to find, and what it reads
    // is not worked out.
    let further_result = function.values.iter().any(|value| {
        let Op::CallResult {
            call,
            loc: RetLoc::Live(_),
        } = value.op
        else {
            return false;
        };
        matches!(
            function.values.get(call as usize).map(|call| &call.op),
            Some(Op::Call(site)) if site.convention.is_some_and(is_go_register_convention)
        )
    });
    if !further_result {
        return IdMap::default();
    }
    // What the function itself reads: an operand of anything but a call's
    // candidate argument list (every tracked Go argument register is a
    // candidate, read or not), and a returned integer result.
    let mut read = vec![false; function.values.len()];
    let mut mark = |value: ValueId| {
        if let Some(read) = read.get_mut(value as usize) {
            *read = true;
        }
    };
    for value in &function.values {
        match &value.op {
            Op::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    mark(value);
                }
            }
            op => op.for_each_operand(&mut mark),
        }
    }
    for block in &function.blocks {
        match &block.term {
            Terminator::TailCall { site, .. } => {
                if let Target::Indirect { value } = site.target {
                    mark(value);
                }
            }
            Terminator::Return { values, .. } => {
                for &(loc, value) in values {
                    if matches!(loc, RetLoc::Integer(_)) {
                        mark(value);
                    }
                }
            }
            term => term.for_each_operand(&mut mark),
        }
    }
    let mut reach: IdMap<ValueId, usize> = IdMap::default();
    for (id, value) in function.values.iter().enumerate() {
        let Op::CallResult {
            call,
            loc: RetLoc::Live(var),
        } = value.op
        else {
            continue;
        };
        if !read[id] {
            continue;
        }
        let Some(Op::Call(site)) = function.values.get(call as usize).map(|call| &call.op) else {
            continue;
        };
        let Some(convention) = site
            .convention
            .filter(|&convention| is_go_register_convention(convention))
        else {
            continue;
        };
        let name = function.var_name(var);
        if let Some(position) = argument_registers(convention)
            .iter()
            .position(|&root| root == name)
        {
            let entry = reach.entry(call).or_default();
            *entry = (*entry).max(position + 1);
        }
    }
    reach
}

/// The candidate argument in register `root` of a Go call when it holds
/// what an earlier Go call left there as a further result, and the earlier
/// call's argument list reaches that register. Either way the register
/// holds that further result at this call, so showing it is true of the
/// machine state; whether this call takes it is the heuristic. It is
/// shown only where the earlier call was handed the register too, so a
/// register a call only returns in (most results go unread) does not
/// extend the list. `calls_at` as for `narrow_argument`.
fn passed_through<'a>(
    function: &Function,
    site: &'a CallSite,
    root: &str,
    callees: &dyn CalleeSource,
    calls_at: &BTreeSet<InsnIx>,
) -> Option<&'a Arg> {
    let var = register(function, root)?;
    let arg = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(var))?;
    let Op::CallResult {
        call,
        loc: RetLoc::Live(result),
    } = function.value(arg.value).op
    else {
        return None;
    };
    let Some(Op::Call(earlier)) = function.values.get(call as usize).map(|value| &value.op) else {
        return None;
    };
    // The earlier call's own argument list, as recovered without further
    // results, must reach the register.
    let (handed, _) = arguments(
        function,
        earlier,
        None,
        None,
        callees,
        false,
        0,
        calls_at,
        false,
        false,
        &mut StackEvidence::default(),
    );
    handed
        .iter()
        .any(|handed| handed.place == ArgPlace::Register(result))
        .then_some(arg)
}

/// `further` is how many argument positions the further results the
/// function reads after a Go call reach (`further_positions`); `calls_at`
/// as for `narrow_argument`. `valid_c`: the valid-C layer, under which a
/// direct call that no prototype counts takes the count its callee's closed
/// body gives it (`closed_arguments`).
#[allow(clippy::too_many_arguments)]
fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    prototype: Option<Prototype>,
    callees: &dyn CalleeSource,
    tail: bool,
    further: usize,
    calls_at: &BTreeSet<InsnIx>,
    valid_c: bool,
    call_boundaries: bool,
    stack: &mut StackEvidence<'_>,
) -> (Vec<RecoveredArg>, Source) {
    let Some(convention) = site.convention else {
        return (Vec::new(), Source::Unknown);
    };
    if let CallConvention::I386(call) = convention {
        let words: &[ValueId] = if tail {
            i386::handed_words(function, site)
        } else {
            &[]
        };
        let (args, source, covered) = i386::arguments(function, site, words, frame, call, calls_at);
        stack.covered_stack_words = covered;
        return (args, source);
    }
    let mips_o32 = convention == CallConvention::MipsO32;
    if mips_o32 && !matches!(site.target, Target::Direct { .. }) {
        return (Vec::new(), Source::Unknown);
    }
    let registers = argument_registers(convention);
    if registers.is_empty() {
        return (Vec::new(), Source::Unknown);
    }
    let declared = prototype.map_or(0, |prototype| usize::from(prototype.parameters));
    // One entry per argument register: the value before the call, absent
    // when an earlier call or an unmodeled instruction left it unknown on
    // some path.
    //
    // Both words of a `double` that an earlier call left in R0 and R1 (the base
    // AAPCS32) are arguments together, although the second one alone would be
    // no evidence.
    let words = if convention == CallConvention::Aapcs32 && stack.read_since.is_some() {
        super::arm32_float_results::passed_words(function, site, callees)
    } else {
        [false; 2]
    };
    // Under the 0.2.5 outputs, 8 bytes in two registers are looked at, as an
    // argument and as the result of an earlier call.
    let pairs = stack.read_since.is_some() && passes_pairs(convention);
    let closed = stack.closed;
    let seen = Seen::new(site, convention, callees, closed);
    let state: Vec<Option<(&Arg, Held)>> = registers
        .iter()
        .enumerate()
        .map(|(index, root)| {
            let var = register(function, root)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            let held = if index % 2 == 1 && words.get(index / 2) == Some(&true) {
                Held::Set
            } else {
                match held_or_moved(function, arg, pairs) {
                    Held::Unknown
                        if pairs && holds_further_result(function, arg) && seen.reads(index) =>
                    {
                        Held::Set
                    }
                    held => held,
                }
            };
            (held != Held::Unknown).then_some((arg, held))
        })
        .collect();
    let state = without_carried(state, site, convention, declared, prototype, callees, stack);
    // The registers the function left unknown, not those a rule below takes out.
    let lost = (state.iter().enumerate())
        .filter(|(_, entry)| pairs && entry.is_none())
        .fold(0u32, |mask, (index, _)| mask | 1 << index);
    let unknown = |index: usize| lost & (1 << index) != 0;
    let state = without_leftovers(state, declared, site, convention, callees);
    // What the stack protector left in a register is mostly no argument
    // (`guard_registers`). A declaration that has one there is believed.
    let guard = match stack.read_since {
        Some(since) if prototype.is_none_or(|prototype| prototype.variadic) => {
            let behind = u32::MAX.checked_shl(declared as u32).unwrap_or(0);
            match since.spent(convention) & behind {
                0 => None,
                spent => Some(spent),
            }
        }
        _ => None,
    };
    let BehindGuard {
        mut state,
        read_to,
        open_to,
        doubtful,
    } = match guard {
        Some(spent) => without_spent(function, state, spent, site, convention, callees, stack),
        None => BehindGuard {
            state,
            ..BehindGuard::default()
        },
    };
    // On an indirect call with no prototype, scratch registers holding the
    // call target address (or the vtable / descriptor pointer loaded solely to
    // compute that target) are not call arguments. Truncate contiguous
    // heuristic register arguments before the first target-chain slot.
    if prototype.is_none()
        && let Target::Indirect { value: target_val } = site.target
    {
        let mut chain: smallvec::SmallVec<[ValueId; 16]> = smallvec::SmallVec::new();
        let mut work: smallvec::SmallVec<[(ValueId, u8); 16]> =
            smallvec::smallvec![(target_val, 0u8)];
        while let Some((vid, depth)) = work.pop() {
            if chain.contains(&vid) || depth > 5 || chain.len() >= 16 {
                continue;
            }
            chain.push(vid);
            match &function.value(vid).op {
                Op::Load { addr, .. } => work.push((*addr, depth + 1)),
                Op::Bin(
                    BinaryOp::Add | BinaryOp::Subtract | BinaryOp::And | BinaryOp::Or,
                    a,
                    b,
                ) => {
                    if !matches!(function.value(*a).op, Op::Const(_)) {
                        work.push((*a, depth + 1));
                    }
                    if !matches!(function.value(*b).op, Op::Const(_)) {
                        work.push((*b, depth + 1));
                    }
                }
                Op::Ext { v, .. } | Op::Extract { v, .. } => {
                    work.push((*v, depth + 1));
                }
                Op::Intrinsic { name, args }
                    if matches!(
                        function.intrinsics.get(*name as usize),
                        Some(super::hir::IntrinsicDef::Value {
                            op: super::hir::ValueOp::ByteSwap { .. },
                        })
                    ) =>
                {
                    if let Some(&inner) = args.first() {
                        work.push((inner, depth + 1));
                    }
                }
                _ => {}
            }
        }
        let mut indirect_target_cap = state.len();
        // Only treat intermediate values as target-only if they are NOT `this`
        // (slot 0) or a `LiveIn` parameter; slot 0 is commonly both `this` and
        // the base from which the vtable pointer is loaded.
        for (idx, entry) in state.iter().enumerate().skip(1) {
            if let Some((arg, Held::Set)) = entry
                && chain.contains(&arg.value)
                && !matches!(function.value(arg.value).op, Op::LiveIn(_))
            {
                indirect_target_cap = idx;
                break;
            }
        }
        for slot in &mut state[indirect_target_cap..] {
            *slot = None;
        }
    }
    let floats = float_arguments(function, site, convention, &state);
    let gpr_mask = match site.target {
        Target::Direct { address } if prototype.is_some_and(|p| !p.variadic) => {
            callees.parameter_gpr_mask(&Callee::Address(address))
        }
        _ => None,
    };
    let pointer = pointer_position(function, site, convention);
    // Up to where the registers the function set may be arguments.
    let mut set_to = 0;
    let (count, source) = match prototype {
        Some(prototype) if !prototype.variadic => {
            (usize::from(prototype.parameters), Source::Prototype)
        }
        _ => {
            // The last register the function set itself bounds the count:
            // a register still holding its entry value past that point is
            // not evidence of an argument. Nor is the register the call
            // goes through, or one behind it.
            set_to = state[..pointer.unwrap_or(state.len())]
                .iter()
                .rposition(|arg| arg.is_some_and(|(_, held)| held == Held::Set))
                .map_or(0, |last| last + 1);
            let settled = settled_arguments(&state[..set_to], site, convention, callees, stack);
            let set = settled.count;
            if !settled.open {
                set_to = set;
            }
            let declared = prototype.map_or(0, |prototype| usize::from(prototype.parameters));
            // A floating-point argument is one the function set. One
            // that may be a temporary is no evidence of a position.
            let float = floats
                .iter()
                .rposition(|entry| entry.is_some_and(|(.., uncertain)| !uncertain))
                .map_or(0, |last| last + 1);
            // A callee that provably reads none takes none.
            if settled.none && float.max(declared) == 0 {
                return (Vec::new(), Source::Summary);
            }
            // A zero of the stack protector that may be an argument; or, where
            // the function set none and the list ends in front of what the
            // protector left, what it received and never wrote.
            if doubtful || set_to == 0 {
                set_to = set_to.max(open_to);
            }
            let popped = popped_and_read(function, &state, set, site, convention, callees);
            let count = set.max(float).max(declared).max(popped).max(read_to);
            (count, Source::Heuristic)
        }
    };
    // AAPCS32 passes an argument of 8 bytes in R2 and R3 behind one word in R0,
    // and R1 stays empty.
    let mut state = state;
    let mut count = count;
    let mut empty = words[1];
    // The callee's code may show it here already, as below.
    let shown = pairs
        && matches!(state[..], [Some(_), None, _, _])
        && is_empty_before_eight_bytes(&state, 1, count, &seen, |_| false);
    if source == Source::Heuristic
        && !empty
        && stack.read_since.is_some()
        && !shown
        && let [Some(_), None, low, high] = &mut state[..]
        && matches!(
            convention,
            CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp
        )
    {
        match arm::behind_empty(function, site, callees, count, stack) {
            arm::Behind::Pair(pair) => {
                [*low, *high] = pair.map(|arg| Some((arg, Held::Set)));
                count = registers.len();
                empty = true;
            }
            arm::Behind::Open => stack.pair_open = true,
            arm::Behind::Nothing => {}
        }
    }
    let state = state;
    // What the function received in the next registers and never touched is an
    // argument as well where the callee's code uses it, `luaD_call(L, func, n)`
    // with R2 as it came, and so is what it set there.
    // So are 8 bytes behind an empty register: `luaH_getint(t, key)`, where the
    // function received the key in R2 and R3.
    let received = |at: usize| {
        matches!(state.get(at), Some(Some((_, Held::Entry | Held::Set)))) && seen.uses(at)
    };
    // On other CPUs only a tail call is asked about: there most calls find such
    // registers behind their arguments.
    let asked = pairs
        || tail
            && stack.read_since.is_some()
            && reads_are_asked(convention)
            && !is_go_register_convention(convention);
    let own = |at: usize| matches!(state.get(at), Some(Some((_, Held::Entry))));
    // The function moved this register to the one in front of it, and it still
    // holds the same.
    let repeats = |at: usize| {
        let value = |at: usize| state.get(at).copied().flatten().map(|(arg, _)| arg.value);
        let same = |a, b| a == b || function.value(a).op == function.value(b).op;
        own(at)
            && at > 0
            && (value(at - 1).zip(value(at))).is_some_and(|(before, here)| same(before, here))
    };
    if asked && source == Source::Heuristic && prototype.is_none() && count > 0 {
        loop {
            if received(count) {
                count += 1;
            } else if pairs
                && count % 2 == 1
                && (matches!(state.get(count), Some(None)) || repeats(count))
                && [count + 1, count + 2].into_iter().all(own)
                && [count + 1, count + 2].into_iter().all(received)
                && !seen.reads(count)
            {
                count += 3;
            } else if (count..registers.len())
                .take_while(|&at| own(at))
                .any(received)
            {
                count += 1;
            } else {
                break;
            }
        }
    }
    // A hard-float function passes a `double` in D0 and leaves alone what the
    // call before left in R0. That is no argument of a callee whose whole code
    // reads no core register.
    if source == Source::Heuristic
        && convention == CallConvention::Aapcs32Vfp
        && stack.read_since.is_some()
        && let [Some((arg, Held::Set)), ..] = state[..]
        && count == 1
        && is_left(function, arg)
        && let Target::Direct { address } = site.target
        && stack.closed_reads(callees, address, convention) == Some(0)
    {
        return (Vec::new(), Source::Summary);
    }
    // AAPCS32 (IR schema 61): a direct callee whose own code provably reads
    // none of r0-r3 (`callee_reads`: an exact empty answer) takes no
    // argument, whatever the caller left in them.
    if source == Source::Heuristic
        && convention == CallConvention::Aapcs32
        && let Target::Direct { address } = site.target
        && callees.argument_reads(address, convention) == Some(0)
        && !(asked && prototype.is_none() && (0..registers.len()).any(received))
    {
        return (Vec::new(), Source::Summary);
    }
    // A compiler drops a stack slot with a pop into a register that nothing
    // needs any more. Where the function sets no argument and the callee is
    // not known to read that register, it ends the list, whatever the callee
    // is said to read behind it: arguments leave no gap.
    let end = (count == 0 && source == Source::Heuristic)
        .then(|| state.iter().position(|entry| is_popped(function, entry)))
        .flatten();
    // Behind the registers that the callee's code reads may stand others that it
    // uses in code that was not followed, and that the function received; and
    // others that it hands on through a pointer: nothing says whether those are
    // arguments. Behind a full set of registers that the function only hands on
    // may stand more on the stack.
    let with_more = |mut args: Vec<RecoveredArg>, stack: &mut StackEvidence<'_>| {
        let uses = |at: usize| asked && prototype.is_none() && seen.uses(at);
        for (index, arg) in args.iter_mut().enumerate() {
            if arg.confidence == Confidence::Low && uses(index) {
                arg.confidence = Confidence::Medium;
            }
        }
        while asked
            && let index = args.len()
            && let Some(Some((arg, Held::Entry))) = state.get(index)
        {
            let certain = uses(index);
            let behind = || {
                let mut more = (index + 1..registers.len()).take_while(|&at| own(at));
                more.any(uses)
            };
            if !certain && !seen.hands_through(index) && !behind() {
                break;
            }
            let ArgLoc::Register(var) = arg.loc;
            stack.marked |= !certain;
            args.push(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                float: None,
                value: narrow_argument(function, arg.value, calls_at),
                confidence: if certain {
                    Confidence::Medium
                } else {
                    Confidence::Low
                },
            });
        }
        // The next register is one the callee's code uses, and nothing says what
        // it holds.
        let next = args.len();
        if pairs && next > 0 && unknown(next) && uses(next) {
            stack.incomplete = true;
            stack.unmet = Some(registers[next]);
        }
        if pairs && next == registers.len() && !seen.only_pushes_last() {
            push_stack_arguments(
                function,
                site,
                frame,
                convention,
                MAX_STACK_ARGUMENTS,
                call_boundaries,
                tail,
                Source::Summary,
                stack,
                &mut args,
            );
        }
        args
    };
    // The valid-C layer: where the caller set no argument and no prototype
    // counts the call, the callee's own closed body gives the count, none
    // when it reads none. (Asked only where the caller's writes show
    // nothing, as the callee reads below are: a callee that reads nothing
    // would not take away what the caller set, and asking at every call
    // would analyse every callee.)
    if valid_c
        && count == 0
        && source == Source::Heuristic
        && prototype.is_none()
        && let Some(args) = closed_arguments(
            function, &state, site, convention, callees, calls_at, end, stack,
        )
    {
        return (with_more(args, stack), Source::Summary);
    }
    // Nothing the caller wrote and no declaration shows an argument: the
    // callee's own reads may (a wrapper forwarding its arguments, a tail
    // jump).
    if count == 0
        && source == Source::Heuristic
        && let Some(args) = read_arguments(
            function, &state, site, convention, callees, calls_at, end,
        )
        .or_else(|| {
            // It moves what it does not read before its code ends here, or it
            // is behind a stub. The list is known where the function has all
            // of this as received, and none where a signature has more.
            if !asked || prototype.is_some() || !(0..registers.len()).any(received) {
                return None;
            }
            let read = if pairs { 0 } else { seen.least().registers };
            let wanted = |&at: &usize| seen.uses(at) || read & (1 << at) != 0;
            let wanted = (0..registers.len()).rfind(wanted).map_or(0, |at| at + 1);
            let signature = || forwarded_arguments(function, site, &state, callees);
            if !(0..wanted).all(own)
                || tail && signature().is_some_and(|signature| signature.len() > wanted)
            {
                return None;
            }
            let args = read_registers(function, &state, site, convention, read, calls_at, end);
            Some(args.unwrap_or_default())
        })
    {
        if let Some(stub) = asked_stub(site, convention, callees) {
            // A documented signature says how many a tail call hands on (below).
            if tail
                && let Some(all) = forwarded_arguments(function, site, &state, callees)
                && all.len() >= args.len()
            {
                return (all, Source::Heuristic);
            }
            stack.incomplete |= may_take_more(args.len(), stub, convention, callees);
        }
        return (with_more(args, stack), Source::Summary);
    }
    // A tail call to an unknown callee hands the function's own parameters
    // on as they arrived. A documented signature of the function (a
    // library row, an export or a stub) says which registers those are;
    // showing them is better than `(?)`, and it is the forwarding
    // `structure_tail` marks. Only the callee source's entry prototype is
    // seen here: a signature the types store applies at read time leaves
    // the call as `(?)`.
    if count == 0
        && source == Source::Heuristic
        && tail
        && !is_go_register_convention(convention)
        && let Some(args) = forwarded_arguments(function, site, &state, callees)
    {
        return (args, Source::Heuristic);
    }
    if let Some(end) = end
        && let Some(args) = restored_arguments(function, &state, end, tail, calls_at)
    {
        return (args, Source::Heuristic);
    }
    let mut args = Vec::new();
    let mut gap = 0;
    // Whether the function set a register for this call alone: one it read
    // afterwards may hold a temporary.
    let since = stack.read_since;
    let alone = |index: usize| {
        matches!(state.get(index), Some(Some((_, Held::Set))))
            && since.is_none_or(|since| since.read(convention, index) == 0)
    };
    // In ARM32 code `arm::behind_empty` decides where the callee does not show it.
    let unseen = |index: usize| convention == CallConvention::Ppc32Sysv && alone(index);
    // Whether a list that ends in front of the register at `behind` leaves an
    // argument out. The function set one behind it for this call, or moved
    // there what an earlier call left, and the callee's code does not show that
    // it takes none. Or that code uses the register. This is not asked where the
    // register holds only what an earlier call left, as behind most lists: a
    // compiler writes an argument behind the last call. But it can leave the
    // second word of a result where it is, and the remainder of a division. The
    // second word of an argument of 8 bytes may be the result of one of several
    // calls, too, and what then stands there is lost.
    let is_short = |behind: usize| {
        let sets = |at| alone(at) && seen.may_read(at);
        let lost = || {
            let argument = |index: usize| {
                let var = register(function, registers[index])?;
                let mut args = site.args.iter();
                args.find(|arg| arg.loc == ArgLoc::Register(var))
            };
            let uses = |index: usize| seen.uses(index);
            let arg = argument(behind);
            match arg.map_or(Lost::Left, |arg| Lost::of(function, arg, calls_at)) {
                Lost::Moved => uses(behind) || seen.whole().is_none(),
                Lost::Left if behind > 1 && behind % 2 == 1 => uses(behind),
                Lost::Left if convention == CallConvention::Ppc32Sysv => {
                    behind == 1 && uses(behind)
                }
                Lost::Left => {
                    let first = argument(0).filter(|_| behind == 1);
                    first.is_some_and(|first| is_left(function, first)) && uses(behind)
                        || closed.is_some_and(|closed| closed.divides(function, callees))
                            && (behind..registers.len()).any(uses)
                }
                Lost::Other => uses(behind),
            }
        };
        pairs
            && source == Source::Heuristic
            && (1..registers.len()).contains(&behind)
            && unknown(behind)
            && ((behind + 1..count).any(sets) || lost())
    };
    // The register that makes it certain: the callee's code uses it. Without one
    // the list says nothing, unless no code can tell: behind a pointer, or in a
    // function with variable arguments.
    let no_code = seen.code.is_none() || prototype.is_some_and(|known| known.variadic);
    let end_short = |behind: usize, stack: &mut StackEvidence<'_>| {
        if !is_short(behind) {
            return;
        }
        let uses = |at: usize| seen.uses(at) || at == 1 && seen.divides_words();
        let at = (behind..registers.len()).find(|&at| uses(at));
        stack.unmet = at.map(|at| registers[at]);
        stack.pair_open |= at.is_none() && no_code;
        stack.incomplete |= at.is_some() || no_code;
    };
    for (index, arg) in state.iter().take(count).enumerate() {
        if let Some(mask) = gpr_mask
            && index < 16
            && (mask & (1u16 << index)) == 0
        {
            continue;
        }
        // The position's XMM register holds the argument.
        if let Some((float, value, lane, uncertain)) = floats.get(index).copied().flatten() {
            let ArgLoc::Register(var) = float.loc;
            args.push(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                value,
                confidence: match source {
                    _ if uncertain => Confidence::Low,
                    Source::Prototype => Confidence::High,
                    _ => Confidence::Medium,
                },
                float: Some(lane),
            });
            continue;
        }
        // An argument register left unknown ends the list: what follows it
        // cannot be placed. But 8 bytes in R2 and R3 behind one word in R0
        // leave R1 empty.
        if (arg.is_none() || pairs && repeats(index))
            && source != Source::Prototype
            && (index == 1 && empty
                || (unknown(index) || pairs && own(index + 1))
                    && index >= declared
                    && is_empty_before_eight_bytes(&state, index, count, &seen, unseen))
        {
            gap += 1;
            continue;
        }
        // What a callee without a result left there has a name, and the
        // function does not know the argument.
        let Some(arg) = arg
            .map(|(arg, _)| arg)
            .or_else(|| leftover_argument(function, site, convention, index))
        else {
            end_short(index, stack);
            return (args, source);
        };
        let ArgLoc::Register(var) = arg.loc;
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: match source {
                Source::Prototype => Confidence::High,
                _ => Confidence::Medium,
            },
        });
    }
    // A Go call whose further results the function reads (in `x4`, say)
    // may take every register below as an argument: the convention passes
    // and returns in the same registers, and no signature says how many
    // the callee takes. The registers the list did not reach are shown
    // with what they hold at the call, marked as arguments the callee may
    // not take (`/*?*/`): a value the function computed, an entry value or
    // a further result an earlier Go call left there. A register left
    // unknown ends them, and so does the one the call goes through.
    if source == Source::Heuristic && is_go_register_convention(convention) {
        let further = further.min(pointer.unwrap_or(further));
        for (position, root) in registers.iter().enumerate().take(further).skip(args.len()) {
            let held = state[position]
                .map(|(arg, _)| arg)
                .or_else(|| passed_through(function, site, root, callees, calls_at));
            let Some(arg) = held else {
                break;
            };
            let ArgLoc::Register(var) = arg.loc;
            args.push(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                float: None,
                value: narrow_argument(function, arg.value, calls_at),
                confidence: Confidence::Low,
            });
        }
    }
    // Whether the registers are used up: a list that ends before the last
    // one passes nothing on the stack.
    let mut full = args.len() + gap >= registers.len() && count >= registers.len();
    if source == Source::Heuristic {
        let listed = args.len() + gap;
        let mut uncertain = |arg: &Arg| {
            stack.marked = true;
            let ArgLoc::Register(var) = arg.loc;
            args.push(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                float: None,
                value: narrow_argument(function, arg.value, calls_at),
                confidence: Confidence::Low,
            });
        };
        // Between the last register the function set and the one the call
        // goes through, a register it never wrote is as likely an argument
        // handed on (`cb(ctx, arg)` in a function of three parameters) as
        // it is not: the compiler took the next free register for the
        // pointer, or a later one. It is shown as one the callee may not
        // take, and makes no parameter of the function
        // (`summary::real_uses`). So is what stands behind the settled
        // arguments (`settled_arguments`).
        let end = pointer.unwrap_or(set_to);
        for arg in state.get(listed..end).unwrap_or_default() {
            // What a pop left there to drop a stack slot is none, and ends
            // the list.
            if is_popped(function, arg) {
                break;
            }
            let Some((arg, _)) = arg else {
                break;
            };
            uncertain(arg);
        }
        // AAPCS32 passes an argument of 8 bytes in an even register and the
        // next. Behind one word in R0 that leaves R1 empty, and compilers
        // put the pointer there: `q(f, a)` with a double is R0, R2:R3, and
        // `blx r1`. The gap is no argument; what follows it may be.
        if matches!(
            convention,
            CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp
        ) && pointer == Some(1)
            && let [Some(_), _, Some((low, _)), Some((high, _))] = state[..]
        {
            uncertain(low);
            uncertain(high);
            full = true;
        }
    }
    end_short(args.len() + gap, stack);
    // Stack arguments exist only past a full set of register arguments. The words
    // that the callee's code reads are added in `arm::stack_arguments`.
    if !full || pairs && source != Source::Prototype && seen.only_pushes_last() {
        return (args, source);
    }
    let mut wanted = match source {
        Source::Prototype => count - registers.len(),
        _ => MAX_STACK_ARGUMENTS,
    };
    if stack.lookup.is_some()
        && convention == CallConvention::SysvAmd64
        && let Some(proto) = prototype.filter(|p| usize::from(p.parameters) > registers.len())
        && let Some(row) = super::protos::by_row_id(super::protos::RowId(proto.row))
        && let Some(assignment) = row.assign(AbiId::SysvAmd64)
        && let Some(params) = assignment.params.get(registers.len()..)
    {
        let prefix = sysv_stack_prefix(params);
        if prefix < params.len() {
            wanted = prefix;
            stack.incomplete = true;
        }
    }
    push_stack_arguments(
        function,
        site,
        frame,
        convention,
        wanted,
        call_boundaries,
        tail,
        source,
        stack,
        &mut args,
    );
    (args, source)
}

/// Lists behind a full set of register arguments what the function stored for
/// the call in up to `wanted` slots on the stack ([`outgoing_slots`]).
#[allow(clippy::too_many_arguments)]
fn push_stack_arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    convention: CallConvention,
    wanted: usize,
    call_boundaries: bool,
    tail: bool,
    source: Source,
    stack: &mut StackEvidence<'_>,
    args: &mut Vec<RecoveredArg>,
) {
    let (Some(frame), Some(base)) = (frame, outgoing_stack_base(convention)) else {
        return;
    };
    let slot_bytes = stack_argument_slot_bytes(convention);
    let tail = tail && stack.read_since.is_some() && passes_pairs(convention);
    let (slots, cut) = outgoing_slots(
        function,
        site,
        frame,
        convention,
        base,
        wanted,
        call_boundaries,
        tail,
        stack,
    );
    stack.incomplete |= cut;
    for (index, slot) in slots.iter().enumerate() {
        let Some(value) = slot else {
            break;
        };
        // A push of a value nobody passed made room for this call or for an
        // earlier one, unless the callee is known to read the slot. So did a
        // push of any unread entry value behind the last stack argument that
        // the callee reads, if it is known to read no more: a variadic callee
        // reads what the call passes. A save of D8 to D15 passes nothing.
        // A function that sets no register for the call saves R3 or LR there.
        let nobody_passed =
            function.pushed_leftover(*value) || function.saved_half(convention, *value).is_some();
        if source == Source::Summary && matches!(function.value(*value).op, Op::LiveIn(_)) {
            break;
        }
        if source != Source::Prototype
            && ((nobody_passed && stack.width(index).0 == 0)
                || (function.pushed_for_room(*value) && stack.ends_before(index)))
        {
            break;
        }
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Stack {
                offset: (base + slot_bytes * index as i64) as u32,
            },
            float: None,
            value: *value,
            confidence: match source {
                _ if stack.lookup.is_some() && function.value(*value).bits < 64 => {
                    if stack.width(index).1 {
                        Confidence::Medium
                    } else {
                        Confidence::Low
                    }
                }
                Source::Prototype => Confidence::Medium,
                _ => Confidence::Low,
            },
        });
    }
}

/// What `CalleeSource::closed_argument_reads` says of the functions that one
/// function calls. A function may call another one thousands of times, and each
/// answer follows the code of the callee again.
#[derive(Default)]
struct ClosedReads {
    known: std::cell::RefCell<super::id_hash::InputMap<u64, (CallConvention, Option<u32>)>>,
    /// What `CalleeSource::used_reads` says of them.
    used: std::cell::RefCell<super::id_hash::InputMap<u64, (CallConvention, UsedReads)>>,
    divides: std::cell::OnceCell<bool>,
    /// `shown_arguments::uses_received` of the function.
    uses: std::cell::OnceCell<u32>,
}

impl ClosedReads {
    /// The registers of `registers` whose received value the function uses.
    fn uses_received(&self, function: &Function, registers: &[&str]) -> u32 {
        *self.uses.get_or_init(|| {
            let vars: Vec<_> = (registers.iter().map(|root| register(function, root))).collect();
            shown_arguments::uses_received(function, &vars)
        })
    }

    /// Whether the function calls one of the two run-time helpers of 32-bit ARM
    /// code that leave a result of 8 bytes in R2 and R3, the remainder.
    fn divides(&self, function: &Function, callees: &dyn CalleeSource) -> bool {
        *self.divides.get_or_init(|| {
            let mut asked = BTreeSet::new();
            function.values.iter().any(|value| {
                let Op::Call(site) = &value.op else {
                    return false;
                };
                let Target::Direct { address } = site.target else {
                    return false;
                };
                asked.insert(address)
                    && callees.name(address).is_some_and(|name| {
                        ["__aeabi_ldivmod", "__aeabi_uldivmod"].contains(&name.as_str())
                    })
            })
        })
    }

    fn of(
        &self,
        callees: &dyn CalleeSource,
        address: u64,
        convention: CallConvention,
    ) -> Option<u32> {
        if let Some(&(under, reads)) = self.known.borrow().get(&address)
            && under == convention
        {
            return reads;
        }
        let reads = callees.closed_argument_reads(address, convention);
        self.known.borrow_mut().insert(address, (convention, reads));
        reads
    }
}

/// Read widths for narrow writes, potential overlaps and the extent
/// of stack arguments a direct callee reads.
/// Both argument walks use the same evidence for this call.
#[derive(Default)]
struct StackEvidence<'a> {
    lookup: Option<&'a dyn Fn() -> StackWidths>,
    widths: std::cell::OnceCell<StackWidths>,
    /// `CalleeSource::stack_arguments_end` of a callee without a declaration.
    end: Option<&'a dyn Fn() -> Option<u8>>,
    incomplete: bool,
    /// [`RecoveredCall::register_unmet`].
    unmet: Option<&'static str>,
    /// [`ReadSince`] for this call, under the 0.2.5 outputs.
    read_since: Option<SinceHere<'a>>,
    /// Whether registers are shown that the call may only hand on
    /// ([`RecoveredCall::marked`]).
    marked: bool,
    /// What stands in R2 or R3 may be an argument, and the list does not say
    /// so ([`arm::Behind::Open`]); or what the function set in a register behind
    /// the list, for a callee without code to look at.
    pair_open: bool,
    /// [`RecoveredCall::slot_unmet`].
    slot_open: bool,
    /// The answers the other calls of the function have got.
    closed: Option<&'a ClosedReads>,
    /// Additional 32-bit stack argument words covered by an in-place C++
    /// constructor initialization on i386 (`calls_i386`).
    covered_stack_words: u8,
}

impl StackEvidence<'_> {
    /// `CalleeSource::closed_argument_reads`, asked once per callee.
    fn closed_reads(
        &self,
        callees: &dyn CalleeSource,
        address: u64,
        convention: CallConvention,
    ) -> Option<u32> {
        match self.closed {
            Some(closed) => closed.of(callees, address, convention),
            None => callees.closed_argument_reads(address, convention),
        }
    }

    fn width(&self, slot: usize) -> (i64, bool) {
        let Some(lookup) = self.lookup else {
            return (0, false);
        };
        let widths = self.widths.get_or_init(lookup);
        let bytes = widths.bytes[slot];
        (i64::from(bytes), widths.exact && bytes != 0)
    }

    /// Whether the callee's body reads stack arguments, and is known to read
    /// none at `slot` or behind it.
    fn ends_before(&self, slot: usize) -> bool {
        let (Some(lookup), Some(end)) = (self.lookup, self.end) else {
            return false;
        };
        let bytes = &self.widths.get_or_init(lookup).bytes;
        let last = bytes.iter().rposition(|&bytes| bytes != 0);
        last.is_some_and(|last| last < slot) && end().is_some_and(|end| usize::from(end) <= slot)
    }

    fn covered(&self, slot: usize, bytes: i64) -> bool {
        let (needed, exact) = self.width(slot);
        exact && needed <= bytes
    }

    fn wanted(&self, slots: u32) -> usize {
        // The original mask records only the slot where a load starts.
        // A crossing load also needs the next slot, even if its width
        // is only a lower bound. Keep that continuation low confidence.
        let count = (32 - slots.leading_zeros()) as usize;
        let Some(lookup) = self.lookup else {
            return count;
        };
        let widths = self.widths.get_or_init(lookup);
        widths
            .bytes
            .iter()
            .rposition(|&bytes| bytes != 0)
            .map_or(count, |last| count.max(last + 1))
    }

    fn uncertain(&self, slot: usize, bits: u16) -> bool {
        self.lookup.is_some() && bits < 64 && !self.width(slot).1
    }
}

/// A SysV stack parameter can occupy multiple words or need alignment
/// padding. Stop before the first position the scalar walk cannot place.
pub(super) fn sysv_stack_prefix(params: &[super::abi::ParamLoc]) -> usize {
    params
        .iter()
        .enumerate()
        .take_while(|(index, param)| {
            matches!(param.place, super::abi::Place::Stack(slot)
            if slot.bytes == 8 && slot.call_sp_offset == *index as i32 * 8)
        })
        .count()
}

fn stack_widths(
    site: &CallSite,
    prototype: Option<Prototype>,
    declared: Option<&super::library_types::known::FnSig>,
    callees: &dyn CalleeSource,
) -> StackWidths {
    use super::abi::{DataModel, ParamKind};
    use super::library_types::known::K;
    let mut widths = StackWidths::default();
    let Some(convention) = site.convention else {
        return widths;
    };
    let Some(prototype) = prototype else {
        if let Target::Direct { address } = site.target {
            return callees
                .stack_argument_widths(address, convention)
                .unwrap_or_default();
        }
        return widths;
    };
    // `callees::convert` checks the register prefix. A Microsoft x64
    // floating-point parameter after position four also has a stack slot.
    let skip = argument_registers(convention).len();
    if let Some(signature) = declared {
        for (width, (_, kind)) in widths
            .bytes
            .iter_mut()
            .zip(signature.params.iter().skip(skip))
        {
            *width = match kind {
                K::U(_, bytes) | K::S(_, bytes) => *bytes,
                K::P(..) => 8,
            };
        }
    } else if let Some(row) = super::protos::by_row_id(super::protos::RowId(prototype.row)) {
        let model = if convention == CallConvention::MicrosoftX64 {
            DataModel::Llp64
        } else {
            DataModel::Lp64
        };
        for (width, kind) in widths
            .bytes
            .iter_mut()
            .zip(row.param_kinds(model).into_iter().skip(skip))
        {
            match kind {
                ParamKind::Integer {
                    bytes: bytes @ (1 | 2 | 4 | 8),
                }
                | ParamKind::Float {
                    bytes: bytes @ (4 | 8),
                } => *width = bytes,
                _ if convention == CallConvention::SysvAmd64 => break,
                _ => {}
            }
        }
    }
    widths.exact = true;
    widths
}

/// The newest store to each outgoing slot, for both the ordinary argument
/// walk and the call-boundaries layer's recovery from callee reads. Both
/// consumers need a contiguous prefix, so a conflict cuts off that slot
/// and all later ones. The second result reports a lost prefix of stores
/// that would have supplied arguments before the overlap check.
///
/// With `tail` the slots are those the function got its own arguments in, and
/// it may have read them before it wrote them for the function it jumps to.
#[allow(clippy::too_many_arguments)]
fn outgoing_slots(
    function: &Function,
    site: &CallSite,
    frame: &Frame,
    convention: CallConvention,
    base: i64,
    wanted: usize,
    call_boundaries: bool,
    tail: bool,
    stack: &StackEvidence<'_>,
) -> (Vec<Option<ValueId>>, bool) {
    let Some(sp_at_call) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .and_then(|arg| entry_stack_offset(function, arg.value, frame.sp))
    else {
        return (Vec::new(), false);
    };
    let mips_o32 = convention == CallConvention::MipsO32;
    let check_overlap =
        call_boundaries && super::stack_arguments::takes_stack_arguments(convention);
    // Walk the stores that lead to the call's memory state. The walk ends
    // at the previous call, at a join, or at anything else that is not a
    // store: beyond it a slot's content is not known to be for this call.
    let mut slots: Vec<Option<ValueId>> = vec![None; wanted.min(MAX_STACK_ARGUMENTS)];
    let slot_bytes = stack_argument_slot_bytes(convention);
    let max_offset = slot_bytes * slots.len() as i64;
    let mut memory = site.mem;
    let evidence = check_overlap && stack.lookup.is_some();
    let mut candidates = 0u32;
    let mut stopped_early = true;
    let mut states = Vec::new();
    for _ in 0..MAX_STORE_WALK {
        let Some(Op::Store { mem_in, addr, v }) =
            function.values.get(memory as usize).map(|value| &value.op)
        else {
            stopped_early = false;
            break;
        };
        if let Some(offset) = entry_stack_offset(function, *addr, frame.sp) {
            let relative = offset.wrapping_sub(sp_at_call).wrapping_sub(base);
            let bits = function.value(*v).bits;
            let aligned = relative % slot_bytes == 0;
            if check_overlap {
                // Record candidates even behind an alias barrier, for the
                // omission marker only. Never take their values.
                if evidence
                    && aligned
                    && (0..max_offset).contains(&relative)
                    && bits <= 64
                    && frame.is_outgoing(offset, slot_bytes)
                {
                    candidates |= 1 << (relative / slot_bytes);
                }
                let end = relative.saturating_add(i64::from(bits.div_ceil(8)));
                let first = relative.max(0) / slot_bytes;
                let limit = end.clamp(0, slot_bytes * slots.len() as i64);
                for index in first..(limit + slot_bytes - 1) / slot_bytes {
                    let start = index * slot_bytes;
                    let slot = index as usize;
                    if let Some(newer) = slots[slot] {
                        // A single aligned narrow argument is common. An
                        // older write may not contribute any other bytes.
                        let covered = i64::from(function.value(newer).bits.div_ceil(8));
                        if end.min(start + slot_bytes) > start + covered
                            && !stack.covered(slot, covered)
                        {
                            slots.truncate(slot);
                            break;
                        }
                    } else if relative > start && stack.covered(slot, relative - start) {
                        // A write wholly above the last byte read does
                        // not disturb an earlier, sufficient low store.
                        continue;
                    } else if relative == start
                        && matches!(bits, 8 | 16 | 32 | 64)
                        && frame.is_outgoing(offset, slot_bytes)
                    {
                        if bits < 64 && stack.width(slot).0 > i64::from(bits / 8) {
                            slots.truncate(slot);
                            break;
                        }
                        if convention == CallConvention::M68kGcc {
                            // Big-endian memory: the store writes the swap
                            // of the argument, and only a whole slot is an
                            // argument (a narrower store at the slot's
                            // first byte writes its high bytes).
                            let Some(inner) = (bits == 32)
                                .then(|| super::emit::whole_byte_swap(function, *v))
                                .flatten()
                            else {
                                slots.truncate(slot);
                                break;
                            };
                            slots[slot] = Some(inner);
                        } else {
                            slots[slot] = Some(*v);
                        }
                    } else {
                        // The latest write is unaligned, too wide to show
                        // as one argument, or to a local.
                        slots.truncate(slot);
                        break;
                    }
                }
                if slots.is_empty() && !evidence {
                    return (slots, false);
                }
            } else if mips_o32 && (!aligned || bits != 32) {
                // A partial or crossing write can supersede an older word.
                if relative < max_offset && relative.saturating_add(i64::from(bits.div_ceil(8))) > 0
                {
                    break;
                }
            } else if relative >= 0 && aligned && bits <= 64 {
                let slot = (relative / slot_bytes) as usize;
                if tail {
                    states.push(memory);
                }
                if slot < slots.len()
                    && slots[slot].is_none()
                    && (frame.is_outgoing(offset, slot_bytes)
                        || tail && frame.is_handed_on(function, offset, slot_bytes, &states))
                {
                    slots[slot] = Some(*v);
                }
            }
        } else if evidence {
            // A later aligned write still supplies its low bytes. The
            // unknown destination bars all earlier candidates.
            slots.truncate(slots.iter().take_while(|v| v.is_some()).count());
        } else if mips_o32 || check_overlap {
            // An unproved address could change any earlier stack argument.
            break;
        }
        memory = *mem_in;
    }
    // An unknown destination or an exhausted walk may conceal a store
    // to bytes that a newer narrow write did not replace.
    if evidence {
        let shown = slots.iter().take_while(|v| v.is_some()).count();
        return (slots, candidates.trailing_ones() as usize > shown);
    }
    if check_overlap
        && stopped_early
        && let Some(index) = slots
            .iter()
            .position(|slot| slot.is_none_or(|v| function.value(v).bits != 64))
    {
        slots.truncate(index);
    }
    (slots, false)
}

/// The call-boundaries layer (`stack_arguments`): the stack arguments of
/// an x86-64 direct call that the recovery before it left out, taken where
/// the callee reads them (`CalleeSource::stack_argument_reads`) and the
/// caller stored them to its outgoing-argument area right before the call
/// (after any earlier call or join). Bit 76 keeps a contiguous prefix
/// and marks a missing suffix. Older profiles require every slot up to
/// the last one the callee reads. The register positions before the first
/// stack argument are shown with what the caller left in them, `Low` where
/// the callee does not read them. An existing stack argument list is
/// checked for a missing suffix only. Skip calls counted by a prototype,
/// a tail call (whose stack is the function's own incoming one), a register position the
/// caller left unknown, or a System V call that passes a floating-point
/// argument (its stack arguments may follow vector registers instead).
#[allow(clippy::too_many_arguments)]
fn callee_stack_arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    callees: &dyn CalleeSource,
    cover_stores: bool,
    tail: bool,
    calls_at: &BTreeSet<InsnIx>,
    args: &mut Vec<RecoveredArg>,
    source: &mut Source,
    stack: &mut StackEvidence<'_>,
) {
    let Some(convention) = site.convention else {
        return;
    };
    if tail
        || !super::stack_arguments::takes_stack_arguments(convention)
        || *source == Source::Prototype
    {
        return;
    }
    let Target::Direct { address } = site.target else {
        return;
    };
    let registers = argument_registers(convention);
    if args.len() > registers.len()
        || args
            .iter()
            .any(|arg| matches!(arg.place, ArgPlace::Stack { .. }))
    {
        if stack.lookup.is_some()
            && let Some(reads) = callees.stack_argument_reads_for(address, convention, cover_stores)
        {
            stack.incomplete |=
                stack.wanted(reads.slots) > args.len().saturating_sub(registers.len());
            for (index, arg) in args.iter_mut().skip(registers.len()).enumerate() {
                if reads.slots & (1 << index) == 0 {
                    arg.confidence = Confidence::Low;
                }
            }
        }
        return;
    }
    let (Some(frame), Some(base)) = (frame, outgoing_stack_base(convention)) else {
        return;
    };
    let slot_bytes = stack_argument_slot_bytes(convention);
    let (slots, cut) = outgoing_slots(
        function,
        site,
        frame,
        convention,
        base,
        MAX_STACK_ARGUMENTS,
        true,
        false,
        stack,
    );
    let stored = slots.iter().take_while(|slot| slot.is_some()).count();
    if stored == 0 && !cut {
        return;
    }
    let state: Vec<Option<(&Arg, Held)>> = registers
        .iter()
        .map(|root| {
            let var = register(function, root)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            let held = held(function, arg);
            (held != Held::Unknown).then_some((arg, held))
        })
        .collect();
    let floats = float_arguments(function, site, convention, &state);
    if convention == CallConvention::SysvAmd64
        && SYSV_VECTOR_ARGUMENTS.iter().any(|root| {
            register(function, root).is_some_and(|var| {
                site.args
                    .iter()
                    .find(|arg| arg.loc == ArgLoc::Register(var))
                    .is_some_and(|arg| held(function, arg) == Held::Set)
            })
        })
    {
        return;
    }
    // Every register position before the first stack argument must be
    // shown: one the caller left unknown, with no floating-point argument
    // in its place, leaves the call as it was. Checked before the callee
    // is asked, which may analyse its body.
    if (args.len()..registers.len())
        .any(|index| state[index].is_none() && floats.get(index).copied().flatten().is_none())
    {
        return;
    }
    let Some(reads) = callees.stack_argument_reads_for(address, convention, cover_stores) else {
        return;
    };
    let wanted = stack.wanted(reads.slots);
    if wanted == 0 {
        return;
    }
    if wanted > stored {
        if stack.lookup.is_none() {
            return;
        }
        stack.incomplete = true;
        if stored == 0 {
            return;
        }
    }
    let read = |mask: u32, index: usize| {
        if mask & (1 << index) != 0 {
            Confidence::Medium
        } else {
            Confidence::Low
        }
    };
    let mut shown = args.clone();
    for index in args.len()..registers.len() {
        if let Some((float, value, lane, _)) = floats.get(index).copied().flatten() {
            let ArgLoc::Register(var) = float.loc;
            shown.push(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                value,
                confidence: Confidence::Low,
                float: Some(lane),
            });
            continue;
        }
        let Some((arg, _)) = state[index] else {
            return;
        };
        let ArgLoc::Register(var) = arg.loc;
        shown.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: read(reads.registers, index),
        });
    }
    for (index, slot) in slots.iter().take(wanted.min(stored)).enumerate() {
        let Some(value) = slot else {
            return;
        };
        shown.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Stack {
                offset: (base + slot_bytes * index as i64) as u32,
            },
            float: None,
            value: *value,
            confidence: if stack.uncertain(index, function.value(*value).bits) {
                Confidence::Low
            } else {
                read(reads.slots, index)
            },
        });
    }
    *args = shown;
    *source = Source::Summary;
}

/// The integer arguments of a System V AMD64 call of the function at
/// `address`: those the call shows, `args`, and behind them the registers the
/// callee reads, with what the caller left in them. `None` where that is not
/// known for one. `unplaced` receives the stack slots the callee reads.
fn callee_integer_arguments(
    function: &Function,
    site: &CallSite,
    address: u64,
    callees: &dyn CalleeSource,
    cover_stores: bool,
    args: &[RecoveredArg],
    unplaced: &mut u32,
) -> Option<Vec<RecoveredArg>> {
    let mut integer_args = args.to_vec();
    // The integer registers the callee reads, through a PLT stub of
    // the image's own export as the XMM reads are.
    let reads = callees.stack_argument_reads_for(address, CallConvention::SysvAmd64, cover_stores);
    let integer_mask = reads
        .map(|reads| reads.registers)
        .or_else(|| callees.argument_reads(address, CallConvention::SysvAmd64))
        .unwrap_or(0);
    let integers = (32 - integer_mask.leading_zeros()) as usize;
    // Knowing the callee reads a slot rules out alignment padding
    // even when the argument's position is unknown.
    if let Some(reads) = reads {
        *unplaced = reads.slots;
    }
    // The integer registers the callee reads past those the list
    // shows, with what the caller left in them (as
    // `read_arguments` takes them); one left unknown leaves the call
    // as it was.
    let registers = argument_registers(CallConvention::SysvAmd64);
    // An integer argument past those a closed callee body reads
    // (`closed_argument_reads`: every instruction of it modeled and
    // traversed) is one it does not take. Other reads are a lower
    // bound and take nothing away.
    if let Some(closed) = callees.closed_argument_reads(address, CallConvention::SysvAmd64) {
        let read = (32 - closed.leading_zeros()) as usize;
        for arg in integer_args.iter_mut().skip(read) {
            arg.confidence = arg.confidence.min(Confidence::Low);
        }
    }
    for index in integer_args.len()..integers.min(registers.len()) {
        let Some(arg) = register(function, registers[index]).and_then(|var| {
            site.args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))
        }) else {
            return None;
        };
        if held(function, arg) == Held::Unknown {
            return None;
        }
        let ArgLoc::Register(var) = arg.loc;
        integer_args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: arg.value,
            confidence: if integer_mask & (1 << index) != 0 {
                Confidence::Medium
            } else {
                Confidence::Low
            },
        });
    }
    Some(integer_args)
}

/// The floats-and-saves layer (`float_calls`): the XMM arguments of a
/// System V AMD64 call, which the recovery before it never placed (the
/// convention numbers its XMM argument registers by value class, not by
/// argument position). They are taken on the callee's evidence, after the
/// integer arguments, in register order (the order the callee's own header
/// lists them in):
///
/// - a declared prototype whose parameters are integers and IEEE floats of
///   4 or 8 bytes, not variadic: its integer parameters keep their
///   registers, and its floating-point ones take XMM0 on in order;
/// - from the 0.2.5 outputs on, for a direct call of a function that is
///   seen to take a floating-point value, the registers it reads
///   (`x64::callee_arguments`), whatever they hold;
/// - otherwise, for a direct call one of whose XMM registers the caller
///   wrote, the XMM registers the callee's own body
///   reads (`CalleeSource::float_argument_reads`), up to the last one it
///   reads, after the integer registers it reads
///   (`CalleeSource::stack_argument_reads`), which the call shows with what
///   the caller left in them where its list stops short of them.
///
/// Each register must hold, at the call, a value the builder lists there
/// (`xmm_results::Sites`: one the text does not show otherwise), known on
/// every path. A register the callee reads, which the caller wrote for the
/// call or hands on as it received it, is `Medium` (`High` under a
/// prototype); one the callee does not read and one an instruction read
/// after writing it (a temporary, or the argument) are `Low`, printed
/// `/*?*/`. An integer argument past those a closed callee body reads
/// (`CalleeSource::closed_argument_reads`) is `Low` as well. A tail jump is taken the same way: the registers it hands on
/// are the callee's arguments. Nothing changes under another convention,
/// or for a call the evidence does not cover.
#[allow(clippy::too_many_arguments)]
fn sysv_float_arguments(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
    cover_stores: bool,
    prototype: Option<Prototype>,
    args: &mut Vec<RecoveredArg>,
    source: &mut Source,
    unplaced_sysv_slots: &mut u32,
) {
    // Most calls list no XMM register at all.
    let vector = |arg: &Arg| {
        let ArgLoc::Register(var) = arg.loc;
        matches!(function.vars.get(usize::from(var)).map(|var| &var.variable),
            Some(Variable::Register { root }) if root.starts_with("xmm"))
    };
    if !site.args.iter().any(vector) {
        return;
    }
    // The XMM registers the builder lists at the call, by number.
    let listed: Vec<Option<&Arg>> = SYSV_VECTOR_ARGUMENTS
        .iter()
        .map(|root| {
            let var = register(function, root)?;
            site.args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))
                // Listed for a declaration that turned out not to apply.
                .filter(|arg| arg.declared != Declared::Only)
        })
        .collect();
    if listed.iter().all(Option::is_none) {
        return;
    }
    // The integer arguments the call keeps.
    let mut integer_args = args.clone();
    // (integer parameters, floating-point parameters, registers the callee
    // reads, whether a prototype says so)
    let evidence = match (*source, prototype) {
        (Source::Prototype, Some(prototype)) if !prototype.variadic => {
            let Some(row) = super::protos::by_row_id(super::protos::RowId(prototype.row)) else {
                return;
            };
            if row.is_unprototyped() || row.is_variadic() {
                return;
            }
            let mut integers = 0usize;
            let mut floats = 0usize;
            for kind in row.param_kinds(super::abi::DataModel::Lp64) {
                match kind {
                    super::abi::ParamKind::Integer { bytes } if bytes <= 8 => integers += 1,
                    super::abi::ParamKind::Float { bytes: 4 | 8 } => floats += 1,
                    _ => return,
                }
            }
            // Every integer parameter in its register: none passed on the
            // stack, where the floating-point ones would not follow them.
            if floats == 0
                || floats > SYSV_VECTOR_ARGUMENTS.len()
                || integers > args.len()
                || integers > argument_registers(CallConvention::SysvAmd64).len()
                || args
                    .iter()
                    .take(integers)
                    .any(|arg| !matches!(arg.place, ArgPlace::Register(_)) || arg.float.is_some())
            {
                return;
            }
            (integers, floats, (1u16 << floats) - 1, true)
        }
        (Source::Prototype, _) => return,
        _ => {
            let Target::Direct { address } = site.target else {
                return;
            };
            // Without a prototype, only a call the caller wrote an XMM
            // register for asks the callee: an entry value or an earlier
            // call's result alone is as often scratch the call hands on.
            if !listed
                .iter()
                .flatten()
                .any(|arg| float_held(function, arg) == Held::Set)
            {
                return;
            }
            let Some(mask) = callees.float_argument_reads(address, CallConvention::SysvAmd64)
            else {
                return;
            };
            if mask == 0 {
                return;
            }
            let floats = (8 - mask.leading_zeros()) as usize;
            if args
                .iter()
                .any(|arg| !matches!(arg.place, ArgPlace::Register(_)) || arg.float.is_some())
            {
                return;
            }
            let Some(found) = callee_integer_arguments(
                function,
                site,
                address,
                callees,
                cover_stores,
                args,
                unplaced_sysv_slots,
            ) else {
                return;
            };
            integer_args = found;
            (integer_args.len(), floats, u16::from(mask), false)
        }
    };
    let (integers, floats, read, declared) = evidence;
    let mut shown = Vec::with_capacity(floats);
    for (index, listed) in listed.iter().enumerate().take(floats) {
        let Some(arg) = listed else {
            return;
        };
        let held = float_held(function, arg);
        if held == Held::Unknown {
            return;
        }
        let (value, lane) = match float_lane(function, arg.value) {
            Some(found) => found,
            // An entry value handed on: its width is not known here.
            None if held == Held::Entry => (arg.value, FloatLane::Register),
            None => return,
        };
        // An entry value the callee reads is the caller's own parameter
        // handed on.
        let certain = !arg.spare && read & (1 << index) != 0;
        let ArgLoc::Register(var) = arg.loc;
        shown.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            value,
            confidence: match () {
                _ if !certain => Confidence::Low,
                _ if declared => Confidence::High,
                _ => Confidence::Medium,
            },
            float: Some(lane),
        });
    }
    integer_args.truncate(integers);
    integer_args.extend(shown);
    *args = integer_args;
    // The callee's own body counts the list.
    if !declared {
        *source = Source::Summary;
    }
}

/// The System V AMD64 vector argument registers.
fn ppc64_float_arguments(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
    prototype: Option<Prototype>,
    args: &mut Vec<RecoveredArg>,
) {
    let Some(convention) = site.convention else {
        return;
    };
    if !matches!(
        convention,
        CallConvention::Ppc64ElfV1 | CallConvention::Ppc64ElfV2 | CallConvention::CellPpuIlp32
    ) {
        return;
    }
    let known_mask = match site.target {
        Target::Direct { address } => callees.float_argument_reads(address, convention),
        _ => None,
    };
    let listed: Vec<Option<&Arg>> = super::ssa_build::PPC64_FLOAT_ARGUMENTS
        .iter()
        .map(|root| {
            let var = register(function, root)?;
            site.args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))
        })
        .collect();
    if let Some(mask) = known_mask {
        if mask == 0 && prototype.is_some_and(|p| !p.variadic) {
            return;
        }
        for (index, entry) in listed.iter().enumerate() {
            if mask & (1u8 << index) == 0 {
                continue;
            }
            let Some(arg) = entry else { continue };
            let ArgLoc::Register(var) = arg.loc;
            args.push(RecoveredArg {
                place: ArgPlace::Register(var),
                value: arg.value,
                confidence: if prototype.is_some() {
                    Confidence::High
                } else {
                    Confidence::Medium
                },
                float: Some(FloatLane::Double),
                unknown: false,
            });
        }
        return;
    }
    // Heuristic fallback when no callee float summary exists: emit any
    // contiguous `ppc_f1..ppc_f8` explicitly set by the caller before the call.
    let last_set = listed
        .iter()
        .rposition(|entry| entry.is_some_and(|arg| held(function, arg) == Held::Set));
    let Some(last) = last_set else { return };
    for entry in listed.iter().take(last + 1) {
        let Some(arg) = entry else { break };
        if held(function, arg) == Held::Unknown {
            break;
        }
        let ArgLoc::Register(var) = arg.loc;
        args.push(RecoveredArg {
            place: ArgPlace::Register(var),
            value: arg.value,
            confidence: Confidence::Medium,
            float: Some(FloatLane::Double),
            unknown: false,
        });
    }
}

pub(crate) const SYSV_VECTOR_ARGUMENTS: [&str; 8] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
];

fn describe(
    function: &Function,
    site: &CallSite,
    instruction: InsnIx,
    callees: &dyn CalleeSource,
    frame: Option<&Frame>,
    tail: bool,
    further: usize,
    calls_at: &BTreeSet<InsnIx>,
    objc_arc: Option<ObjcArcRegister>,
    explicit_call_arguments: bool,
    arc_contracts: bool,
    guard_dispatch: bool,
    declared_format: Option<&str>,
    valid_c: bool,
    call_boundaries: bool,
    floats_and_saves: bool,
    cover_stores: bool,
    x64_call_evidence: bool,
    win64_declared_floats: bool,
    framework_imports: bool,
    riscv_slots: bool,
    read_since: Option<ReadSince<'_>>,
    arm_floats: Option<&arm::ArmFloats>,
    closed: &ClosedReads,
) -> RecoveredCall {
    let import = function
        .insns
        .get(instruction as usize)
        .and_then(|insn| insn.import);
    let target = import.and_then(|index| function.imports.get(index as usize));
    let mut slot = None;
    let mut via = None;
    let mut inferred = None;
    let delay = match site.target {
        Target::Direct { address } if callees.name(address).is_none() => delay_row(function, site)
            .or_else(|| {
                callees
                    .delay_thunk(function.entry)
                    .filter(|&(merge, _)| tail && merge == address)
                    .map(|(_, row)| row)
            })
            .and_then(|row| Some((row, callees.delay_target(address, row)?))),
        _ => None,
    };
    let variable = match (site.target, target) {
        (Target::Indirect { value }, None) => {
            variable_slot(function, value).and_then(|address| callees.data_slot_name(address))
        }
        _ => None,
    };
    // The use-types layer (`declared_format` is its mark here): what the
    // callee is when it is a recognised Microsoft x64 run-time routine.
    let helper = match site.target {
        Target::Direct { address }
            if declared_format == Some("pe")
                && site.convention == Some(CallConvention::MicrosoftX64) =>
        {
            callees.msvc_x64_helper(address)
        }
        _ => None,
    };
    // A call of the stack probe. The pipeline built it with the probe's
    // contract (`super::pe_stack_probe`): every register is kept.
    let stack_probe = helper == Some(MsvcX64Helper::StackProbe) && !tail;
    // A call through a register that holds a constant, where addresses are
    // 32 bits wide (Game Boy Advance): bit 0 is the instruction set.
    let aim = match (site.target, target) {
        (Target::Indirect { value }, None)
            if callees
                .constant_literals()
                .is_some_and(|source| source.narrow_addresses()) =>
        {
            match function.value(value).op {
                Op::Const(constant) => Target::Direct {
                    address: constant.get() as u64 & 0xffff_fffe,
                },
                _ => site.target,
            }
        }
        _ => site.target,
    };
    let (kind, name, address, callee) = match (aim, target) {
        // An import slot is observed only on an instruction that transfers
        // through it, so it names an indirect target and nothing else.
        (Target::Indirect { .. }, Some(transfer)) => {
            let target = &transfer.target;
            let shown = import_display_name(target);
            // Bit 98: the import's symbol under the name the tables print
            // for it. No other source answers.
            let shown = match &target.name {
                Some(symbol) if shown.starts_with("_Z") => callees
                    .imported_name(target.slot_address, &symbol.text)
                    .unwrap_or(shown),
                _ => shown,
            };
            (
                CalleeKind::Import,
                Some(shown),
                None,
                Some(Callee::Import {
                    library: &target.library.text,
                    name: target.name.as_ref().map(|name| name.text.as_str()),
                    ordinal: target.ordinal,
                }),
            )
        }
        (Target::Direct { address }, _) => match callees.name(address) {
            Some(name) => {
                // A delay-load thunk is named by the import it reaches; the
                // call itself goes to the thunk, which `via` keeps.
                if callees.delay_thunk(address).is_some() {
                    via = Some(format!("sub_{address:x}"));
                }
                (
                    CalleeKind::Symbol,
                    Some(super::callees::c_identifier(&name)),
                    Some(address),
                    Some(Callee::Address(address)),
                )
            }
            // MSVC's frame cookie check: the callee is handed the cookie
            // the function loaded, scrambled with its stack pointer, under
            // the Microsoft convention. The name is the routine's MSVC name,
            // taken from the shape of the call and not from a table, so
            // the callee stays an address and its name is derived.
            None if site.convention == Some(CallConvention::MicrosoftX64)
                && is_stack_check(function, site) =>
            {
                (
                    CalleeKind::Address,
                    Some(SECURITY_CHECK_COOKIE.to_owned()),
                    Some(address),
                    Some(Callee::Address(address)),
                )
            }
            // A jump or call to a delay-load tail merge with an import's
            // address table row in rax reaches that import (the merge
            // resolves the row and jumps to it with the arguments as
            // given): shown under the import's name, `via` the merge.
            None if delay.is_some() => {
                let Some((row, name)) = delay.clone() else {
                    unreachable!("checked by the guard")
                };
                slot = Some(row);
                via = Some(format!("sub_{address:x}"));
                (
                    CalleeKind::Symbol,
                    Some(super::callees::c_identifier(&name)),
                    None,
                    Some(Callee::Slot(row)),
                )
            }
            None => match callees.inferred_name(address) {
                Some(name) => {
                    inferred = callees
                        .name_evidence(address)
                        .or_else(|| Some("inferred".to_owned()));
                    (
                        CalleeKind::Address,
                        Some(super::callees::c_identifier(&name)),
                        Some(address),
                        Some(Callee::Address(address)),
                    )
                }
                // The use-types layer: a routine of the Microsoft x64 C
                // runtime recognised from its code. The callee stays an
                // address and the name is labelled as inferred.
                None if helper.is_some() => {
                    let helper = helper.expect("checked by the guard");
                    inferred = Some(helper.evidence().to_owned());
                    (
                        CalleeKind::Address,
                        Some(helper.name().to_owned()),
                        Some(address),
                        Some(Callee::Address(address)),
                    )
                }
                // Bit 98: a PLT stub under the name its own text
                // carries. No other source answers.
                None => (
                    CalleeKind::Address,
                    Some(
                        callees
                            .stub_name(address)
                            .unwrap_or_else(|| format!("sub_{address:x}")),
                    ),
                    Some(address),
                    Some(Callee::Address(address)),
                ),
            },
        },
        // A call through the pointer an imported variable holds (an ELF
        // data import: the slot holds the variable's address, the variable
        // a function pointer): `handler()` for `(**slot)()`, the C spelling
        // of a call through a function-pointer variable.
        (Target::Indirect { .. }, None) if variable.is_some() => (
            CalleeKind::Symbol,
            variable.as_deref().map(super::callees::c_identifier),
            None,
            None,
        ),
        (Target::Indirect { value }, None) => {
            // Big-endian MIPS code reads the slot through a byte swap of
            // the little-endian IR load.
            let value = site
                .convention
                .and_then(crate::mips64_ir::convention_variant)
                .is_some_and(|variant| variant.big_endian)
                .then(|| super::emit::whole_byte_swap(function, value))
                .flatten()
                .or_else(|| {
                    (riscv_slots && site.convention == Some(CallConvention::RiscvLp64))
                        .then(|| without_jump_mask(function, value))
                        .flatten()
                })
                .unwrap_or(value);
            match loaded_slot(function, value)
                .and_then(|address| Some((address, callees.slot_name(address)?)))
            {
                // The target is read from a fixed slot that a table binds
                // to an import: the call goes to that import as long as
                // nothing rewrote the slot, which is what the loader
                // tables promise for import slots.
                Some((address, name)) => {
                    slot = Some(address);
                    (
                        CalleeKind::Symbol,
                        Some(super::callees::c_identifier(&name)),
                        None,
                        Some(Callee::Slot(address)),
                    )
                }
                None => (CalleeKind::Indirect, None, None, None),
            }
        }
    };
    // A call through the Control Flow Guard dispatcher goes to the target
    // the caller put in the return register. When that is a constant or a
    // load from a named import slot, the call is shown under the target's
    // name; `via` keeps the dispatcher's. From semantic row 81
    // (`guard_dispatch`) a dispatch the load configuration does not name is
    // also recognised, by the routine it reaches (`jmp rax`; see
    // `CalleeSource::guard_dispatch_start`), and a dispatch whose target
    // has no name is shown as a call through the target (`cfg_dispatch`).
    let unnamed_dispatch = guard_dispatch
        && name.as_deref() != Some(GUARD_DISPATCH)
        && match site.target {
            Target::Direct { address } => callees.guard_dispatch_start(address),
            Target::Indirect { value } => {
                loaded_slot(function, value).is_some_and(|slot| callees.guard_dispatch_slot(slot))
            }
        };
    let dispatch = unnamed_dispatch || name.as_deref() == Some(GUARD_DISPATCH);
    let (kind, name, address, callee) = match dispatch {
        true => match guard_target(function, site, callees) {
            Some(resolved) => {
                via = name.clone();
                slot = resolved.slot;
                if resolved.kind == CalleeKind::Address
                    && let Some(target) = resolved.address
                {
                    inferred = callees
                        .name_evidence(target)
                        .or_else(|| Some("inferred".to_owned()));
                }
                (
                    resolved.kind,
                    Some(resolved.name),
                    resolved.address,
                    resolved.callee,
                )
            }
            None => (kind, name, address, callee),
        },
        false => (kind, name, address, callee),
    };
    // The target register of a dispatch nothing names, as the dispatcher
    // finds it: the call goes there with the arguments in place.
    let dispatched = (guard_dispatch && dispatch && via.is_none())
        .then(|| {
            let var = carried_register(function, site.convention?)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            Some(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                value: arg.value,
                confidence: Confidence::Medium,
                float: None,
            })
        })
        .flatten();
    // A call through the dispatch slot itself (`call [slot]`) has no name:
    // the note names the slot's routine by its role.
    let name = match (&dispatched, name) {
        (Some(_), None) => Some(GUARD_DISPATCH.to_owned()),
        (_, name) => name,
    };
    let prototype = callee
        .and_then(|callee| callees.prototype(&callee))
        .filter(|prototype| arc_contracts || prototype.row < u32::MAX - 2)
        // The image's own entry signature types the entry only.
        .filter(|prototype| !super::library_types::is_entry_row(prototype.row));
    let declared_floats = site.convention.filter(|convention| match convention {
        CallConvention::MicrosoftX64 => win64_declared_floats,
        // Under the 0.2.5 outputs, like the registers read since.
        CallConvention::SysvAmd64 => read_since.is_some(),
        _ => false,
    });
    let win64_declared = declared_floats == Some(CallConvention::MicrosoftX64) && callee.is_some();
    // A declaration with a floating-point parameter has no count above.
    let mut fixed = match (prototype, callee, declared_floats) {
        (None, Some(callee), Some(_)) => callees.fixed_prototype(&callee, declared_floats),
        _ => None,
    };
    let prototype = fixed.or(prototype);
    // The use-types layer: a documented declaration of a system library
    // function the database has no row for, when the call is bound to it.
    let declared = match (declared_format, prototype, name.as_deref(), callee) {
        (Some(format), None, Some(name), Some(callee)) => {
            declared_row(format, name, callee, callees, framework_imports)
        }
        _ => None,
    };
    let prototype = prototype.or_else(|| {
        declared.map(|row| Prototype {
            parameters: row.params.len() as u8,
            variadic: row.variadic,
            row: DECLARED_ROW,
        })
    });
    // The functions of the C++ runtime, where no other declaration has the call.
    let prototype = prototype.or_else(|| {
        let name = name.as_deref().filter(|_| callee.is_some())?;
        let known = read_since.is_some() && inferred.is_none();
        let parameters = known.then(|| super::callees::cxx_runtime_parameters(name))??;
        Some(Prototype {
            parameters,
            variadic: false,
            row: DECLARED_ROW,
        })
    });
    // The base AAPCS32 passes a number in core registers, a `double` in two.
    // The parameters are counted in words then, which nothing may take for
    // the places of the declared ones.
    let words = match (prototype, callee, site.convention) {
        (None, Some(callee), Some(CallConvention::Aapcs32)) if read_since.is_some() => {
            callees.fixed_prototype(&callee, Some(CallConvention::Aapcs32))
        }
        _ => None,
    };
    let counted = prototype.or(words);
    let contract_arg = site
        .darwin_stack_check(function)
        .map(|_| "x9")
        .or_else(|| objc_arc.and_then(ObjcArcRegister::register));
    let mut unplaced_sysv_slots = 0;
    // What the text says about the floating-point arguments of a System V
    // call of a function of the image, and whether one is missing.
    let mut sysv_outcome = arm::Outcome::Unasked;
    let mut sysv_missing = false;
    let lookup = || stack_widths(site, prototype, declared, callees);
    let end = || match (site.target, site.convention, prototype) {
        (Target::Direct { address }, Some(convention), None) => {
            callees.stack_arguments_end(address, convention)
        }
        _ => None,
    };
    let read_since = read_since
        .zip(function.insns.get(instruction as usize))
        .map(|(since, insn)| SinceHere {
            since,
            address: insn.address,
        });
    let mut stack = StackEvidence {
        read_since,
        closed: Some(closed),
        ..StackEvidence::default()
    };
    if x64_call_evidence
        && call_boundaries
        && site
            .convention
            .is_some_and(super::stack_arguments::takes_stack_arguments)
    {
        stack.lookup = Some(&lookup);
        stack.end = Some(&end);
    }
    let (mut args, mut arity) = if contract_arg.is_some() || objc_arc.is_some() {
        let argument = contract_arg
            .and_then(|root| register(function, root))
            .and_then(|var| {
                let arg = site
                    .args
                    .iter()
                    .find(|arg| arg.loc == ArgLoc::Register(var))?;
                Some(RecoveredArg {
                    unknown: false,
                    place: ArgPlace::Register(var),
                    float: None,
                    value: arg.value,
                    confidence: Confidence::High,
                })
            });
        (argument.into_iter().collect(), Source::Summary)
    } else {
        let declared_arguments = |fixed, stack: &mut StackEvidence<'_>| {
            x64::arguments(
                function,
                site,
                frame,
                fixed,
                calls_at,
                call_boundaries,
                stack,
            )
        };
        let mut found = fixed
            .and_then(|fixed| declared_arguments(fixed, &mut stack))
            .map(|args| (args, Source::Prototype));
        if found.is_none() {
            let inferred = arguments(
                function,
                site,
                frame,
                counted,
                callees,
                tail,
                further,
                calls_at,
                valid_c,
                call_boundaries,
                &mut stack,
            );
            // An XMM register shown for a declared integer parameter.
            fixed = (win64_declared
                && inferred.1 == Source::Prototype
                && inferred.0.iter().any(|arg| arg.float.is_some()))
            .then(|| callees.fixed_prototype(&callee?, None))
            .flatten();
            found = Some(match fixed {
                Some(fixed) => declared_arguments(fixed, &mut stack)
                    .map_or(inferred, |args| (args, Source::Prototype)),
                None => inferred,
            });
        }
        let (mut args, mut arity) = found.expect("set above");
        if prototype.is_none() && arity != Source::Prototype {
            go_on_by_reads(function, site, callees, calls_at, &mut args, &mut stack);
        }
        if call_boundaries && !(prototype.is_some() && stack.incomplete) {
            callee_stack_arguments(
                function,
                site,
                frame,
                callees,
                cover_stores,
                tail,
                calls_at,
                &mut args,
                &mut arity,
                &mut stack,
            );
        }
        arm::stack_arguments(
            function, site, frame, callees, tail, calls_at, &mut args, &mut arity, &mut stack,
        );
        // A fixed declaration has placed them.
        let sysv = site.convention == Some(CallConvention::SysvAmd64);
        let called = arm_floats
            .filter(|_| sysv && arity != Source::Prototype)
            .zip(function.insns.get(instruction as usize))
            .and_then(|(plan, insn)| {
                let state = plan.states.get(&insn.address)?;
                Some((state, *plan.called.get(&insn.address)?))
            });
        if let (Target::Direct { address }, Some((state, reads))) = (site.target, called) {
            // From the 0.2.5 outputs on the code of the callee says which
            // registers it takes, whatever they hold.
            let registers = args
                .iter()
                .all(|arg| matches!(arg.place, ArgPlace::Register(_)));
            if reads.read != 0 && registers {
                match callee_integer_arguments(
                    function,
                    site,
                    address,
                    callees,
                    cover_stores,
                    &args,
                    &mut unplaced_sysv_slots,
                ) {
                    Some(found) => args = found,
                    None => sysv_missing = true,
                }
            }
            let (outcome, missing) =
                x64::callee_arguments(function, site, state, reads, callees, &mut args);
            sysv_missing |= missing;
            sysv_outcome = match sysv_missing {
                true => arm::Outcome::Open,
                false => outcome,
            };
            if reads.read != 0 {
                arity = Source::Summary;
            }
        } else if floats_and_saves && fixed.is_none() && sysv {
            sysv_float_arguments(
                function,
                site,
                callees,
                cover_stores,
                prototype,
                &mut args,
                &mut arity,
                &mut unplaced_sysv_slots,
            );
            ppc64_float_arguments(function, site, callees, prototype, &mut args);
        }
        (args, arity)
    };
    // The valid-C layer: a call no prototype counts, for which the caller
    // set no argument register and found each one clobbered by an earlier
    // call, passes no register argument: a C compiler computes an argument
    // into its register before the call, and a register an earlier call
    // clobbered holds nothing of the caller's. Nor does one the stack
    // protector used up (`guard_registers`), and behind the first register
    // without an argument there is none in another.
    let no_register_arguments = valid_c
        && arity == Source::Heuristic
        && args.is_empty()
        && prototype.is_none()
        && contract_arg.is_none()
        && objc_arc.is_none()
        && site.convention.is_some_and(|convention| {
            stack
                .read_since
                .is_some_and(|since| since.spent(convention) & 1 != 0)
                || clobbered_arguments(function, site, convention, calls_at)
        });
    // Whether the count is an inference from the caller's writes or the
    // callee's reads, which the valid-C layer marks.
    // (A 32-bit x86 call's count from its callee's stack cleanup is that
    // callee's own evidence, as before the layer.)
    let mut inferred_arity = valid_c
        && contract_arg.is_none()
        && objc_arc.is_none()
        && !matches!(site.convention, Some(CallConvention::I386(_)))
        && (arity == Source::Summary
            || (arity == Source::Heuristic && !args.is_empty())
            || no_register_arguments);
    // Keep the candidate ABI inputs for use analysis and the recovered
    // caller signature. The selector stub does not establish the argument
    // list of the dynamically dispatched method.
    let hide_arguments = explicit_call_arguments
        && contract_arg.is_none()
        && objc_arc.is_none()
        && site.convention == Some(CallConvention::Aapcs64)
        && kind == CalleeKind::Symbol
        && prototype.is_none_or(|prototype| prototype.variadic)
        && name.as_deref().is_some_and(|name| {
            name.starts_with("objc_msgSend_")
                && !matches!(
                    name,
                    "objc_msgSend_fpret" | "objc_msgSend_fp2ret" | "objc_msgSend_stret"
                )
        });
    if hide_arguments {
        arity = Source::Heuristic;
        for argument in &mut args {
            argument.confidence = argument.confidence.min(Confidence::Medium);
        }
    }
    // The use-types layer: a variadic function whose documentation gives
    // its variable part one argument at most takes no more, whatever else
    // the caller left in the argument registers.
    if declared_format.is_some()
        && arity == Source::Heuristic
        && let Some(prototype) = prototype.filter(|prototype| prototype.variadic)
        && let Some(optional) = name.as_deref().and_then(variadic_cap)
    {
        args.truncate(usize::from(prototype.parameters) + optional);
    }
    let mut missing_arguments = false;
    // The valid-C layer: a printf- or scanf-style function whose format
    // string the call passes as a constant takes the arguments its
    // conversions consume, whatever else the caller left in the argument
    // registers.
    if valid_c
        && arity == Source::Heuristic
        && let Some(prototype) = prototype.filter(|prototype| prototype.variadic)
        && let Some(convention) = site.convention
        && let Some(count) = format_argument_count(
            name.as_deref(),
            prototype,
            &args,
            function,
            callees,
            convention,
            arm_floats.is_some_and(arm::ArmFloats::variadic_by_position),
            stack.read_since.is_some(),
        )
    {
        // From the 0.2.5 outputs on, the registers the function only hands
        // on are arguments as well where the format takes that many. Apple's
        // variable arguments are on the stack: `arm` places them, and says
        // so where it cannot.
        if stack.read_since.is_some()
            && args.len() < count
            && !arm_floats.is_some_and(arm::ArmFloats::variadic_on_stack)
        {
            let by_position = convention == CallConvention::MicrosoftX64
                || arm_floats.is_some_and(arm::ArmFloats::variadic_by_position);
            if !by_position
                || formatted(function, name.as_deref(), prototype, &args, callees)
                    .is_some_and(|kinds| !kinds.contains(&true))
            {
                hand_on(function, site, convention, count, calls_at, &mut args);
            }
            missing_arguments = args.len() < count;
        }
        if args.len() >= count {
            args.truncate(count);
            arity = Source::Prototype;
            inferred_arity = false;
            // The format asks for each of them, handed on or not.
            if std::mem::take(&mut stack.marked) {
                for argument in &mut args {
                    argument.confidence = argument.confidence.max(Confidence::Medium);
                }
            }
        }
    }
    if stack.read_since.is_some()
        && site.convention == Some(CallConvention::SysvAmd64)
        && let Some(prototype) = prototype.filter(|prototype| prototype.variadic)
    {
        x64::variadic_floats(
            function,
            site,
            name.as_deref(),
            prototype,
            callees,
            &mut args,
            &mut missing_arguments,
        );
    }
    // Up to here only a format says that one is missing.
    let format_unmet = missing_arguments;
    missing_arguments |= sysv_missing;
    stack.marked |= sysv_outcome != arm::Outcome::Unasked
        && args
            .iter()
            .any(|arg| arg.float.is_some() && arg.confidence == Confidence::Low);
    let mut arm_outcome = sysv_outcome;
    if let Some(plan) = arm_floats.filter(|plan| plan.abi != super::abi::AbiId::SysvAmd64)
        && contract_arg.is_none()
        && objc_arc.is_none()
        && !hide_arguments
        && let Some(insn) = function.insns.get(instruction as usize)
    {
        let shown = args.len();
        // A list that would say that the arguments are unknown, and one that says
        // that a hard-float callee takes none (`true`), which was asked without
        // the registers it only hands on.
        let unlisted = match arity {
            Source::Heuristic if !inferred_arity => Some(false),
            Source::Summary if site.convention == Some(CallConvention::Aapcs32Vfp) => Some(true),
            _ => None,
        }
        .filter(|_| args.is_empty() && !is_go_register_convention(plan.convention()));
        arm_outcome = arm::arguments(
            function,
            site,
            insn.address,
            plan,
            callee.as_ref(),
            name.as_deref(),
            prototype,
            callees,
            frame,
            tail,
            calls_at,
            call_boundaries,
            &mut args,
            &mut arity,
            &mut missing_arguments,
        );
        // No declaration gives the numbers that are listed now.
        if let Some(none) = unlisted
            && !args.is_empty()
            && arity == Source::Summary
        {
            let integers = arm::integers(function, site, callees, calls_at, &stack);
            let (integers, whole) = integers.unwrap_or((Vec::new(), none));
            if !whole {
                missing_arguments = true;
                arm_outcome = arm::Outcome::Open;
                if integers.is_empty() {
                    arity = Source::Heuristic;
                }
            }
            args.splice(0..0, integers);
        }
        if matches!(arm_outcome, arm::Outcome::Placed | arm::Outcome::Unasked)
            && arity != Source::Prototype
            && stack.read_since.is_some()
            && arm::hands_on_a_number(site, insn.address, plan, &args, callees)
        {
            missing_arguments = true;
            arm_outcome = arm::Outcome::Open;
        }
        // A marked one makes no parameter of this function, as a marked
        // integer argument makes none.
        stack.marked |= args
            .iter()
            .any(|arg| arg.float.is_some() && arg.confidence == Confidence::Low);
        // The callee's body and the caller's writes give the list.
        inferred_arity = match arity {
            Source::Prototype => false,
            _ => inferred_arity || valid_c && args.len() > shown,
        };
    }
    if arity != Source::Prototype && prototype.is_none() {
        stack.marked |= arm::mark_unused(function, site, callees, &stack, &mut args);
    }
    let show_objc_receiver = hide_arguments
        && register(function, "x0").is_some_and(|receiver| {
            args.first()
                .is_some_and(|argument| argument.place == ArgPlace::Register(receiver))
        });
    let words_unmet = words.is_some_and(|words| args.len() < usize::from(words.parameters));
    let pair_unmet = stack.pair_open && arity != Source::Prototype;
    let incomplete_arguments = explicit_call_arguments
        && (stack.incomplete
            || pair_unmet
            || missing_arguments
            || (!tail && unplaced_sysv_slots != 0)
            || i386::incomplete(function, site.convention, &args, stack.covered_stack_words)
            || match arity {
                Source::Prototype => counted.is_some_and(|prototype| {
                    if prototype.row == STRIPPED_SUMMARY_ROW {
                        return false;
                    }
                    let expected = match site.target {
                        Target::Direct { address } if !prototype.variadic => {
                            if let Some(mask) =
                                callees.parameter_gpr_mask(&Callee::Address(address))
                                && usize::from(prototype.parameters) <= 8
                            {
                                let fcount = site
                                    .convention
                                    .and_then(|c| callees.float_argument_reads(address, c))
                                    .map_or(0, |m| m.count_ones() as usize);
                                (mask.count_ones() as usize) + fcount
                            } else {
                                usize::from(prototype.parameters)
                            }
                        }
                        _ => usize::from(prototype.parameters),
                    };
                    args.len() < expected
                }),
                Source::Summary if contract_arg.is_some() || objc_arc.is_some() => args.is_empty(),
                _ => false,
            });
    let selector = objc_send_selector(name.as_deref(), &args, function, callees);
    let arg_classes = objc_class_arguments(name.as_deref(), &args, function, callees);
    let mut carried =
        dispatched.or_else(|| go_contract_input(function, site, name.as_deref(), callees));
    // The probe's one input is the size in the return register; the
    // convention's argument registers are not arguments of it.
    if stack_probe {
        args.clear();
        arity = Source::Summary;
        inferred_arity = false;
        carried = carried_register(function, CallConvention::MicrosoftX64).and_then(|var| {
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            Some(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                float: None,
                value: arg.value,
                confidence: Confidence::Medium,
            })
        });
    }
    // `_guard_check_icall` validates the target it is handed in rcx and
    // returns: from row 81 it is shown with that one argument.
    if guard_dispatch
        && name.as_deref() == Some("_guard_check_icall")
        && site.convention == Some(CallConvention::MicrosoftX64)
        && let Some(var) = register(function, "rcx")
        && let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
    {
        args = vec![RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            value: arg.value,
            confidence: Confidence::High,
            float: None,
        }];
        arity = Source::Summary;
        inferred_arity = false;
    }
    let (arg_strings, arg_symbols) = constant_arguments(&args, function, callees, &selector);
    // Under a declaration the text shows the register it names.
    let float_withheld = match fixed {
        Some(_) => 0,
        None => ambiguous_floats(function, site, &args),
    };
    RecoveredCall {
        float_withheld,
        marked: stack.marked,
        arm_floats: arm_outcome,
        narrowed: Vec::new(),
        unplaced_sysv_slots,
        instruction,
        kind,
        name,
        import: import.filter(|_| kind == CalleeKind::Import),
        target: address,
        slot,
        convention: site.convention,
        args,
        arity,
        inferred_arity,
        signature_evidence: prototype.and_then(|prototype| match (arc_contracts, prototype.row) {
            (true, row) if row == u32::MAX - 1 => Some(SignatureEvidence::ObjcArcRuntimeContract),
            (true, row) if row == u32::MAX - 2 => Some(SignatureEvidence::DarwinRuntimeDeclaration),
            (_, DECLARED_ROW) if declared.is_some() => {
                Some(SignatureEvidence::DocumentedDeclaration)
            }
            _ => None,
        }),
        incomplete_arguments,
        format_unmet,
        words_unmet,
        register_unmet: stack.unmet,
        pair_unmet,
        slot_unmet: stack.slot_open,
        hide_arguments,
        float_result: false,
        float_bits: None,
        show_objc_receiver,
        result: None,
        tail,
        assumption: site.assumption,
        carried,
        carried_as: CarriedAs::default(),
        inputs: Vec::new(),
        address_unknown: false,
        keeps_result: !tail && kept_through(function, site).is_some(),
        stack_probe,
        selector,
        arg_classes,
        via,
        inferred,
        arg_strings,
        arg_symbols,
        cfg_dispatch: dispatched.is_some(),
        covered_stack_words: stack.covered_stack_words,
    }
}

/// Give each call whose format string takes an argument the text does not
/// show an issue of its own, and each one with a part of a declared number
/// that is not shown, or with a register the callee uses, a value in R2 or R3
/// that may be an argument, or a word on the stack that the callee reads.
pub(super) fn report_formats(function: &mut Function, table: &CallTable) {
    let at = |unmet: fn(&RecoveredCall) -> bool| -> BTreeSet<u64> {
        let calls = table.calls.iter().filter(|call| unmet(call));
        calls
            .filter_map(|call| function.insns.get(call.instruction as usize))
            .map(|insn| insn.address)
            .collect()
    };
    let formats = at(|call| call.format_unmet);
    let numbers = at(|call| call.words_unmet);
    let registers = at(|call| call.register_unmet.is_some());
    let pairs = at(|call| call.pair_unmet);
    let slots = at(|call| call.slot_unmet);
    report(function, IssueKind::CallArgumentNotRendered, formats);
    report(function, IssueKind::FloatCallArgumentNotRendered, numbers);
    report(function, IssueKind::CalleeInputUnknown, registers);
    report(function, IssueKind::RegisterPairNotRendered, pairs);
    report(function, IssueKind::StackArgumentNotRendered, slots);
}

/// Add an issue of `kind` at each address that has none.
fn report(function: &mut Function, kind: IssueKind, addresses: impl IntoIterator<Item = u64>) {
    let mut added = false;
    for address in addresses {
        let issue = Issue {
            kind,
            address: Some(address),
        };
        if function.issues.contains(&issue) {
            continue;
        }
        if function.issues.len() < super::hir::MAX_ISSUES {
            function.issues.push(issue);
            added = true;
        } else {
            function.omitted_issues += 1;
        }
    }
    if added {
        function
            .issues
            .sort_by_key(|issue| (issue.kind, issue.address));
    }
}

/// How many arguments the variable part of a variadic C library function
/// takes at most, when its documentation bounds it: POSIX `open(path,
/// flags, ...)` and `openat(fd, path, flags, ...)` read one `mode_t` when
/// the flags create a file, `fcntl(fd, cmd, ...)` one argument whose type
/// the command gives, and `ioctl(fd, request, ...)` one (Linux ioctl(2):
/// "The third argument is an untyped pointer to memory").
fn variadic_cap(name: &str) -> Option<usize> {
    match name {
        "open" | "open64" | "openat" | "openat64" | "fcntl" | "fcntl64" | "ioctl" => Some(1),
        _ => None,
    }
}

/// The C library's formatted-output and formatted-input functions, whose
/// last fixed parameter is a format string the variable arguments follow
/// (C11 7.21.6, POSIX `dprintf`, `syslog`, BSD `err`/`warn`, glibc
/// `error`, `asprintf` and the `_chk` fortified entries).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatFamily {
    Printf,
    Scanf,
}

fn format_family(name: &str) -> Option<FormatFamily> {
    let base = name.strip_prefix("__").unwrap_or(name);
    let base = base.strip_suffix("_chk").unwrap_or(base);
    if base.ends_with("scanf") {
        return Some(FormatFamily::Scanf);
    }
    if base.ends_with("printf")
        || matches!(
            base,
            "syslog"
                | "err"
                | "errx"
                | "warn"
                | "warnx"
                | "error"
                | "error_at_line"
                | "setproctitle"
        )
    {
        return Some(FormatFamily::Printf);
    }
    None
}

/// How many arguments a call of a printf- or scanf-style function takes:
/// its fixed parameters, plus one for each argument its constant format
/// string consumes in the argument class `args` holds. The format is the
/// last fixed parameter. Under the System V AMD64 and AAPCS64 conventions a
/// floating-point argument goes in a vector register of its own class, so
/// the floating-point conversions of printf are not counted there; the
/// other conventions pass every argument in its position, and so do
/// variadic functions of Microsoft's AArch64 (`by_position`). `None` when the
/// format is not a constant string the image holds, or uses a form the
/// count does not follow (`%n$` positions). With `whole_words` (the 0.2.5
/// outputs) also when it takes an argument of more than one word
/// ([`takes_two_words`]).
#[allow(clippy::too_many_arguments)]
fn format_argument_count(
    name: Option<&str>,
    prototype: Prototype,
    args: &[RecoveredArg],
    function: &Function,
    callees: &dyn CalleeSource,
    convention: CallConvention,
    by_position: bool,
    whole_words: bool,
) -> Option<usize> {
    let family = format_family(name?)?;
    let fixed = usize::from(prototype.parameters);
    let format = args.get(fixed.checked_sub(1)?)?;
    let Op::Const(constant) = function.value(format.value).op else {
        return None;
    };
    let (text, wide) = callees.string_at(u64::try_from(constant.get()).ok()?)?;
    if wide {
        return None;
    }
    let separate_floats = !by_position
        && matches!(
            convention,
            CallConvention::SysvAmd64 | CallConvention::Aapcs64
        );
    let (integers, floats) = format_conversions(&text, family)?;
    if whole_words
        && family == FormatFamily::Printf
        && takes_two_words(&text, floats, stack_argument_slot_bytes(convention))
    {
        return None;
    }
    Some(fixed + integers + if separate_floats { 0 } else { floats })
}

/// Add to `args`, a call's first arguments, those behind them that the
/// function hands on in their registers as it received or left them, up to
/// `count`. The first one whose value is not known ends the list.
fn hand_on(
    function: &Function,
    site: &CallSite,
    convention: CallConvention,
    count: usize,
    calls_at: &BTreeSet<InsnIx>,
    args: &mut Vec<RecoveredArg>,
) {
    let registers = argument_registers(convention);
    if args
        .iter()
        .any(|arg| !matches!(arg.place, ArgPlace::Register(_)))
    {
        return;
    }
    while args.len() < count {
        let found = registers.get(args.len()).and_then(|root| {
            let var = register(function, root)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            (held(function, arg) != Held::Unknown).then_some((var, arg))
        });
        let Some((var, arg)) = found else {
            return;
        };
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            float: None,
            value: narrow_argument(function, arg.value, calls_at),
            confidence: Confidence::Medium,
        });
    }
}

/// What one argument a format string consumes is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatArgument {
    /// An integer or a pointer.
    Integer,
    Double,
    LongDouble,
}

/// The variable arguments of a printf-style call, by its constant format
/// string; `None` when it is not known.
fn format_arguments(
    function: &Function,
    name: Option<&str>,
    prototype: Prototype,
    args: &[RecoveredArg],
    callees: &dyn CalleeSource,
) -> Option<Vec<FormatArgument>> {
    let family = format_family(name?)?;
    let format = args.get(usize::from(prototype.parameters).checked_sub(1)?)?;
    let Op::Const(constant) = function.value(format.value).op else {
        return None;
    };
    let (text, wide) = callees.string_at(u64::try_from(constant.get()).ok()?)?;
    if wide {
        return None;
    }
    let mut arguments = Vec::new();
    each_conversion(&text, family, |argument| arguments.push(argument))?;
    Some(arguments)
}

/// [`format_arguments`], whether each is a floating-point one; `None` also
/// when one is a `long double`, which takes no register or stack slot like
/// the others.
fn formatted(
    function: &Function,
    name: Option<&str>,
    prototype: Prototype,
    args: &[RecoveredArg],
    callees: &dyn CalleeSource,
) -> Option<Vec<bool>> {
    format_arguments(function, name, prototype, args, callees)?
        .into_iter()
        .map(|argument| match argument {
            FormatArgument::Integer => Some(false),
            FormatArgument::Double => Some(true),
            FormatArgument::LongDouble => None,
        })
        .collect()
}

/// Add the floating-point arguments of a printf-style call, which travel in
/// registers of their own, where its format has them: `kinds` as
/// [`formatted`] gives it, after the `fixed` parameters. Behind the others
/// when not all of either kind are known, which the text then says.
fn in_format_order(
    args: &mut Vec<RecoveredArg>,
    fixed: usize,
    kinds: &[bool],
    floats: Vec<RecoveredArg>,
) {
    let count = kinds.iter().filter(|float| **float).count();
    if floats.len() != count || args.len() != fixed + kinds.len() - count {
        args.extend(floats);
        return;
    }
    let mut others = args.split_off(fixed).into_iter();
    let mut floats = floats.into_iter();
    args.extend(kinds.iter().filter_map(|&float| match float {
        true => floats.next(),
        false => others.next(),
    }));
}

/// Whether a printf format that [`format_conversions`] follows takes an
/// argument wider than the `word` bytes a convention passes in one register
/// or stack slot: `%f` and `%lld` on a 32-bit processor. Such an argument
/// takes two words, on some processors behind one that is left empty, so
/// the number of conversions is not the number of words.
fn takes_two_words(text: &str, floats: usize, word: i64) -> bool {
    if word >= 8 {
        return false;
    }
    let mut conversions = text.split('%').skip(1);
    floats > 0
        || std::iter::from_fn(|| {
            let conversion = conversions.next()?;
            // `%%`: what follows is text.
            if conversion.is_empty() {
                conversions.next()?;
                return Some("");
            }
            Some(conversion)
        })
        .any(|conversion| {
            // Flags, width and precision as `format_conversions` skips them;
            // Microsoft's `I64` is among them.
            let rest = conversion
                .trim_start_matches(|c: char| "-+ #'.*I".contains(c) || c.is_ascii_digit());
            let skipped = &conversion[..conversion.len() - rest.len()];
            let end = rest
                .find(|c: char| !"hlLqjzZt".contains(c))
                .unwrap_or(rest.len());
            let (modifiers, conversion) = rest.split_at(end);
            conversion.starts_with(['d', 'i', 'o', 'u', 'x', 'X'])
                && (skipped.contains("I64")
                    || modifiers.contains("ll")
                    || modifiers.contains(['L', 'q', 'j'])
                    // `long` has 32 bits.
                    || word < 4 && modifiers.contains('l'))
        })
}

/// The integer-class (pointers included) and floating-point arguments a
/// format string's conversions consume; `None` for a positional (`%n$`)
/// or malformed conversion.
fn format_conversions(text: &str, family: FormatFamily) -> Option<(usize, usize)> {
    let (mut integers, mut floats) = (0, 0);
    each_conversion(text, family, |argument| {
        *match argument {
            FormatArgument::Integer => &mut integers,
            FormatArgument::Double | FormatArgument::LongDouble => &mut floats,
        } += 1;
    })?;
    Some((integers, floats))
}

/// Tell `argument` each argument of [`format_conversions`] in order.
#[inline]
fn each_conversion(
    text: &str,
    family: FormatFamily,
    mut argument: impl FnMut(FormatArgument),
) -> Option<()> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'%' {
            index += 1;
            continue;
        }
        index += 1;
        if bytes.get(index) == Some(&b'%') {
            index += 1;
            continue;
        }
        let mut suppressed = false;
        // Flags, width and precision; `*` takes an int argument in printf
        // and suppresses the assignment in scanf.
        while let Some(&byte) = bytes.get(index) {
            match byte {
                b'-' | b'+' | b' ' | b'#' | b'0'..=b'9' | b'.' | b'\'' | b'I' => {}
                b'*' => match family {
                    FormatFamily::Printf => argument(FormatArgument::Integer),
                    FormatFamily::Scanf => suppressed = true,
                },
                b'$' => return None,
                _ => break,
            }
            index += 1;
        }
        // Length modifiers.
        let mut long = false;
        while let Some(&byte) = bytes.get(index) {
            long |= byte == b'L';
            match byte {
                b'h' | b'l' | b'L' | b'q' | b'j' | b'z' | b'Z' | b't' => index += 1,
                _ => break,
            }
        }
        let conversion = *bytes.get(index)?;
        index += 1;
        if family == FormatFamily::Scanf && conversion == b'[' {
            // A scan set: `]` first is a member.
            if bytes.get(index) == Some(&b'^') {
                index += 1;
            }
            if bytes.get(index) == Some(&b']') {
                index += 1;
            }
            while *bytes.get(index)? != b']' {
                index += 1;
            }
            index += 1;
        }
        match conversion {
            b'd' | b'i' | b'o' | b'u' | b'x' | b'X' | b'c' | b's' | b'p' | b'n' | b'C' | b'S'
            | b'[' => {
                if !suppressed {
                    argument(FormatArgument::Integer);
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                if !suppressed {
                    // scanf stores through a pointer: an integer-class
                    // argument.
                    argument(match family {
                        FormatFamily::Scanf => FormatArgument::Integer,
                        FormatFamily::Printf if long => FormatArgument::LongDouble,
                        FormatFamily::Printf => FormatArgument::Double,
                    });
                }
            }
            // glibc's `%m` prints strerror(errno) and takes no argument.
            b'm' => {}
            _ => return None,
        }
    }
    Some(())
}

/// For a printf-style function (`format_family`), whether each
/// integer-class argument its format string consumes, in order, is the
/// string of a `%s` conversion with no length modifier: C11 7.21.6.1 gives
/// that conversion a pointer to the initial element of a character array.
/// The other integer-class arguments (`*` widths and precisions, integer,
/// `%p`, `%n`, `%c` and wide conversions) are `false`; floating-point
/// conversions take no integer-class argument. `None` for a scanf-style or
/// unknown function, or a format `format_conversions` does not follow.
pub(crate) fn printf_string_arguments(name: &str, text: &str) -> Option<Vec<bool>> {
    if format_family(name)? != FormatFamily::Printf {
        return None;
    }
    format_conversions(text, FormatFamily::Printf)?;
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'%' {
            index += 1;
            continue;
        }
        index += 1;
        if bytes.get(index) == Some(&b'%') {
            index += 1;
            continue;
        }
        while let Some(&byte) = bytes.get(index) {
            match byte {
                b'-' | b'+' | b' ' | b'#' | b'0'..=b'9' | b'.' | b'\'' | b'I' => {}
                b'*' => out.push(false),
                _ => break,
            }
            index += 1;
        }
        let mut modified = false;
        while let Some(&byte) = bytes.get(index) {
            match byte {
                b'h' | b'l' | b'L' | b'q' | b'j' | b'z' | b'Z' | b't' => {
                    modified = true;
                    index += 1;
                }
                _ => break,
            }
        }
        let conversion = *bytes.get(index)?;
        index += 1;
        match conversion {
            b's' => out.push(!modified),
            b'd' | b'i' | b'o' | b'u' | b'x' | b'X' | b'c' | b'p' | b'n' | b'C' | b'S' => {
                out.push(false)
            }
            _ => {}
        }
    }
    Some(out)
}

/// The reserved prototype row of a declaration from
/// `library_types::declared`, below the entry rows.
pub(crate) const DECLARED_ROW: u32 = u32::MAX - 6;

/// Reserved prototype row for debug-info (DWARF/PDB) callee arities.
pub(crate) const DWARF_PROTO_ROW: u32 = u32::MAX - 7;
/// Reserved prototype row for heuristic stripped interprocedural summaries.
pub(crate) const STRIPPED_SUMMARY_ROW: u32 = u32::MAX - 8;

/// The documented declaration of the system library function a call goes
/// to, when the prototype database has none: the callee must be an import
/// of the declaring library, a function the image's own export directory
/// or symbol table gives that name in a Windows image (ntdll's exports), or
/// a Mach-O import stub or slot, which the image's import tables bind.
/// `framework_imports` (`PassSet::FRAMEWORK_IMPORTS`): a jump through a
/// Mach-O import slot takes the row of the symbol as the image spells it,
/// `_CFRelease`. Without it such a jump finds none: the rows are the C names.
fn declared_row(
    format: &str,
    name: &str,
    callee: Callee<'_>,
    callees: &dyn CalleeSource,
    framework_imports: bool,
) -> Option<&'static super::library_types::known::FnSig> {
    use super::library_types::declared;
    if framework_imports
        && format == "macho"
        && let Callee::Import {
            library,
            name: Some(symbol),
            ..
        } = callee
    {
        return declared::import_row(library, symbol);
    }
    let bound = match callee {
        Callee::Import {
            library,
            name: Some(imported),
            ..
        } => imported == name && declared::declaring_library(format, library),
        Callee::Import { .. } => false,
        Callee::Address(address) => match format {
            "pe" => callees.defined_name(address).as_deref() == Some(name),
            "macho" => callees.defined_name(address).is_none(),
            _ => false,
        },
        Callee::Slot(_) => format == "macho",
    };
    bound.then(|| declared::row(format, name)).flatten()
}

/// The address table row a call or jump finds in its convention's return
/// register (rax), when that holds a constant: what an MSVC delay-load
/// thunk loads before it jumps to its module's tail merge.
fn delay_row(function: &Function, site: &CallSite) -> Option<u64> {
    let var = carried_register(function, site.convention?)?;
    let value = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(var))?
        .value;
    match function.value(value).op {
        Op::Const(constant) => u64::try_from(constant.get()).ok(),
        _ => None,
    }
}

/// The data symbols at the constant addresses of `function`, by address.
/// Left out: a spelling the text gives another meaning, and one that two
/// of the addresses share.
pub(super) fn global_names(
    function: &Function,
    callees: &dyn CalleeSource,
) -> std::collections::BTreeMap<u64, String> {
    use super::literals::{generated_name, identifier, reserved_word};
    let mut names = std::collections::BTreeMap::new();
    let mut spelled: HashMap<String, usize> = HashMap::new();
    for value in &function.values {
        let Op::Const(constant) = value.op else {
            continue;
        };
        let Ok(address) = u64::try_from(constant.get()) else {
            continue;
        };
        if names.contains_key(&address) {
            continue;
        }
        let found = match callees.imported_place(address) {
            Some((name, 0)) => Some(name),
            Some(_) => None,
            None => callees.data_name(address),
        };
        let Some(name) = found else {
            continue;
        };
        let name = super::callees::c_identifier(&name);
        *spelled.entry(name.clone()).or_default() += 1;
        names.insert(address, name);
    }
    names.retain(|_, name| {
        identifier(name)
            && !generated_name(name)
            && !name.starts_with("g_")
            && !name.starts_with("local_")
            && !name.starts_with("arm_")
            && !reserved_word(name)
            && spelled[name] == 1
            && !(0..function.vars.len()).any(|var| function.var_is(var as u16, name))
    });
    names
}

/// `name+0x8`: how a callee log keeps the answer of
/// `CalleeSource::imported_place` among its data names.
pub(crate) fn written_place((name, offset): &(String, i64)) -> String {
    let sign = if *offset < 0 { '-' } else { '+' };
    format!("{name}{sign}{:#x}", offset.unsigned_abs())
}

/// The answer [`written_place`] wrote.
pub(crate) fn read_place(text: &str) -> Option<(String, i64)> {
    let (at, sign) = text.rmatch_indices(['+', '-']).next()?;
    let digits = text[at + 1..].strip_prefix("0x")?;
    let distance = i64::from_str_radix(digits, 16).ok()?;
    let offset = if sign == "-" { -distance } else { distance };
    let place = (text[..at].to_owned(), offset);
    (written_place(&place) == text).then_some(place)
}

/// Print the constants of `function` that are the address of an imported
/// variable, or of a place in one, as that: zword made the address up.
///
/// A constant that is only the address of loads and stores of the start of a
/// variable is left to the rules that name globals (`global_names`).
pub(super) fn name_imported_places(
    function: &Function,
    callees: &dyn CalleeSource,
    table: &mut CallTable,
) {
    let mut values = std::collections::BTreeSet::new();
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            match function.value(id).op {
                Op::Load { .. } => {}
                Op::Store { v, .. } => {
                    values.insert(v);
                }
                ref op => op.for_each_operand(|operand| {
                    values.insert(operand);
                }),
            }
        }
        block.term.for_each_operand(|operand| {
            values.insert(operand);
        });
    }
    let arguments = table.calls.iter().flat_map(|call| &call.args);
    values.extend(arguments.map(|argument| argument.value));
    let constants = &mut table.constants;
    for (value, id) in function.values.iter().zip(0..) {
        let Op::Const(constant) = value.op else {
            continue;
        };
        let place = u64::try_from(constant.get())
            .ok()
            .filter(|_| value.bits == 32)
            .and_then(|address| Some((address, callees.imported_place(address)?)));
        let Some((address, (name, offset))) = place else {
            continue;
        };
        let name = super::callees::c_identifier(&name);
        let distance = offset.unsigned_abs();
        let text = match offset {
            0 => format!("(uint32_t)&{name}"),
            ..0 => format!("((uint32_t)&{name} - {distance:#x})"),
            _ => format!("((uint32_t)&{name} + {distance:#x})"),
        };
        let accessed = offset == 0 && !values.contains(&id);
        constants.show_name(id, address, text, accessed);
    }
}

/// The slot of `(**slot)(...)`: a call target loaded from the address a
/// fixed slot holds.
fn variable_slot(function: &Function, target: ValueId) -> Option<u64> {
    let Op::Load { addr, .. } = function.values.get(target as usize)?.op else {
        return None;
    };
    loaded_slot(function, addr)
}

/// Constant arguments that are the address of a string in a read-only
/// string section or of a named data object (`CalleeSource::string_at`,
/// `CalleeSource::data_name`). The selector argument of a message send has
/// its own literal and is left out.
#[allow(clippy::type_complexity)]
fn constant_arguments(
    args: &[RecoveredArg],
    function: &Function,
    callees: &dyn CalleeSource,
    selector: &Option<String>,
) -> (Vec<(u32, String, bool)>, Vec<(u32, String)>) {
    let mut strings = Vec::new();
    let mut symbols = Vec::new();
    for (index, arg) in args.iter().enumerate() {
        if index == 1 && selector.is_some() {
            continue;
        }
        let Op::Const(constant) = function.value(arg.value).op else {
            continue;
        };
        let Ok(address) = u64::try_from(constant.get()) else {
            continue;
        };
        if let Some((text, wide)) = callees.string_at(address) {
            strings.push((index as u32, text, wide));
        } else if let Some(name) = callees.data_name(address) {
            symbols.push((index as u32, super::callees::c_identifier(&name)));
        }
    }
    (strings, symbols)
}

/// The name the load configuration gives the CFG dispatch routine's slot
/// (see `callees::guard_slots`).
const GUARD_DISPATCH: &str = "_guard_dispatch_icall";

/// The callee a CFG dispatch call reaches, as `describe` names callees.
struct Resolved<'a> {
    kind: CalleeKind,
    name: String,
    address: Option<u64>,
    slot: Option<u64>,
    callee: Option<Callee<'a>>,
}

/// The target of a call through the CFG dispatcher, when the value the
/// caller left in the return register (where `__guard_dispatch_icall_fptr`
/// takes it) is a constant code address or a load from a slot a table
/// binds to an import. A target computed otherwise (a vtable slot) has no
/// name and the call keeps the dispatcher's.
fn guard_target<'a>(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
) -> Option<Resolved<'a>> {
    let var = carried_register(function, site.convention?)?;
    let value = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(var))?
        .value;
    if let Op::Const(constant) = function.value(value).op {
        let address = u64::try_from(constant.get()).ok()?;
        // Only an address a table or a vtable names is taken for code; any
        // other constant keeps the dispatcher's name.
        let (kind, name) = match callees.name(address) {
            Some(name) => (CalleeKind::Symbol, super::callees::c_identifier(&name)),
            None => (
                CalleeKind::Address,
                super::callees::c_identifier(&callees.inferred_name(address)?),
            ),
        };
        return Some(Resolved {
            kind,
            name,
            address: Some(address),
            slot: None,
            callee: Some(Callee::Address(address)),
        });
    }
    let slot = loaded_slot(function, value)?;
    let name = callees.slot_name(slot)?;
    if name == GUARD_DISPATCH || name == "_guard_check_icall" {
        return None;
    }
    Some(Resolved {
        kind: CalleeKind::Symbol,
        name: super::callees::c_identifier(&name),
        address: None,
        slot: Some(slot),
        callee: Some(Callee::Slot(slot)),
    })
}

/// The register outside the convention's arguments that a Go runtime
/// routine with its own register contract reads as its input, by the
/// runtime's assembly:
/// - the stack growth routines (`runtime.morestack`,
///   `runtime.morestack_noctxt`) read the prologue's copy of the link
///   register in R3 on arm64 (`asm_arm64.s`: "R3 prolog's LR");
/// - the write barrier's common body `gcWriteBarrier` (Go 1.21 and later,
///   entered by a jump from `runtime.gcWriteBarrier1` to `8`) "accepts the
///   number of bytes of buffer needed in R25" on arm64 and in R11 on amd64.
///
/// The register is shown when the function set it on every path; a
/// register still holding its entry value was handed on, not set for the
/// call. The routine's name and start come from Go's function table.
fn go_contract_input(
    function: &Function,
    site: &CallSite,
    name: Option<&str>,
    callees: &dyn CalleeSource,
) -> Option<RecoveredArg> {
    let root = match site.convention? {
        CallConvention::GoMorestackArm64 => "x3",
        convention @ (CallConvention::GoInternalArm64 | CallConvention::GoInternalAmd64) => {
            let Target::Direct { address } = site.target else {
                return None;
            };
            if name != Some("gcWriteBarrier") || callees.start(address) != Some(Start::Go) {
                return None;
            }
            match convention {
                CallConvention::GoInternalArm64 => "x25",
                _ => "r11",
            }
        }
        _ => return None,
    };
    let var = register(function, root)?;
    let arg = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(var))?;
    (held(function, arg) == Held::Set).then_some(RecoveredArg {
        unknown: false,
        place: ArgPlace::Register(var),
        float: None,
        value: arg.value,
        confidence: Confidence::Medium,
    })
}

/// Arguments of an Objective-C runtime call (`objc_*`, including the
/// `objc_msgSend$sel` stubs) that are loaded from a class reference.
fn objc_class_arguments(
    name: Option<&str>,
    args: &[RecoveredArg],
    function: &Function,
    callees: &dyn CalleeSource,
) -> Vec<(u32, String)> {
    if !name.is_some_and(|name| name.starts_with("objc_")) {
        return Vec::new();
    }
    args.iter()
        .enumerate()
        .filter_map(|(index, arg)| {
            let class = callees.objc_class_ref(loaded_slot(function, arg.value)?)?;
            Some((index as u32, class))
        })
        .collect()
}

/// The selector of an Objective-C message send: a call to `objc_msgSend`
/// or a super / floating-point-return variant whose second argument is
/// loaded from a slot the image's metadata lists as a selector reference.
/// The `_stret` variants are left out: on x86-64 their first argument is
/// the struct return pointer, so the selector is the third argument (and
/// arm64 has no `_stret` entry points).
fn objc_send_selector(
    name: Option<&str>,
    args: &[RecoveredArg],
    function: &Function,
    callees: &dyn CalleeSource,
) -> Option<String> {
    let name = name?;
    if !matches!(
        name,
        "objc_msgSend" | "objc_msgSendSuper" | "objc_msgSendSuper2" | "objc_msgSend_fpret"
    ) {
        return None;
    }
    let selector = args.get(1)?;
    callees.objc_selector(loaded_slot(function, selector.value)?)
}

/// Decide how every call of a simplified function is shown.
pub fn recover(function: &Function, callees: &dyn CalleeSource) -> CallTable {
    recover_with_objc_arc(
        function,
        callees,
        &BTreeMap::new(),
        false,
        false,
        false,
        false,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        None,
        &BTreeSet::new(),
    )
}

/// `carry_through_loads`: the profile shows a carried return register
/// whose value is a load whatever the history of the memory it reads
/// (`SemanticProfile::carries_registers_through_loads`). `guard_dispatch`:
/// the profile shows a Control Flow Guard dispatch as a call through its
/// target (`SemanticProfile::dispatches_guard_targets`). `riscv_slots`:
/// the profile has the 0.2.5 outputs, under which a RISC-V call through an
/// import slot has the import's name ([`without_jump_mask`]). `read_since`:
/// [`ReadSince`] in the lifted code of the function, under the same
/// outputs. `uncounted`: `xmm_results::Sites::uncounted`.
#[allow(clippy::too_many_arguments)]
pub(super) fn recover_with_objc_arc(
    function: &Function,
    callees: &dyn CalleeSource,
    objc_arc_calls: &BTreeMap<u64, ObjcArcRegister>,
    explicit_call_arguments: bool,
    arc_contracts: bool,
    carry_through_loads: bool,
    guard_dispatch: bool,
    declared_format: Option<&str>,
    valid_c: bool,
    call_boundaries: bool,
    floats_and_saves: bool,
    cover_stores: bool,
    x64_call_evidence: bool,
    win64_declared_floats: bool,
    framework_imports: bool,
    riscv_slots: bool,
    read_since: Option<ReadSince<'_>>,
    arm_floats: Option<&arm::ArmFloats>,
    uncounted: &BTreeSet<u64>,
) -> CallTable {
    let mut table = CallTable {
        counts_each_argument: riscv_slots,
        ..CallTable::default()
    };
    let mut frames: Vec<(VarId, Frame)> = Vec::new();
    let mut frame_for = |convention: Option<CallConvention>| -> Option<usize> {
        let sp = register(function, stack_pointer(convention?)?)?;
        if let Some(position) = frames.iter().position(|(known, _)| *known == sp) {
            return Some(position);
        }
        frames.push((sp, Frame::new(function, sp)));
        Some(frames.len() - 1)
    };
    let mut sites: Vec<(Option<ValueId>, BlockId, InsnIx, &CallSite, Option<usize>)> = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let value = function.value(id);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let Some(&instruction) = function.origins.members(value.origin).first() else {
                continue;
            };
            let frame = frame_for(site.convention);
            sites.push((Some(id), index as BlockId, instruction, site, frame));
        }
        if let Terminator::TailCall { site, .. } = &block.term
            && block.insn_count > 0
        {
            let frame = frame_for(site.convention);
            sites.push((
                None,
                index as BlockId,
                block.first_insn + block.insn_count - 1,
                site,
                frame,
            ));
        }
    }
    let further = further_positions(function);
    // The instructions of the calls that return (not tail calls): what an
    // unknown caused there is a register the call clobbered.
    let calls_at: BTreeSet<InsnIx> = sites
        .iter()
        .filter(|(value, ..)| value.is_some())
        .map(|&(_, _, instruction, ..)| instruction)
        .collect();
    let closed = ClosedReads::default();
    for (value, block, instruction, site, frame) in sites {
        let frame = frame.map(|index| &frames[index].1);
        let reach = value.and_then(|id| further.get(&id).copied()).unwrap_or(0);
        let call = describe(
            function,
            site,
            instruction,
            callees,
            frame,
            value.is_none(),
            reach,
            &calls_at,
            if value.is_some() {
                function
                    .insns
                    .get(instruction as usize)
                    .and_then(|insn| objc_arc_calls.get(&insn.address))
                    .copied()
            } else {
                None
            },
            explicit_call_arguments,
            arc_contracts,
            guard_dispatch,
            declared_format,
            valid_c,
            call_boundaries,
            floats_and_saves,
            cover_stores,
            x64_call_evidence,
            win64_declared_floats,
            framework_imports,
            riscv_slots,
            read_since,
            arm_floats,
            &closed,
        );
        let mut call = call;
        // How many floating-point arguments a variadic function gets is not
        // known, and no format says it. `scanf` takes pointers only, and so
        // does a function whose one optional argument is documented.
        call.incomplete_arguments |= explicit_call_arguments
            && call.arity != Source::Prototype
            && call.name.as_deref().is_none_or(|name| {
                variadic_cap(name).is_none() && format_family(name) != Some(FormatFamily::Scanf)
            })
            && function
                .insns
                .get(instruction as usize)
                .is_some_and(|insn| uncounted.contains(&insn.address));
        let index = table.calls.len() as u32;
        match value {
            Some(id) => table.by_value.insert(id, index),
            None => table.by_block.insert(block, index),
        };
        table.calls.push(call);
    }
    for (index, value) in function.values.iter().enumerate() {
        if let Op::CallResult {
            call,
            loc: RetLoc::Integer(_),
        } = value.op
            && let Some(&position) = table.by_value.get(&call)
        {
            table.calls[position as usize].result = Some(index as ValueId);
        }
    }
    carry_return_registers(function, &mut table, carry_through_loads);
    table.own_name = callees
        .name(function.entry)
        .map(|name| (super::callees::c_identifier(&name), false))
        .or_else(|| {
            callees
                .inferred_name(function.entry)
                .map(|name| (super::callees::c_identifier(&name), true))
        });
    table.definition_name = callees
        .defined_name(function.entry)
        .map(|name| super::callees::c_identifier(&name));
    table
}

/// Stack-cookie checks in a row whose kept value is followed back.
const MAX_CHECK_CHAIN: usize = 16;
/// Values of one carried candidate's own expression that are looked at.
const MAX_CARRIED_TREE: usize = 64;
/// Steps all candidates of one function may take together.
const MAX_CARRIED_WORK: usize = 4_000_000;

/// Fill in `carried` for every call whose convention passes nothing in
/// its return register and that finds there a value the function computed
/// for the call alone.
///
/// "For the call alone" has two parts. Nothing but calls finding it in the
/// return register reads the value. And the instructions that computed it
/// produced nothing that anything else reads: a register that merely still
/// holds the wide form of a value whose narrow form was stored is a
/// leftover and not something handed to the callee.
fn carry_return_registers(function: &Function, table: &mut CallTable, through_loads: bool) {
    // The candidates: the register's value at each call.
    let mut candidates: Vec<(u32, VarId, ValueId)> = Vec::new();
    for (&id, &position) in &table.by_value {
        // A dispatch target is already shown as the callee.
        if table.calls[position as usize].cfg_dispatch {
            continue;
        }
        let Op::Call(site) = &function.value(id).op else {
            continue;
        };
        let Some(var) = site
            .convention
            .and_then(|convention| carried_register(function, convention))
        else {
            continue;
        };
        if let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
            && computed_on_every_path(function, var, arg.value)
        {
            candidates.push((position, var, arg.value));
        }
    }
    if candidates.is_empty() {
        return;
    }
    candidates.sort_unstable();
    let count = function.values.len();
    // Readers of every value among the values and terminators in use, as
    // one array with an offset per value.
    const TERMINATOR: u32 = u32::MAX;
    let mut offsets = vec![0u32; count + 1];
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            function.value(id).op.for_each_operand(|operand| {
                if let Some(slot) = offsets.get_mut(operand as usize + 1) {
                    *slot += 1;
                }
            });
        }
        block.term.for_each_operand(|operand| {
            if let Some(slot) = offsets.get_mut(operand as usize + 1) {
                *slot += 1;
            }
        });
    }
    for index in 0..count {
        offsets[index + 1] += offsets[index];
    }
    let mut readers = vec![0u32; offsets[count] as usize];
    let mut next = offsets.clone();
    let mut record = |operand: ValueId, reader: u32| {
        if let Some(slot) = next.get_mut(operand as usize) {
            readers[*slot as usize] = reader;
            *slot += 1;
        }
    };
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            function
                .value(id)
                .op
                .for_each_operand(|operand| record(operand, id));
        }
        block
            .term
            .for_each_operand(|operand| record(operand, TERMINATOR));
    }
    let readers_of =
        |id: ValueId| &readers[offsets[id as usize] as usize..offsets[id as usize + 1] as usize];
    // Values by the instructions their origin cites.
    let instructions = function.insns.len();
    let mut cited = vec![0u32; instructions + 1];
    for value in &function.values {
        for &instruction in function.origins.members(value.origin) {
            if let Some(slot) = cited.get_mut(instruction as usize + 1) {
                *slot += 1;
            }
        }
    }
    for index in 0..instructions {
        cited[index + 1] += cited[index];
    }
    let mut citing = vec![0u32; cited[instructions] as usize];
    let mut next = cited.clone();
    for (id, value) in function.values.iter().enumerate() {
        for &instruction in function.origins.members(value.origin) {
            if let Some(slot) = next.get_mut(instruction as usize) {
                citing[*slot as usize] = id as u32;
                *slot += 1;
            }
        }
    }
    let mut carried_reads = vec![0u32; count];
    for &(_, _, value) in &candidates {
        carried_reads[value as usize] += 1;
    }
    // Keep the candidates nothing but such calls read, and mark what their
    // own expressions are made of: the value and what it reads,
    // transitively. A step of one expression may be shared with another
    // call's, as two calls through one table slot share the slot address.
    // From semantic row 75 (`through_loads`) the memory state a load reads
    // is not a step of the expression: the load is printed as its address,
    // read where the call is. Following it walks every store and call
    // before the load, so that the size of the history of the object, not
    // of the expression, decided whether the register is shown, and a
    // dispatch then printed no target at all (shell32 0x180236a94 and
    // 0x1802785e4: a release through the vtable after the object was set
    // up and used). Earlier rows keep that walk and their saved bytes.
    let mut in_tree = vec![false; count];
    let mut tree: Vec<ValueId> = Vec::new();
    candidates.retain(|&(_, _, value)| {
        if readers_of(value).len() != carried_reads[value as usize] as usize {
            return false;
        }
        tree.clear();
        tree.push(value);
        let mut at = 0;
        while at < tree.len() && tree.len() <= MAX_CARRIED_TREE {
            let id = tree[at];
            at += 1;
            let mut step = |operand: ValueId| {
                if (operand as usize) < count && !tree.contains(&operand) {
                    tree.push(operand);
                }
            };
            match &function.value(id).op {
                Op::Load { addr, .. } if through_loads => step(*addr),
                op => op.for_each_operand(step),
            }
        }
        if tree.len() > MAX_CARRIED_TREE {
            return false;
        }
        for &id in &tree {
            in_tree[id as usize] = true;
        }
        true
    });
    let mut work = 0usize;
    for (position, var, value) in candidates {
        let is_constant = matches!(function.value(value).op, Op::Const(_));
        let mut alone = true;
        'instructions: for &instruction in function.origins.members(function.value(value).origin) {
            let Some((&start, &end)) = cited
                .get(instruction as usize)
                .zip(cited.get(instruction as usize + 1))
            else {
                continue;
            };
            for &other in &citing[start as usize..end as usize] {
                // A constant is one value wherever it is written; that
                // something else reads it says nothing about an
                // expression it is a step of.
                if other == value
                    || (!is_constant && matches!(function.value(other).op, Op::Const(_)))
                {
                    continue;
                }
                let read = readers_of(other);
                work += 1 + read.len();
                if work > MAX_CARRIED_WORK {
                    // The remaining calls show no carried register.
                    return;
                }
                if read
                    .iter()
                    .any(|&reader| reader == TERMINATOR || !in_tree[reader as usize])
                {
                    alone = false;
                    break 'instructions;
                }
            }
        }
        if alone {
            table.calls[position as usize].carried = Some(RecoveredArg {
                unknown: false,
                place: ArgPlace::Register(var),
                float: None,
                value,
                confidence: Confidence::Low,
            });
        }
    }
}

#[cfg(test)]
mod objc_arc_tests {
    use super::*;
    use crate::decompile::ssa_build::tests::{
        absolute, bounded_opaque, constant, instruction, read, store, straight_line, write,
    };
    use crate::decompile::{pipeline, profile, ssa_build};
    use crate::ir::LiftStatus;

    struct ArcImports;

    impl CalleeSource for ArcImports {
        fn name(&self, address: u64) -> Option<String> {
            let raw = match address {
                0x9000 => "objc_retain_x2",
                0x9004 => "objc_release_x22",
                0x9010 => "objc_release",
                0x9020 => "malloc",
                _ => return None,
            };
            Some(raw.to_owned())
        }

        fn returns_void(&self, callee: &Callee<'_>) -> bool {
            matches!(callee, Callee::Address(0x9010))
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match callee {
                Callee::Address(0x9010) => Some(Prototype {
                    parameters: 1,
                    variadic: false,
                    row: u32::MAX - 1,
                }),
                Callee::Address(0x9020) => Some(Prototype {
                    parameters: 1,
                    variadic: false,
                    row: 1,
                }),
                _ => None,
            }
        }

        fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
            match address {
                0x9000 => ObjcArcRegister::from_symbol("_objc_retain_x2"),
                0x9004 => ObjcArcRegister::from_symbol("_objc_release_x22"),
                _ => None,
            }
        }
    }

    #[test]
    fn objc_arc_direct_calls_use_the_exact_operand_and_keep_unknown_clobbers() {
        let call = |address| Effect::AbiCall {
            target: ControlTarget::Direct { address },
            convention: CallConvention::Aapcs64,
            link_address: Some(0x1008),
            go_evidence: None,
        };
        let program = straight_line(
            [
                write("x0", constant(11)),
                write("x2", constant(22)),
                call(0x9000),
                store(absolute(0x5000), read("x0")),
                bounded_opaque(&["x22"], false, false),
                call(0x9004),
                store(absolute(0x5008), read("x0")),
                store(absolute(0x5010), read("x1")),
                Effect::RegisterReturn {
                    target: read("x30"),
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(i, effect)| {
                let status = if matches!(effect, Effect::AbiCall { .. }) {
                    LiftStatus::Partial
                } else {
                    LiftStatus::Exact
                };
                instruction(0x1000 + 4 * i as u64, status, vec![effect])
            })
            .collect(),
        );
        let side = GraphSideInfo {
            second_registers: Default::default(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            ..GraphSideInfo::default()
        };
        let options = ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let output = pipeline::native(
            program,
            Some(side),
            profile::profile(54).unwrap(),
            &options,
            &ArcImports,
        );
        let hir = output.ssa.hir().expect("valid HIR");
        let calls = &output.emitted.as_ref().unwrap().calls.calls;
        let [retain, release] = calls.as_slice() else {
            panic!("expected two calls, got {calls:?}")
        };
        for (actual, expected) in [(retain, "x2"), (release, "x22")] {
            let [arg] = actual.args.as_slice() else {
                panic!("{actual:?}")
            };
            let ArgPlace::Register(var) = arg.place else {
                panic!("{arg:?}")
            };
            assert_eq!(hir.var_name(var), expected);
            assert_eq!(actual.arity, Source::Summary);
        }
        assert!(
            matches!(hir.value(retain.args[0].value).op, Op::Const(constant) if constant.get() == 22)
        );
        assert!(matches!(hir.value(release.args[0].value).op,
            Op::Unknown { var, .. } if hir.var_name(var) == "x22"));
        assert!(retain.result.is_some() && release.result.is_none());
        for root in ["x0", "x1"] {
            assert!(hir.values.iter().any(|value| matches!(value.op,
                Op::Unknown { var, cause }
                if cause == release.instruction && hir.var_name(var) == root)));
        }
    }

    #[test]
    fn objc_arc_symbols_require_an_exact_exported_register() {
        for name in [
            "objc_retain_x2",
            "_objc_retain_x02",
            "_objc_release_x28.extra",
            "_objc_retain_x16",
            "_objc_retain_x18",
            "_objc_release_x29",
        ] {
            assert_eq!(ObjcArcRegister::from_symbol(name), None, "{name}");
        }
        assert_eq!(
            ObjcArcRegister::from_symbol("_objc_release_x22"),
            Some(ObjcArcRegister {
                index: 22,
                retain: false
            })
        );
    }

    #[test]
    fn documented_void_release_never_becomes_a_returned_object() {
        let program = straight_line(
            [
                write("x0", constant(11)),
                Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x9010 },
                    convention: CallConvention::Aapcs64,
                    link_address: Some(0x1008),
                    go_evidence: None,
                },
                store(absolute(0x5000), read("x0")),
                Effect::RegisterReturn {
                    target: read("x30"),
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(i, effect)| {
                let status = if matches!(effect, Effect::AbiCall { .. }) {
                    LiftStatus::Partial
                } else {
                    LiftStatus::Exact
                };
                instruction(0x1000 + 4 * i as u64, status, vec![effect])
            })
            .collect(),
        );
        let side = GraphSideInfo {
            second_registers: Default::default(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            ..GraphSideInfo::default()
        };
        let historical = pipeline::native(
            program.clone(),
            Some(side.clone()),
            profile::profile(54).unwrap(),
            &ssa_build::BuildOptions {
                call_results: true,
                ..Default::default()
            },
            &ArcImports,
        );
        let historical_call = &historical.emitted.as_ref().unwrap().calls.calls[0];
        assert!(historical_call.result.is_some());
        assert_eq!(historical_call.arity, Source::Heuristic);
        assert_eq!(historical_call.signature_evidence, None);
        assert_eq!(
            historical
                .decompilation
                .confidence
                .as_ref()
                .unwrap()
                .documented_arc_signature_calls,
            0
        );
        assert!(
            serde_json::to_value(historical.decompilation.confidence.as_ref().unwrap())
                .unwrap()
                .get("documented_arc_signature_calls")
                .is_none()
        );
        let output = pipeline::native(
            program,
            Some(side),
            profile::with_objc_arc_contracts(profile::profile(54).unwrap()),
            &ssa_build::BuildOptions {
                call_results: true,
                ..Default::default()
            },
            &ArcImports,
        );
        let hir = output.ssa.hir().expect("valid HIR");
        let release = &output.emitted.as_ref().unwrap().calls.calls[0];
        assert_eq!(release.name.as_deref(), Some("objc_release"));
        assert_eq!(release.result, None);
        assert_eq!(release.arity, Source::Prototype);
        assert_eq!(
            release.signature_evidence,
            Some(SignatureEvidence::ObjcArcRuntimeContract)
        );
        let confidence = output.decompilation.confidence.as_ref().unwrap();
        assert_eq!(confidence.documented_arc_signature_calls, 1);
        assert_eq!(confidence.abi_assumed_calls, 1);
        assert_eq!(
            serde_json::to_value(confidence).unwrap()["documented_arc_signature_calls"],
            1
        );
        let text = output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(hir.values.iter().any(|value| matches!(value.op,
            Op::Unknown { var, cause } if cause == release.instruction && hir.var_name(var) == "x0")), "{text}");
        assert!(text.contains("objc_release("), "{text}");
        assert!(!text.contains("= objc_release("), "{text}");
    }

    #[test]
    fn archived_profile_keeps_preexisting_library_prototype() {
        let program = straight_line(vec![
            instruction(0x1000, LiftStatus::Exact, vec![write("x0", constant(24))]),
            instruction(
                0x1004,
                LiftStatus::Partial,
                vec![Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x9020 },
                    convention: CallConvention::Aapcs64,
                    link_address: Some(0x1008),
                    go_evidence: None,
                }],
            ),
            instruction(
                0x1008,
                LiftStatus::Exact,
                vec![Effect::RegisterReturn {
                    target: read("x30"),
                }],
            ),
        ]);
        let output = pipeline::native(
            program,
            Some(GraphSideInfo {
                second_registers: Default::default(),
                format: "macho".to_owned(),
                architecture: "aarch64".to_owned(),
                ..GraphSideInfo::default()
            }),
            profile::profile(54).unwrap(),
            &ssa_build::BuildOptions {
                call_results: true,
                ..Default::default()
            },
            &ArcImports,
        );
        assert_eq!(
            output.emitted.as_ref().unwrap().calls.calls[0].arity,
            Source::Prototype
        );
    }

    #[test]
    fn darwin_errno_declaration_removes_spurious_argument_without_claiming_effects() {
        struct DarwinErrno;
        impl CalleeSource for DarwinErrno {
            fn name(&self, address: u64) -> Option<String> {
                (address == 0x9030).then(|| "__error".to_owned())
            }

            fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
                matches!(callee, Callee::Address(0x9030)).then_some(Prototype {
                    parameters: 0,
                    variadic: false,
                    row: u32::MAX - 2,
                })
            }
        }
        let program = straight_line(vec![
            instruction(0x1000, LiftStatus::Exact, vec![write("x0", constant(24))]),
            instruction(
                0x1004,
                LiftStatus::Partial,
                vec![Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x9030 },
                    convention: CallConvention::Aapcs64,
                    link_address: Some(0x1008),
                    go_evidence: None,
                }],
            ),
            instruction(
                0x1008,
                LiftStatus::Exact,
                vec![Effect::RegisterReturn {
                    target: read("x30"),
                }],
            ),
        ]);
        let run = |profile| {
            pipeline::native(
                program.clone(),
                Some(GraphSideInfo {
                    second_registers: Default::default(),
                    format: "macho".to_owned(),
                    architecture: "aarch64".to_owned(),
                    ..GraphSideInfo::default()
                }),
                profile,
                &ssa_build::BuildOptions {
                    call_results: true,
                    ..Default::default()
                },
                &DarwinErrno,
            )
        };
        let archived = run(profile::profile(54).unwrap());
        let old_call = &archived.emitted.as_ref().unwrap().calls.calls[0];
        assert_eq!(old_call.arity, Source::Heuristic);
        assert_eq!(old_call.signature_evidence, None);

        let current = run(profile::with_objc_arc_contracts(
            profile::profile(54).unwrap(),
        ));
        let call = &current.emitted.as_ref().unwrap().calls.calls[0];
        assert_eq!(call.arity, Source::Prototype);
        assert!(call.args.is_empty());
        assert_eq!(
            call.signature_evidence,
            Some(SignatureEvidence::DarwinRuntimeDeclaration)
        );
        assert_eq!(
            current
                .decompilation
                .confidence
                .as_ref()
                .unwrap()
                .abi_assumed_calls,
            1
        );
        let text = current
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("__error()"), "{text}");
    }
}

/// The slot-call layer (semantic profile bit 68): each call of `ir` at a
/// call address of `calls`, a call through a pointer slot whose chained
/// fixup rebases it to the image's own code (`profile::slot_calls_of`,
/// `analysis::slot_targets`), becomes a direct call of that code. The
/// signature check in front of an authenticated call goes with it: the
/// loader signed the slot's pointer with the key and modifier the call
/// checks, so the check passes. Returns how many calls changed.
pub(crate) fn resolve_slot_calls(ir: &mut FunctionIr, calls: &[(u64, u64)]) -> u32 {
    let mut changed = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let Some(&(_, target)) = calls.iter().find(|(call, _)| *call == instruction.address) else {
            continue;
        };
        let checks = instruction
            .effects
            .iter()
            .take_while(|effect| {
                matches!(
                    effect,
                    Effect::Aarch64PointerAuth {
                        destination: None,
                        ..
                    }
                )
            })
            .count();
        if !matches!(
            &instruction.effects[checks..],
            [Effect::AbiCall {
                target: ControlTarget::Indirect { .. },
                ..
            }]
        ) {
            continue;
        }
        instruction.effects.drain(..checks);
        if let [
            Effect::AbiCall {
                target: call_target,
                ..
            },
        ] = instruction.effects.as_mut_slice()
        {
            *call_target = ControlTarget::Direct { address: target };
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
#[path = "calls_tests.rs"]
mod tests;
