//! Names of PE32 i386 import thunks (semantic row 84, tester report H6).
//!
//! A 32-bit Windows linker (MinGW's `ld`, and MSVC for a function declared
//! without `__declspec(dllimport)`) calls an import through a thunk: a
//! function of the image whose one instruction is `jmp dword ptr [slot]`
//! through the import's slot of the import address table. A direct call of
//! such a thunk is a call of the import. [`Pe32ImportThunks`] shows it under
//! the import's name and with the import's declared prototype, as the
//! x86-64 callee table does for a `jmp [rip+slot]` thunk
//! (`callees::Builder::pe_thunks`).
//!
//! The thunk's bytes and the slot's import table row are observed; that the
//! call reaches the import is the thunk's one instruction. Only row 84 and
//! its twins wrap their callee source with it, so every earlier profile keeps
//! its text byte for byte.
//!
//! The import stubs of an AArch64 PE image (`adrp x16`, `ldr x16`, `br x16`,
//! `analysis::import_stub_slot`) are named the same way, under bit 60
//! (`PassSet::OUTPUTS_025_LATER`). A declared import that takes a
//! floating-point argument passes it as the slot's declaration says.
//!
//! The import stubs of an ARM32 ELF image (`crate::arm32_plt`) are named in
//! the same way by the profiles of `PassSet::ARM32_IMPORT_STUBS`. They name
//! no library. Under bit 60 an import that is declared to take or return a
//! floating-point value passes it as the hard-float variant of AAPCS32 says,
//! in an image that declares that variant, and in one that declares the base
//! variant its parameters are counted in core words
//! (`calls::arm::core_words`). Those of an ELF i386 image (`crate::i386_plt`)
//! have the names alone, under `PassSet::OUTPUTS_025_LATER`: what such a call
//! passes on the stack is not modeled, so no declaration is taken for it.
//! Those of RV32 and 32-bit PowerPC images have the names alone too, as a
//! declared parameter can take two registers there. Those of 64-bit PowerPC
//! ELF images (`crate::power_plt`) have both, but for the stubs of the
//! image's own exports (`elf_plt_exports`), which have the name alone.

use super::calls::{Callee, CalleeSource, ObjcArcRegister, Pe32ImportThunk, Prototype, Start};
use super::profile::SemanticProfile;
use crate::analysis::FunctionGraph;
use crate::ir::CallConvention;

/// A callee source that also names the import thunks the inner source
/// reports (`CalleeSource::pe32_import_thunk`). An address the inner source
/// already names keeps its name.
pub(crate) struct Pe32ImportThunks<'a> {
    inner: &'a dyn CalleeSource,
    /// The image is an AArch64 one: a call of a stub also takes its
    /// arguments as the import's declaration says.
    arm64: bool,
    /// The same for an ARM32 ELF image, whose stubs name an import and no slot.
    arm32: bool,
    /// Whether a thunk has its import's declaration too, not the name alone.
    declared: bool,
    /// The stubs of functions the image defines itself, sorted. They have the
    /// name alone: a library's own `error` or `log` need not be the one that
    /// a C library declares.
    own: Vec<u64>,
}

impl<'a> Pe32ImportThunks<'a> {
    /// The wrapper for `graph` under `profile`: [`Self::for_profile`], and
    /// for a graph of [`names_later_elf_stubs`] with the later outputs of
    /// 0.2.5. The rows of such a graph are those of other images too, so the
    /// profile alone does not tell.
    pub(crate) fn for_graph(
        graph: &FunctionGraph,
        profile: &SemanticProfile,
        inner: &'a dyn CalleeSource,
    ) -> Option<Self> {
        if names_later_elf_stubs(graph) && profile.has_outputs_025_later() {
            let mut own: Vec<u64> = graph
                .warnings
                .iter()
                .filter_map(|warning| crate::analysis::parse_plt_export(warning))
                .map(|export| export.stub)
                .collect();
            own.sort_unstable();
            return Some(Self {
                inner,
                arm64: false,
                arm32: false,
                declared: crate::power::Variant::for_architecture(&graph.architecture)
                    .is_some_and(crate::power::Variant::wide),
                own,
            });
        }
        Self::for_profile(profile, &graph.format, &graph.architecture, inner)
    }

    /// The wrapper, for a profile that names PE32 import thunks or the
    /// import stubs of ARM32 ELF images, and for an AArch64 PE image under a
    /// profile that names its import stubs.
    pub(crate) fn for_profile(
        profile: &SemanticProfile,
        format: &str,
        architecture: &str,
        inner: &'a dyn CalleeSource,
    ) -> Option<Self> {
        let arm64 = profile.has_outputs_025_later() && format == "pe" && architecture == "aarch64";
        let arm32 = profile.names_arm32_import_stubs() && format == "elf" && architecture == "arm";
        (arm64 || arm32 || profile.names_pe32_import_thunks()).then_some(Self {
            inner,
            arm64,
            arm32: arm32 && profile.has_outputs_025_later(),
            declared: true,
            own: Vec::new(),
        })
    }

    /// The import of the thunk at `address`, when the inner source gives
    /// the address no name of its own.
    fn thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        if self.inner.name(address).is_some() || self.inner.inferred_name(address).is_some() {
            return None;
        }
        self.inner.pe32_import_thunk(address)
    }
}

/// Whether the text of `graph` shows the import stubs of its image by name
/// from 0.2.5 on only: ELF i386, RV32 and PowerPC. Those of an RV64
/// image have been named with the other functions of the image before.
pub(crate) fn names_later_elf_stubs(graph: &FunctionGraph) -> bool {
    graph.architecture != crate::riscv::RV64_ARCHITECTURE
        && crate::analysis::has_later_elf_calls(&graph.format, &graph.architecture)
}

/// The name a thunk's import is shown under: its name, or for an import by
/// ordinal the library's stem and the ordinal, as an x86-64 import slot of
/// the callee table is named.
pub(crate) fn display_name(thunk: &Pe32ImportThunk) -> Option<String> {
    match (&thunk.name, thunk.ordinal) {
        (Some(name), _) if !name.is_empty() => Some(name.clone()),
        (_, Some(ordinal)) => {
            let stem = thunk
                .library
                .rsplit_once('.')
                .map_or(thunk.library.as_str(), |(stem, _)| stem);
            Some(format!("{stem}_ordinal_{ordinal}"))
        }
        _ => None,
    }
}

impl CalleeSource for Pe32ImportThunks<'_> {
    fn arm32_vfp_arguments(&self) -> bool {
        self.inner.arm32_vfp_arguments()
    }

    fn names_globals(&self) -> bool {
        self.inner.names_globals()
    }

    fn imported_place(&self, address: u64) -> Option<(String, i64)> {
        self.inner.imported_place(address)
    }

    fn assumes_vfp_arguments(&self) -> bool {
        self.inner.assumes_vfp_arguments()
    }

    fn name(&self, address: u64) -> Option<String> {
        self.inner
            .name(address)
            .or_else(|| self.thunk(address).as_ref().and_then(display_name))
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.inner.inferred_name(address)
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.inner.slot_name(slot)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.inner.guard_dispatch_start(address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.inner.guard_dispatch_slot(slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
        self.inner.pe32_import_thunk(address)
    }

    fn msvc_x64_helper(&self, address: u64) -> Option<super::calls::MsvcX64Helper> {
        self.inner.msvc_x64_helper(address)
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.inner.darwin_stack_check_slot(slot)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        self.inner.name_evidence(address)
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        // A thunk's name is the import's, not the function's own.
        self.inner.defined_name(address)
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        self.inner.delay_target(merge, row)
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.inner.delay_thunk(entry)
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.inner.data_slot_name(slot)
    }

    fn fixed_prototype(
        &self,
        callee: &Callee<'_>,
        floats: Option<CallConvention>,
    ) -> Option<Prototype> {
        if (self.arm64 || self.arm32)
            && let Callee::Address(address) = *callee
            && let Some(thunk) = self.thunk(address)
        {
            let import = if self.arm64 {
                Callee::Slot(thunk.slot)
            } else {
                thunk.callee()
            };
            return self.inner.fixed_prototype(&import, floats);
        }
        self.inner.fixed_prototype(callee, floats)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        if let Callee::Address(address) = *callee
            && let Some(thunk) = self.thunk(address)
        {
            if !self.declared || self.own.binary_search(&address).is_ok() {
                return None;
            }
            return self.inner.prototype(&thunk.callee());
        }
        self.inner.prototype(callee)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.returns_void(callee)
    }

    fn declared_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.declared_void(callee)
    }

    fn runtime_void(&self, callee: &Callee<'_>) -> bool {
        self.inner.runtime_void(callee)
    }

    fn no_result(&self, address: u64, runtime: bool) -> Option<super::void_callees::NoResult> {
        self.inner.no_result(address, runtime)
    }

    fn keeps_result(&self, address: u64, runtime: bool) -> bool {
        self.inner.keeps_result(address, runtime)
    }

    fn keeps_registers(&self, address: u64, asked: u32) -> u32 {
        self.inner.keeps_registers(address, asked)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.inner.objc_arc_register(address)
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.inner.start(address).or_else(|| {
            self.thunk(address)
                .and_then(|thunk| display_name(&thunk))
                .map(|_| Start::Function)
        })
    }

    fn elf_i386_stack_entry(&self, entry: u64) -> bool {
        self.inner.elf_i386_stack_entry(entry)
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.called_start(address, mode)
    }

    fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.inner.discovered_arm32_tail_entry(address, mode)
    }

    fn unwind_entry(&self, entry: u64) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry(entry)
    }

    fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry_for(entry, x64_evidence)
    }

    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner
            .unwind_entry_with(entry, x64_evidence, branch_owner)
    }

    fn unwind_entry_later(
        &self,
        entry: u64,
    ) -> Option<std::sync::Arc<super::unwind_parts::UnwindEntry>> {
        self.inner.unwind_entry_later(entry)
    }

    fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        self.inner.unwind_owner(address)
    }

    fn exported_entry(&self, entry: u64) -> bool {
        self.inner.exported_entry(entry)
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner.stack_argument_reads(address, convention)
    }

    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.inner
            .stack_argument_reads_for(address, convention, cover_stores)
    }

    fn stack_argument_widths(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        self.inner.stack_argument_widths(address, convention)
    }

    fn stack_arguments_end(&self, address: u64, convention: CallConvention) -> Option<u8> {
        self.inner.stack_arguments_end(address, convention)
    }

    fn float_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u8> {
        self.inner.float_argument_reads(address, convention)
    }

    fn vector_argument_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::arm_vectors::Reads> {
        self.inner.vector_argument_reads(address, convention)
    }

    fn passes_floats(&self, address: u64, convention: CallConvention) -> bool {
        self.inner.passes_floats(address, convention)
    }

    fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        self.inner.saved_vector_registers(entry)
    }

    fn result_address(&self, address: u64, own: bool) -> Option<super::result_addresses::Answer> {
        self.inner.result_address(address, own)
    }

    fn side_registers(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::entry_registers::SideRegisters> {
        self.inner.side_registers(address, convention)
    }

    fn landing_pad_graph(
        &self,
        pad: u64,
    ) -> Option<std::sync::Arc<crate::analysis::FunctionGraph>> {
        self.inner.landing_pad_graph(pad)
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.inner.objc_selector(slot)
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.inner.objc_class_ref(slot)
    }

    fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads(address, convention)
    }

    fn reads_argument_from(&self, address: u64, convention: CallConvention, place: usize) -> bool {
        self.inner.reads_argument_from(address, convention, place)
    }

    fn guarded_reads(&self, address: u64, convention: CallConvention) -> Option<(u32, bool)> {
        self.inner.guarded_reads(address, convention)
    }

    fn list_reads(&self, address: u64, convention: CallConvention, wanted: u32) -> Option<u32> {
        self.inner.list_reads(address, convention, wanted)
    }

    fn used_reads(
        &self,
        address: u64,
        convention: CallConvention,
    ) -> Option<super::calls::UsedReads> {
        self.inner.used_reads(address, convention)
    }

    fn argument_reads_at_most(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.argument_reads_at_most(address, convention)
    }

    fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
        self.inner.closed_argument_reads(address, convention)
    }

    fn call_pointers(&self, address: u64) -> u16 {
        self.inner.call_pointers(address)
    }

    fn string_slots(&self, address: u64) -> u8 {
        self.inner.string_slots(address)
    }

    fn call_widths(&self, address: u64) -> u16 {
        self.inner.call_widths(address)
    }

    fn caller_structs(&self, address: u64) -> super::calls::CallerStructs {
        self.inner.caller_structs(address)
    }

    fn forwarded_pointers(&self, address: u64) -> super::calls::CallerStructs {
        self.inner.forwarded_pointers(address)
    }

    fn itanium_name(&self, which: super::calls::TableName, shown: &str) -> Option<String> {
        self.inner.itanium_name(which, shown)
    }

    fn imported_name(&self, slot: u64, symbol: &str) -> Option<String> {
        self.inner.imported_name(slot, symbol)
    }

    fn stub_name(&self, address: u64) -> Option<String> {
        self.inner.stub_name(address)
    }

    fn itanium_questions(&self) -> super::calls::ItaniumQuestions<'_> {
        self.inner.itanium_questions()
    }

    fn power_save_millicode(&self, address: u64) -> Option<crate::power_ir::PowerSaveMillicode> {
        self.inner.power_save_millicode(address)
    }

    fn power_toc(&self) -> Option<u64> {
        self.inner.power_toc()
    }

    fn power_toc_slot_u32(&self, address: u64) -> Option<u32> {
        self.inner.power_toc_slot_u32(address)
    }

    fn power_toc_slot_u64(&self, address: u64) -> Option<u64> {
        self.inner.power_toc_slot_u64(address)
    }

    fn dwarf_parameter_registers(&self, address: u64) -> Option<Vec<&'static str>> {
        self.inner.dwarf_parameter_registers(address)
    }

    fn known_float_return(&self, address: u64) -> Option<Option<super::calls::FloatLane>> {
        self.inner.known_float_return(address)
    }

    fn parameter_gpr_mask(&self, callee: &Callee<'_>) -> Option<u16> {
        self.inner.parameter_gpr_mask(callee)
    }

    fn known_returns_void(&self, callee: &Callee<'_>) -> Option<bool> {
        self.inner.known_returns_void(callee)
    }

    fn caller_widths(&self, address: u64) -> u16 {
        self.inner.caller_widths(address)
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.inner.body_signature(address, profile)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result(address)
    }

    fn unread_result_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_viewed(address, view)
    }

    fn result_read(&self, address: u64) -> Option<super::pair_results::ResultRead> {
        self.inner.result_read(address)
    }

    fn float_result(
        &self,
        address: u64,
        shown: super::return_uses::float_results::Shown,
    ) -> Option<super::return_uses::float_results::FloatResult> {
        self.inner.float_result(address, shown)
    }

    fn second_register(
        &self,
        address: u64,
        mode: crate::arm32::ArmMode,
        convention: CallConvention,
    ) -> Option<super::second_registers::SecondRegister> {
        self.inner.second_register(address, mode, convention)
    }

    fn second_result(
        &self,
        address: u64,
        view: super::pair_results::SecondResultView,
    ) -> Option<std::sync::Arc<super::pair_results::SecondResult>> {
        self.inner.second_result(address, view)
    }

    fn unread_result_handed_on(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on(address)
    }

    fn unread_result_handed_on_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.inner.unread_result_handed_on_viewed(address, view)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.inner.string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        self.inner.data_name(address)
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.inner.function_start(address)
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        self.inner.constant_literals()
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.inner.address_name(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        self.inner.resource_note(query)
    }
}

#[cfg(test)]
#[path = "pe32_thunks_arm64_tests.rs"]
mod arm64_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::calls::NoCallees;

    /// A source with one PE32 thunk at 0x401040 through CloseHandle's slot,
    /// and an ordinal thunk at 0x401050.
    struct Thunks;

    impl CalleeSource for Thunks {
        fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
            match address {
                0x401040 => Some(Pe32ImportThunk {
                    slot: 0x402064,
                    library: "KERNEL32.dll".to_owned(),
                    name: Some("CloseHandle".to_owned()),
                    ordinal: None,
                }),
                0x401050 => Some(Pe32ImportThunk {
                    slot: 0x402068,
                    library: "WS2_32.dll".to_owned(),
                    name: None,
                    ordinal: Some(115),
                }),
                _ => None,
            }
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Import {
                    library: "KERNEL32.dll",
                    name: Some("CloseHandle"),
                    ..
                } => Some(Prototype {
                    parameters: 1,
                    variadic: false,
                    row: 7,
                }),
                _ => None,
            }
        }

        fn fixed_prototype(
            &self,
            callee: &Callee<'_>,
            _: Option<CallConvention>,
        ) -> Option<Prototype> {
            (*callee == Callee::Slot(0x402064)).then_some(Prototype {
                parameters: 1,
                variadic: false,
                row: 9,
            })
        }
    }

    /// Another image, or one of a profile before bit 60, asks nothing about
    /// the stubs of an AArch64 PE image, so its log records nothing.
    #[test]
    fn only_bit_60_gives_an_arm64_stub_its_float_arguments() {
        let current = super::super::profile::current();
        let before = super::super::profile::before_outputs_025();
        assert!(current.has_outputs_025_later() && !before.has_outputs_025_later());
        assert!(Pe32ImportThunks::for_profile(before, "pe", "aarch64", &Thunks).is_none());
        for (format, architecture) in [
            ("pe", "x86_64"),
            ("pe", "i386"),
            ("pe", "arm"),
            ("elf", "aarch64"),
            ("macho", "aarch64"),
        ] {
            assert!(
                Pe32ImportThunks::for_profile(current, format, architecture, &Thunks).is_none(),
                "{format} {architecture}"
            );
        }
        let names = Pe32ImportThunks::for_profile(current, "pe", "aarch64", &Thunks).unwrap();
        let stub = Callee::Address(0x401040);
        assert_eq!(names.name(0x401040).as_deref(), Some("CloseHandle"));
        assert_eq!(names.start(0x401040), Some(Start::Function));
        assert_eq!(names.fixed_prototype(&stub, None).unwrap().row, 9);
        assert_eq!(names.prototype(&stub).unwrap().row, 7);
        assert_eq!(
            names.fixed_prototype(&Callee::Address(0x401050), None),
            None
        );
        // A PE32 thunk keeps the question it always asked.
        let row = super::super::profile::pe_i386_import_thunks();
        let names = Pe32ImportThunks::for_profile(row, "pe", "i386", &Thunks).unwrap();
        assert_eq!(names.fixed_prototype(&stub, None), None);
    }

    #[test]
    fn only_row_84_names_a_pe32_thunk_with_its_import_and_prototype() {
        let row = super::super::profile::pe_i386_import_thunks();
        let named = |profile, inner| Pe32ImportThunks::for_profile(profile, "pe", "i386", inner);
        assert!(named(row, &Thunks).is_some());
        for earlier in [
            super::super::profile::i386_abi(),
            super::super::profile::system_float_values(),
            super::super::profile::native(),
        ] {
            assert!(named(earlier, &Thunks).is_none());
        }
        let names = named(row, &Thunks).unwrap();
        assert_eq!(names.name(0x401040).as_deref(), Some("CloseHandle"));
        assert_eq!(names.start(0x401040), Some(Start::Function));
        assert_eq!(
            names.prototype(&Callee::Address(0x401040)),
            Some(Prototype {
                parameters: 1,
                variadic: false,
                row: 7,
            })
        );
        assert_eq!(names.name(0x401050).as_deref(), Some("WS2_32_ordinal_115"));
        assert_eq!(names.prototype(&Callee::Address(0x401050)), None);
        // An ELF i386 graph has the names under the 0.2.5 outputs, without
        // the declaration. Each graph is asked with the row it is given: the
        // dispatcher's has the passes of every image. The graph is one jump
        // through a slot.
        use super::super::profile::{before_outputs_025, current, for_graph};
        let body = |format: &str, architecture: &str| {
            use super::super::system_float_values_tests::graph;
            let jump = &[0xff, 0x25, 0x64, 0x20, 0x40, 0][..];
            graph(format, architecture, 0x401000, &[(&[jump][..], &[])])
        };
        for (format, architecture) in [("elf", "x86_64"), ("macho", "i386")] {
            let other = body(format, architecture);
            let row = for_graph(current(), &other);
            assert!(
                Pe32ImportThunks::for_graph(&other, row, &Thunks).is_none(),
                "{format} {architecture}"
            );
        }
        let elf = body("elf", "i386");
        let before = for_graph(before_outputs_025(), &elf);
        assert!(Pe32ImportThunks::for_graph(&elf, before, &Thunks).is_none());
        let row_025 = for_graph(current(), &elf);
        let stubs = Pe32ImportThunks::for_graph(&elf, row_025, &Thunks).unwrap();
        assert_eq!(stubs.name(0x401040).as_deref(), Some("CloseHandle"));
        assert_eq!(stubs.prototype(&Callee::Address(0x401040)), None);
        // A 64-bit PowerPC graph has the declaration too, unless the image
        // defines the symbol of the stub's slot itself.
        let mut power = body("elf", crate::power::PPC64LE_ARCHITECTURE);
        power.blocks[0].instructions[0].flow = "branch".into();
        let declared = |graph: &FunctionGraph| {
            let row = for_graph(current(), graph);
            let stubs = Pe32ImportThunks::for_graph(graph, row, &Thunks).unwrap();
            assert_eq!(stubs.name(0x401040).as_deref(), Some("CloseHandle"));
            stubs.prototype(&Callee::Address(0x401040)).is_some()
        };
        assert!(declared(&power));
        power.warnings.push(
            "plt export: stub 0x401040 jumps through slot 0x402064, bound to the symbol \
             CloseHandle, which this image defines at 0x401200"
                .to_owned(),
        );
        assert!(!declared(&power));
        // Another address, and a source without thunks, name nothing.
        assert_eq!(names.name(0x401000), None);
        assert_eq!(names.start(0x401000), None);
        let none = named(row, &NoCallees).unwrap();
        assert_eq!(none.name(0x401040), None);
    }
}
