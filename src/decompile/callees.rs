//! Names and declared prototypes of call targets, read from the tables of
//! the pinned binary.
//!
//! Every name here is an observed table entry or follows from one by a
//! decoded instruction:
//! - ELF `.symtab` / `.dynsym` function symbols and Mach-O defined symbols
//!   name function starts; Go's pclntab names every Go function.
//! - PE exports name the exported entry points.
//! - An ELF relocation, a PE import table entry or the Mach-O indirect
//!   symbol table names an import slot.
//! - A stub whose first instruction jumps through a named import slot (an
//!   ELF PLT entry, a PE import thunk) and a Mach-O `__stubs` /
//!   `__auth_stubs` entry bound by the indirect symbol table take the
//!   imported name. The jump is decoded; nothing about the stub is assumed.
//!
//! - A jump (`jmp rel32`) to a named start takes that start's name, through
//!   chains of such jumps; an MSVC delay-load thunk (`lea rax, [row];
//!   jmp <tail merge>`) takes the name of the delay-load import whose row
//!   it loads, once the tail merge is decoded as that module's.
//!
//! Some names are inferred, and are answered separately
//! (`CalleeSource::inferred_name`, with `CalleeSource::name_evidence`): a
//! function a PE vtable slot holds is called `<class>::vfunc_<slot>` (see
//! [`find_vtables`]); the table and the slot are observed, that the table
//! is a vtable is not. `main` follows from `__libc_start_main`'s argument.
//! Statically linked run-time routines are named from their code by the
//! rules of `crate::libid`.
//!
//! Prototypes come from the embedded prototype database and are only used
//! for library calls: imports, their stubs, and the exports of a PE image.
//!
//! The answers are a function of the binary and of this module's version
//! and the prototype database alone, so [`source_digest`] names them for a
//! cache key.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex, OnceLock},
};

use sha2::{Digest, Sha256};

use crate::{
    image::{Image, OwnedSnapshot, input::CaptureReader},
    nav_format::{self, Source, ViewOrigin},
};

use super::abi::{AbiId, AssignStatus, Assignment, Place};
use super::calls::{self, Callee, CalleeSource, ObjcArcRegister, Prototype};
use super::darwin_stack_check;
use super::id_hash::InputMap;
use super::protos::{self, Family};
use super::void_callees::{Left, NoResult};

/// Names the name sources and their rules. A change to either is a new
/// version, and a new digest. v4 was taken by three separate batch 5
/// tracks (RTTI vtable names, argument reads, Go names and Mach-O stubs);
/// v5 is their combination, so a store written by any one track's build
/// is not served as the combined build's output. v6 (unreleased with
/// profile 36): a CFG dispatch is named by the target its register holds
/// when a table names it, an ordinal import of a dotted library is one
/// identifier, a function's own name is printed above its definition, and
/// Mach-O thread-local variable descriptors name their thunk slot. v7
/// (unreleased with profile 36): chains of jumps to import thunks and
/// exports, MSVC delay-load thunks, run-time routines identified from
/// their code (`crate::libid`, inferred), calls through an imported
/// function-pointer variable, and a function's own table name in its
/// definition. Archived profiles keep this v7 digest; an opt-in semantic
/// profile uses v11 for fixed signatures and their explicit evidence labels
/// on observed libobjc ARC and Darwin libSystem imports.
pub const CALLEE_NAMES_VERSION: &str = "callee-names-v7";
const ARC_CONTRACT_NAMES_VERSION: &str = "callee-names-v11";
/// Symbol rows read in all.
const MAX_SYMBOL_ROWS: usize = 1_000_000;
/// Name text kept from the symbol tables in all.
const MAX_SYMBOL_TEXT: usize = 64 * 1024 * 1024;
/// Mach-O stubs and pointers read in all.
const MAX_BINDINGS: usize = 1_000_000;
/// PE exports read.
const MAX_EXPORTS: usize = 65_536;
/// Executable bytes scanned for import thunks in all.
const MAX_THUNK_SCAN_BYTES: usize = 64 * 1024 * 1024;
/// Bytes the image reads at once, its bound on one code read.
const SCAN_WINDOW: usize = 64 * 1024;
/// Bytes consecutive windows share: longer than any pattern looked for.
const WINDOW_OVERLAP: usize = 32;
/// Images whose names one process keeps.
const MAX_CACHED_IMAGES: usize = 8;
/// Longest printed name.
pub(crate) const MAX_NAME_BYTES: usize = 160;

/// Digest of everything that decides the answers besides the binary: this
/// module's version and the prototype database.
pub fn source_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(CALLEE_NAMES_VERSION.as_bytes());
        hasher.update([0]);
        hasher.update(protos::PROTO_DB_DIGEST.as_bytes());
        format!("sha256:{:x}", hasher.finalize())
    })
}

fn arc_contract_source_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(ARC_CONTRACT_NAMES_VERSION.as_bytes());
        hasher.update([0]);
        hasher.update(protos::PROTO_DB_DIGEST.as_bytes());
        format!("sha256:{:x}", hasher.finalize())
    })
}

/// The evidence requested by each semantic layer is part of the cache
/// identity. Only bit 77 reads spelling, collisions and section ownership
/// for a named function value; bit 85 asks a Thumb callee's argument reads
/// of its lift under the Thumb coprocessor layer
/// (`callee_reads::thumb_coprocessor_reads`); and only bit 110 asks which
/// function row's jumps enter an unwind part
/// (`CalleeSource::unwind_entry_with`).
pub(crate) fn source_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_stack_store_coverage(profile);
    let Some(semantic) = super::profile::profile(profile) else {
        return digest;
    };
    let coverage = semantic.has_stack_store_coverage();
    let evidence = semantic.has_x64_call_evidence();
    let code_addresses = semantic.has_code_addresses();
    // Bits 91 and 92 read the calls a result register reaches from the
    // callers' evidence (`return_uses::UnreadView`): a log recorded
    // without them does not answer a profile with them, nor the reverse.
    let float_calls = semantic.has_float_result_calls();
    let pair_calls = semantic.has_pair_result_calls();
    let thumb_coprocessors = semantic.has_thumb_coprocessors();
    let owners = semantic.has_unwind_owners();
    let pointers = semantic.has_call_pointers();
    let widths = semantic.has_call_widths();
    let arm_calls = semantic.has_arm_call_arguments();
    let arm_output = arm32_output_profile(semantic);
    let zeroes = semantic.has_pe_zeroed_arguments();
    let slots = semantic.has_string_slots();
    let plt_arguments = semantic.has_plt_arguments();
    let i386_stack = semantic.has_elf_i386_stack_words();
    // Bit 108 asks `CalleeSource::caller_structs`.
    let structs = semantic.has_caller_structs();
    // Bit 95 asks `CalleeSource::caller_widths`.
    let extended = semantic.has_arm32_caller_widths();
    // Bit 96 asks `CalleeSource::forwarded_pointers`.
    let forwarded = semantic.has_forwarded_pointers();
    // Bit 98 asks `CalleeSource::itanium_name`.
    let itanium = semantic.has_itanium_names();
    // Bit 60 asks `CalleeSource::fixed_prototype` where the row shows XMM
    // values.
    let fixed = semantic.has_win64_declared_floats();
    // Bit 60 asks `CalleeSource::pe32_import_thunk` of ARM32 images.
    let arm_stubs = semantic.names_arm32_import_stubs();
    // Bit 88: a question that 0.2.7 is the first to ask, whichever layer of it
    // does, is not answered by a log recorded without the bit.
    let outputs = semantic.has_outputs_027();
    if !coverage
        && !evidence
        && !code_addresses
        && !thumb_coprocessors
        && !float_calls
        && !pair_calls
        && !owners
        && !pointers
        && !widths
        && !zeroes
        && !slots
        && !plt_arguments
        && !i386_stack
        && !structs
        && !extended
        && !forwarded
        && !itanium
        && !fixed
        && !arm_stubs
        && !outputs
    {
        return digest;
    }
    type Digests = HashMap<(&'static str, [bool; 22]), &'static str>;
    static DIGESTS: OnceLock<Mutex<Digests>> = OnceLock::new();
    let mut digests = DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests
        .entry((
            digest,
            [
                coverage,
                evidence,
                code_addresses,
                thumb_coprocessors,
                float_calls,
                pair_calls,
                owners,
                pointers,
                widths,
                arm_calls,
                zeroes,
                slots,
                plt_arguments,
                i386_stack,
                arm_output,
                structs,
                extended,
                forwarded,
                itanium,
                fixed,
                arm_stubs,
                outputs,
            ],
        ))
        .or_insert_with(|| {
            let mut value = digest.to_owned();
            for (enabled, suffix) in [
                (coverage, "\0stack-store-coverage/v1"),
                (evidence, "\0x64-call-evidence/v1"),
                (code_addresses, "\0function-value-names/v1"),
                (thumb_coprocessors, "\0thumb-coprocessor-reads/v1"),
                (float_calls, "\0float-result-calls/v1"),
                (pair_calls, "\0pair-result-calls/v1"),
                (owners, "\0unwind-branch-owners/v1"),
                (pointers, "\0call-pointers/v1"),
                (widths, "\0call-widths/v1"),
                (arm_calls, "\0arm-call-arguments/v1"),
                (zeroes, "\0pe-zeroed-arguments/v1"),
                (slots, "\0string-slots/v1"),
                (plt_arguments, "\0elf-plt-arguments/v1"),
                (i386_stack, "\0elf-i386-stack-entry/v1"),
                (arm_output, "\0arm32-output-layout/v1"),
                (structs, "\0caller-structs/v1"),
                (extended, "\0arm32-caller-widths/v1"),
                (forwarded, "\0forwarded-pointers/v1"),
                // v2: a name's decoded spelling is one table spelling's
                // in the image, by a tag where it has to be
                // (`ItaniumCensus`), and has words for `*`, `&`, `&&`, a
                // negative literal and a `const` member function. v3: no
                // spelling is a name of the printer's own
                // (`printer_names`), and a name the image's bound left
                // mangled is an answer. v4: such a name is no answer
                // again (it changes nothing of a function's text, status
                // or unknowns), and a name asked about by two printed
                // forms is recorded for each. v5: the symbol of a PLT
                // stub or of an import transfer takes the name of its
                // definition or slot, also where the released profiles
                // print that decoded or the table holds another symbol
                // spelled alike. v6: a released name another table
                // spelling prints or is prints its decoded or tagged
                // spelling, a symbol named from elsewhere prints what
                // the header of its definition prints, one the tables
                // hold another name for at its address prints its own
                // name where that is its alone, and a PLT stub has a
                // name of its own. The bit is not released: v1 to v5
                // were never in a published build.
                (itanium, "\0itanium-names/v6"),
                (fixed, "\0win64-fixed-prototypes/v1"),
                (arm_stubs, "\0arm32-import-stubs/v1"),
                (outputs, "\0outputs-027/v1"),
            ] {
                if enabled {
                    let mut hasher = Sha256::new();
                    hasher.update(value.as_bytes());
                    hasher.update(suffix.as_bytes());
                    value = format!("sha256:{:x}", hasher.finalize());
                }
            }
            Box::leak(value.into_boxed_str())
        })
}

fn source_digest_before_stack_store_coverage(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_arm32_tail_entries(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_arm32_tail_entries)
    {
        return digest;
    }
    static ARM32_TAIL_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = ARM32_TAIL_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0arm32-tail-entries/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

fn source_digest_before_arm32_tail_entries(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_floats_and_saves(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_floats_and_saves)
    {
        return digest;
    }
    // The floats-and-saves layer also asks which XMM argument registers a
    // callee reads (`CalleeSource::float_argument_reads`) and which XMM
    // registers a function's unwind codes save
    // (`CalleeSource::saved_vector_registers`).
    static FLOATS_AND_SAVES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = FLOATS_AND_SAVES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0floats-and-saves/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the floats-and-saves layer: the
/// current-signature-reads layer's sources and those before it.
fn source_digest_before_floats_and_saves(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_current_signature_reads(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_current_signature_reads)
    {
        return digest;
    }
    // The current-signature-reads layer answers the callee-types layer's
    // question (`CalleeSource::body_signature`) from the callee's graph
    // under the sweep plan's own analyzer (`Current` for one-function
    // commands) instead of the pinned analyzer's.
    static CURRENT_READS_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = CURRENT_READS_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0current-signature-reads/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the current-signature-reads layer: the
/// call-boundaries layer's sources and those before it.
fn source_digest_before_current_signature_reads(
    profile: super::profile::ProfileId,
) -> &'static str {
    let digest = source_digest_before_call_boundaries(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_call_boundaries)
    {
        return digest;
    }
    // The call-boundaries layer also asks whether a loader table exports a
    // function (`CalleeSource::exported_entry`) and which stack parameters
    // a callee reads (`CalleeSource::stack_argument_reads`).
    static CALL_BOUNDARIES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = CALL_BOUNDARIES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0call-boundaries/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the call-boundaries layer: the unwind-parts layer's
/// sources and those before it.
fn source_digest_before_call_boundaries(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_unwind_parts(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_unwind_parts)
    {
        return digest;
    }
    // The unwind-parts layer also asks what the unwind tables say about a
    // function's start and about the row a part continues in
    // (`CalleeSource::unwind_entry`, `CalleeSource::unwind_owner`).
    static UNWIND_PARTS_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = UNWIND_PARTS_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0unwind-parts/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the unwind-parts layer: the called-starts layer's
/// sources and those before it.
fn source_digest_before_unwind_parts(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_called_starts(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_called_starts)
    {
        return digest;
    }
    // The called-starts layer also asks whether a direct call of the image
    // enters a start (`CalleeSource::called_start`).
    static CALLED_STARTS_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = CALLED_STARTS_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0called-starts/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the called-starts layer: the source-structure layer's
/// sources and those before it.
fn source_digest_before_called_starts(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_source_structure(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_source_structure)
    {
        return digest;
    }
    // The source-structure layer also asks whether a caller that returns a
    // function's result hands it to callers that ignore it
    // (`CalleeSource::unread_result_handed_on`).
    static SOURCE_STRUCTURE_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = SOURCE_STRUCTURE_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0source-structure/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the source-structure layer: the valid-C layer's
/// sources and those before it. A profile with the source-structure layer
/// alone over mixed Boolean-arithmetic (a plan made before the layers were
/// merged) gets the digest the layer gave it then.
fn source_digest_before_source_structure(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_valid_c(profile);
    if !super::profile::profile(profile).is_some_and(super::profile::SemanticProfile::has_valid_c) {
        return digest;
    }
    // The valid-C layer also asks whether a callee's own body is closed
    // (`CalleeSource::closed_argument_reads`).
    static VALID_C_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = VALID_C_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0valid-c/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the valid-C layer: the pair-results layer's sources
/// and those before it. A profile with the valid-C layer and without pair
/// results (a valid-C plan made before the two layers were merged) gets the
/// digest the valid-C layer gave it then.
fn source_digest_before_valid_c(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_pair_results(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_pair_results)
    {
        return digest;
    }
    // The pair-results layer also asks the image whether a callee's second
    // integer return register is returned.
    static PAIR_RESULTS_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = PAIR_RESULTS_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0pair-results/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the pair-results layer: the return-types layer's
/// sources and those before it.
fn source_digest_before_pair_results(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_return_types(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_return_types)
    {
        return digest;
    }
    // The return-types layer also reads the image's callers
    // (`CalleeSource::unread_result`).
    static RETURN_TYPES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = RETURN_TYPES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0return-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the return-types layer: the names layer's sources and
/// those before it.
fn source_digest_before_return_types(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_names(profile);
    if !super::profile::profile(profile).is_some_and(super::profile::SemanticProfile::has_names) {
        return digest;
    }
    // The names layer also asks what the image holds at an address
    // (`CalleeSource::address_name`, `super::names`).
    static NAMES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = NAMES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0names/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the names layer: the callee-types layer's and those
/// before it.
fn source_digest_before_names(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_callee_types(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_callee_types)
    {
        return digest;
    }
    // The callee-types layer also reads the text of the image's own
    // callees (`CalleeSource::body_signature`).
    static CALLEE_TYPES_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = CALLEE_TYPES_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0callee-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the callee-types layer: the sources of the
/// readable-structure layer and those before it.
fn source_digest_before_callee_types(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_structure(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_readable_structure)
    {
        return digest;
    }
    // The readable-structure layer also reads the image's function starts
    // (`CalleeSource::function_start`) and its log-format strings.
    static STRUCTURE_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> =
        OnceLock::new();
    let mut digests = STRUCTURE_DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\x00readable-structure/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before the readable-structure layer: the names, strings,
/// data names, library types and resource notes of the profiles that read
/// them.
fn source_digest_before_structure(profile: super::profile::ProfileId) -> &'static str {
    let digest = source_digest_before_resources(profile);
    if super::profile::base_profile_id(profile) == super::profile::PE_I386_IMPORT_THUNKS_PROFILE {
        return pe32_thunk_digest(digest);
    }
    if super::profile::base_profile_id(profile) != super::profile::PE_RESOURCE_CALLS_PROFILE {
        return digest;
    }
    // Row 82 also asks for the image's resources (`resource_calls`).
    static RESOURCE_DIGESTS: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
    let mut digests = RESOURCE_DIGESTS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some((_, derived)) = digests.iter().find(|(base, _)| *base == digest) {
        return derived;
    }
    let mut hasher = Sha256::new();
    hasher.update(digest.as_bytes());
    hasher.update(b"\0pe-resource-calls/v1");
    // At most one per base digest, of which there are four.
    let derived: &'static str = Box::leak(format!("sha256:{:x}", hasher.finalize()).into());
    digests.push((digest, derived));
    derived
}

/// Row 84 also names the PE32 i386 import thunks a direct call reaches
/// (`CalleeSource::pe32_import_thunk`).
fn pe32_thunk_digest(digest: &'static str) -> &'static str {
    static DIGESTS: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
    let mut digests = DIGESTS.lock().unwrap_or_else(|error| error.into_inner());
    if let Some((_, derived)) = digests.iter().find(|(base, _)| *base == digest) {
        return derived;
    }
    let mut hasher = Sha256::new();
    hasher.update(digest.as_bytes());
    hasher.update([0]);
    hasher.update(b"pe32-import-thunks/v1");
    let derived: &'static str = Box::leak(format!("sha256:{:x}", hasher.finalize()).into());
    digests.push((digest, derived));
    derived
}

/// The digest before resource notes: the names, and the strings,
/// data names and library types of the profiles that read them.
fn source_digest_before_resources(profile: super::profile::ProfileId) -> &'static str {
    let base = literal_source_digest_for_profile(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_library_types)
    {
        return base;
    }
    static DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = DIGESTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    digests.entry(base).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(base.as_bytes());
        hasher.update(b"\0library-types/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

/// The digest before library types: the names, and for a constant-literal
/// profile the strings and data names `literals` reads.
fn literal_source_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let digest = names_digest_for_profile(profile);
    if !super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::renders_constant_literals)
    {
        return digest;
    }
    // The strings and data names `literals` reads decide its text too.
    static LITERAL_DIGESTS: OnceLock<Mutex<HashMap<&'static str, &'static str>>> = OnceLock::new();
    let mut digests = LITERAL_DIGESTS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *digests.entry(digest).or_insert_with(|| {
        let mut hasher = Sha256::new();
        hasher.update(digest.as_bytes());
        hasher.update(b"\0constant-literals/v1");
        Box::leak(format!("sha256:{:x}", hasher.finalize()).into_boxed_str())
    })
}

fn names_digest_for_profile(profile: super::profile::ProfileId) -> &'static str {
    let base = if super::profile::profile(profile)
        .is_some_and(super::profile::SemanticProfile::has_objc_arc_contracts)
    {
        arc_contract_source_digest()
    } else {
        source_digest()
    };
    if !super::profile::uses_darwin_stack_check_sources(profile) {
        return base;
    }
    static LEGACY_DIGEST: OnceLock<String> = OnceLock::new();
    static ARC_DIGEST: OnceLock<String> = OnceLock::new();
    let slot = if base == source_digest() {
        &LEGACY_DIGEST
    } else {
        &ARC_DIGEST
    };
    slot.get_or_init(|| {
        let mut hasher = Sha256::new();
        hasher.update(base.as_bytes());
        hasher.update(b"\0darwin-arm64-stack-check/v2");
        format!("sha256:{:x}", hasher.finalize())
    })
}

/// Where a name was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NameSource {
    /// Go's runtime function table.
    GoRuntime,
    /// A defined symbol with external binding.
    Symbol,
    /// A PE export.
    Export,
    /// A routine the PE load configuration directory points to.
    LoadConfig,
    /// A defined symbol with local binding.
    LocalSymbol,
    /// A stub that jumps through a named import slot, or a Mach-O stub the
    /// indirect symbol table binds.
    ImportStub,
    /// An import slot.
    ImportSlot,
    /// Objective-C metadata: a method IMP (`-[Class sel]`) or an
    /// `objc_msgSend$sel` stub (see `crate::objc`); or Swift metadata: a
    /// type metadata access function or the entry point (`crate::swift`).
    ObjcMetadata,
    /// A statically linked run-time routine identified from its code by a
    /// rule of `crate::libid` (MSVC start-up and exit registration, sized
    /// `operator delete`, the UCRT's inline printf wrappers, GCC's
    /// `crtstuff` routines). Inferred: it labels the function only, and the
    /// rule is kept as its evidence.
    Identified,
    /// A start whose first instruction is `jmp rel32` to a named start (an
    /// import thunk, an export, or another such jump): it takes the name
    /// of what it reaches. The jump is decoded; that the start is only a
    /// thunk is not, so a routine identified from its code by
    /// `crate::libid` keeps its own name (MSVC's sized `operator delete`
    /// is one jump to the unsized one, which jumps to `free`).
    JumpThunk,
    /// A slot of a PE virtual function table (see [`vtable_slots`]): the
    /// table and the slot are observed data, that the table is a vtable is
    /// inferred. The weakest source; it names a call target only and never
    /// makes the address a function start for tail-call decisions.
    VtableSlot,
    /// `main` inferred from the argument an ELF entry point hands to
    /// `__libc_start_main`. Like a vtable slot, it labels the function
    /// only.
    EntryArgument,
}

impl NameSource {
    /// A name the image's code suggests rather than one a table states.
    fn inferred(self) -> bool {
        matches!(
            self,
            NameSource::VtableSlot | NameSource::EntryArgument | NameSource::Identified
        )
    }

    /// Whether the name is the function's own, read from a table that
    /// names it (a symbol, an export, Go's function table, Objective-C
    /// metadata, the load configuration), rather than the name of what a
    /// stub forwards to or one inferred from code.
    fn defines(self) -> bool {
        matches!(
            self,
            NameSource::GoRuntime
                | NameSource::Symbol
                | NameSource::Export
                | NameSource::LoadConfig
                | NameSource::LocalSymbol
                | NameSource::ObjcMetadata
        )
    }
}

#[derive(Debug, Clone)]
struct Entry {
    /// The name as printed, then the table spelling for non-Go prototype
    /// and fragment checks (Go entries use their display name and leave
    /// that empty): one allocation for both, in an entry of 40 bytes. An
    /// image names tens of thousands of call targets.
    text: Box<str>,
    /// Where the printed name ends in `text`.
    split: u32,
    library: Option<Box<str>>,
    source: NameSource,
    /// An unambiguous sized ELF i386 definition (`Builder::elf_i386_entries`).
    elf_i386_entry: bool,
}

impl Entry {
    /// The library and symbol of the import this entry reaches, where the
    /// tables name the library.
    fn bound_import(&self) -> Option<(&str, &str)> {
        matches!(
            self.source,
            NameSource::ImportStub | NameSource::ImportSlot | NameSource::JumpThunk
        )
        .then(|| self.library.as_deref().map(|library| (library, self.raw())))?
    }

    fn new(name: &str, raw: &str, library: Option<Box<str>>, source: NameSource) -> Self {
        let mut text = String::with_capacity(name.len() + raw.len());
        text.push_str(name);
        text.push_str(raw);
        Self {
            text: text.into_boxed_str(),
            split: u32::try_from(name.len()).expect("a callee name is shorter than 4 GiB"),
            library,
            source,
            elf_i386_entry: false,
        }
    }

    /// The name as printed.
    fn name(&self) -> &str {
        &self.text[..self.split as usize]
    }

    /// The table spelling, empty for a Go entry.
    fn raw(&self) -> &str {
        &self.text[self.split as usize..]
    }
}

/// What the prototype tables declare for one import of a PE image, or, as
/// to [`Self::fixed`], of an x86-64 ELF or Mach-O image.
#[derive(Debug, Clone, Copy)]
struct ImportRow {
    /// [`CalleeNames::prototype_for`].
    prototype: Option<Prototype>,
    /// The declaration that fixes the place of every parameter, and whether
    /// one of them is in an XMM register (`calls::x64::fixed`).
    fixed: Option<(Prototype, bool)>,
}

/// The most rows [`ImportRows`] holds. An import past them is looked up
/// each time it is asked about.
const MAX_IMPORT_ROWS: usize = 1 << 14;

/// The rows of the imports asked about so far, by library and symbol: every
/// call of an import asks several times. A row depends on its key and the
/// image's format and architecture alone, so the order of the questions
/// changes no answer.
#[derive(Debug, Default)]
struct ImportRows {
    libraries: InputMap<Box<str>, InputMap<Box<str>, ImportRow>>,
    held: usize,
}

impl ImportRows {
    fn insert(&mut self, library: &str, symbol: &str, row: ImportRow) {
        // The tables have no name longer than the first bound.
        if symbol.len().max(library.len()) <= protos::MAX_SYMBOL_BYTES
            && self.held < MAX_IMPORT_ROWS
        {
            let symbols = self.libraries.entry(library.into()).or_default();
            symbols.insert(symbol.into(), row);
            self.held += 1;
        }
    }
}

/// What the names in one image say returns nothing, each list ascending.
#[derive(Debug, Default)]
struct VoidNames {
    /// Imports, exports of Windows libraries, and `operator delete`: a name of
    /// one of these is that of the declared function
    /// (`CalleeSource::declared_void`).
    functions: Vec<u64>,
    slots: Vec<u64>,
    /// Imports that the headers of a runtime declare so
    /// (`CalleeSource::runtime_void`), and their slots.
    runtime: Vec<u64>,
    runtime_slots: Vec<u64>,
    /// Functions of the image that have the name of a library function. It can
    /// be another function: many programs have an `error` that returns a
    /// number.
    own: Vec<u64>,
}

/// The names of one image's call targets.
#[derive(Debug, Default)]
pub struct CalleeNames {
    format: String,
    architecture: String,
    /// The image is a linked ARM ELF that declares the hard-float AAPCS32
    /// (`Image::arm32_vfp_arguments`).
    arm32_vfp_arguments: bool,
    /// The image is one that says it passes numbers in the core registers
    /// (`Image::arm32_float_abi`).
    arm32_core_numbers: bool,
    /// Verified on the same image as the VFP declaration. A later
    /// callee-body lookup need not be able to reopen the snapshot.
    arm32_output_layout: bool,
    /// What zword gave the laid-out image of a PlayStation Vita module
    /// (`CalleeSource::names_globals`).
    vita: Option<Arc<crate::vita::layout::Given>>,
    /// The separate symbol reader lost access to the opened i386 image.
    /// A malformed or unsupported table is an ordinary negative answer.
    elf_i386_symbols_unavailable: bool,
    functions: InputMap<u64, Entry>,
    /// Selected definitions whose printed identifier is the exact table
    /// spelling and has just one address. Sorted for value lookups.
    exact_starts: Vec<u64>,
    /// Exact ELF function exports naming fixed table candidates, in address order.
    plt_declarations: Vec<u64>,
    plt_slots: Vec<(u64, u64)>,
    slots: InputMap<u64, Entry>,
    /// The system library behind a Mach-O stub that [`macho_stub_slot`] reads,
    /// where a contract of that library has its name. Outputs before those of
    /// 0.2.7 did not know it ([`plain_stubs`]), and `Entry::library` does not say
    /// it.
    plain_stub_libraries: InputMap<u64, Box<str>>,
    objc_arc_registers: InputMap<u64, ObjcArcRegister>,
    darwin_stack_checks: BTreeSet<u64>,
    /// Objective-C selector-reference slots and their selectors.
    objc_selectors: InputMap<u64, Box<str>>,
    /// Objective-C class- and super-reference slots and the class named.
    objc_classes: InputMap<u64, Box<str>>,
    /// A table was unreadable or a bound was reached: a missing name is
    /// then not evidence that the target has none.
    pub partial: bool,
    pub warnings: Vec<String>,
    /// What the image's own functions read of their argument registers,
    /// for a binary opened from a store (see `callee_reads`).
    reads: Option<super::callee_reads::StoredReads>,
    /// Bits 123 and 124. Only the resolved ABI masks survive the bounded
    /// code walk.
    call_evidence: OnceLock<super::return_uses::call_pointers::Answers>,
    /// The same with the forwarded pointer types (bit 96), made only when
    /// that layer asks; its masks are those of `call_evidence`, which then
    /// answers from it.
    forwarded_evidence: OnceLock<super::return_uses::call_pointers::Answers>,
    /// Bits 116 and 117: the same of ARM32 and AArch64 code, for the
    /// functions asked so far: for the sweep plans of an earlier analyzer,
    /// and for every other question (`callee_reads::analyzes_as_current`).
    arm_evidence: [super::return_uses::call_pointers::arm::Cache; 2],
    /// The bytes of the image's read-only string sections, for
    /// `CalleeSource::string_at`.
    strings: StringSections,
    /// The image's log-format string sections (Mach-O `__oslogstring`),
    /// for the readable-structure layer's literals only.
    log_strings: StringSections,
    /// Data objects symbol tables name, by address.
    data: InputMap<u64, Box<str>>,
    /// The addresses of `data` (and the slots of `data_slots`) whose
    /// printed name is a mangled Itanium name that printing cut or changed
    /// (`itanium_changed`), ascending: such a name is not decoded
    /// (`CalleeSource::itanium_name`).
    itanium_data_changed: Vec<u64>,
    itanium_data_slots_changed: Vec<u64>,
    /// Bit 98: which names of the tables print their decoded spelling,
    /// read once, when the first is asked for ([`ItaniumCensus`]).
    itanium_census: OnceLock<ItaniumCensus>,
    /// Whether the tables print some mangled Itanium name decoded
    /// already (`Self::released_symbol`): read once.
    itanium_released: OnceLock<bool>,
    /// Read once, when the first is asked for.
    void_names: OnceLock<VoidNames>,
    /// Bit 98: the import slots of an ELF x86-64 image that are bound to
    /// a symbol the image itself defines, with the address of the
    /// definition and the symbol as the relocation spells it, by slot. No
    /// other table names such a slot.
    export_slots: Vec<(u64, u64, Box<str>)>,
    /// Bit 98: the mangled Itanium symbols of `export_slots` that the
    /// tables do not hold, because they print another table spelling at
    /// the address (`_ZNKSt13runtime_error4whatEv` where the tables kept
    /// `_ZNKSt11logic_error4whatEv`): the address and the symbol,
    /// ascending, at most [`ItaniumCensus::MAX_ALIASES`].
    itanium_aliases: Vec<(u64, Box<str>)>,
    /// Bit 98: the PLT stubs of an ELF x86-64 image and the slot each
    /// jumps through, by stub (`ItaniumCensus::stub_names`).
    plt_stubs: Vec<(u64, u64)>,
    /// The stubs of `plt_stubs` that lead to an export of the image, by the
    /// export: `(definition, stub)`, built on first use.
    own_stubs: OnceLock<Vec<(u64, u64)>>,
    /// Another ELF image: its import slots and stubs that lead to an export
    /// of its own. They name nothing.
    own_exports: OwnExports,
    /// The store and binary the census of a stored image is kept in
    /// (`census_store`).
    census_store: Option<(PathBuf, String)>,
    /// The cache view of a dyld image, and the targets outside the image
    /// resolved through it so far.
    dyld: Option<DyldView>,
    dyld_resolved: Mutex<HashMap<u64, Option<String>>>,
    /// The declarations of the imports calls of a PE image asked about so
    /// far.
    import_rows: Mutex<ImportRows>,
    /// The `crate::libid` rule that named each identified routine.
    identified: InputMap<u64, &'static str>,
    /// MSVC delay-load tail-merge routines (see `Builder::pe_delay_thunks`):
    /// a jump to one with the address of a delay-load import's address
    /// table row in rax reaches that import.
    delay_merges: std::collections::HashSet<u64>,
    /// The address table rows of delay-load imports.
    delay_rows: std::collections::HashSet<u64>,
    /// Decoded delay-load thunks: entry to (tail merge, row).
    delay_thunks: InputMap<u64, (u64, u64)>,
    /// Control Flow Guard dispatch routines and thunks, and their slots, in
    /// an image whose load configuration names none (see
    /// `Builder::pe_guard_without_load_config`). Only semantic row 81 and
    /// later read them; earlier rows keep the names they printed.
    guard_dispatch_starts: BTreeSet<u64>,
    guard_dispatch_slots: BTreeSet<u64>,
    /// PE32 i386 import thunks (`Builder::pe32_thunks`). Only semantic row
    /// 84 reads them; earlier rows keep the names they printed.
    pe32_thunks: InputMap<u64, calls::Pe32ImportThunk>,
    /// Routines of the Microsoft x64 C runtime recognised from their code
    /// (`Builder::msvc_x64_helpers`). Only the use-types layer reads them
    /// (`CalleeSource::msvc_x64_helper`); the names every other profile
    /// prints stay as they were.
    msvc_x64_helpers: InputMap<u64, calls::MsvcX64Helper>,
    power_save_millicode: InputMap<u64, crate::power_ir::PowerSaveMillicode>,
    power_toc: Option<u64>,
    power_got: Option<(u64, Vec<u8>)>,
    /// Debug-info callee prototypes keyed by function entry address:
    /// `(int_param_slots, variadic, returns_void)`.
    dwarf_prototypes: InputMap<u64, CalleeSummary>,
    /// Ordered argument registers declared by debug info for each function
    /// entry address, used to disambiguate mixed integer/float signatures.
    dwarf_param_order: InputMap<u64, Vec<&'static str>>,
    /// Import slots of data objects (ELF `STT_OBJECT` imports): the slot
    /// holds the variable's address, so a call through the pointer the
    /// variable holds is a call through the variable.
    data_slots: InputMap<u64, Box<str>>,
    /// `(start, end)` of the data objects `data` names whose symbol gives a
    /// size, ascending: an address inside one is an offset into it
    /// (`literals`).
    data_extents: Vec<(u64, u64)>,
    /// PE exports at non-executable addresses (data the module exports),
    /// for `literals` only: `data_name` answers as it did before.
    data_exports: InputMap<u64, Box<str>>,
    /// The image's entry point and the reserved prototype row of its
    /// documented signature (`library_types::DRIVER_ENTRY_ROW`,
    /// `EFI_ENTRY_ROW`), read from the PE optional header: the entry
    /// address and the subsystem field are observed.
    entry_signature: Option<(u64, u32)>,
    /// The function a driver's `GsDriverEntry` calls with its own
    /// parameters (`forwarded_driver_entry`).
    forwarded_entry: Option<u64>,
    /// An x86-64 ELF image that does not show the GNU C library
    /// (`Image::elf_gnu_c_library`).
    other_c_library: bool,
    /// The store and binary of a stored PE image, whose resources and
    /// linked `.mui` file `CalleeSource::resource_note` reads on first use.
    resources: Option<(PathBuf, String)>,
    resource_index: OnceLock<Option<super::resource_calls::ResourceIndex>>,
    /// The store and binary whose published function index gives the
    /// image's function starts (`CalleeSource::function_start`), read on
    /// first use.
    /// Function starts the image's runtime tables declare (PE exception
    /// directory rows that are no fragment, Mach-O `LC_FUNCTION_STARTS`),
    /// ascending: observed, for `CalleeSource::function_start`.
    runtime_starts: Vec<u64>,
    /// What the image holds at an address, for the names layer
    /// (`CalleeSource::address_name`).
    address_book: super::names::AddressBook,
    /// Mach-O `__got` slots and the import the loader binds each to
    /// (`LiteralSource::import_pointer`). Only the use-types layer reads
    /// them; earlier rows keep the text they printed.
    import_pointers: InputMap<u64, super::literals::ImportPointer>,
    /// The image's constant data (`LiteralSource::read_only_value`). Only
    /// the use-types layer reads it.
    constant_data: ConstantData,
    /// The cartridge of a Game Boy Advance image.
    gba_rom: Option<crate::gba_rom::RomReader>,
}

/// Bytes of constant data kept per image.
const MAX_CONSTANT_DATA_BYTES: usize = 4 * 1024 * 1024;

/// File bytes no run can find changed: sections of constants in a segment
/// mapped without write access that no fixup writes into
/// (`macho_layer_facts`), `(start, bytes)` ascending.
#[derive(Debug, Default)]
struct ConstantData {
    blocks: Vec<(u64, Vec<u8>)>,
    /// `[start, end)` of every segment of the image, ascending.
    image: Vec<(u64, u64)>,
}

impl ConstantData {
    /// The little-endian value of `bits` at `address`; none when it reads
    /// as an address of the image (see `LiteralSource::read_only_value`).
    fn value(&self, address: u64, bits: u16) -> Option<u128> {
        let bytes = match bits {
            8 => 1,
            16 => 2,
            32 => 4,
            64 => 8,
            _ => return None,
        };
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, block) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        let read = block.get(at..at.checked_add(bytes)?)?;
        let mut word = [0_u8; 8];
        word[..bytes].copy_from_slice(read);
        let value = u64::from_le_bytes(word);
        let mapped = value >= super::literals::MIN_ADDRESS
            && self
                .image
                .partition_point(|&(start, _)| start <= value)
                .checked_sub(1)
                .is_some_and(|index| value < self.image[index].1);
        (!mapped).then_some(u128::from(value))
    }
}

/// The Mach-O facts the use-types layer reads: the `__got` slots dyld
/// binds to an import, and the image's constant data.
///
/// A `__got` entry (a section of non-lazy symbol pointers in `__DATA` or
/// `__DATA_CONST`) the fixups bind, unauthenticated and with no addend, to
/// a named import holds that symbol's address once dyld has applied the
/// fixups, which is before any code of the image runs. A lazy pointer is
/// not one (it holds its stub helper until the first call), nor is an
/// authenticated pointer (it holds a signed address).
///
/// Constant data is a `__TEXT` section of literals or constants (`__const`,
/// `__literal4`, `__literal8`, `__literal16`): the segment is mapped
/// without write access from the file, and no fixup may write into the
/// section. The fixups must be decoded completely (or the image declare
/// none), and an encrypted image's file bytes are not what runs.
fn macho_layer_facts(
    image: &Image,
) -> (InputMap<u64, super::literals::ImportPointer>, ConstantData) {
    use crate::macho_fixups::{FixupStatus, FixupTarget};
    let mut pointers = InputMap::default();
    let mut data = ConstantData::default();
    if image.info.encryption.is_some() {
        return (pointers, data);
    }
    let Some(fixups) = image.macho_fixups() else {
        return (pointers, data);
    };
    if !matches!(fixups.status, FixupStatus::Complete | FixupStatus::Absent) {
        return (pointers, data);
    }
    let range = |section: &crate::macho_fixups::FixupSection| {
        Some(section.address..section.address.checked_add(section.size)?)
    };
    // Section types (`flags & SECTION_TYPE`): regular, 4- and 8-byte
    // literals, non-lazy symbol pointers and 16-byte literals.
    const S_REGULAR: u32 = 0;
    const S_4BYTE_LITERALS: u32 = 3;
    const S_8BYTE_LITERALS: u32 = 4;
    const S_NON_LAZY_SYMBOL_POINTERS: u32 = 6;
    const S_16BYTE_LITERALS: u32 = 0xe;
    for section in &fixups.sections {
        if section.name != "__got"
            || section.flags & 0xff != S_NON_LAZY_SYMBOL_POINTERS
            || !matches!(section.segment.as_str(), "__DATA_CONST" | "__DATA")
        {
            continue;
        }
        let Some(range) = range(section) else {
            continue;
        };
        for fixup in fixups.overlapping(range.clone()) {
            let FixupTarget::Bind { import, addend: 0 } = fixup.target else {
                continue;
            };
            if fixup.width != 8
                || fixup.auth.is_some()
                || !range.contains(&fixup.location)
                || !(fixup.location - range.start).is_multiple_of(8)
            {
                continue;
            }
            let Some(import) = fixups.import(import).filter(|import| import.addend == 0) else {
                continue;
            };
            let Some(raw) = import.name.as_deref().filter(|raw| !raw.is_empty()) else {
                continue;
            };
            pointers.insert(
                fixup.location,
                super::literals::ImportPointer {
                    name: display_name(raw, "macho"),
                    raw: raw.to_owned(),
                    library: import.library.clone(),
                },
            );
        }
    }
    let mut kept = 0_usize;
    for section in &fixups.sections {
        if section.segment != "__TEXT"
            || !(section.name == "__const" || section.name.starts_with("__literal"))
            || !matches!(
                section.flags & 0xff,
                S_REGULAR | S_4BYTE_LITERALS | S_8BYTE_LITERALS | S_16BYTE_LITERALS
            )
        {
            continue;
        }
        let (Some(range), Ok(size)) = (range(section), usize::try_from(section.size)) else {
            continue;
        };
        // The segment that maps the whole section from the file.
        let backed = image.info.segments.iter().any(|segment| {
            segment.readable
                && !segment.writable
                && segment.address <= range.start
                && segment
                    .address
                    .checked_add(segment.file_size.min(segment.memory_size))
                    .is_some_and(|end| range.end <= end)
        });
        if !backed
            || size == 0
            || kept.saturating_add(size) > MAX_CONSTANT_DATA_BYTES
            || fixups.overlapping(range.clone()).next().is_some()
        {
            continue;
        }
        // In the windows the image reads mapped bytes at once.
        let mut bytes = Vec::with_capacity(size);
        while bytes.len() < size {
            let want = (size - bytes.len()).min(crate::image::MAX_MAPPED_BYTE_READ);
            match image.read_mapped_bytes(range.start + bytes.len() as u64, want) {
                Ok(read) if read.bytes.len() == want => bytes.extend_from_slice(&read.bytes),
                _ => break,
            }
        }
        if bytes.len() == size {
            kept += size;
            data.blocks.push((range.start, bytes));
        }
    }
    data.blocks.sort_by_key(|block| block.0);
    if !data.blocks.is_empty() {
        data.image = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.memory_size > 0)
            .filter_map(|segment| {
                Some((
                    segment.address,
                    segment.address.checked_add(segment.memory_size)?,
                ))
            })
            .collect();
        data.image.sort_unstable();
    }
    (pointers, data)
}

/// Rows of the image's runtime function tables read for
/// `CalleeNames::runtime_starts`.
const MAX_RUNTIME_STARTS: usize = 1 << 20;

/// The function starts the image's runtime tables declare, ascending:
/// PE exception directory rows that are no chained fragment, and Mach-O
/// `LC_FUNCTION_STARTS`. An unreadable or truncated table gives what was
/// read.
fn runtime_starts(image: &Image) -> Vec<u64> {
    let Ok(Some(starts)) = image.runtime_function_starts(MAX_RUNTIME_STARTS) else {
        return Vec::new();
    };
    let mut starts: Vec<u64> = starts
        .entries
        .iter()
        .filter(|start| !start.fragment)
        .map(|start| start.address)
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// The entry signature a 64-bit PE image's subsystem declares: native (1)
/// for a kernel-mode driver's `DriverEntry`; EFI application, boot service
/// driver, runtime driver or ROM (10 to 13) for `EFI_IMAGE_ENTRY_POINT`.
fn entry_signature(image: &Image) -> Option<(u64, u32)> {
    if image.info.format != "pe"
        || !matches!(image.info.architecture.as_str(), "x86_64" | "aarch64")
    {
        return None;
    }
    let entry = image.info.entry?;
    let row = match image.pe_subsystem()? {
        1 => super::library_types::DRIVER_ENTRY_ROW,
        10..=13 => super::library_types::EFI_ENTRY_ROW,
        _ => return None,
    };
    Some((entry, row))
}

/// The driver's own `DriverEntry` behind the x86-64 `GsDriverEntry` the
/// WDK links as the image entry: the entry's bytes are exactly
///
/// ```text
/// mov [rsp+8], rbx; push rdi; sub rsp, 0x20; mov rbx, rdx; mov rdi, rcx
/// call <security cookie init>; mov rdx, rbx; mov rcx, rdi; call <target>
/// mov rbx, [rsp+0x30]; add rsp, 0x20; pop rdi; ret
/// ```
///
/// so `<target>` is called with the entry's own rcx and rdx (observed in
/// the decoded bytes; that the target is the driver's `DriverEntry` is the
/// WDK's convention).
fn forwarded_driver_entry(image: &Image, entry: u64) -> Option<u64> {
    const TEMPLATE: [Option<u8>; 41] = {
        let known: [u8; 41] = [
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xda, 0x48,
            0x8b, 0xf9, 0xe8, 0, 0, 0, 0, 0x48, 0x8b, 0xd3, 0x48, 0x8b, 0xcf, 0xe8, 0, 0, 0, 0,
            0x48, 0x8b, 0x5c, 0x24, 0x30, 0x48, 0x83, 0xc4, 0x20,
        ];
        let mut template = [None; 41];
        let mut index = 0;
        while index < 41 {
            if !matches!(index, 17..=20 | 28..=31) {
                template[index] = Some(known[index]);
            }
            index += 1;
        }
        template
    };
    let bytes = image.read_code(entry, 43).ok()?;
    if bytes.len() < 43
        || bytes[41..43] != [0x5f, 0xc3]
        || TEMPLATE
            .iter()
            .zip(&bytes)
            .any(|(want, byte)| want.is_some_and(|want| want != *byte))
    {
        return None;
    }
    let displacement = i32::from_le_bytes(bytes[28..32].try_into().ok()?);
    entry
        .checked_add(32)?
        .checked_add_signed(i64::from(displacement))
}

/// Whether a symbol row names a data object at an address a constant can
/// hold. An ELF `STT_TLS` symbol's value is an offset into the thread-local
/// template (ELF gABI, "Symbol Values"), not an address, so it names no
/// constant argument.
fn data_symbol(macho: bool, kind: &str, executable: bool) -> bool {
    if macho {
        kind == "section_defined" && !executable
    } else {
        kind == "object"
    }
}

/// Bytes of read-only string sections kept per image.
const MAX_STRING_SECTION_BYTES: usize = 8 * 1024 * 1024;
/// Data symbols kept per image.
const MAX_DATA_SYMBOLS: usize = 1 << 20;
/// Longest string, in characters, printed as a literal.
pub const MAX_LITERAL_CHARS: usize = 256;

/// The sections whose bytes are NUL-terminated strings or hold them:
/// ELF `.rodata`, Mach-O `__cstring`, PE `.rdata`. `(address, bytes)`,
/// ascending.
///
/// A sweep that reads a paged verified capture does not keep a second copy
/// of these sections: `captured` then lists them as `(address, file offset,
/// length)`, ascending, and a string is read from `capture` when asked for.
#[derive(Debug, Default)]
pub struct StringSections {
    blocks: Vec<(u64, Vec<u8>)>,
    /// Whether UTF-16 strings are looked for: on PE only, where `wchar_t`
    /// is UTF-16 and `L"..."` spells one. ELF's `wchar_t` is 32 bits and
    /// `.rodata`/`__cstring` hold byte strings, where a run of one-letter
    /// strings (`"r\0w\0\0"`) would read as a wide one.
    wide: bool,
    captured: Vec<(u64, u64, usize)>,
    capture: Option<CaptureReader>,
    /// `(start, end)` of the sections that hold nothing but NUL-terminated
    /// strings (Mach-O `__cstring`, ELF merged-string sections): any byte
    /// of one starts a string, a tail the linker shares included.
    pure: Vec<(u64, u64)>,
}

/// Bytes of a section that deciding on the string at one address can read:
/// two before it and the longest wide literal with its last unit after.
const STRING_WINDOW_BYTES: usize = 2 * MAX_LITERAL_CHARS + 4;

impl StringSections {
    fn block(&self, address: u64) -> Option<(usize, &[u8])> {
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, bytes) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        (at < bytes.len()).then_some((at, bytes.as_slice()))
    }

    /// The string that starts at `address`: the bytes before it end a
    /// string (a NUL) or the section starts there, and its characters are
    /// printable ASCII or tab, newline and carriage return up to a NUL, at
    /// least two and at most [`MAX_LITERAL_CHARS`] of them. A UTF-16 string
    /// is tried first when the second byte is zero.
    pub fn string_at(&self, address: u64) -> Option<(String, bool)> {
        if let Some((at, bytes)) = self.block(address) {
            return Self::string_in(bytes, at, address, self.wide);
        }
        // The same decision over the part of a captured section it reads.
        let capture = self.capture.as_ref()?;
        let position = self
            .captured
            .partition_point(|(start, ..)| *start <= address)
            .checked_sub(1)?;
        let (start, offset, len) = self.captured[position];
        let at = usize::try_from(address - start)
            .ok()
            .filter(|at| *at < len)?;
        let first = at - at.min(2);
        let end = len.min(first + STRING_WINDOW_BYTES);
        let mut window = [0_u8; STRING_WINDOW_BYTES];
        let window = &mut window[..end - first];
        // A read that fails answers "no string" here and marks the capture
        // as failed (`Image::capture_failure`): the sweep records nothing
        // that was rendered once that mark is set.
        capture
            .read_exact_at(offset.checked_add(first as u64)?, window)
            .ok()?;
        Self::string_in(window, at - first, address, self.wide)
    }

    /// Whether [`StringSections::string_at`] gives a string at `address`
    /// that is not UTF-16, without building it.
    pub(crate) fn byte_string_at(&self, address: u64) -> bool {
        if let Some((at, bytes)) = self.block(address) {
            return Self::byte_string_in(bytes, at, address, self.wide).unwrap_or(false);
        }
        let Some(capture) = self.capture.as_ref() else {
            return false;
        };
        let position = self
            .captured
            .partition_point(|(start, ..)| *start <= address);
        let Some(&(start, offset, len)) = position
            .checked_sub(1)
            .and_then(|position| self.captured.get(position))
        else {
            return false;
        };
        let Some(at) = usize::try_from(address - start).ok().filter(|at| *at < len) else {
            return false;
        };
        let first = at - at.min(2);
        let Some(from) = offset.checked_add(first as u64) else {
            return false;
        };
        let mut window = [0_u8; STRING_WINDOW_BYTES];
        // Most strings end in the first few bytes, and other data shows it
        // holds none there.
        for size in [64, STRING_WINDOW_BYTES] {
            let end = len.min(first + size);
            let window = &mut window[..end - first];
            if capture.read_exact_at(from, window).is_err() {
                return false;
            }
            let known = Self::byte_string_in(window, at - first, address, self.wide);
            if known.is_some() || end == len {
                return known.unwrap_or(false);
            }
        }
        false
    }

    /// [`StringSections::byte_string_at`] for `bytes[at]`, the bytes as for
    /// `string_in`, or `None` when they end before the string does.
    fn byte_string_in(bytes: &[u8], at: usize, address: u64, wide: bool) -> Option<bool> {
        if wide && address % 2 == 0 && *bytes.get(at + 1)? == 0 {
            return Some(false);
        }
        if at >= 1 && bytes[at - 1] != 0 {
            return Some(false);
        }
        let run = &bytes[at..bytes.len().min(at + MAX_LITERAL_CHARS + 1)];
        let end = run
            .iter()
            .position(|byte| !matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r'));
        match end {
            Some(end) => Some(run[end] == 0 && end >= 2),
            None if run.len() > MAX_LITERAL_CHARS => Some(false),
            None => None,
        }
    }

    /// Up to `max` bytes of a read-only string section from `address` on,
    /// with the byte before it (none at the section's start), for
    /// `literals`. The bytes are observed; what they spell is decided
    /// there. A captured section is read here, at most `max + 1` bytes.
    pub(crate) fn window(&self, address: u64, max: usize) -> Option<super::literals::StringWindow> {
        let pure = self
            .pure
            .iter()
            .any(|&(start, end)| (start..end).contains(&address));
        if let Some((at, bytes)) = self.block(address) {
            return Some(super::literals::StringWindow {
                previous: at.checked_sub(1).map(|before| bytes[before]),
                bytes: bytes[at..bytes.len().min(at.saturating_add(max))].to_vec(),
                pure,
                wide: self.wide,
            });
        }
        let capture = self.capture.as_ref()?;
        let position = self
            .captured
            .partition_point(|(start, ..)| *start <= address)
            .checked_sub(1)?;
        let (start, offset, len) = self.captured[position];
        let at = usize::try_from(address - start)
            .ok()
            .filter(|at| *at < len)?;
        let first = at - at.min(1);
        let end = len.min(at.saturating_add(max));
        let mut window = vec![0_u8; end - first];
        capture
            .read_exact_at(offset.checked_add(first as u64)?, &mut window)
            .ok()?;
        let previous = (at > 0).then(|| window[0]);
        if at > 0 {
            window.remove(0);
        }
        Some(super::literals::StringWindow {
            previous,
            bytes: window,
            pure,
            wide: self.wide,
        })
    }

    /// [`StringSections::string_at`] for the string at `bytes[at]`, where
    /// `bytes` is its section or the part of it from at most two bytes
    /// before `at` on.
    fn string_in(bytes: &[u8], at: usize, address: u64, wide: bool) -> Option<(String, bool)> {
        let text = |byte: u8| matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r');
        if wide && bytes.get(at + 1) == Some(&0) && address % 2 == 0 {
            if at >= 2 && bytes[at - 2..at] != [0, 0] {
                return None;
            }
            let mut out = String::new();
            let mut index = at;
            loop {
                let unit = u16::from_le_bytes([*bytes.get(index)?, *bytes.get(index + 1)?]);
                if unit == 0 {
                    break;
                }
                let byte = u8::try_from(unit).ok().filter(|&byte| text(byte))?;
                out.push(byte as char);
                if out.len() > MAX_LITERAL_CHARS {
                    return None;
                }
                index += 2;
            }
            return (out.len() >= 2).then_some((out, true));
        }
        if at >= 1 && bytes[at - 1] != 0 {
            return None;
        }
        let end = at
            + bytes[at..]
                .iter()
                .take(MAX_LITERAL_CHARS + 1)
                .position(|&b| b == 0)?;
        let run = &bytes[at..end];
        (run.len() >= 2 && run.iter().all(|&byte| text(byte)))
            .then(|| (String::from_utf8_lossy(run).into_owned(), false))
    }
}

/// A name as a C-like identifier: characters of C identifiers, `::` between
/// the parts of a qualified name and `~` that starts a destructor's part.
/// Every other character becomes one `_`, so a name from the image can
/// neither end a comment nor start another token.
pub fn c_identifier(name: &str) -> String {
    c_identifier_of(name, MAX_NAME_BYTES)
}

/// Whether [`c_identifier`] writes `name` as `shown`. A name that starts
/// with a letter or `_` keeps that byte first, and one of identifier
/// characters within the bound is written as it is: neither is written
/// out to be compared.
fn identifier_is(name: &str, shown: &str) -> bool {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    match name.as_bytes().first() {
        Some(&first) if first.is_ascii_alphabetic() || first == b'_' => {
            if shown.as_bytes().first() != Some(&first) {
                return false;
            }
            if name.len() <= MAX_NAME_BYTES && name.bytes().all(plain) {
                return name == shown;
            }
            c_identifier(name) == shown
        }
        _ => c_identifier(name) == shown,
    }
}

/// [`c_identifier`], cut once `max` bytes are written and not at the
/// printed bound.
pub(crate) fn c_identifier_of(name: &str, max: usize) -> String {
    let mut out = String::new();
    let bytes = name.as_bytes();
    let mut index = 0;
    while index < bytes.len() && out.len() < max {
        let byte = bytes[index];
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            out.push(byte as char);
        } else if byte == b':'
            && bytes.get(index + 1) == Some(&b':')
            && !out.is_empty()
            && !out.ends_with(':')
            && index + 2 < bytes.len()
        {
            out.push_str("::");
            index += 1;
        } else if byte == b'~' && (out.is_empty() || out.ends_with("::")) {
            out.push('~');
        } else if !out.ends_with('_') {
            out.push('_');
        }
        index += 1;
    }
    while out.ends_with(':') {
        out.pop();
    }
    while out.len() > 1 && out.ends_with('_') && !name.ends_with('_') {
        out.pop();
    }
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// Longest printed Go name: generic instantiations spell their type
/// arguments in the name.
const MAX_GO_NAME_CHARS: usize = 1024;

/// A Go function name as a C identifier: every character that may not
/// appear in one becomes one `_`, and nothing else changes. Runs are not
/// merged, so a pointer receiver stays distinct from a value receiver
/// (`go/token.(*FileSet).file` is `go_token___FileSet__file`,
/// `time.Time.Date` is `time_Time_Date`) and the spelling is the one a
/// character-by-character rule gives every tool. Characters are Unicode
/// scalar values: Go identifiers may use any letter.
pub fn go_identifier(name: &str) -> String {
    let mut out: String = name
        .chars()
        .take(MAX_GO_NAME_CHARS)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// Go's symbol table names an assembly function with the stack calling
/// convention `name.abi0` where the function table says `name`; a wrapper
/// with the register convention may carry `name` itself. Where a symbol
/// at the same start spells the function table's name with such a suffix,
/// the Go name takes the suffix too, so the two functions keep distinct
/// names. `candidates` is sorted by address.
fn go_abi_suffixes(candidates: &mut [(u64, NameSource, String, Option<String>)], format: &str) {
    let mut start = 0;
    while start < candidates.len() {
        let address = candidates[start].0;
        let mut end = start;
        while end < candidates.len() && candidates[end].0 == address {
            end += 1;
        }
        let suffixed = candidates[start..end]
            .iter()
            .find_map(|(_, source, raw, _)| {
                if !matches!(source, NameSource::Symbol | NameSource::LocalSymbol) {
                    return None;
                }
                let name = match format {
                    "macho" => raw.strip_prefix('_').unwrap_or(raw),
                    _ => raw.as_str(),
                };
                name.strip_suffix(".abi0").map(|base| (base, name))
            });
        if let Some((base, name)) = suffixed {
            let name = name.to_owned();
            let base = base.to_owned();
            for candidate in &mut candidates[start..end] {
                if candidate.1 == NameSource::GoRuntime && candidate.2 == base {
                    candidate.2 = name.clone();
                }
            }
        }
        start = end;
    }
}

#[cfg(test)]
thread_local! {
    /// The names [`display_name`] made on this thread.
    static DISPLAYED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The names [`display_name`] made on this thread: a table that is built
/// makes one for each of its names.
#[cfg(test)]
pub(crate) fn displayed_names() -> usize {
    DISPLAYED.with(std::cell::Cell::get)
}

/// The printed form of a table name: the Mach-O extra underscore and an ELF
/// symbol version removed, and a decorated C++ name shown qualified.
pub fn display_name(raw: &str, format: &str) -> String {
    #[cfg(test)]
    DISPLAYED.with(|count| count.set(count.get() + 1));
    let name = table_name(raw, format);
    if let Some(qualified) = crate::demangle_msvc::qualified_name(name) {
        return c_identifier(&qualified);
    }
    // The name-only decoder: every released profile prints these names.
    // The full decoding is `itanium_names`' (profile bit 98).
    if let Some((text, _)) = crate::symbols::demangle_name_only(name) {
        return c_identifier(&text);
    }
    // `_ZL<length><name>`: an entity with internal linkage, which some
    // demanglers reject; the `L` only says the symbol is file-local.
    if let Some(rest) = name.strip_prefix("_ZL")
        && let Some((text, _)) = crate::symbols::demangle_name_only(&format!("_Z{rest}"))
    {
        return c_identifier(&text);
    }
    c_identifier(name)
}

/// The addresses of the rows whose printed name still starts as a mangled
/// Itanium name and is not the table's own name: cut at the name bound, or
/// with a byte that is no identifier's written `_`. Ascending.
fn itanium_changed(rows: &[(u64, String)], names: &[Box<str>], format: &str) -> Vec<u64> {
    let mut changed: Vec<u64> = rows
        .iter()
        .zip(names)
        .filter(|((_, raw), name)| name.starts_with("_Z") && table_name(raw, format) != &***name)
        .map(|((address, _), _)| *address)
        .collect();
    changed.sort_unstable();
    changed.dedup();
    changed
}

/// The symbol [`display_name`] spells: a table name without the Mach-O
/// extra underscore and the ELF symbol version.
fn table_name<'a>(raw: &'a str, format: &str) -> &'a str {
    let mut name = raw;
    // A dyld cache view names a target in another image `image!symbol`
    // (`dyld_code::resolve_target`), which is kept: it says which image
    // the call leaves for. A selector stub of the cache's `__objc_stubs`
    // (`libobjc.A.dylib!_objc_msgSend$count`) is printed as the stub, as in
    // a standalone image: the selector is the information.
    if format == "macho"
        && let Some((image, symbol)) = name.split_once('!')
        && !image.is_empty()
        && symbol.starts_with("_objc_msgSend$")
        && symbol.len() > "_objc_msgSend$".len()
    {
        name = symbol;
    }
    if format == "macho"
        && let Some(rest) = name.strip_prefix('_')
    {
        name = rest;
    }
    // PPC64 ELFv1 & PS3 Cell PPU code symbols carry a leading `.` (e.g.
    // `._ZN6Client...`) while the corresponding OPD descriptor carries the
    // undotted name. Strip it before demangling so C++ names render cleanly.
    if format == "elf"
        && let Some(rest) = name.strip_prefix('.')
        && !rest.is_empty()
        && (rest.starts_with("_Z")
            || rest.starts_with("__")
            || rest.as_bytes()[0].is_ascii_alphabetic())
    {
        name = rest;
    }
    if !name.starts_with('?')
        && let Some((base, _)) = name.split_once('@')
        && !base.is_empty()
    {
        name = base;
    }
    name
}

#[cfg(test)]
impl CalleeNames {
    /// Every name of the tables: the kind and key of `TableName::parts`,
    /// the table spelling without its version, and the released printed
    /// name. Ascending.
    pub(crate) fn table_rows(&self) -> Vec<(u8, u64, String, String)> {
        let mut rows = Vec::new();
        for (kind, entries) in [(0_u8, &self.functions), (1, &self.slots)] {
            for (key, entry) in entries.iter() {
                let symbol = match entry.raw() {
                    "" => entry.name(),
                    raw => table_name(raw, &self.format),
                };
                rows.push((kind, *key, symbol.to_owned(), entry.name().to_owned()));
            }
        }
        // Kind 4 is no kind of `TableName`: a data object the image
        // exports, whose name other names are compared with.
        let data = [
            (2_u8, &self.data),
            (3, &self.data_slots),
            (4, &self.data_exports),
        ];
        for (kind, names) in data {
            for (key, name) in names.iter() {
                let symbol = table_name(name, &self.format);
                rows.push((kind, *key, symbol.to_owned(), name.to_string()));
            }
        }
        rows.sort();
        rows
    }
}

#[cfg(test)]
impl CalleeNames {
    /// The names of an ELF x86-64 image whose tables hold these functions,
    /// import slots and data objects, each under its table spelling.
    pub(crate) fn of_table_names(
        functions: &[(u64, &str)],
        slots: &[(u64, &str)],
        data: &[(u64, &str)],
    ) -> Self {
        let format = "elf";
        let entry = |raw: &str, source| Entry::new(&display_name(raw, format), raw, None, source);
        let rows: Vec<(u64, String)> = data
            .iter()
            .map(|&(address, raw)| (address, raw.to_owned()))
            .collect();
        let names: Vec<Box<str>> = rows
            .iter()
            .map(|(_, raw)| display_name(raw, format).into_boxed_str())
            .collect();
        Self {
            format: format.to_owned(),
            architecture: "x86_64".to_owned(),
            functions: functions
                .iter()
                .map(|&(address, raw)| (address, entry(raw, NameSource::Symbol)))
                .collect(),
            slots: slots
                .iter()
                .map(|&(slot, raw)| (slot, entry(raw, NameSource::ImportSlot)))
                .collect(),
            itanium_data_changed: itanium_changed(&rows, &names, format),
            data: rows.iter().map(|row| row.0).zip(names).collect(),
            ..Self::default()
        }
    }

    /// [`Self::of_table_names`] of an image with these PLT stubs (`(stub,
    /// slot)`) and these import slots bound to symbols the image itself
    /// defines (`(slot, definition, symbol)`).
    pub(crate) fn with_plt(mut self, stubs: &[(u64, u64)], exports: &[(u64, u64, &str)]) -> Self {
        self.own_stubs = OnceLock::new();
        self.plt_stubs = stubs.to_vec();
        self.plt_stubs.sort_unstable();
        self.export_slots = exports
            .iter()
            .map(|&(slot, address, symbol)| (slot, address, symbol.into()))
            .collect();
        self.export_slots.sort_unstable();
        self.itanium_aliases = itanium_aliases(&self.functions, &self.export_slots, &self.format);
        self
    }
}

/// Which names of one image's tables print their decoded Itanium spelling
/// under bit 98 (`itanium_names`, "One name, one table spelling").
///
/// A name does if no name with another table spelling prints the same
/// text, as its printed name or as its decoded spelling. One whose
/// spelling is shared prints it with its tag (`itanium_names::tagged`) if
/// no other name prints that text, and stays mangled otherwise. Whether
/// two spellings are the same text is asked of their 64-bit FNV-1a values,
/// so two different texts with one value count as the same: a name is then
/// tagged or left mangled that need not have been, never the reverse.
/// Whether two names are the same symbol is asked of the names themselves.
///
/// The names are decoded once, in the order of their kind and address,
/// within a bound on the decoder's work for the whole image
/// ([`ItaniumCensus::WORK`] and [`ItaniumCensus::NAME`] a name): the ones
/// it does not cover keep the mangled name and `limited` says there were
/// some. Nothing of the decoded text is kept: a name that prints decoded
/// is decoded again when it is asked for.
///
/// Comparing the spellings is bounded too ([`ItaniumCensus::TABLE`], in
/// steps over the rows: a sort and two binary searches a printed name).
/// What the tables of an image would cost is known from their sizes before
/// a name is read; above the bound no name is decoded and every one keeps
/// its mangled spelling (`all_bounded`).
///
/// A name a bound left mangled is printed as every released profile
/// prints it, and that is all a function's text has of the bound: its
/// status and unknowns do not change. The image says it once
/// ([`CalleeNames::itanium_names_note`]).
///
/// Three more kinds of name are decided with the tables, each after the
/// ones before it, and each gives way to them:
///
/// - a function or slot entry whose released decoded name (the name-only
///   decoder's, `shop::scale` for both overloads) another table spelling
///   prints or is (`released`): it is a name of the census like one the
///   tables print mangled, and prints its decoded spelling or the tagged
///   one, or keeps the released name where both are taken;
/// - a symbol an import slot is bound to that the tables do not hold at
///   its address (`CalleeNames::itanium_aliases`): it prints its own name
///   where nothing else prints or is spelled that text (`alias_own`), and
///   the name of the entry at its address otherwise;
/// - a PLT stub (`CalleeNames::plt_stubs`): it prints the name of what it
///   jumps to and `_plt` where nothing else prints or is spelled that
///   text (`stub_names`), and its generated name otherwise.
///
/// The census is a function of the tables. A stored image keeps it beside
/// its function index (`census_store`), so only the first process that
/// asks reads the names.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ItaniumCensus {
    /// The keys of the names that keep the mangled spelling, by the kind
    /// of `TableName::parts`, ascending.
    refused: [Vec<u64>; 4],
    /// The keys of the names that print their spelling with its tag, by
    /// kind, ascending.
    tagged: [Vec<u64>; 4],
    /// The names that print decoded, by kind: the FNV-1a value of the
    /// printed spelling and the key, ascending. What a search by a printed
    /// name reads ([`CalleeNames::itanium_spelled`]).
    spelled: [Vec<(u64, u64)>; 4],
    /// The keys of the function and slot entries whose released decoded
    /// name another table spelling prints or is, ascending: the entries
    /// that are names of the census though the tables print them decoded.
    released: [Vec<u64>; 2],
    /// The tables are larger than the bound on comparing the released
    /// names covers: none is in `released`, and no symbol named from
    /// elsewhere takes one.
    released_bounded: bool,
    /// The symbols of `CalleeNames::itanium_aliases` that print their own
    /// name: its FNV-1a value and the index of the symbol, ascending.
    alias_own: Vec<(u64, u32)>,
    /// The PLT stubs that print a name of their own: its FNV-1a value and
    /// the stub, ascending.
    stub_names: Vec<(u64, u64)>,
    /// The stubs of `stub_names`, ascending ([`Self::index_stubs`]).
    stubs_named: Vec<u64>,
    /// The tables are larger than [`Self::TABLE`] covers: every name that
    /// could be decoded keeps its mangled spelling, and no list holds one.
    all_bounded: bool,
    /// Whether a bound on the work left names undecoded.
    limited: bool,
    /// Decoder work spent (tests read it).
    spent: u64,
    /// What comparing the spellings may cost at most, from the sizes of
    /// the tables ([`Self::table_cost`]), and the steps it took.
    table_cost: u64,
    table_steps: u64,
    /// The name of its own each stub of `stub_names` prints, by stub,
    /// ascending, when this process read the census from the names: what
    /// [`CalleeNames::own_stub_name`] answers. Not kept in the store: a
    /// census taken from there works out the text of a stub when it is
    /// asked for, which is what a function's text needs.
    stub_texts: Option<Vec<(u64, Box<str>)>>,
}

/// A decoded spelling of the census: its FNV-1a value, the symbol, the
/// kind and key of the name, and the value of the spelling with its tag.
type CensusRow<'a> = (u64, &'a str, u8, u64, u64);

/// Which rows share their value with another symbol
/// ([`ItaniumCensus::shared`]), and the steps that took.
type SharedRows = for<'a, 'b> fn(&CalleeNames, &'b mut [CensusRow<'a>], &mut u64) -> Vec<bool>;

/// The steps of a binary search over `rows` rows, and of a row's share of
/// a sort of them.
fn search_steps(rows: usize) -> u64 {
    u64::from(usize::BITS - rows.leading_zeros()) + 1
}

impl ItaniumCensus {
    /// What decoding the names of one image may cost besides
    /// [`Self::NAME`] a name, in the decoder's units
    /// (`classes::demangle::Work`).
    const WORK: u64 = 4_000_000;
    /// The allowance of a name: three times what a name compilers emit
    /// takes.
    const NAME: u64 = 1_000;
    /// The most the names are allowed one by one: the first million.
    const NAMES: u64 = 1_000_000 * Self::NAME;
    /// The names the bound may stop before no other is read.
    const MAX_CUTS: u32 = 64;
    /// What comparing the spellings of one image may cost, in steps over
    /// its rows ([`Self::table_cost`]). Tables of a million decodable
    /// names among four million printed ones stay under it.
    ///
    /// The largest tables under it, by the formula of
    /// [`Self::table_cost`]: 4,364,804 names when every printed name is a
    /// decodable one (4,364,805 are over), and 6,075,395 printed names of
    /// which a million are decodable (6,075,396 are over). A test holds
    /// the figures to the formula
    /// (`the_largest_tables_under_the_bound_on_comparing`).
    const TABLE: u64 = 1 << 30;
    /// The most symbols the tables keep that they do not hold at their
    /// address (`CalleeNames::itanium_aliases`): the ones past it print
    /// the name of the entry at their address.
    const MAX_ALIASES: usize = 1 << 16;

    /// The most steps [`Self::shared`] takes, twice (the plain spellings,
    /// then the tagged ones), over `rows` decoded spellings and `printed`
    /// printed names, and a step for every name that is looked at.
    fn table_cost(rows: usize, printed: usize) -> u64 {
        let (rows, printed) = (rows as u64, printed as u64);
        let search = search_steps(rows as usize);
        // A pass: the sort, the runs, at most two printed texts a name
        // with two searches each, and each row marked once.
        let pass = rows
            .saturating_mul(search + 2)
            .saturating_add(printed.saturating_mul(4 * search));
        pass.saturating_mul(2)
            .saturating_add(printed)
            .saturating_add(rows)
    }

    /// Whether the name of `which` keeps the mangled spelling.
    fn refuses(&self, which: calls::TableName) -> bool {
        let (kind, key) = which.parts();
        self.all_bounded || self.refused[usize::from(kind)].binary_search(&key).is_ok()
    }

    /// Whether the name of `which` prints its spelling with its tag.
    fn tags(&self, which: calls::TableName) -> bool {
        let (kind, key) = which.parts();
        self.tagged[usize::from(kind)].binary_search(&key).is_ok()
    }

    /// Whether the entry `which` is one whose released decoded name
    /// another table spelling prints or is.
    fn respells(&self, which: calls::TableName) -> bool {
        let (kind, key) = which.parts();
        self.released
            .get(usize::from(kind))
            .is_some_and(|keys| keys.binary_search(&key).is_ok())
    }

    /// Whether the symbol `index` of `CalleeNames::itanium_aliases`
    /// prints its own name.
    fn alias_owns(&self, index: u32) -> bool {
        self.alias_own.iter().any(|row| row.1 == index)
    }

    /// Order the stubs of `stub_names` by address, for a census that was
    /// read or loaded.
    fn index_stubs(&mut self) {
        self.stubs_named = self.stub_names.iter().map(|row| row.1).collect();
        self.stubs_named.sort_unstable();
    }

    /// Whether a name of the census prints a text of the value `value`.
    fn prints(&self, value: u64) -> bool {
        self.spelled.iter().any(|names| {
            names
                .get(names.partition_point(|name| name.0 < value))
                .is_some_and(|name| name.0 == value)
        })
    }

    /// `rows` in the order of their values and symbols, and which of them
    /// have a value that a row of another symbol or a printed name of
    /// another symbol of `names` has too. `steps` counts the work: a sort,
    /// and one or two binary searches a printed name, whatever the rows
    /// hold (a run of rows with one value is marked once).
    fn shared<'a>(names: &CalleeNames, rows: &mut [CensusRow<'a>], steps: &mut u64) -> Vec<bool> {
        rows.sort_unstable();
        let search = search_steps(rows.len());
        *steps += rows.len() as u64 * (search + 1);
        // A symbol's version is no part of its name (`table_name` leaves
        // it out), so one symbol named by two tables is one.
        let mut shared = vec![false; rows.len()];
        let mut first = 0;
        while first < rows.len() {
            let run = rows[first..]
                .iter()
                .take_while(|row| row.0 == rows[first].0)
                .count();
            // Sorted by value, then symbol: one symbol when the ends agree.
            if rows[first].1 != rows[first + run - 1].1 {
                shared[first..first + run].fill(true);
            }
            first += run;
        }
        // Values that are the printed name of another symbol. The rows of
        // one value are marked together, so the first says it for all.
        let rows = &*rows;
        let mut printed = |name: &str, symbol: &str| {
            let value = fnv1a(name);
            *steps += search;
            let first = rows.partition_point(|row| row.0 < value);
            if first == rows.len() || rows[first].0 != value || shared[first] {
                return;
            }
            *steps += search;
            let end = first + rows[first..].partition_point(|row| row.0 == value);
            // Sorted by value, then symbol: all rows are `symbol`'s when
            // the ends are.
            if rows[first].1 != symbol || rows[end - 1].1 != symbol {
                shared[first..end].fill(true);
                *steps += (end - first) as u64;
            }
        };
        names.each_printed_name(&mut printed);
        shared
    }

    /// [`Self::shared`] as it was first written: every printed name reads
    /// the whole run of rows with its value. The tests compare the two.
    #[cfg(test)]
    fn shared_by_runs<'a>(
        names: &CalleeNames,
        rows: &mut [CensusRow<'a>],
        _steps: &mut u64,
    ) -> Vec<bool> {
        rows.sort_unstable();
        let mut shared = vec![false; rows.len()];
        let mut first = 0;
        while first < rows.len() {
            let run = rows[first..]
                .iter()
                .take_while(|row| row.0 == rows[first].0)
                .count();
            if rows[first].1 != rows[first + run - 1].1 {
                shared[first..first + run].fill(true);
            }
            first += run;
        }
        let rows = &*rows;
        let mut printed = |name: &str, symbol: &str| {
            let value = fnv1a(name);
            let first = rows.partition_point(|row| row.0 < value);
            let run = rows[first..]
                .iter()
                .take_while(|row| row.0 == value)
                .count();
            if rows[first..first + run].iter().any(|row| row.1 != symbol) {
                shared[first..first + run].fill(true);
            }
        };
        names.each_printed_name(&mut printed);
        shared
    }
}

impl CalleeNames {
    /// Every text the tables print for a name, with the symbol it is
    /// printed for: `printed(text, symbol)`.
    fn each_printed_name(&self, printed: &mut dyn FnMut(&str, &str)) {
        for entry in self.functions.values().chain(self.slots.values()) {
            let symbol = match entry.raw() {
                "" => entry.name(),
                raw => table_name(raw, &self.format),
            };
            printed(entry.name(), symbol);
            // Nor is a spelling another symbol's own table name, where
            // that is printed otherwise.
            if symbol != entry.name() {
                printed(symbol, symbol);
            }
        }
        for name in self
            .data
            .values()
            .chain(self.data_slots.values())
            .chain(self.data_exports.values())
        {
            // A data name keeps its printed spelling only.
            printed(name, name);
        }
    }

    /// The names a census compares its spellings with
    /// ([`Self::each_printed_name`] gives at most two texts for each).
    fn printed_names(&self) -> usize {
        self.functions.len()
            + self.slots.len()
            + self.data.len()
            + self.data_slots.len()
            + self.data_exports.len()
    }
}

/// The 64-bit FNV-1a value of a text.
fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What an image whose tables are over [`ItaniumCensus::TABLE`] says of
/// its C++ names ([`CalleeNames::itanium_names_note`]).
pub(crate) const ITANIUM_NAMES_NOT_DECODED: &str = "C++ names were not decoded for this image: \
     its symbol table is over the bound on comparing decoded names, so pseudocode prints every \
     Itanium C++ name as the symbol table spells it. No function's status depends on this.";

/// What an image says of its C++ names when the bound on decoding work
/// left some unread ([`CalleeNames::itanium_names_note`]).
pub(crate) const ITANIUM_NAMES_PARTLY_DECODED: &str = "Some C++ names were not decoded for this \
     image: decoding its names reached the bound on that work, so pseudocode prints the names \
     past the bound as the symbol table spells them. No function's status depends on this.";

/// [`ItaniumCensus::table_cost`] of tables of these sizes, and the bound
/// it is held to.
#[cfg(test)]
pub(crate) fn itanium_table_cost(rows: usize, printed: usize) -> (u64, u64) {
    (
        ItaniumCensus::table_cost(rows, printed),
        ItaniumCensus::TABLE,
    )
}

impl CalleeNames {
    fn itanium_census(&self) -> &ItaniumCensus {
        self.itanium_census.get_or_init(|| {
            // What an earlier process read for this image, or the names
            // read now and kept for the next one.
            // An image without a C++ name keeps no file: its census names
            // PLT stubs only, which costs less than a file does.
            let kept = self.census_names_cpp();
            let loaded = kept.then(|| census_store::load(self)).flatten();
            let mut census = match loaded {
                Some(census) => census,
                None => {
                    let census = self.read_itanium_census();
                    if kept {
                        census_store::save(self, &census);
                    }
                    census
                }
            };
            census.index_stubs();
            census
        })
    }

    /// Keep the census of this image in `root`, the store that holds it
    /// as `binary_id`, and read it from there.
    pub(crate) fn keep_census_in(&mut self, root: &Path, binary_id: &str) {
        if super::itanium_names::printed_for(&self.format, &self.architecture) {
            self.census_store = Some((root.to_path_buf(), binary_id.to_owned()));
        }
    }

    /// What an answer about this image says of its C++ names, when a
    /// bound of the census left names mangled that bit 98 would have
    /// decoded: every one of them ([`ITANIUM_NAMES_NOT_DECODED`]) or the
    /// ones past the bound on work ([`ITANIUM_NAMES_PARTLY_DECODED`]).
    ///
    /// It is a remark on the image and no part of a function's text,
    /// status or unknowns: a mangled name is the table's own spelling.
    /// Nothing is read for it: `None` until a name of the table has been
    /// asked for by a text or a search, which is when the census is read.
    pub(crate) fn itanium_names_note(&self) -> Option<&'static str> {
        let census = self.itanium_census.get()?;
        match (census.all_bounded, census.limited) {
            (true, _) => Some(ITANIUM_NAMES_NOT_DECODED),
            (false, true) => Some(ITANIUM_NAMES_PARTLY_DECODED),
            (false, false) => None,
        }
    }

    /// Whether the bound on decoding work left names of this image
    /// mangled that bit 98 would otherwise have decoded.
    #[cfg(test)]
    pub(crate) fn itanium_names_limited(&self) -> bool {
        self.itanium_census().limited
    }

    #[cfg(test)]
    pub(crate) fn itanium_census_work(&self) -> u64 {
        self.itanium_census().spent
    }

    /// What comparing the spellings was allowed to cost and the steps it
    /// took.
    #[cfg(test)]
    pub(crate) fn itanium_census_table_work(&self) -> (u64, u64) {
        let census = self.itanium_census();
        (census.table_cost, census.table_steps)
    }

    /// The census as it is read within `table` steps of comparing, by
    /// [`ItaniumCensus::shared`] or, for `by_runs`, by the routine it
    /// replaced: the names that stay mangled, the tagged ones and the
    /// spellings, by kind, and whether a bound was reached.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn itanium_census_decisions(
        &self,
        table: u64,
        by_runs: bool,
    ) -> (
        [Vec<u64>; 4],
        [Vec<u64>; 4],
        [Vec<(u64, u64)>; 4],
        bool,
        bool,
    ) {
        let shared: SharedRows = match by_runs {
            true => ItaniumCensus::shared_by_runs,
            false => ItaniumCensus::shared,
        };
        let census = self.read_itanium_census_within(table, shared);
        (
            census.refused,
            census.tagged,
            census.spelled,
            census.all_bounded,
            census.limited,
        )
    }

    /// Decide the names of this table within `table` steps of comparing,
    /// before the first is asked for.
    #[cfg(test)]
    pub(crate) fn decide_itanium_names_within(&self, table: u64) {
        let mut census = self.read_itanium_census_within(table, ItaniumCensus::shared);
        census.index_stubs();
        assert!(self.itanium_census.set(census).is_ok());
    }

    /// The table spelling a function or slot entry is decoded from, when
    /// its printed name is still a mangled Itanium name.
    fn itanium_symbol<'a>(&self, entry: &'a Entry) -> Option<&'a str> {
        entry
            .name()
            .starts_with("_Z")
            .then(|| table_name(entry.raw(), &self.format))
    }

    /// The data name at `address` of `names`, when it is the table's own
    /// spelling of a mangled Itanium name.
    fn itanium_data<'a>(
        names: &'a InputMap<u64, Box<str>>,
        changed: &[u64],
        address: u64,
    ) -> Option<&'a str> {
        names
            .get(&address)
            .map(|name| &**name)
            .filter(|name| name.starts_with("_Z") && changed.binary_search(&address).is_err())
    }

    /// The table's own spelling of the name printed as `shown` for
    /// `which`, when it is a mangled Itanium name the table can vouch for.
    fn itanium_table_symbol(&self, which: calls::TableName, shown: &str) -> Option<&str> {
        // A function or slot entry keeps the table's own spelling beside
        // the printed one: that is what is decoded.
        fn kept<'a>(names: &CalleeNames, entry: Option<&'a Entry>, shown: &str) -> Option<&'a str> {
            let entry = entry?;
            (entry.name() == shown || identifier_is(entry.name(), shown))
                .then(|| names.itanium_symbol(entry))
                .flatten()
        }
        // A data name keeps the printed spelling only, which is the
        // table's own unless the address is listed as changed.
        let unchanged = |names, changed: &[u64], address: u64| {
            Self::itanium_data(names, changed, address).filter(|name| *name == shown)
        };
        match which {
            calls::TableName::Function(address) => kept(self, self.functions.get(&address), shown),
            calls::TableName::Slot(slot) => kept(self, self.slots.get(&slot), shown),
            calls::TableName::Data(address) => {
                unchanged(&self.data, &self.itanium_data_changed, address)
            }
            calls::TableName::DataSlot(slot) => {
                unchanged(&self.data_slots, &self.itanium_data_slots_changed, slot)
            }
        }
    }

    fn read_itanium_census(&self) -> ItaniumCensus {
        self.read_itanium_census_within(ItaniumCensus::TABLE, ItaniumCensus::shared)
    }

    fn read_itanium_census_within(&self, table: u64, shared: SharedRows) -> ItaniumCensus {
        use super::itanium_names::NAME_WORK;
        use crate::classes::demangle::Work;
        #[cfg(test)]
        CENSUS_READS.with(|reads| reads.set(reads.get() + 1));
        let mut census = ItaniumCensus::default();
        self.decide_released_names(&mut census, table);
        let plain = self.decide_table_names(&mut census, table, shared);
        if census.all_bounded || (self.itanium_aliases.is_empty() && self.plt_stubs.is_empty()) {
            return census;
        }
        // The symbols and stubs named after the tables' names, within a
        // bound on the decoder's work of their own: what the names of the
        // tables are allowed, a name.
        let named = (self.itanium_aliases.len() + self.plt_stubs.len()) as u64;
        let mut left = ItaniumCensus::WORK + named * ItaniumCensus::NAME;
        let mut cut = false;
        let mut spell = |symbol: &str| {
            let allowed = NAME_WORK.min(left);
            let mut work = Work::new(allowed);
            let spelled = super::itanium_names::spell(symbol, &mut work);
            left -= allowed - work.left();
            cut |= spelled.is_none() && work.cut_short() && allowed < NAME_WORK;
            spelled
        };
        let aliases = self.decide_aliases(&mut census, &plain, &mut spell);
        self.decide_stubs(&mut census, &plain, &aliases, &mut spell);
        census.limited |= cut;
        census
    }

    /// The function and slot entries whose released decoded name another
    /// table spelling prints or is (`ItaniumCensus::released`), by the
    /// comparison of the census and within `table` steps of it.
    fn decide_released_names(&self, census: &mut ItaniumCensus, table: u64) {
        if !super::itanium_names::printed_for(&self.format, &self.architecture)
            || !self.any_released()
        {
            return;
        }
        let mut rows: Vec<CensusRow<'_>> = Vec::new();
        for (kind, entries) in [(0, &self.functions), (1, &self.slots)] {
            rows.extend(entries.iter().filter_map(|(key, entry)| {
                let symbol = self.released_symbol(entry)?;
                Some((fnv1a(entry.name()), symbol, kind, *key, 0))
            }));
        }
        if rows.is_empty() {
            return;
        }
        if ItaniumCensus::table_cost(rows.len(), self.printed_names()) > table {
            census.released_bounded = true;
            census.limited = true;
            return;
        }
        let mut steps = 0;
        let marks = ItaniumCensus::shared(self, &mut rows, &mut steps);
        for (row, shared) in rows.iter().zip(marks) {
            if shared {
                census.released[usize::from(row.2)].push(row.3);
            }
        }
        for keys in &mut census.released {
            keys.sort_unstable();
            keys.shrink_to_fit();
        }
    }

    /// The names of the tables: which keep the mangled spelling, which
    /// print the decoded one and which the tagged one. The answer is the
    /// values of the decoded spellings, tagged or not, ascending.
    fn decide_table_names(
        &self,
        census: &mut ItaniumCensus,
        table: u64,
        shared: SharedRows,
    ) -> Vec<u64> {
        use super::itanium_names::{NAME_WORK, spell, tagged};
        use crate::classes::demangle::Work;
        // The names that can be decoded, in a fixed order: the bound then
        // stops at the same name whatever order the maps iterate in.
        let mut eligible: Vec<(u8, u64, &str)> = Vec::new();
        for (kind, entries) in [(0_u8, &self.functions), (1, &self.slots)] {
            let released = &census.released[usize::from(kind)];
            eligible.extend(entries.iter().filter_map(|(key, entry)| {
                self.itanium_symbol(entry)
                    .or_else(|| {
                        released
                            .binary_search(key)
                            .ok()
                            .and_then(|_| self.released_symbol(entry))
                    })
                    .map(|symbol| (kind, *key, symbol))
            }));
        }
        for (kind, names, changed) in [
            (2, &self.data, &self.itanium_data_changed),
            (3, &self.data_slots, &self.itanium_data_slots_changed),
        ] {
            eligible.extend(names.keys().filter_map(|key| {
                Self::itanium_data(names, changed, *key).map(|symbol| (kind, *key, symbol))
            }));
        }
        if eligible.is_empty() {
            return Vec::new();
        }
        // What the comparisons below can cost is a function of the sizes
        // alone. Tables above the bound are not read: every name keeps the
        // spelling the released profiles print.
        census.table_cost = ItaniumCensus::table_cost(eligible.len(), self.printed_names());
        if census.table_cost > table {
            census.all_bounded = true;
            census.limited = true;
            return Vec::new();
        }
        eligible.sort_unstable_by_key(|row| (row.0, row.1));
        // Each decoded spelling: its value, the symbol, the name, and the
        // value of the spelling with its tag.
        let eligible_count = eligible.len();
        let mut rows: Vec<CensusRow<'_>> = Vec::with_capacity(eligible.len());
        let (mut left, mut grants, mut cuts) = (ItaniumCensus::WORK, ItaniumCensus::NAMES, 0);
        for (kind, key, symbol) in eligible {
            let grant = ItaniumCensus::NAME.min(grants);
            grants -= grant;
            left += grant;
            if cuts >= ItaniumCensus::MAX_CUTS {
                census.refused[usize::from(kind)].push(key);
                continue;
            }
            // A name costs no more than it may when it is asked for
            // (`itanium_names::identifier`), and no more than is left.
            let allowed = NAME_WORK.min(left);
            let mut work = Work::new(allowed);
            let spelled = spell(symbol, &mut work);
            left -= allowed - work.left();
            match spelled {
                Some(spelled) => rows.push((
                    fnv1a(&spelled),
                    symbol,
                    kind,
                    key,
                    fnv1a(&tagged(&spelled, symbol)),
                )),
                None => {
                    census.refused[usize::from(kind)].push(key);
                    if work.cut_short() && allowed < NAME_WORK {
                        cuts += 1;
                        census.limited = true;
                    }
                }
            }
        }
        census.spent = (ItaniumCensus::WORK + ItaniumCensus::NAMES - grants) - left;
        // The spellings two symbols share give way to the tagged ones:
        // each row then holds the value of the text it would print, and
        // the other value marks the rows that are tagged (0: it is not).
        let mut steps = eligible_count as u64 + self.printed_names() as u64;
        let marks = shared(self, &mut rows, &mut steps);
        let mut plain: Vec<u64> = rows.iter().map(|row| row.0).collect();
        for (row, shared) in rows.iter_mut().zip(marks) {
            *row = match shared {
                true => (row.4, row.1, row.2, row.3, 1),
                false => (row.0, row.1, row.2, row.3, 0),
            };
        }
        // A tagged spelling another symbol prints too (as its name, its
        // spelling or its own tagged spelling) is not printed. The plain
        // spellings stay: no two of them are one text, and none is a
        // printed name.
        let marks = shared(self, &mut rows, &mut steps);
        census.table_steps = steps;
        debug_assert!(steps <= census.table_cost, "{steps}");
        plain.extend(rows.iter().map(|row| row.0));
        plain.sort_unstable();
        plain.dedup();
        for (&(value, _, kind, key, tagged), shared) in rows.iter().zip(marks) {
            let kind = usize::from(kind);
            match (tagged != 0, shared) {
                (true, true) => census.refused[kind].push(key),
                (true, false) => {
                    census.tagged[kind].push(key);
                    census.spelled[kind].push((value, key));
                }
                (false, _) => census.spelled[kind].push((value, key)),
            }
        }
        for keys in census.refused.iter_mut().chain(&mut census.tagged) {
            keys.sort_unstable();
            keys.shrink_to_fit();
        }
        for names in &mut census.spelled {
            // In the order of `rows`: by value, then symbol.
            names.sort_unstable();
            names.shrink_to_fit();
        }
        plain
    }

    /// `rows` (the value of a name and what it is the name of) without
    /// the ones whose value two of them have, a name of the tables prints
    /// or is, a name of the census is spelled as, or a list of `others`
    /// holds: the names that are one thing's alone. Ascending.
    ///
    /// `ends`: the letters every row's name ends with, where they share
    /// an end (`plt` for the stubs' `_plt`). [`c_identifier`] copies
    /// letters one for one and writes a byte that is no letter or digit
    /// as `_` or `::`, left off the end of a name: a printed name within
    /// the bound whose identifier ends so ends so too, before such bytes.
    /// No other is compared.
    fn keep_unprinted(
        &self,
        census: &ItaniumCensus,
        others: &[&[u64]],
        rows: &mut Vec<(u64, u32)>,
        ends: Option<&str>,
    ) {
        rows.sort_unstable();
        let mut taken = vec![false; rows.len()];
        for index in 1..rows.len() {
            if rows[index].0 == rows[index - 1].0 {
                taken[index - 1] = true;
                taken[index] = true;
            }
        }
        if !rows.is_empty() {
            let values = &*rows;
            let mut take = |value: u64| {
                let first = values.partition_point(|row| row.0 < value);
                if values.get(first).is_some_and(|row| row.0 == value) {
                    // The others of the value are taken already.
                    taken[first] = true;
                }
            };
            self.each_printed_name(&mut |name, _| {
                if let Some(ends) = ends
                    && name.len() <= MAX_NAME_BYTES
                    && !name
                        .trim_end_matches(|c: char| !c.is_ascii_alphanumeric())
                        .ends_with(ends)
                {
                    return;
                }
                take(fnv1a(name));
                // A name with a character no identifier has is printed
                // with `_` in its place (`foo.plt` as `foo_plt`).
                let plain = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
                if !name.bytes().all(plain) {
                    take(fnv1a(&c_identifier(name)));
                }
            });
        }
        let mut index = 0;
        rows.retain(|row| {
            let taken = taken[index]
                || census.prints(row.0)
                || others
                    .iter()
                    .any(|values| values.binary_search(&row.0).is_ok());
            index += 1;
            !taken
        });
    }

    /// The symbols of `itanium_aliases` that print their own name
    /// (`ItaniumCensus::alias_own`); the answer is the values of those
    /// names, ascending.
    fn decide_aliases(
        &self,
        census: &mut ItaniumCensus,
        plain: &[u64],
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Vec<u64> {
        let mut rows: Vec<(u64, u32)> = self
            .itanium_aliases
            .iter()
            .enumerate()
            .filter_map(|(index, (_, symbol))| {
                let name = self.alias_name(symbol, spell)?;
                Some((fnv1a(&name), index as u32))
            })
            .collect();
        self.keep_unprinted(census, &[plain], &mut rows, None);
        rows.shrink_to_fit();
        let values = rows.iter().map(|row| row.0).collect();
        census.alias_own = rows;
        values
    }

    /// The PLT stubs that print a name of their own
    /// (`ItaniumCensus::stub_names`).
    fn decide_stubs(
        &self,
        census: &mut ItaniumCensus,
        plain: &[u64],
        aliases: &[u64],
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) {
        let mut names: Vec<Option<String>> = vec![None; self.plt_stubs.len()];
        let mut rows: Vec<(u64, u32)> = self
            .plt_stubs
            .iter()
            .enumerate()
            .filter_map(|(index, &(stub, slot))| {
                let name = self.stub_name(census, stub, slot, spell)?;
                let value = fnv1a(&name);
                names[index] = Some(name);
                Some((value, index as u32))
            })
            .collect();
        // Every stub's name ends in `_plt` (`Self::stub_text`).
        self.keep_unprinted(census, &[plain, aliases], &mut rows, Some("plt"));
        // The stubs are in address order: so are the texts.
        let mut texts: Vec<(u64, Box<str>)> = rows
            .iter()
            .filter_map(|&(_, index)| {
                let name = names[index as usize].take()?;
                Some((self.plt_stubs[index as usize].0, name.into_boxed_str()))
            })
            .collect();
        texts.sort_unstable_by_key(|row| row.0);
        census.stub_texts = Some(texts);
        census.stub_names = rows
            .into_iter()
            .map(|(value, index)| (value, self.plt_stubs[index as usize].0))
            .collect();
        census.stub_names.shrink_to_fit();
    }

    /// The name a symbol the tables do not hold at its address would
    /// print as its own: the released decoding where the name-only
    /// decoder reads it, the decoded spelling otherwise. None for a name
    /// that is no spelling or is a C library function's.
    fn alias_name(
        &self,
        symbol: &str,
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Option<String> {
        let released = display_name(symbol, &self.format);
        let name = match released.starts_with("_Z") {
            true => spell(symbol)?,
            false => released,
        };
        (super::itanium_names::may_be_spelling(&name) && !c_library_name(&name)).then_some(name)
    }

    /// Where `itanium_aliases` lists `symbol` at `address`.
    fn alias_index(&self, address: u64, symbol: &str) -> Option<u32> {
        self.itanium_aliases
            .binary_search_by(|alias| (alias.0, &*alias.1).cmp(&(address, symbol)))
            .ok()
            .map(|index| index as u32)
    }

    /// The slot the PLT stub at `address` jumps through, when `shown` is
    /// the generated name of that address.
    fn plt_stub(&self, address: u64, shown: &str) -> Option<u64> {
        let hex = shown.strip_prefix("sub_")?;
        let index = self
            .plt_stubs
            .binary_search_by_key(&address, |stub| stub.0)
            .ok()?;
        // `sub_` and the address as `{:x}` writes it: lowercase digits
        // without a leading zero.
        let canonical = hex
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            && (hex == "0" || !hex.starts_with('0'));
        (canonical && u64::from_str_radix(hex, 16) == Ok(address)).then(|| self.plt_stubs[index].1)
    }

    /// The name the PLT stub `stub`, which jumps through `slot`, would
    /// print as its own: the name bit 98 prints for a call to it and
    /// `_plt` (`run_all_plt`, `std::terminate_plt`). None where the
    /// tables name the address as a function of its own, where what the
    /// stub jumps to has no name or prints mangled, and where the name is
    /// longer than a printed name or one of the printer's own.
    fn stub_name(
        &self,
        census: &ItaniumCensus,
        stub: u64,
        slot: u64,
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Option<String> {
        let name = self.stub_text(census, stub, slot, spell)?;
        super::itanium_names::may_be_spelling(&name).then_some(name)
    }

    /// [`Self::stub_name`] before it is held against the names of the
    /// printer's own: the text of a stub the census has named.
    fn stub_text(
        &self,
        census: &ItaniumCensus,
        stub: u64,
        slot: u64,
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Option<String> {
        // An import's stub is named by the tables, at the stub or its
        // slot; the stub of an export by the symbol its slot is bound to.
        let at_stub = self.functions.get(&stub);
        if at_stub.is_some_and(|entry| entry.source != NameSource::ImportStub) {
            return None;
        }
        let entry = at_stub
            .map(|entry| (calls::TableName::Function(stub), entry))
            .or_else(|| {
                let entry = self.slots.get(&slot)?;
                Some((calls::TableName::Slot(slot), entry))
            });
        let target = match entry {
            // Only a name printed mangled or a released decoding has
            // another name (`Self::entry_name`).
            Some((which, entry)) if entry.name().starts_with("_Z") || self.any_released() => self
                .entry_name(census, which, entry.name(), spell)
                .unwrap_or_else(|| c_identifier(entry.name())),
            Some((_, entry)) => c_identifier(entry.name()),
            None => {
                let slots = &self.export_slots;
                let index = slots.binary_search_by_key(&slot, |row| row.0).ok()?;
                let symbol = table_name(&slots[index].2, &self.format);
                let definition = calls::TableName::Function(slots[index].1);
                match symbol.starts_with("_Z") {
                    true => self.symbol_name(census, definition, symbol, spell)?,
                    false => c_identifier(symbol),
                }
            }
        };
        if target.is_empty() || target.starts_with("_Z") {
            return None;
        }
        let mut text = target;
        text.push_str("_plt");
        Some(text)
    }

    /// The table spelling of the function or slot entry `which` when
    /// `shown` is the released decoding the tables print for it.
    fn released_table_symbol(&self, which: calls::TableName, shown: &str) -> Option<&str> {
        let entry = match which {
            calls::TableName::Function(address) => self.functions.get(&address)?,
            calls::TableName::Slot(slot) => self.slots.get(&slot)?,
            calls::TableName::Data(_) | calls::TableName::DataSlot(_) => return None,
        };
        (entry.name() == shown || identifier_is(entry.name(), shown))
            .then(|| self.released_symbol(entry))
            .flatten()
    }

    /// The name bit 98 prints for the table name `which` in place of
    /// `shown`, the name the tables print for it: the decoded spelling of
    /// a name printed mangled, or of one whose released decoding another
    /// table spelling prints or is, with its tag where the census says
    /// so. None: `shown` stays.
    fn entry_name(
        &self,
        census: &ItaniumCensus,
        which: calls::TableName,
        shown: &str,
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Option<String> {
        let symbol = match self.itanium_table_symbol(which, shown) {
            Some(symbol) => symbol,
            None => self
                .released_table_symbol(which, shown)
                .filter(|_| census.respells(which))?,
        };
        // Only a spelling no other symbol of the image prints.
        if census.refuses(which) {
            return None;
        }
        let spelled = spell(symbol)?;
        Some(match census.tags(which) {
            true => super::itanium_names::tagged(&spelled, symbol),
            false => spelled,
        })
    }

    /// The table spellings of the names bit 98 prints as `text`, and
    /// whether the answer may lack some: the bound on the image's decoding
    /// work left names mangled, or `work` did not cover the names whose
    /// spelling had to be read again.
    ///
    /// A data name prints decoded only as one identifier
    /// (`itanium_names`), so only such a text finds one.
    pub(crate) fn itanium_spelled(
        &self,
        text: &str,
        work: &mut crate::classes::demangle::Work,
    ) -> (Vec<&str>, bool) {
        let census = self.itanium_census();
        let value = fnv1a(text);
        let mut symbols: Vec<&str> = Vec::new();
        let mut limited = census.limited;
        for (kind, names) in census.spelled.iter().enumerate() {
            if kind >= 2 && !super::literals::identifier(text) {
                continue;
            }
            let first = names.partition_point(|name| name.0 < value);
            for &(_, key) in names[first..].iter().take_while(|name| name.0 == value) {
                let symbol = match kind {
                    0 => self.functions.get(&key).and_then(|e| self.census_symbol(e)),
                    1 => self.slots.get(&key).and_then(|e| self.census_symbol(e)),
                    2 => Self::itanium_data(&self.data, &self.itanium_data_changed, key),
                    _ => {
                        Self::itanium_data(&self.data_slots, &self.itanium_data_slots_changed, key)
                    }
                };
                let Some(symbol) = symbol else { continue };
                if symbols.contains(&symbol) {
                    continue;
                }
                // The value is the text's; the spelling is read to be sure.
                let tags = census.tagged[kind].binary_search(&key).is_ok();
                match super::itanium_names::spell(symbol, work) {
                    Some(spelled) if !tags && spelled == text => symbols.push(symbol),
                    Some(spelled)
                        if tags && super::itanium_names::tagged(&spelled, symbol) == text =>
                    {
                        symbols.push(symbol);
                    }
                    Some(_) => {}
                    None => limited |= work.cut_short(),
                }
            }
        }
        // A symbol the tables do not hold that prints its own name.
        let first = census.alias_own.partition_point(|row| row.0 < value);
        for &(_, index) in census.alias_own[first..]
            .iter()
            .take_while(|row| row.0 == value)
        {
            let Some((_, symbol)) = self.itanium_aliases.get(index as usize) else {
                continue;
            };
            let mut spell = |symbol: &str| super::itanium_names::spell(symbol, work);
            if !symbols.contains(&&**symbol)
                && self.alias_name(symbol, &mut spell).as_deref() == Some(text)
            {
                symbols.push(symbol);
            }
        }
        (symbols, limited)
    }

    /// The PLT stubs bit 98 prints as `text` (`run_all_plt`), ascending.
    pub(crate) fn itanium_stubs_named(&self, text: &str) -> Vec<u64> {
        if !text.ends_with("_plt") || self.plt_stubs.is_empty() {
            return Vec::new();
        }
        let census = self.itanium_census();
        let value = fnv1a(text);
        let first = census.stub_names.partition_point(|row| row.0 < value);
        let mut stubs: Vec<u64> = census.stub_names[first..]
            .iter()
            .take_while(|row| row.0 == value)
            .filter(|&&(_, stub)| self.own_stub_name(census, stub).as_deref() == Some(text))
            .map(|row| row.1)
            .collect();
        stubs.sort_unstable();
        stubs
    }

    /// The name the PLT stub at `stub` prints as its own under bit 98.
    fn own_stub_name(&self, census: &ItaniumCensus, stub: u64) -> Option<String> {
        if let Some(texts) = &census.stub_texts {
            let index = texts.binary_search_by_key(&stub, |row| row.0).ok()?;
            return Some(texts[index].1.to_string());
        }
        census.stubs_named.binary_search(&stub).ok()?;
        self.worked_stub_text(census, stub)
    }

    /// The text of the stub `stub` that `census` names. The census held
    /// the name against every other when it named the stub: only its
    /// text is worked out again.
    fn worked_stub_text(&self, census: &ItaniumCensus, stub: u64) -> Option<String> {
        let index = self
            .plt_stubs
            .binary_search_by_key(&stub, |row| row.0)
            .ok()?;
        let mut spell = |symbol: &str| super::itanium_names::identifier(symbol);
        self.stub_text(census, stub, self.plt_stubs[index].1, &mut spell)
    }

    /// Whether the census reads a C++ name of these tables: a decodable
    /// name of a function, slot or data object, or a symbol of
    /// `itanium_aliases`. Without one it names PLT stubs only.
    fn census_names_cpp(&self) -> bool {
        // A census symbol is one printed mangled or a released decoding.
        let mut entries = self.functions.values().chain(self.slots.values());
        !self.itanium_aliases.is_empty()
            || self.any_released()
            || entries.any(|entry| self.itanium_symbol(entry).is_some())
            || [
                (&self.data, &self.itanium_data_changed),
                (&self.data_slots, &self.itanium_data_slots_changed),
            ]
            .into_iter()
            .any(|(names, changed)| {
                names
                    .keys()
                    .any(|key| Self::itanium_data(names, changed, *key).is_some())
            })
    }

    /// Whether a function or slot entry prints the released decoding of a
    /// mangled name (`Self::released_symbol`), read once.
    fn any_released(&self) -> bool {
        *self.itanium_released.get_or_init(|| {
            let mut entries = self.functions.values().chain(self.slots.values());
            entries.any(|entry| self.released_symbol(entry).is_some())
        })
    }

    /// Every stub of the tables and the name it prints as its own under
    /// bit 98, or `None` for one that keeps its generated name.
    #[cfg(test)]
    pub(crate) fn plt_stub_names(&self) -> Vec<(u64, Option<String>)> {
        let census = self.itanium_census();
        self.plt_stubs
            .iter()
            .map(|&(stub, _)| (stub, self.own_stub_name(census, stub)))
            .collect()
    }

    /// The import stubs whose slot is bound to the export defined at `entry`.
    fn stubs_of(&self, entry: u64) -> Vec<u64> {
        let stubs = self.own_stubs.get_or_init(|| {
            let mut stubs: Vec<(u64, u64)> = self
                .plt_stubs
                .iter()
                .filter_map(|&(stub, slot)| Some((self.slot_definition(slot)?, stub)))
                .chain(self.own_exports.stubs.iter().map(|&(stub, to)| (to, stub)))
                .collect();
            stubs.sort_unstable();
            stubs.shrink_to_fit();
            stubs
        });
        let from = stubs.partition_point(|&(definition, _)| definition < entry);
        stubs[from..]
            .iter()
            .take_while(|&&(definition, _)| definition == entry)
            .map(|&(_, stub)| stub)
            .collect()
    }

    /// The export the image binds this slot of its own to.
    fn slot_definition(&self, slot: u64) -> Option<u64> {
        let at = self.export_slots.partition_point(|row| row.0 < slot);
        let row = self.export_slots.get(at)?;
        (row.0 == slot).then_some(row.1)
    }

    /// The export that a PLT stub or a slot of the image leads to.
    fn own_definition(&self, callee: &Callee<'_>) -> Option<u64> {
        let led = |rows: &[(u64, u64)], from: u64| {
            let at = rows.binary_search_by_key(&from, |row| row.0).ok()?;
            Some(rows[at].1)
        };
        let slot = match *callee {
            Callee::Slot(slot) => match led(&self.own_exports.slots, slot) {
                Some(definition) => return Some(definition),
                None => slot,
            },
            Callee::Address(stub) => {
                if let Some(definition) = led(&self.own_exports.stubs, stub) {
                    return Some(definition);
                }
                let at = self.plt_stubs.partition_point(|row| row.0 < stub);
                self.plt_stubs.get(at).filter(|row| row.0 == stub)?.1
            }
            _ => return None,
        };
        self.slot_definition(slot)
    }

    /// Every stub of an export of the image: the stub, the symbol its
    /// slot is bound to (without a version) and the symbol's definition.
    #[cfg(test)]
    pub(crate) fn plt_stub_exports(&self) -> Vec<(u64, String, u64)> {
        let slots = &self.export_slots;
        self.plt_stubs
            .iter()
            .filter_map(|&(stub, slot)| {
                let index = slots.binary_search_by_key(&slot, |row| row.0).ok()?;
                let symbol = table_name(&slots[index].2, &self.format);
                Some((stub, symbol.to_owned(), slots[index].1))
            })
            .collect()
    }

    /// Whether a table of the image gives the function at `address` a mangled
    /// name of Swift, of any version of the mangling.
    fn is_swift(&self, address: u64) -> bool {
        self.functions.get(&address).is_some_and(|entry| {
            let symbol = table_name(entry.raw(), &self.format);
            // The oldest prefix is `_T0`: a C function may be called `T0`.
            !entry.source.inferred()
                && !symbol.starts_with("T0")
                && crate::demangle_swift::is_swift_symbol(symbol)
        })
    }

    /// The table spelling of a function or slot entry whose printed name
    /// is the released decoding of a mangled Itanium name.
    fn released_symbol<'a>(&self, entry: &'a Entry) -> Option<&'a str> {
        if entry.raw().is_empty() || entry.name().starts_with("_Z") {
            return None;
        }
        Some(table_name(entry.raw(), &self.format)).filter(|symbol| symbol.starts_with("_Z"))
    }

    /// The table spelling of a function or slot entry the census may
    /// hold: a mangled Itanium name, printed mangled or decoded.
    fn census_symbol<'a>(&self, entry: &'a Entry) -> Option<&'a str> {
        self.itanium_symbol(entry)
            .or_else(|| self.released_symbol(entry))
    }

    /// The table entry the symbol of a PLT stub or of an import transfer
    /// is bound to, by the definition or slot `which`, and whether the
    /// entry is bound to that one symbol.
    fn symbol_entry(&self, which: calls::TableName) -> Option<(calls::TableName, &Entry, bool)> {
        // A slot of the tables is bound to its one symbol; a function may
        // be the definition of several (`C1` and `C2`).
        match which {
            calls::TableName::Function(address) => {
                Some((which, self.functions.get(&address)?, false))
            }
            calls::TableName::Slot(slot) => match self.slots.get(&slot) {
                Some(entry) => Some((which, entry, true)),
                // A slot bound to a symbol the image defines: the name is
                // that of the definition.
                None => {
                    let slots = &self.export_slots;
                    let index = slots.binary_search_by_key(&slot, |row| row.0).ok()?;
                    let address = slots[index].1;
                    Some((
                        calls::TableName::Function(address),
                        self.functions.get(&address)?,
                        false,
                    ))
                }
            },
            calls::TableName::Data(_) | calls::TableName::DataSlot(_) => None,
        }
    }

    /// The name bit 98 prints for `symbol`, a mangled Itanium name that is
    /// not what the tables print for `which`: the symbol of a PLT stub
    /// whose definition is the function `which`, or of an import transfer
    /// through the slot `which` (`itanium_names`, "A symbol named from
    /// elsewhere"). `None`: the symbol keeps its mangled name.
    fn itanium_symbol_name(&self, which: calls::TableName, symbol: &str) -> Option<String> {
        if !super::itanium_names::printed_for(&self.format, &self.architecture) {
            return None;
        }
        let symbol = table_name(symbol, &self.format);
        if !symbol.starts_with("_Z") {
            return None;
        }
        self.symbol_entry(which)?;
        let mut spell = |symbol: &str| super::itanium_names::identifier(symbol);
        self.symbol_name(self.itanium_census(), which, symbol, &mut spell)
    }

    /// [`Self::itanium_symbol_name`] of a table spelling, by `census`.
    fn symbol_name(
        &self,
        census: &ItaniumCensus,
        which: calls::TableName,
        symbol: &str,
        spell: &mut dyn FnMut(&str) -> Option<String>,
    ) -> Option<String> {
        let (which, entry, only) = self.symbol_entry(which)?;
        if entry.raw().is_empty() {
            return None;
        }
        let own = table_name(entry.raw(), &self.format);
        if own != symbol {
            // A slot of the tables is bound to no other symbol.
            let calls::TableName::Function(address) = which else {
                return None;
            };
            if only {
                return None;
            }
            // Another symbol the image defines at the entry's address,
            // as its tables say: its own name where that is its alone,
            // and the entry's otherwise. A symbol they do not list there
            // is not named on the word of who asks.
            let index = self.alias_index(address, symbol)?;
            if census.alias_owns(index) {
                return self.alias_name(symbol, spell);
            }
        }
        let printed = entry.name();
        if printed.starts_with("_Z") || census.respells(which) {
            // The census decides the entry's name: the symbol prints it,
            // or stays mangled where the entry's name is not its alone.
            return self.entry_name(census, which, printed, spell);
        }
        // The released profiles print the entry decoded, and no other
        // table spelling prints that text or is it.
        if !own.starts_with("_Z")
            || census.released_bounded
            || !super::itanium_names::may_be_spelling(printed)
        {
            return None;
        }
        // Nor a name the text's layers know a C function by: they type a
        // call to a symbol by its printed name (`library_types`), and a
        // C++ `open(Foo *)` is not the C library's `open`.
        (!c_library_name(printed)).then(|| printed.to_owned())
    }
}

/// Whether the text's layers know a C function by `name`.
fn c_library_name(name: &str) -> bool {
    protos::lookup_exact(Family::Posix, name).is_some()
        || super::library_types::known::openssl(name).is_some()
}

/// The mangled Itanium symbols of `export_slots` that `functions` does
/// not hold at their address (`CalleeNames::itanium_aliases`).
fn itanium_aliases(
    functions: &InputMap<u64, Entry>,
    export_slots: &[(u64, u64, Box<str>)],
    format: &str,
) -> Vec<(u64, Box<str>)> {
    let mut aliases: Vec<(u64, Box<str>)> = export_slots
        .iter()
        .filter_map(|(_, address, symbol)| {
            let symbol = table_name(symbol, format);
            let entry = functions.get(address)?;
            (symbol.starts_with("_Z")
                && !entry.raw().is_empty()
                && table_name(entry.raw(), format) != symbol)
                .then(|| (*address, symbol.into()))
        })
        .collect();
    aliases.sort_unstable();
    aliases.dedup();
    aliases.truncate(ItaniumCensus::MAX_ALIASES);
    aliases.shrink_to_fit();
    aliases
}

#[cfg(test)]
thread_local! {
    /// How often this thread read a census from an image's names.
    pub(crate) static CENSUS_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[path = "itanium_census_store.rs"]
mod census_store;

impl CalleeNames {
    pub fn len(&self) -> usize {
        self.functions.len() + self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Supplies DWARF/PDB callee arities and void-return facts so call-site
    /// argument recovery uses exact parameter counts instead of guessing
    /// incoming registers.
    pub fn set_dwarf_prototypes(
        &mut self,
        debug: &crate::types::model::DebugInfo,
        abi: &crate::types::model::Abi,
    ) {
        use crate::types::model::{DefKind, Location, Ty, TypeDef};

        let mut defs: HashMap<(DefKind, &str), &TypeDef> =
            HashMap::with_capacity(debug.types.len());
        for def in &debug.types {
            defs.entry((def.kind, def.name.as_str())).or_insert(def);
        }

        fn resolve_ty<'a>(
            ty: &'a Ty,
            defs: &HashMap<(DefKind, &str), &'a TypeDef>,
            depth: usize,
        ) -> &'a Ty {
            if depth > 16 {
                return ty;
            }
            match ty {
                Ty::Qualified { ty, .. } => resolve_ty(ty, defs, depth + 1),
                Ty::Named {
                    kind: DefKind::Typedef,
                    name,
                } => defs
                    .get(&(DefKind::Typedef, name.as_str()))
                    .and_then(|d| d.target.as_ref())
                    .map_or(ty, |t| resolve_ty(t, defs, depth + 1)),
                _ => ty,
            }
        }

        fn is_agg(ty: &Ty, defs: &HashMap<(DefKind, &str), &TypeDef>) -> bool {
            matches!(
                resolve_ty(ty, defs, 0),
                Ty::Named {
                    kind: DefKind::Struct | DefKind::Union,
                    ..
                }
            )
        }

        fn is_vec16(ty: &Ty, defs: &HashMap<(DefKind, &str), &TypeDef>) -> bool {
            matches!(
                resolve_ty(ty, defs, 0),
                Ty::Base { name, size: 16, .. } if name.starts_with("__vector")
            )
        }

        fn agg_size(ty: &Ty, defs: &HashMap<(DefKind, &str), &TypeDef>) -> Option<u64> {
            match resolve_ty(ty, defs, 0) {
                Ty::Named {
                    kind: kind @ (DefKind::Struct | DefKind::Union),
                    name,
                } => defs.get(&(*kind, name.as_str())).and_then(|d| d.size),
                _ => None,
            }
        }

        const PPC_INT_REGS: [&str; 8] = [
            "ppc_r3", "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9", "ppc_r10",
        ];
        const PPC_FP_REGS: [&str; 13] = [
            "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8",
            "ppc_f9", "ppc_f10", "ppc_f11", "ppc_f12", "ppc_f13",
        ];
        let cell_ppu = abi.name == "cell-ppu-ilp32";
        let ppc_abi = cell_ppu || abi.name.starts_with("ppc64");
        let positional_slots =
            cell_ppu || abi.name.starts_with("ppc64") || abi.name.starts_with("win64");

        let mut rows: Vec<(u64, CalleeSummary)> = Vec::with_capacity(debug.functions.len());
        let mut param_orders: Vec<(u64, Vec<&'static str>)> = Vec::new();
        for func in &debug.functions {
            if func.low == 0 {
                continue;
            }
            let returns_agg = cell_ppu
                && func
                    .signature
                    .ret
                    .as_ref()
                    .is_some_and(|r| is_agg(r, &defs));
            let snc_sret_trap = cell_ppu
                && matches!(
                    func.params.first().map(|p| &p.location),
                    Some(Location::Register { name }) if name == "r4"
                );
            let hidden_ret = returns_agg || snc_sret_trap;
            let mut slots: usize = usize::from(hidden_ret);
            let mut gpr_mask: u16 = if hidden_ret { 1 } else { 0 };
            let mut float_count: usize = 0;
            let mut float_seq: usize = 0;
            let mut ordered_regs: Vec<&'static str> = Vec::new();
            if ppc_abi && hidden_ret {
                ordered_regs.push(PPC_INT_REGS[0]);
            }
            for param in &func.params {
                if let Location::Register { name: reg } = &param.location {
                    if let Some(rest) = reg.strip_prefix('r')
                        && let Ok(n) = rest.parse::<usize>()
                        && (3..=10).contains(&n)
                    {
                        let idx = n - 3;
                        gpr_mask |= 1u16 << idx;
                        slots = slots.max(idx + 1);
                        if ppc_abi && !ordered_regs.contains(&PPC_INT_REGS[idx]) {
                            ordered_regs.push(PPC_INT_REGS[idx]);
                        }
                        continue;
                    }
                    if let Some(rest) = reg.strip_prefix('f')
                        && let Ok(n) = rest.parse::<usize>()
                        && (1..=13).contains(&n)
                    {
                        if n <= 8 {
                            float_count = float_count.max(n);
                        }
                        float_seq = float_seq.max(n);
                        if ppc_abi && !ordered_regs.contains(&PPC_FP_REGS[n - 1]) {
                            ordered_regs.push(PPC_FP_REGS[n - 1]);
                        }
                        if positional_slots {
                            slots += 1;
                        }
                        continue;
                    }
                }
                let resolved = resolve_ty(&param.ty, &defs, 0);
                if is_vec16(resolved, &defs) {
                    if cell_ppu {
                        slots = (slots + 1) & !1;
                        slots += 2;
                    } else {
                        slots += 1;
                    }
                } else if is_agg(resolved, &defs) {
                    let sz = agg_size(resolved, &defs).unwrap_or(8);
                    // Only the first 8 GPR slots exist; cap loop iterations to avoid
                    // DoS on crafted `DW_AT_byte_size` near `u64::MAX`.
                    let cnt = (sz.min(64) as usize).max(1).div_ceil(8);
                    for k in 0..cnt {
                        if slots + k < 8 {
                            gpr_mask |= 1u16 << (slots + k);
                            if ppc_abi && !ordered_regs.contains(&PPC_INT_REGS[slots + k]) {
                                ordered_regs.push(PPC_INT_REGS[slots + k]);
                            }
                        }
                    }
                    slots = slots.saturating_add(cnt);
                } else if matches!(
                    resolved,
                    Ty::Base {
                        encoding: crate::types::model::Encoding::Float,
                        ..
                    }
                ) {
                    if ppc_abi && float_seq < PPC_FP_REGS.len() {
                        let reg = PPC_FP_REGS[float_seq];
                        if !ordered_regs.contains(&reg) {
                            ordered_regs.push(reg);
                        }
                    }
                    float_seq += 1;
                    float_count = (float_count + 1).min(8);
                    if positional_slots {
                        slots += 1;
                    }
                } else {
                    if slots < 8 {
                        gpr_mask |= 1u16 << slots;
                        if ppc_abi && !ordered_regs.contains(&PPC_INT_REGS[slots]) {
                            ordered_regs.push(PPC_INT_REGS[slots]);
                        }
                    }
                    slots += 1;
                }
            }
            let float_mask = if float_count >= 8 {
                0xff
            } else {
                (1u8 << float_count).wrapping_sub(1)
            };
            let resolved_ret = func.signature.ret.as_ref().map(|r| resolve_ty(r, &defs, 0));
            let is_void = !hidden_ret && matches!(resolved_ret, None | Some(Ty::Void));
            let float_return = if hidden_ret {
                Some(None)
            } else {
                match resolved_ret {
                    Some(Ty::Base {
                        encoding: crate::types::model::Encoding::Float,
                        size,
                        ..
                    }) => Some(
                        u16::try_from(*size)
                            .ok()
                            .and_then(|s| super::calls::FloatLane::of_bits(s * 8)),
                    ),
                    _ => Some(None),
                }
            };
            if ppc_abi && !ordered_regs.is_empty() {
                param_orders.push((func.low, ordered_regs));
            }
            rows.push((
                func.low,
                CalleeSummary {
                    parameters: slots.min(32) as u8,
                    gpr_mask,
                    float_mask,
                    variadic: func.signature.variadic,
                    returns_void: is_void,
                    known_void: Some(is_void),
                    float_return,
                    libc_row: None,
                    from_dwarf: true,
                },
            ));
        }
        self.dwarf_prototypes = rows.into_iter().collect();
        self.dwarf_param_order = param_orders.into_iter().collect();
    }

    /// Populate interprocedural callee summaries (`gpr_mask`, `float_mask`,
    /// `returns_void`) directly from analyzed PowerPC64 / Cell PPU graphs with
    /// zero debug information. Preserves any DWARF prototypes already set.
    ///
    /// - **Caller-side return-use check:** walks every direct `bl target`
    ///   instruction across `graphs`; if a callee has at least one direct
    ///   caller and *no* caller reads `r3` or `f1` before overwriting it, the
    ///   callee is marked `returns_void = true`.
    /// - **Callee-side parameter reads:** lifts each callee's entry block
    ///   sequence to record which `ppc_r3..ppc_r10` and `ppc_f1..ppc_f8`
    ///   registers are read before written.
    pub fn infer_stripped_summaries(&mut self, graphs: &[(u64, crate::analysis::FunctionGraph)]) {
        use std::collections::HashMap;

        // Solve callee-side parameter live-ins (`r3..r10`, `f1..f8`) to a
        // bottom-up fixed point over the whole-program call-graph SCCs, seeded
        // with authoritative DWARF prototypes. Handles arbitrary-depth
        // forwarding chains and mutually recursive SCCs in O(V + E).
        let graph_by_addr: HashMap<u64, &crate::analysis::FunctionGraph> =
            graphs.iter().map(|(a, g)| (*a, g)).collect();
        let mut seeds: HashMap<u64, (u16, u8, bool)> =
            HashMap::with_capacity(self.dwarf_prototypes.len());
        for (&addr, summary) in &self.dwarf_prototypes {
            seeds.insert(addr, (summary.gpr_mask, summary.float_mask, false));
        }
        let call_graph = super::interproc::CallGraph::from_graphs(graphs);
        let save_millicode = &self.power_save_millicode;
        let param_masks = call_graph.solve_bottom_up(seeds, 6, |addr, cur| {
            let graph = graph_by_addr.get(&addr)?;
            ppc_callee_param_reads(graph, save_millicode, Some(cur))
        });

        // Pass 3: Caller-side return-register liveness after every direct
        // `bl target` call across all functions.
        // Map: target -> (explicit_r3_reads, explicit_f1_reads, decisive_kills)
        let mut caller_uses: HashMap<u64, (u32, u32, u32)> = HashMap::with_capacity(graphs.len());
        for (_, graph) in graphs {
            let block_by_start: HashMap<u64, usize> = graph
                .blocks
                .iter()
                .enumerate()
                .map(|(idx, b)| (b.start, idx))
                .collect();

            for (b_idx, block) in graph.blocks.iter().enumerate() {
                for (i_idx, rec) in block.instructions.iter().enumerate() {
                    if rec.flow != "call" || rec.size != 4 || rec.bytes.byte_len() != 4 {
                        continue;
                    }
                    let mut raw = [0u8; 4];
                    if crate::ir::decode_hex_into(&rec.bytes, &mut raw) != Some(4) {
                        continue;
                    }
                    let word = u32::from_be_bytes(raw);
                    if (word >> 26) != 18 || (word & 1) == 0 {
                        continue;
                    }
                    let li = (((word & 0x03ff_fffc) as i32) << 6) >> 6;
                    let target = if (word & 2) != 0 {
                        (li as i64) as u64
                    } else {
                        rec.address.wrapping_add_signed(li as i64)
                    };
                    if self.power_save_millicode.contains_key(&target) {
                        continue;
                    }
                    let (reads_r3, reads_f1, killed_r3, _killed_f1) = ppc_caller_reads_return(
                        graph,
                        &block_by_start,
                        b_idx,
                        i_idx + 1,
                        &self.power_save_millicode,
                        &param_masks,
                    );
                    let entry = caller_uses.entry(target).or_insert((0, 0, 0));
                    if reads_r3 {
                        entry.0 = entry.0.saturating_add(1);
                    }
                    if reads_f1 {
                        entry.1 = entry.1.saturating_add(1);
                    }
                    if !reads_r3 && !reads_f1 && killed_r3 {
                        entry.2 = entry.2.saturating_add(1);
                    }
                }
            }
        }

        // Materialize stripped summaries for functions without DWARF prototypes.
        let family = Family::for_format(&self.format);
        let ppc_abi = matches!(
            self.architecture.as_str(),
            "cell_ppu" | "cell-ppu" | "ppc64" | "ppc64le" | "powerpc64" | "powerpc64le"
        );
        let data_model = super::abi::AbiId::SysvAmd64.model().data_model;
        let mut inferred: Vec<(u64, CalleeSummary)> = Vec::with_capacity(graphs.len());
        let mut itanium_orders: Vec<(u64, Vec<&'static str>)> = Vec::new();
        for (addr, _graph) in graphs {
            if self.dwarf_prototypes.contains_key(addr) {
                continue;
            }
            let Some(&(mut gpr_mask, mut float_mask, is_tail_forwarder)) = param_masks.get(addr)
            else {
                continue;
            };
            let raw_sym = self.functions.get(addr).map(Entry::raw);
            let bare_sym = raw_sym.map(|s| s.strip_prefix('.').unwrap_or(s));
            let libc_lookup = bare_sym
                .zip(family)
                .and_then(|(bare, fam)| protos::lookup(fam, None, bare));
            let wide_variadic_fixed = bare_sym.and_then(|bare| match bare {
                "swprintf" => Some(3u8),
                "fwprintf" | "swscanf" | "fwscanf" => Some(2u8),
                "wprintf" | "wscanf" => Some(1u8),
                _ => None,
            });
            let mut variadic = false;
            let mut libc_row = None;
            let mut parameters = if gpr_mask != 0 {
                (16 - gpr_mask.leading_zeros()) as u8
            } else {
                0
            };
            if let Some(found) = &libc_lookup
                && found.prototype.is_variadic()
                && let Some(proto) = convert(found.prototype, &self.format, &self.architecture)
            {
                variadic = true;
                parameters = proto.parameters;
                gpr_mask = (1u16 << parameters.min(8)).wrapping_sub(1);
                float_mask = 0;
                libc_row = Some(proto.row);
            } else if let Some(fixed) = wide_variadic_fixed {
                variadic = true;
                parameters = fixed;
                gpr_mask = (1u16 << fixed.min(8)).wrapping_sub(1);
                float_mask = 0;
            }

            let caller_info = caller_uses.get(addr).copied();
            let (returns_void, known_void) = match caller_info {
                // At least one caller explicitly read `r3` or `f1`: definitely non-void.
                Some((r3, f1, _)) if r3 > 0 || f1 > 0 => (false, Some(false)),
                // Zero callers ever read `r3`/`f1`, and multiple independent
                // callers explicitly overwrote `r3` without reading it: `void`.
                Some((0, 0, kills)) if kills >= 2 => (true, Some(true)),
                Some((0, 0, 1)) => (true, None),
                _ => (false, None),
            };
            let float_return = match caller_info {
                Some((0, f1, _)) if f1 > 0 => {
                    let lane = libc_lookup
                        .as_ref()
                        .and_then(|found| {
                            match found.prototype.result_kinds(data_model).as_slice() {
                                [super::abi::ParamKind::Float { bytes }] => {
                                    super::calls::FloatLane::of_bits(u16::from(*bytes) * 8)
                                }
                                _ => None,
                            }
                        })
                        .unwrap_or(super::calls::FloatLane::Double);
                    Some(Some(lane))
                }
                Some((r3, 0, _)) if r3 > 0 => Some(None),
                Some((0, 0, kills)) if kills >= 2 => Some(None),
                _ => libc_lookup.as_ref().and_then(|found| {
                    match found.prototype.result_kinds(data_model).as_slice() {
                        [super::abi::ParamKind::Float { bytes }] => {
                            Some(super::calls::FloatLane::of_bits(u16::from(*bytes) * 8))
                        }
                        [] | [super::abi::ParamKind::Integer { .. }] => Some(None),
                        _ => None,
                    }
                }),
            };
            if is_tail_forwarder && parameters == 0 && float_mask == 0 && !variadic {
                continue;
            }
            if ppc_abi
                && !variadic
                && float_mask != 0
                && !self.dwarf_param_order.contains_key(addr)
                && let Some(raw) = raw_sym
                && let Some(order) = itanium_ppc_param_order(raw, gpr_mask, float_mask)
            {
                itanium_orders.push((*addr, order));
            }
            inferred.push((
                *addr,
                CalleeSummary {
                    parameters,
                    gpr_mask,
                    float_mask,
                    variadic,
                    returns_void,
                    known_void,
                    float_return,
                    libc_row,
                    from_dwarf: false,
                },
            ));
        }

        for (addr, summary) in inferred {
            self.dwarf_prototypes.entry(addr).or_insert(summary);
        }
        for (addr, order) in itanium_orders {
            self.dwarf_param_order.entry(addr).or_insert(order);
        }
    }

    /// The name of the function or stub that starts at `address`, and where
    /// it was read.
    pub fn function(&self, address: u64) -> Option<(&str, NameSource)> {
        self.functions
            .get(&address)
            .map(|entry| (entry.name(), entry.source))
    }

    /// Every routine `crate::libid` named, with its name and rule, by
    /// address.
    pub fn identified(&self) -> Vec<(u64, &str, &'static str)> {
        let mut found: Vec<(u64, &str, &'static str)> = self
            .identified
            .iter()
            .filter_map(|(&address, &rule)| {
                let entry = self.functions.get(&address)?;
                (entry.source == NameSource::Identified).then_some((address, entry.name(), rule))
            })
            .collect();
        found.sort_unstable();
        found
    }

    /// 64-bit PowerPC ELFv2: a call to a function's local entry point (its
    /// global entry plus the two-instruction TOC setup) names the function.
    /// The alias is inferred from that code pattern at the named start.
    fn power_local_entries(&mut self, image: &Image) {
        let Some(variant) = crate::power::Variant::for_architecture(&image.info.architecture)
        else {
            return;
        };
        if !variant.wide() || image.is_power_elfv1() {
            return;
        }
        let starts: Vec<u64> = self.functions.keys().copied().collect();
        let mut aliased = BTreeSet::new();
        for start in starts {
            let Some(local) = start.checked_add(8) else {
                continue;
            };
            if self.functions.contains_key(&local) {
                continue;
            }
            let Ok(bytes) = image.read_code(start, 8) else {
                continue;
            };
            if bytes.len() == 8
                && crate::power::global_entry(variant, local, &bytes) == Some(start)
                && let Some(entry) = self.functions.get(&start).cloned()
            {
                self.functions.insert(local, entry);
                aliased.insert(start);
            }
        }
        // An ELFv2 local entry carries the global entry's name. Neither
        // address can be represented by that identifier alone.
        self.exact_starts.retain(|start| !aliased.contains(start));
    }

    /// The name of the import bound to a pointer slot.
    pub fn slot(&self, address: u64) -> Option<&str> {
        self.slots.get(&address).map(Entry::name)
    }

    /// A failed attempt to open the snapshot has neither field. A table
    /// cached for this same store and binary still has the image's facts.
    pub(crate) fn has_elf_i386_image(&self) -> bool {
        self.format == "elf" && self.architecture == "i386" && !self.elf_i386_symbols_unavailable
    }

    /// The image supplied its floating-point ABI when the names were built.
    /// Both a soft-float ABI and incomplete symbol tables are valid here.
    pub(crate) fn has_elf_arm_image(&self) -> bool {
        self.format == "elf" && self.architecture == "arm"
    }

    /// Build the names of an image. `tables` is the store root and the
    /// verified snapshot the image was opened from; without it only the
    /// tables the image handle reads are used.
    pub fn build(image: &Image, tables: Option<(&Path, &Path)>) -> Self {
        Self::build_with_tables(
            image,
            tables.map(|(root, snapshot)| CalleeTables::Stored(root, snapshot)),
        )
    }

    fn build_with_tables(image: &Image, tables: Option<CalleeTables<'_>>) -> Self {
        let mut builder = Builder {
            format: image.info.format.clone(),
            ..Builder::default()
        };
        builder.go(image);
        match image.info.format.as_str() {
            "pe" => {
                builder.pe(image);
                if let Some(CalleeTables::Stored(root, snapshot)) = tables {
                    builder.pe_guard(root, snapshot);
                }
                builder.pe_guard_without_load_config(
                    image,
                    match tables {
                        Some(CalleeTables::Stored(root, snapshot)) => Some((root, snapshot)),
                        _ => None,
                    },
                );
                builder.pe_thunks(image);
                builder.pe32_thunks(image);
                builder.msvc_x64_helpers(image);
                builder.pe_delay_thunks(image);
                builder.library_routines(image);
                builder.pe_vtables(image);
            }
            "elf" | "macho" => {
                builder.power_save_millicode = crate::power_ir::scan_save_millicode(image);
                builder.power_toc = image.power_toc();
                builder.power_got = image.power_got_region();
                match tables {
                    Some(tables) => {
                        builder.symbols(image, tables);
                        builder.library_routines(image);
                        builder.loader_stubs(image);
                    }
                    None => builder.partial = true,
                }
            }
            crate::gba::FORMAT => {
                for (address, size, name) in crate::gba::data_names() {
                    builder.data.push((address, name));
                    builder.data_sizes.push((address, size));
                }
            }
            "raw_region" => {
                builder.power_save_millicode = crate::power_ir::scan_save_millicode(image);
            }
            _ => {}
        }
        // Objective-C metadata names method IMPs and msgSend stubs that a
        // symbol table does not, and maps selector references.
        let (selectors, classes) = builder.objc(image);
        let strings = match tables {
            Some(tables) if image.go_call_index().is_none() => {
                // The sections stay in the verified capture the handle
                // reads, when it reads one of exactly this snapshot.
                let capture = match tables {
                    CalleeTables::Stored(_, snapshot) => image
                        .owned_snapshot()
                        .and_then(|owned| owned.capture_reader(snapshot)),
                    CalleeTables::Compact(_) => None,
                };
                builder.string_sections(tables, capture, false)
            }
            _ => StringSections::default(),
        };
        // Mach-O log-format strings (`__oslogstring`), read by the
        // readable-structure layer only.
        let log_strings = match tables {
            Some(tables) if image.info.format == "macho" && image.go_call_index().is_none() => {
                builder.string_sections(tables, None, true)
            }
            _ => StringSections::default(),
        };
        let mut names = builder.finish(image);
        names.power_local_entries(image);
        names.objc_selectors = selectors;
        names.objc_classes = classes;
        names.strings = strings;
        names.log_strings = log_strings;
        names.dyld = image.dyld_cache_view().cloned().map(DyldView);
        names.entry_signature = entry_signature(image);
        names.other_c_library = image.info.format == "elf"
            && image.info.architecture == "x86_64"
            && !image.elf_gnu_c_library();
        names.runtime_starts = runtime_starts(image);
        let (cf_strings, data_sections) = match tables {
            Some(tables) if image.info.format == "macho" => macho_sections(tables),
            _ => Default::default(),
        };
        names.address_book = super::names::AddressBook::build(image, &cf_strings, &data_sections);
        if image.info.format == "macho" && tables.is_some() {
            (names.import_pointers, names.constant_data) = macho_layer_facts(image);
        }
        names.gba_rom = crate::gba_rom::RomReader::new(image);
        names.forwarded_entry = names
            .entry_signature
            .filter(|(_, row)| *row == super::library_types::DRIVER_ENTRY_ROW)
            .and_then(|(entry, _)| forwarded_driver_entry(image, entry));
        names
    }

    /// Scope the verified imports to the graph that supplied the call targets.
    pub(crate) fn with_macho_preview_stack_failure<T>(
        &mut self,
        image: &Image,
        targets: &[u64],
        render: impl FnOnce(&Self) -> T,
    ) -> T {
        let mut inserted = Vec::new();
        for (address, raw) in image.macho_stack_failure_stubs(targets) {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.functions.entry(address)
            {
                entry.insert(Entry::new(
                    &display_name(raw, &self.format),
                    raw,
                    // Match the prototype lookup used by durable Mach-O stubs.
                    None,
                    NameSource::ImportStub,
                ));
                inserted.push(address);
            }
        }
        let result = render(self);
        for address in inserted {
            self.functions.remove(&address);
        }
        result
    }

    fn void_names(&self) -> &VoidNames {
        use super::void_callees::{is_declared, is_operator_delete};
        self.void_names.get_or_init(|| {
            let family = Family::for_format(&self.format);
            let mut names = VoidNames::default();
            let symbol = |entry: &Entry| -> String {
                let raw = entry.raw();
                let bare = raw.strip_prefix('_').filter(|_| self.format == "macho");
                bare.unwrap_or(raw).to_owned()
            };
            // ELF puts a version behind the name.
            let runtime = |symbol: &str| {
                let name = symbol.split('@').next().unwrap_or(symbol);
                // The runtime of GNUstep gives the value back.
                let other = self.format != "macho" && name == "objc_storeStrong";
                family == Some(Family::Posix) && !other && protos::returns_nothing(name)
            };
            for (&address, entry) in &self.functions {
                let library = match entry.source {
                    NameSource::ImportStub => true,
                    NameSource::JumpThunk => entry.library.is_some(),
                    NameSource::Export => self.format == "pe",
                    NameSource::Symbol | NameSource::LocalSymbol => false,
                    // Inferred, or not the names of functions.
                    _ => continue,
                };
                let symbol = symbol(entry);
                if library && runtime(&symbol) {
                    names.runtime.push(address);
                }
                if is_operator_delete(&symbol)
                    || library && is_declared(family, entry.library.as_deref(), &symbol)
                {
                    names.functions.push(address);
                } else if !library
                    && let Some(row) =
                        family.and_then(|family| protos::lookup_exact(family, &symbol))
                    && !row.is_unprototyped()
                    && row.return_type().is_void()
                {
                    names.own.push(address);
                }
            }
            for (&slot, entry) in &self.slots {
                if entry.source == NameSource::ImportSlot && runtime(&symbol(entry)) {
                    names.runtime_slots.push(slot);
                }
                if entry.source == NameSource::ImportSlot
                    && is_declared(family, entry.library.as_deref(), &symbol(entry))
                {
                    names.slots.push(slot);
                }
            }
            for list in [
                &mut names.functions,
                &mut names.slots,
                &mut names.runtime,
                &mut names.runtime_slots,
                &mut names.own,
            ] {
                list.sort_unstable();
                list.shrink_to_fit();
            }
            names
        })
    }

    /// Whether an import stub that is not in the table of names
    /// (`CalleeSource::pe32_import_thunk`) leads to a function declared without
    /// a result.
    fn stub_declared_void(&self, address: u64) -> bool {
        let family = Family::for_format(&self.format);
        self.pe32_import_thunk(address).is_some_and(|stub| {
            // An ELF file names no library.
            let library = Some(stub.library.as_str()).filter(|library| !library.is_empty());
            let name = stub.name.as_deref();
            name.is_some_and(|name| super::void_callees::is_declared(family, library, name))
        })
    }

    /// What the function at `address` leaves in the integer result register, by
    /// its code (`void_callees::resolve`). `runtime` counts the functions that
    /// the headers of a runtime declare without a result.
    fn left_by(&self, address: u64, runtime: bool) -> Left {
        use super::void_callees::Place;
        let declared = |place| {
            let callee = match place {
                Place::Address(address) => Callee::Address(address),
                Place::Slot(slot) => Callee::Slot(slot),
            };
            self.declared_void(&callee) || runtime && self.runtime_void(&callee)
        };
        let named = |address: u64| self.void_names().own.binary_search(&address).is_ok();
        // The result of such a function is in the memory of its caller.
        let stores = |address| {
            self.result_address(address, true).is_some_and(|answer| {
                answer.address == super::result_addresses::ResultAddress::Stores
                    && !answer.result_read
                    && !answer.swift
            })
        };
        let reads = self.reads.as_ref();
        reads.map_or(Left::Unknown, |reads| {
            reads.left_by((address, runtime), declared, named, stores, |address| {
                self.shows_argument(address)
            })
        })
    }

    /// Whether the function at `address`, which leaves its first argument in the
    /// result register and no value of its own, has a result all the same: by the
    /// declaration of its name, or because a caller uses the register behind a
    /// call and nothing says that the value is the caller's own
    /// (`shared_results`).
    fn shows_argument(&self, address: u64) -> bool {
        use super::library_types::{OwnResult, own_symbol_result};
        use super::pair_results::ResultUse;
        // As `shared_results` asks for the function itself.
        let convention = calls::convention_for_image(&self.format, &self.architecture);
        let wide =
            convention.is_some_and(|convention| calls::stack_argument_slot_bytes(convention) == 8);
        if let Some(declared) = own_symbol_result(self, &self.format, wide, address) {
            return declared != OwnResult::Void;
        }
        let read = CalleeSource::result_read(self, address);
        read.is_some_and(|read| !read.kept && read.by != ResultUse::KeptWithOthers)
    }

    /// Whether an entry is a function of a library.
    fn library_call(&self, entry: &Entry) -> bool {
        match entry.source {
            NameSource::ImportStub | NameSource::ImportSlot => true,
            NameSource::JumpThunk => entry.library.is_some(),
            // A DLL's exports are the documented entry points of a system
            // library; other images' own symbols may reuse a library name.
            NameSource::Export => self.format == "pe",
            _ => false,
        }
    }

    /// The declaration of the import `callee` names, whatever registers its
    /// parameters are in ([`convert`] has none for a parameter outside the
    /// integer registers). In a PE image the import table has to bind the
    /// name to a library that exports it.
    fn declaration(&self, callee: &Callee<'_>) -> Option<protos::Prototype> {
        let (library, symbol) = match *callee {
            Callee::Import { library, name, .. } => (Some(library), name?),
            Callee::Address(_) | Callee::Slot(_) => {
                let entry = match callee {
                    Callee::Address(address) => self.functions.get(address)?,
                    Callee::Slot(slot) => self.slots.get(slot)?,
                    Callee::Import { .. } => return None,
                };
                if !self.library_call(entry) {
                    return None;
                }
                (entry.library.as_deref(), entry.raw())
            }
        };
        let symbol = match self.format.as_str() {
            "macho" => symbol.strip_prefix('_').unwrap_or(symbol),
            _ => symbol,
        };
        let family = Family::for_format(&self.format)?;
        let found = protos::lookup(family, library, symbol)?;
        let bound = self.format != "pe" || found.basis == protos::MatchBasis::LibrarySymbol;
        (bound && found.name.stack_bytes_agree != Some(false)).then_some(found.prototype)
    }

    /// The library of [`Self::plain_stub_libraries`] for the stub `entry` at
    /// `address`, where the outputs of the running function know it.
    fn plain_stub_library(&self, address: u64, entry: &Entry) -> Option<&str> {
        if entry.source != NameSource::ImportStub || !PLAIN_STUBS.with(std::cell::Cell::get) {
            return None;
        }
        self.plain_stub_libraries.get(&address).map(Box::as_ref)
    }

    fn library_prototype(&self, entry: &Entry) -> Option<Prototype> {
        if !self.library_call(entry) {
            return None;
        }
        let contract = || system_contract(entry.library.as_deref()?, entry.raw());
        if self.format == "macho" && entry.source == NameSource::ImportStub {
            // The stub library is newly attached only for an exact runtime
            // binding. Reserved rows let archived profiles ignore it.
            contract().or_else(|| self.prototype_for(entry.library.as_deref(), entry.raw()))
        } else {
            self.prototype_for(entry.library.as_deref(), entry.raw())
                .or_else(|| (self.format == "macho").then(contract).flatten())
        }
    }

    /// The platform convention of an AArch64 or hard-float ARM32 image.
    fn arm_abi(&self) -> Option<AbiId> {
        if !matches!(self.architecture.as_str(), "aarch64" | "arm") {
            return None;
        }
        calls::arm::platform(&self.format, &self.architecture, self.arm32_vfp_arguments)
    }

    /// What the declaration of the import the stub at `stub` reaches says
    /// of its vector registers.
    fn declared_vector_reads(
        &self,
        stub: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::arm_vectors::Reads> {
        // No declaration describes a Go function.
        if convention == crate::ir::CallConvention::GoInternalArm64 {
            return None;
        }
        let abi = match convention {
            crate::ir::CallConvention::SysvAmd64 => AbiId::SysvAmd64,
            _ => self.arm_abi()?,
        };
        let callee = self.stub_callee(stub);
        let prototype = self
            .fixed_prototype(&callee, None)
            .or_else(|| self.prototype(&callee))?;
        match abi {
            AbiId::SysvAmd64 => calls::x64::declared_reads(prototype),
            abi => calls::arm::declared_reads(prototype, abi),
        }
    }

    /// The import the stub at `address` of an AArch64 PE image jumps to
    /// (`analysis::import_stub_slot`). The stub is read when a call of it is
    /// shown; `Pe32ImportThunks` says which profiles ask.
    fn arm64_pe_stub(&self, address: u64) -> Option<calls::Pe32ImportThunk> {
        if self.format != "pe" || self.architecture != "aarch64" {
            return None;
        }
        let image = self.reads.as_ref()?.image()?;
        let slot = crate::analysis::import_stub_slot(image, address)?;
        let target = image.pe_import_index().ok().flatten()?.get(&slot)?;
        image
            .capture_failure()
            .is_none()
            .then(|| calls::Pe32ImportThunk {
                slot,
                library: target.library.text.clone(),
                name: target
                    .name
                    .map(|name| name.text)
                    .filter(|name| !name.is_empty()),
                ordinal: target.ordinal,
            })
    }

    /// The import stub at `address`, as its declaration is asked for: an
    /// AArch64 PE image names the slot, not the stub, and an ARM32 ELF image
    /// the import alone (`loader_stubs`).
    fn stub_callee(&self, address: u64) -> Callee<'_> {
        if self.format == "elf"
            && self.architecture == "arm"
            && let Some(import) = self.pe32_thunks.get(&address)
        {
            return import.callee();
        }
        match self.arm64_pe_stub(address) {
            Some(import) => Callee::Slot(import.slot),
            None => Callee::Address(address),
        }
    }

    /// The integer argument registers that the declaration of the import the
    /// stub at `stub` reaches puts something in, as a mask over
    /// [`calls::argument_registers`], where [`CalleeSource::prototype`] has no
    /// answer because a parameter is a floating-point number. `pow` reads none
    /// of them, and `ldexp` the one its `int` is in.
    fn integer_parameters(&self, stub: u64, convention: crate::ir::CallConvention) -> Option<u32> {
        use crate::ir::CallConvention::{GoInternalAmd64, GoInternalArm64};
        // No declaration describes a Go function.
        if matches!(convention, GoInternalAmd64 | GoInternalArm64) {
            return None;
        }
        // The convention of the file, whatever the question is asked under:
        // the lift gives the calls of a hard-float file the base variant.
        let abi = match self.architecture.as_str() {
            "arm" if self.arm32_core_numbers => AbiId::Aapcs32,
            "arm" | "aarch64" => self.arm_abi()?,
            _ => AbiId::default_for(&self.format, &self.architecture)?,
        };
        let declared = self.fixed_prototype(&self.stub_callee(stub), None)?;
        let row = protos::by_row_id(protos::RowId(declared.row))?;
        integer_registers(row, abi, calls::argument_registers(convention))
    }

    /// The argument registers of `convention` that the import the stub at
    /// `stub` reaches may read, by its declaration. What an import takes behind
    /// its named parameters is not known.
    fn import_reads(&self, stub: u64, convention: crate::ir::CallConvention) -> Option<u32> {
        let Some(prototype) = self.prototype(&self.stub_callee(stub)) else {
            return self.integer_parameters(stub, convention);
        };
        match prototype.parameters {
            _ if prototype.variadic => None,
            count @ 0..=31 => Some((1u32 << count) - 1),
            _ => Some(u32::MAX),
        }
    }

    /// The declaration of the library function an import names, when it
    /// passes a parameter in a vector register (`calls::arm::declared`).
    fn arm_declaration(&self, entry: &Entry, abi: AbiId) -> Option<Prototype> {
        let import = match entry.source {
            NameSource::ImportStub | NameSource::ImportSlot => true,
            NameSource::JumpThunk => entry.library.is_some(),
            _ => false,
        };
        if !import {
            return None;
        }
        self.arm_row(entry.library.as_deref(), entry.raw(), abi)
    }

    /// [`Self::arm_declaration`] of the import `name` of `library`.
    fn arm_row(&self, library: Option<&str>, name: &str, abi: AbiId) -> Option<Prototype> {
        let symbol = match self.format.as_str() {
            "macho" => name.strip_prefix('_').unwrap_or(name),
            _ => name,
        };
        let family = Family::for_format(&self.format)?;
        let found = protos::lookup(family, library, symbol)?;
        calls::arm::declared(found.prototype, abi)
    }

    fn prototype_for(&self, library: Option<&str>, symbol: &str) -> Option<Prototype> {
        if self.format == "pe"
            && let Some(library) = library
        {
            return self.import_row(library, symbol).prototype;
        }
        let family = Family::for_format(&self.format)?;
        let symbol = match self.format.as_str() {
            "macho" => symbol.strip_prefix('_').unwrap_or(symbol),
            _ => symbol,
        };
        self.declared(&protos::lookup(family, library, symbol)?)
    }

    fn declared(&self, found: &protos::Lookup) -> Option<Prototype> {
        // A `name@N` decoration whose byte count contradicts the row says
        // the row is not this function's declaration.
        if found.name.stack_bytes_agree == Some(false) {
            return None;
        }
        convert(found.prototype, &self.format, &self.architecture)
    }

    /// The declaration of the library function an import of an x86-64 ELF
    /// or Mach-O image names, when it fixes the place of every parameter,
    /// and whether one of them is in an XMM register. It is taken on the
    /// terms of [`Self::library_prototype`], which has no answer for one
    /// with a floating-point parameter.
    fn import_declaration(&self, entry: &Entry) -> Option<(Prototype, bool)> {
        let import = match entry.source {
            NameSource::ImportStub | NameSource::ImportSlot => true,
            NameSource::JumpThunk => entry.library.is_some(),
            _ => false,
        };
        if !import {
            return None;
        }
        self.declared_import(entry.library.as_deref(), entry.raw())
    }

    /// [`Self::import_declaration`] of the import `name` of `library`.
    fn declared_import(&self, library: Option<&str>, name: &str) -> Option<(Prototype, bool)> {
        let mut rows = self
            .import_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = rows.libraries.get(library.unwrap_or_default());
        if let Some(row) = held.and_then(|symbols| symbols.get(name)) {
            return row.fixed;
        }
        let symbol = match self.format.as_str() {
            "macho" => name.strip_prefix('_').unwrap_or(name),
            _ => name,
        };
        let convention = calls::convention_for_image(&self.format, &self.architecture)?;
        let family = Family::for_format(&self.format)?;
        let fixed = protos::lookup(family, library, symbol)
            .filter(|found| found.name.stack_bytes_agree != Some(false))
            .and_then(|found| calls::x64::fixed_and_floats(found.prototype, convention));
        rows.insert(
            library.unwrap_or_default(),
            name,
            ImportRow {
                prototype: None,
                fixed,
            },
        );
        fixed
    }

    /// The row of the function `symbol` of `library`, in a PE image.
    fn import_row(&self, library: &str, symbol: &str) -> ImportRow {
        let mut rows = self
            .import_rows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = rows.libraries.get(library);
        if let Some(row) = held.and_then(|symbols| symbols.get(symbol)) {
            return *row;
        }
        let found = protos::lookup(Family::Windows, Some(library), symbol);
        let row = ImportRow {
            prototype: found.as_ref().and_then(|found| self.declared(found)),
            // The import table binds the name to a library whose export
            // list has it. Any other match is by name alone.
            fixed: found
                .filter(|found| {
                    self.architecture == "x86_64"
                        && found.basis == protos::MatchBasis::LibrarySymbol
                        && found.name.stack_bytes_agree != Some(false)
                })
                .and_then(|found| {
                    calls::x64::fixed_and_floats(
                        found.prototype,
                        crate::ir::CallConvention::MicrosoftX64,
                    )
                }),
        };
        rows.insert(library, symbol, row);
        row
    }
}

/// Fixed signatures of compiler ARC entry points in libobjc. LLVM declares
/// their exact pointer argument counts in `llvm/IR/Intrinsics.td`; Clang's ARC
/// specification documents the runtime contracts. Require an observed Mach-O
/// import binding to the system libobjc image, not a same-named local symbol.
///
/// https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/IR/Intrinsics.td
/// https://clang.llvm.org/docs/AutomaticReferenceCounting.html#runtime-support
fn objc_arc_runtime_prototype(library: Option<&str>, symbol: &str) -> Option<Prototype> {
    if library != Some("/usr/lib/libobjc.A.dylib") {
        return None;
    }
    let parameters = match symbol {
        "_objc_autoreleasePoolPush" => 0,
        "_objc_copyWeak" | "_objc_initWeak" | "_objc_moveWeak" | "_objc_storeStrong"
        | "_objc_storeWeak" => 2,
        "_objc_autorelease"
        | "_objc_autoreleasePoolPop"
        | "_objc_autoreleaseReturnValue"
        | "_objc_claimAutoreleasedReturnValue"
        | "_objc_destroyWeak"
        | "_objc_loadWeak"
        | "_objc_loadWeakRetained"
        | "_objc_release"
        | "_objc_retain"
        | "_objc_retainAutorelease"
        | "_objc_retainAutoreleaseReturnValue"
        | "_objc_retainAutoreleasedReturnValue"
        | "_objc_retainBlock"
        | "_objc_retain_autorelease"
        | "_objc_unsafeClaimAutoreleasedReturnValue" => 1,
        _ => return None,
    };
    Some(Prototype {
        parameters,
        variadic: false,
        // Reserved for the LLVM/Clang ARC runtime contract, not a row in
        // the embedded C prototype database.
        row: u32::MAX - 1,
    })
}

thread_local! {
    /// Whether the function this thread is decompiling has the 0.2.7 outputs
    /// ([`plain_stubs`]).
    static PLAIN_STUBS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While the returned guard lives, a call through a Mach-O stub of a form that
/// [`macho_stub_slot`] reads has, when `enabled`, the contract of the function
/// behind it on this thread.
pub(super) fn plain_stubs(enabled: bool) -> PlainStubs {
    PlainStubs(PLAIN_STUBS.with(|layer| layer.replace(enabled)))
}

/// The guard of [`plain_stubs`].
pub(super) struct PlainStubs(bool);

impl Drop for PlainStubs {
    fn drop(&mut self) {
        PLAIN_STUBS.with(|layer| layer.set(self.0));
    }
}

/// What a runtime or a system header declares of an exactly bound import.
fn system_contract(library: &str, symbol: &str) -> Option<Prototype> {
    let library = Some(library);
    objc_arc_runtime_prototype(library, symbol)
        .or_else(|| darwin_runtime_prototype(library, symbol))
}

/// Darwin C declarations for exactly bound libSystem imports. Apple's
/// `<sys/errno.h>` declares `int *__error(void)` and `os/log.h` declares
/// `bool os_log_type_enabled(os_log_t, os_log_type_t)`. These fix argument
/// *arity* only; neither declaration proves the implementation's effects.
///
/// https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/errno.h
/// https://developer.apple.com/documentation/os/os_log_type_enabled
fn darwin_runtime_prototype(library: Option<&str>, symbol: &str) -> Option<Prototype> {
    if library != Some("/usr/lib/libSystem.B.dylib") {
        return None;
    }
    let parameters = match symbol {
        "___error" => 0,
        "_os_log_type_enabled" => 2,
        _ => return None,
    };
    Some(Prototype {
        parameters,
        variadic: false,
        // Opted-in source digest only, separate from the ARC contract row.
        row: u32::MAX - 2,
    })
}

/// How many parameters the function `name` of the C++ runtime has, each a
/// pointer or a `size_t`. The Itanium C++ ABI declares them, and the exception
/// handling ABI of ARM32 the same way. A compiler makes the calls, mostly in
/// landing pads, so nothing else says what they take. Only the name is asked
/// for, of an import and of a function of the image alike: both are reserved
/// for the runtime. Read under `PassSet::OUTPUTS_025_LATER` (`calls`), after
/// every other declaration.
///
/// https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html
/// https://github.com/ARM-software/abi-aa/blob/main/ehabi32/ehabi32.rst
pub(super) fn cxx_runtime_parameters(name: &str) -> Option<u8> {
    if let Some(unwinder) = name.strip_prefix("_Unwind_") {
        return match unwinder {
            "Resume" | "Resume_or_Rethrow" | "DeleteException" => Some(1),
            _ => None,
        };
    }
    match name.strip_prefix("__cxa_")? {
        "end_catch" | "rethrow" => Some(0),
        "allocate_exception" | "begin_catch" | "free_exception" => Some(1),
        "throw" => Some(3),
        _ => None,
    }
}

/// Clang ARC specifies `void objc_release(id)`. Restrict that fact to the
/// same exact libobjc import binding used for ARC argument prototypes.
fn objc_arc_runtime_returns_void(library: Option<&str>, symbol: &str) -> bool {
    library == Some("/usr/lib/libobjc.A.dylib") && symbol == "_objc_release"
}

/// An indirect symbol gives only a name. Use its undefined-symbol library
/// ordinal only when every row of that exact name agrees; one missing or
/// contradictory ordinal makes the library unknown.
fn record_import_library(
    libraries: &mut HashMap<String, Option<String>>,
    name: &str,
    library: Option<&str>,
) {
    use std::collections::hash_map::Entry;
    match libraries.entry(name.to_owned()) {
        Entry::Vacant(entry) => {
            entry.insert(library.map(str::to_owned));
        }
        Entry::Occupied(mut entry) if entry.get().as_deref() != library => {
            entry.insert(None);
        }
        Entry::Occupied(_) => {}
    }
}

/// The argument count of a declared prototype in the terms call recovery
/// uses: one integer register per parameter in convention order, then
/// stack slots. A prototype whose parameters travel otherwise (a float, an
/// aggregate split over registers) or whose locations are not certain gives
/// no count, and the call keeps the heuristic one.
pub fn convert(
    prototype: protos::Prototype,
    format: &str,
    architecture: &str,
) -> Option<Prototype> {
    if prototype.is_unprototyped() {
        return None;
    }
    let abi = AbiId::default_for(format, architecture)?;
    let convention = calls::convention_for_image(format, architecture)?;
    let assignment = prototype.assign(abi)?;
    placed(
        prototype,
        &assignment,
        calls::argument_registers(convention),
    )
}

/// The declaration of an import that an ARM32 ELF image calls through a
/// stub. Its image may be built for either variant of AAPCS32: the hard-float
/// one leaves no floating-point parameter in a core register, and without
/// such a parameter both place all of them alike. A parameter of two words,
/// in registers or on the stack, has no place in the argument walk.
fn convert_arm32_import(prototype: protos::Prototype) -> Option<Prototype> {
    if prototype.is_unprototyped() {
        return None;
    }
    let abi = AbiId::Aapcs32Vfp;
    // The model's names of the core registers; a call has them as `arm_r0`.
    let registers = abi.model().int_args;
    let assignment = prototype.assign(abi)?;
    let words = assignment
        .params
        .iter()
        .enumerate()
        .all(|(index, loc)| match &loc.place {
            Place::Stack(slot) => {
                slot.bytes == 4
                    && index
                        .checked_sub(registers.len())
                        .is_some_and(|word| slot.call_sp_offset == word as i32 * 4)
            }
            _ => true,
        });
    if !words {
        return None;
    }
    placed(prototype, &assignment, registers)
}

/// Which of `registers` the parameters of `prototype` are in under `abi`, or
/// the address of its result, as a mask.
fn integer_registers(prototype: protos::Prototype, abi: AbiId, registers: &[&str]) -> Option<u32> {
    let assignment = prototype.assign(abi)?;
    if assignment.status != AssignStatus::Complete {
        return None;
    }
    let result = assignment.results.iter().filter_map(|result| match result {
        super::abi::RetLoc::Memory { pointer, .. } => Some(pointer),
        _ => None,
    });
    let places = assignment.params.iter().map(|param| &param.place);
    let mut mask = 0;
    for place in places.chain(result) {
        let names = match place {
            Place::Duplicated { int, .. } => std::slice::from_ref(int),
            place => place.registers(),
        };
        for name in names {
            // A call has the core registers of ARM32 as `arm_r0`.
            let found = registers
                .iter()
                .position(|root| root == name || root.strip_prefix("arm_") == Some(name));
            mask |= found.map_or(0, |index| 1 << index);
        }
    }
    Some(mask)
}

/// `prototype`, when each parameter has the place the argument walk gives
/// its position.
fn placed(
    prototype: protos::Prototype,
    assignment: &Assignment,
    registers: &[&str],
) -> Option<Prototype> {
    if assignment.status != AssignStatus::Complete || assignment.params.len() > 255 {
        return None;
    }
    for (index, loc) in assignment.params.iter().enumerate() {
        let fits = match (&loc.place, registers.get(index)) {
            (Place::Regs(list), Some(register)) => list.as_slice() == [*register],
            (Place::Stack(_), None) => true,
            _ => false,
        };
        if !fits || !loc.certain {
            return None;
        }
    }
    Some(Prototype {
        parameters: assignment.params.len() as u8,
        variadic: prototype.is_variadic(),
        row: prototype.row_id().0,
    })
}

impl CalleeNames {
    /// The name of a target outside a dyld cache image's own code that no
    /// table of the view lists (the view names at most a bounded number of
    /// cross-image branch targets): an Objective-C selector stub of the
    /// cache's `__objc_stubs` region (`objc_msgSend$<selector>`) or a stub
    /// chain ending exactly at a named symbol. Decoded once per address
    /// (see `dyld_code::resolve_target`).
    fn dyld_target(&self, address: u64) -> Option<String> {
        let view = self.dyld.as_ref()?;
        if view.0.layout.contains(address) {
            return None;
        }
        let mut resolved = self.dyld_resolved.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(name) = resolved.get(&address) {
            return name.clone();
        }
        let name = crate::dyld_code::resolve_target(&view.0.files, address)
            .ok()
            .filter(|target| target.offset == 0 && target.evidence == "observed")
            .and_then(|target| {
                // `image!symbol`, with `$selector` for a selector stub: the
                // spelling the view's own bindings use.
                target.symbol.as_ref()?;
                Some(display_name(&target.display, "macho"))
            });
        if resolved.len() < MAX_DYLD_TARGETS {
            resolved.insert(address, name.clone());
        }
        name
    }
}

/// Targets outside a dyld image resolved on demand and remembered.
const MAX_DYLD_TARGETS: usize = 1 << 16;

/// The cache-aware view of a dyld image, for names of targets in other
/// images and the cache's stub regions.
pub(crate) struct DyldView(Arc<crate::dyld_analysis::CacheAware>);

impl std::fmt::Debug for DyldView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DyldView")
    }
}

/// Compact per-callee ABI summary populated either from DWARF debug info
/// (`CalleeNames::set_dwarf_prototypes`) or from interprocedural binary
/// analysis (`CalleeNames::infer_stripped_summaries`).
#[derive(Debug, Clone, Copy)]
struct CalleeSummary {
    parameters: u8,
    gpr_mask: u16,
    float_mask: u8,
    variadic: bool,
    returns_void: bool,
    known_void: Option<bool>,
    float_return: Option<Option<super::calls::FloatLane>>,
    libc_row: Option<u32>,
    from_dwarf: bool,
}

/// Derive the ordered PowerPC64 / Cell PPU argument registers (`ppc_r3..r10`,
/// `ppc_f1..f13`) from an Itanium C++ mangled symbol name when no DWARF
/// parameter list is available, disambiguating member (`this` in `ppc_r3`) vs
/// static/free functions using the observed `(gpr_mask, float_mask)` reads.
fn itanium_ppc_param_order(
    raw_symbol: &str,
    gpr_mask: u16,
    float_mask: u8,
) -> Option<Vec<&'static str>> {
    const PPC_INT_REGS: [&str; 8] = [
        "ppc_r3", "ppc_r4", "ppc_r5", "ppc_r6", "ppc_r7", "ppc_r8", "ppc_r9", "ppc_r10",
    ];
    const PPC_FP_REGS: [&str; 13] = [
        "ppc_f1", "ppc_f2", "ppc_f3", "ppc_f4", "ppc_f5", "ppc_f6", "ppc_f7", "ppc_f8", "ppc_f9",
        "ppc_f10", "ppc_f11", "ppc_f12", "ppc_f13",
    ];
    let sym = raw_symbol.strip_prefix('.').unwrap_or(raw_symbol);
    let mangled = sym.strip_prefix("__SCECGC__").unwrap_or(sym);
    if !mangled.starts_with("_Z") {
        return None;
    }
    let decoded = crate::classes::demangle::itanium_symbol(mangled)?;
    if decoded.params.is_empty() {
        return None;
    }
    let param_types: Vec<&str> = decoded.params.iter().map(String::as_str).collect();

    let is_scalar_float = |ty: &str| -> bool {
        if ty.contains('*') || ty.contains('&') || ty.contains('[') || ty.contains('(') {
            return false;
        }
        let mut s = ty.trim();
        loop {
            let next = s
                .strip_prefix("const ")
                .or_else(|| s.strip_prefix("volatile "))
                .or_else(|| s.strip_suffix(" const"))
                .or_else(|| s.strip_suffix(" volatile"))
                .map(str::trim);
            match next {
                Some(t) => s = t,
                None => break,
            }
        }
        matches!(s, "float" | "double" | "long double" | "__float128")
    };

    let build = |has_this: bool| -> (Vec<&'static str>, u16, u8) {
        let mut regs = Vec::new();
        let mut gpr_bits = 0u16;
        let mut fp_bits = 0u8;
        let mut slot = 0usize;
        let mut fseq = 0usize;
        if has_this {
            regs.push(PPC_INT_REGS[0]);
            gpr_bits |= 1;
            slot = 1;
        }
        for &pty in &param_types {
            if pty == "..." {
                break;
            }
            if is_scalar_float(pty) {
                if fseq < PPC_FP_REGS.len() {
                    regs.push(PPC_FP_REGS[fseq]);
                    if fseq < 8 {
                        fp_bits |= 1u8 << fseq;
                    }
                }
                fseq += 1;
                slot += 1;
            } else {
                if slot < PPC_INT_REGS.len() {
                    regs.push(PPC_INT_REGS[slot]);
                    gpr_bits |= 1u16 << slot;
                }
                slot += 1;
            }
        }
        (regs, gpr_bits, fp_bits)
    };

    let must_have_this = decoded.is_const
        || decoded.structor.is_some()
        || mangled.starts_with("_ZTh")
        || mangled.starts_with("_ZTv")
        || mangled.starts_with("_ZNK");
    let maybe_member = decoded.scope.is_some();
    let candidates: Vec<(Vec<&'static str>, u16, u8)> = if must_have_this {
        vec![build(true)]
    } else if maybe_member {
        vec![build(true), build(false)]
    } else {
        vec![build(false)]
    };

    let observed_gprs = gpr_mask & 0xff;
    let observed_fps = float_mask;
    let mut best: Option<((u32, u32, usize), Vec<&'static str>)> = None;
    for (regs, cand_gprs, cand_fps) in candidates {
        if cand_fps == 0 {
            continue;
        }
        let missing_fps = (observed_fps & !cand_fps).count_ones();
        if missing_fps > 0 {
            continue;
        }
        let missing_gprs = (observed_gprs & !cand_gprs).count_ones();
        let unused_gprs = (cand_gprs & !observed_gprs).count_ones();
        let score = (missing_gprs, unused_gprs, regs.len());
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score < *best_score)
        {
            best = Some((score, regs));
        }
    }
    best.and_then(|((missing, _, _), regs)| (missing == 0).then_some(regs))
}

/// Fast PowerPC64 big-endian machine-word register read/write summary.
/// Returns `(gpr_read, gpr_write, fpr_read, fpr_write)` as 32-bit masks.
fn ppc_word_regs(word: u32) -> (u32, u32, u32, u32) {
    let op = word >> 26;
    let rt = ((word >> 21) & 31) as usize;
    let ra = ((word >> 16) & 31) as usize;
    let rb = ((word >> 11) & 31) as usize;
    let rc = ((word >> 6) & 31) as usize;
    let bit = |r: usize| 1u32 << r;
    let nz = |r: usize| if r == 0 { 0 } else { 1u32 << r };

    match op {
        // addi / addis
        14 | 15 => (nz(ra), bit(rt), 0, 0),
        // mulli / subfic / addic / addic.
        7 | 8 | 12 | 13 => (bit(ra), bit(rt), 0, 0),
        // cmpli / cmpi
        10 | 11 => (bit(ra), 0, 0, 0),
        // twi / tdi
        2 | 3 => (bit(ra), 0, 0, 0),
        // ori / oris / xori / xoris / andi. / andis.
        24..=29 => {
            // `ori 0, 0, 0` is `nop`
            if word == 0x6000_0000 {
                (0, 0, 0, 0)
            } else {
                (bit(rt), bit(ra), 0, 0)
            }
        }
        // rlwimi (reads rs + ra, writes ra)
        20 => (bit(rt) | bit(ra), bit(ra), 0, 0),
        // rlwinm
        21 => (bit(rt), bit(ra), 0, 0),
        // rlwnm
        23 => (bit(rt) | bit(rb), bit(ra), 0, 0),
        // rld* (op 30)
        30 => {
            let xo3 = (word >> 2) & 7;
            let reads = match xo3 {
                3 => bit(rt) | bit(ra), // rldimi
                4 => bit(rt) | bit(rb), // rldcl / rldcr
                _ => bit(rt),
            };
            (reads, bit(ra), 0, 0)
        }
        // Integer D-form loads: lwz/lbz/lhz/lha
        32 | 34 | 40 | 42 => (nz(ra), bit(rt), 0, 0),
        // Integer D-form update loads: lwzu/lbzu/lhzu/lhau
        33 | 35 | 41 | 43 => (nz(ra), bit(rt) | nz(ra), 0, 0),
        // DS-form loads: ld / ldu / lwa
        58 => {
            let ds = word & 3;
            let writes = if ds == 1 { bit(rt) | nz(ra) } else { bit(rt) };
            (nz(ra), writes, 0, 0)
        }
        // Integer D-form stores: stw/stb/sth/stmw
        36 | 38 | 44 | 47 => (bit(rt) | nz(ra), 0, 0, 0),
        // Integer D-form update stores: stwu/stbu/sthu
        37 | 39 | 45 => (bit(rt) | nz(ra), nz(ra), 0, 0),
        // DS-form stores: std / stdu
        62 => {
            let ds = word & 3;
            let writes = if ds == 1 { nz(ra) } else { 0 };
            (bit(rt) | nz(ra), writes, 0, 0)
        }
        // lmw
        46 => {
            let mut w = 0u32;
            for r in rt..32 {
                w |= bit(r);
            }
            (nz(ra), w, 0, 0)
        }
        // Float D-form loads: lfs/lfd
        48 | 50 => (nz(ra), 0, 0, bit(rt)),
        // Float D-form update loads: lfsu/lfdu
        49 | 51 => (nz(ra), nz(ra), 0, bit(rt)),
        // Float D-form stores: stfs/stfd
        52 | 54 => (nz(ra), 0, bit(rt), 0),
        // Float D-form update stores: stfsu/stfdu
        53 | 55 => (nz(ra), nz(ra), bit(rt), 0),
        // Single/double FP arithmetic (op 59 / op 63)
        59 | 63 => {
            let xo5 = (word >> 1) & 0x1f;
            let xo10 = (word >> 1) & 0x3ff;
            match xo5 {
                // fmadd/fmsub/fnmadd/fnmsub/fsel
                23 | 28..=31 => (0, 0, bit(ra) | bit(rb) | bit(rc), bit(rt)),
                // fmul[s]
                25 => (0, 0, bit(ra) | bit(rc), bit(rt)),
                // fdiv/fsub/fadd
                18 | 20 | 21 => (0, 0, bit(ra) | bit(rb), bit(rt)),
                // fsqrt/fres/frsqrte
                22 | 24 | 26 => (0, 0, bit(rb), bit(rt)),
                _ => match xo10 {
                    // fcmpu / fcmpo
                    0 | 32 => (0, 0, bit(ra) | bit(rb), 0),
                    // frsp/fctiw/fctiwz/fctid/fctidz/fcfid/fmr/fneg/fabs/fnabs
                    12 | 14 | 15 | 40 | 72 | 136 | 264 | 814 | 815 | 846 => {
                        (0, 0, bit(rb), bit(rt))
                    }
                    // mffs
                    583 => (0, 0, 0, bit(rt)),
                    // mtfsf
                    711 => (0, 0, bit(rb), 0),
                    _ => (0, 0, 0, 0),
                },
            }
        }
        // Extended op 31
        31 => {
            let xo = (word >> 1) & 0x3ff;
            match xo {
                // cmp / cmpl
                0 | 32 => (bit(ra) | bit(rb), 0, 0, 0),
                // tw / td
                4 | 68 => (bit(ra) | bit(rb), 0, 0, 0),
                // mfcr / mfocrf
                19 => (0, bit(rt), 0, 0),
                // mtcrf / mtocrf / mtspr
                144 | 467 => (bit(rt), 0, 0, 0),
                // mfspr / mftb
                339 | 371 => (0, bit(rt), 0, 0),
                // Indexed integer loads: lwarx, lwzx, ldx, lbzx, lhzx, lhax, lwax, ldarx, lwbrx, lhbrx
                20 | 21 | 23 | 84 | 87 | 279 | 341 | 343 | 534 | 790 => {
                    (nz(ra) | bit(rb), bit(rt), 0, 0)
                }
                // Indexed integer update loads
                53 | 55 | 119 | 311 | 373 | 375 => (nz(ra) | bit(rb), bit(rt) | nz(ra), 0, 0),
                // Indexed integer stores: stwx, stdx, stbx, sthx, stwcx., stdcx., stwbrx, sthbrx
                149 | 150 | 151 | 214 | 215 | 407 | 662 | 918 => {
                    (bit(rt) | nz(ra) | bit(rb), 0, 0, 0)
                }
                // Indexed integer update stores
                181 | 183 | 247 | 439 => (bit(rt) | nz(ra) | bit(rb), nz(ra), 0, 0),
                // Indexed float loads: lfsx, lfdx
                535 | 599 => (nz(ra) | bit(rb), 0, 0, bit(rt)),
                // Indexed float update loads: lfsux, lfdux
                567 | 631 => (nz(ra) | bit(rb), nz(ra), 0, bit(rt)),
                // Indexed float stores: stfsx, stfdx, stfiwx
                663 | 727 | 983 => (nz(ra) | bit(rb), 0, bit(rt), 0),
                // Indexed float update stores: stfsux, stfdux
                695 | 759 => (nz(ra) | bit(rb), nz(ra), bit(rt), 0),
                // VMX indexed memory & lvsl/lvsr/cache/stream hints: read ra (nz) + rb
                6 | 7 | 38 | 39 | 71 | 103 | 135 | 167 | 199 | 231 | 342 | 359 | 374 | 519
                | 551 | 647 | 679 | 775 | 807 | 822 | 903 | 935 | 1014 | 86 | 246 | 278 | 54
                | 982 => (nz(ra) | bit(rb), 0, 0, 0),
                // Unary RS->RA logical/shift/ext/clz: cntlzw, cntlzd, extsb, extsh, extsw, srawi, sradi
                26 | 58 | 824 | 826 | 827 | 922 | 954 | 986 => (bit(rt), bit(ra), 0, 0),
                // Binary RS,RB->RA logical/shift: and, andc, nor, eqv, xor, orc, or, nand, slw, sld, srw, srd, sraw, srad
                24 | 27 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 539 | 792 | 794 => {
                    // `or rA, rS, rS` with rA == rS is an SMT/nop hint (`or 1,1,1`, etc.)
                    if xo == 444 && rt == rb && rt == ra {
                        (0, 0, 0, 0)
                    } else {
                        (bit(rt) | bit(rb), bit(ra), 0, 0)
                    }
                }
                // Unary RA->RT arithmetic: neg, subfze, subfme, addze, addme
                104 | 200 | 202 | 232 | 234 | 616 | 712 | 714 | 744 | 746 => {
                    (bit(ra), bit(rt), 0, 0)
                }
                // Binary RA,RB->RT arithmetic: subfc, addc, mulhwu, subf, mulhw, add, mulhd, mulhdu, mulld, mullw, divdu, divwu, divd, divw, subfe, adde
                8 | 10 | 11 | 40 | 73 | 75 | 136 | 138 | 233 | 235 | 266 | 457 | 459 | 489
                | 491 | 520 | 522 | 552 | 648 | 650 | 745 | 747 | 778 | 969 | 971 | 1001 | 1003 => {
                    (bit(ra) | bit(rb), bit(rt), 0, 0)
                }
                _ => (0, 0, 0, 0),
            }
        }
        _ => (0, 0, 0, 0),
    }
}

/// Walk forward from instruction `(block_idx, start_insn)` right after a direct
/// `bl target` to test whether the caller explicitly reads `r3`/`f1`, or
/// explicitly kills `r3`/`f1` without reading it. Passive passthrough to `blr`
/// (e.g. `void A() { B(); }`) is treated as indeterminate rather than a read.
fn ppc_caller_reads_return(
    graph: &crate::analysis::FunctionGraph,
    block_by_start: &HashMap<u64, usize>,
    start_block: usize,
    start_insn: usize,
    save_millicode: &InputMap<u64, crate::power_ir::PowerSaveMillicode>,
    param_masks: &HashMap<u64, (u16, u8, bool)>,
) -> (bool, bool, bool, bool) {
    let mut reads_r3 = false;
    let mut reads_f1 = false;
    let mut killed_r3 = false;
    let mut killed_f1 = false;
    // Stack item: (block_idx, insn_idx, r3_alive, f1_alive, steps)
    let mut stack: Vec<(usize, usize, bool, bool, u8)> =
        vec![(start_block, start_insn, true, true, 0)];
    let mut visited: HashMap<usize, u8> = HashMap::new();

    while let Some((b_idx, i_start, mut r3_live, mut f1_live, mut steps)) = stack.pop() {
        if !r3_live && !f1_live {
            continue;
        }
        if reads_r3 && reads_f1 {
            break;
        }
        let Some(block) = graph.blocks.get(b_idx) else {
            continue;
        };
        for rec in block.instructions.iter().skip(i_start) {
            if steps >= 48 {
                r3_live = false;
                f1_live = false;
                break;
            }
            steps += 1;
            if rec.size != 4 || rec.bytes.byte_len() != 4 {
                r3_live = false;
                f1_live = false;
                break;
            }
            let mut raw = [0u8; 4];
            if crate::ir::decode_hex_into(&rec.bytes, &mut raw) != Some(4) {
                r3_live = false;
                f1_live = false;
                break;
            }
            let word = u32::from_be_bytes(raw);
            let op = word >> 26;
            if op == 18 {
                let li = (((word & 0x03ff_fffc) as i32) << 6) >> 6;
                let target = if (word & 2) != 0 {
                    (li as i64) as u64
                } else {
                    rec.address.wrapping_add_signed(li as i64)
                };
                if (word & 1) != 0 {
                    // Out-of-line restore millicode (`bl _restgpr1_*`): does not touch `r3`/`f1`.
                    if save_millicode.contains_key(&target) {
                        continue;
                    }
                    // Direct call to another function: check if `target` reads `r3` or `f1`.
                    match param_masks.get(&target) {
                        Some(&(g_mask, f_mask, false)) => {
                            if r3_live {
                                if (g_mask & 1) != 0 {
                                    reads_r3 = true;
                                } else {
                                    killed_r3 = true;
                                }
                            }
                            if f1_live {
                                if (f_mask & 1) != 0 {
                                    reads_f1 = true;
                                } else {
                                    killed_f1 = true;
                                }
                            }
                        }
                        _ => {
                            reads_r3 |= r3_live;
                        }
                    }
                    r3_live = false;
                    f1_live = false;
                    break;
                } else {
                    // Unconditional `b`: if it leaves the function (tail call or
                    // epilogue restore millicode), treat as indeterminate rather
                    // than poisoning `void` wrappers.
                    if rec.successors.is_empty()
                        || !rec
                            .successors
                            .iter()
                            .any(|s| block_by_start.contains_key(s))
                    {
                        r3_live = false;
                        f1_live = false;
                        break;
                    }
                    continue;
                }
            }
            if op == 19 {
                let xo = (word >> 1) & 0x3ff;
                if xo == 16 {
                    // Plain `blr` without reading `r3`/`f1`: indeterminate (void wrapper).
                    r3_live = false;
                    f1_live = false;
                    break;
                }
                if xo == 528 {
                    // `bctrl` (indirect call) may pass `r3` as `this`/arg; `bctr` continues via successors.
                    if (word & 1) != 0 {
                        reads_r3 |= r3_live;
                        r3_live = false;
                        f1_live = false;
                        break;
                    }
                    continue;
                }
                continue;
            }
            if op == 17 {
                reads_r3 |= r3_live;
                r3_live = false;
                continue;
            }
            let (gr, gw, fr, fw) = ppc_word_regs(word);
            if r3_live {
                if (gr & (1 << 3)) != 0 {
                    reads_r3 = true;
                    r3_live = false;
                } else if (gw & (1 << 3)) != 0 {
                    killed_r3 = true;
                    r3_live = false;
                }
            }
            if f1_live {
                if (fr & (1 << 1)) != 0 {
                    reads_f1 = true;
                    f1_live = false;
                } else if (fw & (1 << 1)) != 0 {
                    killed_f1 = true;
                    f1_live = false;
                }
            }
            if !r3_live && !f1_live {
                break;
            }
        }
        if !r3_live && !f1_live {
            continue;
        }
        if block.successors.is_empty() {
            continue;
        }
        let state_bits = (u8::from(r3_live)) | (u8::from(f1_live) << 1);
        for &succ in &block.successors {
            let Some(&next_idx) = block_by_start.get(&succ) else {
                continue;
            };
            let entry = visited.entry(next_idx).or_insert(0);
            let fresh = state_bits & !*entry;
            if fresh != 0 {
                *entry |= fresh;
                stack.push((next_idx, 0, (fresh & 1) != 0, (fresh & 2) != 0, steps));
            }
        }
    }
    (reads_r3, reads_f1, killed_r3, killed_f1)
}

/// Fast callee-side live-in parameter mask (`r3..r10` and `f1..f8`) computed
/// from a PowerPC64 / Cell PPU `FunctionGraph` via backward CFG bitmask
/// dataflow. When `callee_masks` is provided (pass 2), direct `bl target` and
/// external tail `b target` instructions propagate the target's known live-in
/// parameter mask before killing volatiles.
fn ppc_callee_param_reads(
    graph: &crate::analysis::FunctionGraph,
    save_millicode: &InputMap<u64, crate::power_ir::PowerSaveMillicode>,
    callee_masks: Option<&HashMap<u64, (u16, u8, bool)>>,
) -> Option<(u16, u8, bool)> {
    let n = graph.blocks.len();
    if n == 0 {
        return None;
    }
    let block_by_start: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (b.start, idx))
        .collect();
    let entry_idx = *block_by_start.get(&graph.entry)?;

    let mut gen_g = vec![0u8; n];
    let mut kill_g = vec![0u8; n];
    let mut gen_f = vec![0u8; n];
    let mut kill_f = vec![0u8; n];
    let mut is_tail_forwarder = false;

    for (b_idx, block) in graph.blocks.iter().enumerate() {
        let mut gg = 0u8;
        let mut kg = 0u8;
        let mut gf = 0u8;
        let mut kf = 0u8;
        for rec in &block.instructions {
            if rec.size != 4 || rec.bytes.byte_len() != 4 {
                kg = 0xff;
                kf = 0xff;
                break;
            }
            let mut raw = [0u8; 4];
            if crate::ir::decode_hex_into(&rec.bytes, &mut raw) != Some(4) {
                kg = 0xff;
                kf = 0xff;
                break;
            }
            let word = u32::from_be_bytes(raw);
            let op = word >> 26;
            if op == 18 {
                let li = (((word & 0x03ff_fffc) as i32) << 6) >> 6;
                let target = if (word & 2) != 0 {
                    (li as i64) as u64
                } else {
                    rec.address.wrapping_add_signed(li as i64)
                };
                if (word & 1) != 0 {
                    if save_millicode.contains_key(&target) {
                        continue;
                    }
                    if let Some(masks) = callee_masks
                        && let Some(&(tg, tf, _)) = masks.get(&target)
                    {
                        gg |= (tg as u8) & !kg;
                        gf |= tf & !kf;
                    } else if kg != 0xff || kf != 0xff {
                        // Any unkilled argument register may be forwarded into the
                        // unknown callee; mark summary incomplete rather than exact.
                        is_tail_forwarder = true;
                    }
                    kg = 0xff;
                    kf = 0xff;
                    break;
                } else if !block_by_start.contains_key(&target) {
                    if let Some(masks) = callee_masks
                        && let Some(&(tg, tf, _)) = masks.get(&target)
                    {
                        gg |= (tg as u8) & !kg;
                        gf |= tf & !kf;
                    } else {
                        is_tail_forwarder = true;
                    }
                    kg = 0xff;
                    kf = 0xff;
                    break;
                }
                continue;
            }
            if op == 19 {
                let xo = (word >> 1) & 0x3ff;
                if xo == 528 {
                    if kg != 0xff || kf != 0xff {
                        is_tail_forwarder = true;
                    }
                    kg = 0xff;
                    kf = 0xff;
                    break;
                }
                continue;
            }
            if op == 17 {
                if kg != 0xff || kf != 0xff {
                    is_tail_forwarder = true;
                }
                kg = 0xff;
                kf = 0xff;
                break;
            }
            let (gr, gw, fr, fw) = ppc_word_regs(word);
            let g_r = ((gr >> 3) & 0xff) as u8;
            let g_w = ((gw >> 3) & 0xff) as u8;
            let f_r = ((fr >> 1) & 0xff) as u8;
            let f_w = ((fw >> 1) & 0xff) as u8;
            gg |= g_r & !kg;
            gf |= f_r & !kf;
            kg |= g_w;
            kf |= f_w;
            if kg == 0xff && kf == 0xff {
                break;
            }
        }
        gen_g[b_idx] = gg;
        kill_g[b_idx] = kg;
        gen_f[b_idx] = gf;
        kill_f[b_idx] = kf;
    }

    // Standard backward fixed-point live-in dataflow over `u8` bitmasks.
    let mut live_g = gen_g.clone();
    let mut live_f = gen_f.clone();
    for _ in 0..8 {
        let mut changed = false;
        for (b_idx, block) in graph.blocks.iter().enumerate().rev() {
            let mut out_g = 0u8;
            let mut out_f = 0u8;
            for &succ in &block.successors {
                if let Some(&s_idx) = block_by_start.get(&succ) {
                    out_g |= live_g[s_idx];
                    out_f |= live_f[s_idx];
                }
            }
            let next_g = gen_g[b_idx] | (out_g & !kill_g[b_idx]);
            let next_f = gen_f[b_idx] | (out_f & !kill_f[b_idx]);
            if next_g != live_g[b_idx] || next_f != live_f[b_idx] {
                live_g[b_idx] = next_g;
                live_f[b_idx] = next_f;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    Some((
        u16::from(live_g[entry_idx]),
        live_f[entry_idx],
        is_tail_forwarder,
    ))
}

/// The exact table name is an unaliased global ELF function export.
pub(super) const EXACT_ELF_EXPORT: &str = "elf_function_export";

pub(super) fn plt_slot_evidence(definition: u64) -> String {
    format!("elf_jump_slot:{definition:x}")
}

/// Only a selected ARM32 graph can record or consume this answer.
/// In particular, neither an AArch64 graph nor a dispatcher selects it.
pub(crate) fn arm32_output_profile(p: &super::profile::SemanticProfile) -> bool {
    use super::profile::{ARM_CALL_ARGUMENT_OFFSETS, ARM32_CALL_ARGUMENTS_PROFILE_OFFSET};
    p.id & ARM_CALL_ARGUMENT_OFFSETS == ARM32_CALL_ARGUMENTS_PROFILE_OFFSET
        && p.passes
            .contains(super::profile::PassSet::ARM32_CALL_ARGUMENTS)
        && p.has_same_callee_answers()
        && p.names_arm32_frame()
}

impl CalleeSource for CalleeNames {
    fn arm32_vfp_arguments(&self) -> bool {
        self.arm32_vfp_arguments
    }

    fn arm32_output_layout(&self) -> bool {
        self.arm32_output_layout
    }

    fn names_globals(&self) -> bool {
        self.vita.is_some()
    }

    fn imported_place(&self, address: u64) -> Option<(String, i64)> {
        let (name, _, offset) = self.vita.as_ref()?.variables.at(address)?;
        Some((name.to_owned(), offset))
    }

    fn assumes_vfp_arguments(&self) -> bool {
        self.vita
            .as_ref()
            .is_some_and(|given| given.assumed_float_convention)
    }

    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| !entry.source.inferred())
            .map(|entry| entry.name().to_string())
            .or_else(|| {
                (!self.functions.contains_key(&address))
                    .then(|| self.dyld_target(address))
                    .flatten()
            })
    }

    fn inferred_name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| entry.source.inferred())
            .map(|entry| entry.name().to_string())
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        self.slots.get(&slot).map(|entry| entry.name().to_string())
    }

    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.darwin_stack_checks.contains(&slot)
    }

    fn guard_dispatch_start(&self, address: u64) -> bool {
        self.guard_dispatch_starts.contains(&address)
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        self.guard_dispatch_slots.contains(&slot)
    }

    fn pe32_import_thunk(&self, address: u64) -> Option<calls::Pe32ImportThunk> {
        self.pe32_thunks
            .get(&address)
            .cloned()
            .or_else(|| self.arm64_pe_stub(address))
    }

    fn msvc_x64_helper(&self, address: u64) -> Option<calls::MsvcX64Helper> {
        self.msvc_x64_helpers.get(&address).copied()
    }

    fn power_save_millicode(&self, address: u64) -> Option<crate::power_ir::PowerSaveMillicode> {
        self.power_save_millicode.get(&address).copied()
    }

    fn power_toc(&self) -> Option<u64> {
        self.power_toc
    }

    fn power_toc_slot_u32(&self, address: u64) -> Option<u32> {
        let (base, bytes) = self.power_got.as_ref()?;
        let off = usize::try_from(address.checked_sub(*base)?).ok()?;
        let slice = bytes.get(off..off + 4)?;
        Some(u32::from_be_bytes(slice.try_into().ok()?))
    }

    fn power_toc_slot_u64(&self, address: u64) -> Option<u64> {
        let (base, bytes) = self.power_got.as_ref()?;
        let off = usize::try_from(address.checked_sub(*base)?).ok()?;
        let slice = bytes.get(off..off + 8)?;
        Some(u64::from_be_bytes(slice.try_into().ok()?))
    }

    fn dwarf_parameter_registers(&self, address: u64) -> Option<Vec<&'static str>> {
        self.dwarf_param_order.get(&address).cloned()
    }

    fn known_float_return(&self, address: u64) -> Option<Option<super::calls::FloatLane>> {
        self.dwarf_prototypes
            .get(&address)
            .and_then(|summary| summary.float_return)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        let entry = self.functions.get(&address)?;
        if entry.source != NameSource::ImportStub {
            return None;
        }
        let contract = self.objc_arc_registers.get(&address).copied()?;
        (ObjcArcRegister::from_symbol(entry.raw()) == Some(contract)).then_some(contract)
    }

    fn name_evidence(&self, address: u64) -> Option<String> {
        if !self.partial
            && !self.functions.contains_key(&address)
            && let Ok(index) = self.plt_slots.binary_search_by_key(&address, |pair| pair.0)
        {
            return Some(plt_slot_evidence(self.plt_slots[index].1));
        }
        let entry = self.functions.get(&address)?;
        match entry.source {
            NameSource::Symbol
                if !self.partial
                    && self.plt_declarations.binary_search(&address).is_ok()
                    && self.exact_starts.binary_search(&address).is_ok()
                    && entry.name() == entry.raw() =>
            {
                Some(EXACT_ELF_EXPORT.to_owned())
            }
            NameSource::VtableSlot => Some("vtable_slot".to_owned()),
            NameSource::EntryArgument => Some("entry_argument".to_owned()),
            NameSource::Identified => Some(format!(
                "libid:{}",
                self.identified.get(&address).copied().unwrap_or("unknown")
            )),
            _ => None,
        }
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        self.functions
            .get(&address)
            .filter(|entry| entry.source.defines())
            .map(|entry| entry.name().to_string())
    }

    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        // A function a table of the image names (a symbol, an export), or
        // one its runtime tables declare: observed, never inferred.
        let inferred = false;
        let name = match self.defined_name(address) {
            Some(name) => c_identifier(&name),
            None if self.runtime_starts.binary_search(&address).is_ok() => {
                format!("sub_{address:x}")
            }
            None => return None,
        };
        Some((name, inferred))
    }

    fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
        if !self.delay_merges.contains(&merge) || !self.delay_rows.contains(&row) {
            return None;
        }
        self.slots.get(&row).map(|entry| entry.name().to_string())
    }

    fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
        self.delay_thunks.get(&entry).copied()
    }

    fn data_slot_name(&self, slot: u64) -> Option<String> {
        self.data_slots.get(&slot).map(|name| name.to_string())
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.reads
            .as_ref()
            .is_some_and(|reads| reads.called_start(address, mode))
    }

    fn discovered_arm32_tail_entry(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        self.reads
            .as_ref()
            .is_some_and(|reads| reads.discovered_arm32_tail_entry(address, mode))
    }

    fn unwind_entry(&self, entry: u64) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.unwind_entry_for(entry, false)
    }

    fn unwind_entry_for(
        &self,
        entry: u64,
        x64_evidence: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.reads.as_ref()?.unwind_entry_for(entry, x64_evidence)
    }

    fn unwind_entry_with(
        &self,
        entry: u64,
        x64_evidence: bool,
        branch_owner: bool,
    ) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.reads
            .as_ref()?
            .unwind_entry_with(entry, x64_evidence, branch_owner)
    }

    fn unwind_entry_later(&self, entry: u64) -> Option<Arc<super::unwind_parts::UnwindEntry>> {
        self.reads.as_ref()?.unwind_entry_later(entry)
    }

    fn unwind_owner(&self, address: u64) -> Option<super::unwind_parts::OwnerRow> {
        self.reads.as_ref()?.unwind_owner(address)
    }

    fn exported_entry(&self, entry: u64) -> bool {
        self.reads
            .as_ref()
            .is_some_and(|reads| reads.exported_entry(entry))
    }

    fn stack_argument_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::stack_arguments::StackReads> {
        self.reads
            .as_ref()?
            .stack_argument_reads(address, convention)
    }

    fn stack_argument_reads_for(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
        cover_stores: bool,
    ) -> Option<super::stack_arguments::StackReads> {
        self.reads
            .as_ref()?
            .stack_argument_reads_for(address, convention, cover_stores)
    }

    fn stack_argument_widths(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::stack_arguments::StackWidths> {
        self.reads
            .as_ref()?
            .stack_argument_widths(address, convention)
    }

    fn stack_arguments_end(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<u8> {
        self.reads
            .as_ref()?
            .stack_arguments_end(address, convention)
    }

    fn float_argument_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<u8> {
        if let Some(summary) = self.dwarf_prototypes.get(&address) {
            return Some(summary.float_mask);
        }
        self.reads
            .as_ref()?
            .float_argument_reads(address, convention)
    }

    fn vector_argument_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::arm_vectors::Reads> {
        self.reads
            .as_ref()?
            .vector_argument_reads(address, convention, &mut |stub| {
                self.declared_vector_reads(stub, convention)
            })
    }

    fn passes_floats(&self, address: u64, convention: crate::ir::CallConvention) -> bool {
        self.reads.as_ref().is_some_and(|reads| {
            reads.passes_floats(address, convention, &mut |stub| {
                self.declared_vector_reads(stub, convention)
            })
        })
    }

    fn parameter_gpr_mask(&self, callee: &Callee<'_>) -> Option<u16> {
        if let Callee::Address(address) = *callee
            && let Some(summary) = self.dwarf_prototypes.get(&address)
            && !summary.variadic
        {
            return Some(summary.gpr_mask);
        }
        None
    }

    fn known_returns_void(&self, callee: &Callee<'_>) -> Option<bool> {
        if let Callee::Address(address) = *callee
            && let Some(summary) = self.dwarf_prototypes.get(&address)
        {
            return summary.known_void;
        }
        None
    }

    fn saved_vector_registers(&self, entry: u64) -> Option<u16> {
        self.reads.as_ref()?.saved_vector_registers(entry)
    }

    fn result_address(&self, address: u64, own: bool) -> Option<super::result_addresses::Answer> {
        let name = |entry| self.name(entry);
        let declared = |entry| {
            let callee = Callee::Address(entry);
            super::result_addresses::declared_without(self, &callee, self.name(entry).as_deref())
        };
        let mut answer = self
            .reads
            .as_ref()?
            .result_address(address, own, declared, name)?;
        answer.swift = answer.address == super::result_addresses::ResultAddress::Stores
            && self.is_swift(address);
        Some(answer)
    }

    fn side_registers(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::entry_registers::SideRegisters> {
        let mut answer = self.reads.as_ref()?.side_registers(address, convention)?;
        answer.swift = answer.may_be_swift(convention) && self.is_swift(address);
        Some(answer)
    }

    fn landing_pad_graph(&self, pad: u64) -> Option<Arc<crate::analysis::FunctionGraph>> {
        self.reads.as_ref()?.landing_pad_graph(pad)
    }

    fn elf_i386_stack_entry(&self, entry: u64) -> bool {
        !self.partial
            && self
                .functions
                .get(&entry)
                .is_some_and(|row| row.elf_i386_entry)
            && self.exact_starts.binary_search(&entry).is_ok()
            && self.start(entry) == Some(calls::Start::Function)
    }

    fn start(&self, address: u64) -> Option<calls::Start> {
        let Some(entry) = self.functions.get(&address) else {
            // A stub or function of another image of a dyld cache.
            return self.dyld_target(address).map(|_| calls::Start::Function);
        };
        let entry = Some(entry).filter(|entry| !entry.source.inferred())?;
        // Go's table names Go functions only (a Go method may be called
        // `cold`); the split-fragment spelling is a C compiler's.
        Some(if entry.source == NameSource::GoRuntime {
            calls::Start::Go
        } else if calls::is_split_fragment(entry.raw()) {
            calls::Start::Fragment
        } else {
            calls::Start::Function
        })
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        match *callee {
            // The library-types pass's question, which no call asks.
            _ if *callee == super::library_types::C_LIBRARY_QUERY => {
                self.other_c_library.then_some(Prototype {
                    parameters: 0,
                    variadic: false,
                    row: super::library_types::OTHER_C_LIBRARY_ROW,
                })
            }
            Callee::Import {
                library,
                name: Some(name),
                ..
            } => {
                // The stubs of an ARM32 ELF image name no library; no other
                // question reaches a declaration for that architecture.
                if self.format == "elf" && self.architecture == "arm" {
                    let family = Family::for_format(&self.format)?;
                    return library
                        .is_empty()
                        .then(|| protos::lookup(family, None, name))
                        .flatten()
                        .and_then(|found| convert_arm32_import(found.prototype));
                }
                // An import use can transfer through its bound slot without
                // going through a separately indexed stub or slot entry.
                // Its library and raw name are still the observed binding.
                if self.format == "macho" {
                    objc_arc_runtime_prototype(Some(library), name)
                        .or_else(|| darwin_runtime_prototype(Some(library), name))
                        .or_else(|| self.prototype_for(Some(library), name))
                } else {
                    self.prototype_for(Some(library), name)
                }
            }
            Callee::Import { .. } => None,
            // The image's own entry point under its subsystem's documented
            // signature, and the driver entry GsDriverEntry forwards to. The
            // library-types pass asks for them as a slot at the function's
            // address (library_types::entry_query): no archived profile
            // asks that, so their callee logs keep their bytes; call
            // recovery ignores the rows (library_types::is_entry_row).
            Callee::Slot(address)
                if self
                    .entry_signature
                    .is_some_and(|(entry, _)| entry == address) =>
            {
                self.entry_signature.map(|(_, row)| Prototype {
                    parameters: 2,
                    variadic: false,
                    row,
                })
            }
            Callee::Slot(address) if self.forwarded_entry == Some(address) => Some(Prototype {
                parameters: 2,
                variadic: false,
                row: super::library_types::FORWARDED_DRIVER_ENTRY_ROW,
            }),
            // A routine a library rule identified has its library's
            // declaration: the parameter count the rule's routine declares.
            Callee::Address(address) => {
                if let Some(summary) = self.dwarf_prototypes.get(&address)
                    && summary.from_dwarf
                {
                    return Some(Prototype {
                        parameters: summary.parameters,
                        variadic: summary.variadic,
                        row: calls::DWARF_PROTO_ROW,
                    });
                }
                if let Some(entry) = self.functions.get(&address)
                    && entry.source != NameSource::Identified
                    && let Some(proto) = self.library_prototype(entry)
                {
                    return Some(proto);
                }
                if let Some(summary) = self.dwarf_prototypes.get(&address) {
                    return Some(Prototype {
                        parameters: summary.parameters,
                        variadic: summary.variadic,
                        row: summary.libc_row.unwrap_or(calls::STRIPPED_SUMMARY_ROW),
                    });
                }
                let entry = self.functions.get(&address)?;
                if entry.source != NameSource::Identified {
                    let plain = self.plain_stub_library(address, entry);
                    let contract = plain.and_then(|library| system_contract(library, entry.raw()));
                    return contract.or_else(|| self.library_prototype(entry));
                }
                self.identified
                    .get(&address)
                    .and_then(|rule| crate::libid::parameters(rule))
                    .map(|parameters| Prototype {
                        parameters,
                        variadic: false,
                        row: u32::MAX,
                    })
            }
            Callee::Slot(slot) => self
                .slots
                .get(&slot)
                .and_then(|entry| self.library_prototype(entry)),
        }
    }

    fn fixed_prototype(
        &self,
        callee: &Callee<'_>,
        floats: Option<crate::ir::CallConvention>,
    ) -> Option<Prototype> {
        if self.arm32_core_numbers {
            // The stubs of an ARM32 ELF image name no library.
            let Callee::Import {
                library: "",
                name: Some(name),
                ..
            } = *callee
            else {
                return None;
            };
            let found = protos::lookup(Family::for_format(&self.format)?, None, name)?;
            return calls::arm::core_words(found.prototype);
        }
        if let Some(abi) = self.arm_abi() {
            let entry = match *callee {
                Callee::Address(address) => self.functions.get(&address)?,
                Callee::Slot(slot) => self.slots.get(&slot)?,
                // A transfer through a bound slot. An ELF file does not say
                // which library a symbol comes from.
                Callee::Import { library, name, .. } => {
                    let library = Some(library).filter(|library| !library.is_empty());
                    return self.arm_row(library, name?, abi);
                }
            };
            return self.arm_declaration(entry, abi);
        }
        if self.architecture != "x86_64" {
            return None;
        }
        if self.format != "pe" {
            let (prototype, in_xmm) = match *callee {
                Callee::Address(address) => {
                    self.import_declaration(self.functions.get(&address)?)?
                }
                Callee::Slot(slot) => self.import_declaration(self.slots.get(&slot)?)?,
                Callee::Import { library, name, .. } => {
                    let library = Some(library).filter(|library| !library.is_empty());
                    self.declared_import(library, name?)?
                }
            };
            return (floats.is_none() || in_xmm).then_some(prototype);
        }
        let (library, symbol) = match *callee {
            Callee::Import {
                library,
                name: Some(name),
                ..
            } => (library, name),
            Callee::Import { .. } => return None,
            Callee::Address(address) => self.functions.get(&address)?.bound_import()?,
            Callee::Slot(slot) => self.slots.get(&slot)?.bound_import()?,
        };
        let (prototype, in_xmm) = self.import_row(library, symbol).fixed?;
        (floats.is_none() || in_xmm).then_some(prototype)
    }

    fn returns_void(&self, callee: &Callee<'_>) -> bool {
        if let Callee::Address(address) = *callee
            && let Some(summary) = self.dwarf_prototypes.get(&address)
        {
            return summary.returns_void;
        }
        let (entry, plain) = match *callee {
            Callee::Address(address) => {
                let entry = self.functions.get(&address);
                let plain = entry.and_then(|entry| self.plain_stub_library(address, entry));
                (entry, plain)
            }
            Callee::Slot(slot) => (self.slots.get(&slot), None),
            Callee::Import { .. } => (None, None),
        };
        entry.is_some_and(|entry| {
            matches!(
                entry.source,
                NameSource::ImportStub | NameSource::ImportSlot
            ) && objc_arc_runtime_returns_void(plain.or(entry.library.as_deref()), entry.raw())
        })
    }

    fn declared_void(&self, callee: &Callee<'_>) -> bool {
        if let Callee::Address(address) = *callee
            && let Some(summary) = self.dwarf_prototypes.get(&address)
            && let Some(known_void) = summary.known_void
        {
            return known_void;
        }
        let names = self.void_names();
        match *callee {
            Callee::Address(address) => {
                names.functions.binary_search(&address).is_ok() || self.stub_declared_void(address)
            }
            Callee::Slot(slot) => names.slots.binary_search(&slot).is_ok(),
            Callee::Import { .. } => false,
        }
    }

    fn runtime_void(&self, callee: &Callee<'_>) -> bool {
        let names = self.void_names();
        match *callee {
            Callee::Address(address) => names.runtime.binary_search(&address).is_ok(),
            Callee::Slot(slot) => names.runtime_slots.binary_search(&slot).is_ok(),
            Callee::Import { .. } => false,
        }
    }

    fn no_result(&self, address: u64, runtime: bool) -> Option<NoResult> {
        match self.left_by(address, runtime) {
            Left::Nothing => Some(NoResult::Leftover),
            Left::Kept => {
                // What is in another register is no value of the callee, whoever
                // uses it.
                let argument = calls::convention_for_image(&self.format, &self.architecture)
                    .is_none_or(super::void_callees::passes_argument);
                (!argument || !self.shows_argument(address)).then_some(NoResult::Kept)
            }
            Left::Argument => (!self.shows_argument(address)).then_some(NoResult::Leftover),
            Left::Value | Left::Unknown => None,
        }
    }

    fn keeps_result(&self, address: u64, runtime: bool) -> bool {
        let reads = self.reads.as_ref();
        reads.is_some_and(|reads| !reads.never_keeps_result(address))
            && self.no_result(address, runtime) == Some(NoResult::Kept)
    }

    fn keeps_registers(&self, address: u64, asked: u32) -> u32 {
        let reads = self.reads.as_ref();
        reads.map_or(0, |reads| reads.keeps_registers(address, asked))
    }

    fn objc_selector(&self, slot: u64) -> Option<String> {
        self.objc_selectors
            .get(&slot)
            .map(|selector| selector.to_string())
    }

    fn objc_class_ref(&self, slot: u64) -> Option<String> {
        self.objc_classes.get(&slot).map(|class| class.to_string())
    }

    fn argument_reads(&self, address: u64, convention: crate::ir::CallConvention) -> Option<u32> {
        self.reads.as_ref()?.argument_reads(address, convention)
    }

    fn reads_argument_from(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
        place: usize,
    ) -> bool {
        self.reads
            .as_ref()
            .is_some_and(|reads| reads.reads_argument_from(address, convention, place))
    }

    fn guarded_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<(u32, bool)> {
        let import_reads = |stub| self.import_reads(stub, convention);
        self.reads
            .as_ref()?
            .guarded_reads(address, convention, import_reads)
    }

    fn list_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
        wanted: u32,
    ) -> Option<u32> {
        (self.reads.as_ref()?).list_reads(address, convention, wanted, self)
    }

    fn used_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<super::calls::UsedReads> {
        self.reads.as_ref()?.used_reads(address, convention)
    }

    fn argument_reads_at_most(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<u32> {
        let import_reads = |stub| self.import_reads(stub, convention);
        self.reads
            .as_ref()?
            .argument_reads_at_most(address, convention, import_reads)
    }

    fn closed_argument_reads(
        &self,
        address: u64,
        convention: crate::ir::CallConvention,
    ) -> Option<u32> {
        // The registers an import reads are its prototype's parameters; a
        // variadic import's variable part is not counted.
        self.reads
            .as_ref()?
            .closed_argument_reads(address, convention, |thunk| {
                let Some(prototype) = self.prototype(&super::calls::Callee::Address(thunk)) else {
                    // Earlier profiles have no answer.
                    return super::callee_reads::takes_reads()
                        .then(|| self.integer_parameters(thunk, convention))
                        .flatten();
                };
                Some(match prototype.parameters {
                    0 => 0,
                    count @ 1..=31 => (1u32 << count) - 1,
                    _ => u32::MAX,
                })
            })
    }

    fn body_signature(
        &self,
        address: u64,
        profile: &'static super::profile::SemanticProfile,
    ) -> Option<std::sync::Arc<super::library_types::BodySignature>> {
        self.reads.as_ref()?.body_signature(address, profile, self)
    }

    fn call_pointers(&self, address: u64) -> u16 {
        if self.is_arm() {
            return self.arm_call_evidence(address).0;
        }
        self.call_evidence().pointers(address)
    }

    fn string_slots(&self, address: u64) -> u8 {
        if self.format != "elf" {
            return 0;
        }
        self.call_evidence().string_slots(
            address,
            self,
            || self.reads.as_ref()?.caller_index(),
            || {
                self.reads
                    .as_ref()
                    .and_then(|r| r.image())
                    .is_some_and(|image| image.capture_failure().is_none())
            },
        )
    }

    fn call_widths(&self, address: u64) -> u16 {
        if self.is_arm() {
            return self.arm_call_evidence(address).1;
        }
        self.call_evidence().widths(address)
    }

    fn caller_widths(&self, address: u64) -> u16 {
        if self.architecture != "arm" || self.format != "elf" {
            return 0;
        }
        self.reads
            .as_ref()
            .and_then(|reads| reads.arm32_caller_widths())
            .map_or(0, |widths| widths.widths(address))
    }

    fn caller_structs(&self, address: u64) -> super::calls::CallerStructs {
        if self.is_arm() {
            return Default::default();
        }
        self.call_evidence().structs(address)
    }

    fn forwarded_pointers(&self, address: u64) -> super::calls::CallerStructs {
        if self.is_arm() {
            return Default::default();
        }
        self.forwarded_evidence().forwarded(address)
    }

    fn unread_result(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.unread_result_viewed(address, Default::default())
    }

    fn unread_result_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        // The calls a floating-point register reaches cost a walk of each
        // callee: only a question that reads them pays for it.
        let reads = self.reads.as_ref()?;
        let answer = if view.float_calls {
            reads.unread_result_with_float_calls(address)
        } else {
            reads.unread_result(address)
        };
        super::return_uses::visible_unread_result(answer, view)
    }

    fn result_read(&self, address: u64) -> Option<super::pair_results::ResultRead> {
        self.reads.as_ref()?.result_read(address)
    }

    fn float_result(
        &self,
        address: u64,
        shown: super::return_uses::float_results::Shown,
    ) -> Option<super::return_uses::float_results::FloatResult> {
        use super::float_look::{Code, Last};
        use super::return_uses::float_results::{Links, Shown, returns_float, takes_float};
        let pe = self.format == "pe";
        let x86 = self.architecture == "x86_64";
        let reads = self.reads.as_ref()?;
        let image = reads.image()?;
        // ARM32 code is named with its instruction set in bit 0.
        let arm32 = self.architecture == "arm";
        let plain = |entry: u64| if arm32 { entry & !1 } else { entry };
        fn bare<'a>(names: &'a CalleeNames, callee: &Callee<'a>) -> Callee<'a> {
            match *callee {
                Callee::Address(entry) if names.architecture == "arm" => {
                    names.stub_callee(entry & !1)
                }
                callee => callee,
            }
        }
        let own = |callee: &Callee<'_>| {
            let own = self.own_definition(&match *callee {
                Callee::Address(entry) => Callee::Address(plain(entry)),
                callee => callee,
            })?;
            if arm32 {
                reads.arm32_place(own)
            } else {
                Some(own)
            }
        };
        let named = |callee: &Callee<'_>| match bare(self, callee) {
            Callee::Address(entry) => self.functions.contains_key(&entry),
            Callee::Slot(slot) => self.slots.contains_key(&slot),
            Callee::Import { name, .. } => name.is_some(),
        };
        // What the function or slot at an address is: code of the image, or an
        // import, for whose declaration `floats` answers.
        let look = Code::of_image(image);
        let goes =
            |at: u64,
             code: Code,
             floats: &dyn Fn(Option<super::protos::Prototype>) -> Option<bool>| {
                let callee = if image.is_executable_address(at) {
                    Callee::Address(at)
                } else {
                    Callee::Slot(at)
                };
                let found = reads.code_at(image, at, || {
                    if let Some(own) = own(&callee) {
                        return Some(plain(own));
                    }
                    let stub = crate::analysis::import_stub_slot(image, at).is_some()
                        || arm32 && super::callee_reads::is_arm32_plt_entry(image, at);
                    (matches!(callee, Callee::Address(_)) && !stub).then_some(at)
                });
                if let Some(found) = found {
                    return Last::Code(found);
                }
                let declared = self.declaration(&bare(self, &callee));
                Last::of_import(code, floats(declared), named(&callee))
            };
        let takes = |declared, passes| takes_float(declared, !(pe && x86), passes);
        let links = Links {
            pairs: !(pe && x86),
            exported: &|entry| self.exported_entry(plain(entry)),
            stubs: &|entry| {
                let mut stubs = self.stubs_of(plain(entry));
                if arm32 {
                    stubs = stubs.iter().flat_map(|&stub| [stub, stub | 1]).collect();
                }
                stubs
            },
            takes: &|callee, passes| takes(self.declaration(&bare(self, callee))?, passes),
            returns: &|callee| returns_float(self.declaration(&bare(self, callee))?),
            own: &own,
            leaves: &|entry, jump| !x86 || reads.leaves_by_pointer(entry, jump),
            named: &named,
            untaken: &|entry, calls, passed| {
                look.is_some_and(|code| {
                    // One without a declaration is not known to take any. One
                    // of the functions on the way may call a variadic one with
                    // such a value.
                    let takes = |declared: Option<_>| {
                        Some(declared.is_some_and(|declared| takes(declared, true).is_some()))
                    };
                    let within = (calls, passed);
                    !reads.may_take_float(entry, within, &mut |at| goes(at, code, &takes))
                })
            },
        };
        // The instructions of most functions show that they leave nothing there.
        if shown != Shown::Float
            && let Some(code) = look
        {
            let returns =
                |declared: Option<_>| declared.map(|declared| returns_float(declared).is_some());
            if !reads.may_leave_float(plain(address), &mut |at| goes(at, code, &returns)) {
                return None;
            }
        }
        if x86 {
            return reads.caller_index()?.float_result(address, shown, &links);
        }
        // Their callers are not read for this question, only what they call.
        (shown == Shown::TailCall)
            .then(|| reads.float_result_handed_on(address, &links))
            .flatten()
    }

    fn second_register(
        &self,
        address: u64,
        mode: crate::arm32::ArmMode,
        convention: crate::ir::CallConvention,
    ) -> Option<super::second_registers::SecondRegister> {
        let reads = self.reads.as_ref()?;
        reads.second_register((address, mode), convention)
    }

    fn second_result(
        &self,
        address: u64,
        view: super::pair_results::SecondResultView,
    ) -> Option<std::sync::Arc<super::pair_results::SecondResult>> {
        super::pair_results::visible_second_result(
            self.reads.as_ref()?.second_result(address),
            view,
        )
    }

    fn unread_result_handed_on(
        &self,
        address: u64,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        self.unread_result_handed_on_viewed(address, Default::default())
    }

    fn unread_result_handed_on_viewed(
        &self,
        address: u64,
        view: super::return_uses::UnreadView,
    ) -> Option<std::sync::Arc<super::return_uses::UnreadResult>> {
        let reads = self.reads.as_ref()?;
        let answer = if view.float_calls {
            reads.unread_result_handed_on_with_float_calls(address)
        } else {
            reads.unread_result_handed_on(address)
        };
        super::return_uses::visible_unread_result(answer, view)
    }

    fn string_at(&self, address: u64) -> Option<(String, bool)> {
        self.strings.string_at(address)
    }

    fn byte_string_at(&self, address: u64) -> bool {
        self.strings.byte_string_at(address)
    }

    fn data_name(&self, address: u64) -> Option<String> {
        // An address zword made up is a place of its variable, and nothing
        // else reads as one (`imported_place`, `callee_log`).
        let name = self.data.get(&address)?.to_string();
        let made_up = self.vita.is_some()
            && (self.imported_place(address).is_some() || calls::read_place(&name).is_some());
        (!made_up).then_some(name)
    }

    fn itanium_name(&self, which: calls::TableName, shown: &str) -> Option<String> {
        let mut spell = |symbol: &str| super::itanium_names::identifier(symbol);
        // The generated name of a PLT stub the tables do not name: the
        // tables print nothing there.
        if let calls::TableName::Function(address) = which
            && !self.functions.contains_key(&address)
            && self.plt_stub(address, shown).is_some()
        {
            return self.own_stub_name(self.itanium_census(), address);
        }
        // The name the tables print there: mangled, or the released
        // decoding of a mangled name.
        if self.itanium_table_symbol(which, shown).is_some()
            || self.released_table_symbol(which, shown).is_some()
        {
            return self.entry_name(self.itanium_census(), which, shown, &mut spell);
        }
        // The generated name of a PLT stub.
        if let calls::TableName::Function(address) = which
            && self.plt_stub(address, shown).is_some()
        {
            return self.own_stub_name(self.itanium_census(), address);
        }
        // The symbol a PLT stub or an import transfer names.
        self.itanium_symbol_name(which, shown)
    }

    fn itanium_questions(&self) -> calls::ItaniumQuestions<'_> {
        if !super::itanium_names::printed_for(&self.format, &self.architecture) {
            // No name of such tables has an answer.
            return calls::ItaniumQuestions {
                released: false,
                stubs: Some(&[]),
            };
        }
        calls::ItaniumQuestions {
            released: self.any_released(),
            stubs: Some(&self.plt_stubs),
        }
    }

    fn constant_literals(&self) -> Option<&dyn super::literals::LiteralSource> {
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        self.names_layer_address(address)
    }

    fn resource_note(&self, query: u64) -> Option<String> {
        let (root, binary_id) = self.resources.as_ref()?;
        self.resource_index
            .get_or_init(|| crate::pe_resource_links::index(root, binary_id))
            .as_ref()?
            .note(query)
    }
}

impl CalleeNames {
    fn call_evidence(&self) -> &super::return_uses::call_pointers::Answers {
        if let Some(answers) = self.forwarded_evidence.get() {
            return answers;
        }
        self.call_evidence
            .get_or_init(|| self.read_call_evidence(false))
    }

    /// The call evidence with the forwarded pointer types (bit 96). Only
    /// that layer reads them, so only it pays for them.
    fn forwarded_evidence(&self) -> &super::return_uses::call_pointers::Answers {
        self.forwarded_evidence
            .get_or_init(|| self.read_call_evidence(true))
    }

    fn read_call_evidence(&self, forwarded: bool) -> super::return_uses::call_pointers::Answers {
        let Some(reads) = &self.reads else {
            return Default::default();
        };
        let Some(index) = reads.caller_index() else {
            return Default::default();
        };
        let Some(image) = reads.image() else {
            return Default::default();
        };
        index.pointer_arguments(self, &self.runtime_starts, image, forwarded)
    }

    fn is_arm(&self) -> bool {
        self.architecture == "arm" || crate::aarch64::is_aarch64(&self.architecture)
    }

    /// Both masks of the ARM32 or AArch64 function at `start`, whose bit 0
    /// is set for Thumb.
    fn arm_call_evidence(&self, start: u64) -> (u16, u16) {
        let Some(reads) = &self.reads else {
            return (0, 0);
        };
        // Go code has a convention of its own, also where a call site does
        // not tell.
        let image = reads.image().filter(|image| {
            super::return_uses::call_pointers::arm::supported(image)
                && image.go_call_index().is_none()
        });
        let calls = |image| Some((image, reads.arm_calls(&self.runtime_starts)?));
        let Some((image, calls)) = image.and_then(calls) else {
            return (0, 0);
        };
        let current = usize::from(super::callee_reads::analyzes_as_current());
        self.arm_evidence[current].answer(self, image, &calls, start)
    }

    /// The callee-types layer's stored reader of this image's function
    /// bodies (`CalleeSource::body_signature`), when the names were read
    /// from a store.
    pub(crate) fn stored_reads(&self) -> Option<&super::callee_reads::StoredReads> {
        self.reads.as_ref()
    }

    /// What the image holds at `address` (`CalleeSource::address_name`):
    /// an import stub's import, else what the address book says.
    fn names_layer_address(&self, address: u64) -> Option<super::names::AddressName> {
        if let Some(entry) = self.functions.get(&address) {
            if entry.source == NameSource::ImportStub {
                return Some(super::names::AddressName::ImportThunk(
                    entry.name().to_string(),
                ));
            }
            // Any other name a table or the code gives the start is the
            // function-start rule's to print.
            if !entry.source.inferred() {
                return None;
            }
        }
        self.address_book.lookup(address)
    }
}

/// `[start, end)` of the `__cfstring` sections of a Mach-O image,
/// and of its loaded sections that hold no instructions (a `__TEXT`
/// section such as `__const` is data in an executable segment).
fn macho_sections(tables: CalleeTables<'_>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let mut source = match tables {
        CalleeTables::Stored(root, snapshot) => match nav_format::open_analysis(root, snapshot) {
            Ok(nav_format::Opened::Image(source, _)) => source,
            _ => return Default::default(),
        },
        CalleeTables::Compact(bytes) => Source::from_owned(Arc::clone(bytes)),
    };
    let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
        return Default::default();
    };
    let range = |section: &nav_format::Region| {
        let start = section.address?;
        Some((start, start.checked_add(section.file_size)?))
    };
    let loaded = || {
        layout
            .sections
            .iter()
            .filter(|section| section.loaded && section.segment.is_some())
    };
    let cf_strings = loaded()
        .filter(|section| section.name == "__cfstring")
        .filter_map(range)
        .collect();
    let data = loaded()
        .filter(|section| !section.executable && section.file_size > 0)
        .filter_map(range)
        .collect();
    (cf_strings, data)
}

impl super::literals::LiteralSource for CalleeNames {
    fn function_value(&self, address: u64) -> super::literals::FunctionValue {
        use super::literals::FunctionValue;
        if self.address_book.is_data(address) {
            // A Mach-O section symbol can be in __TEXT without being code.
            return FunctionValue::Data;
        }
        let Some(entry) = self
            .functions
            .get(&address)
            .filter(|entry| entry.source.defines())
        else {
            // An unnamed runtime start already spells its address.
            return FunctionValue::Exact;
        };
        if self.exact_starts.binary_search(&address).is_err() {
            return FunctionValue::Address;
        }
        // A real symbol may also spell a different entry's generated name.
        if let Some(other) = entry
            .name()
            .strip_prefix("sub_")
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            && other != address
            && (self.functions.contains_key(&other)
                || self.runtime_starts.binary_search(&other).is_ok())
        {
            return FunctionValue::Address;
        }
        FunctionValue::Exact
    }

    fn string_window(&self, address: u64, max: usize) -> Option<super::literals::StringWindow> {
        self.strings.window(address, max)
    }

    fn layer_string_window(
        &self,
        address: u64,
        max: usize,
    ) -> Option<super::literals::StringWindow> {
        let mut window = self
            .strings
            .window(address, max)
            .or_else(|| self.log_strings.window(address, max))?;
        // The tail of a longer string (`"Child returned status %d"` inside
        // `"%lu: Child returned status %d"`, which the linker shares) is a
        // string where it starts: the bytes before it back to a NUL are
        // text.
        let text = |byte: u8| matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r');
        if !window.pure && !window.wide && window.previous.is_some_and(text) {
            for back in [256_u64, 64, 16] {
                let Some(start) = address.checked_sub(back) else {
                    continue;
                };
                let Some(before) = self.strings.window(start, back as usize) else {
                    continue;
                };
                if before.bytes.len() != back as usize {
                    continue;
                }
                if let Some(nul) = before.bytes.iter().rposition(|&byte| byte == 0)
                    && before.bytes[nul + 1..].iter().all(|&byte| text(byte))
                {
                    window.previous = Some(0);
                }
                break;
            }
        }
        Some(window)
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        if let Some(name) = self.data.get(&address).or(self.data_exports.get(&address)) {
            return Some((address, name.to_string()));
        }
        // An address inside an object whose symbol gives its size.
        let index = self
            .data_extents
            .partition_point(|&(start, _)| start <= address)
            .checked_sub(1)?;
        let (start, end) = self.data_extents[index];
        (address < end)
            .then(|| self.data.get(&start))
            .flatten()
            .map(|name| (start, name.to_string()))
    }

    fn import_pointer(&self, slot: u64) -> Option<&super::literals::ImportPointer> {
        self.import_pointers.get(&slot)
    }

    fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
        match &self.gba_rom {
            Some(rom) => rom.value(address, bits),
            None => self.constant_data.value(address, bits),
        }
    }

    fn narrow_addresses(&self) -> bool {
        self.gba_rom.is_some()
    }

    fn literal_pool_word(&self, address: u64) -> Option<u32> {
        self.gba_rom.as_ref()?.pool_word(address)
    }
}

/// Visit the executable bytes of `[start, start + length)` in windows the
/// image reads at once. Consecutive windows overlap by [`WINDOW_OVERLAP`]
/// bytes, so a pattern that short is seen whole in some window. Returns
/// false when `scanned` reached [`MAX_THUNK_SCAN_BYTES`] first.
fn scan_windows(
    image: &Image,
    start: u64,
    length: u64,
    scanned: &mut usize,
    visit: impl FnMut(u64, &[u8]),
) -> bool {
    scan_windows_within(MAX_THUNK_SCAN_BYTES, image, start, length, scanned, visit)
}

/// [`scan_windows`] with another bound.
fn scan_windows_within(
    bound: usize,
    image: &Image,
    start: u64,
    length: u64,
    scanned: &mut usize,
    mut visit: impl FnMut(u64, &[u8]),
) -> bool {
    let mut offset = 0_u64;
    while offset < length {
        if *scanned >= bound {
            return false;
        }
        let want = (length - offset).min(SCAN_WINDOW as u64) as usize;
        let address = start + offset;
        let Ok(bytes) = image.read_code(address, want) else {
            break;
        };
        *scanned += bytes.len();
        visit(address, &bytes);
        if bytes.len() < SCAN_WINDOW {
            break;
        }
        offset += (SCAN_WINDOW - WINDOW_OVERLAP) as u64;
    }
    true
}

/// The image base and the `(rva, size)` of data directory `index` of a
/// PE32+ image, from its optional header.
fn pe_directory(
    source: &mut crate::nav_format::Source,
    index: u64,
) -> anyhow::Result<Option<(u64, u32, u32)>> {
    let header = source.read(0, 64)?;
    let pe = u64::from(u32::from_le_bytes([
        header[60], header[61], header[62], header[63],
    ]));
    let fixed = source.read(pe + 24, 112)?;
    if u16::from_le_bytes([fixed[0], fixed[1]]) != 0x20b {
        return Ok(None);
    }
    let image_base = u64::from_le_bytes(fixed[24..32].try_into()?);
    let directories = u32::from_le_bytes(fixed[108..112].try_into()?);
    if u64::from(directories) <= index {
        return Ok(None);
    }
    let entry = source.read(pe + 24 + 112 + index * 8, 8)?;
    let rva = u32::from_le_bytes(entry[0..4].try_into()?);
    let size = u32::from_le_bytes(entry[4..8].try_into()?);
    Ok((rva != 0 && size != 0).then_some((image_base, rva, size)))
}

/// The file offset of `length` bytes at a loaded virtual address.
fn mapped_offset(layout: &crate::nav_format::Layout, address: u64, length: u64) -> Option<u64> {
    layout.sections.iter().find_map(|section| {
        let start = section.address?;
        let end = start.checked_add(section.file_size)?;
        (address >= start && address.checked_add(length)? <= end)
            .then(|| section.file_offset + (address - start))
    })
}

/// The name a PE32+ image's export directory gives the image
/// (`IMAGE_EXPORT_DIRECTORY.Name`, at offset 12), when it is a plain file
/// name of at most 255 bytes.
pub(crate) fn export_image_name(
    source: &mut crate::nav_format::Source,
    layout: &crate::nav_format::Layout,
) -> anyhow::Result<Option<String>> {
    let Some((image_base, rva, _)) = pe_directory(source, 0)? else {
        return Ok(None);
    };
    let Some(at) = mapped_offset(layout, image_base.saturating_add(u64::from(rva)), 16) else {
        return Ok(None);
    };
    let directory = source.read(at, 16)?;
    let name_rva = u32::from_le_bytes(directory[12..16].try_into()?);
    let address = image_base.saturating_add(u64::from(name_rva));
    // The longest readable prefix of up to 256 bytes.
    let Some(at) = (1..=256)
        .rev()
        .find_map(|length| mapped_offset(layout, address, length).map(|at| (at, length)))
    else {
        return Ok(None);
    };
    let bytes = source.read(at.0, at.1 as usize)?;
    let Some(end) = bytes.iter().position(|&byte| byte == 0) else {
        return Ok(None);
    };
    let name = &bytes[..end];
    Ok((!name.is_empty()
        && name
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')))
    .then(|| String::from_utf8_lossy(name).into_owned()))
}

/// The Control Flow Guard slots of a PE32+ image's load configuration
/// directory: `(slot, routine the file's slot holds, name)`. Field offsets
/// are those of `IMAGE_LOAD_CONFIG_DIRECTORY64` in `winnt.h`:
/// `GuardCFCheckFunctionPointer` at 112 and `GuardCFDispatchFunctionPointer`
/// at 120. A directory too short to hold a field does not declare it.
pub(crate) fn guard_slots(
    source: &mut crate::nav_format::Source,
    layout: &crate::nav_format::Layout,
) -> anyhow::Result<Vec<(u64, Option<u64>, &'static str)>> {
    const LOAD_CONFIG: u64 = 10;
    const FIELDS: [(usize, &str); 2] =
        [(112, "_guard_check_icall"), (120, "_guard_dispatch_icall")];
    let Some((image_base, rva, size)) = pe_directory(source, LOAD_CONFIG)? else {
        return Ok(Vec::new());
    };
    let file_offset = |address: u64, length: u64| mapped_offset(layout, address, length);
    let directory_address = image_base.saturating_add(u64::from(rva));
    let Some(at) = file_offset(directory_address, 4) else {
        return Ok(Vec::new());
    };
    // The directory's own first field is its size, which may be smaller
    // than the data directory entry says.
    let declared = source.read(at, 4)?;
    let length = u64::from(u32::from_le_bytes(declared[..4].try_into()?))
        .min(u64::from(size))
        .min(256);
    let Some(at) = file_offset(directory_address, length) else {
        return Ok(Vec::new());
    };
    let directory = source.read(at, length as usize)?;
    let mut slots = Vec::new();
    for (offset, name) in FIELDS {
        let Some(bytes) = directory.get(offset..offset + 8) else {
            continue;
        };
        let slot = u64::from_le_bytes(bytes.try_into()?);
        if slot == 0 {
            continue;
        }
        let target = match file_offset(slot, 8) {
            Some(at) => {
                let value = source.read(at, 8)?;
                Some(u64::from_le_bytes(value[..8].try_into()?)).filter(|&target| target != 0)
            }
            None => None,
        };
        slots.push((slot, target, name));
    }
    Ok(slots)
}

/// Read-only data bytes read in all when looking for vtables.
const MAX_VTABLE_DATA_BYTES: usize = 64 * 1024 * 1024;
/// Code addresses of read-only data kept as possible vtable starts.
const MAX_VTABLE_REFERENCES: usize = 1 << 21;
/// Slots read from one table.
const MAX_VTABLE_SLOTS: usize = 1024;
/// Functions named from vtable slots in all.
const MAX_VTABLE_NAMES: usize = 1 << 20;
/// Longest RTTI type name read.
const MAX_RTTI_NAME: usize = 256;

/// Every address a `lea r64, [rip + disp32]` in `bytes` (read at `base`)
/// computes: REX.W (48, or 4C for r8..r15), 8D, a ModRM byte with mod 00
/// and r/m 101. Every byte offset is tried; the caller keeps only targets
/// that pass its own checks.
pub fn rip_lea_targets(base: u64, bytes: &[u8]) -> Vec<u64> {
    let mut found = Vec::new();
    for at in 0..bytes.len().saturating_sub(6) {
        if bytes[at] & 0xfb != 0x48 || bytes[at + 1] != 0x8d || bytes[at + 2] & 0xc7 != 0x05 {
            continue;
        }
        let displacement =
            i32::from_le_bytes([bytes[at + 3], bytes[at + 4], bytes[at + 5], bytes[at + 6]]);
        found.push(
            base.wrapping_add(at as u64)
                .wrapping_add(7)
                .wrapping_add_signed(i64::from(displacement)),
        );
    }
    found
}

/// The read-only data of an image, by address.
pub struct ReadOnlyData {
    /// `(address, bytes)` ascending and disjoint.
    pub blocks: Vec<(u64, Vec<u8>)>,
}

impl ReadOnlyData {
    fn bytes(&self, address: u64, length: usize) -> Option<&[u8]> {
        let position = self
            .blocks
            .partition_point(|(start, _)| *start <= address)
            .checked_sub(1)?;
        let (start, bytes) = &self.blocks[position];
        let at = usize::try_from(address - start).ok()?;
        bytes.get(at..at.checked_add(length)?)
    }

    fn u64(&self, address: u64) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(address, 8)?.try_into().ok()?))
    }

    fn u32(&self, address: u64) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(address, 4)?.try_into().ok()?))
    }

    fn contains(&self, address: u64) -> bool {
        self.bytes(address, 1).is_some()
    }
}

/// The class an MSVC x64 RTTI complete object locator names, when the
/// table at `table` is preceded by a pointer to one: the locator's
/// signature is 1 and its self RVA is its own RVA, and its type
/// descriptor's decorated name is a plain class or struct name
/// (`.?AVName@Namespace@@`). `None` for anything else.
pub fn rtti_class(data: &ReadOnlyData, image_base: u64, table: u64) -> Option<String> {
    let locator = data.u64(table.checked_sub(8)?)?;
    let signature = data.u32(locator)?;
    let self_rva = data.u32(locator.checked_add(20)?)?;
    if signature != 1 || image_base.checked_add(u64::from(self_rva))? != locator {
        return None;
    }
    let descriptor = image_base.checked_add(u64::from(data.u32(locator.checked_add(12)?)?))?;
    let name_at = descriptor.checked_add(16)?;
    let mut name = Vec::new();
    for offset in 0..MAX_RTTI_NAME as u64 {
        match *data.bytes(name_at.checked_add(offset)?, 1)?.first()? {
            0 => break,
            byte => name.push(byte),
        }
    }
    let name = std::str::from_utf8(&name).ok()?;
    let body = name
        .strip_prefix(".?AV")
        .or_else(|| name.strip_prefix(".?AU"))?
        .strip_suffix("@@")?;
    let parts: Vec<&str> = body.split('@').collect();
    let identifier = |part: &&str| {
        part.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    if parts.is_empty() || !parts.iter().all(identifier) {
        return None;
    }
    Some(parts.into_iter().rev().collect::<Vec<_>>().join("::"))
}

/// Functions held by PE vtables, and the name each is given.
///
/// A vtable is taken to start at an address of read-only data that code
/// computes with a RIP-relative `lea` (observed: the instruction and the
/// table's bytes) and whose first two pointer-sized entries point into
/// executable code. Its slots run to the first entry that does not point
/// into code or to the next address code computes. That such a table is a
/// vtable is inferred: compilers store these addresses into an object's
/// first field, which this does not check.
///
/// A function in several tables takes the name of the lowest table that
/// holds it: `<Class>::vfunc_<slot>` when an RTTI locator names the class
/// (see [`rtti_class`]) and no other function would print the same name (a
/// class has one table per base it shares an object with, each numbered
/// from slot 0), `vtable_<table address>::vfunc_<slot>` otherwise.
pub fn find_vtables(
    data: &ReadOnlyData,
    executable: &[(u64, u64)],
    references: &std::collections::BTreeSet<u64>,
    image_base: Option<u64>,
) -> Vec<(u64, String)> {
    // Ascending and merged, so a lookup is a binary search whatever the
    // number of executable sections.
    let mut ranges: Vec<(u64, u64)> = executable
        .iter()
        .copied()
        .filter(|(start, end)| start < end)
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    let code = |address: u64| {
        let position = merged.partition_point(|&(start, _)| start <= address);
        position > 0 && address < merged[position - 1].1
    };
    // Function -> (table, slot, RTTI class of the table).
    let mut held: HashMap<u64, (u64, usize, Option<Rc<str>>)> = HashMap::new();
    let mut order = Vec::new();
    for &table in references {
        if table % 8 != 0 || !data.contains(table) {
            continue;
        }
        let mut functions = Vec::new();
        for slot in 0..MAX_VTABLE_SLOTS as u64 {
            let Some(at) = table.checked_add(8 * slot) else {
                break;
            };
            if slot > 0 && references.contains(&at) {
                break;
            }
            match data.u64(at) {
                Some(function) if code(function) => functions.push(function),
                _ => break,
            }
        }
        if functions.len() < 2 {
            continue;
        }
        let class: Option<Rc<str>> = image_base
            .and_then(|base| rtti_class(data, base, table))
            .map(Rc::from);
        for (slot, function) in functions.into_iter().enumerate() {
            if held.len() >= MAX_VTABLE_NAMES {
                break;
            }
            held.entry(function).or_insert_with(|| {
                order.push(function);
                (table, slot, class.clone())
            });
        }
    }
    // A class has a table per base it shares an object with, each numbered
    // from slot 0: a class name is kept only where it names one function,
    // so two callees never print the same name.
    let mut uses: HashMap<String, usize> = HashMap::new();
    let rtti = |class: &str, slot: usize| format!("{class}::vfunc_{slot}");
    for (_, slot, class) in held.values() {
        if let Some(class) = class {
            *uses.entry(rtti(class, *slot)).or_default() += 1;
        }
    }
    order
        .into_iter()
        .filter_map(|function| {
            let (table, slot, class) = held.remove(&function)?;
            let name = class
                .map(|class| rtti(&class, slot))
                .filter(|name| uses.get(name) == Some(&1))
                .unwrap_or_else(|| format!("vtable_{table:x}::vfunc_{slot}"));
            Some((function, name))
        })
        .collect()
}

/// [`find_vtables`] over an image: its RIP-relative `lea` targets and its
/// readable, non-writable, non-executable file-backed segments. The flag
/// is false when a scan bound cut the search.
pub fn vtable_slots(image: &Image, image_base: Option<u64>) -> (Vec<(u64, String)>, bool) {
    let executable: Vec<(u64, u64)> = image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
        .map(|segment| {
            (
                segment.address,
                segment.address.saturating_add(segment.memory_size),
            )
        })
        .collect();
    let mut complete = true;
    let mut data = ReadOnlyData { blocks: Vec::new() };
    let mut read = 0_usize;
    for (index, segment) in image.info.segments.iter().enumerate() {
        // Resources, relocations and unwind data hold no code pointers.
        if !segment.readable
            || segment.writable
            || segment.executable
            || matches!(segment.name.as_deref(), Some(".rsrc" | ".reloc" | ".pdata"))
        {
            continue;
        }
        let backed = segment.file_size.min(segment.memory_size);
        let mut bytes = Vec::new();
        let mut delta = 0_u64;
        while delta < backed {
            if read >= MAX_VTABLE_DATA_BYTES {
                complete = false;
                break;
            }
            let Ok(chunk) = image.read_data_chunk(index, delta, SCAN_WINDOW) else {
                break;
            };
            if chunk.is_empty() {
                break;
            }
            read += chunk.len();
            delta += chunk.len() as u64;
            bytes.extend_from_slice(&chunk);
        }
        if !bytes.is_empty() {
            data.blocks.push((segment.address, bytes));
        }
    }
    data.blocks.sort_by_key(|(address, _)| *address);
    let mut references = std::collections::BTreeSet::new();
    let mut scanned = 0_usize;
    for &(start, end) in &executable {
        let length = end - start;
        let finished = scan_windows(image, start, length, &mut scanned, |address, bytes| {
            for target in rip_lea_targets(address, bytes) {
                if references.len() < MAX_VTABLE_REFERENCES && data.contains(target) {
                    references.insert(target);
                }
            }
        });
        if !finished || references.len() >= MAX_VTABLE_REFERENCES {
            complete = false;
            break;
        }
    }
    (
        find_vtables(&data, &executable, &references, image_base),
        complete,
    )
}

/// The file offset of the delay import descriptor that the MSVC tail-merge
/// routine at `address` hands to the delay-load helper, when its code has
/// that routine's shape: on one straight path, rdx is set from rax (the
/// row) and rcx to the descriptor's address before the one direct call,
/// rax is not written after it, and the path ends `jmp rax`.
fn tail_merge_descriptor(image: &Image, address: u64) -> Option<u64> {
    use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, OpKind, Register};
    const MAX_INSTRUCTIONS: usize = 48;
    let bytes = image.read_code(address, 256).ok()?;
    let mut decoder = Decoder::with_ip(64, &bytes, address, DecoderOptions::NONE);
    let (mut row, mut descriptor, mut called) = (false, None, false);
    for _ in 0..MAX_INSTRUCTIONS {
        if !decoder.can_decode() {
            return None;
        }
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return None;
        }
        match instruction.flow_control() {
            FlowControl::Next => {
                let destination = instruction.op0_register().full_register();
                let writes_register =
                    instruction.op0_kind() == OpKind::Register && instruction.op_count() > 1;
                if called {
                    if writes_register
                        && destination == Register::RAX
                        && !matches!(instruction.code(), Code::Cmp_rm64_r64 | Code::Test_rm64_r64)
                    {
                        return None;
                    }
                    continue;
                }
                if instruction.code() == Code::Mov_r64_rm64
                    && destination == Register::RDX
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op1_register() == Register::RAX
                {
                    row = true;
                } else if instruction.code() == Code::Lea_r64_m
                    && destination == Register::RCX
                    && instruction.is_ip_rel_memory_operand()
                {
                    descriptor = image.pe_file_offset(instruction.ip_rel_memory_address());
                } else if writes_register
                    && matches!(destination, Register::RAX | Register::RCX | Register::RDX)
                    && instruction.code() != Code::Cmp_rm64_r64
                {
                    return None;
                }
            }
            FlowControl::Call
                if !called && row && instruction.op0_kind() == OpKind::NearBranch64 =>
            {
                called = true;
            }
            FlowControl::IndirectBranch
                if called
                    && instruction.code() == Code::Jmp_rm64
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register() == Register::RAX =>
            {
                return descriptor;
            }
            // A jump on the path (MSVC's `jmp` to the final `jmp rax`).
            FlowControl::UnconditionalBranch if instruction.op0_kind() == OpKind::NearBranch64 => {
                let target = instruction.near_branch_target();
                let offset = usize::try_from(target.checked_sub(address)?).ok()?;
                if offset >= bytes.len() {
                    return None;
                }
                decoder.set_position(offset).ok()?;
                decoder.set_ip(target);
            }
            _ => return None,
        }
    }
    None
}

/// `(entry, slot)` of every x86-64 stub in `bytes` (read at `base`) whose
/// jump is `jmp [rip+disp32]`. A `bnd` prefix (F2) and an `endbr64`
/// (F3 0F 1E FA) may come first: each address a call can enter the stub
/// at is listed.
pub fn x86_stub_entries(base: u64, bytes: &[u8]) -> Vec<(u64, u64)> {
    let mut found = Vec::new();
    for at in 0..bytes.len().saturating_sub(5) {
        if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
            continue;
        }
        let displacement =
            i32::from_le_bytes([bytes[at + 2], bytes[at + 3], bytes[at + 4], bytes[at + 5]]);
        let here = base + at as u64;
        let slot = here
            .wrapping_add(6)
            .wrapping_add_signed(i64::from(displacement));
        found.push((here, slot));
        let mut entry = at;
        if entry >= 1 && bytes[entry - 1] == 0xf2 {
            entry -= 1;
            found.push((base + entry as u64, slot));
        }
        if entry >= 4 && bytes[entry - 4..entry] == [0xf3, 0x0f, 0x1e, 0xfa] {
            found.push((base + entry as u64 - 4, slot));
        }
    }
    found
}

/// `(entry, slot)` of every AArch64 PLT stub in `bytes` (read at `base`, a
/// multiple of four): an optional `bti c`, `adrp x16, page`,
/// `ldr x17, [x16, #offset]`, and `br x17` within the next two words.
pub fn aarch64_stub_entries(base: u64, bytes: &[u8]) -> Vec<(u64, u64)> {
    let word = |index: usize| {
        bytes
            .get(index * 4..index * 4 + 4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };
    let mut found = Vec::new();
    for index in 0..bytes.len() / 4 {
        let (Some(adrp), Some(load)) = (word(index), word(index + 1)) else {
            break;
        };
        if adrp & 0x9f00_001f != 0x9000_0010 || load & 0xffc0_03ff != 0xf940_0211 {
            continue;
        }
        if !(index + 2..index + 4).any(|next| word(next) == Some(0xd61f_0220)) {
            continue;
        }
        let here = base + 4 * index as u64;
        let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
        let page = ((i64::from(immediate) << 43) >> 43) << 12;
        let slot = (here & !0xfff)
            .wrapping_add_signed(page)
            .wrapping_add(u64::from((load >> 10) & 0xfff) * 8);
        found.push((here, slot));
        if index > 0 && word(index - 1) == Some(0xd503_245f) {
            found.push((here - 4, slot));
        }
    }
    found
}

/// The exact arm64e __auth_stubs form using the fixup slot as the modifier.
fn objc_arc_auth_stub_slot(address: u64, bytes: &[u8]) -> Option<u64> {
    let bytes: &[u8; 16] = bytes.try_into().ok()?;
    let word =
        |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
    let adrp = word(0);
    let add = word(1);
    if !address.is_multiple_of(4)
        || adrp & 0x9f00_001f != 0x9000_0011
        || add & 0xffc0_03ff != 0x9100_0231
        || word(2) != 0xf940_0230
        || word(3) != 0xd71f_0a11
    {
        return None;
    }
    let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
    let pages = i64::from(((immediate << 11) as i32) >> 11);
    (address & !0xfff)
        .checked_add_signed(pages << 12)?
        .checked_add(u64::from((add >> 10) & 0xfff))
        .filter(|slot| slot.is_multiple_of(8))
}

/// The pointer slot that the stub at `address` of a Mach-O file jumps through,
/// for the forms Apple's linker and LLD write: `adrp x16, page; ldr x16, [x16,
/// #offset]; br x16`, before that `nop; ldr x16, slot; br x16`, and on x86-64
/// `jmp [rip+disp32]`.
fn macho_stub_slot(arm: bool, address: u64, bytes: &[u8]) -> Option<u64> {
    if !arm {
        let found = x86_stub_entries(address, bytes.get(..6)?);
        let stub = found.into_iter().find(|&(entry, _)| entry == address);
        return stub.map(|(_, slot)| slot);
    }
    let word = |index: usize| {
        let bytes = bytes.get(index * 4..index * 4 + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let (first, load) = (word(0)?, word(1)?);
    if !address.is_multiple_of(4) || word(2)? != 0xd61f_0200 {
        return None;
    }
    // A field of `bits` bits is a signed number of units.
    let signed = |field: u32, bits: u32| i64::from(((field << (32 - bits)) as i32) >> (32 - bits));
    if first & 0x9f00_001f == 0x9000_0010 && load & 0xffc0_03ff == 0xf940_0210 {
        let page = signed((((first >> 5) & 0x7ffff) << 2) | ((first >> 29) & 3), 21);
        return (address & !0xfff)
            .checked_add_signed(page << 12)?
            .checked_add(u64::from((load >> 10) & 0xfff) * 8);
    }
    if first == 0xd503_201f && load & 0xff00_001f == 0x5800_0010 {
        let distance = signed((load >> 5) & 0x7ffff, 19) * 4;
        return (address + 4).checked_add_signed(distance);
    }
    None
}

/// Authenticated stubs were historically named by their indirect-symbol
/// row. Keep that name and attach a library only when the decoded pointer
/// slot agrees exactly; a conflicting row is not a trusted import contract.
fn agreed_stub_contract(
    table_name: &str,
    slot: u64,
    named: &HashMap<u64, (String, Option<String>)>,
) -> Option<(String, Option<String>)> {
    let (slot_name, library) = named.get(&slot)?;
    (slot_name == table_name).then(|| (table_name.to_owned(), library.clone()))
}

/// The stubs and pointer slots the Mach-O indirect symbol table binds.
fn macho_indirect_bindings(
    tables: CalleeTables<'_>,
) -> anyhow::Result<Option<(Vec<crate::symbols::IndirectBinding>, bool)>> {
    match tables {
        CalleeTables::Stored(root, snapshot) => {
            crate::symbols::macho_indirect_bindings(root, snapshot, MAX_BINDINGS)
        }
        CalleeTables::Compact(bytes) => crate::symbols::macho_indirect_bindings_from_source(
            &mut Source::from_owned(Arc::clone(bytes)),
            MAX_BINDINGS,
        ),
    }
}

/// The slots among `bindings`, the binds of `fixups`, that hold exactly the
/// Darwin stack-check import of an unencrypted arm64e image.
fn darwin_stack_check_slots(
    image: &Image,
    fixups: &crate::macho_fixups::FixupTable,
    bindings: &[(u64, &str, Option<&str>)],
) -> Vec<u64> {
    let stack_check = |name: &str, library: Option<&str>| {
        name == darwin_stack_check::SYMBOL && library == Some(darwin_stack_check::LIBSYSTEM)
    };
    let check_stack = image.info.encryption.is_none()
        && image.info.architecture == "aarch64"
        && bindings
            .iter()
            .any(|&(_, name, library)| stack_check(name, library))
        && image
            .read_mapped_bytes(fixups.image_base, 28)
            .is_ok_and(|header| darwin_stack_check::valid_header(&header.bytes));
    if !check_stack {
        return Vec::new();
    }
    bindings
        .iter()
        .filter(|&&(slot, name, library)| {
            stack_check(name, library) && darwin_stack_check::exact_system_binding(fixups, slot)
        })
        .map(|&(slot, ..)| slot)
        .collect()
}

fn verified_objc_arc_stub(image: &Image, address: u64, raw: &str) -> Option<ObjcArcRegister> {
    use crate::macho_fixups::{FixupSource, FixupStatus, FixupTarget, PacKey, PointerAuth};

    let contract = ObjcArcRegister::from_symbol(raw)?;
    const LIBOBJC: &str = "/usr/lib/libobjc.A.dylib";
    if image.info.encryption.is_some() || !image.is_executable_address(address) {
        return None;
    }
    let slot = objc_arc_auth_stub_slot(address, &image.read_code(address, 16).ok()?)?;
    let declared = image.import_slots().get(&slot)?;
    if declared.name.as_ref()?.0 != raw || *declared.library.as_ref()?.0 != *LIBOBJC {
        return None;
    }
    let table = image.macho_fixups()?;
    if table.status != FixupStatus::Complete || table.source != Some(FixupSource::ChainedFixups) {
        return None;
    }
    let binding = table.at(slot)?;
    let FixupTarget::Bind { import, addend: 0 } = binding.target else {
        return None;
    };
    let import = table.import(import)?;
    (binding.width == 8
        && binding.auth
            == Some(PointerAuth {
                key: PacKey::Ia,
                diversity: 0,
                address_diversity: true,
            })
        && import.library.as_deref() == Some(LIBOBJC)
        && import.name.as_deref() == Some(raw)
        && import.library_ordinal > 0
        && import.addend == 0
        && !import.weak)
        .then_some(contract)
}

fn entry_name(raw: &str, format: &str, source: NameSource) -> String {
    match source {
        NameSource::GoRuntime => go_identifier(raw),
        _ => display_name(raw, format),
    }
}

/// [`exact_function_starts_named`], making every printed name it reads.
#[cfg(test)]
fn exact_function_starts<'a>(
    format: &str,
    candidates: &[(u64, NameSource, String, Option<String>)],
    objects: impl Iterator<Item = (u64, &'a str)>,
) -> Vec<u64> {
    exact_function_starts_named(
        format,
        candidates,
        &[],
        objects.map(|(address, raw)| (address, raw, None)),
    )
}

/// Use the same source precedence as direct calls. Do this before dropping
/// aliases at each address and before discarding the raw Go spellings.
/// Only potential exact identifiers need an index. Its keys borrow the
/// bounded table text and the resulting list retains no extra name strings.
///
/// The printed names the caller already made are reused: `displayed[i]`
/// is that of `candidates[i]`, and an object's is its third field, when
/// given. A name not given is made here, and only when some identifier is
/// at stake: demangling is most of the work of the names. The order the
/// rows are read in does not change the answer: a row only removes
/// identifiers, each by the address it keeps.
fn exact_function_starts_named<'a>(
    format: &str,
    candidates: &[(u64, NameSource, String, Option<String>)],
    displayed: &[Option<Box<str>>],
    objects: impl Iterator<Item = (u64, &'a str, Option<&'a str>)>,
) -> Vec<u64> {
    let mut owners = HashMap::new();
    for rows in candidates.chunk_by(|a, b| a.0 == b.0) {
        let (address, source, raw, _) = &rows[0];
        if source.defines() && super::literals::identifier(raw) {
            owners.insert(raw.as_str(), *address);
        }
    }
    if owners.is_empty() {
        return Vec::new();
    }
    // Repeated rows at the same address are harmless. Check aliases,
    // data and imports against both the original and displayed spellings.
    let mut observe = |address, raw: &str, displayed: &str, selected: bool| {
        let bounded;
        let displayed = if displayed.len() > MAX_NAME_BYTES {
            // Function values use the same bounded C spelling as calls.
            bounded = c_identifier(displayed);
            bounded.as_str()
        } else {
            displayed
        };
        if (selected && raw != displayed) || owners.get(raw).is_some_and(|&owner| owner != address)
        {
            owners.remove(raw);
        }
        if owners.get(displayed).is_some_and(|&owner| owner != address) {
            owners.remove(displayed);
        }
    };
    let mut first = 0;
    for rows in candidates.chunk_by(|a, b| a.0 == b.0) {
        for (index, (address, source, raw, _)) in rows.iter().enumerate() {
            match displayed.get(first + index).and_then(Option::as_deref) {
                Some(name) => observe(*address, raw, name, index == 0),
                None => observe(*address, raw, &entry_name(raw, format, *source), index == 0),
            }
        }
        first += rows.len();
    }
    for (address, raw, name) in objects {
        match name {
            Some(name) => observe(address, raw, name, false),
            None => observe(address, raw, &display_name(raw, format), false),
        }
    }
    let mut starts: Vec<u64> = owners.into_values().collect();
    starts.sort_unstable();
    starts
}

/// The printed name of each row that is the first of its address in
/// `rows` (sorted by address), the one kept; none for the others.
fn first_row_names<T>(
    rows: &[T],
    address: impl Fn(&T) -> u64,
    name: impl Fn(&T) -> String,
) -> Vec<Option<Box<str>>> {
    let mut previous = None;
    rows.iter()
        .map(|row| {
            let here = address(row);
            let first = previous != Some(here);
            previous = Some(here);
            first.then(|| name(row).into_boxed_str())
        })
        .collect()
}

/// The import slots and stubs of an image that lead to an export it defines
/// itself, each with the address of the definition, ascending.
#[derive(Debug, Default)]
struct OwnExports {
    slots: Vec<(u64, u64)>,
    stubs: Vec<(u64, u64)>,
}

impl OwnExports {
    /// `stubs`: the import stubs of the image and the slot each jumps through.
    fn new(image: &Image, stubs: &[(u64, u64)]) -> Self {
        if stubs.is_empty() {
            return Self::default();
        }
        let definitions = image.elf_slot_definitions();
        let slots = definitions.iter().map(|(&slot, to)| (slot, to.address));
        let mut stubs: Vec<(u64, u64)> = stubs
            .iter()
            .filter_map(|&(stub, slot)| Some((stub, definitions.get(&slot)?.address)))
            .collect();
        stubs.sort_unstable();
        stubs.dedup_by_key(|row| row.0);
        Self {
            slots: slots.collect(),
            stubs,
        }
    }
}

#[derive(Default)]
struct Builder {
    format: String,
    /// (address, source, raw name, library) of every function name found.
    candidates: Vec<(u64, NameSource, String, Option<String>)>,
    elf_i386_entries: Vec<u32>,
    elf_i386_symbols_unavailable: bool,
    plt_declarations: Vec<u64>,
    plt_slots: Vec<(u64, u64)>,
    /// Every decoded entry of an ELF x86-64 image's PLT sections and the
    /// slot it jumps through (`CalleeNames::plt_stubs`).
    plt_stubs: Vec<(u64, u64)>,
    /// The same of another ELF image (`CalleeNames::own_exports`).
    other_stubs: Vec<(u64, u64)>,
    slots: Vec<(u64, String, Option<String>)>,
    plain_stub_libraries: HashMap<u64, Box<str>>,
    objc_arc_registers: HashMap<u64, ObjcArcRegister>,
    darwin_stack_checks: BTreeSet<u64>,
    /// PE exports with an ordinal and no name, until the image's own name
    /// is read.
    ordinal_exports: Vec<(u64, u32)>,
    /// The PE image base, when the PE headers were read.
    image_base: Option<u64>,
    partial: bool,
    warnings: Vec<String>,
    /// Data objects the symbol tables name: `(address, raw name)`.
    data: Vec<(u64, String)>,
    /// Untyped and absolute symbols occupy names without proving a type.
    untyped: Vec<(u64, String)>,
    /// Import slots bound to data objects: `(slot, raw name)`.
    data_slots: Vec<(u64, String)>,
    /// `(start, size)` of the data objects of `data` whose symbol gives a size.
    data_sizes: Vec<(u64, u64)>,
    /// PE exports at non-executable addresses: `(address, raw name)`.
    export_data: Vec<(u64, String)>,
    /// Routines `crate::libid` identified, with the rule.
    identified: Vec<(u64, &'static str)>,
    /// Delay-load tail-merge routines.
    delay_merges: Vec<u64>,
    /// Delay-load import slots and their descriptor's file offset.
    delay_slots: HashMap<u64, u64>,
    /// Decoded delay-load thunks: (entry, (tail merge, row)).
    delay_thunks: Vec<(u64, (u64, u64))>,
    guard_dispatch_starts: BTreeSet<u64>,
    guard_dispatch_slots: BTreeSet<u64>,
    pe32_thunks: Vec<(u64, calls::Pe32ImportThunk)>,
    /// Recognised Microsoft x64 run-time routines, by address.
    msvc_x64_helpers: Vec<(u64, calls::MsvcX64Helper)>,
    power_save_millicode: Vec<(u64, crate::power_ir::PowerSaveMillicode)>,
    power_toc: Option<u64>,
    power_got: Option<(u64, Vec<u8>)>,
}

#[derive(Clone, Copy)]
enum CalleeTables<'a> {
    Stored(&'a Path, &'a Path),
    Compact(&'a Arc<[u8]>),
}

impl Builder {
    /// The bytes of the read-only string sections (see [`StringSections`]),
    /// at most [`MAX_STRING_SECTION_BYTES`] in all. Go binaries are left
    /// out by the caller: Go strings carry a length and no terminating NUL.
    /// With `capture`, a reader of the whole file the layout describes, the
    /// same sections are listed and their bytes are left in the capture.
    /// The image's read-only string sections; with `log`, its log-format
    /// string sections instead (Mach-O `__oslogstring`, strings only).
    fn string_sections(
        &mut self,
        tables: CalleeTables<'_>,
        capture: Option<CaptureReader>,
        log: bool,
    ) -> StringSections {
        let mut source = match tables {
            CalleeTables::Stored(root, snapshot) => match nav_format::open_analysis(root, snapshot)
            {
                Ok(nav_format::Opened::Image(source, _)) => source,
                _ => return StringSections::default(),
            },
            CalleeTables::Compact(bytes) => Source::from_owned(Arc::clone(bytes)),
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return StringSections::default();
        };
        let format = self.format.clone();
        let wanted = |name: &str| match format.as_str() {
            "macho" if log => name == "__oslogstring",
            _ if log => false,
            // A relocatable object keeps its merged-string sections apart
            // (`.rodata.str1.1`, `.rodata.str1.8`), and its layout keeps
            // their names.
            "elf" => {
                name == ".rodata"
                    || name
                        .strip_prefix(".rodata.")
                        .is_some_and(|rest| rest.starts_with("str") || rest.contains(".str"))
            }
            "macho" => name == "__cstring",
            "pe" => name == ".rdata",
            _ => false,
        };
        // A layout of a slice of the file has offsets the capture does not.
        let capture = capture.filter(|capture| source.base == 0 && source.size == capture.len());
        // Sections that hold strings only (`literals`).
        let only_strings = |name: &str| match format.as_str() {
            _ if log => true,
            "elf" => name
                .strip_prefix(".rodata.")
                .is_some_and(|rest| rest.starts_with("str") || rest.contains(".str")),
            "macho" => name == "__cstring",
            _ => false,
        };
        let mut blocks = Vec::new();
        let mut captured = Vec::new();
        let mut pure = Vec::new();
        let mut kept = 0_usize;
        for section in &layout.sections {
            let Some(address) = section.address else {
                continue;
            };
            if !wanted(&section.name) || section.executable || section.writable {
                continue;
            }
            if only_strings(&section.name) {
                pure.push((address, address.saturating_add(section.file_size)));
            }
            let length = usize::try_from(section.file_size)
                .unwrap_or(usize::MAX)
                .min(MAX_STRING_SECTION_BYTES - kept);
            if length == 0 {
                self.warn(format!(
                    "only the first {MAX_STRING_SECTION_BYTES} bytes of string sections were read"
                ));
                break;
            }
            if capture.is_some() {
                // What `Source::read` accepts: a range inside the image.
                if section
                    .file_offset
                    .checked_add(length as u64)
                    .is_some_and(|end| end <= source.size)
                {
                    kept += length;
                    captured.push((address, section.file_offset, length));
                }
                continue;
            }
            let Ok(bytes) = source.read(section.file_offset, length) else {
                continue;
            };
            kept += bytes.len();
            blocks.push((address, bytes));
        }
        blocks.sort_by_key(|(address, _)| *address);
        captured.sort_by_key(|(address, ..)| *address);
        StringSections {
            blocks,
            wide: format == "pe",
            captured,
            capture,
            pure,
        }
    }

    /// Name every function a PE vtable slot holds (see [`vtable_slots`]),
    /// below every table-read name.
    fn pe_vtables(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let (slots, complete) = vtable_slots(image, self.image_base);
        if !complete {
            self.warn(format!(
                "vtables were looked for within the first {MAX_THUNK_SCAN_BYTES} code bytes and \
                 {MAX_VTABLE_DATA_BYTES} read-only data bytes only"
            ));
        }
        for (function, name) in slots {
            self.candidates
                .push((function, NameSource::VtableSlot, name, None));
        }
    }

    /// Function names and selector references from Objective-C metadata.
    /// Symbol-table names keep precedence over these.
    #[allow(clippy::type_complexity)]
    fn objc(&mut self, image: &Image) -> (InputMap<u64, Box<str>>, InputMap<u64, Box<str>>) {
        if self.format != "macho" {
            return Default::default();
        }
        match crate::macho_meta_query::read_image(image) {
            Ok(Some(md)) => {
                for (address, name, _) in md.named_functions() {
                    self.candidates
                        .push((address, NameSource::ObjcMetadata, name, None));
                }
                let mut classes: InputMap<u64, Box<str>> = md
                    .objc
                    .classrefs
                    .iter()
                    .chain(&md.objc.superrefs)
                    .filter_map(|row| Some((row.slot, row.target.name()?.into())))
                    .collect();
                // The Objective-C message twins (`objc_messages`) also ask
                // these two maps about code addresses, which no selector or
                // class reference slot shares: the method an IMP implements
                // (`-[Class selector]`, by the class map) and the selector a
                // `objc_msgSend$selector` stub carries (by the selector map).
                // Earlier profiles ask only about loaded slots.
                for (address, name) in objc_method_names(&md.objc) {
                    classes.entry(address).or_insert(name.into_boxed_str());
                }
                let mut selectors: InputMap<u64, Box<str>> = md
                    .objc
                    .selrefs
                    .iter()
                    .map(|(slot, selector)| (*slot, selector.clone().into_boxed_str()))
                    .collect();
                for stub in &md.objc.stubs {
                    if let Some(selector) = &stub.selector {
                        selectors
                            .entry(stub.address)
                            .or_insert(selector.clone().into_boxed_str());
                    }
                }
                (selectors, classes)
            }
            Ok(None) => Default::default(),
            Err(error) => {
                self.warn(format!("Objective-C metadata was not read: {error}"));
                Default::default()
            }
        }
    }
}

/// The IMP of every method of the image's classes and categories, with the
/// method's runtime name (`-[Class selector]`, `+[Class(Category) selector]`).
fn objc_method_names(objc: &crate::objc::ObjcMetadata) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    let mut push = |class: &str, category: Option<&str>, group: &crate::objc::MethodGroup| {
        for (class_method, list) in [(false, &group.instance), (true, &group.class)] {
            for method in list {
                if let Some(imp) = method.imp {
                    out.push((
                        imp,
                        crate::objc::method_name(class, category, class_method, &method.selector),
                    ));
                }
            }
        }
    };
    for class in &objc.classes {
        if let Some(name) = class.name.as_deref() {
            push(name, None, &class.methods);
        }
    }
    for category in &objc.categories {
        if let Some(name) = category.class.name() {
            push(name, category.name.as_deref(), &category.methods);
        }
    }
    out
}

impl Builder {
    fn warn(&mut self, message: String) {
        self.partial = true;
        if self.warnings.len() < 16 {
            self.warnings.push(message);
        }
    }

    fn warn_partial_imports(&mut self, imports: &crate::pe_metadata::PeImportIndex) {
        if let Some(reason) = imports.incomplete() {
            self.warn(format!(
                "{}{reason}",
                crate::pe_metadata::PARTIAL_IMPORTS_WARNING_PREFIX
            ));
        }
    }

    fn go(&mut self, image: &Image) {
        let Some(go) = image.go_call_index() else {
            return;
        };
        for function in &go.table.entries {
            if let Some(name) = function.name.as_ref().filter(|name| !name.is_empty()) {
                self.candidates
                    .push((function.address, NameSource::GoRuntime, name.clone(), None));
            }
        }
    }

    fn pe(&mut self, image: &Image) {
        match image.pe_discovery_exports(MAX_EXPORTS) {
            Ok((base, page)) => {
                self.image_base = Some(base);
                if page.next_offset.is_some() {
                    self.warn(format!("only the first {MAX_EXPORTS} PE exports were read"));
                }
                if let Some(reason) = &page.diagnostic {
                    self.warn(format!("PE exports were read in part: {reason}"));
                }
                for export in page.records {
                    let Some(address) = base.checked_add(u64::from(export.target_rva)) else {
                        continue;
                    };
                    match export.name.filter(|name| !name.text.is_empty()) {
                        Some(name) => {
                            if !image.is_executable_address(address)
                                && self.export_data.len() < MAX_DATA_SYMBOLS
                            {
                                self.export_data.push((address, name.text.clone()));
                            }
                            self.candidates
                                .push((address, NameSource::Export, name.text, None));
                        }
                        None => self.ordinal_exports.push((address, export.ordinal)),
                    }
                }
            }
            Err(error) => self.warn(format!("PE exports were not read: {error:#}")),
        }
        let imports = match image.pe_import_index() {
            Ok(Some(imports)) => imports,
            Ok(None) => return,
            Err(error) => {
                self.warn(format!("PE imports were not read: {error}"));
                return;
            }
        };
        self.warn_partial_imports(imports);
        for (slot, target) in imports.iter() {
            let name = match (&target.name, target.ordinal) {
                (Some(name), _) if !name.text.is_empty() => name.text.clone(),
                (_, Some(ordinal)) => {
                    let library = target
                        .library
                        .text
                        .rsplit_once('.')
                        .map_or(target.library.text.as_str(), |(stem, _)| stem);
                    format!("{library}_ordinal_{ordinal}")
                }
                _ => continue,
            };
            if target.table == crate::pe_metadata::PeImportTable::DelayLoad {
                self.delay_slots.insert(slot, target.descriptor_file_offset);
            }
            self.slots
                .push((slot, name.clone(), Some(target.library.text.clone())));
        }
    }

    /// Run-time routines `crate::libid` identifies from their code, below
    /// every table-read name. The rules resolve calls through the slots and
    /// stubs read so far.
    fn library_routines(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let slots: HashMap<u64, String> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.clone()))
            .collect();
        let mut functions: HashMap<u64, String> = HashMap::new();
        let mut named_elsewise = std::collections::HashSet::new();
        let mut thunks = std::collections::HashSet::new();
        for (address, source, name, _) in &self.candidates {
            if !source.inferred() {
                functions.entry(*address).or_insert_with(|| name.clone());
                if *source == NameSource::JumpThunk {
                    thunks.insert(*address);
                } else {
                    named_elsewise.insert(*address);
                }
            }
        }
        thunks.retain(|address| !named_elsewise.contains(address));
        let tables = crate::libid::Tables {
            slots: &slots,
            functions: &functions,
            thunks: &thunks,
        };
        for found in crate::libid::identify(image, image.function_extents(), &tables) {
            self.identified.push((found.address, found.rule));
            self.candidates
                .push((found.address, NameSource::Identified, found.name, None));
        }
    }

    /// MSVC delay-load thunks. The linker emits, for each delay-loaded
    /// import, `lea rax, [__imp_X]; jmp __tailMerge_<dll>` (48 8D 05 rel32,
    /// E9 rel32), and per module a tail-merge routine that saves the
    /// argument registers, calls the delay-load helper with the module's
    /// descriptor in rcx and the row in rdx, restores them and jumps to
    /// what the helper returns: the import, which it also stores in the
    /// row (`delayimp.h`, `__delayLoadHelper2`). A call to the thunk is a
    /// call to the import. The thunk is named by the row's import, as an
    /// import stub is, once the routine it jumps to is decoded as that
    /// module's tail merge.
    fn pe_delay_thunks(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" || self.delay_slots.is_empty() {
            return;
        }
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .filter(|(slot, _, _)| self.delay_slots.contains_key(slot))
            .map(|(slot, name, library)| (*slot, (name.clone(), library.clone())))
            .collect();
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        // (thunk, row, tail merge)
        let mut thunks: Vec<(u64, u64, u64)> = Vec::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(11) {
                    if bytes[at..at + 3] != [0x48, 0x8d, 0x05] || bytes[at + 7] != 0xe9 {
                        continue;
                    }
                    let lea = i32::from_le_bytes([
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                        bytes[at + 6],
                    ]);
                    let jump = i32::from_le_bytes([
                        bytes[at + 8],
                        bytes[at + 9],
                        bytes[at + 10],
                        bytes[at + 11],
                    ]);
                    let here = address + at as u64;
                    let row = here.wrapping_add(7).wrapping_add_signed(i64::from(lea));
                    let merge = here.wrapping_add(12).wrapping_add_signed(i64::from(jump));
                    if named.contains_key(&row) {
                        thunks.push((here, row, merge));
                    }
                }
            });
            if !complete {
                self.warn(format!(
                    "delay-load thunks were looked for in the first {MAX_THUNK_SCAN_BYTES} \
                     executable bytes only"
                ));
                break;
            }
        }
        let mut merges: HashMap<u64, Option<u64>> = HashMap::new();
        for (thunk, row, merge) in thunks {
            let descriptor = merges
                .entry(merge)
                .or_insert_with(|| tail_merge_descriptor(image, merge));
            if *descriptor != self.delay_slots.get(&row).copied() {
                continue;
            }
            if let Some((name, library)) = named.get(&row) {
                self.delay_thunks.push((thunk, (merge, row)));
                self.candidates.push((
                    thunk,
                    NameSource::ImportStub,
                    name.clone(),
                    library.clone(),
                ));
            }
        }
        self.delay_merges = merges
            .into_iter()
            .filter_map(|(merge, descriptor)| descriptor.map(|_| merge))
            .collect();
        self.delay_merges.sort_unstable();
    }

    /// PE32 i386 import thunks: `jmp dword ptr [slot]` (FF 25 and the
    /// slot's absolute address) through a slot of the image's 4-byte import
    /// address table, ordinary or delay-load. They are kept apart from the
    /// names every profile reads: only semantic row 84 asks for them
    /// (`CalleeSource::pe32_import_thunk`), so the tables of earlier rows,
    /// and their warnings, stay as they were.
    /// Routines of the Microsoft x64 C runtime that a PE x86-64 image holds
    /// without a name, recognised from code alone:
    ///
    /// - the stack probe (`__chkstk`), wherever its whole body stands in an
    ///   executable segment (`crate::libid::is_msvc_x64_stack_probe`);
    /// - the stack-cookie language handlers the exception directory
    ///   declares (`UNWIND_INFO` with a handler), each identified by its
    ///   code as a handler that hands the establisher frame, the
    ///   dispatcher context and its cookie record to one routine
    ///   (`__GSHandlerCheckCommon`) that ends in a jump to the comparison
    ///   of RCX with a writable global whose mismatch ends the process
    ///   (`__security_check_cookie`); see `image::pe_eh::handler_kind`.
    ///
    /// An address two rules name differently is left out, and so is a
    /// stack-cookie routine a table already names as a function: the
    /// table's name stands. The probe is kept under a table's name too
    /// (ntdll.dll exports its own `__chkstk`): what it is follows from its
    /// body, whatever it is called. They are kept apart from the names
    /// every profile reads: only the use-types layer asks for them.
    fn msvc_x64_helpers(&mut self, image: &Image) {
        if image.info.architecture != "x86_64" {
            return;
        }
        let mut found: BTreeMap<u64, Option<calls::MsvcX64Helper>> = BTreeMap::new();
        let mut add = |address: u64, helper: calls::MsvcX64Helper| {
            found
                .entry(address)
                .and_modify(|known| {
                    if *known != Some(helper) {
                        *known = None;
                    }
                })
                .or_insert(Some(helper));
        };
        for address in crate::libid::msvc_x64_stack_probes(image) {
            add(address, calls::MsvcX64Helper::StackProbe);
        }
        for (address, routine) in image.pe_x64_gs_routines() {
            let helper = match routine {
                crate::image::GsRoutine::Handler(name) => {
                    match calls::MsvcX64Helper::handler_named(name) {
                        Some(helper) => helper,
                        None => continue,
                    }
                }
                crate::image::GsRoutine::Common => calls::MsvcX64Helper::GsHandlerCheckCommon,
                crate::image::GsRoutine::Check => calls::MsvcX64Helper::CookieCheck,
            };
            add(address, helper);
        }
        // A function a table of the image names keeps that name; the
        // probe's contract holds under any name.
        let named: std::collections::HashSet<u64> = self
            .candidates
            .iter()
            .filter(|(_, source, _, _)| !source.inferred())
            .map(|(address, _, _, _)| *address)
            .collect();
        self.msvc_x64_helpers = found
            .into_iter()
            .filter_map(|(address, helper)| Some((address, helper?)))
            .filter(|(address, helper)| {
                *helper == calls::MsvcX64Helper::StackProbe || !named.contains(address)
            })
            .collect();
    }

    fn pe32_thunks(&mut self, image: &Image) {
        if image.info.architecture != "i386" {
            return;
        }
        let Ok(Some(imports)) = image.read_pe32_import_index() else {
            return;
        };
        self.warn_partial_imports(&imports);
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        let mut thunks: HashMap<u64, u64> = HashMap::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
                        continue;
                    }
                    let slot = u64::from(u32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]));
                    if imports.contains_key(&slot) {
                        thunks.insert(address + at as u64, slot);
                    }
                }
            });
            if !complete {
                break;
            }
        }
        let mut thunks: Vec<(u64, u64)> = thunks.into_iter().collect();
        thunks.sort_unstable();
        for (thunk, slot) in thunks {
            let Some(target) = imports.get(&slot) else {
                continue;
            };
            self.pe32_thunks.push((
                thunk,
                calls::Pe32ImportThunk {
                    slot,
                    library: target.library.text.clone(),
                    name: target
                        .name
                        .as_ref()
                        .map(|name| name.text.clone())
                        .filter(|name| !name.is_empty()),
                    ordinal: target.ordinal,
                },
            ));
        }
    }

    /// The import stubs of an ARM32, i386, RV32 or PowerPC ELF image
    /// (`crate::arm32_plt`, `crate::i386_plt`, `riscv::plt_entry_slot`,
    /// `Image::power_stubs`), found in its executable segments: only the
    /// relocation of the slot a stub jumps through names it, not the section
    /// it lies in. Kept apart from the names every profile reads, as the PE32
    /// thunks are.
    fn loader_stubs(&mut self, image: &Image) {
        const MAX_BYTES: usize = crate::image::loader_slots::MAX_STUB_CODE as usize;
        if let Some(reason) = image.import_stubs_unread() {
            self.warn(format!(
                "{}{reason}",
                crate::image::loader_slots::PARTIAL_IMPORTS_WARNING_PREFIX
            ));
        }
        let slots = image.loader_slots();
        if slots.is_empty() {
            return;
        }
        if crate::power::Variant::for_architecture(&image.info.architecture).is_some() {
            self.name_loader_stubs(slots, image.power_stubs());
            return;
        }
        let i386 = image.info.architecture == "i386";
        let riscv = crate::riscv::Xlen::for_architecture(&image.info.architecture);
        let alignment = if i386 { crate::i386_plt::ALIGNMENT } else { 4 };
        let slot_of = |address: u64, bytes: &[u8]| {
            if i386 {
                crate::i386_plt::stub_slot(bytes, image.loader_got())
            } else if let Some(xlen) = riscv {
                crate::riscv::plt_entry_slot(xlen, address, bytes)
            } else {
                crate::arm32_plt::stub_slot(address, bytes)
            }
        };
        let mut scanned = 0_usize;
        let mut stubs: BTreeMap<u64, u64> = BTreeMap::new();
        for segment in image.info.segments.iter().filter(|part| part.executable) {
            let length = segment.file_size.min(segment.memory_size);
            let start = segment.address;
            let mut visit = |address: u64, bytes: &[u8]| {
                let first = (address.wrapping_neg() % alignment) as usize;
                for at in (first..bytes.len()).step_by(alignment as usize) {
                    let here = address + at as u64;
                    if let Some(slot) = slot_of(here, &bytes[at..])
                        && slots.contains_key(&slot)
                    {
                        stubs.insert(here, slot);
                    }
                }
            };
            // The warning above tells of a larger image.
            if !scan_windows_within(MAX_BYTES, image, start, length, &mut scanned, &mut visit) {
                break;
            }
        }
        self.name_loader_stubs(slots, &stubs);
    }

    /// Name each of `stubs`, a stub with its slot, by the symbol of its slot.
    fn name_loader_stubs(&mut self, slots: &BTreeMap<u64, String>, stubs: &BTreeMap<u64, u64>) {
        self.pe32_thunks.extend(stubs.iter().map(|(&stub, &slot)| {
            let import = calls::Pe32ImportThunk {
                slot,
                library: String::new(),
                name: Some(display_name(&slots[&slot], "elf")),
                ordinal: None,
            };
            (stub, import)
        }));
    }

    /// PE import thunks: `jmp [rip+disp32]` (FF 25), optionally with REX.W
    /// (48), through a named slot; then `jmp rel32` (E9) straight to such a
    /// thunk, as the function override thunks of `.fothk` are.
    fn pe_thunks(&mut self, image: &Image) {
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .map(|(slot, name, library)| (*slot, (name.clone(), library.clone())))
            .collect();
        if image.info.architecture != "x86_64" || named.is_empty() {
            return;
        }
        let ranges: Vec<(u64, u64)> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        let mut scanned = 0_usize;
        let mut stubs: HashMap<u64, u64> = HashMap::new();
        for &(start, length) in &ranges {
            let complete = scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || bytes[at + 1] != 0x25 {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]);
                    let here = address + at as u64;
                    let slot = here
                        .wrapping_add(6)
                        .wrapping_add_signed(i64::from(displacement));
                    if named.contains_key(&slot) {
                        stubs.insert(here, slot);
                        if at > 0 && bytes[at - 1] == 0x48 {
                            stubs.insert(here - 1, slot);
                        }
                    }
                }
            });
            if !complete {
                self.warn(format!(
                    "import thunks were looked for in the first {MAX_THUNK_SCAN_BYTES} \
                     executable bytes only"
                ));
                break;
            }
        }
        // `jmp rel32` (E9) to a named start: an import thunk, an export,
        // or another such jump. Chains are followed to a fixed point, so a
        // jump to a jump to an import thunk (MSVC's sized `operator delete`
        // forwarding to the unsized one, which forwards to `free`) takes
        // the import's name too.
        let exports: HashMap<u64, String> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.1 == NameSource::Export)
            .map(|candidate| (candidate.0, candidate.2.clone()))
            .collect();
        if stubs.is_empty() && exports.is_empty() {
            return;
        }
        // (destination, jump), sorted: every E9 byte of the code is one,
        // so they are kept flat.
        let mut edges: Vec<(u64, u64)> = Vec::new();
        let mut scanned = 0_usize;
        for &(start, length) in &ranges {
            if !scan_windows(image, start, length, &mut scanned, |address, bytes| {
                for at in 0..bytes.len().saturating_sub(4) {
                    if bytes[at] != 0xe9 {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 1],
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                    ]);
                    let here = address + at as u64;
                    let destination = here
                        .wrapping_add(5)
                        .wrapping_add_signed(i64::from(displacement));
                    if destination != here {
                        edges.push((destination, here));
                    }
                }
            }) {
                break;
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let jumps_to = |destination: u64| {
            let first = edges.partition_point(|&(to, _)| to < destination);
            edges[first..]
                .iter()
                .take_while(move |&&(to, _)| to == destination)
                .map(|&(_, jump)| jump)
        };
        // What each jump reaches: an import slot, or an export's name.
        #[derive(Clone)]
        enum Reached {
            Slot(u64),
            Export(String),
        }
        let mut reached: HashMap<u64, Reached> = HashMap::new();
        let mut frontier: Vec<(u64, Reached)> = stubs
            .iter()
            .map(|(&entry, &slot)| (entry, Reached::Slot(slot)))
            .chain(
                exports
                    .iter()
                    .map(|(&entry, name)| (entry, Reached::Export(name.clone()))),
            )
            .collect();
        const MAX_CHAIN: usize = 4;
        for _ in 0..MAX_CHAIN {
            let mut next = Vec::new();
            for (destination, target) in frontier {
                for jump in jumps_to(destination) {
                    if stubs.contains_key(&jump)
                        || exports.contains_key(&jump)
                        || reached.contains_key(&jump)
                    {
                        continue;
                    }
                    reached.insert(jump, target.clone());
                    next.push((jump, target.clone()));
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        for (entry, slot) in stubs {
            if let Some((name, library)) = named.get(&slot) {
                self.candidates.push((
                    entry,
                    NameSource::ImportStub,
                    name.clone(),
                    library.clone(),
                ));
            }
        }
        for (entry, target) in reached {
            match target {
                Reached::Slot(slot) => {
                    if let Some((name, library)) = named.get(&slot) {
                        self.candidates.push((
                            entry,
                            NameSource::JumpThunk,
                            name.clone(),
                            library.clone(),
                        ));
                    }
                }
                Reached::Export(name) => {
                    self.candidates
                        .push((entry, NameSource::JumpThunk, name, None));
                }
            }
        }
    }

    /// Control Flow Guard: the load configuration directory names the slots
    /// `__guard_check_icall_fptr` and `__guard_dispatch_icall_fptr`. A call
    /// through either goes to the guard routine the loader installs; the
    /// file's slot holds the address of the image's own fallback routine,
    /// which a lifter that reads the read-only slot calls directly.
    fn pe_guard(&mut self, root: &Path, snapshot: &Path) {
        let Ok(crate::nav_format::Opened::Image(mut source, _)) =
            crate::nav_format::open_analysis(root, snapshot)
        else {
            return;
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return;
        };
        // Exports without a name are named by ordinal, as an import by
        // ordinal is: `<image>_ordinal_<n>`, with the image named by its
        // export directory.
        if !self.ordinal_exports.is_empty()
            && let Ok(Some(image)) = export_image_name(&mut source, &layout)
        {
            let stem = image
                .rsplit_once('.')
                .map_or(image.as_str(), |(stem, _)| stem);
            for (address, ordinal) in std::mem::take(&mut self.ordinal_exports) {
                self.candidates.push((
                    address,
                    NameSource::Export,
                    format!("{stem}_ordinal_{ordinal}"),
                    None,
                ));
            }
        }
        match guard_slots(&mut source, &layout) {
            Ok(slots) => {
                for (slot, target, name) in slots {
                    self.slots.push((slot, name.to_owned(), None));
                    if let Some(target) = target {
                        self.candidates.push((
                            target,
                            NameSource::LoadConfig,
                            name.to_owned(),
                            None,
                        ));
                    }
                }
            }
            Err(error) => self.warn(format!("PE load configuration was not read: {error:#}")),
        }
    }

    /// Control Flow Guard in a PE32+ x86-64 image without a load
    /// configuration (bootmgfw.efi links `/guard:cf` code with no
    /// `_load_config_used`): code calls the dispatch slot, or a `jmp [slot]`
    /// thunk to it, and the slot, in a read-only section, holds the address
    /// of `_guard_dispatch_icall_nop`, which is `jmp rax`. A call through
    /// such a slot goes to the address in rax with the arguments in place,
    /// whatever the routine is named, so this is read from the bytes alone:
    /// a slot whose file value addresses `FF E0`, the thunks through it and
    /// that routine. Recorded for semantic row 81 and later only.
    fn pe_guard_without_load_config(&mut self, image: &Image, stored: Option<(&Path, &Path)>) {
        const MAX_SLOTS: usize = 1 << 16;
        if image.info.architecture != "x86_64"
            || self
                .slots
                .iter()
                .any(|(_, name, _)| name == "_guard_dispatch_icall")
        {
            return;
        }
        // The stored file's bytes when there is one: a sweep worker's image
        // reads through pages it may not have captured yet, and the answer
        // must not depend on that.
        let mut source =
            stored.and_then(|(root, snapshot)| {
                match crate::nav_format::open_analysis(root, snapshot) {
                    Ok(crate::nav_format::Opened::Image(source, _)) => Some(source),
                    _ => None,
                }
            });
        let segments = &image.info.segments;
        let mut read = |address: u64, length: usize| -> Option<Vec<u8>> {
            match source.as_mut() {
                Some(source) => {
                    let segment = segments.iter().find(|segment| {
                        address >= segment.address
                            && address.checked_add(length as u64).is_some_and(|end| {
                                end <= segment.address + segment.file_size.min(segment.memory_size)
                            })
                    })?;
                    source
                        .read(segment.file_offset + (address - segment.address), length)
                        .ok()
                }
                None => image
                    .read_mapped_bytes(address, length)
                    .ok()
                    .map(|read| read.bytes),
            }
        };
        let ranges: Vec<(u64, u64)> = segments
            .iter()
            .filter(|segment| segment.executable)
            .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
            .collect();
        // (instruction, slot, is a jump) of every `FF 15` / `FF 25` with a
        // RIP-relative operand.
        let mut sites: Vec<(u64, u64, bool)> = Vec::new();
        let mut scanned = 0_usize;
        for &(start, length) in &ranges {
            let mut offset = 0_u64;
            while offset < length && scanned < MAX_THUNK_SCAN_BYTES {
                let want = (length - offset).min(SCAN_WINDOW as u64) as usize;
                let address = start + offset;
                let Some(bytes) = read(address, want) else {
                    break;
                };
                scanned += bytes.len();
                for at in 0..bytes.len().saturating_sub(5) {
                    if bytes[at] != 0xff || !matches!(bytes[at + 1], 0x15 | 0x25) {
                        continue;
                    }
                    let displacement = i32::from_le_bytes([
                        bytes[at + 2],
                        bytes[at + 3],
                        bytes[at + 4],
                        bytes[at + 5],
                    ]);
                    let here = address + at as u64;
                    let slot = here
                        .wrapping_add(6)
                        .wrapping_add_signed(i64::from(displacement));
                    if sites.len() < MAX_SLOTS * 4 {
                        sites.push((here, slot, bytes[at + 1] == 0x25));
                    }
                }
                if bytes.len() < want || offset + want as u64 >= length {
                    break;
                }
                offset += (want - WINDOW_OVERLAP) as u64;
            }
        }
        sites.sort_unstable();
        sites.dedup();
        let read_only = |address: u64| {
            segments.iter().any(|segment| {
                !segment.writable
                    && address >= segment.address
                    && address.checked_add(8).is_some_and(|end| {
                        end <= segment.address + segment.file_size.min(segment.memory_size)
                    })
            })
        };
        let executable = |address: u64| {
            segments.iter().any(|segment| {
                segment.executable
                    && address >= segment.address
                    && address - segment.address < segment.file_size.min(segment.memory_size)
            })
        };
        let mut checked: BTreeMap<u64, Option<u64>> = BTreeMap::new();
        for &(_, slot, _) in &sites {
            if checked.len() >= MAX_SLOTS {
                break;
            }
            if checked.contains_key(&slot) {
                continue;
            }
            let target = (|| {
                if !read_only(slot) {
                    return None;
                }
                let bytes = read(slot, 8)?;
                let target = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
                (executable(target) && read(target, 2)?.as_slice() == [0xff, 0xe0])
                    .then_some(target)
            })();
            checked.insert(slot, target);
        }
        for (slot, target) in checked {
            let Some(target) = target else { continue };
            self.guard_dispatch_slots.insert(slot);
            self.guard_dispatch_starts.insert(target);
        }
        for (here, slot, jump) in sites {
            if jump && self.guard_dispatch_slots.contains(&slot) {
                self.guard_dispatch_starts.insert(here);
                if read(here.wrapping_sub(1), 1).as_deref() == Some(&[0x48]) {
                    self.guard_dispatch_starts.insert(here - 1);
                }
            }
        }
    }

    /// Keep the two observed sides of a PLT binding separate from its
    /// inferred declaration. Reject aliases before the display-name pass
    /// discards all but one name per address.
    fn elf_declarations(&mut self, image: &Image, rows: &[crate::symbols::SymbolRow]) {
        use crate::symbols::SymbolRole;
        let mut exports = BTreeMap::new();
        for row in rows {
            if row.role == SymbolRole::Export
                && row.kind == "function"
                && row.binding == "global"
                && row
                    .section
                    .as_deref()
                    .is_some_and(|s| !s.is_empty() && !s.starts_with("SHN_"))
                && protos::lookup_exact(Family::Posix, &row.name).is_some()
                && let Some(address) = row
                    .address
                    .filter(|&a| a != 0 && image.is_executable_address(a))
            {
                if exports.insert(address, row).is_some()
                    || exports.len() > Family::Posix.table().len()
                {
                    return;
                }
            }
        }
        if exports.len() < 2 {
            return;
        }
        for row in rows {
            if let Some(address) = row.address
                && let Some(export) = exports.get(&address)
                && !(row.name == export.name
                    && row.kind == export.kind
                    && row.binding == export.binding
                    && row.section == export.section)
            {
                exports.remove(&address);
            }
        }
        let Some(range) = image.checked_plt_slots() else {
            return;
        };
        let by_row: BTreeMap<_, _> = exports
            .iter()
            .map(|(&address, row)| (row.entry_file_offset, (address, *row)))
            .collect();
        for (&slot, bound) in image.import_slots().range(range) {
            if let Some(offset) = bound.symbol_file_offset
                && let Some(&(address, row)) = by_row.get(&offset)
                && let Some((name, offset)) = &bound.name
                && name == &row.name
                && Some(*offset) == row.name_file_offset
            {
                if self.plt_slots.len() == Family::Posix.table().len() {
                    self.plt_slots.clear();
                    return;
                }
                self.plt_slots.push((slot, address));
            }
        }
        if !self.plt_slots.is_empty() {
            self.plt_declarations.extend(exports.into_keys());
        }
    }

    /// Check raw rows before choosing one name per address. A definition
    /// may appear once in each of .symtab and .dynsym. Any other alias,
    /// IFUNC, label inside the function or overlapping extent vetoes it.
    /// The rendering pass separately requires that the graph's instructions
    /// fit the declared extent (`BoundaryConfidence::Verified`).
    fn elf_i386_entries(&mut self, image: &Image, rows: &[crate::symbols::SymbolRow]) {
        // Match the row limit of Image::elf_function_symbols, which supplies
        // the graph's declared extents. Only the staging indices are sorted.
        if rows.len() > 250_000 {
            return;
        }
        let Some(text) = image.elf_i386_stack_text() else {
            return;
        };
        // A loader-written slot may begin up to three bytes before the
        // code it overwrites. Unread slots leave the same uncertainty.
        if rows.iter().any(|row| {
            row.section.as_deref() == Some("SHN_XINDEX")
                || row.name.starts_with("runtime.")
                || row.name.starts_with("go:buildid")
                || row.slots_truncated
                || row.slots.iter().any(|slot| {
                    slot.address < text.end && slot.address.saturating_add(4) > text.start
                })
        }) {
            return;
        }
        let Ok(unwind) = image.unwind_function_starts() else {
            return;
        };
        let mut ordered: Vec<_> = rows
            .iter()
            .filter(|row| {
                !matches!(row.kind, "section" | "file")
                    && row.address.is_some_and(|address| address < text.end)
            })
            .collect();
        ordered.sort_unstable_by_key(|row| row.address);
        let mut prior_end = 0;
        let mut index = 0;
        for group in ordered.chunk_by(|a, b| a.address == b.address) {
            index += group.len();
            let row = group[0];
            let start = row.address.expect("only defined addresses were retained");
            let end = group
                .iter()
                .map(|item| start.saturating_add(item.size.unwrap_or(0).max(1)))
                .max()
                .unwrap_or(start);
            let overlap = start < prior_end
                || unwind
                    .get(unwind.partition_point(|&address| address <= start))
                    .is_some_and(|&next| next < end)
                || ordered
                    .get(index)
                    .is_some_and(|next| next.address < Some(end));
            prior_end = prior_end.max(end);
            if overlap
                || start == 0
                || start < text.start
                || end > text.end
                || image
                    .info
                    .entry
                    .is_some_and(|entry| (start..end).contains(&entry))
                || row.kind != "function"
                || !matches!(row.binding, "local" | "global")
                || row.section.as_deref() != Some(".text")
                || row.size.unwrap_or(0) == 0
                || row.demangled.is_some()
                || !super::literals::identifier(&row.name)
                || !row.name.as_bytes()[0].is_ascii_alphabetic()
                || row.name == "start"
            {
                continue;
            }
            if group.len() == 1
                || (group.len() == 2 && {
                    let other = group[1];
                    row.table != other.table
                        && row.name == other.name
                        && row.section == other.section
                        && row.size == other.size
                        && row.kind == other.kind
                        && row.binding == other.binding
                })
            {
                self.elf_i386_entries.push(start as u32);
            }
        }
    }

    fn symbols(&mut self, image: &Image, tables: CalleeTables<'_>) {
        let macho = self.format == "macho";
        // The indirect table names a stub/slot but does not carry its dylib
        // ordinal. Join it to an undefined symbol's observed ordinal only
        // when that raw name has one unambiguous library in the symtab.
        let mut import_libraries: HashMap<String, Option<String>> = HashMap::new();
        let collected = match tables {
            CalleeTables::Stored(root, snapshot) => {
                crate::symbols::collect(root, snapshot, MAX_SYMBOL_ROWS, MAX_SYMBOL_TEXT)
            }
            CalleeTables::Compact(bytes) => crate::symbols::collect_from_source(
                &mut Source::from_owned(Arc::clone(bytes)),
                ViewOrigin::Binary,
                MAX_SYMBOL_ROWS,
                MAX_SYMBOL_TEXT,
            ),
        };
        if self.format == "elf" && image.info.architecture == "i386" {
            self.elf_i386_symbols_unavailable = symbol_source_lost(&collected);
        }
        match collected {
            Ok(Some(collected)) => {
                if collected.partial || collected.total > collected.rows.len() {
                    self.warn("symbol tables were read partially".to_owned());
                }
                let linked = collected.address_kind == "virtual_address";
                if linked
                    && !self.partial
                    && self.format == "elf"
                    && image.info.architecture == "x86_64"
                {
                    self.elf_declarations(image, &collected.rows);
                }
                if linked
                    && !self.partial
                    && self.format == "elf"
                    && image.info.architecture == "i386"
                    && collected.warnings.is_empty()
                {
                    self.elf_i386_entries(image, &collected.rows);
                }
                for row in collected.rows {
                    use crate::symbols::SymbolRole;
                    if row.name.is_empty()
                        || row.role == SymbolRole::Debug
                        || matches!(row.kind, "section" | "file")
                    {
                        continue;
                    }
                    if row.role == SymbolRole::Import {
                        if macho {
                            record_import_library(
                                &mut import_libraries,
                                &row.name,
                                row.library.as_deref(),
                            );
                        }
                        for slot in &row.slots {
                            self.slots
                                .push((slot.address, row.name.clone(), row.library.clone()));
                            if !macho && row.kind == "object" {
                                self.data_slots.push((slot.address, row.name.clone()));
                            }
                        }
                        continue;
                    }
                    let (Some(mut address), true) = (row.address, linked) else {
                        continue;
                    };
                    // ELFv1: a function symbol names its descriptor; the
                    // name belongs to the code the descriptor gives.
                    if matches!(row.kind, "function" | "gnu_ifunc")
                        && let Some(code) = image.power_descriptor_code(address)
                    {
                        address = code;
                    }
                    let function = if macho {
                        row.kind == "section_defined" && image.is_executable_address(address)
                    } else {
                        matches!(row.kind, "function" | "gnu_ifunc")
                    };
                    let data = data_symbol(macho, row.kind, image.is_executable_address(address));
                    if data && address != 0 && self.data.len() < MAX_DATA_SYMBOLS {
                        self.data.push((address, row.name.clone()));
                        if let Some(size) = row.size.filter(|&size| size > 0) {
                            self.data_sizes.push((address, size));
                        }
                    }
                    if !function || address == 0 {
                        if matches!(row.kind, "none" | "absolute" | "other") && address != 0 {
                            self.untyped.push((address, row.name));
                        }
                        continue;
                    }
                    let source = if row.binding == "local" {
                        NameSource::LocalSymbol
                    } else {
                        NameSource::Symbol
                    };
                    let address = if image.is_arm32_elf() {
                        address & !1
                    } else {
                        address
                    };
                    self.candidates.push((address, source, row.name, None));
                }
            }
            Ok(None) => {}
            Err(error) => self.warn(format!("symbol tables were not read: {error:#}")),
        }
        if macho {
            match macho_indirect_bindings(tables) {
                Ok(Some((bindings, partial))) => {
                    if partial {
                        self.warn("Mach-O indirect symbols were read partially".to_owned());
                    }
                    let mut stubs = Vec::new();
                    for binding in bindings {
                        if binding.stub {
                            stubs.push((binding.address, binding.name));
                        } else {
                            // Keep the archived slot entry unchanged. The
                            // ordinal join is used only by the new ARC stub
                            // contract below, not by generic prototypes.
                            self.slots.push((binding.address, binding.name, None));
                        }
                    }
                    self.macho_stubs(image, stubs, &import_libraries);
                }
                Ok(None) => {}
                Err(error) => {
                    self.warn(format!("Mach-O indirect symbols were not read: {error:#}"))
                }
            }
            // Pointer slots dyld binds to an import outside the indirect
            // symbol table: chained and opcode binds. The first word of a
            // thread-local variable descriptor, bound to `__tlv_bootstrap`,
            // is one; a call through it is the variable's accessor.
            if let Some(fixups) = image.macho_fixups() {
                let bindings = crate::macho_fixups::bound_slots(&fixups, MAX_BINDINGS);
                self.darwin_stack_checks
                    .extend(darwin_stack_check_slots(image, &fixups, &bindings));
                for (slot, name, library) in bindings {
                    self.slots
                        .push((slot, name.to_owned(), library.map(str::to_owned)));
                }
            }
        } else {
            self.elf_stubs(image, tables);
            self.elf_main(image);
        }
    }

    /// `main` of an ELF executable without a symbol for it: the first
    /// argument the entry point hands to `__libc_start_main` (see
    /// `function_index::libc_start_main_argument`). Inferred, and named as
    /// such: it labels the function only.
    fn elf_main(&mut self, image: &Image) {
        use crate::function_index::{LIBC_START_MAIN, MAX_START_BYTES, libc_start_main_argument};
        if self
            .candidates
            .iter()
            .any(|candidate| candidate.2 == "main")
        {
            return;
        }
        let (Some(isa), Some(entry)) = (
            crate::analysis::InstructionSet::for_image(image),
            image.info.entry,
        ) else {
            return;
        };
        let Ok(bytes) = image.read_code(entry, MAX_START_BYTES) else {
            return;
        };
        let slots: HashMap<u64, &str> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.as_str()))
            .collect();
        let stubs: HashMap<u64, &str> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.1 == NameSource::ImportStub)
            .map(|candidate| (candidate.0, candidate.2.as_str()))
            .collect();
        let is_start = |target: Option<u64>, slot: Option<u64>| {
            let named = |name: Option<&&str>| name.is_some_and(|name| *name == LIBC_START_MAIN);
            named(slot.and_then(|slot| slots.get(&slot)))
                || named(target.and_then(|target| stubs.get(&target)))
        };
        if let Some(main) = libc_start_main_argument(isa, entry, &bytes, is_start)
            && image.is_executable_address(main)
        {
            self.candidates
                .push((main, NameSource::EntryArgument, "main".to_owned(), None));
        }
    }

    /// Mach-O stubs the indirect symbol table binds. The table binds the
    /// n-th entry of a stub section to the address `n` times the section's
    /// declared stub size from its start; a section whose declared size is
    /// not the size of its stubs (Go's linker declares 6 for 12-byte arm64
    /// stubs) binds names to the wrong stubs. An arm64 stub that decodes as
    /// `adrp x16; ldr x17, [x16, #off]; br x17` through a pointer slot the
    /// table binds is named by that slot instead: the decoded jump is the
    /// stronger evidence. An authenticated stub keeps its historical table
    /// name, and takes the slot's library only when the two names agree. Any
    /// other stub keeps the table's name; the library behind one of the forms
    /// that [`macho_stub_slot`] reads goes into a table of its own
    /// ([`CalleeNames::plain_stub_libraries`]).
    fn macho_stubs(
        &mut self,
        image: &Image,
        stubs: Vec<(u64, String)>,
        import_libraries: &HashMap<String, Option<String>>,
    ) {
        let named: HashMap<u64, (String, Option<String>)> = self
            .slots
            .iter()
            .map(|(slot, name, row_library)| {
                let library = match import_libraries.get(name) {
                    Some(library) => library.as_deref(),
                    None => row_library.as_deref(),
                };
                let contract_library = objc_arc_runtime_prototype(library, name)
                    .map(|_| "/usr/lib/libobjc.A.dylib")
                    .or_else(|| {
                        darwin_runtime_prototype(library, name)
                            .map(|_| "/usr/lib/libSystem.B.dylib")
                    })
                    .map(str::to_owned);
                (*slot, (name.clone(), contract_library))
            })
            .collect();
        let arm = crate::aarch64::is_aarch64(&image.info.architecture);
        for (address, name) in stubs {
            if arm && let Some(contract) = verified_objc_arc_stub(image, address, &name) {
                self.objc_arc_registers.insert(address, contract);
            }
            let code = |bytes| image.read_code(address, bytes).ok();
            let bytes = match image.info.architecture.as_str() {
                _ if arm => code(16).or_else(|| code(12)),
                "x86_64" => code(6),
                _ => None,
            };
            let decoded = bytes.as_ref().filter(|_| arm).and_then(|bytes| {
                let ordinary = aarch64_stub_entries(address, bytes)
                    .into_iter()
                    .find(|&(entry, _)| entry == address)
                    .map(|(_, slot)| slot)
                    .and_then(|slot| named.get(&slot).cloned());
                ordinary.or_else(|| {
                    let slot = objc_arc_auth_stub_slot(address, bytes)?;
                    agreed_stub_contract(&name, slot, &named)
                })
            });
            if decoded.is_none()
                && let Some(slot) =
                    bytes.and_then(|bytes| macho_stub_slot(arm, address, bytes.as_ref()))
                && let Some((_, Some(library))) = agreed_stub_contract(&name, slot, &named)
            {
                self.plain_stub_libraries.insert(address, library.into());
            }
            let (name, library) = decoded.unwrap_or((name, None));
            self.candidates
                .push((address, NameSource::ImportStub, name, library));
        }
    }

    /// PLT entries: the first jump of an entry in `.plt`, `.plt.sec` or
    /// `.plt.got` goes through the slot its relocation names.
    fn elf_stubs(&mut self, image: &Image, tables: CalleeTables<'_>) {
        let named: HashMap<u64, String> = self
            .slots
            .iter()
            .map(|(slot, name, _)| (*slot, name.clone()))
            .collect();
        if named.is_empty() {
            return;
        }
        let mut source = match tables {
            CalleeTables::Stored(root, snapshot) => match nav_format::open_analysis(root, snapshot)
            {
                Ok(nav_format::Opened::Image(source, _)) => source,
                _ => return,
            },
            CalleeTables::Compact(bytes) => Source::from_owned(Arc::clone(bytes)),
        };
        let Ok(Some(layout)) = crate::nav_format::parse(&mut source) else {
            return;
        };
        let x86 = image.info.architecture == "x86_64";
        let arm = crate::aarch64::is_aarch64(&image.info.architecture);
        let riscv = image.info.architecture == crate::riscv::RV64_ARCHITECTURE;
        let mut scanned = 0_usize;
        let mut found: Vec<(u64, u64)> = Vec::new();
        for section in &layout.sections {
            if !matches!(section.name.as_str(), ".plt" | ".plt.sec" | ".plt.got")
                || !section.executable
            {
                continue;
            }
            let Some(start) = section.address else {
                continue;
            };
            let complete = scan_windows(
                image,
                start,
                section.file_size,
                &mut scanned,
                |base, bytes| {
                    if x86 {
                        found.extend(x86_stub_entries(base, bytes));
                    } else if arm {
                        found.extend(aarch64_stub_entries(base, bytes));
                    } else if riscv {
                        found.extend((0..bytes.len()).step_by(4).filter_map(|offset| {
                            let here = base + offset as u64;
                            crate::riscv::plt_entry_slot(
                                crate::riscv::Xlen::Rv64,
                                here,
                                &bytes[offset..],
                            )
                            .map(|slot| (here, slot))
                        }));
                    }
                },
            );
            if !complete {
                self.warn("PLT sections were scanned partially".to_owned());
                break;
            }
        }
        if x86 && super::itanium_names::printed_for(&self.format, &image.info.architecture) {
            self.plt_stubs.clone_from(&found);
        } else if !x86 {
            self.other_stubs.clone_from(&found);
        }
        for (entry, slot) in found {
            if let Some(name) = named.get(&slot) {
                self.candidates
                    .push((entry, NameSource::ImportStub, name.clone(), None));
            }
        }
    }

    /// Order the candidates so that the first row at each address is the
    /// one an image's names keep: the most authoritative source, then the
    /// smallest name, so the choice does not depend on table order.
    fn order_candidates(&mut self) {
        self.candidates
            .sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
        go_abi_suffixes(&mut self.candidates, &self.format);
    }

    /// Keep the stack-check slots that no other row names otherwise. Reads
    /// every row of a slot: `slots` is sorted and not yet deduplicated.
    fn keep_exact_darwin_stack_checks(&mut self) {
        self.darwin_stack_checks.retain(|slot| {
            let index = self.slots.partition_point(|row| row.0 < *slot);
            self.slots[index..]
                .iter()
                .take_while(|row| row.0 == *slot)
                .all(|(_, name, library)| {
                    name == darwin_stack_check::SYMBOL
                        && library
                            .as_deref()
                            .is_none_or(|library| library == darwin_stack_check::LIBSYSTEM)
                })
        });
    }

    /// The profile-selection answers of the rows read, as [`Self::finish`]
    /// keeps them (see [`ProfileCallees`]); no name is printed.
    fn profile_callees(mut self) -> ProfileCallees {
        self.order_candidates();
        self.slots.sort();
        self.keep_exact_darwin_stack_checks();
        let candidates = &self.candidates;
        // `CalleeNames::objc_arc_register`: the row kept at the address is
        // the import stub whose spelling is the verified entry.
        let objc_arc_registers = self
            .objc_arc_registers
            .into_iter()
            .filter(|&(address, contract)| {
                let first = candidates.partition_point(|row| row.0 < address);
                candidates.get(first).is_some_and(|(at, source, raw, _)| {
                    *at == address
                        && *source == NameSource::ImportStub
                        && ObjcArcRegister::from_symbol(raw) == Some(contract)
                })
            })
            .collect();
        ProfileCallees {
            objc_arc_registers,
            darwin_stack_checks: self.darwin_stack_checks,
        }
    }

    fn finish(mut self, image: &Image) -> CalleeNames {
        // One name per address (`order_candidates`).
        self.order_candidates();
        let format = self.format.clone();
        self.slots.sort();
        // Each printed name is made once (demangling is most of the time
        // the names take): the check of exact starts reads the ones the
        // maps below keep.
        let candidate_names = first_row_names(
            &self.candidates,
            |row| row.0,
            |(_, source, raw, _)| entry_name(raw, &format, *source),
        );
        let slot_names = first_row_names(
            &self.slots,
            |row| row.0,
            |(_, raw, _)| entry_name(raw, &format, NameSource::ImportSlot),
        );
        let display = |rows: &[(u64, String)]| -> Vec<Box<str>> {
            rows.iter()
                .map(|(_, raw)| display_name(raw, &format).into_boxed_str())
                .collect()
        };
        let data_names = display(&self.data);
        let data_slot_names = display(&self.data_slots);
        let itanium_data_changed = itanium_changed(&self.data, &data_names, &format);
        let itanium_data_slots_changed =
            itanium_changed(&self.data_slots, &data_slot_names, &format);
        let export_names = display(&self.export_data);
        let exact_starts = exact_function_starts_named(
            &format,
            &self.candidates,
            &candidate_names,
            self.slots
                .iter()
                .zip(&slot_names)
                .map(|((address, raw, _), name)| (*address, raw.as_str(), name.as_deref()))
                .chain(
                    self.data
                        .iter()
                        .zip(&data_names)
                        .chain(self.data_slots.iter().zip(&data_slot_names))
                        .chain(self.export_data.iter().zip(&export_names))
                        .map(|((address, raw), name)| (*address, raw.as_str(), Some(&**name))),
                )
                .chain(
                    self.untyped
                        .iter()
                        .map(|(address, raw)| (*address, raw.as_str(), None)),
                ),
        );
        self.candidates.dedup_by_key(|candidate| candidate.0);
        self.keep_exact_darwin_stack_checks();
        self.slots.dedup_by_key(|slot| slot.0);
        // Extents of named data, for `literals`: one per start.
        let mut data_extents: Vec<(u64, u64)> = self
            .data_sizes
            .iter()
            .map(|&(start, size)| (start, start.saturating_add(size)))
            .collect();
        data_extents.sort_unstable();
        data_extents.dedup_by_key(|extent| extent.0);
        let entry = |raw: String, name: Box<str>, library: Option<String>, source| {
            Entry::new(
                &name,
                if source == NameSource::GoRuntime {
                    ""
                } else {
                    &raw
                },
                library.map(String::into_boxed_str),
                source,
            )
        };
        // One entry per address, the row kept above with the name made for
        // it. The maps are sized for their rows, as collecting them was.
        let mut functions =
            InputMap::with_capacity_and_hasher(self.candidates.len(), Default::default());
        functions.extend(
            self.candidates
                .into_iter()
                .zip(candidate_names.into_iter().flatten())
                .map(|((address, source, raw, library), name)| {
                    (address, entry(raw, name, library, source))
                }),
        );
        for address in self.elf_i386_entries {
            if let Some(entry) = functions.get_mut(&u64::from(address)) {
                entry.elf_i386_entry =
                    matches!(entry.source, NameSource::Symbol | NameSource::LocalSymbol);
            }
        }
        let mut slots = InputMap::with_capacity_and_hasher(self.slots.len(), Default::default());
        slots.extend(
            self.slots
                .into_iter()
                .zip(slot_names.into_iter().flatten())
                .map(|((address, raw, library), name)| {
                    (address, entry(raw, name, library, NameSource::ImportSlot))
                }),
        );
        let named = |rows: Vec<(u64, String)>, names: Vec<Box<str>>| {
            rows.into_iter()
                .zip(names)
                .map(|((address, _), name)| (address, name))
                .collect()
        };
        // Bit 98 only, and only where it is printed: a jump through such
        // a slot is a jump to the symbol (`itanium_names`).
        let mut export_slots: Vec<(u64, u64, Box<str>)> = Vec::new();
        let mut plt_stubs = Vec::new();
        if super::itanium_names::printed_for(&format, &image.info.architecture) {
            export_slots.extend(
                image
                    .elf_slot_definitions()
                    .iter()
                    .map(|(&slot, definition)| {
                        (slot, definition.address, (&*definition.name).into())
                    }),
            );
            export_slots.shrink_to_fit();
            // A stub is listed at each address a call can enter it
            // (`x86_stub_entries`): the first is the stub, and the ones
            // after an `endbr64` or a `bnd` prefix are inside it.
            plt_stubs = self.plt_stubs;
            plt_stubs.sort_unstable();
            plt_stubs.dedup_by(|inner, stub| inner.1 == stub.1 && inner.0 - stub.0 <= 5);
            plt_stubs.dedup_by_key(|stub| stub.0);
            plt_stubs.shrink_to_fit();
        }
        let own_exports = OwnExports::new(image, &self.other_stubs);
        let itanium_aliases = itanium_aliases(&functions, &export_slots, &format);
        let arm32_vfp_arguments = image.arm32_vfp_arguments();
        let arm32_output_layout = arm32_vfp_arguments
            && image.info.architecture == "arm"
            && image.info.format == "elf"
            && super::return_uses::call_pointers::arm::supported(image)
            && image.go_call_index().is_none()
            && image.capture_failure().is_none();
        CalleeNames {
            format: image.info.format.clone(),
            architecture: image.info.architecture.clone(),
            arm32_vfp_arguments,
            arm32_core_numbers: image.arm32_float_abi() == Some(false),
            arm32_output_layout,
            vita: image.vita_layout().cloned(),
            elf_i386_symbols_unavailable: self.elf_i386_symbols_unavailable,
            functions,
            exact_starts,
            plt_declarations: self.plt_declarations,
            plt_slots: self.plt_slots,
            slots,
            plain_stub_libraries: self.plain_stub_libraries.into_iter().collect(),
            objc_arc_registers: self.objc_arc_registers.into_iter().collect(),
            darwin_stack_checks: self.darwin_stack_checks,
            objc_selectors: InputMap::default(),
            objc_classes: InputMap::default(),
            partial: self.partial,
            warnings: self.warnings,
            reads: None,
            call_evidence: OnceLock::new(),
            forwarded_evidence: OnceLock::new(),
            arm_evidence: Default::default(),
            strings: StringSections::default(),
            log_strings: StringSections::default(),
            dyld: None,
            dyld_resolved: Mutex::default(),
            import_rows: Mutex::default(),
            data: named(self.data, data_names),
            itanium_data_changed,
            itanium_data_slots_changed,
            itanium_census: OnceLock::new(),
            itanium_released: OnceLock::new(),
            void_names: OnceLock::new(),
            export_slots,
            itanium_aliases,
            plt_stubs,
            own_stubs: OnceLock::new(),
            own_exports,
            census_store: None,
            identified: self.identified.into_iter().collect(),
            delay_merges: self.delay_merges.into_iter().collect(),
            delay_rows: self.delay_slots.into_keys().collect(),
            delay_thunks: self.delay_thunks.into_iter().collect(),
            guard_dispatch_starts: self.guard_dispatch_starts,
            guard_dispatch_slots: self.guard_dispatch_slots,
            pe32_thunks: self.pe32_thunks.into_iter().collect(),
            msvc_x64_helpers: self.msvc_x64_helpers.into_iter().collect(),
            power_save_millicode: self.power_save_millicode.into_iter().collect(),
            power_toc: self.power_toc,
            power_got: self.power_got,
            dwarf_prototypes: InputMap::default(),
            dwarf_param_order: InputMap::default(),
            data_slots: named(self.data_slots, data_slot_names),
            data_extents,
            data_exports: named(self.export_data, export_names),
            entry_signature: None,
            forwarded_entry: None,
            other_c_library: false,
            resources: None,
            resource_index: OnceLock::new(),
            runtime_starts: Vec::new(),
            address_book: super::names::AddressBook::default(),
            import_pointers: InputMap::default(),
            constant_data: ConstantData::default(),
            gba_rom: None,
        }
    }
}

/// Functions and profiles with a callee signature a sweep's reader keeps
/// before it forgets those no caller still to be analyzed asks for
/// (`SweepCalleeNames::forget_settled_signatures`): a smaller sweep keeps
/// every answer, so a caller the call order does not know of reads none
/// again.
const KEPT_SIGNATURES: usize = 8192;
// AArch64 has a call order only when separate reads agree with sweep
// answers. Keep a smaller cache once the known callers have started.
const KEPT_AARCH64_SIGNATURES: usize = 2048;

type Slot = Arc<OnceLock<Arc<CalleeNames>>>;

/// Names and body reads retained by one complete sweep run.
#[derive(Default)]
pub(crate) struct SweepCalleeNames(
    Mutex<Option<Arc<CalleeNames>>>,
    /// The order the image's direct calls give the run's candidates
    /// (`return_uses::CallOrder`), once known; `None` without a caller
    /// index.
    OnceLock<Option<super::return_uses::CallOrder>>,
);

impl SweepCalleeNames {
    /// The order of the run's candidates (see `return_uses::CallOrder`),
    /// once a candidate has read the names, when `wanted`; `entries` are
    /// the candidates' entries by index.
    pub(crate) fn call_order(
        &self,
        image: &Image,
        entries: &[u64],
        wanted: impl FnOnce() -> bool,
    ) -> Option<&super::return_uses::CallOrder> {
        if let Some(order) = self.1.get() {
            return order.as_ref();
        }
        if !wanted() {
            return self.1.get_or_init(|| None).as_ref();
        }
        let names = self
            .0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()?;
        self.1
            .get_or_init(|| {
                let reads = names.reads.as_ref()?;
                if image.info.architecture == "aarch64" {
                    return super::return_uses::CallOrder::for_aarch64_image(image, entries);
                }
                let index = reads.caller_index()?;
                Some(index.call_order(entries))
            })
            .as_ref()
    }

    /// The order, if a candidate has already computed it.
    pub(crate) fn known_call_order(&self) -> Option<&super::return_uses::CallOrder> {
        self.1.get()?.as_ref()
    }

    /// Forget the callee signatures of the run's candidates whose callers
    /// have all been started (`CallOrder::callers_started`), once the reader
    /// holds more than its working set: a large sweep's reader then
    /// keeps the answers of the functions still to be asked for, not every
    /// answer of the sweep. `entries` are the candidates' entries by index,
    /// in ascending order. Only the work a later read might repeat depends
    /// on it, never an answer.
    pub(crate) fn forget_settled_signatures(&self, image: &Image, entries: &[u64]) {
        let Some(order) = self.known_call_order() else {
            return;
        };
        let Some(names) = self
            .0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
        else {
            return;
        };
        let Some(reads) = names.reads.as_ref() else {
            return;
        };
        let kept = if image.info.architecture == "aarch64" {
            KEPT_AARCH64_SIGNATURES
        } else {
            KEPT_SIGNATURES
        };
        reads.forget_signatures(kept, |entry| {
            entries
                .binary_search(&entry)
                .is_ok_and(|index| order.callers_started(index))
        });
    }
}

pub(crate) fn for_sweep(
    root: &Path,
    binary_id: &str,
    image: &Image,
    cache: &SweepCalleeNames,
) -> Arc<CalleeNames> {
    if !image.has_owned_snapshot() {
        return for_binary(root, binary_id, Some(image));
    }
    let mut cached = cache.0.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(names) = cached.as_ref() {
        return Arc::clone(names);
    }
    let snapshot = image.owned_snapshot();
    let compact = image.info.format == "macho" && crate::capsule::compact_owned_callee_input(root);
    let tables = snapshot.as_ref().filter(|_| compact);
    let (mut names, opened) = build_stored(root, binary_id, Some(image), tables);
    // The symbol, export and layout tables were read from the store's file
    // by its path, not through the capture's verified pages. Hash that file
    // again now that they are read: if it is no longer the verified input,
    // the names may hold something else, and the capture is marked as
    // failed so that the sweep records nothing computed with them.
    if let Some(capture) = snapshot.as_ref().and_then(OwnedSnapshot::paged_capture)
        && let Err(cause) = stored_snapshot_is_verified(root, binary_id)
    {
        capture.fail(cause);
    }
    if opened
        && let Some(reads) = &mut names.reads
        && let Some(snapshot) = snapshot
    {
        reads.use_owned_snapshot(snapshot);
        let names = Arc::new(names);
        *cached = Some(Arc::clone(&names));
        return names;
    }
    Arc::new(names)
}

/// Whether the store's snapshot of `binary_id` still has that SHA-256, read
/// by its path as the table readers read it.
fn stored_snapshot_is_verified(root: &Path, binary_id: &str) -> Result<(), String> {
    use std::io::Read;
    let changed = |what: String| {
        format!("the snapshot the callee tables were read from could not be verified again: {what}")
    };
    let path = crate::store::open_snapshot(root, binary_id)
        .map_err(|error| changed(format!("{error:#}")))?;
    let mut file = std::fs::File::open(&path).map_err(|error| changed(error.to_string()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => digest.update(&buffer[..read]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(changed(error.to_string())),
        }
    }
    if format!("{:x}", digest.finalize()) == binary_id {
        Ok(())
    } else {
        Err(changed("its SHA-256 is no longer the binary ID".to_owned()))
    }
}

/// Values built once per process for a store and binary, at most
/// [`MAX_CACHED_IMAGES`] of them.
type Remembered<T> = Mutex<Vec<(String, Arc<OnceLock<Arc<T>>>)>>;

fn cache() -> &'static Mutex<Vec<(String, Slot)>> {
    static CACHE: OnceLock<Mutex<Vec<(String, Slot)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Keyed by store and binary: one process (the MCP server, a test run) may
/// hold several stores.
fn binary_key(root: &Path, binary_id: &str) -> String {
    format!("{}\0{binary_id}", root.display())
}

/// The value `cache` holds for `key`, built by `build` on first use. A
/// value `build` reports as not opened is not remembered.
fn remembered<T>(cache: &Remembered<T>, key: String, build: impl FnOnce() -> (T, bool)) -> Arc<T> {
    let slot = {
        let mut cache = cache.lock().unwrap_or_else(|error| error.into_inner());
        match cache.iter().find(|(id, _)| *id == key) {
            Some((_, slot)) => slot.clone(),
            None => {
                if cache.len() >= MAX_CACHED_IMAGES {
                    cache.remove(0);
                }
                let slot: Arc<OnceLock<Arc<T>>> = Arc::default();
                cache.push((key.clone(), slot.clone()));
                slot
            }
        }
    };
    let mut opened = true;
    let value = slot
        .get_or_init(|| {
            let (value, ok) = build();
            opened = ok;
            Arc::new(value)
        })
        .clone();
    if !opened {
        // A snapshot or image that could not be opened (a transient I/O
        // error, a binary stored after this call) is not remembered: the
        // next call reads the tables again.
        let mut cache = cache.lock().unwrap_or_else(|error| error.into_inner());
        cache.retain(|(id, cached)| !(*id == key && Arc::ptr_eq(cached, &slot)));
    }
    value
}

/// The names of a stored binary's call targets, built once per process.
/// `image` is an open handle of the same binary, when the caller has one.
/// An image that cannot be opened has no names.
pub fn for_binary(root: &Path, binary_id: &str, image: Option<&Image>) -> Arc<CalleeNames> {
    remembered(cache(), binary_key(root, binary_id), || {
        build_stored(root, binary_id, image, None)
    })
}

/// [`CalleeNames::itanium_names_note`] of the names this process holds
/// for the binary. It builds and reads nothing: `None` where the process
/// holds no names for it, or has not asked them for a C++ name.
pub(crate) fn held_itanium_names_note(root: &Path, binary_id: &str) -> Option<&'static str> {
    let key = binary_key(root, binary_id);
    let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    let (_, slot) = cache.iter().find(|(id, _)| *id == key)?;
    slot.get()?.itanium_names_note()
}

/// Whether this process holds the names [`for_binary`] gives, so that
/// asking for them builds nothing.
pub(crate) fn held_for_binary(root: &Path, binary_id: &str) -> bool {
    let key = binary_key(root, binary_id);
    let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache
        .iter()
        .any(|(id, slot)| *id == key && slot.get().is_some())
}

/// Whether the symbol reader, which reopens the path after the image has
/// opened, lost access to it. Only an I/O failure is not an answer: it must
/// not become a cached or durable negative. A table the reader does not
/// support or finds malformed is an ordinary negative answer.
fn symbol_source_lost<T>(collected: &anyhow::Result<Option<T>>) -> bool {
    collected
        .as_ref()
        .is_err_and(|error| error.is::<std::io::Error>())
}

/// Names for a new one-function artifact, after looking up the pin.
/// Do not turn a temporarily unavailable snapshot into a durable negative
/// answer for an image-dependent argument layer. A readable image with
/// insufficient evidence can still render without the inference.
pub fn for_decompilation(
    root: &Path,
    binary_id: &str,
    graph: &crate::analysis::FunctionGraph,
) -> anyhow::Result<Arc<CalleeNames>> {
    let names = for_binary(root, binary_id, None);
    anyhow::ensure!(
        graph.architecture != "i386"
            || graph.format != "elf"
            || names.has_elf_i386_image()
            || !super::profile::elf_i386_stack_candidate(graph),
        "ELF i386 stack evidence requires the snapshot of the pinned graph"
    );
    if graph.architecture == "arm" && graph.format == "elf" && !names.has_elf_arm_image() {
        // The VFP convention is read before any tests of the lifted body.
        // Only repeat profile selection on a missing image.
        let selected = super::profile::for_graph(super::profile::current(), graph);
        anyhow::ensure!(
            !selected
                .passes
                .contains(super::profile::PassSet::ARM32_CALL_ARGUMENTS),
            "ARM32 ELF argument evidence requires the snapshot of the pinned graph"
        );
    }
    Ok(names)
}

/// The answers that choose the semantic profile of a Mach-O AArch64 graph
/// from its image's callees (`profile::for_graph_with_callees`): the call
/// targets that are verified libobjc ARC import stubs (`objc_arc_register`)
/// and the verified Darwin stack-check slots (`darwin_stack_check_slot`).
/// They are made from the rows [`CalleeNames`] reads them from
/// (`Builder::go`, `Builder::symbols`) and kept by the same precedence, so
/// each answer is the one [`CalleeNames`] gives; no name is printed and no
/// metadata, string or constant data is read.
#[derive(Debug, Default)]
pub(crate) struct ProfileCallees {
    objc_arc_registers: HashMap<u64, ObjcArcRegister>,
    darwin_stack_checks: BTreeSet<u64>,
}

impl ProfileCallees {
    /// As `CalleeNames::build_with_tables` reads a Mach-O image: every row
    /// that can rank at or above an import stub comes from these readers.
    fn build(image: &Image, tables: CalleeTables<'_>) -> Self {
        let mut builder = Builder {
            format: image.info.format.clone(),
            ..Builder::default()
        };
        builder.go(image);
        builder.symbols(image, tables);
        builder.profile_callees()
    }
}

impl CalleeSource for ProfileCallees {
    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        self.darwin_stack_checks.contains(&slot)
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        self.objc_arc_registers.get(&address).copied()
    }
}

/// Whether `Builder::macho_stubs` verifies any stub the indirect symbol
/// table binds as a libobjc ARC entry. Read without the symbol table, which
/// only decides whether the names keep such a stub.
fn any_verified_arc_stub(image: &Image, tables: CalleeTables<'_>) -> bool {
    image.info.format == "macho"
        && crate::aarch64::is_aarch64(&image.info.architecture)
        && matches!(
            macho_indirect_bindings(tables),
            Ok(Some((bindings, _))) if bindings.iter().any(|binding| {
                binding.stub
                    && verified_objc_arc_stub(image, binding.address, &binding.name).is_some()
            })
        )
}

/// Whether `Builder::symbols` reads any stack-check slot from the image's
/// binds. Read without the other slot rows, which only decide whether the
/// names keep such a slot.
fn any_stack_check_slot(image: &Image, _: CalleeTables<'_>) -> bool {
    image.info.format == "macho"
        && image.macho_fixups().is_some_and(|fixups| {
            let bindings = crate::macho_fixups::bound_slots(&fixups, MAX_BINDINGS);
            !darwin_stack_check_slots(image, &fixups, &bindings).is_empty()
        })
}

/// What profile selection has learned of a stored binary's callees, kept
/// once per process. Each part is read when a selection first asks for it:
/// no graph without a stack-check call reads the image's binds.
#[derive(Debug, Default)]
pub(crate) struct ProfileParts {
    /// Whether any stub is a verified ARC entry (`any_verified_arc_stub`).
    arc_stubs: OnceLock<bool>,
    /// Whether any slot is the stack check (`any_stack_check_slot`).
    stack_checks: OnceLock<bool>,
    /// The answers the names keep, read only once a part found a fact.
    kept: OnceLock<ProfileCallees>,
}

fn profile_cache() -> &'static Remembered<ProfileParts> {
    static CACHE: OnceLock<Remembered<ProfileParts>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// The callee answers that select the semantic profile of a stored
/// binary's graph (`pipeline::current_profile_for_graph`). It answers
/// nothing else: a decompilation is rendered with the image's
/// [`CalleeNames`].
pub(crate) enum ProfileSource<'a> {
    /// The image's names, when this process has built them.
    Names(Arc<CalleeNames>),
    /// The same answers, read as they are asked for.
    Parts {
        root: &'a Path,
        binary_id: &'a str,
        parts: Arc<ProfileParts>,
        /// The stored snapshot and its image, opened on first need; `None`
        /// when they cannot be: then nothing is found and nothing is
        /// remembered, as names that cannot be built hold none.
        image: std::cell::OnceCell<Option<(PathBuf, Box<Image>)>>,
    },
}

/// See [`ProfileSource`].
pub(crate) fn for_profile<'a>(root: &'a Path, binary_id: &'a str) -> ProfileSource<'a> {
    let key = binary_key(root, binary_id);
    let built = {
        let cache = cache().lock().unwrap_or_else(|error| error.into_inner());
        cache
            .iter()
            .find(|(id, _)| *id == key)
            .and_then(|(_, slot)| slot.get().cloned())
    };
    match built {
        Some(names) => ProfileSource::Names(names),
        None => ProfileSource::Parts {
            root,
            binary_id,
            parts: remembered(profile_cache(), key, || (ProfileParts::default(), true)),
            image: std::cell::OnceCell::new(),
        },
    }
}

impl ProfileSource<'_> {
    /// The kept answers, when the part `found` (which `check` reads) holds
    /// a fact; `None` when it holds none or the image cannot be opened.
    fn kept(
        &self,
        found: impl Fn(&ProfileParts) -> &OnceLock<bool>,
        check: fn(&Image, CalleeTables<'_>) -> bool,
    ) -> Option<&ProfileCallees> {
        let Self::Parts {
            root,
            binary_id,
            parts,
            image,
        } = self
        else {
            return None;
        };
        let opened = || {
            image
                .get_or_init(|| {
                    // Opened as `build_stored` opens a binary without a handle.
                    let snapshot = crate::store::open_snapshot(root, binary_id).ok()?;
                    match crate::lookup::open_image(&snapshot, |path| {
                        crate::native_view::ImageSource::resolve_in_store(root, path)
                    }) {
                        Ok(crate::lookup::OpenedImage::Image(image)) => Some((snapshot, image)),
                        _ => None,
                    }
                })
                .as_ref()
                .map(|(snapshot, image)| (&**image, CalleeTables::Stored(root, snapshot)))
        };
        let found = found(parts);
        let any = match found.get() {
            Some(&any) => any,
            None => {
                let (image, tables) = opened()?;
                let any = check(image, tables);
                let _ = found.set(any);
                any
            }
        };
        if !any {
            return None;
        }
        if parts.kept.get().is_none() {
            let (image, tables) = opened()?;
            let _ = parts.kept.set(ProfileCallees::build(image, tables));
        }
        parts.kept.get()
    }
}

impl CalleeSource for ProfileSource<'_> {
    fn darwin_stack_check_slot(&self, slot: u64) -> bool {
        match self {
            Self::Names(names) => names.darwin_stack_check_slot(slot),
            Self::Parts { .. } => self
                .kept(|parts| &parts.stack_checks, any_stack_check_slot)
                .is_some_and(|kept| kept.darwin_stack_check_slot(slot)),
        }
    }

    fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
        match self {
            Self::Names(names) => names.objc_arc_register(address),
            Self::Parts { .. } => self
                .kept(|parts| &parts.arc_stubs, any_verified_arc_stub)?
                .objc_arc_register(address),
        }
    }
}

/// The names of a stored binary, and whether its snapshot and image opened.
fn build_stored(
    root: &Path,
    binary_id: &str,
    image: Option<&Image>,
    owned: Option<&OwnedSnapshot>,
) -> (CalleeNames, bool) {
    let failed = || {
        (
            CalleeNames {
                partial: true,
                warnings: vec!["the binary's snapshot or image could not be opened".to_owned()],
                ..CalleeNames::default()
            },
            false,
        )
    };
    let Ok(snapshot) = crate::store::open_snapshot(root, binary_id) else {
        return failed();
    };
    let mut names = match image {
        Some(image) => {
            // Keep the store's normal identity and availability check above.
            // The parsed tables can use the worker's authenticated bytes when
            // it opened exactly that snapshot in the private compact draft.
            let tables = owned
                .and_then(|owned| owned.thin_arm64_macho_bytes(&snapshot))
                .map_or(CalleeTables::Stored(root, &snapshot), CalleeTables::Compact);
            CalleeNames::build_with_tables(image, Some(tables))
        }
        None => match crate::lookup::open_image(&snapshot, |path| {
            crate::native_view::ImageSource::resolve_in_store(root, path)
        }) {
            Ok(crate::lookup::OpenedImage::Image(image)) => {
                CalleeNames::build(&image, Some((root, &snapshot)))
            }
            _ => return failed(),
        },
    };
    names.reads = Some(super::callee_reads::StoredReads::new(
        root.to_path_buf(),
        binary_id.to_owned(),
    ));
    if names.format == "pe" {
        names.resources = Some((root.to_path_buf(), binary_id.to_owned()));
    }
    names.keep_census_in(root, binary_id);
    let opened = !names.elf_i386_symbols_unavailable;
    (names, opened)
}

/// Make `for_binary` answer for `binary_id` in `root` with the names of a
/// Mach-O AArch64 image whose only call target is an import stub of the
/// libobjc ARC entry `symbol` at `address`, as a verified stub records it.
#[cfg(test)]
pub(crate) fn prime_macho_arc_stub_for_tests(
    root: &Path,
    binary_id: &str,
    address: u64,
    symbol: &str,
) {
    let contract = ObjcArcRegister::from_symbol(symbol).expect("an ARC entry symbol");
    let mut names = CalleeNames {
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        ..CalleeNames::default()
    };
    names.functions.insert(
        address,
        Entry::new(
            &display_name(symbol, "macho"),
            symbol,
            Some("/usr/lib/libobjc.A.dylib".into()),
            NameSource::ImportStub,
        ),
    );
    names.objc_arc_registers.insert(address, contract);
    let slot: Slot = Arc::default();
    let _ = slot.set(Arc::new(names));
    let key = format!("{}\0{binary_id}", root.display());
    let mut cache = cache().lock().unwrap_or_else(|error| error.into_inner());
    cache.retain(|(id, _)| *id != key);
    cache.push((key, slot));
}

#[cfg(test)]
pub(super) fn literal_fixture(symbols: &[(u64, &str)], data: &[(u64, u64)]) -> CalleeNames {
    let image = Image::open_snapshot_bytes(
        Path::new("symbols.elf"),
        crate::strings::fixtures::elf64_code(&[0xc3]).into(),
    )
    .unwrap();
    let builder = Builder {
        format: image.info.format.clone(),
        candidates: symbols
            .iter()
            .map(|&(address, name)| (address, NameSource::Symbol, name.to_owned(), None))
            .collect(),
        ..Builder::default()
    };
    let mut names = builder.finish(&image);
    names.address_book = super::names::AddressBook::build(&image, &[], data);
    names
}

#[cfg(test)]
#[path = "callees_tests.rs"]
mod tests;

#[cfg(test)]
#[test]
fn arm32_elf_arguments_retry_a_detached_pin_after_snapshot_restore() -> anyhow::Result<()> {
    use crate::decompile::pipeline;
    use crate::strings::{fixtures::Scratch, import_fixture};
    use crate::{analysis, decomp_store, store};

    // fmix receives its three single-precision inputs in D0 and D1.
    let bytes = include_bytes!("../../tests/fixtures/arm32_gcc/m4-hard-O2.elf");
    let binary = format!("{:x}", Sha256::digest(bytes));
    let entry = 0x0800_0088;
    let image = Image::open_snapshot_bytes(Path::new("m4-hard-O2.elf"), bytes.as_slice().into())?;
    let graph = analysis::analyze_function(
        &image,
        entry,
        analysis::Limits {
            max_instructions: 128,
            max_blocks: 16,
        },
    )?;
    assert_eq!(graph.arm_mode, Some(crate::arm32::ArmMode::Thumb));
    let scratch = Scratch::new("arm-pin");
    let root = &scratch.0;
    let pin = store::save_function(root, &binary, &graph)?.artifact_id;
    let hit = || pipeline::cached_current_for_pin(root, &binary, entry, &pin);
    assert!(hit()?.is_none());
    let error = for_decompilation(root, &binary, &graph).unwrap_err();
    assert!(error.to_string().contains("ARM32 ELF argument evidence"));
    assert!(hit()?.is_none());

    assert_eq!(import_fixture(root, bytes), binary);
    let names = for_decompilation(root, &binary, &graph)?;
    let output = pipeline::run_owned_with(graph.clone(), &pipeline::Context::current(), &*names);
    assert!(output.side.as_ref().unwrap().arm32_vfp_arguments);
    assert!(
        output
            .decompilation
            .text()
            .contains("uint64_t arm_d0, uint64_t arm_d1")
    );
    let saved = decomp_store::save_output(root, &binary, &pin, &output)?;
    assert_eq!(hit()?.unwrap().artifact_id, saved.artifact_id);

    // An already published answer in a store with no image is still usable.
    let offline = Scratch::new("arm-hit");
    assert_eq!(
        store::save_function(&offline.0, &binary, &graph)?.artifact_id,
        pin
    );
    decomp_store::save_output(&offline.0, &binary, &pin, &output)?;
    assert!(store::open_snapshot(&offline.0, &binary).is_err());
    let found = pipeline::cached_current_for_pin(&offline.0, &binary, entry, &pin)?.unwrap();
    assert_eq!(found.artifact_id, saved.artifact_id);
    Ok(())
}

#[cfg(test)]
#[test]
fn arm32_elf_arguments_accept_soft_float_and_leave_unrelated_graphs_detached() -> anyhow::Result<()>
{
    use crate::arm32::ArmMode;
    use crate::strings::{fixtures::Scratch, import_fixture};

    let scratch = Scratch::new("arm-abi");
    let root = &scratch.0;
    let bytes = include_bytes!("../../tests/fixtures/arm32_gcc/m4-softfp-O2.elf");
    let binary = format!("{:x}", Sha256::digest(bytes));
    let mut graph = crate::analysis::test_x64_graph(&[0xc3], 0x8000, 0x8000);
    graph.architecture = "aarch64".into();
    graph.format = "elf".into();
    assert!(for_decompilation(root, &binary, &graph)?.partial);
    graph.architecture = "arm".into();
    graph.arm_mode = None;
    assert!(for_decompilation(root, &binary, &graph)?.partial);
    graph.arm_mode = Some(ArmMode::Arm);
    graph.format = "raw_firmware".into();
    assert!(for_decompilation(root, &binary, &graph)?.partial);
    graph.format = "elf".into();
    assert!(for_decompilation(root, &binary, &graph).is_err());
    assert_eq!(import_fixture(root, bytes), binary);
    let names = for_decompilation(root, &binary, &graph)?;
    assert!(names.has_elf_arm_image());
    assert!(!names.arm32_vfp_arguments());
    Ok(())
}

#[cfg(test)]
#[test]
fn elf_i386_stack_entry_distinguishes_lost_access_from_malformed_symbols() {
    use crate::strings::fixtures::{Scratch, elf32};

    let root = Scratch::new("elf-i386-symbol-source");
    let path = root.0.join("symbols.elf");
    let mut bytes = elf32();
    let image = Image::open_snapshot_bytes(&path, bytes.clone().into()).unwrap();
    // The image is open, but the symbol reader must still open the file.
    let lost = CalleeNames::build(&image, Some((&root.0, &path)));
    assert!(lost.partial && lost.elf_i386_symbols_unavailable);
    assert!(!lost.has_elf_i386_image());
    std::fs::write(&path, &bytes).unwrap();
    let restored = CalleeNames::build(&image, Some((&root.0, &path)));
    assert!(restored.has_elf_i386_image() && !restored.partial);

    bytes[0x200 + 3 * 40 + 36] = 15; // Wrong .symtab entry size.
    std::fs::write(&path, &bytes).unwrap();
    let malformed = Image::open_snapshot_bytes(&path, bytes.into()).unwrap();
    let partial = CalleeNames::build(&malformed, Some((&root.0, &path)));
    assert!(partial.has_elf_i386_image() && partial.partial);
    assert!(!partial.elf_i386_stack_entry(0x0804_8100));
}

#[cfg(test)]
#[test]
fn only_lost_access_leaves_elf_i386_symbols_unavailable() {
    use crate::strings::fixtures::{Scratch, elf32};

    // The reader finds a file it does not support where the image opened:
    // an answer like a malformed table, which the names keep.
    let root = Scratch::new("elf-i386-unsupported-symbols");
    let path = root.0.join("symbols.elf");
    let image = Image::open_snapshot_bytes(&path, elf32().into()).unwrap();
    std::fs::write(&path, b"no image").unwrap();
    let unsupported = CalleeNames::build(&image, Some((&root.0, &path)));
    assert!(!unsupported.elf_i386_symbols_unavailable);
    assert!(unsupported.has_elf_i386_image());
    assert!(!unsupported.elf_i386_stack_entry(0x0804_8100));

    let io = |kind| Err(std::io::Error::from(kind).into());
    assert!(symbol_source_lost::<()>(&io(std::io::ErrorKind::NotFound)));
    assert!(!symbol_source_lost::<()>(&Err(anyhow::anyhow!(
        "malformed"
    ))));
    assert!(!symbol_source_lost::<()>(&Ok(None)));
    assert!(!symbol_source_lost(&Ok(Some(()))));
}

#[cfg(test)]
#[test]
fn elf_i386_stack_entry_needs_an_unambiguous_definition() {
    const ENTRY: u32 = 0x0804_8108;
    const TEXT: usize = 0x200 + 40;
    let check = |bytes: Vec<u8>| {
        let bytes: Arc<[u8]> = bytes.into();
        let image = Image::open_snapshot_bytes(Path::new("probe.elf"), bytes.clone()).unwrap();
        let names = CalleeNames::build_with_tables(&image, Some(CalleeTables::Compact(&bytes)));
        names.elf_i386_stack_entry(ENTRY.into())
    };
    let mut plain = crate::strings::fixtures::elf32();
    plain[0x108..0x10d].copy_from_slice(&[0x8b, 0x44, 0x24, 4, 0xc3]);
    plain[TEXT + 20] = 13;
    plain[0x154..0x158].copy_from_slice(&ENTRY.to_le_bytes());
    plain[0x158] = 5;
    plain[0x161..0x166].copy_from_slice(b"probe");
    assert!(check(plain.clone()));
    for (at, byte) in [
        (7, 9),          // Other OSABI
        (16, 1),         // Relocatable
        (24, 8),         // Process entry
        (76, 7),         // Writable LOAD
        (TEXT + 8, 7),   // Writable code
        (TEXT + 16, 1),  // Section disagrees with LOAD
        (TEXT + 20, 12), // Definition leaves .text
        (0x158, 0),      // No size
        (0x15c, 0x1a),   // GNU IFUNC
        (0x15c, 0x22),   // Weak definition
        (0x15e, 2),      // Not a .text symbol
        (0x161, b'_'),   // Special spelling
    ] {
        let mut changed = plain.clone();
        changed[at] = byte;
        assert!(!check(changed), "offset {at:x}");
    }
    for slot in [ENTRY - 3, ENTRY, ENTRY + 1] {
        let mut bound = plain.clone();
        bound[0x1a0..0x1a4].copy_from_slice(&slot.to_le_bytes());
        assert!(!check(bound));
    }
    // Allocated REL/RELA targeting no imported symbol, and RELR with
    // a direct address or a bitmap that reaches .text from below.
    const REL: usize = 0x200 + 7 * 40;
    for (kind, stride) in [(9, 8), (4, 12), (19, 4)] {
        let mut reloc = plain.clone();
        reloc[REL + 4] = kind;
        reloc[REL + 8] = 2;
        reloc[REL + 20] = stride.max(8);
        reloc[REL + 36] = stride;
        reloc[0x1a4..0x1a8].copy_from_slice(&8u32.to_le_bytes()); // R_386_RELATIVE
        if kind == 19 {
            reloc[0x1a4] = 3;
        }
        assert!(check(reloc.clone()));
        reloc[0x1a0..0x1a4].copy_from_slice(&ENTRY.to_le_bytes());
        assert!(!check(reloc.clone()));
        if kind == 19 {
            reloc[0x1a0..0x1a4].copy_from_slice(&(ENTRY - 12).to_le_bytes());
            assert!(!check(reloc));
        }
    }
    let mut dynamic = plain.clone();
    dynamic[44] = 2;
    dynamic[84] = 2; // PT_DYNAMIC
    dynamic[88] = 0xc0;
    dynamic[92..96].copy_from_slice(&0x0804_80c0_u32.to_le_bytes());
    dynamic[100] = 16;
    dynamic[104] = 16;
    dynamic[0xc0] = 30; // DT_FLAGS
    assert!(check(dynamic.clone()));
    dynamic[0xc4] = 4; // DF_TEXTREL
    assert!(!check(dynamic.clone()));
    dynamic[0xc0] = 22; // DT_TEXTREL
    dynamic[0xc4] = 0;
    assert!(!check(dynamic));

    // A PT_GNU_EH_FRAME index with one row for this function, then a
    // conflicting row for its interior, then an invalid row count.
    let mut indexed = plain.clone();
    indexed[44] = 2;
    indexed[84..88].copy_from_slice(&0x6474_e550_u32.to_le_bytes());
    indexed[88] = 0xc0;
    indexed[92..96].copy_from_slice(&0x0804_80c0_u32.to_le_bytes());
    indexed[100] = 20;
    indexed[104] = 20;
    indexed[0xc0..0xc4].copy_from_slice(&[1, 0x1b, 3, 0x3b]);
    indexed[0xc4] = 0x1c;
    indexed[0xc8] = 1;
    indexed[0xcc] = 0x48;
    indexed[0xd0] = 0x20;
    assert!(check(indexed.clone()));
    indexed[0xcc] += 1;
    assert!(!check(indexed.clone()));
    indexed[0xcc] -= 1;
    indexed[0xc8] = 2;
    assert!(!check(indexed));

    let mut go = plain.clone();
    let name = go.windows(9).position(|s| s == b".shstrtab").unwrap();
    go[name..name + 9].copy_from_slice(b".gosymtab");
    assert!(!check(go));
    let mut dynamic = plain;
    dynamic[7] = 3;
    dynamic[16] = 3;
    // A second, identical copy in .dynsym is common. A second
    // spelling or overlapping function is ambiguous.
    dynamic.copy_within(0x150..0x160, 0x180);
    dynamic[0x191..0x196].copy_from_slice(b"probe");
    assert!(check(dynamic.clone()));
    dynamic[0x191..0x196].copy_from_slice(b"other");
    for offset in [4, 8, 10] {
        dynamic[0x184] = offset;
        assert!(!check(dynamic.clone()));
    }
}

#[cfg(test)]
#[test]
fn objc_arc_auth_stub_requires_exact_linkage_instructions() {
    let bytes = [
        0x31, 0, 0, 0x90, 0x31, 0x82, 0x3e, 0x91, 0x30, 2, 0x40, 0xf9, 0x11, 0x0a, 0x1f, 0xd7,
    ];
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &bytes), Some(0x8fa0));
    let mut altered = bytes;
    altered[12] = 0x10; // Wrong register for the authentication modifier.
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &altered), None);
    assert_eq!(objc_arc_auth_stub_slot(0x4139, &bytes), None);
    assert_eq!(objc_arc_auth_stub_slot(0x4138, &bytes[..12]), None);
}

#[test]
fn a_plain_mach_o_stub_names_its_slot() {
    let words = |words: [u32; 3]| words.map(u32::to_le_bytes).concat();
    // adrp x16, +4 pages; ldr x16, [x16, #0x18]; br x16
    let plain = words([0x9000_0030, 0xf940_0e10, 0xd61f_0200]);
    assert_eq!(macho_stub_slot(true, 0x15ec, &plain), Some(0x5018));
    assert_eq!(macho_stub_slot(true, 0x15ee, &plain), None);
    assert_eq!(macho_stub_slot(true, 0x15ec, &plain[..8]), None);
    // One page back.
    let back = words([0xf0ff_fff0, 0xf940_0210, 0xd61f_0200]);
    assert_eq!(macho_stub_slot(true, 0x4000, &back), Some(0x3000));
    // nop; ldr x16, +0x1000 and -4; br x16
    let near = words([0xd503_201f, 0x5800_8010, 0xd61f_0200]);
    assert_eq!(macho_stub_slot(true, 0x4000, &near), Some(0x5004));
    let behind = words([0xd503_201f, 0x58ff_fff0, 0xd61f_0200]);
    assert_eq!(macho_stub_slot(true, 0x4000, &behind), Some(0x4000));
    // Another register, and a jump that is a call.
    for other in [
        [0x9000_0030, 0xf940_0e11, 0xd61f_0200],
        [0x9000_0031, 0xf940_0e10, 0xd61f_0200],
        [0x9000_0030, 0xf940_0e10, 0xd63f_0200],
        [0xd503_201f, 0x5800_8011, 0xd61f_0200],
    ] {
        assert_eq!(
            macho_stub_slot(true, 0x4000, &words(other)),
            None,
            "{other:x?}"
        );
    }
    let jump = [0xff, 0x25, 0x10, 0x20, 0, 0];
    assert_eq!(macho_stub_slot(false, 0x1000, &jump), Some(0x3016));
    assert_eq!(macho_stub_slot(false, 0x1000, &jump[..5]), None);
    assert_eq!(
        macho_stub_slot(false, 0x1000, &[0xff, 0x15, 0, 0, 0, 0]),
        None
    );
}

#[cfg(test)]
#[test]
fn auth_stub_keeps_archived_name_and_rejects_conflicting_slot_binding() {
    let bytes = [
        0x31, 0, 0, 0x90, 0x31, 0x82, 0x3e, 0x91, 0x30, 2, 0x40, 0xf9, 0x11, 0x0a, 0x1f, 0xd7,
    ];
    let slot = objc_arc_auth_stub_slot(0x4138, &bytes).unwrap();
    let mut named = HashMap::from([(
        slot,
        (
            "_objc_release".to_owned(),
            Some("/usr/lib/libobjc.A.dylib".to_owned()),
        ),
    )]);
    assert_eq!(
        agreed_stub_contract("_objc_release", slot, &named),
        Some((
            "_objc_release".to_owned(),
            Some("/usr/lib/libobjc.A.dylib".to_owned())
        ))
    );
    assert_eq!(agreed_stub_contract("_objc_retain", slot, &named), None);
    named.get_mut(&slot).unwrap().1 = None;
    assert_eq!(
        agreed_stub_contract("_objc_release", slot, &named),
        Some(("_objc_release".to_owned(), None))
    );
}
