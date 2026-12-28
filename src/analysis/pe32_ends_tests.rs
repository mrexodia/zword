//! 32-bit PE code at the call of an import that does not return.

use super::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
use crate::image::Image;
use crate::x86_32_abi::callee_summaries;
use fixture::{Body, Import, Library, kernel32};

#[path = "../../tests/pe_import_fixture.rs"]
mod fixture;

const LIMITS: Limits = Limits {
    max_instructions: 256,
    max_blocks: 64,
};

/// What a function of [`program`] is made of. Functions have numbers.
#[derive(Clone, Copy)]
enum Op {
    Bytes(&'static [u8]),
    /// `call dword ptr [import]`.
    Through(&'static str),
    /// `jmp dword ptr [import]`.
    Jump(&'static str),
    /// `mov eax, dword ptr [import]`.
    Load(&'static str),
    Call(usize),
}
use Op::{Bytes, Call, Jump, Load, Through};

const PUSH: Op = Bytes(&[0x6a, 1]);
const RET: Op = Bytes(&[0xc3]);
const NAMES: [&str; 5] = [
    "longjmp",
    "_CxxThrowException",
    "printf",
    "Sleep",
    "ExitProcess",
];

/// The image of `functions` and their addresses.
fn program(functions: &[&[Op]]) -> (Image, Vec<u64>) {
    let msvcrt = Library {
        name: "msvcrt.dll".to_owned(),
        delay: false,
        imports: NAMES[..3]
            .iter()
            .map(|name| Import::Name((*name).to_owned()))
            .collect(),
    };
    let places = vec![(Body::Call, 0); functions.len()];
    let mut made = fixture::image(false, &[msvcrt, kernel32()], &places);
    let slot = |name: &str| {
        let import = NAMES.iter().position(|known| *known == name).unwrap();
        (made.slots[import] as u32).to_le_bytes()
    };
    let mut code = Vec::new();
    for (&at, ops) in made.functions.iter().zip(functions) {
        let mut bytes: Vec<u8> = Vec::new();
        for op in *ops {
            match *op {
                Bytes(plain) => bytes.extend_from_slice(plain),
                Through(name) => bytes.extend([&[0xff, 0x15][..], &slot(name)].concat()),
                Jump(name) => bytes.extend([&[0xff, 0x25][..], &slot(name)].concat()),
                Load(name) => bytes.extend([&[0xa1][..], &slot(name)].concat()),
                Call(function) => {
                    let next = at + bytes.len() as u64 + 5;
                    let distance = made.functions[function].wrapping_sub(next) as u32;
                    bytes.push(0xe8);
                    bytes.extend_from_slice(&distance.to_le_bytes());
                }
            }
        }
        assert!(bytes.len() <= 32, "a function has 32 bytes");
        bytes.resize(32, 0xcc);
        code.push((at, bytes));
    }
    for (at, bytes) in code {
        // `.text` is at 0x400 in the file and at 0x1000 in the image.
        let offset = (at - made.base - 0x1000) as usize + 0x400;
        made.bytes[offset..offset + 32].copy_from_slice(&bytes);
    }
    let image = Image::open_snapshot_bytes("ends.exe".as_ref(), made.bytes.into()).unwrap();
    (image, made.functions)
}

fn graph(image: &Image, at: u64, profile: AnalysisProfile) -> FunctionGraph {
    analyze_function_with_profile(image, at, LIMITS, profile, None).unwrap()
}

/// Whether the first of `functions` returns, by the graph of `profile`.
fn returns(functions: &[&[Op]], profile: AnalysisProfile) -> bool {
    let (image, at) = program(functions);
    let graph = graph(&image, at[0], profile);
    let mut records = graph.blocks.iter().flat_map(|block| &block.instructions);
    let returns = records.any(|record| record.flow == "return");
    assert_eq!(graph.noreturn_calls().is_empty(), returns, "{graph:?}");
    returns
}

/// The path of the first of `functions` ends now, and did not before 0.2.5.
fn assert_ends(functions: &[&[Op]]) {
    assert!(!returns(functions, AnalysisProfile::Current));
    assert!(returns(functions, AnalysisProfile::PreOutputs025));
}

#[test]
fn a_path_ends_at_a_call_through_the_slot() {
    for name in ["ExitProcess", "longjmp", "_CxxThrowException"] {
        assert_ends(&[&[PUSH, Through(name), RET]]);
    }
    for name in ["Sleep", "printf"] {
        assert!(returns(
            &[&[PUSH, Through(name), RET]],
            AnalysisProfile::Current
        ));
    }
}

#[test]
fn a_path_ends_at_a_call_of_the_slots_value() {
    const CALL_EAX: Op = Bytes(&[0xff, 0xd0]);
    assert_ends(&[&[PUSH, Load("ExitProcess"), CALL_EAX, RET]]);
    // Something stands between the two.
    let apart: &[Op] = &[Load("ExitProcess"), PUSH, CALL_EAX, RET];
    assert!(returns(&[apart], AnalysisProfile::Current));
}

#[test]
fn a_path_ends_at_a_call_of_the_imports_thunk() {
    assert_ends(&[&[PUSH, Call(1), RET], &[Jump("ExitProcess")]]);
    let sleep: [&[Op]; 2] = [&[PUSH, Call(1), RET], &[Jump("Sleep")]];
    assert!(returns(&sleep, AnalysisProfile::Current));
}

/// A function that is called in front of a trap, and ends in `ExitProcess`.
const CALLED_LAST: [&[Op]; 2] = [&[Call(1)], &[PUSH, Through("ExitProcess"), RET]];

/// The calls of the first function that end their path, under each of
/// `profiles` in turn, on one image.
fn ends(functions: &[&[Op]], profiles: &[AnalysisProfile]) -> Vec<usize> {
    let (image, at) = program(functions);
    let calls = |&profile| graph(&image, at[0], profile).noreturn_calls().len();
    profiles.iter().map(calls).collect()
}

#[test]
fn a_path_ends_at_the_last_call_of_a_function_that_ends_in_such_a_call() {
    assert_eq!(ends(&CALLED_LAST, &[AnalysisProfile::Current]), [1]);
}

/// The answers about a function are kept with the image.
#[test]
fn an_earlier_plan_of_the_same_image_keeps_its_answer() {
    let (now, before) = (AnalysisProfile::Current, AnalysisProfile::PreOutputs025);
    assert_eq!(ends(&CALLED_LAST, &[before, now, before]), [0, 1, 0]);
    assert_eq!(ends(&CALLED_LAST, &[now, before, now]), [1, 0, 1]);
}

/// No table says whether 32-bit code catches what it calls raises, so code
/// behind the call of such a function is taken to run.
#[test]
fn code_behind_the_call_of_such_a_function_is_kept() {
    for name in ["ExitProcess", "_CxxThrowException"] {
        let functions: [&[Op]; 2] = [&[Call(1), RET], &[PUSH, Through(name), RET]];
        assert!(returns(&functions, AnalysisProfile::Current), "{name}");
    }
}

/// `longjmp` leaves its two arguments on the stack. A path that goes on
/// behind it meets the other one with the stack eight bytes lower, and what
/// the function leaves of the stack is not known.
#[test]
fn a_callee_that_may_jump_away_leaves_a_known_stack() {
    let functions: [&[Op]; 2] = [
        &[PUSH, Call(1), Bytes(&[0x59]), RET],
        &[
            // mov eax, [esp+4]; test eax, eax; je +9; push 1; push eax
            Bytes(&[0x8b, 0x44, 0x24, 0x04, 0x85, 0xc0, 0x74, 0x09]),
            PUSH,
            Bytes(&[0x50]),
            Through("longjmp"),
            RET,
        ],
    ];
    let (image, at) = program(&functions);
    let pops = |profile| {
        let summaries = callee_summaries(&graph(&image, at[0], profile));
        summaries[&at[1]].pops.clone()
    };
    assert_eq!(pops(AnalysisProfile::Current), Ok(0));
    // The answers of one image are kept apart.
    let before = pops(AnalysisProfile::PreOutputs025);
    assert_eq!(before, Err("join".to_owned()));
    assert_eq!(pops(AnalysisProfile::Current), Ok(0));
}

#[test]
fn static_cxx_throw_exception_and_returnless_wrapper_end_caller_path() {
    let k32 = Library {
        name: "KERNEL32.dll".to_owned(),
        delay: false,
        imports: vec![Import::Name("RaiseException".to_owned())],
    };
    let places = vec![(Body::Call, 0); 3];
    let mut made = fixture::image(false, &[k32], &places);
    let raise_slot = (made.slots[0] as u32).to_le_bytes();
    let at0 = made.functions[0];
    let at1 = made.functions[1];
    let at2 = made.functions[2];
    // Place the 8-byte MSVC C++ non-continuable exception record template inside fn2's slot after `ret 8`.
    let template_va = (at2 + 16) as u32;
    let write_fn = |bytes: &mut [u8], at: u64, code: &[u8]| {
        let off = (at - made.base - 0x1000) as usize + 0x400;
        bytes[off..off + 32].fill(0xcc);
        bytes[off..off + code.len()].copy_from_slice(code);
    };
    // fn2 (static _CxxThrowException): mov esi, template_va; call [RaiseException]; ret 8
    let mut fn2 = vec![0xbe];
    fn2.extend_from_slice(&template_va.to_le_bytes());
    fn2.extend_from_slice(&[0xff, 0x15]);
    fn2.extend_from_slice(&raise_slot);
    fn2.extend_from_slice(&[0xc2, 0x08, 0x00]);
    write_fn(&mut made.bytes, at2, &fn2);
    let template_off = (at2 + 16 - made.base - 0x1000) as usize + 0x400;
    made.bytes[template_off..template_off + 8]
        .copy_from_slice(&[0x63, 0x73, 0x6d, 0xe0, 0x01, 0x00, 0x00, 0x00]);

    // fn1 (std::_Xlength_error): call fn2; int 3 (no ret!)
    let rel12 = at2.wrapping_sub(at1 + 5) as u32;
    let mut fn1 = vec![0xe8];
    fn1.extend_from_slice(&rel12.to_le_bytes());
    fn1.push(0xcc);
    write_fn(&mut made.bytes, at1, &fn1);

    // fn0 (caller): call fn1; ret
    let rel01 = at1.wrapping_sub(at0 + 5) as u32;
    let mut fn0 = vec![0xe8];
    fn0.extend_from_slice(&rel01.to_le_bytes());
    fn0.push(0xc3);
    write_fn(&mut made.bytes, at0, &fn0);

    let image = Image::open_snapshot_bytes("cxx_throw.exe".as_ref(), made.bytes.into()).unwrap();
    let g1 = graph(&image, at1, AnalysisProfile::Current);
    assert_eq!(
        g1.noreturn_calls(),
        vec![at1],
        "fn1 should cut call to fn2: {:?}",
        g1.warnings
    );
    let g0 = graph(&image, at0, AnalysisProfile::Current);
    assert_eq!(
        g0.noreturn_calls(),
        vec![at0],
        "fn0 should cut call to fn1: {:?}",
        g0.warnings
    );
}
