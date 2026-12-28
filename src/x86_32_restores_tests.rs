//! The depth of a callee behind a call through a pointer, from the pops that
//! give the caller its registers back.

use super::*;
use crate::decompile::DecompilationStatus;
use crate::decompile::pipeline::{Context, run};

const START: u64 = 0x401000;
/// call dword ptr [eax]: whether it removes its arguments is not known.
const CALL: [u8; 2] = [0xff, 0x10];

/// Code with `CALL` in the place of each 0xcc.
fn code(bytes: &[u8]) -> Vec<u8> {
    let bytes = bytes.iter().flat_map(|byte| match byte {
        0xcc => CALL.to_vec(),
        _ => vec![*byte],
    });
    bytes.collect()
}

/// The code of a block and the numbers of its successors.
type Part<'a> = (&'a [u8], &'a [usize]);

/// Blocks one behind the other, each with the numbers of its successors.
fn blocks(parts: &[Part]) -> FunctionGraph {
    let codes: Vec<Vec<u8>> = parts.iter().map(|(bytes, _)| code(bytes)).collect();
    let mut starts = vec![START];
    for code in &codes {
        starts.push(starts[starts.len() - 1] + code.len() as u64);
    }
    let made = codes.iter().zip(parts).enumerate();
    graph(
        made.map(|(number, (code, (_, next)))| {
            let next: Vec<u64> = next.iter().map(|&next| starts[next]).collect();
            block(starts[number], code, &next)
        })
        .collect(),
    )
}

fn depth(graph: &FunctionGraph) -> CalleeStack {
    summary_of(graph, &[(0x402000, pops(4))])
}

const NOT_KNOWN: &str = "depth-unknown";

#[test]
fn the_last_pop_of_a_saved_register_tells_the_depth() {
    for (name, bytes, removed) in [
        (
            "push esi; mov esi, [ecx]; push 1; call; mov eax, esi; pop esi; ret 4",
            &[
                0x56, 0x8b, 0x31, 0x6a, 1, 0xcc, 0x8b, 0xc6, 0x5e, 0xc2, 4, 0,
            ][..],
            4,
        ),
        (
            "two registers behind two calls",
            &[0x56, 0x57, 0xcc, 0xcc, 0x5f, 0x5e, 0xc3],
            0,
        ),
        (
            "with a frame pointer: push ebp; mov ebp, esp; push ebx; call; pop ebx; pop ebp; ret 8",
            &[0x55, 0x8b, 0xec, 0x53, 0xcc, 0x5b, 0x5d, 0xc2, 8, 0],
            8,
        ),
        (
            "a pop ecx in front, which takes the argument away",
            &[0x56, 0x6a, 1, 0xcc, 0x59, 0x5e, 0xc3],
            0,
        ),
        (
            "the call removes one of two: only the pop knows",
            &[0x56, 0x6a, 1, 0x6a, 2, 0xcc, 0x59, 0x5e, 0xc3],
            0,
        ),
        (
            "push esi; mov esi, 1; push esi; call; pop ecx; pop esi; ret",
            &[0x56, 0xbe, 1, 0, 0, 0, 0x56, 0xcc, 0x59, 0x5e, 0xc3],
            0,
        ),
        (
            "push 5; pop esi between the save and the restore",
            &[0x56, 0xcc, 0x6a, 5, 0x5e, 0xcc, 0x5e, 0xc3],
            0,
        ),
        (
            "stores beside the word: mov [esp+4], eax; mov [ecx], eax",
            &[
                0x56, 0x83, 0xec, 8, 0x89, 0x44, 0x24, 4, 0x89, 0x01, 0xcc, 0x83, 0xc4, 8, 0x5e,
                0xc3,
            ],
            0,
        ),
        (
            "mov edi, edi; push edi; xor edi, edi; call; pop edi; ret",
            &[0x8b, 0xff, 0x57, 0x33, 0xff, 0xcc, 0x5f, 0xc3],
            0,
        ),
        (
            "push ebp; mov ebp, esp; leave; push ebp; call; pop ebp; ret",
            &[0x55, 0x8b, 0xec, 0xc9, 0x55, 0xcc, 0x5d, 0xc3],
            0,
        ),
        (
            "lea eax, [esp]; call; mov [eax], ecx: EAX is what the callee returned",
            &[0x56, 0x8d, 0x04, 0x24, 0xcc, 0x89, 0x08, 0x5e, 0xc3],
            0,
        ),
        (
            "push esi; call; pop esi; jmp f, which removes 4",
            &[0x56, 0xcc, 0x5e, 0xe9, 0xf7, 0x0f, 0, 0],
            4,
        ),
    ] {
        let graph = blocks(&[(bytes, &[])]);
        let summary = depth(&graph);
        assert_eq!(summary.pops, Ok(removed), "{name}");
        assert!(summary.restored, "{name}");
        // The words name the first of the other registers and not the set.
        assert_eq!(summary.other.is_some(), summary.others != 0, "{name}");
        let stored = CalleeStack {
            others: 0,
            ..summary.clone()
        };
        assert_eq!(CalleeStack::parse(&summary.words()), Some(stored), "{name}");
        // What a plan made before 0.2.5 says does not change.
        let before = summary_under(ReadRule::Before025, &graph, &[(0x402000, pops(4))]);
        assert_eq!(before.pops, Err(NOT_KNOWN.to_owned()), "{name}");
        assert!(!before.restored, "{name}");
    }
}

#[test]
fn a_word_that_may_have_changed_tells_nothing() {
    for (name, bytes) in [
        ("saved twice", &[0x56, 0x56, 0xcc, 0x59, 0x5e, 0xc3][..]),
        (
            "copied: mov eax, esi; push eax",
            &[0x56, 0x8b, 0xc6, 0x50, 0xcc, 0x59, 0x5e, 0xc3],
        ),
        (
            "stored again: sub esp, 4; mov [esp], esi",
            &[
                0x56, 0x83, 0xec, 4, 0x89, 0x34, 0x24, 0xcc, 0x83, 0xc4, 4, 0x5e, 0xc3,
            ],
        ),
        (
            "written behind the pop",
            &[0x56, 0xcc, 0x5e, 0xbe, 1, 0, 0, 0, 0xc3],
        ),
        ("never saved", &[0x33, 0xf6, 0xcc, 0x5e, 0xc3]),
        (
            "overwritten: mov [esp], eax",
            &[0x56, 0x89, 0x04, 0x24, 0xcc, 0x5e, 0xc3],
        ),
        (
            "one byte of it: mov [esp+3], al",
            &[0x56, 0x88, 0x44, 0x24, 3, 0xcc, 0x5e, 0xc3],
        ),
        (
            "an index: mov [esp+ecx*4], eax",
            &[0x56, 0x89, 0x04, 0x8c, 0xcc, 0x5e, 0xc3],
        ),
        (
            "the stack pointer behind the call: mov [esp], eax",
            &[0x56, 0xcc, 0x89, 0x04, 0x24, 0xcc, 0x5e, 0xc3],
        ),
        (
            "lea edx, [esp]; mov [edx], eax",
            &[0x56, 0x8d, 0x14, 0x24, 0x89, 0x02, 0xcc, 0x5e, 0xc3],
        ),
        (
            "sub esp, 8; mov edi, esp; rep stosd",
            &[
                0x56, 0x83, 0xec, 8, 0x8b, 0xfc, 0xf3, 0xab, 0xcc, 0x83, 0xc4, 8, 0x5e, 0xc3,
            ],
        ),
        (
            "overwritten and saved again",
            &[0x56, 0x89, 0x04, 0x24, 0x56, 0xcc, 0x5e, 0x59, 0xc3],
        ),
        (
            "the pops in the wrong order",
            &[0x56, 0x57, 0xcc, 0x5e, 0x5f, 0xc3],
        ),
        // push esi; call; pop esi; push 0; ret. The pop is right, the return
        // is not.
        ("a word too many", &[0x56, 0xcc, 0x5e, 0x6a, 0, 0xc3]),
    ] {
        let summary = depth(&blocks(&[(bytes, &[])]));
        assert_eq!(summary.pops, Err(NOT_KNOWN.to_owned()), "{name}");
        assert!(!summary.restored, "{name}");
    }
}

#[test]
fn every_path_to_the_pop_has_to_save_the_register_in_one_place() {
    // test eax, eax; je
    let choice: &[u8] = &[0x85, 0xc0, 0x74, 0];
    let restore: &[u8] = &[0xcc, 0x5e, 0xc3];
    let push_esi: &[u8] = &[0x56];
    let not_known = || Err(NOT_KNOWN.to_owned());
    let cases: [(&str, &[Part], Result<u16, String>); 4] = [
        (
            "one word on both paths",
            &[
                (choice, &[1, 2]),
                // push esi; mov esi, 1; jmp
                (&[0x56, 0xbe, 1, 0, 0, 0, 0xeb, 0], &[3]),
                (push_esi, &[3]),
                (restore, &[]),
            ],
            Ok(0),
        ),
        (
            "saved on one of them",
            &[
                (choice, &[1, 2]),
                (push_esi, &[3]),
                (&[0x51], &[3]),
                (restore, &[]),
            ],
            not_known(),
        ),
        (
            "saved and restored on one of them",
            &[
                (choice, &[1, 2]),
                (&[0x56, 0xcc, 0x5e], &[2]),
                (&[0xc2, 4, 0], &[]),
            ],
            Ok(4),
        ),
        (
            "written behind the pop on one of them",
            &[
                (&[0x56, 0xcc, 0x5e, 0x85, 0xc0, 0x74, 0], &[1, 2]),
                (&[0xbe, 1, 0, 0, 0], &[2]),
                (&[0xc3], &[]),
            ],
            not_known(),
        ),
    ];
    for (name, parts, removed) in cases {
        assert_eq!(depth(&blocks(parts)).pops, removed, "{name}");
    }
}

/// What a callee reads through a stack pointer that is not known has no place.
/// Then only the caller's cleanup says how many words a plain return leaves.
#[test]
fn a_restored_depth_does_not_count_the_words_of_a_plain_return() {
    // push esi; mov esi, [esp+8]; call [esi]; pop esi; ret
    let read_before = depth(&blocks(&[(
        &[0x56, 0x8b, 0x74, 0x24, 8, 0xff, 0x16, 0x5e, 0xc3],
        &[],
    )]));
    // push esi; mov esi, 0x403000; call [esi]; mov ecx, [esp+8]; pop esi; ret
    let read_behind = depth(&blocks(&[(
        &[
            0x56, 0xbe, 0, 0x30, 0x40, 0, 0xff, 0x16, 0x8b, 0x4c, 0x24, 8, 0x5e, 0xc3,
        ],
        &[],
    )]));
    assert_eq!((read_before.reads, read_before.escapes), (Some(1), false));
    assert_eq!((read_behind.reads, read_behind.escapes), (Some(0), true));
    let words_of = |callee: &CalleeStack, code: &[u8]| {
        let mut caller = graph(vec![block(START, code, &[])]);
        warn(&mut caller, 0x402000, callee);
        let output = run(&caller, &Context::current());
        let effects = effects_of(&output.ir.blocks, START + 2);
        let Effect::AbiCall {
            convention: CallConvention::I386(call),
            ..
        } = effects[0]
        else {
            panic!("unexpected effects: {effects:?}");
        };
        assert_eq!((call.basis, call.callee_pops), (I386Basis::CalleeCode, 0));
        (call.stack_words, output.decompilation.status)
    };
    // push 7; call f; add esp, 4; ret
    let cleanup = [0x6a, 7, 0xe8, 0xf9, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc3];
    // push 7; call f; mov ecx, eax; add esp, 4; ret
    let later = [
        0x6a, 7, 0xe8, 0xf9, 0x0f, 0, 0, 0x8b, 0xc8, 0x83, 0xc4, 4, 0xc3,
    ];
    let complete = DecompilationStatus::Complete;
    assert_eq!(words_of(&read_before, &cleanup), (Some(1), complete));
    assert_eq!(words_of(&read_before, &later), (Some(1), complete));
    assert_eq!(words_of(&read_behind, &cleanup), (Some(1), complete));
    assert_eq!(words_of(&read_behind, &later), (Some(1), complete));
}
