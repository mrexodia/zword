use std::collections::BTreeSet;

use super::{Declared, HandedOn, Leaves, Results, declared};
use crate::analysis::FunctionGraph;
use crate::decompile::protos::{Family, lookup};
use crate::x86_32_abi::tests::{block, graph};

/// The callee of `call`/`jump`.
const CALLEE: u64 = 0x402000;
/// The stack cookie check.
const CHECK: u64 = 0x403000;

/// `call to` or `jmp to`, at `at`.
fn branch(opcode: u8, at: u64, to: u64) -> Vec<u8> {
    let distance = (to as u32).wrapping_sub(at as u32 + 5);
    [&[opcode][..], &distance.to_le_bytes()].concat()
}

fn straight(code: &[u8]) -> FunctionGraph {
    graph(vec![block(0x401000, code, &[])])
}

/// What `graph` leaves when `CALLEE` leaves `callee`.
fn read(graph: &FunctionGraph, callee: Option<Leaves>) -> Results {
    Results::of(
        graph,
        &mut |_, instruction| match instruction.near_branch_target() {
            CALLEE => callee,
            CHECK => Some(Leaves::Kept),
            _ => None,
        },
    )
}

/// `mov edx, [esp+8]`, `mov eax, [esp+4]`, `ret`.
const HIGH: [u8; 4] = [0x8b, 0x54, 0x24, 0x08];
const LOW: [u8; 4] = [0x8b, 0x44, 0x24, 0x04];
const RET: [u8; 1] = [0xc3];
/// `mov eax, [esp+4]; cdq; ret`.
const PAIR_IN_EAX: [u8; 6] = [0x8b, 0x44, 0x24, 0x04, 0x99, 0xc3];

#[test]
fn edx_written_for_the_caller_is_the_high_half_of_the_result() {
    for (code, last) in [
        ([&HIGH[..], &LOW, &RET].concat(), 0x401008),
        // mov eax, [esp+4]; cdq; ret
        ([&LOW[..], &[0x99], &RET].concat(), 0x401005),
        // mov eax, [esp+4]; mul dword [esp+8]; ret
        (
            [&LOW[..], &[0xf7, 0x64, 0x24, 0x08], &RET].concat(),
            0x401008,
        ),
    ] {
        let results = read(&straight(&code), None);
        assert_eq!(results.leaves, Some(Leaves::Pair), "{code:02x?}");
        assert_eq!(results.second, BTreeSet::from([last]), "{code:02x?}");
        assert_eq!(results.returns, results.second, "{code:02x?}");
    }
}

#[test]
fn edx_the_function_needed_itself_is_no_result() {
    for code in [
        // mov edx, [esp+4]; mov eax, [edx]; ret
        &[0x8b, 0x54, 0x24, 0x04, 0x8b, 0x02, 0xc3][..],
        // sub edx, ecx; sete al; ret: written for the flags
        &[0x2b, 0xd1, 0x0f, 0x94, 0xc0, 0xc3],
        // mov eax, [esp+4]; xor edx, edx; div dword [esp+8]; ret: a remainder
        &[
            0x8b, 0x44, 0x24, 0x04, 0x33, 0xd2, 0xf7, 0x74, 0x24, 0x08, 0xc3,
        ],
        // mov eax, [esp+4]; imul edx, eax, 3; ret
        &[0x8b, 0x44, 0x24, 0x04, 0x6b, 0xd0, 0x03, 0xc3],
        // mov dl, 1; mov eax, [esp+4]; ret: a byte of it
        &[0xb2, 0x01, 0x8b, 0x44, 0x24, 0x04, 0xc3],
        // mov eax, [esp+4]; ret: never written
        &[0x8b, 0x44, 0x24, 0x04, 0xc3],
    ] {
        let results = read(&straight(code), None);
        assert_eq!(results.leaves, None, "{code:02x?}");
        assert!(results.second.is_empty(), "{code:02x?}");
    }
}

/// `test ecx, ecx; je L; first; ret; L: second`.
fn two_ways(first: &[u8], second: &[u8]) -> FunctionGraph {
    let first = [first, &RET].concat();
    let next = 0x401004;
    let last = next + first.len() as u64;
    graph(vec![
        block(
            0x401000,
            &[0x85, 0xc9, 0x74, first.len() as u8],
            &[next, last],
        ),
        block(next, &first, &[]),
        block(last, second, &[]),
    ])
}

#[test]
fn a_function_returns_64_bits_when_every_return_leaves_them() {
    let pair = [&HIGH[..], &LOW].concat();
    let both = read(&two_ways(&pair, &[&pair[..], &RET].concat()), None);
    assert_eq!(both.leaves, Some(Leaves::Pair));
    assert_eq!(both.second.len(), 2);

    // One return with EAX alone: the other's value is still named.
    let one = read(&two_ways(&pair, &[&LOW[..], &RET].concat()), None);
    assert_eq!(one.leaves, None);
    assert_eq!(one.second, BTreeSet::from([0x40100c]));
    assert_eq!(one.returns.len(), 2);
}

#[test]
fn a_function_that_only_hands_on_64_bits_may_cut_them() {
    let call = [branch(0xe8, 0x401000, CALLEE), RET.to_vec()].concat();
    let jump = branch(0xe9, 0x401000, CALLEE);
    for (code, is_jump) in [(call, false), (jump, true)] {
        let results = read(&straight(&code), Some(Leaves::Pair));
        assert_eq!(results.leaves, Some(Leaves::PairMaybe));
        assert!(results.second.is_empty());
        let handed = HandedOn {
            address: 0x401000,
            leaves: Leaves::Pair,
            jump: is_jump,
        };
        assert_eq!(results.handed_on, [handed]);
        // Nothing is known of the callee.
        assert_eq!(read(&straight(&code), None).leaves, None);
        assert!(read(&straight(&code), None).handed_on.is_empty());
    }
}

/// One return with a value of the function and one with a callee's are
/// 64 bits when the callee's are.
#[test]
fn an_own_value_beside_a_callees_proves_the_callees_handed_on() {
    let pair = [&HIGH[..], &LOW].concat();
    let at = 0x401004 + pair.len() as u64 + 1;
    let graph = two_ways(&pair, &branch(0xe9, at, CALLEE));
    assert_eq!(read(&graph, Some(Leaves::Pair)).leaves, Some(Leaves::Pair));
    for unsure in [Leaves::PairMaybe, Leaves::Kept] {
        assert_ne!(read(&graph, Some(unsure)).leaves, Some(Leaves::Pair));
    }
}

#[test]
fn the_cookie_check_keeps_edx_and_another_call_does_not() {
    let pair = [&HIGH[..], &LOW].concat();
    let with = |callee| {
        let call = branch(0xe8, 0x401000 + pair.len() as u64, callee);
        read(&straight(&[&pair[..], &call, &RET].concat()), None)
    };
    let kept = with(CHECK);
    assert_eq!((kept.leaves, kept.past_kept), (Some(Leaves::Pair), true));
    let lost = with(CALLEE);
    assert_eq!((lost.leaves, lost.past_kept), (None, false));
    let without = read(&straight(&[&pair[..], &RET].concat()), None);
    assert!(!without.past_kept);
}

#[test]
fn a_value_left_on_the_x87_stack_is_the_result() {
    // fld qword [esp+4]; ret
    let own = read(&straight(&[0xdd, 0x44, 0x24, 0x04, 0xc3]), None);
    assert_eq!(own.leaves, Some(Leaves::St0));
    assert_eq!(own.floating, BTreeSet::from([0x401004]));
    // fld qword [esp+4]; fstp qword [esp+4]; ret
    let stored = [0xdd, 0x44, 0x24, 0x04, 0xdd, 0x5c, 0x24, 0x04, 0xc3];
    assert_eq!(read(&straight(&stored), None).leaves, None);
}

#[test]
fn what_a_callee_leaves_in_st0_is_handed_on_unless_it_is_taken_off() {
    let call = branch(0xe8, 0x401000, CALLEE);
    let handed = read(&straight(&[&call[..], &RET].concat()), Some(Leaves::St0));
    assert_eq!(handed.leaves, Some(Leaves::St0));
    assert!(handed.floating.is_empty());
    assert_eq!(handed.handed_on.len(), 1);
    // call CALLEE; fstp st(0); ret
    let dropped = [&call[..], &[0xdd, 0xd8], &RET].concat();
    let dropped = read(&straight(&dropped), Some(Leaves::St0));
    assert_eq!((dropped.leaves, dropped.handed_on.len()), (None, 0));
}

#[test]
fn xmm0_written_for_the_caller_is_the_result() {
    // movsd xmm0, [esp+4]
    let load = [0xf2, 0x0f, 0x10, 0x44, 0x24, 0x04];
    let results = read(&straight(&[&load[..], &RET].concat()), None);
    assert_eq!(results.leaves, Some(Leaves::Xmm0));
    assert_eq!(results.floating, BTreeSet::from([0x401000]));
    // movsd xmm0, [esp+4]; movsd [esp+4], xmm0; ret
    let copied = [&load[..], &[0xf2, 0x0f, 0x11, 0x44, 0x24, 0x04], &RET].concat();
    assert_eq!(read(&straight(&copied), None).leaves, None);
    // xorps xmm0, xmm0 on one of two ways
    let one = read(&two_ways(&[0x0f, 0x57, 0xc0], &RET), None);
    assert_eq!(one.leaves, None);
    assert!(one.floating.is_empty());
}

#[test]
fn arithmetic_on_one_path_leaves_the_result_in_xmm0() {
    // cvtsi2sd xmm0, ecx; test edx, edx; je L; more; L: ret
    let of = |more: &[u8]| {
        let last = 0x401008 + more.len() as u64;
        let first = [0xf2, 0x0f, 0x2a, 0xc1, 0x85, 0xd2, 0x74, more.len() as u8];
        read(
            &graph(vec![
                block(0x401000, &first, &[0x401008, last]),
                block(0x401008, more, &[last]),
                block(last, &RET, &[]),
            ]),
            None,
        )
    };
    // addsd xmm0, xmm1
    let add = [0xf2, 0x0f, 0x58, 0xc1];
    let results = of(&add);
    assert_eq!(results.leaves, Some(Leaves::Xmm0));
    assert_eq!(results.floating, BTreeSet::from([0x401000, 0x401008]));
    // movsd [esp+4], xmm0: the function needed the value, or the sum, itself.
    let store = [0xf2, 0x0f, 0x11, 0x44, 0x24, 0x04];
    assert_eq!(of(&store).leaves, None);
    assert_eq!(of(&[&add[..], &store].concat()).leaves, None);
}

#[test]
fn a_compared_value_is_a_result_beside_one_for_the_caller_alone() {
    // movss xmm0, [ecx]
    const LOAD: [u8; 4] = [0xf3, 0x0f, 0x10, 0x01];
    // movss xmm0, [ecx]; comiss xmm1, xmm0; jae L; other; L: ret
    let of = |other: &[u8]| {
        let last = 0x401009 + other.len() as u64;
        let compare = [0x0f, 0x2f, 0xc8, 0x73, other.len() as u8];
        read(
            &graph(vec![
                block(0x401000, &[&LOAD[..], &compare].concat(), &[0x401009, last]),
                block(0x401009, other, &[last]),
                block(last, &RET, &[]),
            ]),
            None,
        )
    };
    let results = of(&LOAD);
    assert_eq!(results.leaves, Some(Leaves::Xmm0));
    assert_eq!(results.floating, BTreeSet::from([0x401000, 0x401009]));
    // mov al, 1: the comparison is all the value is loaded for.
    let compared = of(&[0xb0, 0x01]);
    assert_eq!(compared.leaves, None);
    assert!(compared.floating.is_empty());
    // movss xmm0, [ecx]; movss [ecx], xmm0: the other one has a use as well.
    let stored = [&LOAD[..], &[0xf3, 0x0f, 0x11, 0x01]].concat();
    assert_eq!(of(&stored).leaves, None);
}

#[test]
fn a_declaration_says_where_the_result_is() {
    let of = |name: &str| {
        let found = lookup(Family::Windows, Some("msvcrt.dll"), name);
        declared(found.expect(name).prototype.return_type())
    };
    // `_o_`: the private names of the runtime library's exports.
    for name in ["atof", "strtod", "_wtof", "difftime", "_o_floor", "_o_ceil"] {
        assert_eq!(of(name), Declared::Leaves(Leaves::St0), "{name}");
    }
    for name in ["_atoi64", "_wcstoui64", "_o__wcstoui64", "div", "ldiv"] {
        assert_eq!(of(name), Declared::Leaves(Leaves::Pair), "{name}");
    }
    // The headers give `time_t` 64 bits; msvcrt.dll of 32 bits returns 32.
    for name in ["atoi", "free", "toupper", "time", "mktime"] {
        assert_eq!(of(name), Declared::Word, "{name}");
    }
    assert_eq!(of("lldiv"), Declared::Structure);
}

/// The XMM registers in which a function takes a value.
fn taken(graph: &FunctionGraph) -> u8 {
    let kept = |to| (to == CHECK).then_some(Leaves::Kept);
    Results::of_callee(graph, &mut |_, instruction| {
        kept(instruction.near_branch_target())
    })
    .1
}

#[test]
fn a_function_takes_a_value_in_the_xmm_registers_it_reads_first() {
    let after_a_call = |to| {
        // movss [ecx], xmm0; ret
        let store = [0xf3, 0x0f, 0x11, 0x01, 0xc3];
        [branch(0xe8, 0x401000, to), store.to_vec()].concat()
    };
    for (code, expected) in [
        // subss xmm0, xmm1; ret
        (&[0xf3, 0x0f, 0x5c, 0xc1, 0xc3][..], 0b11),
        // movss xmm0, xmm1; ret: the rest of XMM0 is no number
        (&[0xf3, 0x0f, 0x10, 0xc1, 0xc3], 0b10),
        // addsd xmm2, [esp+4]; ret
        (&[0xf2, 0x0f, 0x58, 0x54, 0x24, 0x04, 0xc3], 0b100),
        (&after_a_call(CHECK), 0b1),
        // movss xmm0, [esp+4]; addss xmm0, xmm0; ret
        (
            &[
                0xf3, 0x0f, 0x10, 0x44, 0x24, 0x04, 0xf3, 0x0f, 0x58, 0xc0, 0xc3,
            ],
            0,
        ),
        // xorps xmm1, xmm1; movss [ecx], xmm1; ret
        (&[0x0f, 0x57, 0xc9, 0xf3, 0x0f, 0x11, 0x09, 0xc3], 0),
        // cvtsi2sd xmm0, eax; ret
        (&[0xf2, 0x0f, 0x2a, 0xc0, 0xc3], 0),
        // vmovd xmm0, ecx; vpinsrd xmm0, xmm0, edx, 1; ret
        (
            &[
                0xc5, 0xf9, 0x6e, 0xc1, 0xc4, 0xe3, 0x79, 0x22, 0xc2, 0x01, 0xc3,
            ],
            0,
        ),
        // movaps [esp-16], xmm0; ret: a save
        (&[0x0f, 0x29, 0x44, 0x24, 0xf0, 0xc3], 0),
        // The callee may have written it.
        (&after_a_call(CALLEE), 0),
        (&PAIR_IN_EAX, 0),
    ] {
        assert_eq!(taken(&straight(code)), expected, "{code:02x?}");
    }
    // One of two ways writes the register before the other ends.
    let load = [0xf3, 0x0f, 0x10, 0x44, 0x24, 0x04];
    let store = [0xf3, 0x0f, 0x11, 0x01, 0xc3];
    assert_eq!(taken(&two_ways(&load, &store)), 0b1);
}

#[test]
fn the_words_of_the_evidence_read_back() {
    for leaves in [
        Leaves::Pair,
        Leaves::PairMaybe,
        Leaves::St0,
        Leaves::Xmm0,
        Leaves::Kept,
    ] {
        assert_eq!(Leaves::from_word(leaves.word()), Some(leaves));
    }
    assert_eq!(Leaves::from_word("eax"), None);
}

#[test]
fn st0_consumer_callee_clears_x87_stack_height() {
    // fldz; call CALLEE (st0-in, e.g. _ftol2_sse); ret -> net x87 height 0, NOT Leaves::St0.
    let rel = (CALLEE.wrapping_sub(0x401007) as u32).to_le_bytes();
    let code = [0xd9, 0xee, 0xe8, rel[0], rel[1], rel[2], rel[3], 0xc3];
    let graph = straight(&code);
    let (res, _) = Results::of_callee_with_st0(&graph, &mut |_, _| (None, 1));
    assert_eq!(res.leaves, None);
    assert!(res.floating.is_empty());
}

#[test]
fn pair_callee_followed_by_eax_only_transform_does_not_hand_on_edx() {
    // call CALLEE (Leaves::Pair); shr eax, 8; and eax, 0x3f; ret -> EDX is dead leftover.
    let rel = (CALLEE.wrapping_sub(0x401005) as u32).to_le_bytes();
    let code = [
        0xe8, rel[0], rel[1], rel[2], rel[3], 0xc1, 0xe8, 0x08, 0x83, 0xe0, 0x3f, 0xc3,
    ];
    let graph = straight(&code);
    let res = Results::of(&graph, &mut |_, _| Some(Leaves::Pair));
    assert_eq!(res.leaves, None);
    assert!(res.handed_on.is_empty(), "{:?}", res.handed_on);
}
