use super::*;
use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence};

/// The flow name the graph analysis gives an instruction.
fn flow(instruction: &Instruction) -> &'static str {
    match instruction.flow_control() {
        FlowControl::Next => "next",
        FlowControl::Call => "call",
        FlowControl::IndirectCall => "indirect_call",
        FlowControl::Return => "return",
        FlowControl::UnconditionalBranch => "branch",
        FlowControl::IndirectBranch => "indirect_branch",
        FlowControl::ConditionalBranch => "conditional_branch",
        _ => "interrupt",
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// One block of 32-bit code at `start`, decoded instruction by instruction.
pub(crate) fn block(start: u64, code: &[u8], successors: &[u64]) -> Block {
    let mut decoder = Decoder::with_ip(32, code, start, DecoderOptions::NONE);
    let mut instructions = Vec::new();
    while decoder.can_decode() {
        let position = decoder.position();
        let instruction = decoder.decode();
        assert!(
            !instruction.is_invalid(),
            "invalid code at 0x{:x}",
            instruction.ip()
        );
        let bytes = &code[position..position + instruction.len()];
        let mut targets = Vec::new();
        if matches!(
            instruction.flow_control(),
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) && instruction.op0_kind() == OpKind::NearBranch32
        {
            targets.push(instruction.near_branch_target());
        }
        instructions.push(InstructionRecord {
            address: instruction.ip(),
            size: instruction.len() as u32,
            bytes: crate::analysis::RecordBytes::from_hex(&hex(bytes)).unwrap(),
            text: instruction.to_string(),
            flow: flow(&instruction).into(),
            successors: targets.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        });
    }
    Block {
        start,
        instructions,
        successors: successors.into(),
    }
}

/// A complete PE i386 graph of `blocks`, entered at the first.
pub(crate) fn graph(blocks: Vec<Block>) -> FunctionGraph {
    let instruction_count = blocks.iter().map(|block| block.instructions.len()).sum();
    FunctionGraph {
        schema_version: 1,
        stage: "reachable_disassembly".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: blocks[0].start,
        limits: Limits {
            max_instructions: 512,
            max_blocks: 64,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count,
        blocks,
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    }
}

fn summary_of(graph: &FunctionGraph, nested: &[(u64, CalleeStack)]) -> CalleeStack {
    summary_under(ReadRule::Outputs025, graph, nested)
}

fn summary_under(
    rule: ReadRule,
    graph: &FunctionGraph,
    nested: &[(u64, CalleeStack)],
) -> CalleeStack {
    summarize_graph(rule, graph, &|_| false, &|_| None, &mut |address| {
        nested
            .iter()
            .find(|(known, _)| *known == address)
            .map(|(_, summary)| summary.clone())
            .unwrap_or_else(|| CalleeStack {
                pops: Err("depth".to_owned()),
                ..CalleeStack::default()
            })
    })
}

pub(crate) fn pops(bytes: u16) -> CalleeStack {
    CalleeStack {
        pops: Ok(bytes),
        ..CalleeStack::default()
    }
}

/// An import that removes `bytes` of arguments. Nothing else is known of it.
fn removing(bytes: u16) -> ImportEvidence {
    ImportEvidence {
        kind: I386Kind::Stdcall,
        pops: bytes,
        words: None,
        basis: I386Basis::Decoration,
        registers: 0,
        reads: 0,
    }
}

#[test]
fn a_frame_pointer_callee_pops_what_its_return_says() {
    // push ebp; mov ebp, esp; mov eax, [ebp+8]; add eax, [ebp+0Ch];
    // pop ebp; ret 8
    let callee = graph(vec![block(
        0x401000,
        &[
            0x55, 0x8b, 0xec, 0x8b, 0x45, 0x08, 0x03, 0x45, 0x0c, 0x5d, 0xc2, 0x08, 0x00,
        ],
        &[],
    )]);
    let summary = summary_of(&callee, &[]);
    assert_eq!(summary.pops, Ok(8));
    assert_eq!(summary.stack_read, 8);
    assert!(!summary.ecx && !summary.edx && summary.other.is_none() && !summary.escapes);
    // The words round-trip through the graph warning.
    assert_eq!(CalleeStack::parse(&summary.words()), Some(summary));
}

#[test]
fn ecx_and_edx_read_at_entry_are_register_arguments() {
    // mov eax, [ecx+4]; ret 4
    let thiscall = graph(vec![block(
        0x401000,
        &[0x8b, 0x41, 0x04, 0xc2, 0x04, 0x00],
        &[],
    )]);
    let summary = summary_of(&thiscall, &[]);
    assert_eq!(summary.pops, Ok(4));
    assert!(summary.ecx && !summary.edx);
    // lea eax, [ecx+edx]; ret
    let fastcall = graph(vec![block(0x401000, &[0x8d, 0x04, 0x11, 0xc3], &[])]);
    let summary = summary_of(&fastcall, &[]);
    assert_eq!(summary.pops, Ok(0));
    assert!(summary.ecx && summary.edx);
    // push ecx (room for a local); mov eax, [esp+8]; mov [esp], eax;
    // pop eax; ret: ECX's value is never used.
    let local = graph(vec![block(
        0x401000,
        &[0x51, 0x8b, 0x44, 0x24, 0x08, 0x89, 0x04, 0x24, 0x58, 0xc3],
        &[],
    )]);
    let summary = summary_of(&local, &[]);
    assert_eq!(summary.pops, Ok(0));
    assert!(!summary.ecx);
    assert_eq!(summary.stack_read, 4);
    // xor ecx, ecx; mov eax, esi; ret: ESI is read at entry.
    let custom = graph(vec![block(0x401000, &[0x33, 0xc9, 0x8b, 0xc6, 0xc3], &[])]);
    let summary = summary_of(&custom, &[]);
    assert!(!summary.ecx);
    assert_eq!(summary.other, Some("esi"));
}

#[test]
fn an_unbalanced_or_unknown_stack_leaves_the_pops_unknown() {
    // sub esp, 4; ret
    let unbalanced = graph(vec![block(0x401000, &[0x83, 0xec, 0x04, 0xc3], &[])]);
    assert_eq!(
        summary_of(&unbalanced, &[]).pops,
        Err("unbalanced".to_owned())
    );
    // push 2; push 1; call 0x402000; ret: the nested callee decides.
    let code = [0x6a, 0x02, 0x6a, 0x01, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(
        caller.blocks[0].instructions[2].text, "call 00402000h",
        "the fixture calls 0x402000"
    );
    assert_eq!(summary_of(&caller, &[(0x402000, pops(8))]).pops, Ok(0));
    assert_eq!(
        summary_of(&caller, &[(0x402000, pops(0))]).pops,
        Err("unbalanced".to_owned())
    );
    assert_eq!(
        summary_of(&caller, &[]).pops,
        Err("depth-unknown".to_owned())
    );
    // A frame pointer restores the stack whatever the nested call did:
    // push ebp; mov ebp, esp; push 1; call 0x402000; mov esp, ebp;
    // pop ebp; ret 4
    let code = [
        0x55, 0x8b, 0xec, 0x6a, 0x01, 0xe8, 0xf6, 0x0f, 0x00, 0x00, 0x8b, 0xe5, 0x5d, 0xc2, 0x04,
        0x00,
    ];
    let framed = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(summary_of(&framed, &[]).pops, Ok(4));
    // Returns that disagree.
    // test ecx, ecx; jz L; ret 4; L: ret 8
    let mixed = graph(vec![
        block(0x401000, &[0x85, 0xc9, 0x74, 0x03], &[0x401004, 0x401007]),
        block(0x401004, &[0xc2, 0x04, 0x00], &[]),
        block(0x401007, &[0xc2, 0x08, 0x00], &[]),
    ]);
    assert_eq!(
        summary_of(&mixed, &[]).pops,
        Err("mixed-returns".to_owned())
    );
}

fn retry(graph: &FunctionGraph, nested: &[(u64, CalleeStack)]) -> Option<u16> {
    retry_summary(AnalysisProfile::I386CallerCleanup, graph, nested).inferred_pops
}

fn retry_summary(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    nested: &[(u64, CalleeStack)],
) -> CalleeStack {
    summarize_with_returns(
        profile,
        graph,
        &|_| false,
        &|_| None,
        &mut |target| {
            nested
                .iter()
                .find(|(address, _)| *address == target)
                .map(|(_, summary)| summary.clone())
                .unwrap_or_else(|| CalleeStack {
                    pops: Err("depth".to_owned()),
                    ..CalleeStack::default()
                })
        },
        &|_| false,
    )
}

#[test]
fn conditional_cleanup_stays_separate_from_proven_depth_and_propagates() {
    // mov eax,[esp+4]; call eax; ret 4
    let mut inner = graph(vec![block(
        0x402000,
        &[0x8b, 0x44, 0x24, 4, 0xff, 0xd0, 0xc2, 4, 0],
        &[],
    )]);
    inner.status = AnalysisStatus::Partial;
    inner
        .warnings
        .push("unresolved indirect call at 0x402004".into());
    let mut callee = summary_under(ReadRule::Before025, &inner, &[]);
    assert_eq!(callee.words(), ["unknown=depth-unknown", "args=4"]);
    callee.inferred_pops = retry(&inner, &[]);
    assert_eq!(callee.inferred_pops, Some(4));
    assert_eq!(CalleeStack::parse(&callee.words()), Some(callee.clone()));
    assert!(CalleeStack::parse(&["ret=4".into(), "unproven=4".into()]).is_none());

    // push 42; call 0x402000; ret 8. Only a conditional pop balances it.
    let outer = graph(vec![block(
        0x401000,
        &[0x6a, 42, 0xe8, 0xf9, 0x0f, 0, 0, 0xc2, 8, 0],
        &[],
    )]);
    let known = [(0x402000, callee)];
    let summary = summary_of(&outer, &known);
    assert_eq!(summary.pops, Err("depth-unknown".into()));
    assert_eq!(retry(&outer, &known), Some(8));
    assert_eq!(retry(&outer, &[]), None); // no evidence for the pushed word
    // A real frame restore already proves the position of the return slot.
    let frame = graph(vec![block(
        0x401000,
        &[0x55, 0x8b, 0xec, 0xff, 0xd2, 0xc9, 0xc2, 4, 0],
        &[],
    )]);
    let proven = summary_of(&frame, &[]);
    assert_eq!((proven.pops, proven.inferred_pops), (Ok(4), None));

    inner.warnings.push("block limit reached".into());
    assert_eq!(retry(&inner, &[]), None);
}

#[test]
fn an_unresolved_call_cannot_explain_away_a_bad_frame_or_a_tail_jump() {
    let bodies: &[&[u8]] = &[
        &[0x50, 0xff, 0xd2, 0xc2, 4, 0],             // push before call edx
        &[0xff, 0xd2, 0x50, 0xc2, 4, 0],             // push after it
        &[0xff, 0xd2, 0xff, 0x34, 0x24, 0xc2, 4, 0], // push [esp]
        &[0xff, 0xd2, 0x89, 0x04, 0x24, 0xc2, 4, 0], // overwrite [esp]
        // push ebp; mov ebp,esp; call edx; mov [ebp+4],eax; pop ebp; ret 4
        &[
            0x55, 0x8b, 0xec, 0xff, 0xd2, 0x89, 0x45, 4, 0x5d, 0xc2, 4, 0,
        ],
        &[0x60, 0xff, 0xd2, 0x61, 0xc3], // pushad; call edx; popad; ret
        // POPAD restores EBP, concealing a write to the return slot.
        &[
            0x55, 0x8b, 0xec, 0x60, 0xff, 0xd2, 0x61, 0x89, 0x45, 4, 0x5d, 0xc3,
        ],
        &[0xc8, 0, 0, 1, 0xff, 0xd2, 0xc9, 0xc3], // enter 0,1; call edx; leave
        &[0xff, 0xd2, 0x58, 0x50, 0xc3],          // pop the return address, push it back
        &[0xff, 0xd2, 0x83, 0xc4, 4, 0xc3],       // add esp,4
        &[0x8b, 0xe0, 0xff, 0xd2, 0xc3],          // mov esp,eax before
        &[0xff, 0xd2, 0x8b, 0xe0, 0xc3],          // mov esp,eax after
        &[0xff, 0xd2, 0x2b, 0xe0, 0xc3],          // sub esp,eax (alloca)
        &[0xff, 0xd2, 0x5c, 0xc3],                // pop esp
        &[0x55, 0x8b, 0xec, 0x66, 0xc9, 0xff, 0xd2, 0xc3], // leavew
        &[0x66, 0xc8, 0, 0, 0, 0x5d, 0xff, 0xd2, 0xc3], // enterw; pop ebp
        &[0xff, 0xd2, 0xc2, 2, 0],                // fractional word
        &[0xff, 0xd2, 0xc2, 4, 1],                // over the argument cap
        &[0xff, 0xd2, 0xcb],                      // far return
        &[0xff, 0xd2, 0xff, 0xe0],                // jmp eax
        &[0xff, 0xd2, 0xe9, 0xf9, 0x0f, 0, 0],    // jmp 0x402000
    ];
    for code in bodies {
        let body = graph(vec![block(0x401000, code, &[])]);
        assert_eq!(retry(&body, &[(0x402000, pops(4))]), None, "{code:02x?}");
    }
    // Even a tail import with a known cleanup supplies no return here.
    let tail = graph(vec![block(
        0x401000,
        &[0xff, 0xd2, 0xff, 0x25, 0, 0x20, 0x40, 0],
        &[],
    )]);
    assert_eq!(
        infer_return_pops(
            AnalysisProfile::I386CallerCleanup,
            &tail,
            &|_| true,
            &|_| Some(removing(4)),
            &mut |_| unreachable!()
        ),
        None
    );
}

#[test]
fn the_retry_needs_compatible_returns_and_balanced_paths_at_joins() {
    // call edx; jz L; ret; L: ret 4
    let mixed = graph(vec![
        block(0x401000, &[0xff, 0xd2, 0x74, 1], &[0x401004, 0x401005]),
        block(0x401004, &[0xc3], &[]),
        block(0x401005, &[0xc2, 4, 0], &[]),
    ]);
    assert_eq!(retry(&mixed, &[]), None);
    // The unknown ESP must not mask conflicting non-zero immediates.
    let mixed = graph(vec![
        block(0x401000, &[0xff, 0xd2, 0x74, 3], &[0x401004, 0x401007]),
        block(0x401004, &[0xc2, 4, 0], &[]),
        block(0x401007, &[0xc2, 8, 0], &[]),
    ]);
    assert_eq!(retry(&mixed, &[]), None);
    // One path calls edx. The other reaches the same ret 4 with either
    // the original ESP or a pushed word still in the way.
    for (op, expected) in [(0x90, Some(4)), (0x50, None)] {
        let joined = graph(vec![
            block(0x401000, &[0x74, 4], &[0x401002, 0x401006]),
            block(0x401002, &[0xff, 0xd2, 0xeb, 1], &[0x401007]),
            block(0x401006, &[op], &[0x401007]),
            block(0x401007, &[0xc2, 4, 0], &[]),
        ]);
        assert_eq!(retry(&joined, &[]), expected);
    }
}

#[test]
fn a_frame_restore_on_one_path_cannot_balance_the_other_path() {
    // The first arm restores ESP via EBP. The other has no frame, and
    // either returns normally after the unresolved call or leaves a push.
    for (last, expected) in [(0x90, Some(4)), (0x50, None)] {
        let callee = graph(vec![
            block(0x401000, &[0x74, 8], &[0x401002, 0x40100a]),
            block(
                0x401002,
                &[0x55, 0x8b, 0xec, 0xff, 0xd2, 0xc9, 0xeb, 3],
                &[0x40100d],
            ),
            block(0x40100a, &[0xff, 0xd2, last], &[0x40100d]),
            block(0x40100d, &[0xc2, 4, 0], &[]),
        ]);
        let summary = retry_summary(AnalysisProfile::I386CallerCleanup, &callee, &[]);
        assert_eq!(summary.pops, Err("depth-unknown".into()));
        assert_eq!(summary.inferred_pops, expected);
    }
}

#[test]
fn a_cycle_through_the_summary_cache_stops_at_the_unexamined_call() {
    use crate::sweep::pe32_fixture::Pe32;
    let mut bytes = Pe32::new().finish(false);
    // A: test ecx,ecx; jz done; call B; done: ret
    // B: call A; ret. At depth zero the inner A cannot inspect B.
    bytes[0x400..0x40a].copy_from_slice(&[0x85, 0xc9, 0x74, 5, 0xe8, 7, 0, 0, 0, 0xc3]);
    bytes[0x410..0x416].copy_from_slice(&[0xe8, 0xeb, 0xff, 0xff, 0xff, 0xc3]);
    let image =
        Image::open_snapshot_bytes(std::path::Path::new("cycle.dll"), bytes.into()).unwrap();
    let read = |profile| summarize(&image, 0x401000, NESTED_DEPTH, profile);
    let old = read(AnalysisProfile::I386Returns);
    assert_eq!(old.inferred_pops, Some(0));
    let current = read(AnalysisProfile::I386CallerCleanup);
    assert_eq!(current.pops, Err("depth-unknown".into()));
    assert_eq!(current.inferred_pops, None);
    assert_eq!(read(AnalysisProfile::I386CallerCleanup), current);
    assert_eq!(read(AnalysisProfile::I386Returns), old);
}

#[test]
fn known_bad_or_nonreturning_inner_calls_do_not_supply_a_return_path() {
    // call 0x402000; ret 4. A syntactic fallthrough alone is insufficient.
    let body = graph(vec![block(
        0x401000,
        &[0xe8, 0xfb, 0x0f, 0, 0, 0xc2, 4, 0],
        &[],
    )]);
    assert_eq!(
        retry_summary(AnalysisProfile::I386Returns, &body, &[]).inferred_pops,
        Some(4)
    );
    assert_eq!(retry(&body, &[]), None); // nested depth limit
    for reason in [
        "no-return",
        "unbalanced",
        "mixed-returns",
        "depth-unknown",
        "tail",
    ] {
        let bad = CalleeStack {
            pops: Err(reason.into()),
            ..CalleeStack::default()
        };
        assert_eq!(retry(&body, &[(0x402000, bad)]), None, "{reason}");
    }
    let probe = CalleeStack {
        probe: true,
        ..pops(0)
    };
    assert_eq!(retry(&body, &[(0x402000, probe)]), None);
    let import = graph(vec![block(
        0x401000,
        &[0xff, 0x15, 0, 0x20, 0x40, 0, 0xc3],
        &[],
    )]);
    assert_eq!(
        infer_return_pops(
            AnalysisProfile::I386CallerCleanup,
            &import,
            &|_| true,
            &|_| None,
            &mut |_| unreachable!()
        ),
        None
    );
}

#[test]
fn the_stack_probe_is_recognised_byte_for_byte() {
    assert!(is_stack_probe(&PROBE));
    let mut bnd = PROBE[..22].to_vec();
    bnd.extend_from_slice(&[0xf2, 0x72, 0x0b]);
    bnd.extend_from_slice(&PROBE[24..33]);
    bnd.extend_from_slice(&[0xf2, 0xc3]);
    bnd.extend_from_slice(&PROBE[34..]);
    assert!(is_stack_probe(&bnd));
    let mut changed = PROBE;
    changed[3] = 0x08; // lea ecx, [esp+8]
    assert!(!is_stack_probe(&changed));
}

/// `cmp ecx, [0x40b3a0]; jne; return; jmp report`. The return is a plain
/// one or, in newer code and only for the graphs of 0.2.5, `ret 0`. One
/// that removes anything is another function's.
#[test]
fn the_cookie_check_returns_plainly_or_with_a_zero_pop() {
    let known = |branch: &[u8], ret: &[u8]| {
        let mut code = vec![0x3b, 0x0d, 0xa0, 0xb3, 0x40, 0];
        code.extend_from_slice(branch);
        code.extend_from_slice(ret);
        code.extend_from_slice(&[0xe9, 0, 1, 0, 0]);
        [false, true].map(|zero_pop| {
            let compared = cookie_check(0x40_1000, &code, zero_pop);
            assert!(compared.is_none_or(|address| address == 0x40_b3a0));
            compared.is_some()
        })
    };
    assert_eq!(known(&[0x75, 1], &[0xc3]), [true, true]);
    assert_eq!(known(&[0x75, 2], &[0xf3, 0xc3]), [true, true]);
    assert_eq!(known(&[0xf2, 0x75, 2], &[0xf2, 0xc3]), [true, true]);
    assert_eq!(known(&[0x75, 3], &[0xc2, 0, 0]), [false, true]);
    for pops in [[4, 0], [0, 1]] {
        assert_eq!(known(&[0x75, 3], &[0xc2, pops[0], pops[1]]), [false; 2]);
    }
    // je instead of jne
    assert_eq!(known(&[0x74, 3], &[0xc2, 0, 0]), [false; 2]);
}

fn import(library: &str, name: &str) -> PeImportTarget {
    use crate::pe_metadata::{PeImportTable, PeString};
    let string = |text: &str| PeString {
        text: text.to_owned(),
        file_offset: 0,
    };
    PeImportTarget {
        slot_address: 0x402000,
        iat_file_offset: 0,
        descriptor_file_offset: 0,
        lookup_file_offset: 0,
        library: string(library),
        name: Some(string(name)),
        ordinal: None,
        table: PeImportTable::Ordinary,
    }
}

#[test]
fn a_nonreturning_import_thunk_cannot_balance_the_retry() {
    // jmp dword ptr [0x402000]
    let thunk = graph(vec![block(0x403000, &[0xff, 0x25, 0, 0x20, 0x40, 0], &[])]);
    // call edx; push 0; call 0x403000; ret 4
    let body = graph(vec![block(
        0x401000,
        &[0xff, 0xd2, 0x6a, 0, 0xe8, 0xf7, 0x1f, 0, 0, 0xc2, 4, 0],
        &[],
    )]);
    for name in ["ExitProcess", "_ExitProcess@4", "FreeLibraryAndExitThread"] {
        let target = import("KERNEL32.dll", name);
        let summary = summarize_with_returns(
            AnalysisProfile::I386CallerCleanup,
            &thunk,
            &|_| true,
            &|_| import_evidence(&target).ok(),
            &mut |_| unreachable!(),
            &|_| noreturn_import(&target),
        );
        assert!(summary.noreturn_import, "{name}");
        // The original evidence is unchanged.
        assert_eq!(summary.pops, Ok(import_evidence(&target).unwrap().pops));
        assert_eq!(retry(&body, &[(0x403000, summary)]), None, "{name}");
    }
    assert!(!noreturn_import(&import("KERNEL32.dll", "CloseHandle")));
    assert_eq!(retry(&body, &[(0x403000, pops(4))]), Some(4));
}

#[test]
fn a_direct_import_call_that_never_returns_vetoes_an_otherwise_balanced_retry() {
    // call edx; push 0; call [0x402000]; ret 4
    let body = graph(vec![block(
        0x401000,
        &[
            0xff, 0xd2, 0x6a, 0, 0xff, 0x15, 0, 0x20, 0x40, 0, 0xc2, 4, 0,
        ],
        &[],
    )]);
    for (name, expected) in [("ExitProcess", None), ("CloseHandle", Some(4))] {
        let target = import("KERNEL32.dll", name);
        let summary = summarize_with_returns(
            AnalysisProfile::I386CallerCleanup,
            &body,
            &|slot| slot == 0x402000,
            &|_| import_evidence(&target).ok(),
            &mut |_| unreachable!(),
            &|slot| slot == 0x402000 && noreturn_import(&target),
        );
        assert_eq!(summary.pops, Err("depth-unknown".into()));
        assert_eq!(summary.inferred_pops, expected, "{name}");
    }
}

#[test]
fn imports_take_their_convention_from_decoration_or_prototype() {
    let evidence = |library: &str, name: &str| import_evidence(&import(library, name));
    let decorated = evidence("thing.dll", "_Frobnicate@12").unwrap();
    assert_eq!(
        (
            decorated.kind,
            decorated.pops,
            decorated.words,
            decorated.basis
        ),
        (I386Kind::Stdcall, 12, Some(3), I386Basis::Decoration)
    );
    let fast = evidence("thing.dll", "@Twiddle@8").unwrap();
    assert_eq!((fast.kind, fast.pops), (I386Kind::Fastcall, 0));
    assert!(evidence("thing.dll", "@Twiddle@16").is_err());
    let create = evidence("KERNEL32.dll", "CreateFileW").unwrap();
    assert_eq!(
        (create.kind, create.pops, create.words, create.basis),
        (I386Kind::Stdcall, 28, Some(7), I386Basis::ImportPrototype)
    );
    let memset = evidence("msvcrt.dll", "memset").unwrap();
    assert_eq!(
        (memset.kind, memset.pops, memset.words),
        (I386Kind::Cdecl, 0, Some(3))
    );
    let printf = evidence("USER32.dll", "wsprintfW").unwrap();
    assert_eq!(
        (printf.kind, printf.pops, printf.words),
        (I386Kind::Cdecl, 0, None)
    );
    assert!(evidence("thing.dll", "NoSuchFunctionAnywhere").is_err());
}

fn effects_of(blocks: &[IrBlock], address: u64) -> Vec<Effect> {
    blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|instruction| instruction.address == address)
        .map(|instruction| instruction.effects.clone())
        .unwrap()
}

pub(crate) fn warn(graph: &mut FunctionGraph, target: u64, summary: &CalleeStack) {
    let mut summaries = BTreeMap::new();
    summaries.insert(target, summary.words());
    graph.warnings.extend(crate::callee_effects::warnings(
        CALLEE_STACK_WARNING_PREFIX,
        &summaries,
    ));
}

#[test]
fn a_conditional_pop_recovers_the_argument_but_keeps_the_call_site_partial() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::confidence::Confidence;
    use crate::decompile::pipeline::{Context, run};

    let check =
        |code: &[u8], bytes: u16, address: u64, count: Option<u8>| {
            let mut caller = graph(vec![block(0x401000, code, &[])]);
            warn(
                &mut caller,
                0x402000,
                &CalleeStack {
                    pops: Err("depth-unknown".into()),
                    inferred_pops: Some(bytes),
                    stack_read: 8, // no reliable argument count for a plain ret
                    ..CalleeStack::default()
                },
            );
            let output = run(&caller, &Context::current());
            let text = output.decompilation.text();
            assert!(text.contains("callee ret, depth unproven"), "{text}");
            assert_eq!(
                output.decompilation.status,
                DecompilationStatus::Partial,
                "{text}"
            );
            assert!(
                output.decompilation.unknowns.iter().any(
                    |gap| gap.address == Some(address) && gap.reason.contains("depth unproven")
                ),
                "{:?}",
                output.decompilation.unknowns
            );
            let effects = effects_of(&output.ir.blocks, address);
            let Effect::AbiCall {
                convention: CallConvention::I386(call),
                ..
            } = effects[0]
            else {
                panic!("unexpected effects: {effects:?}");
            };
            assert_eq!(
                (call.basis, call.callee_pops, call.stack_words),
                (I386Basis::CalleeReturns, bytes, count)
            );
            if bytes != 0 {
                assert_eq!(effects[1], stack_pop(bytes));
            }
            if count == Some(1) {
                assert!(text.contains("sub_402000(1)"), "{text}");
                let emitted = output.emitted.unwrap();
                assert_eq!(
                    emitted.calls.calls[0].args[0].confidence,
                    Confidence::Medium
                );
            }
        };
    // push 1; call f; ret
    check(
        &[0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0xc3],
        4,
        0x401002,
        Some(1),
    );
    // Stored v187 evidence still uses the conditional basis even with
    // cleanup. New callers without cleanup retain the same unknown count.
    check(
        &[0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc3],
        0,
        0x401002,
        Some(1),
    );
    check(&[0xe8, 0xfb, 0x0f, 0, 0, 0xc3], 0, 0x401000, None);
}

#[test]
fn plain_cdecl_caller_cleanup_keeps_its_own_basis_and_complete_text() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::pipeline::{Context, run};

    // mov eax,[esp+4]; call eax; ret. No register arguments at entry.
    let body = graph(vec![block(
        0x402000,
        &[0x8b, 0x44, 0x24, 4, 0xff, 0xd0, 0xc3],
        &[],
    )]);
    let summary = retry_summary(AnalysisProfile::I386CallerCleanup, &body, &[]);
    assert_eq!(summary.inferred_pops, Some(0));
    assert_eq!(CalleeStack::parse(&summary.words()), Some(summary.clone()));
    let decompile = |code: &[u8], callee: &CalleeStack| {
        let mut caller = graph(vec![block(0x401000, code, &[])]);
        warn(&mut caller, 0x402000, callee);
        run(&caller, &Context::current())
    };
    // push 1; call f; add esp,4; ret
    let code = [0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc3];
    let before = decompile(&code, &summary_of(&body, &[]));
    let now = decompile(&code, &summary);
    let text = now.decompilation.text();
    assert_eq!(text, before.decompilation.text());
    assert!(text.contains("i386_cdecl 1 (caller cleanup 1)"), "{text}");
    assert!(text.contains("sub_402000(1)"), "{text}");
    assert_eq!(
        now.decompilation.status,
        DecompilationStatus::Complete,
        "{text}"
    );
    assert!(now.decompilation.unknowns.is_empty());
    assert!(matches!(
        effects_of(&now.ir.blocks, 0x401002).as_slice(),
        [Effect::AbiCall {
            convention: CallConvention::I386(I386Call {
                basis: I386Basis::CallerCleanup,
                kind: I386Kind::Cdecl,
                callee_pops: 0,
                stack_words: Some(1),
                reads: None,
                edx_alone: false,
                extra_regs: 0,
                kept_regs: 0,
            }),
            ..
        }]
    ));

    // Cleanup alone does not establish a convention that needs ECX or EDX.
    for reg in [0xd1, 0xd2] {
        let register_body = graph(vec![block(0x402000, &[0xff, reg, 0xc3], &[])]);
        let register = retry_summary(AnalysisProfile::I386CallerCleanup, &register_body, &[]);
        let run = decompile(&code, &register);
        assert!(
            run.decompilation
                .text()
                .contains("callee ret, depth unproven")
        );
        assert_eq!(run.decompilation.status, DecompilationStatus::Partial);
    }
    let bare = decompile(&[0xe8, 0xfb, 0x0f, 0, 0, 0xc3], &summary);
    assert!(
        bare.decompilation
            .text()
            .contains("callee ret, depth unproven")
    );
    assert_eq!(bare.decompilation.status, DecompilationStatus::Partial);
}

#[test]
fn a_caller_can_contradict_a_conditional_pop() {
    for code in [
        // No argument was pushed.
        &[0xe8, 0xfb, 0x0f, 0, 0, 0xc3][..],
        // A frame reset would hide the double cleanup.
        &[
            0x55, 0x8b, 0xec, 0x50, 0xe8, 0xf7, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc9, 0xc3,
        ],
    ] {
        let mut caller = graph(vec![block(0x401000, code, &[])]);
        let address = caller.blocks[0]
            .instructions
            .iter()
            .find(|insn| insn.flow == "call")
            .unwrap()
            .address;
        warn(
            &mut caller,
            0x402000,
            &CalleeStack {
                pops: Err("depth-unknown".into()),
                inferred_pops: Some(4),
                ..CalleeStack::default()
            },
        );
        let ir =
            crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
        assert!(matches!(
            effects_of(&ir.blocks, address).as_slice(),
            [Effect::Call { .. }, Effect::Opaque { .. }]
        ));
    }
}

#[test]
fn calls_are_modeled_from_callee_evidence_and_checked_against_the_returns() {
    // push 2; push 1; call 0x402000; ret
    let code = [0x6a, 0x02, 0x6a, 0x01, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0xc3];
    let mut caller = graph(vec![block(0x401000, &code, &[])]);
    warn(&mut caller, 0x402000, &pops(8));
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401004);
    let [
        Effect::AbiCall {
            convention: CallConvention::I386(call),
            ..
        },
        pop,
    ] = effects.as_slice()
    else {
        panic!("unexpected effects: {effects:?}");
    };
    assert_eq!(
        *call,
        I386Call {
            kind: I386Kind::Stdcall,
            callee_pops: 8,
            stack_words: Some(2),
            basis: I386Basis::CalleeCode,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        }
    );
    assert_eq!(*pop, stack_pop(8));
    assert!(crate::callee_effects::kept_call(&effects).is_some());

    // The same caller with a callee that removes nothing returns with
    // the stack four bytes short: no call of it is modeled.
    let mut wrong = graph(vec![block(0x401000, &code, &[])]);
    warn(&mut wrong, 0x402000, &pops(0));
    let ir = crate::ir::lift_function_for_schema(&wrong, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401004);
    assert!(
        matches!(effects.as_slice(), [Effect::Call { .. }, Effect::Opaque { reason }]
            if reason.contains("does not find the stack pointer")),
        "{effects:?}"
    );

    // No evidence about the callee: the call keeps its opaque effect.
    let bare = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&bare, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    assert!(matches!(
        effects_of(&ir.blocks, 0x401004).as_slice(),
        [Effect::Call { .. }, Effect::Opaque { reason }] if reason.contains("no evidence")
    ));
    // Earlier schemas are unchanged.
    let ir = crate::ir::lift_function_for_schema(
        &caller,
        crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
    );
    assert!(matches!(
        effects_of(&ir.blocks, 0x401004).as_slice(),
        [Effect::Call { .. }, Effect::Opaque { reason }]
            if reason == "32-bit call stack and ABI effects are not modeled"
    ));
}

#[test]
fn an_indirect_call_the_caller_cleans_up_after_is_cdecl() {
    // push 1; call eax; add esp, 4; ret
    let code = [0x6a, 0x01, 0xff, 0xd0, 0x83, 0xc4, 0x04, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401002);
    assert!(
        matches!(
            effects.as_slice(),
            [Effect::AbiCall {
                target: ControlTarget::Indirect { .. },
                convention: CallConvention::I386(I386Call {
                    kind: I386Kind::Cdecl,
                    callee_pops: 0,
                    stack_words: Some(1),
                    basis: I386Basis::CallerCleanup,
                    reads: None,
                    edx_alone: false,
                    extra_regs: 0,
                    kept_regs: 0,
                }),
                ..
            }]
        ),
        "{effects:?}"
    );
    // Without caller cleanup, `push 1; call eax; ret` balances at `ret` only
    // when the callee removes the 4 pushed bytes (`stdcall(1)`).
    let code = [0x6a, 0x01, 0xff, 0xd0, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    assert!(matches!(
        effects_of(&ir.blocks, 0x401002).as_slice(),
        [
            Effect::AbiCall {
                target: ControlTarget::Indirect { .. },
                convention: CallConvention::I386(I386Call {
                    kind: I386Kind::Stdcall,
                    callee_pops: 4,
                    stack_words: Some(1),
                    ..
                }),
                ..
            },
            Effect::Write { .. },
        ]
    ));
}

#[test]
fn known_win32_by_value_aggregates_and_directx_imports_resolve() {
    use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};
    let make = |dll: &str, name: Option<&str>, ordinal: Option<u16>| PeImportTarget {
        slot_address: 0x405000,
        iat_file_offset: 0,
        descriptor_file_offset: 0,
        lookup_file_offset: 0,
        library: PeString {
            text: dll.to_owned(),
            file_offset: 0,
        },
        name: name.map(|n| PeString {
            text: n.to_owned(),
            file_offset: 0,
        }),
        ordinal,
        table: PeImportTable::Ordinary,
    };
    let sfp = import_evidence(&make("KERNEL32.dll", Some("SetFilePointerEx"), None)).unwrap();
    assert_eq!(
        (sfp.kind, sfp.pops, sfp.words),
        (I386Kind::Stdcall, 20, Some(5))
    );
    let ntoa = import_evidence(&make("WS2_32.dll", None, Some(12))).unwrap();
    assert_eq!(
        (ntoa.kind, ntoa.pops, ntoa.words),
        (I386Kind::Stdcall, 4, Some(1))
    );
    let xinp = import_evidence(&make("XINPUT1_3.dll", None, Some(2))).unwrap();
    assert_eq!(
        (xinp.kind, xinp.pops, xinp.words),
        (I386Kind::Stdcall, 8, Some(2))
    );
    let d3dx =
        import_evidence(&make("d3dx9_43.dll", Some("D3DXSaveSurfaceToFileW"), None)).unwrap();
    assert_eq!(
        (d3dx.kind, d3dx.pops, d3dx.words),
        (I386Kind::Stdcall, 20, Some(5))
    );
}

#[test]
fn the_header_names_each_convention_with_its_basis() {
    let call = |kind, basis| {
        Some(CallConvention::I386(I386Call {
            kind,
            callee_pops: 0,
            stack_words: None,
            basis,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        }))
    };
    let text = header_conventions(
        [
            call(I386Kind::Stdcall, I386Basis::CalleeCode),
            call(I386Kind::Cdecl, I386Basis::CallerCleanup),
            call(I386Kind::Stdcall, I386Basis::ImportPrototype),
            call(I386Kind::Stdcall, I386Basis::CalleeCode),
        ]
        .into_iter(),
    );
    assert_eq!(
        text.as_deref(),
        Some("i386_stdcall 3 (callee ret 2, import prototype 1), i386_cdecl 1 (caller cleanup 1)")
    );
    assert_eq!(
        header_conventions([Some(CallConvention::MicrosoftX64)].into_iter()),
        None
    );
}

#[test]
fn a_modeled_caller_decompiles_with_its_arguments_and_a_known_stack() {
    use crate::decompile::pipeline::{Context, run};
    // push ebp; mov ebp, esp; push 2; push 1; call 0x402000 (stdcall);
    // push eax; call 0x402100 (cdecl); add esp, 4; pop ebp; ret
    let code = [
        0x55, 0x8b, 0xec, // push ebp; mov ebp, esp
        0x6a, 0x02, 0x6a, 0x01, // push 2; push 1
        0xe8, 0xf4, 0x0f, 0x00, 0x00, // call 0x402000
        0x50, // push eax
        0xe8, 0xee, 0x10, 0x00, 0x00, // call 0x402100
        0x83, 0xc4, 0x04, // add esp, 4
        0x5d, // pop ebp
        0xc3, // ret
    ];
    let mut caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(caller.blocks[0].instructions[4].text, "call 00402000h");
    assert_eq!(caller.blocks[0].instructions[6].text, "call 00402100h");
    warn(&mut caller, 0x402000, &pops(8));
    warn(
        &mut caller,
        0x402100,
        &CalleeStack {
            pops: Ok(0),
            stack_read: 4,
            ..CalleeStack::default()
        },
    );
    let output = run(&caller, &Context::current());
    // A caller with a direct call selects row 84, which models its calls
    // as row 79 does and also names PE32 import thunks (none here).
    assert_eq!(
        crate::decompile::profile::base_profile_id(output.profile.id),
        crate::decompile::profile::PE_I386_IMPORT_THUNKS_PROFILE
    );
    let text: Vec<&str> = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect();
    let text = text.join("\n");
    assert!(text.contains("v1 = sub_402000(1, 2);"), "{text}");
    assert!(text.contains("return sub_402100(v1);"), "{text}");
    assert!(!text.contains("unknown_esp"), "{text}");
    assert!(
        text.contains("i386_stdcall 1 (callee ret 1), i386_cdecl 1 (callee ret 1)"),
        "{text}"
    );
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
}

/// The convention `own_convention` reads from one hand-built body.
fn own(code: &[u8]) -> I386Call {
    own_under(ReadRule::Outputs025, code)
}

fn own_under(rule: ReadRule, code: &[u8]) -> I386Call {
    let graph = graph(vec![block(0x401000, code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&graph, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    match own_convention(rule, &ir, &Default::default()) {
        CallConvention::I386(call) => call,
        other => panic!("unexpected convention: {other:?}"),
    }
}

/// The parameter names of a decompiled function's header line, in order.
pub(crate) fn parameter_names(header: &str) -> Vec<String> {
    let inside = header
        .split_once('(')
        .expect("a header has an argument list")
        .1
        .split_once(')')
        .expect("a header closes its argument list")
        .0;
    if inside.is_empty() {
        return Vec::new();
    }
    inside
        .split(", ")
        .map(|param| {
            param
                .rsplit(' ')
                .next()
                .expect("a parameter has a name")
                .to_owned()
        })
        .collect()
}

#[test]
fn entry_register_reads_pick_the_functions_own_convention() {
    // mov eax, [ecx+4]; add eax, edx; add eax, [esp+4]; ret 4:
    // both register arguments and one stack argument.
    let fastcall = own(&[
        0x8b, 0x41, 0x04, 0x03, 0xc2, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00,
    ]);
    assert_eq!(
        (fastcall.kind, fastcall.callee_pops, fastcall.basis),
        (I386Kind::Fastcall, 4, I386Basis::OwnEntry)
    );
    // mov eax, [ecx+4]; add eax, [esp+4]; ret 4: ECX alone is `this`.
    let thiscall = own(&[0x8b, 0x41, 0x04, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00]);
    assert_eq!(
        (thiscall.kind, thiscall.callee_pops, thiscall.basis),
        (I386Kind::Thiscall, 4, I386Basis::OwnEntry)
    );
    // mov eax, [esp+4]; add eax, [esp+8]; ret: no register argument.
    let cdecl = own(&[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3]);
    assert_eq!(
        (cdecl.kind, cdecl.callee_pops, cdecl.basis),
        (I386Kind::Cdecl, 0, I386Basis::OwnReturns)
    );
    // The same body with `ret 8` is __stdcall.
    let stdcall = own(&[
        0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc2, 0x08, 0x00,
    ]);
    assert_eq!(
        (stdcall.kind, stdcall.callee_pops, stdcall.basis),
        (I386Kind::Stdcall, 8, I386Basis::OwnReturns)
    );
    // mov eax, edx; ret: the second register argument without the first.
    let edx_only = own(&[0x8b, 0xc2, 0xc3]);
    assert_eq!(
        (edx_only.kind, edx_only.basis),
        (I386Kind::Fastcall, I386Basis::OwnEntry)
    );
}

#[test]
fn a_register_read_in_a_later_block_is_still_an_argument() {
    // cmp dword ptr [esp+4], 0; jz L1; mov eax, ecx; ret; L1: mov eax, edx; ret
    let body = graph(vec![
        block(
            0x401000,
            &[0x83, 0x7c, 0x24, 0x04, 0x00, 0x74, 0x03],
            &[0x401007, 0x40100a],
        ),
        block(0x401007, &[0x8b, 0xc1, 0xc3], &[]),
        block(0x40100a, &[0x8b, 0xc2, 0xc3], &[]),
    ]);
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(ReadRule::Outputs025, &ir, &Default::default())
    else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.callee_pops, call.basis),
        (I386Kind::Fastcall, 0, I386Basis::OwnEntry)
    );
}

#[test]
fn a_byte_written_on_every_path_is_no_entry_value_where_paths_join() {
    // cmp dword ptr [esp+4], 0; je L; call 0x402000; jmp M;
    // L: mov cl, 1; M: movzx eax, cl; ret. The call clobbers ECX on one
    // path and the other writes CL: no path reads the entry byte.
    let body = graph(vec![
        block(
            0x401000,
            &[0x83, 0x7c, 0x24, 0x04, 0x00, 0x74, 0x07],
            &[0x401007, 0x40100e],
        ),
        block(
            0x401007,
            &[0xe8, 0xf4, 0x0f, 0x00, 0x00, 0xeb, 0x02],
            &[0x401010],
        ),
        block(0x40100e, &[0xb1, 0x01], &[0x401010]),
        block(0x401010, &[0x0f, 0xb6, 0xc1, 0xc3], &[]),
    ]);
    assert_eq!(body.blocks[1].instructions[0].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(ReadRule::Outputs025, &ir, &Default::default())
    else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

#[test]
fn a_frame_pointer_the_body_does_not_set_does_not_veto_the_arguments() {
    // mov eax, [ecx+4]; call 0x402000; mov eax, [ebp-4]; ret: ECX is read
    // before the call, and EBP is the frame a prologue helper set.
    let code = [
        0x8b, 0x41, 0x04, // mov eax, [ecx+4]
        0xe8, 0xf8, 0x0f, 0x00, 0x00, // call 0x402000
        0x8b, 0x45, 0xfc, // mov eax, [ebp-4]
        0xc3, // ret
    ];
    let body = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(body.blocks[0].instructions[1].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(ReadRule::Outputs025, &ir, &Default::default())
    else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Thiscall, I386Basis::OwnEntry)
    );
}

#[test]
fn an_entry_register_written_first_or_saved_for_a_local_is_no_argument() {
    // mov ecx, 5; mov eax, ecx; ret: the body writes ECX before reading it.
    assert_eq!(
        own(&[0xb9, 0x05, 0x00, 0x00, 0x00, 0x8b, 0xc1, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // push ecx (room for a local); mov eax, [esp+8]; mov [esp], eax;
    // pop eax; ret: ECX's value is never used.
    assert_eq!(
        own(&[0x51, 0x8b, 0x44, 0x24, 0x08, 0x89, 0x04, 0x24, 0x58, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // call 0x402000; mov eax, ecx; ret: the call clobbers the volatile ECX.
    let code = [0xe8, 0xfb, 0x0f, 0x00, 0x00, 0x8b, 0xc1, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(caller.blocks[0].instructions[0].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(ReadRule::Outputs025, &ir, &Default::default())
    else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

#[test]
fn a_byte_the_body_wrote_is_no_entry_value() {
    // mov cl, 1; mov eax, ecx; ret: the high bytes are still the entry value,
    // which counted before 0.2.5.
    let wide = [0xb1, 0x01, 0x8b, 0xc1, 0xc3];
    let before = own_under(ReadRule::Before025, &wide).kind;
    assert_eq!(
        (before, own(&wide).kind),
        (I386Kind::Thiscall, I386Kind::Cdecl)
    );
    // mov ch, 1; mov eax, ecx; ret: CL is the entry value's.
    assert_eq!(
        own(&[0xb5, 0x01, 0x8b, 0xc1, 0xc3]).kind,
        I386Kind::Thiscall
    );
    // mov cl, 1; mov al, cl; ret: the read is the byte the body wrote.
    assert_eq!(own(&[0xb1, 0x01, 0x8a, 0xc1, 0xc3]).kind, I386Kind::Cdecl);
    // mov cx, 1; mov dl, ch; ret: the CH read is the half CX wrote.
    assert_eq!(
        own(&[0x66, 0xb9, 0x01, 0x00, 0x88, 0xea, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // mov ch, 1; mov cl, 2; mov ax, cx; ret: both bytes of CX were written.
    assert_eq!(
        own(&[0xb5, 0x01, 0xb1, 0x02, 0x66, 0x89, 0xc8, 0xc3]).kind,
        I386Kind::Cdecl
    );
}

/// Setting a register to a constant with `or reg, -1` or `and reg, 0` reads
/// nothing of it, and neither does the `lea reg, [reg]` that aligns a loop:
/// no argument of the function, and none at a call of it. What depends on
/// the old value still counts.
#[test]
fn a_constant_or_a_filler_reads_no_entry_register() {
    use I386Kind::{Cdecl, Fastcall, Thiscall};
    // The code, what it is, and its convention before 0.2.5 and now.
    let cases: [(&[u8], &str, I386Kind, I386Kind); 16] = [
        (
            &[0x83, 0xca, 0xff, 0x8b, 0xc2, 0xc3],
            "or edx, -1; mov eax, edx",
            Fastcall,
            Cdecl,
        ),
        (
            &[0x81, 0xc9, 0xff, 0xff, 0xff, 0xff, 0x8b, 0xc1, 0xc3],
            "or ecx, 0ffffffffh; mov eax, ecx",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x83, 0xe1, 0x00, 0x8b, 0xc1, 0xc3],
            "and ecx, 0; mov eax, ecx",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x80, 0xc9, 0xff, 0x8a, 0xc1, 0xc3],
            "or cl, 0ffh; mov al, cl",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x66, 0x83, 0xc9, 0xff, 0x66, 0x8b, 0xc1, 0xc3],
            "or cx, -1; mov ax, cx",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x8d, 0x49, 0x00, 0x8b, 0x4c, 0x24, 0x04, 0x8b, 0xc1, 0xc3],
            "lea ecx, [ecx+0]; mov ecx, [esp+4]; mov eax, ecx",
            Thiscall,
            Cdecl,
        ),
        (
            &[
                0x8d, 0x89, 0, 0, 0, 0, 0x8b, 0x4c, 0x24, 0x04, 0x8b, 0xc1, 0xc3,
            ],
            "lea ecx, [ecx+00000000h]; mov ecx, [esp+4]; mov eax, ecx",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x8b, 0xc9, 0x8b, 0x4c, 0x24, 0x04, 0x8b, 0xc1, 0xc3],
            "mov ecx, ecx; mov ecx, [esp+4]; mov eax, ecx",
            Cdecl,
            Cdecl,
        ),
        (
            &[0x8b, 0xc9, 0x8b, 0x01, 0xc3],
            "mov ecx, ecx; mov eax, [ecx]",
            Thiscall,
            Thiscall,
        ),
        (
            &[0x83, 0xce, 0xff, 0x8b, 0x01, 0x03, 0xc6, 0xc3],
            "or esi, -1; mov eax, [ecx]; add eax, esi",
            Cdecl,
            Thiscall,
        ),
        (
            &[0x8d, 0x49, 0x00, 0x8b, 0x01, 0xc3],
            "lea ecx, [ecx+0]; mov eax, [ecx]",
            Thiscall,
            Thiscall,
        ),
        (
            &[0x80, 0xc9, 0xff, 0x8b, 0xc1, 0xc3],
            // The lowest byte is the function's own from here on.
            "or cl, 0ffh; mov eax, ecx",
            Thiscall,
            Cdecl,
        ),
        (
            &[0x81, 0xc9, 0xff, 0x00, 0x00, 0x00, 0x8b, 0xc1, 0xc3],
            "or ecx, 0ffh; mov eax, ecx",
            Thiscall,
            Thiscall,
        ),
        (
            &[0x83, 0xe1, 0xff, 0x8b, 0xc1, 0xc3],
            "and ecx, -1; mov eax, ecx",
            Thiscall,
            Thiscall,
        ),
        (
            &[0x83, 0xe2, 0x01, 0x8b, 0xc2, 0xc3],
            "and edx, 1; mov eax, edx",
            Fastcall,
            Fastcall,
        ),
        (
            &[0x8d, 0x49, 0x04, 0x8b, 0xc1, 0xc3],
            "lea ecx, [ecx+4]; mov eax, ecx",
            Thiscall,
            Thiscall,
        ),
    ];
    for (code, name, before, now) in cases {
        for (rule, expected) in [(ReadRule::Before025, before), (ReadRule::Outputs025, now)] {
            assert_eq!(own_under(rule, code).kind, expected, "{name}, {rule:?}");
            // A caller learns the same registers of it.
            let summary = summary_under(rule, &graph(vec![block(0x401000, code, &[])]), &[]);
            let taken = match (summary.other, summary.ecx, summary.edx) {
                (Some(_), ..) | (None, false, false) => Cdecl,
                (None, true, false) => Thiscall,
                (None, _, true) => Fastcall,
            };
            assert_eq!(taken, expected, "{name}, {rule:?}: {:?}", summary.words());
        }
    }
}

/// `lea esp, [esp]` in front of a loop leaves the stack where it was.
#[test]
fn a_filler_of_the_stack_pointer_keeps_its_place() {
    // push esi; lea esp, [esp+0]; mov eax, [ecx]; pop esi; ret 4
    for filler in [
        &[0x8d, 0x64, 0x24, 0x00][..],
        &[0x8d, 0xa4, 0x24, 0, 0, 0, 0],
        &[0x8b, 0xe4],
    ] {
        let code = [&[0x56][..], filler, &[0x8b, 0x01, 0x5e, 0xc2, 4, 0]].concat();
        let summary = summary_of(&graph(vec![block(0x401000, &code, &[])]), &[]);
        assert_eq!(summary.pops, Ok(4), "{filler:02x?}");
        assert!(summary.ecx && summary.other.is_none(), "{filler:02x?}");
    }
}

/// The C runtime's `isalnum`: `or edx, -1` stood for two parameters nobody
/// passes. A text of an earlier version keeps them.
#[test]
fn a_function_that_sets_its_registers_first_shows_no_register_parameter() {
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;
    // mov eax, [esp+4]; or edx, -1; cmp eax, edx; movzx ecx, al;
    // cmove ecx, edx; mov eax, ecx; ret
    let code = [
        0x8b, 0x44, 0x24, 0x04, 0x83, 0xca, 0xff, 0x3b, 0xc2, 0x0f, 0xb6, 0xc8, 0x0f, 0x44, 0xca,
        0x8b, 0xc1, 0xc3,
    ];
    let graph = graph(vec![block(0x401000, &code, &[])]);
    for (requested, expected) in [
        (profile::current(), &["stack_4"][..]),
        (
            profile::before_outputs_025(),
            &["ecx", "edx", "stack_4"][..],
        ),
    ] {
        let output = run(&graph, &Context::for_profile(requested));
        let lines = &output.decompilation.lines;
        let header = lines
            .iter()
            .find(|line| line.text.contains("sub_401000("))
            .expect("a function header");
        assert_eq!(parameter_names(&header.text), expected);
        assert_eq!(
            output.decompilation.status,
            crate::decompile::DecompilationStatus::Complete
        );
    }
}

#[test]
fn an_unconventional_entry_register_keeps_the_returns_convention() {
    // mov eax, esi; ret 8: no 32-bit convention passes ESI, so the returns
    // decide rather than a guess.
    let other = own(&[0x8b, 0xc6, 0xc2, 0x08, 0x00]);
    assert_eq!(
        (other.kind, other.callee_pops, other.basis),
        (I386Kind::Stdcall, 8, I386Basis::OwnReturns)
    );
    // add eax, 1; ret: EAX too is read at entry, outside the conventions.
    let eax = own(&[0x83, 0xc0, 0x01, 0xc3]);
    assert_eq!(
        (eax.kind, eax.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
    // mov eax, [ebp-4]; mov edx, esi; mov eax, ecx; ret: ESI is read after
    // EBP, so one recorded register is not enough to see the veto.
    let order = own(&[0x8b, 0x45, 0xfc, 0x8b, 0xd6, 0x8b, 0xc1, 0xc3]);
    assert_eq!(
        (order.kind, order.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

/// A register no convention passes keeps ECX and EDX out of the header only
/// where the body takes a value from it, not where it works with a byte it
/// wrote there, and not where `bsr` or `bsf` would leave it as it was.
#[test]
fn a_register_the_body_sets_itself_does_not_veto_the_arguments() {
    use I386Kind::{Cdecl, Fastcall, Thiscall};
    let cases: [(&[u8], &str, I386Kind, I386Kind); 5] = [
        (
            &[0x8a, 0x1a, 0x8d, 0x43, 0xcc, 0x03, 0xc1, 0xc3],
            "mov bl, [edx]; lea eax, [ebx-34h]; add eax, ecx",
            Cdecl,
            Fastcall,
        ),
        (
            &[0x0f, 0xbd, 0xc1, 0x40, 0xc3],
            "bsr eax, ecx; inc eax",
            Cdecl,
            Thiscall,
        ),
        (
            &[0x0f, 0xbc, 0xc1, 0x40, 0xc3],
            "bsf eax, ecx; inc eax",
            Cdecl,
            Thiscall,
        ),
        // A value may stay in EAX.
        (
            &[0x85, 0xc9, 0x0f, 0x45, 0xc1, 0x40, 0xc3],
            "test ecx, ecx; cmovne eax, ecx; inc eax",
            Cdecl,
            Cdecl,
        ),
        (
            &[0x03, 0xc3, 0x03, 0xc1, 0xc3],
            "add eax, ebx; add eax, ecx",
            Cdecl,
            Cdecl,
        ),
    ];
    for (code, text, before, now) in cases {
        assert_eq!(own_under(ReadRule::Before025, code).kind, before, "{text}");
        assert_eq!(own(code).kind, now, "{text}");
    }
}

#[test]
fn a_fastcall_function_decompiles_with_its_register_arguments() {
    use crate::decompile::pipeline::{Context, run};
    // mov eax, [ecx+4]; add eax, edx; add eax, [esp+4]; ret 4
    let code = [
        0x8b, 0x41, 0x04, 0x03, 0xc2, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00,
    ];
    let output = run(
        &graph(vec![block(0x401000, &code, &[])]),
        &Context::current(),
    );
    assert_eq!(
        crate::decompile::profile::base_profile_id(output.profile.id),
        crate::decompile::profile::I386_ABI_PROFILE
    );
    let text = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let header = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .find(|text| text.contains("sub_401000("))
        .unwrap_or_else(|| panic!("no function header in the text:\n{text}"));
    assert_eq!(parameter_names(header), ["ecx", "edx", "stack_4"]);
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
}

#[test]
fn thiscall_and_cdecl_functions_decompile_with_their_arguments() {
    use crate::decompile::pipeline::{Context, run};
    let decompile = |code: &[u8]| {
        let output = run(
            &graph(vec![block(0x401000, code, &[])]),
            &Context::current(),
        );
        let text = output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            output.decompilation.status,
            crate::decompile::DecompilationStatus::Complete,
            "{text}\n{:?}",
            output.decompilation.unknowns
        );
        let header = output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .find(|text| text.contains("sub_401000("))
            .unwrap_or_else(|| panic!("no function header in the text:\n{text}"))
            .to_owned();
        (header, text)
    };
    // mov eax, [ecx+4]; add eax, [esp+4]; ret 4: `this` and one stack word.
    let (header, text) = decompile(&[0x8b, 0x41, 0x04, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00]);
    assert_eq!(parameter_names(&header), ["ecx", "stack_4"], "{text}");
    // mov eax, [esp+4]; add eax, [esp+8]; ret: two stack words, no register.
    let (header, text) = decompile(&[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3]);
    assert_eq!(parameter_names(&header), ["stack_4", "stack_8"], "{text}");
    // mov eax, edx; ret: the second register argument, the first unused.
    let (header, text) = decompile(&[0x8b, 0xc2, 0xc3]);
    assert_eq!(parameter_names(&header), ["ecx", "edx"], "{text}");
}

/// One block at 0x401000 whose import slots from 0x402060 up are `imports`
/// of KERNEL32.dll.
pub(crate) fn importing_graph(code: &[u8], imports: &[&str]) -> FunctionGraph {
    importing(graph(vec![block(0x401000, code, &[])]), imports)
}

/// `graph` in an image whose import slots from 0x402060 up are `imports` of
/// KERNEL32.dll.
pub(crate) fn importing(mut graph: FunctionGraph, imports: &[&str]) -> FunctionGraph {
    let mut slots = crate::pe_metadata::PeImportIndex::new();
    for (index, name) in imports.iter().enumerate() {
        let slot = 0x402060 + 4 * index as u64;
        slots.insert(slot, import_target(slot, name));
    }
    attribute_import_slots(&mut graph, &slots);
    graph
}

/// An import slot of a PE32 index, named `name` in KERNEL32.dll.
fn import_target(slot: u64, name: &str) -> PeImportTarget {
    use crate::pe_metadata::{PeImportTable, PeString};
    PeImportTarget {
        slot_address: slot,
        iat_file_offset: 0x660,
        descriptor_file_offset: 0x600,
        lookup_file_offset: 0x640,
        library: PeString {
            text: "KERNEL32.dll".to_owned(),
            file_offset: 0x6b0,
        },
        name: Some(PeString {
            text: name.to_owned(),
            file_offset: 0x682,
        }),
        ordinal: None,
        table: PeImportTable::Ordinary,
    }
}

#[test]
fn a_stored_i386_import_annotation_is_witnessed_by_its_bytes() {
    // mov esi, [0x402060]; call esi; call [0x402064]; jmp [0x402064]
    let code = [
        0x8b, 0x35, 0x60, 0x20, 0x40, 0x00, 0xff, 0xd6, 0xff, 0x15, 0x64, 0x20, 0x40, 0x00, 0xff,
        0x25, 0x64, 0x20, 0x40, 0x00,
    ];
    let mut graph = graph(vec![block(0x401000, &code, &[])]);
    let mut imports = crate::pe_metadata::PeImportIndex::new();
    imports.insert(0x402060, import_target(0x402060, "CreateFileA"));
    imports.insert(0x402064, import_target(0x402064, "CloseHandle"));
    attribute_import_slots(&mut graph, &imports);
    let slots: Vec<Option<u64>> = graph.blocks[0]
        .instructions
        .iter()
        .map(|record| witnessed_import_slot(&graph.blocks, record))
        .collect();
    // The load itself is no transfer; the register call names the slot it
    // was loaded from, and the memory forms name their operand.
    assert_eq!(
        slots,
        [None, Some(0x402060), Some(0x402064), Some(0x402064)]
    );
    // An annotation the bytes do not show is refused: another slot, or a
    // load address that is not the load.
    let mut other = graph.clone();
    let record = &mut other.blocks[0].instructions[2];
    let annotation = record.pe_import.as_mut().unwrap();
    annotation.use_site.slot_address = 0x402060;
    annotation.target.slot_address = 0x402060;
    let record = other.blocks[0].instructions[2].clone();
    assert_eq!(witnessed_import_slot(&other.blocks, &record), None);
    let mut moved = graph.clone();
    let record = &mut moved.blocks[0].instructions[1];
    record.pe_import.as_mut().unwrap().use_site.load_address = 0x401008;
    let record = moved.blocks[0].instructions[1].clone();
    assert_eq!(witnessed_import_slot(&moved.blocks, &record), None);
}

#[path = "x86_32_words_tests.rs"]
mod pushed_words;
#[path = "x86_32_restores_tests.rs"]
mod restored_depth;
