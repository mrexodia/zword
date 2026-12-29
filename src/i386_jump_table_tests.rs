use super::*;
use crate::analysis::{AnalysisProfile, AnalysisStatus, Limits, analyze_function_with_profile};
use crate::sweep::pe32_fixture::Pe32;
use std::path::Path;

#[path = "../tests/common/i386_elf.rs"]
mod i386_elf;

const START: u64 = 0x40_1000;
const LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};

fn graph_under(bytes: Vec<u8>, entry: u64, profile: AnalysisProfile) -> FunctionGraph {
    let image = Image::open_snapshot_bytes(Path::new("tables.bin"), bytes.into()).unwrap();
    analyze_function_with_profile(&image, entry, LIMITS, profile, None).unwrap()
}

fn graph(bytes: Vec<u8>) -> FunctionGraph {
    graph_under(bytes, START, AnalysisProfile::Current)
}

fn table(graph: &FunctionGraph) -> Option<&JumpTableEvidence> {
    let records = graph.blocks.iter().flat_map(|block| &block.instructions);
    let mut tables = records.filter_map(|record| record.jump_table.as_deref());
    let one = tables.next();
    assert!(tables.next().is_none());
    one
}

fn targets(graph: &FunctionGraph) -> Vec<u64> {
    let entries = &table(graph).expect("a table").entries;
    entries.iter().map(|entry| entry.target_address).collect()
}

/// What the graph says of its one unresolved jump behind the address.
fn refusal(graph: &FunctionGraph) -> &str {
    assert!(table(graph).is_none() && graph.status == AnalysisStatus::Partial);
    let prefix = "unresolved indirect branch at 0x";
    let mut found = graph.warnings.iter().filter_map(|warning| {
        let rest = warning.strip_prefix(prefix)?;
        Some(rest.split_once(": ").map_or("", |(_, reason)| reason))
    });
    let reason = found.next().expect("an unresolved jump");
    assert!(found.next().is_none());
    reason
}

/// `mov eax, value; ret`, six bytes.
fn case(value: u8) -> [u8; 6] {
    [0xb8, value, 0, 0, 0, 0xc3]
}

/// Code with a table behind it, as MSVC lays it out, and the next function
/// right behind the table.
struct Plain {
    /// From 0x401000 to the jump, whose word is the one at `TABLE`.
    before: Vec<u8>,
    words: Vec<u32>,
    /// The words with a base relocation.
    rebased: Vec<bool>,
    extra: Vec<(u32, Vec<u8>)>,
}

/// The cases stand at 0x401040, 46 and 4c, the default at 0x401052.
const CASES: [u32; 3] = [0x40_1040, 0x40_1046, 0x40_104c];
const DEFAULT: u64 = 0x40_1052;
const TABLE: u32 = 0x40_1055;

impl Plain {
    /// `mov eax, [esp + 4]; cmp eax, 3; ja default; jmp [eax*4 + TABLE]`
    fn new() -> Self {
        let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3];
        default_if(&mut before, 0x77);
        jump(&mut before);
        Self::with(before)
    }

    fn with(before: Vec<u8>) -> Self {
        Self {
            before,
            words: vec![CASES[0], CASES[1], CASES[2], CASES[0]],
            rebased: vec![true; 4],
            extra: Vec::new(),
        }
    }

    fn bytes(self, relocations: bool) -> Vec<u8> {
        let mut pe = Pe32::new();
        assert!(self.before.len() <= 0x40);
        pe.text(0x1000, &[0xcc; 0x100]);
        pe.text(0x1000, &self.before);
        for (index, start) in CASES.iter().enumerate() {
            pe.text(start - 0x40_0000, &case(index as u8 + 1));
        }
        pe.text(0x1052, &[0x33, 0xc0, 0xc3]);
        for (index, (word, rebased)) in self.words.iter().zip(self.rebased).enumerate() {
            let at = TABLE - 0x40_0000 + index as u32 * 4;
            if rebased {
                pe.pointer(at, *word);
            } else {
                pe.u32(at, *word);
            }
        }
        pe.text(0x1065, &case(7));
        for (at, bytes) in self.extra {
            pe.text(at, &bytes);
        }
        pe.finish(relocations)
    }

    fn graph(self) -> FunctionGraph {
        graph(self.bytes(true))
    }
}

/// A conditional jump in two bytes to the default.
fn default_if(code: &mut Vec<u8>, opcode: u8) {
    let next = code.len() + 2;
    code.extend([opcode, (0x52 - next) as u8]);
}

/// `jmp dword ptr [eax*4 + TABLE]`
fn jump(code: &mut Vec<u8>) {
    code.extend([0xff, 0x24, 0x85]);
    code.extend(TABLE.to_le_bytes());
}

#[test]
fn a_table_behind_the_code_is_followed_and_is_no_code() {
    for relocations in [true, false] {
        let graph = graph(Plain::new().bytes(relocations));
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        let found = table(&graph).unwrap();
        assert_eq!(found.encoding, ABSOLUTE_ENCODING);
        assert_eq!(found.selector, "eax");
        assert_eq!(found.guard_address, 0x40_1007);
        assert_eq!(found.default_address, Some(DEFAULT));
        assert_eq!(found.table_address, u64::from(TABLE));
        assert_eq!(found.table_file_offset, 0x455);
        assert!(found.index_remap.is_none() && found.assumptions.is_empty());
        let cases = CASES.map(u64::from);
        assert_eq!(targets(&graph), [cases[0], cases[1], cases[2], cases[0]]);
        assert_eq!(found.entries[3].entry_address, u64::from(TABLE) + 12);
        assert_eq!(found.entries[3].file_offset, 0x461);
        assert_eq!(found.entries[3].bytes, "40104000");
        // Neither the table nor the function behind it is part of this one.
        let records = graph.blocks.iter().flat_map(|block| &block.instructions);
        assert!(
            records
                .into_iter()
                .all(|record| record.address < u64::from(TABLE))
        );
    }
}

#[test]
fn the_plans_before_follow_no_table() {
    for profile in [
        AnalysisProfile::I386CallerCleanup,
        AnalysisProfile::I386Returns,
        AnalysisProfile::I386Abi,
        AnalysisProfile::PreOutputs025,
        AnalysisProfile::PreXbeKernelImports,
    ] {
        let graph = graph_under(Plain::new().bytes(true), START, profile);
        assert_eq!(refusal(&graph), "");
    }
}

#[test]
fn the_number_of_words_comes_from_the_bound() {
    // `jae` leaves the value 3 out.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3];
    default_if(&mut before, 0x73);
    jump(&mut before);
    assert_eq!(targets(&Plain::with(before).graph()).len(), 3);

    // The bound in a register: `push 3; pop ecx; cmp eax, ecx`.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x6a, 3, 0x59, 0x3b, 0xc1];
    default_if(&mut before, 0x77);
    jump(&mut before);
    assert_eq!(targets(&Plain::with(before).graph()).len(), 4);

    // `sub eax, 5` with 4 values: `sub` moves the value, and `cmp` bounds
    // what is left.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xe8, 5, 0x83, 0xf8, 3];
    default_if(&mut before, 0x77);
    jump(&mut before);
    assert_eq!(targets(&Plain::with(before).graph()).len(), 4);

    // `cmp al, 3; ja; movzx eax, al`.
    let mut before = vec![0x8a, 0x44, 0x24, 4, 0x3c, 3];
    default_if(&mut before, 0x77);
    before.extend([0x0f, 0xb6, 0xc0]);
    jump(&mut before);
    assert_eq!(targets(&Plain::with(before).graph()).len(), 4);
}

#[test]
fn a_mask_bounds_a_table_without_a_default() {
    // `mov eax, [esp + 4]; and eax, 3`.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xe0, 3];
    jump(&mut before);
    let graph = Plain::with(before).graph();
    assert_eq!(targets(&graph).len(), 4);
    assert_eq!(table(&graph).unwrap().default_address, None);

    // Bits that are not the lowest leave gaps.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xe0, 5];
    jump(&mut before);
    assert_eq!(refusal(&Plain::with(before).graph()), "");
}

#[test]
fn a_jump_without_a_bound_of_its_own_value_is_not_followed() {
    let forms: [(&str, &[u8], u8, &[u8]); 6] = [
        // `test eax, eax; ja`
        ("a test", &[0x8b, 0x44, 0x24, 4, 0x85, 0xc0], 0x77, &[]),
        // `cmp ecx, 3`
        (
            "another register",
            &[0x8b, 0x44, 0x24, 4, 0x83, 0xf9, 3],
            0x77,
            &[],
        ),
        // `cmp al, 3`, and the jump takes all of eax.
        ("a part", &[0x8b, 0x44, 0x24, 4, 0x3c, 3], 0x77, &[]),
        // `jg`: a value below zero passes.
        ("signed", &[0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3], 0x7f, &[]),
        // `mov eax, edx` behind the comparison.
        (
            "moved",
            &[0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3],
            0x77,
            &[0x8b, 0xc2],
        ),
        // `cmp eax, edx`
        ("no constant", &[0x8b, 0x44, 0x24, 4, 0x3b, 0xc2], 0x77, &[]),
    ];
    for (name, start, opcode, behind) in forms {
        let mut before = start.to_vec();
        default_if(&mut before, opcode);
        before.extend(behind);
        jump(&mut before);
        assert_eq!(refusal(&Plain::with(before).graph()), "", "{name}");
    }
}

#[test]
fn a_value_read_twice_from_memory_must_not_change_between() {
    // `cmp dword ptr [ebp - 8], 3; ja; mov eax, [ebp - 8]`
    let form = |between: &[u8]| {
        let mut before = vec![0x83, 0x7d, 0xf8, 3];
        default_if(&mut before, 0x77);
        before.extend(between);
        before.extend([0x8b, 0x45, 0xf8]);
        jump(&mut before);
        Plain::with(before).graph()
    };
    let graph = form(&[]);
    assert_eq!(targets(&graph).len(), 4);
    let [assumption] = &table(&graph).unwrap().assumptions[..] else {
        panic!("one assumption");
    };
    assert!(assumption.contains("holds the same value when the dispatch reloads it"));
    // `mov [ebp - 0x10], ecx` is another word; `mov [ebp - 6], cx` is a part
    // of this one, and `mov [ecx], edx` may be it.
    assert_eq!(targets(&form(&[0x89, 0x4d, 0xf0])).len(), 4);
    for write in [&[0x66, 0x89, 0x4d, 0xfa][..], &[0x89, 0x11]] {
        assert_eq!(refusal(&form(write)), "");
    }
}

#[test]
fn a_word_that_leads_nowhere_refuses_the_table_and_is_named() {
    let with = |word: u32| {
        let mut plain = Plain::new();
        plain.words[2] = word;
        plain.extra.push((0x1100, vec![0x0f, 0x04]));
        plain.graph()
    };
    for (word, reason) in [
        (0x40_2000, "which is no code"),
        (0x40_100b, "which is the jump's own code"),
        (TABLE + 4, "which is in the table"),
        (0x40_1002, "which is inside the instruction at 0x401000"),
    ] {
        let graph = with(word);
        assert_eq!(
            refusal(&graph),
            format!(
                "word 2 of the table at 0x{TABLE:x}, for the value 2, leads to 0x{word:x}, {reason}"
            )
        );
    }
    assert_eq!(
        refusal(&with(0x40_1100)),
        format!(
            "word 2 of the table at 0x{TABLE:x} leads to 0x401100, where no instruction starts"
        )
    );
    // The bound's own way out leads nowhere: into the comparison.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3, 0x77, 0xfd];
    jump(&mut before);
    let graph = Plain::with(before).graph();
    assert!(table(&graph).is_none());
}

#[test]
fn a_table_that_the_loader_or_the_program_may_change_is_not_followed() {
    // One word that does not move with the image.
    let mut plain = Plain::new();
    plain.rebased[1] = false;
    let reason = format!(
        "the table at 0x{TABLE:x} is not constant: \
         the loader does not move each of its words with the image"
    );
    assert_eq!(refusal(&plain.graph()), reason);

    // The same table in the writable section.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3];
    default_if(&mut before, 0x77);
    before.extend([0xff, 0x24, 0x85, 0, 0x30, 0x40, 0]);
    let bytes = |writable: bool| {
        let mut before = before.clone();
        if !writable {
            let at = before.len() - 3;
            before[at] = 0x20;
        }
        let mut bytes = Plain::with(before).bytes(false);
        for section in [0x600, 0xe00] {
            for index in 0..4 {
                bytes[section + index * 4..][..4].copy_from_slice(&CASES[index % 3].to_le_bytes());
            }
        }
        bytes
    };
    assert_eq!(targets(&graph(bytes(false))).len(), 4);
    let refused = graph(bytes(true));
    assert!(refusal(&refused).starts_with("the table at 0x403000 is not constant: "));
}

#[test]
fn a_bound_past_the_limit_is_not_followed() {
    // `cmp eax, 0x800` admits 2049 values.
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x3d, 0, 8, 0, 0];
    default_if(&mut before, 0x77);
    jump(&mut before);
    assert_eq!(
        refusal(&Plain::with(before).graph()),
        format!(
            "its bound admits 2049 values, more than the 2048 words read of the table at \
             0x{TABLE:x}"
        )
    );
}

#[test]
fn a_second_way_to_the_jump_refuses_the_table() {
    // The first case goes back to the jump behind the comparison, with 1 in
    // eax: `jmp 0x401009`.
    let mut plain = Plain::new();
    plain.extra.push((0x1040, vec![0xeb, 0xc7]));
    let graph = plain.graph();
    let reason = refusal(&graph);
    assert!(reason.contains("another path enters the range"), "{reason}");
    // Back to the comparison is a loop, as compilers make it.
    let mut plain = Plain::new();
    plain.extra.push((0x1040, vec![0xeb, 0xc2]));
    assert_eq!(targets(&plain.graph()).len(), 4);
}

/// `mov eax, [esp + 4]`, `bound`, a conditional jump over the default to
/// `jmp dword ptr [eax*4 + table]`. The default is `ret`, behind two bytes.
fn over_the_default(bound: &[u8], opcode: u8, table: u32, default: [u8; 2]) -> Plain {
    let mut before = vec![0x8b, 0x44, 0x24, 4];
    before.extend(bound);
    before.extend([opcode, 3]);
    before.extend(default);
    before.push(0xc3);
    before.extend([0xff, 0x24, 0x85]);
    before.extend(table.to_le_bytes());
    Plain::with(before)
}

const XOR_EAX: [u8; 2] = [0x33, 0xc0];

#[test]
fn a_jump_behind_the_taken_branch_of_a_bound_is_followed() {
    // `cmp eax, 3; jbe`. The last value goes to the default, which lies
    // between the comparison and the jump.
    let mut plain = over_the_default(&[0x83, 0xf8, 3], 0x76, TABLE, XOR_EAX);
    plain.words[3] = 0x40_1009;
    let bytes = plain.bytes(true);
    let graph = graph(bytes.clone());
    assert_eq!(graph.status, AnalysisStatus::Complete);
    let cases = CASES.map(u64::from);
    assert_eq!(targets(&graph), [cases[0], cases[1], cases[2], 0x40_1009]);
    let found = table(&graph).unwrap();
    assert_eq!(found.guard_address, 0x40_1007);
    assert_eq!(found.default_address, Some(0x40_1009));

    // `cmp eax, 3; jb` leaves the value 3 out.
    let below = over_the_default(&[0x83, 0xf8, 3], 0x72, TABLE, XOR_EAX);
    assert_eq!(targets(&below.graph()).len(), 3);
    // `sub eax, 4; jb`: the values 0 to 3 are below zero in the jump.
    let moved = over_the_default(&[0x83, 0xe8, 4], 0x72, TABLE + 16, XOR_EAX);
    assert_eq!(targets(&moved.graph()).len(), 4);

    // The jump need not be the first instruction there: `mov ecx, eax`.
    let mut copied = over_the_default(&[0x83, 0xf8, 3], 0x76, TABLE, XOR_EAX);
    copied.before.splice(12..12, [0x8b, 0xc8]);
    assert_eq!(targets(&copied.graph()).len(), 4);

    // The jump's block is entered by a caller too: as the function itself, or
    // by a call.
    let image = Image::open_snapshot_bytes(Path::new("tables.bin"), bytes.into()).unwrap();
    assert_eq!(infer_all(&image, &graph, true).len(), 1);
    let mut entered = graph.clone();
    entered.entry = 0x40_100c;
    assert!(infer_all(&image, &entered, true).is_empty());
    let mut called = graph;
    called.call_targets.push(0x40_100c);
    assert!(infer_all(&image, &called, true).is_empty());
}

#[test]
fn a_jump_behind_a_taken_branch_needs_the_bound_on_every_way() {
    for (name, opcode, default) in [
        // `ja`: the values past the bound go to the jump.
        ("above", 0x77, XOR_EAX),
        // `jle`: a value below zero passes.
        ("signed", 0x7e, XOR_EAX),
    ] {
        let plain = over_the_default(&[0x83, 0xf8, 3], opcode, TABLE, default);
        assert_eq!(refusal(&plain.graph()), "", "{name}");
    }
    // The default runs into the jump: `xor eax, eax; nop`.
    let mut plain = over_the_default(&[0x83, 0xf8, 3], 0x76, TABLE, XOR_EAX);
    plain.before[11] = 0x90;
    assert_eq!(refusal(&plain.graph()), "");
    // The first case goes back to the jump, with 1 in eax: `jmp 0x40100c`.
    let mut plain = over_the_default(&[0x83, 0xf8, 3], 0x76, TABLE, XOR_EAX);
    plain.extra.push((0x1040, vec![0xeb, 0xca]));
    let graph = plain.graph();
    let reason = refusal(&graph);
    assert!(reason.contains("another path enters the range"), "{reason}");
    // A word that leads to the comparison's branch or to the jump itself.
    for own in [0x40_1007, 0x40_100c] {
        let mut plain = over_the_default(&[0x83, 0xf8, 3], 0x76, TABLE, XOR_EAX);
        plain.words[1] = own;
        let graph = plain.graph();
        let reason = refusal(&graph);
        assert!(reason.contains("the jump's own code"), "{own:#x}: {reason}");
    }
}

/// The table of `Plain::new` whose first case reads the next value and goes
/// back to the jump: `mov eax, [ecx]`, `bound`, a conditional jump to
/// 0x401009, `ret`.
fn back_to_the_jump(bound: &[u8], opcode: u8) -> Plain {
    let mut plain = Plain::new();
    plain.extra.push((0x1040, vec![0xeb, 0xde]));
    let mut next = vec![0x8b, 0x01];
    next.extend(bound);
    let end = 0x20 + next.len() as u8 + 2;
    next.extend([opcode, 9u8.wrapping_sub(end), 0xc3]);
    plain.extra.push((0x1020, next));
    plain
}

fn text(graph: &FunctionGraph) -> String {
    use crate::decompile::pipeline::{Context, run};
    run(graph, &Context::current()).decompilation.text()
}

#[test]
fn a_case_may_lead_back_to_the_jump_through_the_same_bound() {
    // `cmp eax, 3; jbe` and `cmp eax, 4; jb` admit what the first bound does.
    for (bound, opcode) in [([0x83, 0xf8, 3], 0x76), ([0x83, 0xf8, 4], 0x72)] {
        let graph = back_to_the_jump(&bound, opcode).graph();
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        assert_eq!(targets(&graph).len(), 4);
        let found = table(&graph).unwrap();
        assert_eq!(found.guard_address, 0x40_1007);
        assert_eq!(found.default_address, Some(DEFAULT));
        let [other] = found.reentry_guards[..] else {
            panic!("{:?}", found.reentry_guards);
        };
        assert_eq!(other.compare_address, 0x40_1022);
        assert_eq!(other.guard_address, 0x40_1025);
        assert_eq!(other.reentry_address, 0x40_1009);
        let text = text(&graph);
        assert!(text.contains("switch ("), "{text}");
        for value in 0..4 {
            assert!(text.contains(&format!("case {value}:")), "{text}");
        }
    }
}

#[test]
fn every_way_to_the_jump_needs_the_same_bound() {
    for (name, bound, opcode) in [
        ("fewer values", &[0x83, 0xf8, 2][..], 0x76),
        ("more values", &[0x83, 0xf8, 4], 0x76),
        // `jle`: a value below zero passes.
        ("signed", &[0x83, 0xf8, 3], 0x7e),
        ("past the bound", &[0x83, 0xf8, 3], 0x77),
        // `mov eax, edx` behind the comparison.
        ("written", &[0x83, 0xf8, 3, 0x8b, 0xc2], 0x76),
        // `cmp ecx, 3`
        ("another register", &[0x83, 0xf9, 3], 0x76),
        // `and eax, 3; test eax, eax; jne`: no comparison.
        ("a mask", &[0x83, 0xe0, 3, 0x85, 0xc0], 0x75),
    ] {
        let graph = back_to_the_jump(bound, opcode).graph();
        let reason = refusal(&graph);
        assert!(
            reason.contains("another path enters the range"),
            "{name}: {reason}"
        );
    }
}

/// `mov eax, [esp + 4]; cmp eax, 3; jbe jump; mov eax, [esp + 8]; cmp eax,
/// second; jbe jump; ret; jump: jmp dword ptr [eax*4 + TABLE]`
fn two_ways(second: u8, jump_to: u8) -> Plain {
    let mut before = vec![0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 3, 0x76, 0x0a];
    before.extend([0x8b, 0x44, 0x24, 8, 0x83, 0xf8, second, 0x76, jump_to, 0xc3]);
    jump(&mut before);
    Plain::with(before)
}

#[test]
fn two_ways_that_admit_different_values_are_named() {
    let graph = two_ways(3, 1).graph();
    assert_eq!(targets(&graph).len(), 4);
    let found = table(&graph).unwrap();
    assert_eq!(found.guard_address, 0x40_1007);
    assert_eq!(found.reentry_guards[0].guard_address, 0x40_1010);
    let text = text(&graph);
    assert!(text.contains("switch ("), "{text}");
    assert_eq!(
        refusal(&two_ways(2, 1).graph()),
        "the bound at 0x401004 admits 4 values, and the one at 0x40100d, on another way to the \
         jump, 3"
    );
    // The second comparison has no `ret` behind it and runs into the jump:
    // the values past its bound get there too.
    let mut plain = two_ways(3, 1);
    plain.before[0x12] = 0x90;
    assert_eq!(refusal(&plain.graph()), "");
    // So they do where both ways of `ja` lead to the jump.
    let mut plain = two_ways(3, 0);
    plain.before.remove(0x12);
    plain.before[0x10] = 0x77;
    plain.before[8] = 9;
    assert_eq!(refusal(&plain.graph()), "");
}

/// The two tables of MSVC: `lea eax, [ecx - 0x34]; cmp eax, 7; ja`, then
/// the byte at `ecx`, not at `eax`, says the word.
struct Mapped {
    map: Vec<u8>,
    /// The address of the bytes, less 0x34, and that of the words.
    map_at: u32,
    words: Vec<u32>,
    words_at: u32,
    rebased: Vec<u32>,
}

impl Mapped {
    fn new() -> Self {
        Self {
            map: vec![0, 1, 0, 2, 2, 0, 0, 1],
            map_at: 0x40_1055,
            words: CASES.to_vec(),
            words_at: 0x40_105d,
            rebased: vec![0x105d, 0x1061, 0x1065],
        }
    }

    fn graph(self) -> FunctionGraph {
        let mut code = vec![0x8b, 0x4c, 0x24, 4, 0x8d, 0x41, 0xcc, 0x83, 0xf8, 7];
        default_if(&mut code, 0x77);
        code.extend([0x0f, 0xb6, 0x81]);
        code.extend((self.map_at - 0x34).to_le_bytes());
        self.graph_of(code, &[0x33, 0xc0, 0xc3])
    }

    /// The code up to the byte in `eax`, and the default.
    fn graph_of(self, mut code: Vec<u8>, default: &[u8]) -> FunctionGraph {
        code.extend([0xff, 0x24, 0x85]);
        code.extend(self.words_at.to_le_bytes());
        let mut pe = Pe32::new();
        pe.text(0x1000, &[0xcc; 0x100]);
        pe.text(0x1000, &code);
        for (index, start) in CASES.iter().enumerate() {
            pe.text(start - 0x40_0000, &case(index as u8 + 1));
        }
        pe.text(0x1052, default);
        // The words, then the bytes over them where a test lets them meet.
        for (index, word) in self.words.iter().enumerate() {
            pe.u32(self.words_at - 0x40_0000 + index as u32 * 4, *word);
        }
        pe.text(self.map_at - 0x40_0000, &self.map);
        for at in self.rebased {
            pe.relocate(at);
        }
        graph(pe.finish(true))
    }
}

#[test]
fn a_table_of_bytes_picks_the_word() {
    let graph = Mapped::new().graph();
    assert_eq!(
        graph.status,
        AnalysisStatus::Complete,
        "{:?}",
        graph.warnings
    );
    let found = table(&graph).unwrap();
    assert_eq!(found.selector, "eax");
    assert_eq!(found.table_address, 0x40_105d);
    let map = found.index_remap.as_ref().unwrap();
    assert_eq!((map.address, map.file_offset), (0x40_1055, 0x455));
    assert_eq!(map.bytes, "0001000202000001");
    let slots = [0, 1, 0, 2, 2, 0, 0, 1];
    assert_eq!(targets(&graph), slots.map(|slot| u64::from(CASES[slot])));
    let places: Vec<_> = found
        .entries
        .iter()
        .map(|entry| entry.entry_address)
        .collect();
    assert_eq!(places, slots.map(|slot| 0x40_105d + 4 * slot as u64));
}

/// The byte is loaded into the register that held the index, and one way out
/// returns what the register holds: the index behind the bound, the byte
/// behind the table. The jump reads the byte alone, so the two could have one
/// variable, and `switch` then tested the byte against values of the index. A
/// text of 0.2.6 keeps that; with semantic bit 88 the index is read at the jump.
#[test]
fn a_switch_behind_a_table_of_bytes_tests_the_index() {
    use crate::decompile::pipeline::{Context, run};
    use crate::decompile::profile;
    let mut mapped = Mapped::new();
    // The word of the second row is the default, a bare `ret`.
    mapped.words[1] = DEFAULT as u32;
    // mov ecx, [esp + 4]; mov eax, [ecx + 0x18]; cmp eax, 7; ja default;
    // movzx eax, byte [eax + map]
    let mut code = vec![0x8b, 0x4c, 0x24, 4, 0x8b, 0x41, 0x18, 0x83, 0xf8, 7];
    default_if(&mut code, 0x77);
    code.extend([0x0f, 0xb6, 0x80]);
    code.extend(mapped.map_at.to_le_bytes());
    let graph = mapped.graph_of(code, &[0xc3]);
    assert!(table(&graph).unwrap().index_remap.is_some());
    // Whether the variable of the switch takes the byte in front of it.
    let overwritten = |profile| {
        let text = run(&graph, &Context::for_profile(profile))
            .decompilation
            .text();
        let (before, rest) = text.split_once("switch (").expect("a switch");
        let (tested, _) = rest.split_once(')').unwrap();
        assert!(rest.contains("case 3: case 4:"), "{text}");
        assert!(before.contains(&format!("{tested} > 7")), "{text}");
        // The byte is loaded here, or in the one case that returns it.
        assert!(text.contains(&format!("({tested} + 0x401055)")), "{text}");
        let assignment = format!("{tested} = ");
        before.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with(&assignment) && line.contains("0x401055")
        })
    };
    assert!(overwritten(profile::before_outputs_027()));
    assert!(!overwritten(profile::current()));
}

#[test]
fn every_byte_must_pick_a_word_of_the_table() {
    // A byte past the words: the fourth has no relocation, so it is none.
    let mut mapped = Mapped::new();
    mapped.map[6] = 3;
    assert_eq!(
        refusal(&mapped.graph()),
        "the table at 0x40105d is not constant: \
         the loader does not move each of its words with the image"
    );
    // The loader writes to one of the bytes.
    let mut mapped = Mapped::new();
    mapped.rebased.push(0x1054);
    assert_eq!(
        refusal(&mapped.graph()),
        "the byte table at 0x401055 is not constant: the loader writes to it"
    );
    // The words begin inside the bytes, in an image that does not move.
    let mut mapped = Mapped::new();
    mapped.words_at = 0x40_105b;
    mapped.rebased.clear();
    assert_eq!(
        refusal(&mapped.graph()),
        "the byte table at 0x401055 and the table at 0x40105b overlap"
    );
}

/// A program linked for one address, or a library, with the table at file
/// offset 0xd00.
fn elf(linkage: i386_elf::Linkage, dynamic: Option<[u32; 2]>) -> FunctionGraph {
    use i386_elf::{Code, Starts, address, addresses, image};
    let table = address(linkage, 0xd00);
    let write = |code: &mut Code| {
        code.put(&[0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 2, 0x77, 0x19]);
        code.put(&[0xff, 0x24, 0x85]).put(&table.to_le_bytes());
        for value in 1..4 {
            code.put(&case(value));
        }
        code.put(&[0x33, 0xc0, 0xc3]);
    };
    let functions: [(&str, &dyn Fn(&mut Code)); 1] = [("choose", &write)];
    let mut bytes = image(linkage, false, Starts::Both, &functions);
    let entry = addresses(linkage, &functions)[0];
    for index in 0..3 {
        let word = entry + 0x10 + index as u32 * 6;
        bytes[0xd00 + index * 4..][..4].copy_from_slice(&word.to_le_bytes());
    }
    if let Some(row) = dynamic {
        // Instead of the size of a symbol, which nothing here asks for.
        for (index, word) in row.into_iter().enumerate() {
            bytes[0x1000 + 3 * 8 + index * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
    }
    graph_under(bytes, u64::from(entry), AnalysisProfile::Current)
}

#[test]
fn an_elf_program_at_a_fixed_address_has_such_tables() {
    use i386_elf::Linkage;
    let found = elf(Linkage::Fixed, None);
    assert_eq!(
        found.status,
        AnalysisStatus::Complete,
        "{:?}",
        found.warnings
    );
    assert_eq!(targets(&found), [0x804_8490, 0x804_8496, 0x804_849c]);
    assert_eq!(table(&found).unwrap().table_file_offset, 0xd00);
    // DT_TEXTREL, and DF_TEXTREL in DT_FLAGS: the loader writes to segments
    // that are not writable.
    for row in [[22, 0], [30, 4]] {
        let found = elf(Linkage::Fixed, Some(row));
        let reason = refusal(&found);
        assert!(reason.contains("text relocations"), "{reason}");
    }
    assert_eq!(targets(&elf(Linkage::Fixed, Some([30, 8]))).len(), 3);
    // The words of a library are not the addresses it runs at.
    let found = elf(Linkage::Independent, None);
    let reason = refusal(&found);
    assert!(
        reason.contains("the image has no fixed address"),
        "{reason}"
    );
}

/// A function in position-independent code, whose jump table at file offset
/// 0xd00 holds distances from the address of the image's data.
struct Independent<'a> {
    linkage: i386_elf::Linkage,
    /// The code in front of `mov eax, [esp + 4]; cmp eax, 2; ja default`.
    before: &'a dyn Fn(&mut i386_elf::Code),
    /// The code from there to the jump, of 11 bytes.
    row: [u8; 11],
    /// The first of the three cases, of 6 bytes.
    first: [u8; 6],
    /// In front of each return.
    end: &'a [u8],
    table: usize,
    /// Added to a word.
    wrong: Option<(usize, u32)>,
}

/// The distance of the table at file offset 0xd00 from the image's data.
const ROWS: [u8; 4] = (0xd00 - i386_elf::GOT as i32).to_le_bytes();

impl<'a> Independent<'a> {
    fn new(before: &'a dyn Fn(&mut i386_elf::Code)) -> Self {
        // mov eax, [ebx + eax*4 + table]; add eax, ebx; jmp eax
        let mut row = [0x8b, 0x84, 0x83, 0, 0, 0, 0, 1, 0xd8, 0xff, 0xe0];
        row[3..7].copy_from_slice(&ROWS);
        Self {
            linkage: i386_elf::Linkage::Independent,
            before,
            row,
            first: case(1),
            end: &[],
            table: 0xd00,
            wrong: None,
        }
    }

    /// The bytes of one case.
    fn size(&self) -> u32 {
        6 + self.end.len() as u32
    }

    /// The start of the first case.
    fn cases(&self) -> u32 {
        let before = i386_elf::Code::length(self.linkage, self.before);
        i386_elf::address(self.linkage, i386_elf::TEXT + before + 9 + 11)
    }

    fn graph_under(&self, profile: AnalysisProfile) -> FunctionGraph {
        use i386_elf::{Code, GOT, Starts, address, image};
        let write = |code: &mut Code| {
            (self.before)(code);
            let over = 11 + 3 * self.size() as u8;
            code.put(&[0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 2, 0x77, over]);
            code.put(&self.row);
            for case in [self.first, case(2), case(3)] {
                code.put(&case[..5]).put(self.end).put(&case[5..]);
            }
            code.put(&[0x33, 0xc0]).put(self.end).put(&[0xc3]);
        };
        let functions: [(&str, &dyn Fn(&mut Code)); 5] = [
            ("choose", &write),
            // mov ebx, [esp]; ret
            ("own_ebx", &|code| _ = code.put(&[0x8b, 0x1c, 0x24, 0xc3])),
            ("own_ecx", &|code| _ = code.put(&[0x8b, 0x0c, 0x24, 0xc3])),
            // mov ebx, [esp + 4]; ret
            ("first_word", &|code| {
                _ = code.put(&[0x8b, 0x5c, 0x24, 4, 0xc3])
            }),
            ("other", &|code| _ = code.put(&[0xc3])),
        ];
        let mut bytes = image(self.linkage, false, Starts::Both, &functions);
        for index in 0..3 {
            let mut word = self.cases() + index as u32 * self.size();
            word = word.wrapping_sub(address(self.linkage, GOT));
            if let Some((_, add)) = self.wrong.filter(|(wrong, _)| *wrong == index) {
                word = word.wrapping_add(add);
            }
            bytes[self.table + index * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        let entry = address(self.linkage, i386_elf::TEXT);
        graph_under(bytes, u64::from(entry), profile)
    }

    fn graph(&self) -> FunctionGraph {
        self.graph_under(AnalysisProfile::Current)
    }

    fn is_followed(&self) -> bool {
        let graph = self.graph();
        let Some(found) = table(&graph) else {
            assert_eq!(graph.status, AnalysisStatus::Partial);
            return false;
        };
        let data = i386_elf::address(self.linkage, i386_elf::GOT);
        assert_eq!(found.encoding, RELATIVE_ENCODING);
        assert_eq!(found.target_base, Some(u64::from(data)));
        let cases = [0, 1, 2].map(|case| u64::from(self.cases() + case * self.size()));
        assert_eq!(targets(&graph), cases);
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        true
    }
}

#[test]
fn position_independent_code_reads_its_own_address() {
    use i386_elf::{Code, Linkage};
    let by_pop = |code: &mut Code| _ = code.own_table();
    let by_function = |code: &mut Code| _ = code.table(1);
    for case in [Independent::new(&by_pop), Independent::new(&by_function)] {
        assert!(case.is_followed());
        let graph = case.graph();
        let found = table(&graph).unwrap();
        assert_eq!(found.table_address, 0xd00);
        assert_eq!(found.table_file_offset, 0xd00);
        assert_eq!(found.selector, "eax");
        assert!(found.assumptions.is_empty(), "{:?}", found.assumptions);
        for profile in [
            AnalysisProfile::PreOutputs025,
            AnalysisProfile::PreXbeKernelImports,
        ] {
            assert_eq!(refusal(&case.graph_under(profile)), "");
        }
    }
    // The same code in a program with a fixed address.
    let mut case = Independent::new(&by_pop);
    case.linkage = Linkage::Fixed;
    assert!(case.is_followed());
}

#[test]
fn a_word_may_be_added_to_the_base() {
    use i386_elf::Code;
    let before = |code: &mut Code| _ = code.own_table();
    let mut case = Independent::new(&before);
    // mov ecx, ebx; add ecx, [ebx + eax*4 + table]; jmp ecx
    let mut row = [0x89, 0xd9, 3, 0x8c, 0x83, 0, 0, 0, 0, 0xff, 0xe1];
    row[5..9].copy_from_slice(&ROWS);
    case.row = row;
    assert!(case.is_followed());
    // Added to another register than the one the words count from.
    case.row[..2].copy_from_slice(&[0x89, 0xf1]);
    assert!(!case.is_followed());
}

#[test]
fn a_function_returns_the_address_behind_its_call_in_any_register() {
    use i386_elf::{Code, GOT, TEXT};
    // call; add ecx, the image's data
    let to_data = ((GOT - TEXT - 5) as u32).to_le_bytes();
    let before = |code: &mut Code| _ = code.call(2).put(&[0x81, 0xc1]).put(&to_data);
    let mut case = Independent::new(&before);
    // mov eax, [ecx + eax*4 + table]; add eax, ecx; jmp eax
    case.row[2] = 0x81;
    case.row[8] = 0xc8;
    assert!(case.is_followed());
    // A function that returns its first argument there.
    let before = |code: &mut Code| _ = code.call(3).put(&[0x81, 0xc3]).put(&to_data);
    assert!(!Independent::new(&before).is_followed());
}

#[test]
fn a_call_keeps_the_base_where_the_convention_says_so() {
    use i386_elf::Code;
    let before = |code: &mut Code| _ = code.own_table().call(4);
    let case = Independent::new(&before);
    assert!(case.is_followed());
    assert_eq!(
        table(&case.graph()).unwrap().assumptions,
        ["ebx keeps its value across a call, as the System V i386 calling convention requires"]
    );
    // mov ecx, ebx in front of the call, and the base read from ecx.
    let before = |code: &mut Code| _ = code.own_table().put(&[0x89, 0xd9]).call(4);
    let mut case = Independent::new(&before);
    case.row[2] = 0x81;
    case.row[8] = 0xc8;
    assert!(!case.is_followed());
    // Behind the call it comes from ebx again.
    let before = |code: &mut Code| _ = code.own_table().call(4).put(&[0x89, 0xd9]);
    let mut case = Independent::new(&before);
    case.row[2] = 0x81;
    case.row[8] = 0xc8;
    assert!(case.is_followed());
    assert_eq!(table(&case.graph()).unwrap().assumptions.len(), 1);
}

#[test]
fn the_base_must_be_the_same_on_every_way() {
    use i386_elf::{Code, GOT, Linkage, address};
    // test eax, eax; je over; mov ebx, value
    let data = address(Linkage::Fixed, GOT);
    for (value, followed) in [(data, true), (data + 4, false)] {
        let before = |code: &mut Code| {
            code.own_table().put(&[0x85, 0xc0, 0x74, 5, 0xbb]);
            code.put(&value.to_le_bytes());
        };
        let mut case = Independent::new(&before);
        case.linkage = Linkage::Fixed;
        assert_eq!(case.is_followed(), followed);
    }
    // A case that changes ebx and goes back to the comparison:
    // xor ebx, ebx; jmp.
    let before = |code: &mut Code| _ = code.own_table();
    let mut case = Independent::new(&before);
    case.first = [0x33, 0xdb, 0xeb, 0, 0x90, 0x90];
    case.first[3] = (0_u8).wrapping_sub(9 + 11 + 4);
    assert!(!case.is_followed());
    // One that goes back with it as it was.
    case.first[1] = 0xc0;
    let graph = case.graph();
    assert!(table(&graph).is_some(), "{:?}", graph.warnings);
}

#[test]
fn nothing_is_known_where_a_call_enters() {
    use i386_elf::Code;
    // test eax, eax; je over; call over; nop
    let before = |code: &mut Code| {
        code.own_table();
        code.put(&[0x85, 0xc0, 0x74, 6, 0xe8, 1, 0, 0, 0, 0x90]);
    };
    assert!(!Independent::new(&before).is_followed());
    // The call of the function behind it leaves the base alone.
    let before = |code: &mut Code| {
        code.own_table().put(&[0x85, 0xc0, 0x74, 6]).call(4);
        code.put(&[0x90]);
    };
    assert!(Independent::new(&before).is_followed());
}

#[test]
fn a_distance_that_leads_nowhere_refuses_the_table() {
    use i386_elf::{Code, GOT};
    let before = |code: &mut Code| _ = code.own_table();
    let mut case = Independent::new(&before);
    case.wrong = Some((1, 0x10_0000));
    let target = case.cases() + 6 + 0x10_0000;
    assert_eq!(
        refusal(&case.graph()),
        format!(
            "word 1 of the table at 0xd00, for the value 1, leads to 0x{target:x}, which is no \
             code"
        )
    );
    // The program may write to the table.
    let mut case = Independent::new(&before);
    case.table = 0x1080;
    case.row[3..7].copy_from_slice(&(0x1080 - GOT as i32).to_le_bytes());
    let graph = case.graph();
    let reason = refusal(&graph);
    assert!(
        reason.starts_with("the table at 0x1080 is not constant: "),
        "{reason}"
    );
}

/// `sub esp, 0x1c`, the base in ebx, `mov [esp + 0xc], ebx`, `middle`, and
/// `mov ebx, [esp + 0xc]`: whether the table is followed, and what that rests
/// on.
fn through_the_frame(
    middle: &[u8],
    calls: bool,
    end: &[u8],
) -> std::result::Result<Vec<String>, String> {
    use i386_elf::Code;
    let before = |code: &mut Code| {
        code.put(&[0x83, 0xec, 0x1c]).own_table();
        code.put(&[0x89, 0x5c, 0x24, 0xc]).put(middle);
        if calls {
            code.call(4);
        }
        code.put(&[0x33, 0xdb, 0x8b, 0x5c, 0x24, 0xc]);
    };
    let mut case = Independent::new(&before);
    case.end = end;
    if case.is_followed() {
        return Ok(table(&case.graph()).unwrap().assumptions.clone());
    }
    Err(refusal(&case.graph()).to_owned())
}

/// `add esp, 0x1c`
const RELEASE: [u8; 3] = [0x83, 0xc4, 0x1c];
const OWN_WORD: &str = "the frame word 0x10 bytes below the return address keeps its value across \
                        calls and writes elsewhere, as its address is never taken";

#[test]
fn the_base_may_wait_in_a_word_of_the_frame() {
    let rests = |middle: &[u8], calls| through_the_frame(middle, calls, &RELEASE);
    assert_eq!(rests(&[], false), Ok(vec![]));
    let esp = "esp keeps its value across a call, as every return of the function confirms";
    assert_eq!(
        rests(&[], true),
        Ok(vec![esp.to_owned(), OWN_WORD.to_owned()])
    );
    for (middle, own_word) in [
        // mov [eax], ecx; mov [eax + ecx*4], edx
        (&[0x89, 8, 0x89, 0x14, 0x88][..], true),
        // mov [esp + 8], eax; mov [esp + 0x10], eax
        (&[0x89, 0x44, 0x24, 8, 0x89, 0x44, 0x24, 0x10], false),
        // lea ecx, [esp + 8]; mov [ecx], eax
        (&[0x8d, 0x4c, 0x24, 8, 0x89, 1], false),
        // and dword ptr [esp + 0x10], 0; fstp dword ptr [esp + 8]
        (&[0x83, 0x64, 0x24, 0x10, 0, 0xd9, 0x5c, 0x24, 8], false),
        // push eax; pop ecx
        (&[0x50, 0x59], false),
        // lea edi, [esp + 0x10]; mov ecx, 2; rep stosd
        (
            &[0x8d, 0x7c, 0x24, 0x10, 0xb9, 2, 0, 0, 0, 0xf3, 0xab],
            false,
        ),
        // lea edi, [esp]; mov ecx, 3; rep stosd
        (&[0x8d, 0x3c, 0x24, 0xb9, 3, 0, 0, 0, 0xf3, 0xab], false),
    ] {
        let expected = if own_word {
            vec![OWN_WORD.to_owned()]
        } else {
            vec![]
        };
        assert_eq!(rests(middle, false), Ok(expected), "{middle:02x?}");
    }
}

#[test]
fn a_word_of_the_frame_that_may_change_is_no_base() {
    let refused = |middle: &[u8], calls| {
        assert_eq!(
            through_the_frame(middle, calls, &RELEASE),
            Err(String::new()),
            "{middle:02x?}"
        );
    };
    // mov [esp + 0xc], eax, on one of two ways: test eax, eax; je
    refused(&[0x89, 0x44, 0x24, 0xc], false);
    refused(&[0x85, 0xc0, 0x74, 4, 0x89, 0x44, 0x24, 0xc], false);
    // The bytes that end in it or begin in it.
    refused(&[0x89, 0x44, 0x24, 0xa], false);
    refused(&[0x88, 0x44, 0x24, 0xf], false);
    // add dword ptr [esp + 0xc], 4
    refused(&[0x83, 0x44, 0x24, 0xc, 4], false);
    // lea ecx, [esp + 0xc], in front of a call and of a write
    refused(&[0x8d, 0x4c, 0x24, 0xc], true);
    refused(&[0x8d, 0x4c, 0x24, 0xc, 0x89, 1], false);
    // mov [esp + eax*4 + 0xc], ecx
    refused(&[0x89, 0x4c, 0x84, 0xc], false);
    // lea edi, [esp + 8]; mov ecx, 2; rep stosd, and with any count
    refused(&[0x8d, 0x7c, 0x24, 8, 0xb9, 2, 0, 0, 0, 0xf3, 0xab], false);
    refused(&[0x8d, 0x7c, 0x24, 8, 0xf3, 0xab], false);
}

#[test]
fn the_word_must_be_written_on_every_way() {
    use i386_elf::Code;
    // test eax, eax; je over; mov [esp + 0xc], ebx
    for (jump, followed) in [(0x74, false), (0x90, true)] {
        let before = |code: &mut Code| {
            code.put(&[0x83, 0xec, 0x1c]).own_table();
            let over = if jump == 0x74 { 4 } else { 0x90 };
            code.put(&[0x85, 0xc0, jump, over, 0x89, 0x5c, 0x24, 0xc]);
            code.put(&[0x33, 0xdb, 0x8b, 0x5c, 0x24, 0xc]);
        };
        let mut case = Independent::new(&before);
        case.end = &RELEASE;
        assert_eq!(case.is_followed(), followed);
    }
}

#[test]
fn the_place_of_the_stack_pointer_must_be_known() {
    // Each return finds esp 4 bytes too low.
    let off = [0x83, 0xc4, 0x18];
    assert_eq!(through_the_frame(&[], true, &off), Err(String::new()));
    // and esp, -16; sub esp, eax, which no return shows
    for middle in [[0x83, 0xe4, 0xf0], [0x29, 0xc4, 0x90]] {
        let found = through_the_frame(&middle, false, &RELEASE);
        assert_eq!(found, Err(String::new()), "{middle:02x?}");
    }
    // One way pushes a word more: test eax, eax; je over; push eax
    let found = through_the_frame(&[0x85, 0xc0, 0x74, 1, 0x50], false, &RELEASE);
    assert_eq!(found, Err(String::new()));
}

#[test]
fn a_function_that_never_returns_does_not_show_where_its_words_are() {
    // jmp to itself, in front of each return
    let end = [0xeb, 0xfe];
    assert_eq!(through_the_frame(&[], false, &end), Ok(vec![]));
    assert_eq!(
        through_the_frame(&[], true, &end),
        Err(
            "the base of its table comes from the frame, and no return of the function shows \
             that its calls leave esp as it was"
                .to_owned()
        )
    );
}

#[test]
fn arguments_are_no_words_of_the_function() {
    use i386_elf::Code;
    // mov [esp], ebx; call; mov ebx, [esp]
    let before = |code: &mut Code| {
        code.put(&[0x83, 0xec, 0x1c]).own_table();
        code.put(&[0x89, 0x1c, 0x24]).call(4);
        code.put(&[0x33, 0xdb, 0x8b, 0x1c, 0x24]);
    };
    let mut case = Independent::new(&before);
    case.end = &RELEASE;
    assert!(!case.is_followed());
    // mov [esp + 8], ebx, where the word at esp is not written for the call.
    let before = |code: &mut Code| {
        code.put(&[0x83, 0xec, 0x1c]).own_table();
        code.put(&[0x89, 0x5c, 0x24, 8]).call(4);
        code.put(&[0x33, 0xdb, 0x8b, 0x5c, 0x24, 8]);
    };
    let mut case = Independent::new(&before);
    case.end = &RELEASE;
    assert!(case.is_followed());
    // push eax in front of the call makes it the second argument.
    let before = |code: &mut Code| {
        code.put(&[0x83, 0xec, 0x1c]).own_table();
        code.put(&[0x89, 0x1c, 0x24, 0x50]).call(4);
        code.put(&[0x59, 0x33, 0xdb, 0x8b, 0x1c, 0x24]);
    };
    let mut case = Independent::new(&before);
    case.end = &RELEASE;
    assert!(!case.is_followed());
}

#[test]
fn a_frame_register_names_the_words_too() {
    use i386_elf::Code;
    // push ebp; mov ebp, esp; sub esp, 0x18; mov [ebp - 0xc], ebx; call;
    // mov ebx, [ebp - 0xc]; leave in front of each return
    for (end, followed) in [(&[0xc9][..], true), (&[0x90], false)] {
        let before = |code: &mut Code| {
            code.put(&[0x55, 0x89, 0xe5, 0x83, 0xec, 0x18]).own_table();
            code.put(&[0x89, 0x5d, 0xf4]).call(4);
            code.put(&[0x33, 0xdb, 0x8b, 0x5d, 0xf4]);
        };
        let mut case = Independent::new(&before);
        case.end = end;
        assert_eq!(case.is_followed(), followed);
        if followed {
            assert_eq!(
                table(&case.graph()).unwrap().assumptions,
                [
                    "ebp keeps its value across a call, as the System V i386 calling convention \
                     requires",
                    OWN_WORD
                ]
            );
        }
    }
}
