//! The jump tables compilers write for a dense `switch` in 32-bit x86 code.
//! With the table at a fixed address:
//!
//! ```text
//!     cmp   eax, N                    ; the bound, any register or operand
//!     ja    default
//!     jmp   dword ptr [eax*4 + T]     ; a word of T is an address
//! ```
//!
//! or with `jbe` to the last line in place of `ja`, the default behind it, or
//! with a byte for each value in front, which says the word to take:
//!
//! ```text
//!     movzx eax, byte ptr [eax + M]
//!     jmp   dword ptr [eax*4 + T]
//! ```
//!
//! Position-independent ELF code keeps the address of the image's data in a
//! register ([`flow`]), and the words are distances from there:
//!
//! ```text
//!     mov   eax, dword ptr [ebx + eax*4 + T - B]
//!     add   eax, ebx                  ; ebx = B
//!     jmp   eax
//! ```
//!
//! Where the register is needed for something else, the code keeps `B` in a
//! word of its frame.
//!
//! A table without a comparison is read where `and eax, 2^k - 1` in the same
//! code leaves no value it has no word for.
//!
//! The code from the comparison to the jump is one straight run, but for that
//! `jbe`, and nothing else leads into it but other comparisons that let the
//! same values through, as a loop has them that tests its next value at its
//! end. What its registers and stack words
//! hold is followed there value by value ([`Values`]), so it does not matter
//! which register holds the value, nor that MSVC compares `x - 52` and reads
//! the bytes at `M + x`. The number of words comes from the bound alone, never
//! from the look of the words behind them. Every word must be constant
//! (`Image::read_i386_table`) and lead to code. Where one does not there is no
//! table, the jump stays unresolved, and [`refusals`] says which word it was.

use std::collections::HashMap;
use std::ops::Range;

use iced_x86::{
    Code, ConditionCode, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register, UsedMemory,
};

use crate::analysis::{Block, FunctionGraph, InstructionRecord, only_reads_own_address};
use crate::image::{I386TableWords, Image};
use crate::jump_table::{
    Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, MAX_DISPATCH_INSTRUCTIONS,
    MAX_GUARDED_ENTRIES, ReentryGuardEvidence, remapped_rows,
};
use crate::x86_32_abi::decode;

mod flow;

pub(crate) const ABSOLUTE_ENCODING: &str = "x86_32_absolute_u32";
/// Distances from [`JumpTableEvidence::target_base`].
pub(crate) const RELATIVE_ENCODING: &str = "x86_32_base_relative_i32";
const WORD_BYTES: usize = 4;
/// The words of a frame that are followed, at most.
const MAX_WORDS: usize = 23;

/// A jump whose table is bounded, but not one that can be followed.
struct Refusal {
    jump_address: u64,
    reason: String,
}

/// Every table of the function that can be followed. A graph that is not
/// `finished` may lack the returns of the function, which are behind the
/// tables.
pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph, finished: bool) -> Vec<Dispatch> {
    candidates(image, graph, finished)
        .filter_map(Result::ok)
        .collect()
}

/// Whether an instruction is the first of the block of an i386 jump whose
/// bound stands in another one. A way to it has the bound, and the range that
/// no other way may enter starts behind its first byte.
pub(crate) fn starts_range(dispatch: &Dispatch, address: u64) -> bool {
    dispatch.evidence.encoding.starts_with("x86_32_")
        && address.checked_add(1) == Some(dispatch.protected_start)
}

/// Whether two recoveries of a jump read the same words for the same values.
/// They may name other bounds: a way that starts in a case is known only once
/// the table is followed.
pub(crate) fn same_rows(a: &Dispatch, b: &Dispatch) -> bool {
    let (x, y) = (&a.evidence, &b.evidence);
    [ABSOLUTE_ENCODING, RELATIVE_ENCODING].contains(&x.encoding.as_str())
        && a.jump_address == b.jump_address
        && x.encoding == y.encoding
        && x.table_address == y.table_address
        && x.target_base == y.target_base
        && x.index_remap == y.index_remap
        && x.entries == y.entries
}

/// For each unresolved jump of a finished graph whose bound is proven, why its
/// table is not followed: the address of the jump, and the reason.
pub(crate) fn refusals(image: &Image, graph: &FunctionGraph) -> Vec<(u64, String)> {
    candidates(image, graph, true)
        .filter_map(|found| match found {
            Err(refusal) => Some((refusal.jump_address, refusal.reason)),
            // Read, and not taken: the graph with it was refused.
            Ok(table) => (!has_table(graph, table.jump_address)).then(|| {
                let reason = undecodable_row(image, &table.evidence).unwrap_or_else(|| {
                    format!(
                        "the {} words of the table at 0x{:x} lead to code, but another path \
                         enters the range between the bound and the jump, or that code \
                         contradicts the rest of the function",
                        table.evidence.entries.len(),
                        table.evidence.table_address
                    )
                });
                (table.jump_address, reason)
            }),
        })
        .collect()
}

fn has_table(graph: &FunctionGraph, jump: u64) -> bool {
    graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .any(|record| record.address == jump && record.jump_table.is_some())
}

fn undecodable_row(image: &Image, table: &JumpTableEvidence) -> Option<String> {
    table.entries.iter().find_map(|row| {
        let bytes = image.read_code(row.target_address, 15).ok();
        let starts = bytes.is_some_and(|bytes| {
            let mut decoder = iced_x86::Decoder::new(32, &bytes, iced_x86::DecoderOptions::NONE);
            !decoder.decode().is_invalid()
        });
        (!starts).then(|| {
            format!(
                "word {} of the table at 0x{:x} leads to 0x{:x}, where no instruction starts",
                row.index, table.table_address, row.target_address
            )
        })
    })
}

fn candidates<'a>(
    image: &'a Image,
    graph: &'a FunctionGraph,
    finished: bool,
) -> impl Iterator<Item = Result<Dispatch, Refusal>> + 'a {
    let mut tools = None;
    let mut starts = None;
    graph.blocks.iter().filter_map(move |block| {
        let record = block.instructions.last()?;
        if record.flow != "indirect_branch" || record.pe_import.is_some() {
            return None;
        }
        let jump = decode(record).filter(|jump| jump.code() == Code::Jmp_rm32)?;
        let (ways, factory) =
            tools.get_or_insert_with(|| (WaysIn::of(graph), InstructionInfoFactory::new()));
        // Only position-independent code jumps to an address it has computed;
        // for PE32, compute cross-block constants lazily only when the local
        // pass finds no bound (e.g. register-held bounds like `lea ecx, [ebx+3]`
        // defined in a dominating block).
        if starts.is_none() && image.info.format == "elf" && jump.op0_kind() == OpKind::Register {
            starts = Some(flow::Starts::of(image, graph, factory));
        }
        let nothing = flow::Starts::default();
        let leading = ways.leading_to(graph, block);
        let try_resolve = |active_starts: &flow::Starts,
                           factory: &mut InstructionInfoFactory|
         -> Option<Result<Bounded, String>> {
            match leading.as_slice() {
                [] => bounded(image, None, block, &jump, active_starts, factory).map(Ok),
                [way] if !way.unconditional => {
                    bounded(image, Some(*way), block, &jump, active_starts, factory).map(Ok)
                }
                ways => match bounded(image, None, block, &jump, active_starts, factory) {
                    Some(found) => Some(Ok(found)),
                    None => on_every_way(image, block, &jump, ways, active_starts, factory),
                },
            }
        };
        let found = match try_resolve(starts.as_ref().unwrap_or(&nothing), factory) {
            Some(found) => Some(found),
            None if starts.is_none() => {
                starts = Some(flow::Starts::of(image, graph, factory));
                try_resolve(starts.as_ref().unwrap_or(&nothing), factory)
            }
            None => None,
        }?;
        let active_starts = starts.as_ref().unwrap_or(&nothing);
        let read = found.and_then(|found| {
            if finished && !active_starts.returns && found.rests & 1 << ESP != 0 {
                return Err(
                    "the base of its table comes from the frame, and no return of the \
                     function shows that its calls leave esp as it was"
                        .to_owned(),
                );
            }
            found.read(image, graph, &active_starts.words)
        });
        Some(read.map_err(|reason| Refusal {
            jump_address: jump.ip(),
            reason,
        }))
    })
}

/// A jump through a word that a bounded value picks.
struct Bounded {
    /// The comparison or the mask.
    bound: u64,
    /// The conditional jump of a comparison, and where it leaves to.
    guard: Option<(u64, u64)>,
    selector: String,
    /// The jump reads the compared operand from memory a second time.
    reread: bool,
    /// The values are `0..count`.
    count: u64,
    /// The word for value 0, or for byte 0 with a table of bytes in front.
    words: u32,
    /// The byte for value 0.
    bytes: Option<u32>,
    /// What the words are distances from, where they are no addresses.
    base: Option<u32>,
    /// See [`Linear::rests`].
    rests: u32,
    jump: u64,
    /// The addresses of the code from the bound to the end of the jump, in two
    /// parts where the bound stands in a block before the jump's.
    own: [Range<u64>; 2],
    /// The bounds of the other ways to the jump.
    others: Vec<ReentryGuardEvidence>,
}

/// The dispatch of a block that several ways lead to: each has a comparison
/// of its own that lets the same values through to the same words, or sets
/// the selector to a constant index within the guarded table's range (e.g.
/// `xor ecx, ecx; jmp dispatch` bypassing a `cmp ecx, N; ja default` guard).
fn on_every_way<'a>(
    image: &Image,
    block: &Block,
    jump: &Instruction,
    ways: &[WayIn<'a>],
    starts: &flow::Starts,
    factory: &mut InstructionInfoFactory,
) -> Option<Result<Bounded, String>> {
    // A branch whose two ways both lead to the jump bounds nothing.
    let mut guarded_ways: Vec<(Bounded, u64)> = Vec::new();
    let mut constant_ways: Vec<WayIn<'a>> = Vec::new();
    for &way in ways {
        if !way.unconditional
            && let Some(found) = bounded(image, Some(way), block, jump, starts, factory)
            && let Some((branch, default)) = found.guard
            && default != block.start
        {
            guarded_ways.push((found, branch));
        } else if way.unconditional {
            constant_ways.push(way);
        } else {
            return None;
        }
    }
    let mut guarded_iter = guarded_ways.into_iter();
    let (mut found, _) = guarded_iter.next()?;
    for (other, branch) in guarded_iter {
        if (&other.selector, other.words, other.bytes, other.base)
            != (&found.selector, found.words, found.bytes, found.base)
        {
            return None;
        }
        if other.count != found.count {
            return Some(Err(format!(
                "the bound at 0x{:x} admits {} values, and the one at 0x{:x}, on another way \
                 to the jump, {}",
                found.bound, found.count, other.bound, other.count
            )));
        }
        found.rests |= other.rests;
        found.reread |= other.reread;
        found.others.push(ReentryGuardEvidence {
            compare_address: other.bound,
            guard_address: branch,
            bridge_start: branch,
            reentry_address: block.start,
        });
    }
    for way in constant_ways {
        if way.before.start > block.start {
            return None;
        }
        let (rests, reread) = constant_way_in_bounds(
            image,
            way,
            block,
            jump,
            starts,
            factory,
            found.words,
            found.bytes,
            found.base,
            found.count,
        )?;
        let last_addr = way.before.instructions.last()?.address;
        found.rests |= rests;
        found.reread |= reread;
        found.others.push(ReentryGuardEvidence {
            compare_address: way.before.start,
            guard_address: last_addr,
            bridge_start: last_addr,
            reentry_address: block.start,
        });
    }
    Some(Ok(found))
}

/// Checks whether a predecessor block entering `block` evaluates `jump`'s table
/// lookup to a constant in-bounds row (`0 <= index < count`) of the guarded
/// table `(expected_words, expected_bytes, expected_base)`.
#[allow(clippy::too_many_arguments)]
fn constant_way_in_bounds(
    image: &Image,
    way: WayIn<'_>,
    block: &Block,
    jump: &Instruction,
    starts: &flow::Starts,
    factory: &mut InstructionInfoFactory,
    expected_words: u32,
    expected_bytes: Option<u32>,
    expected_base: Option<u32>,
    count: u64,
) -> Option<(u32, bool)> {
    if block.instructions.len() > MAX_DISPATCH_INSTRUCTIONS {
        return None;
    }
    let mut values = Values::starting(starts.at(way.before), &starts.words);
    for record in &way.before.instructions {
        values.step(image, decode(record).as_ref(), factory);
    }
    for record in &block.instructions[..block.instructions.len() - 1] {
        values.step(image, decode(record).as_ref(), factory);
    }
    let target = values.operand(jump, 0)?;
    let (Definition::Load { address, bytes: 4 }, 1) = (values.definition(target), target.scale)
    else {
        return None;
    };
    let base = (target.add != 0).then_some(target.add);
    if base != expected_base {
        return None;
    }
    if let Some(expected_map) = expected_bytes {
        // Remapped table: `movzx reg, byte ptr [idx + map]; jmp [reg*4 + words]`.
        if address.scale != 4 || address.add != expected_words {
            return None;
        }
        let Definition::Load {
            address: byte_addr,
            bytes: 1,
        } = values.definition(address)
        else {
            return None;
        };
        let slot = byte_addr.value()?;
        let index = u64::from(slot.wrapping_sub(expected_map));
        if index >= count {
            return None;
        }
        let rests = target.rests | address.rests | byte_addr.rests;
        return Some((rests, false));
    }
    let slot = address.value()?;
    let delta = slot.wrapping_sub(expected_words);
    if delta % 4 != 0 || u64::from(delta / 4) >= count {
        return None;
    }
    let rests = target.rests | address.rests;
    Some((rests, false))
}

/// A block that leads to the start of another.
#[derive(Clone, Copy)]
struct WayIn<'a> {
    before: &'a Block,
    /// Through the taken branch at its end, not by running into the other.
    taken: bool,
    /// Through an unconditional direct jump at its end.
    unconditional: bool,
}

/// Which blocks of a graph lead to a start, by index. The entry has no row,
/// nor has a start that the function itself calls.
struct WaysIn(HashMap<u64, Vec<usize>>);

impl WaysIn {
    fn of(graph: &FunctionGraph) -> Self {
        let mut ways: HashMap<u64, Vec<usize>> = HashMap::with_capacity(graph.blocks.len());
        for (index, block) in graph.blocks.iter().enumerate() {
            for &start in &block.successors {
                let ways = ways.entry(start).or_default();
                if ways.last() != Some(&index) {
                    ways.push(index);
                }
            }
        }
        for start in graph.call_targets.iter().chain([&graph.entry]) {
            ways.remove(start);
        }
        Self(ways)
    }

    /// The ways to the start of a block, that of the code in front of it
    /// first. None where one of them can have no bound: the entry, a call, or
    /// a jump without a condition.
    fn leading_to<'a>(&self, graph: &'a FunctionGraph, block: &Block) -> Vec<WayIn<'a>> {
        let indexes = self.0.get(&block.start).into_iter().flatten();
        let ways = indexes.map(|&index| WayIn::between(&graph.blocks[index], block));
        let mut ways: Vec<_> = ways.collect::<Option<_>>().unwrap_or_default();
        ways.sort_by_key(|way| way.taken);
        ways
    }
}

impl<'a> WayIn<'a> {
    fn between(before: &'a Block, block: &Block) -> Option<Self> {
        let last = before.instructions.last()?;
        let taken = last.address.checked_add(u64::from(last.size)) != Some(block.start);
        if !taken {
            return Some(Self {
                before,
                taken: false,
                unconditional: false,
            });
        }
        if conditional_branch(last).is_some_and(|branch| branch.near_branch_target() == block.start)
        {
            return Some(Self {
                before,
                taken: true,
                unconditional: false,
            });
        }
        decode(last)
            .filter(|jmp| {
                jmp.flow_control() == FlowControl::UnconditionalBranch
                    && jmp.op0_kind() == OpKind::NearBranch32
                    && jmp.near_branch_target() == block.start
            })
            .map(|_| Self {
                before,
                taken: true,
                unconditional: true,
            })
    }
}

fn bounded(
    image: &Image,
    way: Option<WayIn>,
    block: &Block,
    jump: &Instruction,
    starts: &flow::Starts,
    factory: &mut InstructionInfoFactory,
) -> Option<Bounded> {
    if block.instructions.len() > MAX_DISPATCH_INSTRUCTIONS {
        return None;
    }
    let first = way.map_or(block, |way| way.before);
    let mut values = Values::starting(starts.at(first), &starts.words);
    let mut guard = None;
    if let Some(WayIn { before, taken, .. }) = way {
        let test = test_of(&before.instructions);
        for (index, record) in before.instructions.iter().enumerate() {
            let instruction = decode(record);
            match &test {
                Some((at, tested, branch)) if *at == index => {
                    values.note_test(tested);
                    guard = Guard::of(&mut values, tested, branch, taken);
                    if tested.mnemonic() != Mnemonic::Cmp {
                        values.step(image, instruction.as_ref(), factory);
                        values.note_test(tested);
                    }
                }
                _ => values.step(image, instruction.as_ref(), factory),
            }
        }
    }
    for record in &block.instructions[..block.instructions.len() - 1] {
        values.step(image, decode(record).as_ref(), factory);
    }
    let target = values.operand(jump, 0)?;
    // The jump goes to a word as it stands in the table, or that far from a
    // constant.
    let (Definition::Load { address, bytes: 4 }, 1) = (values.definition(target), target.scale)
    else {
        return None;
    };
    let base = (target.add != 0).then_some(target.add);
    if address.scale != 4 || base.is_some() && image.info.format != "elf" {
        return None;
    }
    // The word is picked by a value of its own or by a byte that one picks.
    let picked = match values.definition(address) {
        Definition::Load { address, bytes: 1 } if address.scale == 1 => Some(address),
        _ => None,
    };
    let rests = target.rests | address.rests | picked.map_or(0, |address| address.rests);
    let found = |symbol: u32, first: u32| {
        // The value 0 stands for `symbol = first`.
        if address.symbol == symbol {
            let words = address.add.wrapping_add(first.wrapping_mul(4));
            return Some((words, None));
        }
        picked
            .filter(|address| address.symbol == symbol)
            .map(|byte| (address.add, Some(byte.add.wrapping_add(first))))
    };
    let (jump, end) = (jump.ip(), jump.next_ip());
    // The bound may stand in the block of the jump or in the one before.
    let own = |bound: u64| {
        let last = way.and_then(|way| way.before.instructions.last());
        match last.map(|last| last.address + u64::from(last.size)) {
            Some(last) if !(block.start..end).contains(&bound) => [bound..last, block.start..end],
            _ => [bound..end, end..end],
        }
    };
    if let Some(guard) = guard
        && let Some((words, bytes)) = found(guard.symbol, guard.first)
    {
        return Some(Bounded {
            bound: guard.compare,
            guard: Some((guard.branch, guard.default)),
            selector: guard.selector,
            reread: values.recalled.contains(&guard.symbol),
            count: guard.count,
            words,
            bytes,
            base,
            rests: rests | guard.rests,
            jump,
            own: own(guard.compare),
            others: Vec::new(),
        });
    }
    // A test of the masked value may rule out some that the mask admits.
    let masks = values.masks.iter().rev();
    let mut masks = masks.filter(|mask| !values.tested.contains(&mask.symbol));
    masks.find_map(|mask| {
        let (words, bytes) = found(mask.symbol, 0)?;
        Some(Bounded {
            bound: mask.address,
            guard: None,
            selector: mask.register.clone(),
            reread: values.recalled.contains(&mask.symbol),
            count: 1 << mask.bits,
            words,
            bytes,
            base,
            rests,
            jump,
            own: own(mask.address),
            others: Vec::new(),
        })
    })
}

fn conditional_branch(record: &InstructionRecord) -> Option<Instruction> {
    decode(record).filter(|branch| {
        branch.flow_control() == FlowControl::ConditionalBranch
            && branch.op0_kind() == OpKind::NearBranch32
    })
}

/// The instruction whose flags the conditional jump at the end of a block
/// tests, by its index, and that jump.
fn test_of(records: &[InstructionRecord]) -> Option<(usize, Instruction, Instruction)> {
    let (last, before) = records.split_last()?;
    let branch = conditional_branch(last)?;
    before.iter().enumerate().rev().find_map(|(index, record)| {
        let instruction = decode(record)?;
        (instruction.rflags_modified() != 0).then_some((index, instruction, branch))
    })
}

/// A comparison with a constant that lets the values `0..count` of
/// `symbol - first` through.
struct Guard {
    compare: u64,
    branch: u64,
    default: u64,
    selector: String,
    symbol: u32,
    first: u32,
    count: u64,
    rests: u32,
}

impl Guard {
    /// `taken`: the jump is behind the taken branch.
    fn of(
        values: &mut Values,
        compare: &Instruction,
        branch: &Instruction,
        taken: bool,
    ) -> Option<Self> {
        let above = match (branch.condition_code(), taken) {
            (ConditionCode::a, false) | (ConditionCode::be, true) => 1,
            (ConditionCode::ae, false) | (ConditionCode::b, true) => 0,
            _ => return None,
        };
        // `sub` sets the flags of a `cmp` of the same operands.
        if !matches!(compare.mnemonic(), Mnemonic::Cmp | Mnemonic::Sub) {
            return None;
        }
        let compared = values.operand(compare, 0)?;
        let memory = compare.op0_kind() == OpKind::Memory;
        let bytes = if memory {
            compare.memory_size().size()
        } else {
            compare.op0_register().size()
        };
        // The constant may stand in a register: `push 9; pop ecx`.
        let constant = values.operand(compare, 1)?;
        let bound = constant.value()? & (u32::MAX >> (32 - bytes * 8));
        let count = u64::from(bound) + above;
        (compared.scale == 1 && count != 0).then(|| Self {
            compare: compare.ip(),
            branch: branch.ip(),
            default: if taken {
                branch.next_ip()
            } else {
                branch.near_branch_target()
            },
            selector: if memory {
                "memory".to_owned()
            } else {
                format!("{:?}", compare.op0_register()).to_ascii_lowercase()
            },
            symbol: compared.symbol,
            first: compared.add.wrapping_neg(),
            count,
            rests: compared.rests | constant.rests,
        })
    }
}

impl Bounded {
    fn read(
        self,
        image: &Image,
        graph: &FunctionGraph,
        followed: &[u32],
    ) -> Result<Dispatch, String> {
        let table = u64::from(self.words);
        if self.count > MAX_GUARDED_ENTRIES {
            return Err(format!(
                "its bound admits {} values, more than the {MAX_GUARDED_ENTRIES} words read of \
                 the table at 0x{table:x}",
                self.count
            ));
        }
        let count = self.count as usize;
        let kind = match self.base {
            None => I386TableWords::Addresses,
            Some(_) => I386TableWords::Bytes,
        };
        let words = |address: u64, len: usize| {
            image
                .read_i386_table(address, len, kind)
                .map_err(|error| format!("the table at 0x{address:x} is not constant: {error:#}"))
        };
        // The word each value takes, its place in the table and in the file.
        let (rows, spans, index_remap);
        match self.bytes {
            None => {
                let (offset, bytes) = words(table, count * WORD_BYTES)?;
                rows = bytes
                    .chunks_exact(WORD_BYTES)
                    .enumerate()
                    .map(|(slot, word)| {
                        (slot, offset, u32::from_le_bytes(word.try_into().unwrap()))
                    })
                    .collect::<Vec<_>>();
                spans = vec![table..table + bytes.len() as u64];
                index_remap = None;
            }
            Some(map) => {
                let map = u64::from(map);
                let mut refused = None;
                let read = remapped_rows(map, self.count, table, |address, len| {
                    let read = if address == map {
                        image
                            .read_i386_table(address, len, I386TableWords::Bytes)
                            .map_err(|error| {
                                format!(
                                    "the byte table at 0x{address:x} is not constant: {error:#}"
                                )
                            })
                    } else {
                        words(address, len)
                    };
                    read.map_err(|reason| refused = Some(reason)).ok()
                })
                .ok_or_else(|| {
                    refused.unwrap_or_else(|| {
                        format!("the byte table at 0x{map:x} and the table at 0x{table:x} overlap")
                    })
                })?;
                rows = (0..count)
                    .map(|value| {
                        let (slot, word) = read.target_row(value).expect("a row for each byte");
                        let word = u32::from_le_bytes(word);
                        (usize::from(slot), read.target_file_offset, word)
                    })
                    .collect();
                spans = vec![
                    map..map + self.count,
                    table..table + read.target_rows.len() as u64,
                ];
                index_remap = Some(IndexRemapEvidence {
                    address: map,
                    file_offset: read.remap_file_offset,
                    bytes: crate::analysis::hex(&read.remap_bytes),
                });
            }
        }
        // MSVC lays a table behind the code of its function. Its bytes are
        // no code: neither is there an instruction in them, nor does a word
        // lead there.
        let records = || graph.blocks.iter().flat_map(|block| &block.instructions);
        for span in &spans {
            if let Some(record) = records().find(|record| {
                record.address < span.end
                    && span.start < record.address.saturating_add(u64::from(record.size))
            }) {
                return Err(format!(
                    "the table at 0x{:x} runs into the instruction at 0x{:x}",
                    span.start, record.address
                ));
            }
        }
        let problem = |target: u64| {
            if self.own.iter().any(|code| code.contains(&target)) {
                Some("which is the jump's own code".to_owned())
            } else if spans.iter().any(|span| span.contains(&target)) {
                Some("which is in the table".to_owned())
            } else if !image.is_executable_address(target) {
                Some("which is no code".to_owned())
            } else {
                instruction_over(graph, target)
                    .map(|at| format!("which is inside the instruction at 0x{at:x}"))
            }
        };
        let default_address = self.guard.map(|(_, default)| default);
        if let Some(default) = default_address
            && let Some(problem) = problem(default)
        {
            return Err(format!(
                "a value past its bound leads to 0x{default:x}, {problem}"
            ));
        }
        let mut entries = Vec::with_capacity(rows.len());
        for (index, (slot, file_offset, word)) in rows.into_iter().enumerate() {
            let target_address = u64::from(word.wrapping_add(self.base.unwrap_or(0)));
            if let Some(problem) = problem(target_address) {
                return Err(format!(
                    "word {slot} of the table at 0x{table:x}, for the value {index}, leads to \
                     0x{target_address:x}, {problem}"
                ));
            }
            let offset = (slot * WORD_BYTES) as u64;
            entries.push(JumpTableEntry {
                index: index as u32,
                entry_address: table + offset,
                file_offset: file_offset + offset,
                bytes: crate::analysis::hex(&word.to_le_bytes()),
                target_address,
            });
        }
        let mut assumptions = Vec::new();
        if self.reread {
            assumptions.push(
                "the compared memory operand holds the same value when the dispatch reloads it"
                    .to_owned(),
            );
        }
        for (index, name) in REGISTER_NAMES.iter().enumerate() {
            if self.rests & 1 << index != 0 {
                let reason = match index {
                    ESP => "every return of the function confirms",
                    _ => "the System V i386 calling convention requires",
                };
                assumptions.push(format!("{name} keeps its value across a call, as {reason}"));
            }
        }
        for (index, &word) in followed.iter().enumerate() {
            if self.rests & 1 << (FIRST_WORD + index) != 0 {
                let place = word as i32;
                let side = if place < 0 { "below" } else { "above" };
                assumptions.push(format!(
                    "the frame word 0x{:x} bytes {side} the return address keeps its value \
                     across calls and writes elsewhere, as its address is never taken",
                    place.unsigned_abs()
                ));
            }
        }
        let table_file_offset = entries[0].file_offset - (entries[0].entry_address - table);
        Ok(Dispatch {
            jump_address: self.jump,
            // Of two parts the second, behind its start: a way there needs a
            // bound (`WaysIn`), and is read again on the graph with the table.
            // What leads into the first part splits its block, which leaves
            // no bound.
            protected_start: match &self.own {
                [only, none] if none.is_empty() => only.start,
                [_, second] => second.start,
            } + 1,
            compare_address: self.bound,
            evidence: JumpTableEvidence {
                encoding: match self.base {
                    None => ABSOLUTE_ENCODING,
                    Some(_) => RELATIVE_ENCODING,
                }
                .to_owned(),
                selector: self.selector,
                guard_address: self.guard.map_or(self.bound, |(branch, _)| branch),
                alternate_guard_address: None,
                reentry_guards: self.others,
                default_address,
                table_address: table,
                table_file_offset,
                target_base: self.base.map(u64::from),
                index_remap,
                selector_proof: None,
                entries,
                assumptions,
            },
        })
    }
}

/// The instruction of the graph that `address` lies in, but does not start.
fn instruction_over(graph: &FunctionGraph, address: u64) -> Option<u64> {
    let after = graph.blocks.partition_point(|block| block.start <= address);
    let records = &graph.blocks[after.checked_sub(1)?].instructions;
    let after = records.partition_point(|record| record.address <= address);
    let record = &records[after.checked_sub(1)?];
    (record.address != address && address < record.address + u64::from(record.size))
        .then_some(record.address)
}

/// `symbol * scale + add`, as 32-bit code computes it: modulo 2^32. A
/// constant is `add` alone, with `scale` 0 and symbol 0.
#[derive(Clone, Copy, Debug)]
struct Linear {
    symbol: u32,
    scale: u32,
    add: u32,
    /// How the value is known, not which it is: a bit for each register that
    /// calls are taken to keep, by its number, then one for each word of the
    /// frame that is followed, and [`OWN_ADDRESS`].
    rests: u32,
}

/// The bit in [`Linear::rests`] of the first word of the frame.
const FIRST_WORD: usize = 8;
/// The value is made of an address that the code read of itself.
const OWN_ADDRESS: u32 = 1 << (FIRST_WORD + MAX_WORDS);
/// The symbol of the stack pointer where the function starts, which is the
/// address of the return address.
const FRAME: u32 = 9;

impl PartialEq for Linear {
    fn eq(&self, other: &Self) -> bool {
        (self.symbol, self.scale, self.add) == (other.symbol, other.scale, other.add)
    }
}

impl Eq for Linear {}

impl Linear {
    fn constant(value: u32) -> Self {
        Self {
            symbol: 0,
            scale: 0,
            add: value,
            rests: 0,
        }
    }

    fn symbol(symbol: u32) -> Self {
        Self {
            symbol,
            scale: 1,
            add: 0,
            rests: 0,
        }
    }

    /// The address at this distance from the return address.
    fn in_frame(distance: u32) -> Self {
        Self {
            add: distance,
            ..Self::symbol(FRAME)
        }
    }

    /// The distance from the return address, for an address in the frame.
    fn distance(self) -> Option<u32> {
        ((self.symbol, self.scale) == (FRAME, 1)).then_some(self.add)
    }

    /// The value, known as far as `other` is.
    fn resting_on(self, other: Self) -> Self {
        Self {
            rests: self.rests | other.rests,
            ..self
        }
    }

    fn times(self, factor: u32) -> Self {
        let scale = self.scale.wrapping_mul(factor);
        Self {
            symbol: if scale == 0 { 0 } else { self.symbol },
            scale,
            add: self.add.wrapping_mul(factor),
            rests: self.rests,
        }
    }

    /// `None` where the two depend on different symbols.
    fn plus(self, other: Self) -> Option<Self> {
        if self.scale != 0 && other.scale != 0 && self.symbol != other.symbol {
            return None;
        }
        let scale = self.scale.wrapping_add(other.scale);
        Some(Self {
            symbol: if scale == 0 {
                0
            } else {
                self.symbol.max(other.symbol)
            },
            scale,
            add: self.add.wrapping_add(other.add),
            rests: self.rests | other.rests,
        })
    }

    fn value(self) -> Option<u32> {
        (self.scale == 0).then_some(self.add)
    }
}

/// What a symbol stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Definition {
    Unknown,
    /// The low bits of a value, the others zero.
    Low {
        of: Linear,
        bits: u32,
    },
    /// The bytes at an address, zero-extended.
    Load {
        address: Linear,
        bytes: u32,
    },
}

/// A mask of the low bits.
struct Mask {
    symbol: u32,
    bits: u32,
    address: u64,
    register: String,
}

/// What the registers and the memory words that a straight run of
/// instructions wrote or read hold. Two registers hold the same value where
/// they hold the same [`Linear`]; a value the run does not explain gets a
/// symbol of its own.
struct Values<'a> {
    registers: [Linear; 8],
    /// By symbol. Symbol 0 is the constant 1's, and never looked up.
    definitions: Vec<Definition>,
    /// Words of memory by address and size, as far as no later write can have
    /// changed them.
    memory: Vec<(Linear, u32, Linear)>,
    /// The symbols read from memory where the run had read or written the
    /// same word before.
    recalled: Vec<u32>,
    masks: Vec<Mask>,
    /// The symbols a comparison or the jump behind the run tests.
    tested: Vec<u32>,
    /// The words of the frame that are followed, by their distance from the
    /// return address.
    words: &'a [u32],
    /// The words of the frame written since the last call.
    written: Vec<u32>,
    noted: Noted,
}

/// What the instructions of a function say of its frame. All places are
/// distances from the return address.
#[derive(Default)]
struct Noted {
    /// Words where an address made of the code's own is stored.
    stored: Vec<u32>,
    /// Places whose address the code computes, for more than to read or write
    /// there.
    taken: Vec<u32>,
    /// The place of the stack pointer is not known everywhere, or a return
    /// finds it at another place than the return address.
    lost: bool,
    returns: bool,
}

impl Noted {
    fn add(&mut self, other: Self) {
        self.stored.extend(other.stored);
        self.taken.extend(other.taken);
        self.lost |= other.lost;
        self.returns |= other.returns;
    }
}

const ECX: usize = 1;
const ESP: usize = 4;
const EBP: usize = 5;
const REGISTER_NAMES: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];

/// Whether a function of the System V i386 calling convention gives a
/// register back as it was, the stack pointer aside.
fn is_preserved(index: usize) -> bool {
    matches!(REGISTER_NAMES[index], "ebx" | "ebp" | "esi" | "edi")
}

/// The register that a function returns the address behind its call in:
/// `mov ebx, dword ptr [esp]; ret`, as compilers write it for each register.
fn returns_own_address(image: &Image, function: u64) -> Option<usize> {
    let bytes = image.read_code(function, 4).ok()?;
    let &[0x8b, operands, 0x24, 0xc3] = bytes.as_slice() else {
        return None;
    };
    let register = usize::from(operands >> 3 & 7);
    (operands & 0xc7 == 4 && register != ESP).then_some(register)
}

/// The number of a 32-bit general register.
fn full(register: Register) -> Option<usize> {
    (register.size() == 4 && register.is_gpr()).then(|| register.number())
}

/// Whether bits 8 to 15 are read or written, not the low ones.
fn is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    )
}

impl<'a> Values<'a> {
    /// With what is known at the start of the run.
    fn starting(state: &flow::State, words: &'a [u32]) -> Self {
        let known = words.iter().zip(&state.words);
        Self {
            registers: std::array::from_fn(|index| {
                state.registers[index].unwrap_or(Linear::symbol(index as u32 + 1))
            }),
            definitions: vec![Definition::Unknown; FRAME as usize + 1],
            memory: known
                .filter_map(|(&word, &value)| Some((Linear::in_frame(word), 4, value?)))
                .collect(),
            recalled: Vec::new(),
            masks: Vec::new(),
            tested: Vec::new(),
            words,
            written: Vec::new(),
            noted: Noted::default(),
        }
    }

    /// The registers and the words of the frame that hold a constant or an
    /// address in the frame.
    fn state(&self) -> flow::State {
        let same_later = |value: &Linear| value.value().is_some() || value.distance().is_some();
        let words = self.words.iter();
        flow::State {
            registers: self.registers.map(|value| Some(value).filter(same_later)),
            words: words
                .map(|&word| self.known(Linear::in_frame(word), 4).filter(same_later))
                .collect(),
        }
    }

    /// Give a register a value. The address of a place in the frame may be
    /// used for anything then, unless it is the stack pointer's.
    fn assign(&mut self, index: usize, value: Linear) {
        if index != ESP {
            self.noted.taken.extend(value.distance());
        }
        self.registers[index] = value;
    }

    fn define(&mut self, definition: Definition) -> Linear {
        self.definitions.push(definition);
        Linear::symbol(self.definitions.len() as u32 - 1)
    }

    fn unknown(&mut self) -> Linear {
        self.define(Definition::Unknown)
    }

    fn definition(&self, value: Linear) -> Definition {
        self.definitions[value.symbol as usize]
    }

    /// How many low bits of a value may be other than zero, as far as its
    /// definition says.
    fn width(&self, value: Linear) -> u32 {
        match self.definition(value) {
            Definition::Low { bits, .. } if (value.scale, value.add) == (1, 0) => bits,
            Definition::Load { bytes, .. } if (value.scale, value.add) == (1, 0) => bytes * 8,
            _ => 32,
        }
    }

    /// The low `bits` of a value, the same symbol each time.
    fn low(&mut self, of: Linear, bits: u32) -> Linear {
        if let Some(value) = of.value() {
            return Linear::constant(value & ((1 << bits) - 1)).resting_on(of);
        }
        if self.width(of) <= bits {
            return of;
        }
        let definition = Definition::Low { of, bits };
        match self.definitions.iter().position(|&old| old == definition) {
            Some(symbol) => Linear::symbol(symbol as u32),
            None => self.define(definition),
        }
        .resting_on(of)
    }

    /// The address of a memory operand, where the segment has no base of its
    /// own.
    fn address(&self, instruction: &Instruction) -> Option<Linear> {
        if matches!(instruction.memory_segment(), Register::FS | Register::GS) {
            return None;
        }
        let register = |register: Register| match register {
            Register::None => Some(Linear::constant(0)),
            register => full(register).map(|index| self.registers[index]),
        };
        let base = register(instruction.memory_base())?;
        let index = register(instruction.memory_index())?.times(instruction.memory_index_scale());
        base.plus(index)?
            .plus(Linear::constant(instruction.memory_displacement32()))
    }

    fn known(&self, address: Linear, bytes: u32) -> Option<Linear> {
        let mut words = self.memory.iter();
        words
            .find(|(at, size, _)| *at == address && *size == bytes)
            .map(|(_, _, value)| *value)
    }

    fn load(&mut self, address: Linear, bytes: u32) -> Linear {
        if let Some(value) = self.known(address, bytes) {
            self.recalled.push(value.symbol);
            return value.resting_on(address);
        }
        // A value of its own, whatever the address is known by.
        let value = self.define(Definition::Load { address, bytes });
        self.memory.push((address, bytes, value));
        value
    }

    /// A write forgets every word but those whose address differs from its
    /// own by a constant that keeps the two apart, and the words of the frame
    /// that are followed: no address leads there that the function does not
    /// name.
    fn store(&mut self, address: Option<Linear>, bytes: u32, value: Linear) {
        self.noted.taken.extend(value.distance());
        self.overwrite(address, Some(bytes));
        let Some(address) = address else {
            return;
        };
        if bytes == 4 {
            self.written.extend(address.distance());
        }
        let value = value.resting_on(address);
        self.memory.push((address, bytes, value));
    }

    /// Forget what a write of so many bytes at the address may change, or of
    /// any number from there up.
    fn overwrite(&mut self, address: Option<Linear>, bytes: Option<u32>) {
        let to_frame = address.is_some_and(|address| address.distance().is_some());
        self.retain(|at, size, followed| {
            let address =
                address.filter(|address| (at.symbol, at.scale) == (address.symbol, address.scale));
            let Some(address) = address else {
                return (followed && !to_frame).then_some(true);
            };
            let behind = at.add.wrapping_sub(address.add);
            let apart = match bytes {
                Some(bytes) => behind >= bytes,
                None => (behind as i32) < 0,
            };
            (apart && address.add.wrapping_sub(at.add) >= size).then_some(false)
        });
    }

    /// Keep the words for which `keep` gives something: whether the value of
    /// the word rests from there on on its being followed. It gets the
    /// address, the size, and whether it is a word of the frame that is
    /// followed and holds a constant.
    fn retain(&mut self, keep: impl Fn(Linear, u32, bool) -> Option<bool>) {
        let words = self.words;
        self.memory.retain_mut(|(at, size, value)| {
            let word = at
                .distance()
                .filter(|_| *size == 4 && value.value().is_some())
                .and_then(|place| words.iter().position(|&word| word == place));
            let kept = keep(*at, *size, word.is_some());
            if let (Some(true), Some(word)) = (kept, word) {
                value.rests |= 1 << (FIRST_WORD + word);
            }
            kept.is_some()
        });
    }

    /// The value of an operand of 8, 16 or 32 bits, zero-extended.
    fn operand(&mut self, instruction: &Instruction, operand: u32) -> Option<Linear> {
        match instruction.op_kind(operand) {
            OpKind::Register => {
                let register = instruction.op_register(operand);
                if !register.is_gpr() || is_high_byte(register) {
                    return None;
                }
                let value = self.registers[full(register.full_register32())?];
                Some(match register.size() {
                    4 => value,
                    size => self.low(value, size as u32 * 8),
                })
            }
            OpKind::Memory => {
                let bytes = instruction.memory_size().size() as u32;
                if !matches!(bytes, 1 | 2 | 4) {
                    return None;
                }
                let address = self.address(instruction)?;
                Some(self.load(address, bytes))
            }
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32 => {
                Some(Linear::constant(instruction.immediate(operand) as u32))
            }
            _ => None,
        }
    }

    /// Remember what the registers of an instruction whose flags are tested
    /// hold.
    fn note_test(&mut self, instruction: &Instruction) {
        for operand in 0..instruction.op_count() {
            let value = match instruction.op_kind(operand) {
                OpKind::Register => self.operand(instruction, operand),
                OpKind::Memory => self.address(instruction).and_then(|address| {
                    let bytes = instruction.memory_size().size() as u32;
                    self.known(address, bytes)
                }),
                _ => None,
            };
            self.tested.extend(value.map(|value| value.symbol));
        }
    }

    /// A call of position-independent code. It may read its own address:
    /// `call` of the next instruction, which takes it from the stack, or of a
    /// function that returns it in a register. Any other comes back with the
    /// constants and the places of the frame in the registers that the calling
    /// convention preserves, and with the words of the frame that are
    /// followed.
    fn call(&mut self, image: &Image, call: &Instruction) {
        let next = Linear {
            rests: OWN_ADDRESS,
            ..Linear::constant(call.next_ip() as u32)
        };
        let target = (call.op0_kind() == OpKind::NearBranch32).then(|| call.near_branch_target());
        let size = call.len() as u64;
        if let Some(target) = target {
            let to_next = only_reads_own_address(image, call.ip(), size, target);
            let register = returns_own_address(image, target);
            if to_next || register.is_some() {
                let top = self.registers[ESP].plus(Linear::constant(4_u32.wrapping_neg()));
                self.store(top, 4, next);
                match register {
                    Some(register) if !to_next => self.assign(register, next),
                    _ => self.registers[ESP] = top.unwrap_or_else(|| self.unknown()),
                }
                return;
            }
        }
        // The callee may write to its arguments, which are the words the
        // function has written for it from the top of the stack up, and to
        // all below.
        let written = std::mem::take(&mut self.written);
        match self.registers[ESP].distance() {
            Some(top) => {
                let mut end = top;
                while written.contains(&end) {
                    end = end.wrapping_add(4);
                }
                self.retain(|at, _, followed| {
                    let above = |place: u32| place.wrapping_sub(end) as i32 >= 0;
                    (followed && at.distance().is_some_and(above)).then_some(true)
                });
            }
            None => self.memory.clear(),
        }
        for index in 0..self.registers.len() {
            let value = self.registers[index];
            let known = match index {
                ESP => value.distance().is_some(),
                _ => is_preserved(index) && (value.value().is_some() || value.distance().is_some()),
            };
            self.registers[index] = if known {
                Linear {
                    rests: value.rests | 1 << index,
                    ..value
                }
            } else {
                self.unknown()
            };
        }
    }

    fn step(
        &mut self,
        image: &Image,
        instruction: Option<&Instruction>,
        factory: &mut InstructionInfoFactory,
    ) {
        if let Some(instruction) = instruction {
            self.note_place(instruction);
        }
        self.take(image, instruction, factory);
        self.noted.lost |= self.registers[ESP].distance().is_none();
    }

    /// Note what an instruction says of the frame before it runs: a return,
    /// and an operand in an object of the frame that a value picks.
    fn note_place(&mut self, instruction: &Instruction) {
        if instruction.flow_control() == FlowControl::Return {
            self.noted.returns = true;
            self.noted.lost |= self.registers[ESP] != Linear::in_frame(0);
        }
        let place =
            |register: Register| full(register).and_then(|index| self.registers[index].distance());
        let (base, index) = (instruction.memory_base(), instruction.memory_index());
        let object = match (place(base), place(index)) {
            (Some(object), _) if index != Register::None => Some(object),
            (_, Some(object)) => Some(object),
            _ => None,
        };
        let distance = instruction.memory_displacement32();
        let object = object.map(|object| object.wrapping_add(distance));
        self.noted.taken.extend(object);
    }

    fn take(
        &mut self,
        image: &Image,
        instruction: Option<&Instruction>,
        factory: &mut InstructionInfoFactory,
    ) {
        if let Some(instruction) = instruction {
            let flow = instruction.flow_control();
            if matches!(flow, FlowControl::Call | FlowControl::IndirectCall)
                && image.info.format == "elf"
            {
                self.call(image, instruction);
                return;
            }
            // Such an instruction leaves the block and changes nothing.
            if matches!(
                flow,
                FlowControl::UnconditionalBranch
                    | FlowControl::IndirectBranch
                    | FlowControl::Return
            ) || self.follow(instruction).is_some()
            {
                return;
            }
        }
        let written = instruction.filter(|instruction| {
            matches!(
                instruction.flow_control(),
                FlowControl::Next | FlowControl::ConditionalBranch
            )
        });
        let Some(instruction) = written else {
            // A call, or nothing known at all.
            for index in 0..self.registers.len() {
                self.registers[index] = self.unknown();
            }
            self.memory.clear();
            return;
        };
        let writes = |access| {
            !matches!(
                access,
                OpAccess::None | OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
            )
        };
        let info = factory.info(instruction);
        for used in info.used_memory() {
            if writes(used.access()) {
                let address = self.used_address(used);
                let bytes = self.written_bytes(instruction, used);
                self.overwrite(address, bytes);
                self.written.extend(address.and_then(Linear::distance));
            }
        }
        for used in info.used_registers() {
            if writes(used.access())
                && let Some(index) = full(used.register().full_register32())
            {
                let moved = instruction.stack_pointer_increment();
                let value = (index == ESP && moved != 0)
                    .then(|| self.registers[ESP].plus(Linear::constant(moved as u32)));
                self.registers[index] = value.flatten().unwrap_or_else(|| self.unknown());
            }
        }
    }

    fn used_address(&self, used: &UsedMemory) -> Option<Linear> {
        if matches!(used.segment(), Register::FS | Register::GS) {
            return None;
        }
        let register = |register: Register| match register {
            Register::None => Some(Linear::constant(0)),
            register => full(register).map(|index| self.registers[index]),
        };
        register(used.base())?
            .plus(register(used.index())?.times(used.scale()))?
            .plus(Linear::constant(used.displacement() as u32))
    }

    /// The bytes an instruction writes, as far as their number is known. With
    /// a repeat prefix it is `ecx` times the operand, upwards as the calling
    /// convention sets the direction.
    fn written_bytes(&self, instruction: &Instruction, used: &UsedMemory) -> Option<u32> {
        let (size, count) = if instruction.has_rep_prefix() || instruction.has_repne_prefix() {
            // The size of all the operands together is unknown to the decoder.
            (instruction.memory_size(), self.registers[ECX].value()?)
        } else {
            (used.memory_size(), 1)
        };
        let one = u32::try_from(size.size()).ok()?;
        one.checked_mul(count).filter(|&bytes| bytes != 0)
    }

    /// The effect of the instructions such code is made of. `None` for any
    /// other, before anything is changed.
    fn follow(&mut self, instruction: &Instruction) -> Option<()> {
        if instruction.has_rep_prefix() || instruction.has_repne_prefix() {
            return None;
        }
        let register = (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register)
            .then(|| instruction.op0_register());
        let wide = register.and_then(full);
        let value = match instruction.mnemonic() {
            Mnemonic::Cmp | Mnemonic::Test => {
                self.note_test(instruction);
                return Some(());
            }
            Mnemonic::Nop => return Some(()),
            Mnemonic::Mov if instruction.op0_kind() == OpKind::Memory => {
                let bytes = instruction.memory_size().size() as u32;
                let value = self.operand(instruction, 1)?;
                let address = self.address(instruction);
                if bytes == 4 && value.value().is_some() && value.rests & OWN_ADDRESS != 0 {
                    let word = address.and_then(Linear::distance);
                    self.noted.stored.extend(word);
                }
                self.store(address, bytes, value);
                return Some(());
            }
            Mnemonic::Mov | Mnemonic::Movzx if wide.is_some() => self.operand(instruction, 1)?,
            // The rest of the register may hold zero.
            Mnemonic::Mov => {
                let register = register.filter(|register| register.is_gpr())?;
                let index = full(register.full_register32())?;
                let before = self.registers[index].value()?;
                if is_high_byte(register) || before >> (register.size() * 8) != 0 {
                    return None;
                }
                self.registers[index] = self.operand(instruction, 1)?;
                return Some(());
            }
            Mnemonic::Lea => {
                wide?;
                self.address(instruction)?
            }
            Mnemonic::Add => {
                let before = self.registers[wide?];
                before.plus(self.operand(instruction, 1)?)?
            }
            Mnemonic::Sub => {
                let before = self.registers[wide?];
                before.plus(self.operand(instruction, 1)?.times(u32::MAX))?
            }
            Mnemonic::Inc => self.registers[wide?].plus(Linear::constant(1))?,
            Mnemonic::Dec => self.registers[wide?].plus(Linear::constant(u32::MAX))?,
            Mnemonic::Shl => {
                let before = self.registers[wide?];
                let shift = self.operand(instruction, 1)?.value()?;
                before.times(1 << (shift & 31))
            }
            Mnemonic::Xor => {
                wide?;
                let same = instruction.op1_kind() == OpKind::Register
                    && instruction.op1_register() == instruction.op0_register();
                same.then(|| Linear::constant(0))?
            }
            Mnemonic::And => {
                let before = self.registers[wide?];
                let mask = self.operand(instruction, 1)?.value()?;
                let bits = mask.trailing_ones();
                if mask == 0 || mask.checked_shr(bits).unwrap_or(0) != 0 || bits == 32 {
                    return None;
                }
                let value = self.low(before, bits);
                if value.value().is_none() {
                    self.masks.push(Mask {
                        symbol: value.symbol,
                        bits: self.width(value),
                        address: instruction.ip(),
                        register: format!("{:?}", instruction.op0_register()).to_ascii_lowercase(),
                    });
                }
                value
            }
            Mnemonic::Leave if instruction.code() == Code::Leaved => {
                let top = self.registers[EBP];
                self.registers[ESP] = top.plus(Linear::constant(4))?;
                self.load(top, 4)
            }
            Mnemonic::Push if instruction.stack_pointer_increment() == -4 => {
                let value = self.operand(instruction, 0)?;
                let top = self.registers[ESP].plus(Linear::constant(4_u32.wrapping_neg()))?;
                self.registers[ESP] = top;
                self.store(Some(top), 4, value);
                return Some(());
            }
            Mnemonic::Pop if wide.is_some() => {
                let top = self.registers[ESP];
                self.registers[ESP] = top.plus(Linear::constant(4))?;
                self.load(top, 4)
            }
            _ => return None,
        };
        let index = match instruction.mnemonic() {
            Mnemonic::Leave => EBP,
            _ => wide?,
        };
        self.assign(index, value);
        Some(())
    }
}

#[cfg(test)]
#[path = "i386_jump_table_tests.rs"]
mod tests;
