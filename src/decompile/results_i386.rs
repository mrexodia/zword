//! Results of 32-bit x86 functions that EAX alone does not hold.
//!
//! What the code and the declarations say of them is `x86_32_results`. This
//! module turns it into what the text of one function shows and leaves out:
//!
//! - A function that returns 64 bits is declared `uint64_t` and shows both
//!   halves at each return ([`Left::pair`], by the pair-results layer).
//! - Where the text would show EAX and the caller may read more, the
//!   function is partial: a return with a value in EDX that nothing else in
//!   the function reads, a call or a jump whose callee returns 64 bits or a
//!   floating-point value that the function hands on, a floating-point
//!   result of its own.
//!
//! Its own declaration, where the database has one, decides before the code.
//!
//! The same reasons say where a call leaves out a number that its callee takes
//! in an XMM register ([`numbers_not_shown`]).

use std::collections::BTreeSet;

use super::calls::{Callee, CalleeSource};
use super::hir::{Function, Issue, IssueKind, MAX_ISSUES};
use super::pair_results::{Evidence, PairConvention, Plan};
use super::pipeline::GraphSideInfo;
use super::protos;
use crate::analysis::FunctionGraph;
use crate::ir::{Effect, FunctionIr};
use crate::x86_32_abi::{decode, own_graph};
use crate::x86_32_results::{Declared, Leaves, Results, declared, declared_import, left_by_import};

/// What the text of a 32-bit x86 function has to say of its results.
#[derive(Debug, Clone, Default)]
pub(super) struct Left {
    /// The returns that show EDX, or name it.
    pub pair: Option<Plan>,
    /// The instructions that leave a floating-point result.
    pub(super) floating: BTreeSet<u64>,
    /// Whether `st0` returns were observed and rendered from lifted x87 IR.
    pub(super) rendered_st0: bool,
    /// What the text does not show, by instruction.
    pub reasons: Vec<(u64, String)>,
    /// Whether a reason, here or of a jump to an import
    /// (`calls::i386::unknown_tail_arguments`), says that a second half in EDX
    /// is not shown. The rule for all 32-bit code
    /// (`pair_results::name_handed_on`) then has nothing to add.
    pub second_half: bool,
}

/// Whether the rules here are for functions of `side`'s image.
pub(super) fn applies(side: &GraphSideInfo) -> bool {
    side.format == "pe" && side.architecture == "i386"
}

/// What a call, or a jump out of the function, leaves beside EAX.
fn left_by(
    record: &crate::analysis::InstructionRecord,
    instruction: &iced_x86::Instruction,
    callees: &[(u64, Leaves)],
) -> Option<Leaves> {
    if let Some(import) = &record.pe_import {
        return left_by_import(&import.target);
    }
    let target = direct_target(instruction)?;
    callees
        .iter()
        .find(|&&(callee, _)| callee == target)
        .map(|&(_, leaves)| leaves)
}

fn direct_target(instruction: &iced_x86::Instruction) -> Option<u64> {
    (instruction.op0_kind() == iced_x86::OpKind::NearBranch32)
        .then(|| instruction.near_branch_target())
}

fn results(graph: &FunctionGraph, callees: &[(u64, Leaves)]) -> Results {
    Results::of(graph, &mut |record, instruction| {
        left_by(record, instruction, callees)
    })
}

/// Notes in `side` what the functions at `starts` leave, which the graph of
/// `whole` followed a jump into and the text leaves out as functions of
/// their own.
pub(super) fn note_left_out(side: &mut GraphSideInfo, whole: &FunctionIr, starts: &[u64]) {
    if !applies(side) {
        return;
    }
    let Some(mut graph) = own_graph(whole) else {
        return;
    };
    for &start in starts {
        graph.entry = start;
        let known = side
            .callee_leaves
            .iter()
            .any(|&(callee, _)| callee == start);
        if !known && let Some(leaves) = results(&graph, &side.callee_leaves).leaves {
            side.callee_leaves.push((start, leaves));
        }
    }
}

/// Reads what the text of the function `ir` has to say of its results.
/// The second answer is whether a value of EDX made for the caller passes a
/// call that keeps the register ([`keep_second`]).
pub(super) fn read(
    ir: &FunctionIr,
    side: &GraphSideInfo,
    callees: &dyn CalleeSource,
) -> (Left, bool) {
    let mut left = Left::default();
    if !applies(side) {
        return (left, false);
    }
    let Some(graph) = own_graph(ir) else {
        return (left, false);
    };
    let results = results(&graph, &side.callee_leaves);
    let own = callees
        .prototype(&Callee::Address(ir.entry))
        .and_then(|prototype| protos::by_row_id(protos::RowId(prototype.row)))
        .filter(|row| !row.is_unprototyped())
        .map(|row| declared(row.return_type()));
    let (pair, handed_pairs) = match own {
        Some(Declared::Word | Declared::Structure | Declared::Leaves(Leaves::St0)) => (None, false),
        Some(Declared::Leaves(_)) => {
            // EDX of a callee that the function hands on has no text.
            let returned = results.leaves == Some(Leaves::Pair);
            if !returned {
                left.second_half = true;
                left.reasons.push((
                    ir.entry,
                    "the function returns 64 bits in EDX and EAX, which the text does not show"
                        .to_owned(),
                ));
            }
            let every = || Plan {
                convention: PairConvention::I386,
                written: results.returns.clone(),
                returns: results.returns.clone(),
                evidence: Evidence::Returned,
                received: None,
            };
            (returned.then(every), false)
        }
        Some(Declared::Unknown) | None if results.leaves == Some(Leaves::Pair) => {
            let proven = Plan {
                convention: PairConvention::I386,
                written: results.second.clone(),
                returns: results.returns.clone(),
                evidence: Evidence::Returned,
                received: None,
            };
            (Some(proven), false)
        }
        Some(Declared::Unknown) | None => {
            let named = (!results.second.is_empty()).then(|| Plan {
                convention: PairConvention::I386,
                written: results.second.clone(),
                returns: results.second.clone(),
                evidence: Evidence::Unknown,
                received: None,
            });
            (named, true)
        }
    };
    left.pair = pair;
    left.floating.clone_from(&results.floating);
    if own == Some(Declared::Leaves(Leaves::St0)) && results.leaves != Some(Leaves::St0) {
        left.reasons.push((
            ir.entry,
            "the function returns a floating-point value in ST0, which the text does not show"
                .to_owned(),
        ));
    }
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let handed = results
            .handed_on
            .iter()
            .find(|handed| handed.address == record.address)
            .filter(|handed| {
                handed_pairs || !matches!(handed.leaves, Leaves::Pair | Leaves::PairMaybe)
            });
        left.second_half |=
            handed.is_some_and(|handed| matches!(handed.leaves, Leaves::Pair | Leaves::PairMaybe));
        let what = match (&record.pe_import, handed) {
            // `calls::i386::unknown_tail_arguments` says it of a jump.
            (Some(_), Some(handed)) if handed.jump => continue,
            (Some(import), _)
                if decode(record).is_some_and(|instruction| {
                    instruction.flow_control() == iced_x86::FlowControl::IndirectCall
                }) && declared_import(&import.target) == Some(Declared::Structure) =>
            {
                Declared::Structure.returns()
            }
            (_, Some(handed)) => Some(handed.leaves.returns()),
            _ => None,
        };
        let Some(what) = what else { continue };
        let kind = match handed {
            Some(handed) if handed.jump => "tail call",
            _ => "call",
        };
        let target = decode(record).as_ref().and_then(direct_target);
        let callee = match target.filter(|_| record.pe_import.is_none()) {
            Some(target) => format!("the function at 0x{target:x}"),
            None => "the import".to_owned(),
        };
        left.reasons.push((
            record.address,
            format!("32-bit {kind}: {callee} {what}, which the text does not show"),
        ));
    }
    left.reasons.extend(numbers_not_shown(ir, &graph, side));
    (left, results.past_kept)
}

/// The calls, and the jumps out of the function, whose callee takes a value in
/// an XMM register. The conventions that 32-bit calls are shown with do not
/// use one, so the text of the call leaves it out. A call that is shown as what
/// its callee does (`x86_32_abi::inline`) leaves nothing out.
fn numbers_not_shown(
    ir: &FunctionIr,
    graph: &FunctionGraph,
    side: &GraphSideInfo,
) -> Vec<(u64, String)> {
    if side.callee_taken.is_empty() {
        return Vec::new();
    }
    let lifted = ir.blocks.iter().flat_map(|block| &block.instructions);
    let records = graph.blocks.iter().flat_map(|block| &block.instructions);
    let mut found = Vec::new();
    for (lifted, record) in lifted.zip(records) {
        let Some(instruction) = decode(record) else {
            continue;
        };
        let Some(target) = direct_target(&instruction) else {
            continue;
        };
        let Some(&(_, taken)) = side.callee_taken.iter().find(|(to, _)| *to == target) else {
            continue;
        };
        let kind = match instruction.flow_control() {
            iced_x86::FlowControl::Call
                if lifted.effects.iter().any(|effect| {
                    matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. })
                }) =>
            {
                "call"
            }
            iced_x86::FlowControl::UnconditionalBranch
                if graph.blocks.iter().all(|block| block.start != target) =>
            {
                "tail call"
            }
            _ => continue,
        };
        let names: Vec<String> = (0..8)
            .filter(|number| taken >> number & 1 != 0)
            .map(|number| format!("xmm{number}"))
            .collect();
        found.push((
            record.address,
            format!(
                "32-bit {kind}: the function at 0x{target:x} takes a value in {}, which the text does not show",
                names.join(", ")
            ),
        ));
    }
    found
}

/// Lets EDX pass the calls of the stack cookie check, as `keep_checked_results`
/// lets EAX pass: the check returns with the registers the caller reads.
pub(super) fn keep_second(ir: &mut FunctionIr, side: &GraphSideInfo) {
    let kept: Vec<u64> = side
        .callee_leaves
        .iter()
        .filter(|(_, leaves)| *leaves == Leaves::Kept)
        .map(|&(callee, _)| callee)
        .collect();
    crate::callee_effects::keep_i386_register_across(ir, "edx", &kept);
}

/// The plan of the pair-results layer for a function that the rules here are
/// for, whether or not its convention is known.
pub(super) fn plan(side: &GraphSideInfo) -> Option<Plan> {
    side.left_results.pair.clone()
}

/// Makes a built function partial for the floating-point results its text
/// does not show.
pub(super) fn settle(function: &mut Function, left: &Left) {
    if left.rendered_st0 {
        return;
    }
    for &address in &left.floating {
        let issue = Issue {
            kind: IssueKind::FloatReturnNotRendered,
            address: Some(address),
        };
        if function.issues.contains(&issue) {
            continue;
        }
        if function.issues.len() < MAX_ISSUES {
            function.issues.push(issue);
        } else {
            function.omitted_issues += 1;
        }
    }
    function
        .issues
        .sort_by_key(|issue| (issue.kind, issue.address));
}

#[cfg(test)]
#[path = "results_i386_tests.rs"]
mod tests;
