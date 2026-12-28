//! Simplification rules.
//!
//! A rule looks at one value and either says it equals a value that already
//! exists, or gives it a new operation. Every rule is an identity of the
//! IR's modular arithmetic at the value's width: it holds for every concrete
//! input, so it also holds when an operand is unknown. No rule turns a flag
//! the IR leaves undefined into a constant or a comparison; such a flag
//! becomes an unknown value.
//!
//! No rule replaces a load. A load is an observation of memory at one
//! point; that a second load of the same address, or a load after a store
//! to it, yields the same value holds only if nothing else writes the
//! memory in between, which the instructions do not show. Code that reads
//! shared memory twice on purpose keeps both reads.
//!
//! The constant folding here is written independently of the reference
//! evaluator, which the tests compare it with.

use crate::ir::{BinaryOp, Effect, FlagRule, Location, Value as IrValue, X86BitUpdate};
use crate::ssa::Variable;

use super::conditions::{self, Form};
use super::hir::{Class, CondCode, FloatPred, IntrinsicDef, Op, Pred, ValueId, VarId, X86Cc};
use super::origin::RuleId;
use super::simplify::{Action, Cx};

/// Which operation a rule rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Phi,
    /// Applies to every `Op::Bin` operator (`FOLD_BINARY`, `COMMUTE_CONSTANT`).
    Bin,
    Not,
    Neg,
    Ext,
    Extract,
    Insert,
    Flags,
    FlagBit,
    Cond,
    Cmp,
    Select,
    /// A result of an intrinsic.
    Result,
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
    Shift,
    Intrinsic,
    FloatCmp,
}

/// One past the index of the last kind.
pub const KIND_COUNT: usize = Kind::FloatCmp as usize + 1;

pub fn kind_of(op: &Op) -> Option<Kind> {
    Some(match op {
        Op::Phi { .. } => Kind::Phi,
        Op::Bin(BinaryOp::Add, ..) => Kind::Add,
        Op::Bin(BinaryOp::Subtract, ..) => Kind::Sub,
        Op::Bin(BinaryOp::Multiply, ..) => Kind::Mul,
        Op::Bin(BinaryOp::Xor, ..) => Kind::Xor,
        Op::Bin(BinaryOp::And, ..) => Kind::And,
        Op::Bin(BinaryOp::Or, ..) => Kind::Or,
        Op::Bin(
            BinaryOp::ShiftLeft
            | BinaryOp::ShiftRight
            | BinaryOp::ShiftArithmeticRight
            | BinaryOp::RotateLeft
            | BinaryOp::RotateRight
            | BinaryOp::X86ShiftLeft
            | BinaryOp::X86ShiftRight
            | BinaryOp::X86ShiftArithmeticRight,
            ..,
        ) => Kind::Shift,
        Op::Bin(..) => Kind::Bin,
        Op::Not(_) => Kind::Not,
        Op::Neg(_) => Kind::Neg,
        Op::Ext { .. } => Kind::Ext,
        Op::Extract { .. } => Kind::Extract,
        Op::Insert { .. } => Kind::Insert,
        Op::Flags { .. } => Kind::Flags,
        Op::FlagBit { .. } => Kind::FlagBit,
        Op::Cond { .. } => Kind::Cond,
        Op::Cmp { .. } => Kind::Cmp,
        Op::Select { .. } => Kind::Select,
        Op::Result { .. } => Kind::Result,
        Op::Intrinsic { .. } => Kind::Intrinsic,
        Op::FloatCmp { .. } => Kind::FloatCmp,
        _ => return None,
    })
}

pub struct Rule {
    pub id: RuleId,
    pub name: &'static str,
    pub kind: Kind,
    /// Whether the rule belongs to branch-condition recovery.
    pub condition: bool,
    pub apply: fn(&mut Cx<'_>, ValueId) -> Option<Action>,
}

/// A value the constant propagation found to be one constant on every
/// executable path.
pub const SCCP_CONSTANT: RuleId = 1;
/// A value equal to one computed earlier on every path to it.
pub const VALUE_NUMBERING: RuleId = 2;
/// A group of phis that only pass one value around.
pub const PHI_CYCLE: RuleId = 3;

pub const PHI_TRIVIAL: RuleId = 10;
pub const FOLD_BINARY: RuleId = 20;
pub const COMMUTE_CONSTANT: RuleId = 21;
pub const ADD_ZERO: RuleId = 22;
pub const SUB_ZERO: RuleId = 23;
pub const SUB_SELF: RuleId = 24;
pub const SUB_CONSTANT: RuleId = 25;
pub const ADD_ADD_CONSTANT: RuleId = 26;
pub const XOR_SELF: RuleId = 27;
pub const XOR_ZERO: RuleId = 28;
pub const AND_SELF: RuleId = 29;
pub const OR_SELF: RuleId = 30;
pub const AND_ZERO: RuleId = 31;
pub const AND_ONES: RuleId = 32;
pub const OR_ZERO: RuleId = 33;
pub const OR_ONES: RuleId = 34;
pub const MUL_ONE: RuleId = 35;
pub const MUL_ZERO: RuleId = 36;
pub const SHIFT_ZERO_COUNT: RuleId = 37;
pub const X86_SHIFT_CONSTANT_COUNT: RuleId = 38;
pub const AND_ZERO_EXTENDED: RuleId = 39;
pub const FOLD_NOT: RuleId = 40;
pub const FOLD_NEG: RuleId = 41;
pub const NOT_NOT: RuleId = 42;
pub const NEG_NEG: RuleId = 43;
pub const FOLD_EXT: RuleId = 50;
pub const EXT_EXT: RuleId = 51;
pub const FOLD_EXTRACT: RuleId = 55;
pub const EXTRACT_EXT: RuleId = 56;
pub const EXTRACT_EXTRACT: RuleId = 57;
pub const EXTRACT_INSERT: RuleId = 58;
pub const EXTRACT_WHOLE: RuleId = 59;
pub const FOLD_INSERT: RuleId = 60;
pub const INSERT_SAME_BITS: RuleId = 61;
pub const INSERT_INSERT: RuleId = 62;
pub const INSERT_WHOLE: RuleId = 63;
pub const INSERT_LOW_OPERATION: RuleId = 64;
pub const FOLD_COMPARE: RuleId = 70;
pub const COMPARE_SELF: RuleId = 71;
pub const COMPARE_CONSTANT_LEFT: RuleId = 72;
pub const COMPARE_DIFFERENCE_ZERO: RuleId = 73;
pub const COMPARE_SUM_CONSTANT: RuleId = 74;
pub const COMPARE_BOOL: RuleId = 75;
pub const COMPARE_NEGATE: RuleId = 76;
pub const COMPARE_ZERO_EXTENDED: RuleId = 77;
pub const SELECT_CONSTANT_CONDITION: RuleId = 80;
pub const SELECT_SAME: RuleId = 81;
pub const SELECT_BOOL: RuleId = 82;
pub const SELECT_REPEATED_INTEGER_COMPARE: RuleId = 83;
pub const SELECT_EQUAL_ZERO: RuleId = 84;
pub const SELECT_EQUAL_SUBTRACT_ZERO: RuleId = 85;
pub const SELECT_OPPOSITE_CONDITION: RuleId = 86;
pub const FLAGS_ZERO_COUNT: RuleId = 90;
pub const FLAG_BIT_RECIPE: RuleId = 91;
pub const FLAG_BIT_OVER_SELECT: RuleId = 92;
pub const COND_RECIPE: RuleId = 95;
pub const COND_SHIFT_RECIPE: RuleId = 96;
pub const COND_OVER_SELECT: RuleId = 97;
pub const COND_FLOAT_COMPARE: RuleId = 98;
pub const COND_X86_BIT_TEST: RuleId = 99;
pub const COND_COMPARE_EXCHANGE: RuleId = 100;
pub const BIT_TEST_UPDATE: RuleId = 101;
pub const COND_AARCH64_SIGNED_ADD: RuleId = 102;
pub const MBA_ADD: RuleId = 103;
pub const MBA_CARRY_ADD: RuleId = 104;
pub const AND_AND_CONSTANT: RuleId = 105;
pub const OR_OR_CONSTANT: RuleId = 106;
pub const AND_OR_CONSTANT: RuleId = 107;
pub const OR_AND_ABSORB: RuleId = 108;
pub const EXTRACT_LOW_BITWISE: RuleId = 109;
pub const FOLD_FLOAT_CONST: RuleId = 110;
pub const FLOAT_NEG_NEG: RuleId = 111;
pub const FLOAT_ABS_ABS: RuleId = 112;
pub const FOLD_FLOAT_COMPARE: RuleId = 113;

/// One past the largest rule identifier.
pub const RULE_ID_LIMIT: usize = 114;

macro_rules! rule {
    ($id:ident, $kind:ident, $apply:ident) => {
        Rule {
            id: $id,
            name: stringify!($apply),
            kind: Kind::$kind,
            condition: false,
            apply: $apply,
        }
    };
    ($id:ident, $kind:ident, $apply:ident, condition) => {
        Rule {
            id: $id,
            name: stringify!($apply),
            kind: Kind::$kind,
            condition: true,
            apply: $apply,
        }
    };
}

/// Rules in the order they are tried on a value.
pub static RULES: &[Rule] = &[
    rule!(PHI_TRIVIAL, Phi, phi_trivial),
    rule!(FOLD_BINARY, Bin, fold_binary_constants),
    rule!(COMMUTE_CONSTANT, Bin, commute_constant),
    rule!(ADD_ZERO, Add, add_zero),
    rule!(SUB_ZERO, Sub, sub_zero),
    rule!(SUB_SELF, Sub, sub_self),
    rule!(SUB_CONSTANT, Sub, sub_constant),
    rule!(ADD_ADD_CONSTANT, Add, add_add_constant),
    rule!(MBA_ADD, Add, mba_add),
    rule!(MBA_CARRY_ADD, Add, mba_carry_add),
    rule!(XOR_SELF, Xor, xor_self),
    rule!(XOR_ZERO, Xor, xor_zero),
    rule!(AND_SELF, And, and_self),
    rule!(OR_SELF, Or, or_self),
    rule!(AND_ZERO, And, and_zero),
    rule!(AND_ONES, And, and_ones),
    rule!(AND_ZERO_EXTENDED, And, and_zero_extended),
    rule!(AND_AND_CONSTANT, And, and_and_constant),
    rule!(AND_OR_CONSTANT, And, and_or_constant),
    rule!(OR_ZERO, Or, or_zero),
    rule!(OR_ONES, Or, or_ones),
    rule!(OR_OR_CONSTANT, Or, or_or_constant),
    rule!(OR_AND_ABSORB, Or, or_and_absorb),
    rule!(MUL_ONE, Mul, mul_one),
    rule!(MUL_ZERO, Mul, mul_zero),
    rule!(SHIFT_ZERO_COUNT, Shift, shift_zero_count),
    rule!(X86_SHIFT_CONSTANT_COUNT, Shift, x86_shift_constant_count),
    rule!(FOLD_NOT, Not, fold_not),
    rule!(NOT_NOT, Not, not_not),
    rule!(FOLD_NEG, Neg, fold_neg),
    rule!(NEG_NEG, Neg, neg_neg),
    rule!(FOLD_EXT, Ext, fold_ext),
    rule!(EXT_EXT, Ext, ext_ext),
    rule!(FOLD_EXTRACT, Extract, fold_extract),
    rule!(EXTRACT_WHOLE, Extract, extract_whole),
    rule!(EXTRACT_EXT, Extract, extract_ext),
    rule!(EXTRACT_EXTRACT, Extract, extract_extract),
    rule!(EXTRACT_INSERT, Extract, extract_insert),
    rule!(EXTRACT_LOW_BITWISE, Extract, extract_low_bitwise),
    rule!(FOLD_INSERT, Insert, fold_insert),
    rule!(INSERT_WHOLE, Insert, insert_whole),
    rule!(INSERT_SAME_BITS, Insert, insert_same_bits),
    rule!(INSERT_INSERT, Insert, insert_insert),
    rule!(INSERT_LOW_OPERATION, Insert, insert_low_operation),
    rule!(FOLD_COMPARE, Cmp, fold_compare_constants),
    rule!(COMPARE_SELF, Cmp, compare_self),
    rule!(COMPARE_CONSTANT_LEFT, Cmp, compare_constant_left),
    rule!(COMPARE_DIFFERENCE_ZERO, Cmp, compare_difference_zero),
    rule!(COMPARE_SUM_CONSTANT, Cmp, compare_sum_constant),
    rule!(COMPARE_BOOL, Cmp, compare_bool),
    rule!(COMPARE_NEGATE, Cmp, compare_negate),
    rule!(COMPARE_ZERO_EXTENDED, Cmp, compare_zero_extended),
    rule!(SELECT_CONSTANT_CONDITION, Select, select_constant_condition),
    rule!(SELECT_SAME, Select, select_same),
    rule!(SELECT_BOOL, Select, select_bool),
    rule!(
        SELECT_REPEATED_INTEGER_COMPARE,
        Select,
        select_repeated_integer_compare
    ),
    rule!(SELECT_EQUAL_ZERO, Select, select_equal_zero),
    rule!(
        SELECT_EQUAL_SUBTRACT_ZERO,
        Select,
        select_equal_subtract_zero
    ),
    rule!(SELECT_OPPOSITE_CONDITION, Select, select_opposite_condition),
    rule!(FLAGS_ZERO_COUNT, Flags, flags_zero_count),
    rule!(FLAG_BIT_RECIPE, FlagBit, flag_bit_recipe, condition),
    rule!(
        FLAG_BIT_OVER_SELECT,
        FlagBit,
        flag_bit_over_select,
        condition
    ),
    rule!(COND_RECIPE, Cond, cond_recipe, condition),
    rule!(
        COND_AARCH64_SIGNED_ADD,
        Cond,
        cond_aarch64_signed_add,
        condition
    ),
    rule!(COND_SHIFT_RECIPE, Cond, cond_shift_recipe, condition),
    rule!(COND_OVER_SELECT, Cond, cond_over_select, condition),
    rule!(COND_FLOAT_COMPARE, Cond, cond_float_compare, condition),
    rule!(COND_X86_BIT_TEST, Cond, cond_x86_bit_test, condition),
    rule!(
        COND_COMPARE_EXCHANGE,
        Cond,
        cond_compare_exchange,
        condition
    ),
    rule!(BIT_TEST_UPDATE, Result, bit_test_update),
    rule!(FOLD_FLOAT_CONST, Intrinsic, fold_float_const),
    rule!(FLOAT_NEG_NEG, Intrinsic, float_neg_neg),
    rule!(FLOAT_ABS_ABS, Intrinsic, float_abs_abs),
    rule!(FOLD_FLOAT_COMPARE, FloatCmp, fold_float_compare),
];

/// The name of a rule, including the three the driver applies itself.
pub fn rule_name(id: RuleId) -> &'static str {
    match id {
        SCCP_CONSTANT => "sccp_constant",
        VALUE_NUMBERING => "value_numbering",
        PHI_CYCLE => "phi_cycle",
        _ => RULES
            .iter()
            .find(|rule| rule.id == id)
            .map_or("unknown_rule", |rule| rule.name),
    }
}

// Constant folding, written independently of the reference evaluator.

/// The low `bits` bits set.
pub fn low_mask(bits: u16) -> u128 {
    match bits {
        0 => 0,
        1..=127 => (1u128 << bits) - 1,
        _ => u128::MAX,
    }
}

fn top_bit(value: u128, bits: u16) -> bool {
    (value >> (bits - 1)) & 1 == 1
}

/// `value`, a `from`-bit integer, sign-extended to 128 bits.
fn sign_extend(value: u128, from: u16) -> u128 {
    let value = value & low_mask(from);
    if (1..128).contains(&from) && top_bit(value, from) {
        value | !low_mask(from)
    } else {
        value
    }
}

/// Whether the operator reads its right operand as a count or control word,
/// which may be wider than the result.
pub fn takes_count(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::ShiftLeft
            | BinaryOp::ShiftRight
            | BinaryOp::ShiftArithmeticRight
            | BinaryOp::RotateRight
            | BinaryOp::RotateLeft
            | BinaryOp::X86ShiftLeft
            | BinaryOp::X86ShiftRight
            | BinaryOp::X86ShiftArithmeticRight
            | BinaryOp::X86BitFieldExtract
            | BinaryOp::X86ZeroHighBits
    )
}

/// The count an x86 shift uses: 6 bits for a 64-bit operand, 5 otherwise.
fn x86_count(count: u128, bits: u16) -> u128 {
    count & if bits == 64 { 0x3f } else { 0x1f }
}

/// The value of a binary operator on constants, for the operators this
/// module folds. The bit-field and bit-scatter operators are left alone.
pub fn const_binary(op: BinaryOp, left: u128, right: u128, bits: u16) -> Option<u128> {
    if !(1..=128).contains(&bits) {
        return None;
    }
    let all = low_mask(bits);
    let width = u128::from(bits);
    let left = left & all;
    let logical_left = |count: u128| {
        if count >= width {
            0
        } else {
            (left << count) & all
        }
    };
    let logical_right = |count: u128| if count >= width { 0 } else { left >> count };
    let arithmetic_right = |count: u128| {
        let negative = top_bit(left, bits);
        if count >= width {
            if negative { all } else { 0 }
        } else if negative {
            // Fill the vacated high bits with ones.
            (left >> count) | (all & !(all >> count))
        } else {
            left >> count
        }
    };
    let rotate_left = |count: u128| {
        let count = count % width;
        if count == 0 {
            left
        } else {
            ((left << count) | (left >> (width - count))) & all
        }
    };
    Some(match op {
        BinaryOp::Add => left.wrapping_add(right & all) & all,
        BinaryOp::Subtract => left.wrapping_sub(right & all) & all,
        BinaryOp::Multiply => left.wrapping_mul(right & all) & all,
        BinaryOp::Xor => left ^ (right & all),
        BinaryOp::And => left & right & all,
        BinaryOp::Or => left | (right & all),
        BinaryOp::ShiftLeft => logical_left(right),
        BinaryOp::ShiftRight => logical_right(right),
        BinaryOp::ShiftArithmeticRight => arithmetic_right(right),
        BinaryOp::X86ShiftLeft => logical_left(x86_count(right, bits)),
        BinaryOp::X86ShiftRight => logical_right(x86_count(right, bits)),
        BinaryOp::X86ShiftArithmeticRight => arithmetic_right(x86_count(right, bits)),
        BinaryOp::RotateLeft => rotate_left(right),
        BinaryOp::RotateRight => rotate_left(width - right % width),
        BinaryOp::X86BitFieldExtract
        | BinaryOp::X86ZeroHighBits
        | BinaryOp::BitDeposit
        | BinaryOp::BitExtract => return None,
    })
}

pub fn const_compare(pred: Pred, left: u128, right: u128, bits: u16) -> bool {
    let all = low_mask(bits);
    let (left, right) = (left & all, right & all);
    // Flipping the sign bit turns a signed order into the unsigned one.
    let flip = if bits == 0 { 0 } else { 1u128 << (bits - 1) };
    let (signed_left, signed_right) = (left ^ flip, right ^ flip);
    match pred {
        Pred::Eq => left == right,
        Pred::Ne => left != right,
        Pred::Ult => left < right,
        Pred::Ule => left <= right,
        Pred::Ugt => left > right,
        Pred::Uge => left >= right,
        Pred::Slt => signed_left < signed_right,
        Pred::Sle => signed_left <= signed_right,
        Pred::Sgt => signed_left > signed_right,
        Pred::Sge => signed_left >= signed_right,
    }
}

pub fn const_ext(signed: bool, value: u128, from: u16, to: u16) -> u128 {
    if signed {
        sign_extend(value, from) & low_mask(to)
    } else {
        value & low_mask(from)
    }
}

pub fn const_extract(value: u128, lo: u8, bits: u16) -> u128 {
    if u32::from(lo) >= 128 {
        0
    } else {
        (value >> lo) & low_mask(bits)
    }
}

pub fn const_insert(into: u128, lo: u8, value: u128, value_bits: u16, bits: u16) -> u128 {
    if u32::from(lo) >= 128 {
        return into & low_mask(bits);
    }
    let field = (low_mask(value_bits) << lo) & low_mask(bits);
    (into & low_mask(bits) & !field) | (((value & low_mask(value_bits)) << lo) & field)
}

pub fn negate(pred: Pred) -> Pred {
    match pred {
        Pred::Eq => Pred::Ne,
        Pred::Ne => Pred::Eq,
        Pred::Ult => Pred::Uge,
        Pred::Uge => Pred::Ult,
        Pred::Ule => Pred::Ugt,
        Pred::Ugt => Pred::Ule,
        Pred::Slt => Pred::Sge,
        Pred::Sge => Pred::Slt,
        Pred::Sle => Pred::Sgt,
        Pred::Sgt => Pred::Sle,
    }
}

/// The predicate with its operands exchanged.
pub fn swap(pred: Pred) -> Pred {
    match pred {
        Pred::Eq => Pred::Eq,
        Pred::Ne => Pred::Ne,
        Pred::Ult => Pred::Ugt,
        Pred::Ugt => Pred::Ult,
        Pred::Ule => Pred::Uge,
        Pred::Uge => Pred::Ule,
        Pred::Slt => Pred::Sgt,
        Pred::Sgt => Pred::Slt,
        Pred::Sle => Pred::Sge,
        Pred::Sge => Pred::Sle,
    }
}

pub fn commutative(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add | BinaryOp::Multiply | BinaryOp::Xor | BinaryOp::And | BinaryOp::Or
    )
}

// Phis.

/// A phi whose inputs are all one value, or the phi itself.
fn phi_trivial(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let inputs = cx.phi_inputs(v)?;
    let mut only = None;
    for input in inputs {
        if input == v {
            continue;
        }
        match only {
            None => only = Some(input),
            Some(known) if cx.same(known, input) => {}
            Some(_) => return None,
        }
    }
    only.map(Action::Forward)
}

// Binary operators.

fn fold_binary_constants(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (op, a, b) = cx.bin(v)?;
    let (left, right) = (cx.constant(a)?, cx.constant(b)?);
    let folded = const_binary(op, left, right, cx.bits(v))?;
    cx.consume(a);
    cx.consume(b);
    Some(Action::Rewrite(Op::constant(folded)))
}

/// A constant left operand of a commutative operator moves to the right.
fn commute_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (op, a, b) = cx.bin(v)?;
    if !commutative(op) || cx.constant(a).is_none() || cx.constant(b).is_some() {
        return None;
    }
    Some(Action::Rewrite(Op::Bin(op, b, a)))
}

fn binary_with_right_constant(
    cx: &mut Cx<'_>,
    v: ValueId,
    wanted: BinaryOp,
) -> Option<(ValueId, u128)> {
    let (op, a, b) = cx.bin(v)?;
    (op == wanted).then_some(())?;
    Some((a, cx.constant(b)?))
}

fn add_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::Add)?;
    (right == 0).then_some(Action::Forward(a))
}

fn sub_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::Subtract)?;
    (right == 0).then_some(Action::Forward(a))
}

fn same_operands(cx: &mut Cx<'_>, v: ValueId, wanted: BinaryOp) -> Option<ValueId> {
    let (op, a, b) = cx.bin(v)?;
    (op == wanted && cx.same(a, b)).then_some(a)
}

fn sub_self(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    same_operands(cx, v, BinaryOp::Subtract)?;
    Some(Action::Rewrite(Op::constant(0)))
}

/// `x - c` becomes `x + (-c)`, so that constant offsets accumulate in one
/// form.
fn sub_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (op, a, b) = cx.bin(v)?;
    (op == BinaryOp::Subtract).then_some(())?;
    let right = cx.constant(b)?;
    let bits = cx.bits(v);
    cx.consume(b);
    let negated = cx.make_const(right.wrapping_neg() & low_mask(bits), bits)?;
    Some(Action::Rewrite(Op::Bin(BinaryOp::Add, a, negated)))
}

/// `(x + c1) + c2` becomes `x + (c1 + c2)`.
fn add_add_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, outer) = binary_with_right_constant(cx, v, BinaryOp::Add)?;
    let (x, inner) = binary_with_right_constant(cx, a, BinaryOp::Add)?;
    let bits = cx.bits(v);
    if cx.bits(a) != bits || cx.bits(x) != bits {
        return None;
    }
    let (_, _, outer_constant) = cx.bin(v)?;
    let (_, _, inner_constant) = cx.bin(a)?;
    cx.consume(a);
    cx.consume(inner_constant);
    cx.consume(outer_constant);
    let sum = cx.make_const(inner.wrapping_add(outer) & low_mask(bits), bits)?;
    Some(Action::Rewrite(Op::Bin(BinaryOp::Add, x, sum)))
}

/// At each bit, AND plus OR counts the set input bits, just like x + y.
/// Summing their weighted contributions gives the same fixed-width sum.
fn mba_add(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (BinaryOp::Add, left, right) = cx.bin(v)? else {
        return None;
    };
    let (left_op @ (BinaryOp::And | BinaryOp::Or), a, b) = cx.bin(left)? else {
        return None;
    };
    let (right_op, c, d) = cx.bin(right)?;
    let (x, y) = match (left_op, right_op) {
        (BinaryOp::And, BinaryOp::Or) => (a, b),
        (BinaryOp::Or, BinaryOp::And) => (c, d),
        _ => return None,
    };
    if !((a == c && b == d) || (a == d && b == c)) {
        return None;
    }
    let bits = cx.bits(v);
    if [left, right, x, y]
        .into_iter()
        .any(|id| cx.bits(id) != bits)
    {
        return None;
    }
    cx.consume(left);
    cx.consume(right);
    Some(Action::Rewrite(Op::Bin(BinaryOp::Add, x, y)))
}

/// `(x ^ y) + 2 * (x & y)` is `x + y`: the XOR is the sum without carries
/// and the AND the carries, which move one bit up. The doubled AND is
/// written as compilers emit it: `(x & y) << 1`, `(x & y) * 2` (an x86
/// `lea` with scale 2, in either operand order) or `(x & y) + (x & y)` (the
/// same value added to itself). The XOR and the AND read the same two
/// values, in either order, the addition's operands are in either order,
/// and every value but a constant has the addition's width, so the sum
/// wraps at that width as the original did.
fn mba_carry_add(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (BinaryOp::Add, left, right) = cx.bin(v)? else {
        return None;
    };
    let (xor, carry) = if matches!(cx.bin(left), Some((BinaryOp::Xor, _, _))) {
        (left, right)
    } else {
        (right, left)
    };
    let (BinaryOp::Xor, x, y) = cx.bin(xor)? else {
        return None;
    };
    let (and, constant) = doubled(cx, carry)?;
    let (BinaryOp::And, a, b) = cx.bin(and)? else {
        return None;
    };
    let bits = cx.bits(v);
    if !(1..=128).contains(&bits)
        || [xor, carry, and, x, y, a, b]
            .into_iter()
            .any(|id| cx.bits(id) != bits)
        || !((x == a && y == b) || (x == b && y == a))
    {
        return None;
    }
    cx.consume(xor);
    cx.consume(carry);
    cx.consume(and);
    if let Some(constant) = constant {
        cx.consume(constant);
    }
    Some(Action::Rewrite(Op::Bin(BinaryOp::Add, x, y)))
}

/// The value `v` doubles, and the constant that doubles it if one does:
/// `u << 1`, `u * 2`, `2 * u`, or `u + u` (one value on both sides).
fn doubled(cx: &mut Cx<'_>, v: ValueId) -> Option<(ValueId, Option<ValueId>)> {
    match cx.bin(v)? {
        (BinaryOp::ShiftLeft, u, count) => (cx.constant(count)? == 1).then_some((u, Some(count))),
        (BinaryOp::Multiply, u, k) if cx.constant(k) == Some(2) => Some((u, Some(k))),
        (BinaryOp::Multiply, k, u) if cx.constant(k) == Some(2) => Some((u, Some(k))),
        (BinaryOp::Add, u, w) if u == w => Some((u, None)),
        _ => None,
    }
}

fn xor_self(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    same_operands(cx, v, BinaryOp::Xor)?;
    Some(Action::Rewrite(Op::constant(0)))
}

fn xor_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::Xor)?;
    (right == 0).then_some(Action::Forward(a))
}

fn and_self(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    same_operands(cx, v, BinaryOp::And).map(Action::Forward)
}

fn or_self(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    same_operands(cx, v, BinaryOp::Or).map(Action::Forward)
}

fn and_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (_, right) = binary_with_right_constant(cx, v, BinaryOp::And)?;
    (right == 0).then_some(Action::Rewrite(Op::constant(0)))
}

fn and_ones(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::And)?;
    (right == low_mask(cx.bits(v))).then_some(Action::Forward(a))
}

/// A mask that keeps every bit a zero extension can set changes nothing.
fn and_zero_extended(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::And)?;
    let Op::Ext {
        signed: false,
        v: x,
    } = cx.op(a)
    else {
        return None;
    };
    let narrow = low_mask(cx.bits(x));
    (right & narrow == narrow).then_some(Action::Forward(a))
}

fn or_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::Or)?;
    (right == 0).then_some(Action::Forward(a))
}

fn or_ones(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (_, right) = binary_with_right_constant(cx, v, BinaryOp::Or)?;
    let ones = low_mask(cx.bits(v));
    (right == ones).then_some(Action::Rewrite(Op::constant(ones)))
}

/// `(x & c1) & c2` becomes `x & (c1 & c2)`.
fn and_and_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, outer) = binary_with_right_constant(cx, v, BinaryOp::And)?;
    let (x, inner) = binary_with_right_constant(cx, a, BinaryOp::And)?;
    let bits = cx.bits(v);
    if cx.bits(a) != bits || cx.bits(x) != bits {
        return None;
    }
    let (_, _, outer_constant) = cx.bin(v)?;
    let (_, _, inner_constant) = cx.bin(a)?;
    cx.consume(a);
    cx.consume(inner_constant);
    cx.consume(outer_constant);
    let combined = inner & outer & low_mask(bits);
    if combined == 0 {
        return Some(Action::Rewrite(Op::constant(0)));
    }
    let mask = cx.make_const(combined, bits)?;
    Some(Action::Rewrite(Op::Bin(BinaryOp::And, x, mask)))
}

/// `(x | c1) | c2` becomes `x | (c1 | c2)`.
fn or_or_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, outer) = binary_with_right_constant(cx, v, BinaryOp::Or)?;
    let (x, inner) = binary_with_right_constant(cx, a, BinaryOp::Or)?;
    let bits = cx.bits(v);
    if cx.bits(a) != bits || cx.bits(x) != bits {
        return None;
    }
    let (_, _, outer_constant) = cx.bin(v)?;
    let (_, _, inner_constant) = cx.bin(a)?;
    cx.consume(a);
    cx.consume(inner_constant);
    cx.consume(outer_constant);
    let combined = (inner | outer) & low_mask(bits);
    let mask = cx.make_const(combined, bits)?;
    Some(Action::Rewrite(Op::Bin(BinaryOp::Or, x, mask)))
}

/// `((x & m) | c) & k` becomes `(x & (m & k)) | (c & k)` (collapsing to `c & k`
/// when `m & k == 0`), and `(x | c) & k` becomes `x & k` when `c & k == 0`.
fn and_or_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (or_id, k) = binary_with_right_constant(cx, v, BinaryOp::And)?;
    let (lhs, c) = binary_with_right_constant(cx, or_id, BinaryOp::Or)?;
    let bits = cx.bits(v);
    if cx.bits(or_id) != bits || cx.bits(lhs) != bits {
        return None;
    }
    let (_, _, k_id) = cx.bin(v)?;
    let (_, _, c_id) = cx.bin(or_id)?;
    if let Some((x, m)) = binary_with_right_constant(cx, lhs, BinaryOp::And)
        && cx.bits(x) == bits
    {
        let (_, _, m_id) = cx.bin(lhs)?;
        let new_m = m & k & low_mask(bits);
        let new_c = c & k & low_mask(bits);
        cx.consume(or_id);
        cx.consume(lhs);
        cx.consume(m_id);
        cx.consume(c_id);
        cx.consume(k_id);
        if new_m == 0 {
            return Some(Action::Rewrite(Op::constant(new_c)));
        }
        let mask = cx.make_const(new_m, bits)?;
        if new_c == 0 {
            return Some(Action::Rewrite(Op::Bin(BinaryOp::And, x, mask)));
        }
        let masked = cx.make(Op::Bin(BinaryOp::And, x, mask), bits, Class::Int)?;
        let kept = cx.make_const(new_c, bits)?;
        return Some(Action::Rewrite(Op::Bin(BinaryOp::Or, masked, kept)));
    }
    if (c & k) == 0 {
        cx.consume(or_id);
        cx.consume(c_id);
        return Some(Action::Rewrite(Op::Bin(BinaryOp::And, lhs, k_id)));
    }
    None
}

/// `(x & m) | c` drops mask bits already forced to 1 by `c`: `(x & (m & !c)) | c`.
fn or_and_absorb(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (and_id, c) = binary_with_right_constant(cx, v, BinaryOp::Or)?;
    let (x, m) = binary_with_right_constant(cx, and_id, BinaryOp::And)?;
    let bits = cx.bits(v);
    if cx.bits(and_id) != bits || cx.bits(x) != bits {
        return None;
    }
    if (m & c) == 0 {
        return None;
    }
    let (_, _, c_id) = cx.bin(v)?;
    let (_, _, m_id) = cx.bin(and_id)?;
    let new_m = (m & !c) & low_mask(bits);
    cx.consume(and_id);
    cx.consume(m_id);
    if new_m == 0 {
        cx.consume(c_id);
        return Some(Action::Rewrite(Op::constant(c & low_mask(bits))));
    }
    let mask = cx.make_const(new_m, bits)?;
    let masked = cx.make(Op::Bin(BinaryOp::And, x, mask), bits, Class::Int)?;
    Some(Action::Rewrite(Op::Bin(BinaryOp::Or, masked, c_id)))
}

fn mul_one(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, right) = binary_with_right_constant(cx, v, BinaryOp::Multiply)?;
    (right == 1).then_some(Action::Forward(a))
}

fn mul_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (_, right) = binary_with_right_constant(cx, v, BinaryOp::Multiply)?;
    (right == 0).then_some(Action::Rewrite(Op::constant(0)))
}

/// A shift or rotate whose constant count moves nothing.
fn shift_zero_count(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (op, a, b) = cx.bin(v)?;
    let count = cx.constant(b)?;
    let bits = cx.bits(v);
    let moves_nothing = match op {
        BinaryOp::ShiftLeft | BinaryOp::ShiftRight | BinaryOp::ShiftArithmeticRight => count == 0,
        BinaryOp::X86ShiftLeft | BinaryOp::X86ShiftRight | BinaryOp::X86ShiftArithmeticRight => {
            x86_count(count, bits) == 0
        }
        BinaryOp::RotateLeft | BinaryOp::RotateRight => count % u128::from(bits.max(1)) == 0,
        _ => false,
    };
    moves_nothing.then_some(Action::Forward(a))
}

/// An x86 shift by a constant becomes the plain shift by the masked count.
fn x86_shift_constant_count(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (op, a, b) = cx.bin(v)?;
    let plain = match op {
        BinaryOp::X86ShiftLeft => BinaryOp::ShiftLeft,
        BinaryOp::X86ShiftRight => BinaryOp::ShiftRight,
        BinaryOp::X86ShiftArithmeticRight => BinaryOp::ShiftArithmeticRight,
        _ => return None,
    };
    let count = cx.constant(b)?;
    let count_bits = cx.bits(b);
    cx.consume(b);
    let bits = cx.bits(v);
    let masked = cx.make_const(x86_count(count, bits), count_bits)?;
    Some(Action::Rewrite(Op::Bin(plain, a, masked)))
}

// Unary operators.

fn fold_not(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Not(a) = cx.op(v) else { return None };
    let value = cx.constant(a)?;
    cx.consume(a);
    Some(Action::Rewrite(Op::constant(!value & low_mask(cx.bits(v)))))
}

fn fold_neg(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Neg(a) = cx.op(v) else { return None };
    let value = cx.constant(a)?;
    cx.consume(a);
    Some(Action::Rewrite(Op::constant(
        value.wrapping_neg() & low_mask(cx.bits(v)),
    )))
}

fn not_not(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Not(a) = cx.op(v) else { return None };
    let Op::Not(inner) = cx.op(a) else {
        return None;
    };
    (cx.bits(inner) == cx.bits(v)).then_some(Action::Forward(inner))
}

fn neg_neg(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Neg(a) = cx.op(v) else { return None };
    let Op::Neg(inner) = cx.op(a) else {
        return None;
    };
    (cx.bits(inner) == cx.bits(v)).then_some(Action::Forward(inner))
}

// Extension, extraction and insertion.

fn fold_ext(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Ext { signed, v: a } = cx.op(v) else {
        return None;
    };
    let value = cx.constant(a)?;
    cx.consume(a);
    Some(Action::Rewrite(Op::constant(const_ext(
        signed,
        value,
        cx.bits(a),
        cx.bits(v),
    ))))
}

/// An extension of an extension. A sign extension of a zero extension is a
/// zero extension, because the inner one left the top bit clear. A zero
/// extension of a sign extension is neither.
fn ext_ext(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Ext {
        signed: outer,
        v: a,
    } = cx.op(v)
    else {
        return None;
    };
    let Op::Ext {
        signed: inner,
        v: x,
    } = cx.op(a)
    else {
        return None;
    };
    if !(cx.bits(x) < cx.bits(a) && cx.bits(a) < cx.bits(v)) {
        return None;
    }
    let signed = match (inner, outer) {
        (false, _) => false,
        (true, true) => true,
        (true, false) => return None,
    };
    cx.consume(a);
    Some(Action::Rewrite(Op::Ext { signed, v: x }))
}

fn fold_extract(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo, v: a } = cx.op(v) else {
        return None;
    };
    let value = cx.constant(a)?;
    cx.consume(a);
    Some(Action::Rewrite(Op::constant(const_extract(
        value,
        lo,
        cx.bits(v),
    ))))
}

fn extract_whole(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo, v: a } = cx.op(v) else {
        return None;
    };
    (lo == 0 && cx.bits(a) == cx.bits(v)).then_some(Action::Forward(a))
}

/// A slice of an extended value.
fn extract_ext(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo, v: a } = cx.op(v) else {
        return None;
    };
    let Op::Ext { signed, v: x } = cx.op(a) else {
        return None;
    };
    let (bits, inner) = (cx.bits(v), cx.bits(x));
    let end = u16::from(lo) + bits;
    if lo == 0 && bits == inner {
        return Some(Action::Forward(x));
    }
    cx.consume(a);
    Some(Action::Rewrite(if end <= inner {
        Op::Extract { lo, v: x }
    } else if lo == 0 {
        Op::Ext { signed, v: x }
    } else if !signed && u16::from(lo) >= inner {
        Op::constant(0)
    } else {
        return None;
    }))
}

fn extract_extract(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo, v: a } = cx.op(v) else {
        return None;
    };
    let Op::Extract { lo: inner, v: x } = cx.op(a) else {
        return None;
    };
    let lo = lo.checked_add(inner)?;
    if u16::from(lo) + cx.bits(v) > cx.bits(x) {
        return None;
    }
    cx.consume(a);
    Some(Action::Rewrite(Op::Extract { lo, v: x }))
}

/// A slice of a value with an inserted field: the field itself, part of
/// it, or bits the insertion left alone.
fn extract_insert(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo, v: a } = cx.op(v) else {
        return None;
    };
    let Op::Insert {
        lo: field_lo,
        into,
        v: field,
    } = cx.op(a)
    else {
        return None;
    };
    let bits = cx.bits(v);
    let (start, end) = (u16::from(lo), u16::from(lo) + bits);
    let (field_start, field_end) = (u16::from(field_lo), u16::from(field_lo) + cx.bits(field));
    if start == field_start && end == field_end {
        return Some(Action::Forward(field));
    }
    cx.consume(a);
    if start >= field_start && end <= field_end {
        return Some(Action::Rewrite(Op::Extract {
            lo: lo - field_lo,
            v: field,
        }));
    }
    if end <= field_start || start >= field_end {
        if lo == 0 && bits == cx.bits(into) {
            return Some(Action::Forward(into));
        }
        return Some(Action::Rewrite(Op::Extract { lo, v: into }));
    }
    None
}

/// Low-bit extraction drops masked terms or constants whose bits lie entirely
/// above the extracted width (e.g. `(uint32_t)((x & 0xffffffff00000000) | c)`).
fn extract_low_bitwise(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Extract { lo: 0, v: a } = cx.op(v) else {
        return None;
    };
    let low = low_mask(cx.bits(v));
    let zero_in_low = |cx: &mut Cx<'_>, id: ValueId| -> bool {
        if let Some(c) = cx.constant(id) {
            return (c & low) == 0;
        }
        if let Some((BinaryOp::And, _, k_id)) = cx.bin(id)
            && let Some(k) = cx.constant(k_id)
        {
            return (k & low) == 0;
        }
        false
    };
    if zero_in_low(cx, a) {
        cx.consume(a);
        return Some(Action::Rewrite(Op::constant(0)));
    }
    if let Some((BinaryOp::Or, lhs, rhs)) = cx.bin(a) {
        if zero_in_low(cx, lhs) {
            cx.consume(a);
            return Some(Action::Rewrite(Op::Extract { lo: 0, v: rhs }));
        }
        if zero_in_low(cx, rhs) {
            cx.consume(a);
            return Some(Action::Rewrite(Op::Extract { lo: 0, v: lhs }));
        }
    }
    None
}

fn fold_insert(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Insert { lo, into, v: field } = cx.op(v) else {
        return None;
    };
    let (base, value) = (cx.constant(into)?, cx.constant(field)?);
    let (bits, field_bits) = (cx.bits(v), cx.bits(field));
    if bits > 128 || u16::from(lo) + field_bits > bits {
        return None;
    }
    cx.consume(into);
    cx.consume(field);
    Some(Action::Rewrite(Op::constant(const_insert(
        base, lo, value, field_bits, bits,
    ))))
}

fn insert_whole(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Insert { lo, v: field, .. } = cx.op(v) else {
        return None;
    };
    (lo == 0 && cx.bits(field) == cx.bits(v)).then_some(Action::Forward(field))
}

/// Writing back the bits that were read from the same place.
fn insert_same_bits(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Insert { lo, into, v: field } = cx.op(v) else {
        return None;
    };
    let Op::Extract { lo: from, v: x } = cx.op(field) else {
        return None;
    };
    (from == lo && cx.same(x, into) && cx.bits(into) == cx.bits(v)).then_some(Action::Forward(into))
}

/// An insertion that overwrites the whole field of the insertion below it.
fn insert_insert(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Insert { lo, into, v: field } = cx.op(v) else {
        return None;
    };
    let Op::Insert {
        lo: under_lo,
        into: base,
        v: under,
    } = cx.op(into)
    else {
        return None;
    };
    let covers = u16::from(lo) <= u16::from(under_lo)
        && u16::from(under_lo) + cx.bits(under) <= u16::from(lo) + cx.bits(field);
    if !covers || cx.bits(base) != cx.bits(v) {
        return None;
    }
    cx.consume(into);
    Some(Action::Rewrite(Op::Insert {
        lo,
        into: base,
        v: field,
    }))
}

/// A bitwise operation with a constant on the low bits of a value, written
/// back over them (`xor al, 1`, `not al`): the same operation on the value,
/// whose constant leaves the bits above alone.
fn insert_low_operation(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Insert {
        lo: 0,
        into,
        v: field,
    } = cx.op(v)
    else {
        return None;
    };
    let (bits, low) = (cx.bits(v), cx.bits(field));
    if cx.class(v) != Class::Int || bits > 64 || low >= bits || cx.bits(into) != bits {
        return None;
    }
    let (op, part, constant) = match cx.op(field) {
        Op::Not(part) => (BinaryOp::Xor, part, low_mask(low)),
        Op::Bin(op @ (BinaryOp::And | BinaryOp::Or | BinaryOp::Xor), part, right) => {
            let constant = cx.constant(right)? & low_mask(low);
            cx.consume(right);
            (op, part, constant)
        }
        _ => return None,
    };
    let Op::Extract { lo: 0, v: whole } = cx.op(part) else {
        return None;
    };
    if !cx.same(whole, into) {
        return None;
    }
    cx.consume(field);
    cx.consume(part);
    let constant = if op == BinaryOp::And {
        constant | (low_mask(bits) & !low_mask(low))
    } else {
        constant
    };
    let constant = cx.make_const(constant, bits)?;
    Some(Action::Rewrite(Op::Bin(op, into, constant)))
}

// Comparisons and selections.

fn fold_compare_constants(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cmp { pred, a, b } = cx.op(v) else {
        return None;
    };
    let (left, right) = (cx.constant(a)?, cx.constant(b)?);
    let bits = cx.bits(a);
    cx.consume(a);
    cx.consume(b);
    Some(Action::Rewrite(Op::constant(u128::from(const_compare(
        pred, left, right, bits,
    )))))
}

fn compare_self(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cmp { pred, a, b } = cx.op(v) else {
        return None;
    };
    if !cx.same(a, b) {
        return None;
    }
    let holds = matches!(
        pred,
        Pred::Eq | Pred::Ule | Pred::Uge | Pred::Sle | Pred::Sge
    );
    Some(Action::Rewrite(Op::constant(u128::from(holds))))
}

fn compare_constant_left(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cmp { pred, a, b } = cx.op(v) else {
        return None;
    };
    if cx.constant(a).is_none() || cx.constant(b).is_some() {
        return None;
    }
    Some(Action::Rewrite(Op::Cmp {
        pred: swap(pred),
        a: b,
        b: a,
    }))
}

fn equality_with_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<(Pred, ValueId, ValueId, u128)> {
    let Op::Cmp { pred, a, b } = cx.op(v) else {
        return None;
    };
    matches!(pred, Pred::Eq | Pred::Ne).then_some(())?;
    Some((pred, a, b, cx.constant(b)?))
}

/// `a - b == 0` is `a == b`, and so is `a ^ b == 0`.
fn compare_difference_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (pred, a, _, right) = equality_with_constant(cx, v)?;
    (right == 0).then_some(())?;
    let (op, x, y) = cx.bin(a)?;
    if !matches!(op, BinaryOp::Subtract | BinaryOp::Xor) || cx.bits(x) != cx.bits(y) {
        return None;
    }
    cx.consume(a);
    Some(Action::Rewrite(Op::Cmp { pred, a: x, b: y }))
}

/// `x + c == k` is `x == k - c`.
fn compare_sum_constant(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (pred, a, b, right) = equality_with_constant(cx, v)?;
    let (x, added) = binary_with_right_constant(cx, a, BinaryOp::Add)?;
    let bits = cx.bits(a);
    if cx.bits(x) != bits {
        return None;
    }
    cx.consume(a);
    cx.consume(b);
    let constant = cx.make_const(right.wrapping_sub(added) & low_mask(bits), bits)?;
    Some(Action::Rewrite(Op::Cmp {
        pred,
        a: x,
        b: constant,
    }))
}

/// Whether a one-bit comparison with a constant tests the bit itself
/// (`Some(true)`) or its negation.
fn bool_test(cx: &mut Cx<'_>, v: ValueId) -> Option<(ValueId, bool)> {
    let (pred, a, _, right) = equality_with_constant(cx, v)?;
    (cx.bits(a) == 1).then_some(())?;
    Some((a, (pred == Pred::Ne) == (right & 1 == 0)))
}

/// `b != 0` and `b == 1` on a one-bit value are the value.
fn compare_bool(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, positive) = bool_test(cx, v)?;
    positive.then_some(Action::Forward(a))
}

/// `(a pred b) == 0` is the negated comparison.
fn compare_negate(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (a, positive) = bool_test(cx, v)?;
    if positive {
        return None;
    }
    let Op::Cmp { pred, a: x, b: y } = cx.op(a) else {
        return None;
    };
    cx.consume(a);
    Some(Action::Rewrite(Op::Cmp {
        pred: negate(pred),
        a: x,
        b: y,
    }))
}

/// `zext(x) == 0` is `x == 0`.
fn compare_zero_extended(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let (pred, a, b, right) = equality_with_constant(cx, v)?;
    (right == 0).then_some(())?;
    let Op::Ext {
        signed: false,
        v: x,
    } = cx.op(a)
    else {
        return None;
    };
    cx.consume(a);
    cx.consume(b);
    let narrow = cx.bits(x);
    let zero = cx.make_const(0, narrow)?;
    Some(Action::Rewrite(Op::Cmp {
        pred,
        a: x,
        b: zero,
    }))
}

fn select_constant_condition(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    let condition = cx.constant(c)?;
    Some(Action::Forward(if condition == 1 { t } else { f }))
}

fn select_same(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { t, f, .. } = cx.op(v) else {
        return None;
    };
    cx.same(t, f).then_some(Action::Forward(t))
}

/// `c ? 1 : 0` is the condition, widened; `c ? 0 : 1` its negation.
fn select_bool(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    if cx.class(v) != Class::Int || cx.bits(c) != 1 {
        return None;
    }
    let bits = cx.bits(v);
    let positive = match (cx.constant(t)?, cx.constant(f)?) {
        (1, 0) => true,
        (0, 1) => false,
        _ => return None,
    };
    cx.consume(t);
    cx.consume(f);
    if positive {
        return Some(if bits == 1 {
            Action::Forward(c)
        } else {
            Action::Rewrite(Op::Ext {
                signed: false,
                v: c,
            })
        });
    }
    let zero = cx.make_const(0, 1)?;
    let negated = Op::Cmp {
        pred: Pred::Eq,
        a: c,
        b: zero,
    };
    if bits == 1 {
        return Some(Action::Rewrite(negated));
    }
    let negated = cx.make(negated, 1, Class::Int)?;
    Some(Action::Rewrite(Op::Ext {
        signed: false,
        v: negated,
    }))
}

fn integer_compare(cx: &mut Cx<'_>, value: ValueId) -> Option<(Pred, ValueId, ValueId)> {
    let Op::Cmp { pred, a, b } = cx.op(value) else {
        return None;
    };
    (cx.bits(value) == 1
        && cx.class(value) == Class::Int
        && cx.class(a) == Class::Int
        && cx.class(b) == Class::Int
        && cx.bits(a) == cx.bits(b))
    .then_some((pred, a, b))
}

/// An arm can stop referring to a leaf or to an integer view of a value
/// the surviving condition still reads. An independent load must survive.
fn compare_arm_can_drop(cx: &mut Cx<'_>, mut value: ValueId, a: ValueId, b: ValueId) -> bool {
    for _ in 0..4 {
        if cx.same(value, a) || cx.same(value, b) {
            return true;
        }
        match cx.op(value) {
            Op::Ext { v, .. } | Op::Extract { v, .. } => value = v,
            op => return op.is_leaf(),
        }
    }
    false
}

/// Consecutive predicated writes can leave an unreachable fallback in a
/// nested select. Resolve the inner select only under the outer arm's
/// proven integer predicate.
fn select_repeated_integer_compare(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    (cx.class(v) == Class::Int).then_some(())?;
    let (outer_pred, a, b) = integer_compare(cx, c)?;
    for (outer_truth, inner) in [(true, t), (false, f)] {
        let Op::Select {
            c: inner_condition,
            t: inner_true,
            f: inner_false,
        } = cx.op(inner)
        else {
            continue;
        };
        let Some((inner_pred, x, y)) = integer_compare(cx, inner_condition) else {
            continue;
        };
        let inner_pred = if cx.same(a, x) && cx.same(b, y) {
            inner_pred
        } else if cx.same(a, y) && cx.same(b, x) {
            swap(inner_pred)
        } else {
            continue;
        };
        let inner_truth = if inner_pred == outer_pred {
            outer_truth
        } else if inner_pred == negate(outer_pred) {
            !outer_truth
        } else {
            continue;
        };
        let (chosen, discarded) = if inner_truth {
            (inner_true, inner_false)
        } else {
            (inner_false, inner_true)
        };
        if cx.constant(chosen).is_none() || !compare_arm_can_drop(cx, discarded, a, b) {
            continue;
        }
        cx.consume(inner);
        cx.consume(inner_condition);
        return Some(Action::Rewrite(if outer_truth {
            Op::Select { c, t: chosen, f }
        } else {
            Op::Select { c, t, f: chosen }
        }));
    }
    None
}

/// Two writes of one register under opposite conditions (`vmovle d4, d7;
/// vmovgt d4, d5`) set it on every path, but each leaves a select whose
/// other arm is the value before it: `gt ? d5 : (le ? d7 : old)`. Under the
/// outer arm the inner condition is settled, so what the register held
/// before is not read, and is no parameter of the function. Of two opposite
/// relations between floating-point values the one that is false for a NaN
/// is kept: `a < b ? 1 : 2`, not `!(a < b) ? 2 : 1`.
fn select_opposite_condition(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    (cx.class(v) == Class::Int).then_some(())?;
    for (outer_truth, inner) in [(true, t), (false, f)] {
        let Op::Select {
            c: inner_condition,
            t: inner_true,
            f: inner_false,
        } = cx.op(inner)
        else {
            continue;
        };
        let Some(same) = same_or_opposite(cx, c, inner_condition) else {
            continue;
        };
        let (chosen, discarded) = if outer_truth == same {
            (inner_true, inner_false)
        } else {
            (inner_false, inner_true)
        };
        if !reads_no_memory(cx, discarded) {
            continue;
        }
        cx.consume(inner);
        let (t, f) = if outer_truth {
            (chosen, f)
        } else {
            (t, chosen)
        };
        let unordered = |op: &Op| {
            matches!(op, Op::FloatCmp { pred, .. } if matches!(
                pred,
                FloatPred::Ult | FloatPred::Ule | FloatPred::Ugt | FloatPred::Uge
            ))
        };
        return Some(Action::Rewrite(if !same && unordered(&cx.op(c)) {
            cx.consume(c);
            Op::Select {
                c: inner_condition,
                t: f,
                f: t,
            }
        } else {
            cx.consume(inner_condition);
            Op::Select { c, t, f }
        }));
    }
    None
}

/// Whether two conditions always agree (`true`) or never do (`false`), as
/// their operands and relations show; `None` where they do not.
fn same_or_opposite(cx: &mut Cx<'_>, a: ValueId, b: ValueId) -> Option<bool> {
    if cx.same(a, b) {
        return Some(true);
    }
    match (cx.op(a), cx.op(b)) {
        (Op::Cmp { .. }, Op::Cmp { .. }) => {
            let (outer, left, right) = integer_compare(cx, a)?;
            let (inner, x, y) = integer_compare(cx, b)?;
            let inner = if cx.same(left, x) && cx.same(right, y) {
                inner
            } else if cx.same(left, y) && cx.same(right, x) {
                swap(inner)
            } else {
                return None;
            };
            (inner == outer || inner == negate(outer)).then_some(inner == outer)
        }
        (
            Op::FloatCmp {
                pred: outer,
                compare: a,
            },
            Op::FloatCmp {
                pred: inner,
                compare: b,
            },
        ) => (cx.same(a, b) && (inner == outer || inner == outer.negated()))
            .then_some(inner == outer),
        // An A32 or A64 condition and the one with its low bit inverted;
        // 14 and 15 both always hold.
        (
            Op::Cond {
                cc: CondCode::Arm32(outer),
                flags: a,
            },
            Op::Cond {
                cc: CondCode::Arm32(inner),
                flags: b,
            },
        )
        | (
            Op::Cond {
                cc: CondCode::Aarch64(outer),
                flags: a,
            },
            Op::Cond {
                cc: CondCode::Aarch64(inner),
                flags: b,
            },
        ) => (outer < 14 && outer ^ inner <= 1 && cx.same(a, b)).then_some(inner == outer),
        _ => None,
    }
}

/// Whether a value can lose a reader without a read of memory losing its
/// last one: a read the code makes stays in the text.
fn reads_no_memory(cx: &mut Cx<'_>, value: ValueId) -> bool {
    let mut work: smallvec::SmallVec<[ValueId; 16]> = smallvec::smallvec![value];
    let mut next = 0;
    while let Some(&value) = work.get(next) {
        next += 1;
        if let Some(inputs) = cx.phi_inputs(value) {
            for input in inputs {
                if !work.contains(&input) {
                    work.push(input);
                }
            }
        } else {
            match cx.op(value) {
                op if op.is_leaf() => {}
                // The call itself stays.
                Op::CallResult { .. } => {}
                Op::Load { .. } | Op::Intrinsic { .. } | Op::Result { .. } | Op::Call(_) => {
                    return false;
                }
                op => op.for_each_operand(|operand| {
                    if !work.contains(&operand) {
                        work.push(operand);
                    }
                }),
            }
        }
        if work.len() > 16 {
            return false;
        }
    }
    true
}

/// On the equality arm of `x == 0`, the value of `x` and its
/// integer extensions or extracts is zero.
fn select_equal_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    (cx.class(v) == Class::Int).then_some(())?;
    let (pred, a, b) = integer_compare(cx, c)?;
    let (compared, zero) = if cx.constant(b) == Some(0) {
        (a, b)
    } else {
        (b, a)
    };
    (cx.constant(zero) == Some(0)).then_some(())?;
    let (fallback, other) = match pred {
        Pred::Eq => (t, f),
        Pred::Ne => (f, t),
        _ => return None,
    };
    cx.constant(other)?;
    let mut value = fallback;
    for _ in 0..4 {
        if cx.same(value, compared) {
            let bits = cx.bits(v);
            let zero = cx.make_const(0, bits)?;
            cx.consume(fallback);
            return Some(Action::Rewrite(match pred {
                Pred::Eq => Op::Select { c, t: zero, f },
                _ => Op::Select { c, t, f: zero },
            }));
        }
        match cx.op(value) {
            Op::Ext { v, .. } | Op::Extract { v, .. } => value = v,
            _ => return None,
        }
    }
    None
}

/// On the equality arm of `x == k`, `x - k` is zero: an ARM32 `SUBS`
/// that sets both the destination and Z, then a predicated write of an
/// immediate on NE. The subtraction must read the compared SSA value
/// itself at the comparison's width, so a narrower view of a wider value
/// never qualifies; `x + c` qualifies when `c` is `-k` at that width, the
/// form `sub_constant` gives `x - k`. Modular wraparound keeps `k - k`
/// zero. Only the pure subtraction leaves the arm: the comparison still
/// reads `x`, including a load or call result.
fn select_equal_subtract_zero(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Select { c, t, f } = cx.op(v) else {
        return None;
    };
    (cx.class(v) == Class::Int).then_some(())?;
    let (pred, a, b) = integer_compare(cx, c)?;
    let (difference, other) = match pred {
        Pred::Eq => (t, f),
        Pred::Ne => (f, t),
        _ => return None,
    };
    cx.constant(other)?;
    let bits = cx.bits(v);
    let (op, x, right) = cx.bin(difference)?;
    if cx.class(difference) != Class::Int
        || cx.bits(difference) != bits
        || cx.bits(a) != bits
        || cx.bits(x) != bits
        || cx.bits(right) != bits
    {
        return None;
    }
    let subtracted = match op {
        BinaryOp::Subtract => cx.constant(right)?,
        BinaryOp::Add => cx.constant(right)?.wrapping_neg() & low_mask(bits),
        _ => return None,
    };
    let tested = if cx.same(x, a) {
        cx.constant(b)?
    } else if cx.same(x, b) {
        cx.constant(a)?
    } else {
        return None;
    };
    (tested == subtracted).then_some(())?;
    let zero = cx.make_const(0, bits)?;
    cx.consume(difference);
    Some(Action::Rewrite(match pred {
        Pred::Eq => Op::Select { c, t: zero, f },
        _ => Op::Select { c, t, f: zero },
    }))
}

// Flags.

struct FlagsDef {
    id: ValueId,
    rule: FlagRule,
    op: BinaryOp,
    a: ValueId,
    b: ValueId,
    prev: Option<ValueId>,
    bits: u16,
}

fn flags_def(cx: &mut Cx<'_>, id: ValueId) -> Option<FlagsDef> {
    let id = cx.find(id);
    let Op::Flags {
        rule,
        op,
        a,
        b,
        prev,
    } = cx.op(id)
    else {
        return None;
    };
    Some(FlagsDef {
        id,
        rule,
        op,
        a,
        b,
        prev,
        bits: cx.bits(id),
    })
}

/// A shift or rotate by a constant count of zero leaves the flags alone.
fn flags_zero_count(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let def = flags_def(cx, v)?;
    if !matches!(def.rule, FlagRule::X86Shift | FlagRule::X86Rotate) {
        return None;
    }
    let count = cx.constant(def.b)?;
    (x86_count(count, def.bits) == 0).then_some(Action::Forward(def.prev?))
}

/// The unknown bit a flag rule leaves undefined.
fn undefined_flag(cx: &mut Cx<'_>, def: &FlagsDef) -> Option<Action> {
    let variable = if def.rule.uses_nzcv() {
        Variable::Nzcv
    } else {
        Variable::Flags
    };
    let var = cx.variable(&variable)?;
    let cause = cx.first_instruction(def.id)?;
    cx.consume(def.id);
    Some(Action::Rewrite(Op::Unknown { var, cause }))
}

/// Build a form over the operands of a flag definition. `previous` gives
/// the operation that reads the same thing from the tuple before it.
fn build_form(
    cx: &mut Cx<'_>,
    def: &FlagsDef,
    form: Form,
    result_op: Option<BinaryOp>,
    previous: impl FnOnce(ValueId) -> Op,
) -> Option<Action> {
    let operands_fit = cx.class(def.a) == Class::Int
        && cx.class(def.b) == Class::Int
        && cx.bits(def.a) == def.bits;
    match form {
        Form::Compare(pred) => {
            if !operands_fit || cx.bits(def.b) != def.bits {
                return None;
            }
            cx.consume(def.id);
            Some(Action::Rewrite(Op::Cmp {
                pred,
                a: def.a,
                b: def.b,
            }))
        }
        Form::ResultZero(pred) => {
            let op = result_op?;
            if !operands_fit || (!takes_count(op) && cx.bits(def.b) != def.bits) {
                return None;
            }
            cx.consume(def.id);
            let result = cx.make(Op::Bin(op, def.a, def.b), def.bits, Class::Int)?;
            let zero = cx.make_const(0, def.bits)?;
            Some(Action::Rewrite(Op::Cmp {
                pred,
                a: result,
                b: zero,
            }))
        }
        Form::LeftZero(pred) => {
            if !operands_fit {
                return None;
            }
            cx.consume(def.id);
            let zero = cx.make_const(0, def.bits)?;
            Some(Action::Rewrite(Op::Cmp {
                pred,
                a: def.a,
                b: zero,
            }))
        }
        Form::RightSet(set) => {
            if !operands_fit || cx.bits(def.b) != def.bits {
                return None;
            }
            cx.consume(def.id);
            let zero = cx.make_const(0, def.bits)?;
            Some(Action::Rewrite(Op::Cmp {
                pred: if set { Pred::Ne } else { Pred::Eq },
                a: def.b,
                b: zero,
            }))
        }
        Form::SumCarry { set } => {
            if !operands_fit || cx.bits(def.b) != def.bits {
                return None;
            }
            cx.consume(def.id);
            let sum = cx.make(Op::Bin(BinaryOp::Add, def.a, def.b), def.bits, Class::Int)?;
            Some(Action::Rewrite(Op::Cmp {
                pred: if set { Pred::Ult } else { Pred::Uge },
                a: sum,
                b: def.a,
            }))
        }
        Form::Constant(value) => {
            cx.consume(def.id);
            Some(Action::Rewrite(Op::constant(u128::from(value))))
        }
        Form::Previous => {
            let prev = def.prev?;
            cx.consume(def.id);
            Some(Action::Rewrite(previous(prev)))
        }
        Form::Undefined => undefined_flag(cx, def),
    }
}

fn flag_bit_recipe(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::FlagBit { which, flags } = cx.op(v) else {
        return None;
    };
    let def = flags_def(cx, flags)?;
    let form = conditions::flag_recipe(def.rule, which)?;
    let result_op = conditions::result_op(def.rule, def.op);
    build_form(cx, &def, form, result_op, |prev| Op::FlagBit {
        which,
        flags: prev,
    })
}

fn flags_select(cx: &mut Cx<'_>, flags: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
    let flags = cx.find(flags);
    let Op::Select { c, t, f } = cx.op(flags) else {
        return None;
    };
    (cx.class(flags) == Class::Flags && cx.bits(c) == 1).then_some((c, t, f))
}

/// A flag of a conditionally updated tuple is the selection of the flag of
/// either tuple.
fn flag_bit_over_select(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::FlagBit { which, flags } = cx.op(v) else {
        return None;
    };
    let (c, t, f) = flags_select(cx, flags)?;
    cx.consume(flags);
    let t = cx.make(Op::FlagBit { which, flags: t }, 1, Class::Int)?;
    let f = cx.make(Op::FlagBit { which, flags: f }, 1, Class::Int)?;
    Some(Action::Rewrite(Op::Select { c, t, f }))
}

fn cond_recipe(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond { cc, flags } = cx.op(v) else {
        return None;
    };
    let def = flags_def(cx, flags)?;
    let form = conditions::recipe(def.rule, cc)?;
    let result_op = conditions::result_op(def.rule, def.op);
    build_form(cx, &def, form, result_op, |prev| Op::Cond {
        cc,
        flags: prev,
    })
}

/// Recover a signed comparison from add flags and a known operand.
fn cond_aarch64_signed_add(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond {
        cc: CondCode::Aarch64(code @ 10..=13),
        flags,
    } = cx.op(v)
    else {
        return None;
    };
    let def = flags_def(cx, flags)?;
    if def.rule != FlagRule::Aarch64Add
        || def.op != BinaryOp::Add
        || cx.class(def.a) != Class::Int
        || cx.class(def.b) != Class::Int
        || cx.bits(def.a) != def.bits
        || cx.bits(def.b) != def.bits
    {
        return None;
    }
    let (a, constant) = if let Some(constant) = cx.constant(def.b) {
        (def.a, constant)
    } else {
        (def.b, cx.constant(def.a)?)
    };
    let (form, threshold) = conditions::aarch64_signed_add_recipe(code, constant, def.bits)?;
    cx.consume(def.id);
    match form {
        Form::Compare(pred) => {
            let b = cx.make_const(threshold, def.bits)?;
            Some(Action::Rewrite(Op::Cmp { pred, a, b }))
        }
        Form::Constant(value) => Some(Action::Rewrite(Op::constant(u128::from(value)))),
        _ => None,
    }
}

/// A condition on the flags of a shift by a constant count.
fn cond_shift_recipe(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond {
        cc: CondCode::X86(cc),
        flags,
    } = cx.op(v)
    else {
        return None;
    };
    let def = flags_def(cx, flags)?;
    (def.rule == FlagRule::X86Shift).then_some(())?;
    let count = x86_count(cx.constant(def.b)?, def.bits) as u32;
    let form = conditions::x86_shift_recipe(def.op, count, def.bits, cc)?;
    build_form(cx, &def, form, Some(def.op), |prev| Op::Cond {
        cc: CondCode::X86(cc),
        flags: prev,
    })
}

/// A condition on a conditionally updated tuple is the selection of the
/// condition on either tuple.
fn cond_over_select(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond { cc, flags } = cx.op(v) else {
        return None;
    };
    let (c, t, f) = flags_select(cx, flags)?;
    cx.consume(flags);
    let t = cx.make(Op::Cond { cc, flags: t }, 1, Class::Int)?;
    let f = cx.make(Op::Cond { cc, flags: f }, 1, Class::Int)?;
    Some(Action::Rewrite(Op::Select { c, t, f }))
}

/// A condition on the NZCV result of an A64 floating-point compare, or on
/// the APSR.NZCV an ARM32 `VMRS APSR_nzcv, FPSCR` copied from the FPSCR.NZCV
/// of a VFP compare (`VCMP`, `VCMPE`). Both compares set NZCV alike (Arm
/// ARM FPCompare: 0110 equal, 1000 less, 0010 greater, 0011 unordered), and
/// the condition codes of the two sets are the same.
fn cond_float_compare(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    if let Op::Cond {
        cc: CondCode::X86(cc),
        flags,
    } = cx.op(v)
    {
        return cond_x87_float_compare(cx, cc, flags);
    }
    if let Op::Cond {
        cc: CondCode::Arm32(code),
        flags,
    } = cx.op(v)
    {
        return cond_arm32_float_compare(cx, code, flags);
    }
    let Op::Cond {
        cc: CondCode::Aarch64(code),
        flags,
    } = cx.op(v)
    else {
        return None;
    };
    let flags = cx.find(flags);
    let Op::Result { of, index } = cx.op(flags) else {
        return None;
    };
    let Op::Intrinsic { name, .. } = cx.op(of) else {
        return None;
    };
    let compares = match cx.intrinsic(name)? {
        IntrinsicDef::Effect { effect, writes, .. } => {
            matches!(effect.as_ref(), Effect::Aarch64Float { op, .. } if op.is_unconditional_comparison())
                && writes
                    .get(usize::from(index))
                    .is_some_and(|&var| cx.is_variable(var, &Variable::Nzcv))
        }
        IntrinsicDef::Value { .. } | IntrinsicDef::Fence { .. } => false,
    };
    compares.then_some(())?;
    let pred = conditions::float_recipe(code)?;
    cx.consume(flags);
    Some(Action::Rewrite(Op::FloatCmp { pred, compare: of }))
}

/// `cond_float_compare` for x87 `fcomi`/`fcomip`/`fucomi`/`fucomip`: the flags
/// are produced directly by `ValueOp::X87Float { op: CompareFlags }`, which
/// sets ZF/PF/CF identically to `ucomisd`.
fn cond_x87_float_compare(
    cx: &mut Cx<'_>,
    cc: super::hir::X86Cc,
    flags: ValueId,
) -> Option<Action> {
    use super::hir::{FloatPred, ValueOp, X86Cc};
    let flags = cx.find(flags);
    let Op::Intrinsic { name, .. } = cx.op(flags) else {
        return None;
    };
    let compares = matches!(
        cx.intrinsic(name)?,
        IntrinsicDef::Value {
            op: ValueOp::Float {
                op: super::hir::FloatOp::Compare,
                ..
            } | ValueOp::X87Float {
                op: crate::ir::X87FloatOp::CompareFlags,
                ..
            }
        }
    );
    compares.then_some(())?;
    let pred = match cc {
        X86Cc::B => FloatPred::Ult,
        X86Cc::Ae => FloatPred::Oge,
        X86Cc::Be => FloatPred::Ule,
        X86Cc::A => FloatPred::Ogt,
        X86Cc::P => FloatPred::Uno,
        X86Cc::Np => FloatPred::Ord,
        _ => return None,
    };
    Some(Action::Rewrite(Op::FloatCmp {
        pred,
        compare: flags,
    }))
}

/// `cond_float_compare` for ARM32: the flags are the APSR.NZCV result of an
/// `Arm32Float` `TransferFlags` intrinsic, whose one argument is the
/// FPSCR.NZCV value of a VFP comparison (`ValueOp::Arm32Float` of a
/// comparison's result).
fn cond_arm32_float_compare(cx: &mut Cx<'_>, code: u8, flags: ValueId) -> Option<Action> {
    use super::hir::ValueOp;
    use crate::ir::Arm32FloatOp;
    let flags = cx.find(flags);
    let Op::Result {
        of: transfer,
        index,
    } = cx.op(flags)
    else {
        return None;
    };
    let Op::Intrinsic { name, .. } = cx.op(transfer) else {
        return None;
    };
    let transfers = match cx.intrinsic(name)? {
        IntrinsicDef::Effect { effect, writes, .. } => {
            matches!(
                effect.as_ref(),
                Effect::Arm32Float {
                    op: Arm32FloatOp::TransferFlags,
                    ..
                }
            ) && writes
                .get(usize::from(index))
                .is_some_and(|&var| cx.is_variable(var, &Variable::Nzcv))
        }
        IntrinsicDef::Value { .. } | IntrinsicDef::Fence { .. } => false,
    };
    transfers.then_some(())?;
    let [nzcv] = cx.intrinsic_args(transfer)?[..] else {
        return None;
    };
    let Op::Intrinsic { name, .. } = cx.op(nzcv) else {
        return None;
    };
    let compares = matches!(
        cx.intrinsic(name)?,
        IntrinsicDef::Value {
            op: ValueOp::Arm32Float {
                op,
                exceptions: false,
                ..
            }
        } if op.is_comparison()
    );
    compares.then_some(())?;
    let pred = conditions::float_recipe(code)?;
    cx.consume(flags);
    Some(Action::Rewrite(Op::FloatCmp {
        pred,
        compare: cx.find(nzcv),
    }))
}

/// The effect, the read and written variables and the arguments of the
/// intrinsic that `of` computes.
fn effect_of(
    cx: &mut Cx<'_>,
    of: ValueId,
) -> Option<(Effect, Vec<VarId>, Vec<VarId>, Vec<ValueId>)> {
    let Op::Intrinsic { name, .. } = cx.op(of) else {
        return None;
    };
    let args = cx.intrinsic_args(of)?;
    match cx.intrinsic(name)? {
        IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        } => Some((effect.as_ref().clone(), reads.clone(), writes.clone(), args)),
        IntrinsicDef::Value { .. } | IntrinsicDef::Fence { .. } => None,
    }
}

/// ZF after CMPXCHG, as a comparison of the accumulator with itself.
///
/// CMPXCHG compares the accumulator with the destination and sets the
/// flags as `cmp` does; ZF is set when the two are equal. When they are,
/// the destination receives the source and the accumulator keeps its
/// value; when they are not, the accumulator receives the destination's
/// old value, which differs from the accumulator's. Either way ZF says
/// whether the accumulator's low `bits` bits are the same after the
/// instruction as before it. A register destination that is the
/// accumulator itself is not rewritten.
fn cond_compare_exchange(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond {
        cc: CondCode::X86(cc @ (X86Cc::E | X86Cc::Ne)),
        flags,
    } = cx.op(v)
    else {
        return None;
    };
    let flags = cx.find(flags);
    let Op::Result { of, index } = cx.op(flags) else {
        return None;
    };
    let (effect, reads, writes, args) = effect_of(cx, of)?;
    let Effect::X86CompareExchange {
        destination, bits, ..
    } = effect
    else {
        return None;
    };
    if matches!(&destination, Location::Register { slice } if slice.root == "rax")
        || !matches!(bits, 8 | 16 | 32 | 64)
    {
        return None;
    }
    let wrote_flags = writes
        .get(usize::from(index))
        .is_some_and(|&var| cx.is_variable(var, &Variable::Flags));
    wrote_flags.then_some(())?;
    let rax = cx.variable(&Variable::Register { root: "rax".into() })?;
    let before = read_arg(&reads, &args, rax)?;
    let after_index = u8::try_from(writes.iter().position(|&var| var == rax)?).ok()?;
    let width = cx.bits(before);
    if cx.class(before) != Class::Int || width < bits {
        return None;
    }
    let after = cx.make(
        Op::Result {
            of,
            index: after_index,
        },
        width,
        Class::Int,
    )?;
    let (a, b) = if bits < width {
        (
            cx.make(Op::Extract { lo: 0, v: after }, bits, Class::Int)?,
            cx.make(Op::Extract { lo: 0, v: before }, bits, Class::Int)?,
        )
    } else {
        (after, before)
    };
    cx.consume(flags);
    Some(Action::Rewrite(Op::Cmp {
        pred: if cc == X86Cc::E { Pred::Eq } else { Pred::Ne },
        a,
        b,
    }))
}

/// A condition on the flags of an x86 bit test of a register (BT, BTS, BTR,
/// BTC). The Intel SDM defines CF as the selected bit of the operand before
/// the update, with the bit offset taken modulo the operand size for a
/// register operand, and leaves ZF unaffected; OF, SF, AF and PF are
/// undefined, so conditions on them are left alone. `B`/`AE` become that bit
/// and its negation; `E`/`NE` read the incoming flags.
fn cond_x86_bit_test(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Cond {
        cc: CondCode::X86(cc),
        flags,
    } = cx.op(v)
    else {
        return None;
    };
    let flags = cx.find(flags);
    let Op::Result { of, index } = cx.op(flags) else {
        return None;
    };
    let Op::Intrinsic { name, .. } = cx.op(of) else {
        return None;
    };
    let (slice, position, bits, reads, writes) = match cx.intrinsic(name)? {
        IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        } => match effect.as_ref() {
            Effect::X86BitTest {
                target: Location::Register { slice },
                index,
                bits,
                ..
            } => (
                slice.clone(),
                index.clone(),
                *bits,
                reads.clone(),
                writes.clone(),
            ),
            _ => return None,
        },
        IntrinsicDef::Value { .. } | IntrinsicDef::Fence { .. } => return None,
    };
    if !matches!(bits, 16 | 32 | 64) || usize::from(slice.bits) != usize::from(bits) {
        return None;
    }
    let flags_var = cx.variable(&Variable::Flags)?;
    (writes.get(usize::from(index)) == Some(&flags_var)).then_some(())?;
    let args = cx.intrinsic_args(of)?;
    let arg = |var| read_arg(&reads, &args, var);
    match cc {
        X86Cc::E | X86Cc::Ne => {
            let incoming = arg(flags_var)?;
            cx.consume(flags);
            return Some(Action::Rewrite(Op::Cond {
                cc: CondCode::X86(cc),
                flags: incoming,
            }));
        }
        X86Cc::B | X86Cc::Ae => {}
        _ => return None,
    }
    // The register operand and the bit offset, at the operand size.
    let operand = register_slice(cx, &reads, &args, &slice.root, slice.low_bit, bits)?;
    // A constant offset selects one bit: extract it directly.
    if let IrValue::Constant { value, .. } = position {
        let lo = (u128::from(value) % u128::from(bits)) as u8;
        cx.consume(flags);
        if cc == X86Cc::B {
            return Some(Action::Rewrite(Op::Extract { lo, v: operand }));
        }
        let bit = cx.make(Op::Extract { lo, v: operand }, 1, Class::Int)?;
        return Some(Action::Rewrite(Op::Not(bit)));
    }
    let offset = match &position {
        IrValue::Constant { value, .. } => cx.make_const(u128::from(*value), bits)?,
        IrValue::Read { location } => match location.as_ref() {
            Location::Register { slice: index } => {
                let width = u16::from(index.bits);
                let read = register_slice(cx, &reads, &args, &index.root, index.low_bit, width)?;
                match width.cmp(&bits) {
                    std::cmp::Ordering::Equal => read,
                    std::cmp::Ordering::Less => cx.make(
                        Op::Ext {
                            signed: false,
                            v: read,
                        },
                        bits,
                        Class::Int,
                    )?,
                    std::cmp::Ordering::Greater => {
                        cx.make(Op::Extract { lo: 0, v: read }, bits, Class::Int)?
                    }
                }
            }
            Location::Memory { .. } => return None,
        },
        _ => return None,
    };
    let modulus = cx.make_const(u128::from(bits - 1), bits)?;
    let offset = cx.make(Op::Bin(BinaryOp::And, offset, modulus), bits, Class::Int)?;
    let shifted = cx.make(
        Op::Bin(BinaryOp::ShiftRight, operand, offset),
        bits,
        Class::Int,
    )?;
    cx.consume(flags);
    if cc == X86Cc::B {
        return Some(Action::Rewrite(Op::Extract { lo: 0, v: shifted }));
    }
    let bit = cx.make(Op::Extract { lo: 0, v: shifted }, 1, Class::Int)?;
    Some(Action::Rewrite(Op::Not(bit)))
}

/// The argument an intrinsic receives for variable `var`.
fn read_arg(reads: &[VarId], args: &[ValueId], var: VarId) -> Option<ValueId> {
    reads
        .iter()
        .position(|&read| read == var)
        .and_then(|at| args.get(at).copied())
}

/// Bits `low_bit .. low_bit + width` of the register `root` as an
/// intrinsic reads it.
fn register_slice(
    cx: &mut Cx<'_>,
    reads: &[VarId],
    args: &[ValueId],
    root: &str,
    low_bit: u8,
    width: u16,
) -> Option<ValueId> {
    let var = cx.variable(&Variable::Register { root: root.into() })?;
    let whole = read_arg(reads, args, var)?;
    let root_bits = cx.bits(whole);
    if low_bit == 0 && root_bits == width {
        return Some(whole);
    }
    (u16::from(low_bit) + width <= root_bits).then_some(())?;
    cx.make(
        Op::Extract {
            lo: low_bit,
            v: whole,
        },
        width,
        Class::Int,
    )
}

/// A BT, BTS, BTR or BTC of a whole register at a constant bit: the
/// register's value before the instruction, and the bit's position. The
/// position is taken modulo the operand width, as the instruction takes it
/// for a register operand.
fn bit_test_of(
    cx: &mut Cx<'_>,
    of: ValueId,
) -> Option<(ValueId, u8, Option<X86BitUpdate>, u16, Vec<VarId>, VarId)> {
    let (effect, reads, writes, args) = effect_of(cx, of)?;
    let Effect::X86BitTest {
        target: Location::Register { slice },
        index: IrValue::Constant { value, .. },
        update,
        bits,
    } = effect
    else {
        return None;
    };
    if slice.low_bit != 0 || u16::from(slice.bits) != bits || !matches!(bits, 16 | 32 | 64) {
        return None;
    }
    let var = cx.variable(&Variable::Register {
        root: slice.root.into(),
    })?;
    let before = read_arg(&reads, &args, var)?;
    if cx.class(before) != Class::Int || cx.bits(before) < bits {
        return None;
    }
    let position = (u128::from(value) % u128::from(bits)) as u8;
    Some((before, position, update, bits, writes, var))
}

/// The register a 64-bit BTS, BTR or BTC at a constant bit writes: the
/// value before it with that bit set, cleared or flipped. Narrower forms
/// are left alone: a 32-bit register write also clears the upper half.
fn bit_test_update(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    let Op::Result { of, index } = cx.op(v) else {
        return None;
    };
    let (before, position, update, bits, writes, var) = bit_test_of(cx, of)?;
    if bits != 64 || cx.bits(v) != 64 || writes.get(usize::from(index)) != Some(&var) {
        return None;
    }
    let bit = 1u128 << position;
    let (op, constant) = match update? {
        X86BitUpdate::Set => (BinaryOp::Or, bit),
        X86BitUpdate::Reset => (BinaryOp::And, !bit & low_mask(64)),
        X86BitUpdate::Complement => (BinaryOp::Xor, bit),
    };
    let constant = cx.make_const(constant, 64)?;
    Some(Action::Rewrite(Op::Bin(op, before, constant)))
}

/// Constant-fold deterministic IEEE-754 canonical scalar float operations
/// (`ValueOp::Float`). Leaves `NarrowF64ToF32` (32-bit float stores) and
/// `Compare` (consumed by `Op::FloatCmp`) intact so store typing and
/// comparison folding remain exact.
fn fold_float_const(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    use super::hir::{FloatOp, ValueOp};
    let Op::Intrinsic { name, .. } = cx.op(v) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float { op, format },
    } = *cx.intrinsic(name)?
    else {
        return None;
    };
    if matches!(op, FloatOp::NarrowF64ToF32 | FloatOp::Compare) {
        return None;
    }
    let args = cx.intrinsic_args(v)?;
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        let a = cx.find(a);
        let c = cx.constant(a)?;
        vals.push((Some(c), cx.bits(a)));
    }
    let folded = super::eval::eval_canonical_float(op, format, &vals, cx.bits(v)).ok()??;
    Some(Action::Rewrite(Op::constant(folded)))
}

/// `-(-x) == x` in IEEE-754 floating-point (exact for all bit patterns,
/// including NaNs and signed zeros).
fn float_neg_neg(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    use super::hir::{FloatOp, ValueOp};
    let Op::Intrinsic { name, .. } = cx.op(v) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float {
            op: FloatOp::Neg,
            format,
        },
    } = *cx.intrinsic(name)?
    else {
        return None;
    };
    let [inner] = cx.intrinsic_args(v)?[..] else {
        return None;
    };
    let inner = cx.find(inner);
    let Op::Intrinsic { name: iname, .. } = cx.op(inner) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float {
            op: FloatOp::Neg,
            format: ifmt,
        },
    } = *cx.intrinsic(iname)?
    else {
        return None;
    };
    if format != ifmt {
        return None;
    }
    let [orig] = cx.intrinsic_args(inner)?[..] else {
        return None;
    };
    let orig = cx.find(orig);
    (cx.bits(orig) == cx.bits(v)).then_some(Action::Forward(orig))
}

/// `fabs(fabs(x)) == fabs(x)` in IEEE-754 floating-point (exact for all bit
/// patterns, including NaNs).
fn float_abs_abs(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    use super::hir::{FloatOp, ValueOp};
    let Op::Intrinsic { name, .. } = cx.op(v) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float {
            op: FloatOp::Abs,
            format,
        },
    } = *cx.intrinsic(name)?
    else {
        return None;
    };
    let [inner] = cx.intrinsic_args(v)?[..] else {
        return None;
    };
    let inner = cx.find(inner);
    let Op::Intrinsic { name: iname, .. } = cx.op(inner) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float {
            op: FloatOp::Abs,
            format: ifmt,
        },
    } = *cx.intrinsic(iname)?
    else {
        return None;
    };
    if format != ifmt {
        return None;
    }
    (cx.bits(inner) == cx.bits(v)).then_some(Action::Forward(inner))
}

/// Constant-fold `Op::FloatCmp` when both operands of its canonical
/// `FloatOp::Compare` source are constants (respecting IEEE-754 NaN ordering).
fn fold_float_compare(cx: &mut Cx<'_>, v: ValueId) -> Option<Action> {
    use super::hir::{FloatOp, ValueOp};
    let Op::FloatCmp { pred, compare } = cx.op(v) else {
        return None;
    };
    let compare = cx.find(compare);
    let Op::Intrinsic { name, .. } = cx.op(compare) else {
        return None;
    };
    let IntrinsicDef::Value {
        op: ValueOp::Float {
            op: FloatOp::Compare,
            format,
        },
    } = *cx.intrinsic(name)?
    else {
        return None;
    };
    let [a, b] = cx.intrinsic_args(compare)?[..] else {
        return None;
    };
    let (a, b) = (cx.find(a), cx.find(b));
    let (ca, cb) = (cx.constant(a)?, cx.constant(b)?);
    let code = super::eval::eval_canonical_float(
        FloatOp::Compare,
        format,
        &[(Some(ca), cx.bits(a)), (Some(cb), cx.bits(b))],
        32,
    )
    .ok()??;
    let lt = (code & 1) != 0;
    let gt = (code & 2) != 0;
    let eq = (code & 4) != 0;
    let un = (code & 8) != 0;
    let hit = match pred {
        FloatPred::Oeq => eq,
        FloatPred::Une => !eq,
        FloatPred::Olt => lt,
        FloatPred::Ult => lt || un,
        FloatPred::Ole => lt || eq,
        FloatPred::Ule => lt || eq || un,
        FloatPred::Ogt => gt,
        FloatPred::Ugt => gt || un,
        FloatPred::Oge => gt || eq,
        FloatPred::Uge => gt || eq || un,
        FloatPred::Uno => un,
        FloatPred::Ord => !un,
    };
    Some(Action::Rewrite(Op::constant(u128::from(hit))))
}

#[cfg(test)]
#[path = "rules_tests.rs"]
pub(crate) mod tests;
