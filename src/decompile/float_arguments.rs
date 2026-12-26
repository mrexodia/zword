//! The floating-point argument registers the header of a function declares.
//!
//! A text that reads `fa0` or `xmm1` has to declare it. The layers of
//! `xmm_results` list the registers of the functions whose values they show
//! (rows 74 and 83, and row 85 for ARM32). A Microsoft x64 function that only
//! stores one selects none of those rows, and the conventions of RISC-V,
//! MIPS and PowerPC had no table there. The 0.2.5 outputs declare the
//! register under every convention of [`FloatArguments::of`].
//!
//! Which order the parameters have is a question of the convention
//! ([`Order`]). Where the registers do not answer it, the text is partial
//! with that reason (`FunctionSummary::mixed_parameter_classes`), as it is
//! for System V AMD64 and AAPCS64.

use super::calls::CallTable;
use super::emit::{printed_operands, terminator_operands, whole_byte_swap};
use super::hir::{BlockId, Function, Op, Terminator, ValueId, VarId};
use super::stack_arguments::deep_stack_offset;
use super::summary::{Param, ParamPlace, real_uses};
use super::xmm_results::{FloatConvention, instruction_bytes};
use crate::ir::{CallConvention, FunctionIr};

/// What the argument registers say about the order of the parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    /// The parameter's position chooses the register in either class.
    Position,
    /// Each class is numbered by itself. A function that reads both classes
    /// does not show the order between them.
    Class,
    /// Each class is numbered by itself, and a floating-point argument uses
    /// up the integer register of its position. The integer registers a
    /// function reads without a gap come first.
    Shadowed,
    /// MIPS O32: a floating-point register is used only for the first two
    /// parameters, and only if the first one is a floating-point number. It
    /// uses up the integer registers of its position.
    Leading,
}

/// The floating-point argument registers of a convention.
#[derive(Debug, Clone, Copy)]
pub(super) struct FloatArguments {
    pub registers: &'static [&'static str],
    /// The width of one register.
    pub bits: u16,
    pub order: Order,
    /// A register of which a scalar conversion only keeps the upper lanes
    /// is no parameter (`summary::only_lane_preserved`).
    pub skip_kept_lanes: bool,
    /// Nor is one that an AArch64 operation only merges into, which the text
    /// leaves out (`emit_text::merged_register`).
    pub skip_merged: bool,
}

impl FloatArguments {
    /// The registers the layers of `xmm_results` list, by their rules.
    pub fn shown(convention: CallConvention) -> Option<Self> {
        let float = FloatConvention::of(convention)?;
        let registers = float.argument_registers();
        let microsoft = float == FloatConvention::MicrosoftX64;
        (!registers.is_empty()).then_some(Self {
            registers,
            bits: if float == FloatConvention::Aapcs32Vfp {
                64
            } else {
                128
            },
            order: if microsoft {
                Order::Position
            } else {
                Order::Class
            },
            skip_kept_lanes: !microsoft,
            skip_merged: false,
        })
    }

    /// The registers of every convention that has some.
    pub fn of(convention: CallConvention) -> Option<Self> {
        let (registers, bits, order) = match convention {
            CallConvention::RiscvLp64 => (super::abi::RISCV_LP64D.fp_args, 64, Order::Class),
            CallConvention::Ppc32Sysv => (super::abi::PPC32_SYSV.fp_args, 64, Order::Class),
            CallConvention::Ppc64ElfV1 => (super::abi::PPC64_ELFV1.fp_args, 64, Order::Shadowed),
            CallConvention::Ppc64ElfV2 => (super::abi::PPC64_ELFV2.fp_args, 64, Order::Shadowed),
            CallConvention::CellPpuIlp32 => {
                (super::abi::CELL_PPU_ILP32.fp_args, 64, Order::Shadowed)
            }
            CallConvention::MipsN32
            | CallConvention::MipsN32Be
            | CallConvention::MipsN64
            | CallConvention::MipsN64Be => (super::abi::MIPS_N64.fp_args, 64, Order::Position),
            // `F0` to `F15` and `X0` to `X14`. (`shown` lists none for Go.)
            CallConvention::GoInternalArm64 => {
                (super::abi::GO_INTERNAL_ARM64.fp_args, 128, Order::Class)
            }
            CallConvention::GoInternalAmd64 => {
                (super::abi::GO_INTERNAL_AMD64.fp_args, 128, Order::Class)
            }
            // The registers hold 32 bits: a `double` is in two of them.
            CallConvention::Mips32O32 | CallConvention::Mips32O32Be => {
                (O32_REGISTERS, 32, Order::Leading)
            }
            _ => {
                return Self::shown(convention).map(|shown| Self {
                    skip_kept_lanes: true,
                    skip_merged: true,
                    ..shown
                });
            }
        };
        Some(Self {
            registers,
            bits,
            order,
            skip_kept_lanes: true,
            skip_merged: true,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.registers.contains(&name)
    }

    /// Whether `params` hold registers of both classes and the convention
    /// does not say in which order.
    pub fn order_is_open(&self, params: &[Param], integers: &[&str]) -> bool {
        let registers = || {
            params
                .iter()
                .filter(|param| !matches!(param.place, ParamPlace::Stack { .. }))
        };
        let integer = || registers().filter(|param| !self.contains(&param.name));
        if !registers().any(|param| self.contains(&param.name)) || integer().next().is_none() {
            return false;
        }
        match self.order {
            Order::Position => false,
            Order::Class => true,
            // A register the function does not read may stand for a
            // floating-point parameter or for one it leaves unread.
            Order::Shadowed => {
                integer().any(|param| param.confidence == super::confidence::Confidence::Low)
            }
            // The first integer register is used up by the first parameter.
            Order::Leading => integer().any(|param| integers.first() == Some(&param.name.as_str())),
        }
    }
}

/// `$f12` to `$f15`, the two registers of each of the first two parameters.
const O32_REGISTERS: &[&str] = &["mips32_f12", "mips32_f13", "mips32_f14", "mips32_f15"];

/// Of the O32 registers a function reads, those its header lists, and the
/// integer registers their parameters use up.
pub(super) fn o32_places(read: [bool; 4]) -> ([bool; 4], usize) {
    let [first, first_high, second, second_high] = read;
    let second_used = second || second_high;
    let listed = [
        first || first_high || second_used,
        first_high,
        second_used,
        second_high,
    ];
    let words = match (second_used, first_high || second_high) {
        (true, true) => 4,
        (true, false) => 2,
        (false, true) => 2,
        (false, false) => usize::from(first),
    };
    (listed, words)
}

/// The registers a variadic System V PowerPC function only saves for
/// `va_arg`: its entry block ends with `bne cr1, T` (the caller sets bit 6
/// of CR if it passes a floating-point argument in a register), and the block
/// behind it stores them into the save area. They are no parameters, unless
/// the text reads one elsewhere.
pub(super) fn saved_for_variadic(
    ir: &FunctionIr,
    function: &Function,
    calls: &CallTable,
) -> Vec<VarId> {
    let guard = || {
        let entry = ir.blocks.iter().find(|block| block.start == ir.entry)?;
        let last = entry.instructions.last()?;
        // bc 4, 6 with either branch hint.
        let [high, low, _, _] = instruction_bytes(last)?.as_slice().try_into().ok()?;
        let high = u16::from_be_bytes([high, low]);
        // The bit as the caller left it, not one the function computed.
        (high & 0xff9f == 0x4086 && asks_the_caller(function))
            .then_some(last.address.wrapping_add(4))
    };
    let Some(behind) = guard() else {
        return Vec::new();
    };
    let Some(saves) = function.blocks.iter().find(|block| block.start == behind) else {
        return Vec::new();
    };
    let Some(sp) = (0..function.vars.len() as VarId)
        .find(|&var| function.var_name_ref(var) == super::abi::PPC32_SYSV.stack_pointer)
    else {
        return Vec::new();
    };
    let mut stored = vec![false; function.values.len()];
    let mut saving = vec![false; function.values.len()];
    // Memory is big-endian: the store is one of the swapped register.
    let mut swapped = Vec::new();
    for &id in &saves.body {
        let Op::Store { addr, v, .. } = function.value(id).op else {
            continue;
        };
        // The save area is in the frame. A store anywhere else is a use.
        if deep_stack_offset(function, addr, sp).is_none() {
            continue;
        }
        let register = whole_byte_swap(function, v).unwrap_or(v);
        if matches!(function.value(register).op, Op::LiveIn(_)) {
            saving[id as usize] = true;
            stored[register as usize] = true;
            if register != v {
                saving[v as usize] = true;
                swapped.push((v, register));
            }
        }
    }
    // What the text shows but for those stores. The function also holds
    // values nothing uses any more, and a return holds registers it does not
    // show.
    let used = real_uses(function, calls, true);
    let mut elsewhere = vec![false; function.values.len()];
    let mut operands = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        if !used[id] || saving[id] {
            continue;
        }
        if let Op::Phi { inputs, .. } = &value.op {
            operands.clear();
            operands.extend(inputs.iter().map(|&(_, input)| input));
        } else {
            printed_operands(function, calls, id as ValueId, &mut operands);
        }
        for &operand in &operands {
            elsewhere[operand as usize] = true;
        }
    }
    for block in 0..function.blocks.len() {
        terminator_operands(function, calls, block as BlockId, &mut operands);
        for &operand in &operands {
            elsewhere[operand as usize] = true;
        }
    }
    // Another store of the same register shares the swapped value.
    for (value, register) in swapped {
        if elsewhere[value as usize] {
            elsewhere[register as usize] = true;
        }
    }
    function
        .values
        .iter()
        .enumerate()
        .filter_map(|(id, value)| match value.op {
            Op::LiveIn(var)
                if stored[id]
                    && !elsewhere[id]
                    && super::abi::PPC32_SYSV
                        .fp_args
                        .contains(&function.var_name(var).as_str()) =>
            {
                Some(var)
            }
            _ => None,
        })
        .collect()
}

/// Whether the entry block of `function` branches on the bit `cr1.eq` with
/// the value it had at the entry, and on nothing else.
fn asks_the_caller(function: &Function) -> bool {
    let Some(Terminator::Branch { cond, .. }) = function.blocks.first().map(|block| &block.term)
    else {
        return false;
    };
    let mut asked = false;
    let mut work = vec![*cond];
    // The condition is that bit, or its opposite.
    for _ in 0..16 {
        let Some(id) = work.pop() else {
            return asked;
        };
        match &function.value(id).op {
            Op::Const(_) => {}
            Op::LiveIn(var) if function.var_is(*var, "ppc_cr1_eq") => asked = true,
            op @ (Op::Not(_)
            | Op::Neg(_)
            | Op::Bin(..)
            | Op::Cmp { .. }
            | Op::Ext { .. }
            | Op::Extract { .. }
            | Op::Select { .. }) => {
                op.for_each_operand(|operand| work.push(operand));
            }
            _ => return false,
        }
    }
    false
}
