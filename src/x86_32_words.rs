//! What a PE i386 function does with a value of ECX or EDX that it pushes,
//! and what a call takes of it (from 0.2.5, [`ReadRule::Outputs025`]).
//!
//! `push ecx` alone says nothing of ECX: a compiler pushes a register it
//! does not need to get four bytes of stack. What becomes of the word
//! decides. The function reads the entry value of the register where
//!
//! - an instruction reads the word before anything overwrites it,
//! - a call takes the word as an argument, and the callee is known to read
//!   it: its code does, or its name or prototype counts the word, or
//! - a pop brings the value back into a register and that is read.
//!
//! In 32-bit `python313.dll`, whose debug information says where each
//! parameter lies, a pushed register whose word the callee's code reads was
//! a parameter in 55 of 55 cases. Where the callee is not known to read the
//! word, some were none.
//!
//! The words are followed only where their place is known. A function that
//! uses the address of one, or calls something whose stack effect is not
//! known, may have changed it: the word is then forgotten, and the register
//! is not claimed to be a parameter for it.

use iced_x86::{Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};

use super::{
    CallStep, CalleeStack, ECX, EDX, ESP, I386Basis, I386Call, I386Kind, ImportEvidence, ReadRule,
    State, index_of, offset_in_frame, sets_constant,
};

/// Most pushed words followed at once.
const MAX_WORDS: usize = 32;

/// The first `count` stack words, as a mask. The words behind the 32nd are
/// not followed: nothing says that they are read.
pub(super) fn first_words(count: u32) -> u32 {
    match count {
        32.. => u32::MAX,
        count => (1 << count) - 1,
    }
}

/// The stack arguments of a function that the `size` bytes at `offset` from
/// its return address touch, as a mask.
fn arguments_at(offset: i64, size: i64) -> u32 {
    let (start, end) = ((offset - 4).max(0), offset - 4 + size);
    if end <= start || start >= 32 * 4 {
        return 0;
    }
    let first = (start / 4) as u32;
    let last = ((end - 1) / 4).min(31) as u32;
    first_words(last + 1) & !first_words(first)
}

/// The words of the frame this module follows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FrameWords {
    /// The words below the return address that on some path hold what a
    /// register held at the entry, by their offset from the return address,
    /// with the registers (bits of `REGISTERS`).
    pushed: Vec<(i64, u8)>,
    /// The stack arguments the function has overwritten on every path.
    overwritten: u32,
}

impl FrameWords {
    /// What holds where two paths join: a word may hold the entry value when
    /// it does on one of them.
    pub(super) fn join(&self, other: &Self) -> Self {
        let mut pushed = self.pushed.clone();
        for &(offset, registers) in &other.pushed {
            if let Some((_, known)) = pushed.iter_mut().find(|(known, _)| *known == offset) {
                *known |= registers;
            } else if pushed.len() < MAX_WORDS {
                pushed.push((offset, registers));
            }
        }
        // One order, so that equal states compare equal.
        pushed.sort_unstable();
        Self {
            pushed,
            overwritten: self.overwritten & other.overwritten,
        }
    }

    pub(super) fn forget(&mut self) {
        self.pushed.clear();
    }

    /// Forget the words from `offset` up: the address of an object there is
    /// used as a value, and the object may reach over them.
    fn forget_from(&mut self, offset: i64) {
        self.pushed.retain(|&(word, _)| word + 4 <= offset);
    }

    /// Forget the words below `offset`: they are no longer allocated.
    fn forget_below(&mut self, offset: i64) {
        self.pushed.retain(|&(word, _)| word >= offset);
    }

    fn overwrite(&mut self, offset: i64, size: i64) {
        self.pushed
            .retain(|&(word, _)| word + 4 <= offset || offset + size <= word);
        // Only a whole word is gone.
        let whole = (offset + 3).div_euclid(4) * 4;
        let end = (offset + size).div_euclid(4) * 4;
        self.overwritten |= arguments_at(whole, end - whole);
    }

    /// The registers whose entry value the `size` bytes at `offset` may hold.
    pub(super) fn held(&self, offset: i64, size: i64) -> u8 {
        self.pushed
            .iter()
            .filter(|&&(word, _)| word < offset + size && offset < word + 4)
            .fold(0, |held, &(_, registers)| held | registers)
    }

    /// The function's own stack arguments that a read of `size` bytes at
    /// `offset` takes as its caller left them.
    pub(super) fn arguments_read(&self, offset: i64, size: i64) -> u32 {
        arguments_at(offset, size) & !self.overwritten
    }
}

/// Whether the reads `instruction` makes of its memory operands count: not
/// what it does to the stack itself (a pop into a register restores it, and
/// [`follow`] says what the register holds then), and not `and [m], 0`.
pub(super) fn reads_memory(instruction: &Instruction) -> bool {
    match instruction.mnemonic() {
        Mnemonic::Pop => instruction.op0_kind() != OpKind::Register,
        Mnemonic::Popa | Mnemonic::Popad | Mnemonic::Leave | Mnemonic::Ret | Mnemonic::Retf => {
            false
        }
        _ => !sets_constant(instruction),
    }
}

/// What an instruction found, as far as [`follow`] needs it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Before {
    esp: Option<i64>,
    ebp: Option<i64>,
    holds: [u8; 8],
    written_bytes: [u8; 8],
}

impl From<&State> for Before {
    fn from(state: &State) -> Self {
        Self {
            esp: state.esp,
            ebp: state.ebp,
            holds: state.holds,
            written_bytes: state.written_bytes,
        }
    }
}

impl Before {
    /// Whether the register holds an address of the frame, at a known place.
    fn is_frame(&self, register: Register) -> bool {
        match register {
            Register::ESP => self.esp.is_some(),
            Register::EBP => self.ebp.is_some(),
            _ => false,
        }
    }
}

/// The words of the frame after one instruction, whose effect on the
/// registers is already in `state`.
pub(super) fn follow(
    state: &mut State,
    before: Before,
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    step: Option<CallStep>,
) {
    if let Some(step) = step {
        // The words it pops are gone. The others are as they were, or the
        // callee has changed an argument, which no compiled caller reads.
        match (step, state.esp) {
            (CallStep::Pops(_), Some(esp)) => state.frame.forget_below(esp),
            _ => state.frame.forget(),
        }
        return;
    }
    let is_frame = |register| before.is_frame(register);
    // What the instruction writes. Without a word to follow a push writes
    // nothing that matters.
    let following = !state.frame.pushed.is_empty();
    let memory = following && instruction.is_stack_instruction()
        || (0..instruction.op_count()).any(|index| instruction.op_kind(index) == OpKind::Memory);
    let written = memory.then(|| factory.info(instruction).used_memory());
    for memory in written.unwrap_or_default() {
        if !matches!(
            memory.access(),
            OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        ) {
            continue;
        }
        let (base, index) = (memory.base(), memory.index());
        match offset_in_frame(before.esp, before.ebp, base, index, memory.displacement()) {
            Some(offset) => {
                let size = memory.memory_size().size() as i64;
                state.frame.overwrite(offset, size);
            }
            // `mov [ebp+ecx*4-20h], eax`: which word is not known.
            None if is_frame(base) || is_frame(index) => state.frame.forget(),
            None => {}
        }
    }
    if following {
        forget_addressed(&mut state.frame, before, instruction);
    }
    let (Some(esp_before), Some(esp)) = (before.esp, state.esp) else {
        state.frame.forget();
        return;
    };
    // A push fills a word and a pop into a register empties one.
    let register = (matches!(instruction.mnemonic(), Mnemonic::Push | Mnemonic::Pop)
        && instruction.op0_kind() == OpKind::Register
        && instruction.op0_register().size() == 4)
        .then(|| index_of(instruction.op0_register()))
        .flatten();
    if let Some(index) = register {
        if instruction.mnemonic() == Mnemonic::Push {
            let held = before.holds[index] & (1 << ECX | 1 << EDX);
            if held != 0 && before.written_bytes[index] == 0 && state.frame.pushed.len() < MAX_WORDS
            {
                state.frame.pushed.push((esp, held));
                state.frame.pushed.sort_unstable();
            }
        } else if index != ESP {
            let held = state.frame.held(esp_before, 4);
            if held != 0 {
                state.holds[index] = held;
                state.written_bytes[index] = 0;
            }
        }
    }
    state.frame.forget_below(esp);
}

/// Forget the words that an address `instruction` makes a value of may lead
/// to.
fn forget_addressed(frame: &mut FrameWords, before: Before, instruction: &Instruction) {
    let is_frame = |register| before.is_frame(register);
    let operand = |index| {
        if index < instruction.op_count() && instruction.op_kind(index) == OpKind::Register {
            instruction.op_register(index)
        } else {
            Register::None
        }
    };
    let to_frame_register = matches!(operand(0), Register::ESP | Register::EBP);
    let source = match instruction.mnemonic() {
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Pop => Register::None,
        Mnemonic::Mov | Mnemonic::Lea | Mnemonic::Add | Mnemonic::Sub | Mnemonic::And
            if to_frame_register =>
        {
            Register::None
        }
        _ => (0..instruction.op_count())
            .map(operand)
            .find(|register| is_frame(*register))
            .unwrap_or(Register::None),
    };
    if source != Register::None {
        let copied = matches!(instruction.mnemonic(), Mnemonic::Push | Mnemonic::Mov);
        match offset_in_frame(before.esp, before.ebp, source, Register::None, 0) {
            Some(offset) if copied => frame.forget_from(offset),
            _ => frame.forget(),
        }
    } else if instruction.mnemonic() == Mnemonic::Lea && !to_frame_register {
        let (base, index) = (instruction.memory_base(), instruction.memory_index());
        let displacement = u64::from(instruction.memory_displacement32());
        match offset_in_frame(before.esp, before.ebp, base, index, displacement) {
            Some(offset) => frame.forget_from(offset),
            None if is_frame(base) || is_frame(index) => frame.forget(),
            None => {}
        }
    }
}

/// What one call takes, and what it does to the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Takes {
    /// ECX and EDX, by their bits of `REGISTERS`.
    registers: u8,
    /// The words at the stack pointer that the callee is known to read.
    words: u32,
    pub(super) step: CallStep,
}

impl Takes {
    /// A call nothing is known of.
    pub(super) const UNKNOWN: Self = Self {
        registers: 0,
        words: 0,
        step: CallStep::Unknown,
    };

    /// `call $+5` pushes the next address.
    pub(super) const NEXT_ADDRESS: Self = Self {
        step: CallStep::Pops(-4),
        ..Self::UNKNOWN
    };

    /// A call through an import's slot.
    pub(super) fn import(rule: ReadRule, import: &ImportEvidence) -> Self {
        Self {
            registers: match rule {
                ReadRule::Before025 => 0,
                ReadRule::Outputs025 => import.registers,
            },
            words: import.reads,
            step: CallStep::Pops(import.pops.into()),
        }
    }

    /// A direct call, by the summary of its callee's code. No convention
    /// describes a callee that reads another register too, as one does that
    /// stores all of them for a crash report: the lifter models no call of
    /// it, and what it takes is not known here either
    /// ([`ReadRule::Outputs025`]).
    pub(super) fn callee(rule: ReadRule, callee: &CalleeStack) -> Self {
        let described = rule == ReadRule::Before025 || callee.other.is_none();
        let registers = u8::from(callee.ecx) << ECX | u8::from(callee.edx) << EDX;
        Self {
            registers: if described { registers } else { 0 },
            words: callee.reads.filter(|_| described).unwrap_or(0),
            step: match callee.pops {
                Ok(pops) if !callee.probe => CallStep::Pops(pops.into()),
                _ => CallStep::Unknown,
            },
        }
    }

    /// A call the lifter has modeled, by the convention it gave the call.
    pub(super) fn modeled(call: &I386Call, import: Option<&ImportEvidence>) -> Self {
        let step = match call.kind {
            I386Kind::StackProbe => CallStep::Unknown,
            _ => CallStep::Pops(call.callee_pops.into()),
        };
        if call.extra_regs != 0 {
            return Self {
                registers: 0,
                words: 0,
                step,
            };
        }
        Self {
            registers: match (import, call.kind) {
                (Some(import), _) => import.registers,
                (None, I386Kind::Fastcall) if call.edx_alone => 1 << EDX,
                (None, I386Kind::Fastcall) => 1 << ECX | 1 << EDX,
                (None, I386Kind::Thiscall) => 1 << ECX,
                (None, I386Kind::Cdecl | I386Kind::Stdcall | I386Kind::StackProbe) => 0,
            },
            words: call.words_read(import),
            step,
        }
    }

    /// The registers whose entry value the call takes in `state`, the state
    /// before it. What the function has written a part of is its own value
    /// ([`ReadRule::Outputs025`]).
    pub(super) fn entry_values(&self, rule: ReadRule, state: &State) -> u8 {
        let mut taken = 0;
        for index in [ECX, EDX] {
            if self.registers & (1 << index) != 0
                && (rule == ReadRule::Before025 || state.written_bytes[index] == 0)
            {
                taken |= state.holds[index];
            }
        }
        if let Some(esp) = state.esp {
            for &(offset, registers) in &state.frame.pushed {
                let word = (offset - esp).div_euclid(4);
                if (0..32).contains(&word) && self.words & (1 << word) != 0 {
                    taken |= registers;
                }
            }
        }
        taken
    }
}

impl I386Call {
    /// Whether the callee is known to read the stack word `index`: the
    /// import's name or prototype counts the word, or the callee's code is
    /// seen to read it.
    pub(crate) fn reads_word(&self, index: u32) -> bool {
        match self.basis {
            I386Basis::Decoration | I386Basis::ImportPrototype => {
                self.stack_words.is_some_and(|words| index < words.into())
            }
            _ => index < 32 && self.reads.unwrap_or(0) & (1 << index) != 0,
        }
    }

    /// The stack words the callee is known to read, bit by bit: by the name
    /// or prototype of the `import` it is, or by its code.
    pub(crate) fn words_read(&self, import: Option<&ImportEvidence>) -> u32 {
        match import {
            Some(import) => import.reads,
            None => self.reads.unwrap_or(0),
        }
    }
}
