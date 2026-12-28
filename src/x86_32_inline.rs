//! The exact effect of a call to a straight-line frame helper (32-bit x86,
//! IR schema 49).
//!
//! MSVC's frame helpers (`__SEH_prolog4`, `__SEH_epilog4`, `__EH_prolog3`
//! and their kind) build or tear down their caller's frame: they move the
//! stack pointer by an amount the caller passes on the stack, set EBP,
//! save or restore registers, and return through a return address they
//! moved. No calling convention describes them, so a call to one cannot be
//! modeled as a call. Their code is one block without branches or calls,
//! though, so the call's effect can be computed exactly: the call's push of
//! the return address, then each instruction of the helper as lifted, then
//! its `ret`, composed into one list of writes whose every value reads the
//! state before the call, as every effect of one IR instruction does.
//!
//! The composition follows the stack pointer symbolically from its value
//! before the call. Addresses must be that value plus a constant, or a
//! constant (with or without a segment); anything else stops it. A load
//! from a stack slot reads the last store to the same bytes, or the memory
//! before the call; the stack and constant addresses are taken not to
//! overlap. The caller's frame pointer is known as an offset from its stack
//! pointer at the call (from the caller's own stack walk), and the slots its
//! own pushes filled right before the call hold the constants it pushed.
//! The return must go to the address after the call: the value the `ret`
//! loads has to be the one the call pushed.

use std::collections::HashMap;

use crate::analysis::InstructionRecord;
use crate::ir::{
    BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, LiftStatus, Location, RegisterSlice,
    Value,
};

/// Instructions one helper may have.
pub(crate) const MAX_HELPER_INSTRUCTIONS: usize = 64;
/// Bytes of one helper's code.
pub(crate) const MAX_HELPER_BYTES: usize = 192;

/// A 32-bit value of the composition.
#[derive(Debug, Clone, PartialEq)]
enum Sym {
    /// The stack pointer before the call plus this.
    Stack(i64),
    /// Any other value, over the state before the call.
    Value(Value),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Address {
    /// The stack pointer before the call plus this.
    Stack(i64),
    /// A constant address, under a segment override or none.
    Fixed(Option<String>, u64),
}

/// What the caller knows at the call: EBP as an offset from ESP, and the
/// constants its pushes right before the call left at offsets from ESP.
#[derive(Debug, Clone, Default)]
pub(crate) struct CallSite {
    pub ebp: Option<i64>,
    pub pushed: Vec<(i64, u32)>,
}

/// The composed effect of a call at `call_address` (of `call_size` bytes)
/// to the helper whose code is `code` at `entry`: its writes, and how the
/// call moves the stack pointer and where it leaves EBP (both as offsets
/// from the stack pointer before the call, EBP `None` when it is not a
/// stack address afterwards). `Err` says why it cannot be composed.
pub(crate) fn compose(
    entry: u64,
    code: &[u8],
    call_address: u64,
    call_size: u32,
    site: &CallSite,
    schema_version: u32,
) -> Result<(Vec<Effect>, i64, Option<i64>), String> {
    let instructions = decode(entry, code, schema_version)?;
    let return_address = call_address.wrapping_add(u64::from(call_size));
    let mut state = Composer {
        registers: HashMap::new(),
        stores: Vec::new(),
        flags: None,
        site,
    };
    state.registers.insert("esp", Sym::Stack(-4));
    state.stores.push((
        Address::Stack(-4),
        32,
        Value::Constant {
            value: return_address & 0xffff_ffff,
            bits: 32,
        },
    ));
    let last = instructions.len() - 1;
    for (index, instruction) in instructions.iter().enumerate() {
        if index == last {
            let [Effect::Return { stack_pop_bytes }] = instruction.effects.as_slice() else {
                return Err("the helper does not end in a return".to_owned());
            };
            let Sym::Stack(esp) = state.register("esp") else {
                return Err("the stack pointer at the helper's return is not known".to_owned());
            };
            let target = state.load(&Address::Stack(esp), 32)?;
            if target
                != Sym::Value(Value::Constant {
                    value: return_address & 0xffff_ffff,
                    bits: 32,
                })
            {
                return Err("the helper does not return to its caller".to_owned());
            }
            state
                .registers
                .insert("esp", Sym::Stack(esp + 4 + i64::from(*stack_pop_bytes)));
            break;
        }
        state.instruction(&instruction.effects)?;
    }
    state.finish()
}

fn decode(
    entry: u64,
    code: &[u8],
    schema_version: u32,
) -> Result<Vec<crate::ir::InstructionIr>, String> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    if code.len() > MAX_HELPER_BYTES {
        return Err("the helper is too long".to_owned());
    }
    let mut decoder = Decoder::with_ip(32, code, entry, DecoderOptions::NONE);
    let mut lifted = Vec::new();
    while decoder.can_decode() {
        let position = decoder.position();
        let instruction = decoder.decode();
        if instruction.is_invalid() || lifted.len() >= MAX_HELPER_INSTRUCTIONS {
            return Err("the helper does not decode".to_owned());
        }
        let bytes = &code[position..position + instruction.len()];
        let record = InstructionRecord {
            address: instruction.ip(),
            size: instruction.len() as u32,
            bytes: crate::analysis::RecordBytes::new(bytes),
            text: String::new(),
            flow: crate::analysis::Flow::default(),
            successors: crate::analysis::Successors::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        let ir = crate::ir::lift_i386_record(&record, schema_version);
        let returns = instruction.flow_control() == FlowControl::Return;
        if instruction.flow_control() != FlowControl::Next && !returns {
            return Err("the helper branches or calls".to_owned());
        }
        if ir.status != LiftStatus::Exact {
            return Err(format!(
                "the helper's instruction at 0x{:x} is not modeled",
                instruction.ip()
            ));
        }
        lifted.push(ir);
        if returns {
            break;
        }
    }
    if lifted.is_empty() || decoder.can_decode() && lifted.len() < MAX_HELPER_INSTRUCTIONS {
        // Bytes after the return belong to something else; the summary
        // records the helper up to its return only.
    }
    if !lifted
        .last()
        .is_some_and(|last| matches!(last.effects.as_slice(), [Effect::Return { .. }]))
    {
        return Err("the helper does not end in a return".to_owned());
    }
    Ok(lifted)
}

struct Composer<'a> {
    registers: HashMap<&'static str, Sym>,
    stores: Vec<(Address, u16, Value)>,
    flags: Option<Effect>,
    site: &'a CallSite,
}

const ROOTS: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];

fn root_name(root: &str) -> Option<&'static str> {
    ROOTS.iter().copied().find(|known| *known == root)
}

fn register_value(root: &str) -> Value {
    Value::Read {
        location: Box::new(Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: 32,
            },
        }),
    }
}

fn stack_address(offset: i64) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: Some(RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        }),
        index: None,
        index_signed: false,
        scale: 1,
        displacement: offset,
        address_bits: 32,
        absolute: None,
    })
}

fn fixed_address(segment: &Option<String>, address: u64) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: segment.clone(),
        linear_bits: segment.as_ref().map(|_| 32),
        base: None,
        index: None,
        index_signed: false,
        scale: 1,
        displacement: 0,
        address_bits: 32,
        absolute: Some(address),
    })
}

impl Composer<'_> {
    fn register(&self, root: &'static str) -> Sym {
        if let Some(value) = self.registers.get(root) {
            return value.clone();
        }
        match (root, self.site.ebp) {
            ("esp", _) => Sym::Stack(0),
            ("ebp", Some(offset)) => Sym::Stack(offset),
            _ => Sym::Value(register_value(root)),
        }
    }

    fn value_of(sym: &Sym) -> Value {
        match sym {
            Sym::Stack(0) => register_value("esp"),
            Sym::Stack(offset) => Value::Binary {
                op: if *offset < 0 {
                    BinaryOp::Subtract
                } else {
                    BinaryOp::Add
                },
                left: Box::new(register_value("esp")),
                right: Box::new(Value::Constant {
                    value: offset.unsigned_abs() & 0xffff_ffff,
                    bits: 32,
                }),
                bits: 32,
            },
            Sym::Value(value) => value.clone(),
        }
    }

    fn address(&self, address: &EffectiveAddress) -> Result<Address, String> {
        if address.address_bits != 32 || address.index.is_some() {
            return Err("an indexed or 16-bit address in the helper".to_owned());
        }
        match (&address.base, address.absolute) {
            (None, Some(absolute)) if address.displacement == 0 => {
                Ok(Address::Fixed(address.segment.clone(), absolute))
            }
            (Some(base), None) if address.segment.is_none() && base.bits == 32 => {
                let root = root_name(&base.root)
                    .ok_or_else(|| "an address on an unknown register".to_owned())?;
                match self.register(root) {
                    Sym::Stack(offset) => Ok(Address::Stack(offset + address.displacement)),
                    Sym::Value(Value::Constant { value, .. }) => Ok(Address::Fixed(
                        None,
                        value.wrapping_add(address.displacement as u64) & 0xffff_ffff,
                    )),
                    Sym::Value(_) => {
                        Err("an address the helper computes is not on the stack".to_owned())
                    }
                }
            }
            _ => Err("an address form the helper composition does not follow".to_owned()),
        }
    }

    fn load(&self, address: &Address, bits: u16) -> Result<Sym, String> {
        let bytes = i64::from(bits / 8);
        for (stored, width, value) in self.stores.iter().rev() {
            match (address, stored) {
                (Address::Stack(at), Address::Stack(start)) => {
                    let end = start + i64::from(width / 8);
                    if at == start && bits == *width {
                        return Ok(match value {
                            Value::Constant { .. } | Value::Read { .. } | Value::Binary { .. } => {
                                Self::sym_of(value)
                            }
                            other => Sym::Value(other.clone()),
                        });
                    }
                    if *at < end && *start < at + bytes {
                        return Err("the helper reads part of a value it stored".to_owned());
                    }
                }
                (Address::Fixed(segment, at), Address::Fixed(other, start)) if segment == other => {
                    let end = start + u64::from(width / 8);
                    if at == start && bits == *width {
                        return Ok(Self::sym_of(value));
                    }
                    if *at < end && *start < at + bytes as u64 {
                        return Err("the helper reads part of a value it stored".to_owned());
                    }
                }
                // A segment-relative and a plain constant address, or a
                // stack and a constant address, are taken to differ.
                _ => {}
            }
        }
        if let Address::Stack(at) = address
            && bits == 32
            && let Some(&(_, value)) = self.site.pushed.iter().find(|(offset, _)| offset == at)
        {
            return Ok(Sym::Value(Value::Constant {
                value: u64::from(value),
                bits: 32,
            }));
        }
        let location = match address {
            Address::Stack(at) => stack_address(*at),
            Address::Fixed(segment, at) => fixed_address(segment, *at),
        };
        Ok(Sym::Value(Value::Read {
            location: Box::new(Location::Memory {
                address: location,
                bits,
            }),
        }))
    }

    /// A stored value as a symbol: the stack pointer plus a constant when
    /// it is one.
    fn sym_of(value: &Value) -> Sym {
        if let Value::Binary {
            op,
            left,
            right,
            bits: 32,
        } = value
            && **left == register_value("esp")
            && let Value::Constant {
                value: constant, ..
            } = right.as_ref()
        {
            let constant = *constant as i64;
            match op {
                BinaryOp::Add => return Sym::Stack(constant),
                BinaryOp::Subtract => return Sym::Stack(-constant),
                _ => {}
            }
        }
        if *value == register_value("esp") {
            return Sym::Stack(0);
        }
        Sym::Value(value.clone())
    }

    fn eval(&self, value: &Value) -> Result<Sym, String> {
        match value {
            Value::Constant { bits: 32, .. } => Ok(Sym::Value(value.clone())),
            Value::Constant { value, bits } if *bits < 32 => Ok(Sym::Value(Value::Constant {
                value: *value,
                bits: *bits,
            })),
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } if slice.bits == 32 && slice.low_bit == 0 => {
                    let root = root_name(&slice.root).ok_or_else(|| {
                        "a register the helper composition does not follow".to_owned()
                    })?;
                    Ok(self.register(root))
                }
                Location::Memory { address, bits } if matches!(bits, 8 | 16 | 32) => {
                    let address = self.address(address)?;
                    self.load(&address, *bits)
                }
                _ => Err("a partial register read in the helper".to_owned()),
            },
            Value::Address { address, bits: 32 } => match self.address(address)? {
                Address::Stack(offset) => Ok(Sym::Stack(offset)),
                Address::Fixed(None, at) => Ok(Sym::Value(Value::Constant {
                    value: at,
                    bits: 32,
                })),
                Address::Fixed(Some(_), _) => {
                    Err("a segment-relative address taken as a value".to_owned())
                }
            },
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            } => {
                let left = self.eval(left)?;
                let right = self.eval(right)?;
                let constant = |sym: &Sym| match sym {
                    Sym::Value(Value::Constant { value, bits: 32 }) => {
                        Some(*value as u32 as i32 as i64)
                    }
                    _ => None,
                };
                match (op, &left, constant(&right)) {
                    (BinaryOp::Add, Sym::Stack(offset), Some(value)) => {
                        return Ok(Sym::Stack(offset + value));
                    }
                    (BinaryOp::Subtract, Sym::Stack(offset), Some(value)) => {
                        return Ok(Sym::Stack(offset - value));
                    }
                    _ => {}
                }
                Ok(Sym::Value(Value::Binary {
                    op: *op,
                    left: Box::new(Self::value_of(&left)),
                    right: Box::new(Self::value_of(&right)),
                    bits: 32,
                }))
            }
            _ => Err("a value form the helper composition does not follow".to_owned()),
        }
    }

    /// One instruction: every read sees the state before it.
    fn instruction(&mut self, effects: &[Effect]) -> Result<(), String> {
        let mut registers: Vec<(&'static str, Sym)> = Vec::new();
        let mut stores: Vec<(Address, u16, Value)> = Vec::new();
        let mut flags = None;
        for effect in effects {
            match effect {
                Effect::Nop => {}
                Effect::Write {
                    destination,
                    value,
                    zero_extend_upper: false,
                } => {
                    let sym = self.eval(value)?;
                    match destination {
                        Location::Register { slice } if slice.bits == 32 && slice.low_bit == 0 => {
                            let root = root_name(&slice.root).ok_or_else(|| {
                                "a register the helper composition does not follow".to_owned()
                            })?;
                            registers.push((root, sym));
                        }
                        Location::Memory { address, bits } if matches!(bits, 8 | 16 | 32) => {
                            let address = self.address(address)?;
                            stores.push((address, *bits, Self::value_of(&sym)));
                        }
                        _ => return Err("a partial register write in the helper".to_owned()),
                    }
                }
                Effect::Flags {
                    op,
                    rule,
                    left,
                    right,
                    bits: 32,
                } => {
                    flags = Some(Effect::Flags {
                        op: *op,
                        rule: *rule,
                        left: Self::value_of(&self.eval(left)?),
                        right: Self::value_of(&self.eval(right)?),
                        bits: 32,
                    });
                }
                _ => return Err("an effect the helper composition does not follow".to_owned()),
            }
        }
        for (root, sym) in registers {
            self.registers.insert(root, sym);
        }
        self.stores.extend(stores);
        if flags.is_some() {
            self.flags = flags;
        }
        Ok(())
    }

    fn finish(self) -> Result<(Vec<Effect>, i64, Option<i64>), String> {
        // The last value stored to each address; stores that overlap
        // without being the same bytes stop the composition.
        let mut last: Vec<(Address, u16, Value)> = Vec::new();
        for (address, bits, value) in self.stores {
            if let Some(slot) = last
                .iter_mut()
                .find(|(known, width, _)| *known == address && *width == bits)
            {
                slot.2 = value;
                continue;
            }
            let overlaps = last
                .iter()
                .any(|(known, width, _)| match (known, &address) {
                    (Address::Stack(a), Address::Stack(b)) => {
                        *a < b + i64::from(bits / 8) && *b < a + i64::from(width / 8)
                    }
                    (Address::Fixed(s, a), Address::Fixed(t, b)) => {
                        s == t && *a < b + u64::from(bits / 8) && *b < a + u64::from(width / 8)
                    }
                    _ => false,
                });
            if overlaps {
                return Err("the helper stores overlapping values".to_owned());
            }
            last.push((address, bits, value));
        }
        let mut effects = Vec::new();
        let mut batch: Vec<(EffectiveAddress, u16, Value)> = Vec::with_capacity(last.len());
        for (address, bits, value) in last {
            let address = match &address {
                Address::Stack(at) => stack_address(*at),
                Address::Fixed(segment, at) => fixed_address(segment, *at),
            };
            batch.push((address, bits, value));
        }
        if batch.len() == 1 {
            let (address, bits, value) = batch.pop().unwrap();
            effects.push(Effect::Write {
                destination: Location::Memory { address, bits },
                value,
                zero_extend_upper: false,
            });
        } else if !batch.is_empty() {
            effects.push(Effect::StoreBatch { stores: batch });
        }
        let esp = match self.registers.get("esp") {
            Some(Sym::Stack(offset)) => *offset,
            _ => return Err("the stack pointer after the helper is not known".to_owned()),
        };
        let mut ebp = self.site.ebp;
        for root in ROOTS {
            let Some(sym) = self.registers.get(root) else {
                continue;
            };
            if root == "ebp" {
                ebp = match sym {
                    Sym::Stack(offset) => Some(*offset),
                    Sym::Value(_) => None,
                };
            }
            // A register the helper restored to its value before the call
            // is written all the same: the write says so.
            effects.push(Effect::Write {
                destination: Location::Register {
                    slice: RegisterSlice {
                        root: root.into(),
                        low_bit: 0,
                        bits: 32,
                    },
                },
                value: Self::value_of(sym),
                zero_extend_upper: false,
            });
        }
        if let Some(flags) = self.flags {
            effects.push(flags);
        }
        Ok((effects, esp, ebp))
    }
}
