//! Types and debug info (batch 10, track 2).
//!
//! Types are saved annotations of their own kinds (`type.struct`,
//! `type.union`, `type.enum`, `type.typedef`, `type.function_signature`,
//! `type.variable`, `type.global`, `type.debug_file`, `type.config`), so they
//! share the annotation set's durability, history, export and import. They
//! are stated by a user or an agent (C declarations, applied signatures) or
//! read from a debug file the caller named (DWARF, PDB); zword infers none
//! of them. See `benchmarks/results/types-batch10/NOTES.md`.
//!
//! - [`model`]: the neutral type model shared by every producer.
//! - [`c`], [`layout`], [`builtin`]: the C declaration language, ABI layout
//!   and the built-in library.
//! - [`dwarf`], [`pdb`]: the debug-info readers.
//! - [`store`]: the JSON form of the model in annotation entries.
//! - [`debug`]: loading a debug file for a binary (identity check, import).
//! - [`embedded`]: loading the DWARF an ELF carries in its own sections
//!   before a decompile (on by default; `--no-debug-info` skips it).
//! - [`symbols`]: finding and matching a PE's PDB on local disk before a
//!   decompile (symbol path, input directory; nothing is downloaded).
//! - [`present`]: read-time application to `decompile`.
//! - [`tools`], [`cli`]: the tools shared by the CLI and the MCP server.

mod bitfield;
pub mod builtin;
pub mod c;
pub(crate) mod call_arguments;
#[cfg(feature = "cli")]
pub mod cli;
pub mod debug;
pub mod dwarf;
pub mod embedded;
pub mod layout;
mod low_bits;
pub mod model;
pub mod pdb;
pub mod present;
mod results;
pub mod store;
mod stored;
pub mod symbols;
pub mod tools;
mod values;
mod void_returns;
