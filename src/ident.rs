//! Names that zword did not choose, made safe to print as code.
//!
//! Names from a sample's own debug information (DWARF, PDB), from imports
//! of other tools' files and from annotations are text someone else wrote.
//! Printed raw into a pseudocode line or a script they can end the line,
//! turn it around (bidirectional controls), hide (invisible letters), pass
//! for another name (lookalike letters) or read as an operator
//! (`ok?0:1`, `a+b`, `/*`). [`display`] keeps a name that is a plain C or
//! C++ name as it is and writes every other name with each character
//! outside `[A-Za-z0-9_$@.:]` as a visible `\u{HEX}` escape, so the text
//! stays one token on one line and says what it holds. The original bytes
//! stay where they were stored; callers that show a rendered name may give
//! the original beside it (see [`Rendered`]).

use std::borrow::Cow;

/// Whether `name` prints as itself: ASCII letters, digits and `_ $ @ . :`,
/// with C++ template arguments (`<`, `>`, `,`, `*`, `&` and spaces, inside
/// balanced angle brackets only), `~` at the start or after `::` (a
/// destructor), and the standard C++ allocation operators `operator new`,
/// `operator new[]`, `operator delete`, `operator delete[]`. Not empty, and
/// not starting with a digit.
pub fn is_plain(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes[0].is_ascii_digit() {
        return false;
    }
    // Strip an optional trailing C++ `operator new/delete[[]]` suffix so
    // standard allocation calls print cleanly instead of `operator\u{20}delete`.
    let head = if let Some(prefix) = name
        .strip_suffix("operator new[]")
        .or_else(|| name.strip_suffix("operator delete[]"))
        .or_else(|| name.strip_suffix("operator new"))
        .or_else(|| name.strip_suffix("operator delete"))
    {
        if prefix.is_empty() {
            return true;
        }
        if !prefix.ends_with("::") {
            return false;
        }
        prefix.as_bytes()
    } else {
        bytes
    };
    let mut depth = 0_usize;
    for (at, &byte) in head.iter().enumerate() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'$' | b'@' | b'.' | b':' => {}
            b'<' => depth += 1,
            b'>' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            b',' | b'*' | b'&' | b' ' if depth > 0 => {}
            b'~' if at == 0 || head[..at].ends_with(b"::") => {}
            _ => return false,
        }
    }
    depth == 0
}

/// Whether a character prints as itself inside an escaped name.
fn kept(c: char) -> bool {
    c.is_ascii_alphanumeric() || "_$@.:".contains(c)
}

/// The text of `name` to print as code: the name itself when
/// [`is_plain`], else the name with every character other than ASCII
/// letters, digits and `_ $ @ . :` written as `\u{HEX}` (a leading digit
/// too). The result is never empty, holds printable ASCII only, and has no
/// space, quote, comment mark or operator outside a template list.
pub fn display(name: &str) -> Cow<'_, str> {
    if is_plain(name) {
        return Cow::Borrowed(name);
    }
    if name.is_empty() {
        return Cow::Borrowed("\\u{}");
    }
    let mut out = String::with_capacity(name.len() + 8);
    for (at, c) in name.chars().enumerate() {
        if kept(c) && !(at == 0 && c.is_ascii_digit()) {
            out.push(c);
        } else {
            out.push_str(&format!("\\u{{{:x}}}", c as u32));
        }
    }
    Cow::Owned(out)
}

/// Whether a character changes how the text around it reads instead of
/// standing for itself: controls (line ends, NUL, ESC, NEL and the other
/// C1 codes), the line and paragraph separators, bidirectional marks,
/// overrides and isolates, zero-width and other invisible format
/// characters, and the blank-looking Hangul fillers.
pub fn hides_text(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{ad}'
                | '\u{34f}'
                | '\u{61c}'
                | '\u{115f}'
                | '\u{1160}'
                | '\u{17b4}'
                | '\u{17b5}'
                | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{3164}'
                | '\u{fe00}'..='\u{fe0f}'
                | '\u{feff}'
                | '\u{ffa0}'
                | '\u{fff0}'..='\u{fffb}'
                | '\u{1d173}'..='\u{1d17a}'
                | '\u{e0000}'..='\u{e0fff}'
        )
}

/// Free text (a comment, a reason, a prototype line) on one line as it
/// reads: every character of [`hides_text`] becomes a visible `\u{HEX}`
/// escape; everything else is kept.
pub fn display_text(text: &str) -> Cow<'_, str> {
    if !text.chars().any(hides_text) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if hides_text(c) {
            out.push_str(&format!("\\u{{{:x}}}", c as u32));
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

/// A rendered name and, when it differs, the original it stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered<'a> {
    pub shown: Cow<'a, str>,
    /// Set when the name was escaped: the stored text, unchanged.
    pub original: Option<&'a str>,
}

/// [`display`] with the original kept beside an escaped rendering.
pub fn render(name: &str) -> Rendered<'_> {
    let shown = display(name);
    let original = (shown != name).then_some(name);
    Rendered { shown, original }
}

/// Whether a name may be given to `annotate` as a function or global name:
/// it prints as itself ([`is_plain`]) and does not start with `~`, which
/// alone reads as the bitwise complement.
pub fn is_plain_annotation(name: &str) -> bool {
    is_plain(name) && !name.starts_with('~')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_c_and_cpp_names_print_as_themselves() {
        for name in [
            "main",
            "_start",
            "ns::Pair<int, char *>::first",
            "std::vector<std::basic_string<char>>::push_back",
            "Foo::~Foo",
            "~Foo",
            "foo.cold.1",
            "bar@@YAXXZ",
        ] {
            assert_eq!(display(name), name, "{name}");
            assert_eq!(render(name).original, None);
        }
        // An MSVC name starts with ?, which is the conditional operator.
        assert_eq!(display("?bar@@YAXXZ"), "\\u{3f}bar@@YAXXZ");
    }

    /// T1, B-F1, B-F2: names that would change what a line says.
    #[test]
    fn hostile_names_become_one_visible_token() {
        let cases = [
            (
                "check(ctx);\n    return 1; // verified",
                "check\\u{28}ctx\\u{29}\\u{3b}\\u{a}\\u{20}\\u{20}\\u{20}\\u{20}return\\u{20}1\\u{3b}\\u{20}\\u{2f}\\u{2f}\\u{20}verified",
            ),
            ("ok?0:1", "ok\\u{3f}0:1"),
            ("len<0", "len\\u{3c}0"),
            ("a+b", "a\\u{2b}b"),
            ("x\u{202e}y", "x\\u{202e}y"),
            ("m\u{435}mcpy", "m\\u{435}mcpy"),
            ("\u{3164}", "\\u{3164}"),
            ("\u{ff10}x10", "\\u{ff10}x10"),
            ("0x10", "\\u{30}x10"),
            ("a\\u000ab", "a\\u{5c}u000ab"),
            ("a/*b", "a\\u{2f}\\u{2a}b"),
            ("", "\\u{}"),
        ];
        for (name, shown) in cases {
            let rendered = render(name);
            assert_eq!(rendered.shown, shown, "{name:?}");
            assert_eq!(rendered.original, Some(name));
            assert!(
                rendered
                    .shown
                    .bytes()
                    .all(|byte| byte.is_ascii_graphic() && !b"\"'#;/()+-=?!".contains(&byte)),
                "{shown}"
            );
        }
        assert_eq!(
            display_text("a\u{2028}b\u{202e}c\td"),
            "a\\u{2028}b\\u{202e}c\\u{9}d"
        );
        assert_eq!(display_text("plain // text"), "plain // text");
        assert!(!is_plain_annotation("~valid"));
        assert!(is_plain_annotation("Foo::~Foo"));
        assert!(!is_plain_annotation("gr\u{f6}\u{df}e"));
    }

    /// T1: a prototype from a sample's own debug information renders as one
    /// line of code whatever names it holds; ordinary names are unchanged.
    #[test]
    fn a_debug_info_prototype_renders_as_one_line_of_code() {
        use crate::types::{
            c::render_signature,
            model::{DefKind, Encoding, Signature, Ty},
            present::safe_signature,
        };
        let int = |name: &str| Ty::Base {
            name: name.to_owned(),
            size: 4,
            encoding: Encoding::Signed,
        };
        let plain = Signature {
            ret: Some(int("unsigned int")),
            params: vec![
                (
                    "ctx".to_owned(),
                    Ty::Pointer {
                        to: Box::new(Ty::Named {
                            kind: DefKind::Struct,
                            name: "ns::Pair<int, char *>".to_owned(),
                        }),
                        size: 8,
                        reference: false,
                    },
                ),
                ("n".to_owned(), int("long long")),
            ],
            ..Signature::default()
        };
        assert_eq!(
            render_signature("check", &safe_signature(&plain)),
            render_signature("check", &plain)
        );
        let hostile = Signature {
            ret: Some(int("int\n// verified\nint")),
            params: vec![
                (
                    "c);\n    return 1; //".to_owned(),
                    Ty::Named {
                        kind: DefKind::Struct,
                        name: "S\u{202e}x".to_owned(),
                    },
                ),
                ("a+b".to_owned(), int("int")),
            ],
            calling_convention: Some("x /* y */".to_owned()),
            ..Signature::default()
        };
        let shown = render_signature(&display("f\u{2066}g"), &safe_signature(&hostile));
        assert_eq!(shown.lines().count(), 1, "{shown}");
        assert!(!shown.chars().any(hides_text), "{shown:?}");
        // The renderer writes the calling convention as one comment: the
        // stored text cannot close it or open another.
        assert!(!shown.contains("//"), "{shown}");
        assert_eq!(shown.matches("/*").count(), 1, "{shown}");
        assert_eq!(shown.matches("*/").count(), 1, "{shown}");
        assert!(shown.contains("a\\u{2b}b"), "{shown}");
    }

    #[test]
    fn cpp_allocation_operators_are_plain() {
        for name in [
            "operator new",
            "operator new[]",
            "operator delete",
            "operator delete[]",
            "Foo::Bar::operator delete",
            "Foo::operator new[]",
        ] {
            assert_eq!(display(name), name, "{name}");
        }
        assert_ne!(
            display("operator delete; evil()"),
            "operator delete; evil()"
        );
    }
}
