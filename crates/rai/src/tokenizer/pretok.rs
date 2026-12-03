//! Pre-tokenizer: splits text into pieces that BPE never merges across.
//! Rules (GPT-style, implemented without regex):
//! * an optional single leading space glued to a run of letters / marks,
//! * runs of up to 3 digits,
//! * an optional single leading space glued to a run of other symbols,
//! * runs of newlines, runs of other whitespace (the last space before a word
//!   is left for the word).

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Newline,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c == '\n' || c == '\r' {
        Class::Newline
    } else if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if is_mark(c) {
        Class::Letter
    } else {
        Class::Other
    }
}

/// Combining marks stay attached to letters (e.g. decomposed accents).
fn is_mark(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let n = chars.len();
    let end_of = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut i = 0;
    while i < n {
        let start = i;
        let c = chars[i].1;
        let cl = class(c);
        match cl {
            Class::Space => {
                let mut j = i;
                while j < n && class(chars[j].1) == Class::Space {
                    j += 1;
                }
                // Leave a single ' ' for the following word/symbol run.
                if j < n && chars[j - 1].1 == ' ' && matches!(class(chars[j].1), Class::Letter | Class::Other) {
                    if j - 1 > start {
                        out.push(&text[chars[start].0..chars[j - 1].0]);
                    }
                    i = j - 1;
                    let k = scan_run(&chars, j, class(chars[j].1));
                    out.push(&text[chars[i].0..end_of(k)]);
                    i = k;
                } else {
                    out.push(&text[chars[start].0..end_of(j)]);
                    i = j;
                }
            }
            Class::Newline => {
                let mut j = i;
                while j < n && class(chars[j].1) == Class::Newline {
                    j += 1;
                }
                out.push(&text[chars[start].0..end_of(j)]);
                i = j;
            }
            Class::Digit => {
                let mut j = i;
                while j < n && j - i < 3 && class(chars[j].1) == Class::Digit {
                    j += 1;
                }
                out.push(&text[chars[start].0..end_of(j)]);
                i = j;
            }
            Class::Letter | Class::Other => {
                let j = scan_run(&chars, i, cl);
                out.push(&text[chars[start].0..end_of(j)]);
                i = j;
            }
        }
    }
    out
}

fn scan_run(chars: &[(usize, char)], mut j: usize, cl: Class) -> usize {
    let n = chars.len();
    while j < n && class(chars[j].1) == cl {
        // Keep apostrophes inside words: "don't", "l'eau".
        j += 1;
        if cl == Class::Letter
            && j + 1 < n
            && (chars[j].1 == '\'' || chars[j].1 == '’')
            && class(chars[j + 1].1) == Class::Letter
        {
            j += 1;
        }
    }
    j
}

#[cfg(test)]
mod tests {
    use super::pretokenize;

    #[test]
    fn splits() {
        assert_eq!(pretokenize("Hello world!!  ok"), vec!["Hello", " world", "!!", " ", " ok"]);
        assert_eq!(pretokenize("a 12345\n\nb"), vec!["a", " ", "123", "45", "\n\n", "b"]);
        assert_eq!(pretokenize("l'eau don't"), vec!["l'eau", " don't"]);
        assert_eq!(pretokenize("").len(), 0);
        let s = "mixé 🙂 text";
        assert_eq!(pretokenize(s).concat(), s);
    }
}
