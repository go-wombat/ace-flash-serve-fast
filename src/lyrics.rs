use anyhow::{Result, ensure};
use std::{collections::BTreeMap, io::Write};

pub type Dictionary = BTreeMap<String, String>;

fn word(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '\'' | '\u{2019}' | '\u{02bc}' | '\u{0300}'..='\u{036f}')
}

/// One pass over the original text. Keep section tags and prefer longer phrases.
pub fn prepare(text: &str, dictionary: &Dictionary) -> Result<String> {
    for (key, value) in dictionary {
        ensure!(
            !key.trim().is_empty()
                && !key.contains(['[', ']', '\r', '\n'])
                && !value.trim().is_empty()
                && !value.contains(['[', ']', '\r', '\n']),
            "expected a nonempty lyric phrase and pronunciation without tags or line breaks"
        );
    }
    let mut result = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c == '[' {
            let end = rest.find(']').map_or(rest.len(), |i| i + 1);
            result.push_str(&rest[..end]);
            rest = &rest[end..];
            continue;
        }
        let before = &text[..text.len() - rest.len()];
        if !before.chars().next_back().is_some_and(word)
            && let Some((key, value)) = dictionary
                .iter()
                .filter(|(k, _)| {
                    rest.strip_prefix(k.as_str())
                        .is_some_and(|tail| !tail.chars().next().is_some_and(word))
                })
                .max_by_key(|(k, _)| k.len())
        {
            result.push_str(value);
            rest = &rest[key.len()..];
        } else {
            result.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    Ok(result)
}

fn syllables_uk(line: &str) -> usize {
    const VOWELS: &str = "\u{430}\u{435}\u{454}\u{438}\u{456}\u{457}\u{43e}\u{443}\u{44e}\u{44f}";
    let mut tag = false;
    line.chars()
        .flat_map(char::to_lowercase)
        .filter(|&c| {
            match c {
                '[' => tag = true,
                ']' => tag = false,
                _ => return !tag && VOWELS.contains(c),
            }
            false
        })
        .count()
}

pub fn preview(text: &str, language: Option<&str>, mut out: impl Write) -> Result<()> {
    let uk = language
        .and_then(|s| s.split(',').next())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("uk"));
    if uk {
        writeln!(out, "Estimated syllables per line (uk)")?;
        for line in text.lines() {
            let count = syllables_uk(line);
            if count > 0 {
                write!(out, "{count:>3}  ")?;
            }
            writeln!(out, "{line}")?;
        }
    } else {
        writeln!(out, "{text}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_match_once_outside_tags() -> Result<()> {
        let dict = Dictionary::from([
            ("2".into(), "two".into()),
            ("2 AM".into(), "two in the morning".into()),
            ("two".into(), "too".into()),
            ("can".into(), "ca\u{301}n".into()),
        ]);
        let text = "[Verse 2]\n2 AM, 2, 22. can can't can\u{2019}t candy can\u{301}";
        assert_eq!(
            prepare(text, &dict)?,
            "[Verse 2]\ntwo in the morning, two, 22. ca\u{301}n can't can\u{2019}t candy can\u{301}"
        );
        assert_eq!(prepare(text, &Dictionary::new())?, text);
        Ok(())
    }

    #[test]
    fn uk_counts_vowels_without_tags_or_accents() {
        assert_eq!(
            syllables_uk("[\u{456}] \u{407}\u{301}\u{457} \u{44f}\u{454}"),
            4
        );
    }
}
