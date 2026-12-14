//! Transpose only the notes belonging to ACE's ABC vocal voice.
use anyhow::{Result, ensure};
use std::collections::HashSet;

fn select<'a>(field: &'a str, voices: &mut HashSet<&'a str>) -> bool {
    let Some(id) = field.split_whitespace().next() else {
        return false;
    };
    if id.eq_ignore_ascii_case("vocal")
        || field.to_ascii_lowercase().split_whitespace().any(|s| {
            s.strip_prefix("name=")
                .or_else(|| s.strip_prefix("nm="))
                .is_some_and(|n| n.trim_matches('"') == "vocal")
        })
    {
        voices.insert(id);
    }
    voices.contains(id)
}

pub fn transpose(score: &str, shift: i8) -> Result<String> {
    ensure!((-2..=2).contains(&shift), "vocal_octave must be in -2..=2");
    let mut out = String::with_capacity(score.len());
    let mut voices = HashSet::new();
    let mut vocal = false;
    let mut changed = false;
    for line in score.split_inclusive('\n') {
        let field = line.trim_start();
        if let Some(v) = field.strip_prefix("V:") {
            vocal = select(v, &mut voices);
        }
        if field.as_bytes().get(1) == Some(&b':') && field.as_bytes()[0].is_ascii_alphabetic() {
            out.push_str(line);
            continue;
        }
        let mut chars = line.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            match c {
                '%' => {
                    out.push_str(&line[i..]);
                    break;
                }
                '"' | '!' | '+' => {
                    out.push(c);
                    for (_, ch) in chars.by_ref() {
                        out.push(ch);
                        if ch == c {
                            break;
                        }
                    }
                }
                '[' if line.as_bytes().get(i + 2) == Some(&b':') => {
                    let end = line[i..].find(']').map_or(line.len(), |j| i + j + 1);
                    let tag = &line[i..end];
                    if let Some(v) = tag.strip_prefix("[V:").and_then(|v| v.strip_suffix(']')) {
                        vocal = select(v, &mut voices);
                    }
                    out.push_str(tag);
                    while chars.next_if(|(idx, _)| *idx < end).is_some() {}
                }
                'a'..='g' | 'A'..='G' if vocal => {
                    let mut octave = i32::from(c.is_ascii_lowercase()) + i32::from(shift);
                    while let Some((_, mark)) = chars.next_if(|(_, m)| matches!(m, ',' | '\'')) {
                        octave += if mark == ',' { -1 } else { 1 };
                    }
                    if octave > 0 {
                        out.push(c.to_ascii_lowercase());
                        out.extend(std::iter::repeat_n('\'', (octave - 1) as usize));
                    } else {
                        out.push(c.to_ascii_uppercase());
                        out.extend(std::iter::repeat_n(',', (-octave) as usize));
                    }
                    changed = true;
                }
                _ => out.push(c),
            }
        }
    }
    ensure!(changed, "vocal_octave needs a V: Vocal part with notes");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_only_vocal_pitches() -> Result<()> {
        let score = "V: Vocal\nK:Dm\n\"Dm\"^D,2_ab'2 !fermata![CEg] z4| % ABC\nw: do re fa\nV: Ins\nAbc|[V:Vocal][K:F]c2[Bd] [V:Ins]A|";
        let lower = "V: Vocal\nK:Dm\n\"Dm\"^D,,2_Ab2 !fermata![C,E,G] z4| % ABC\nw: do re fa\nV: Ins\nAbc|[V:Vocal][K:F]C2[B,D] [V:Ins]A|";
        assert_eq!(transpose(score, -1)?, lower);
        assert_eq!(transpose(lower, 1)?, score);
        assert_eq!(
            transpose("V:1 name=\"Vocal Melody\"\nV:2\nABC|[V:1]C4|", 2)?,
            "V:1 name=\"Vocal Melody\"\nV:2\nABC|[V:1]c'4|"
        );
        assert!(transpose("V: Ins\nABC|", 1).is_err());
        Ok(())
    }
}
