//! Near-duplicate strings by Levenshtein ratio, for `Graph.find_duplicate_nodes()`.
//!
//! The ratio of two strings is `1 - d / n`, with `d` their edit distance (insertions, deletions and
//! substitutions of Unicode code points) and `n` the length of the longer. Every pair of strings
//! in the same block is compared, but only within the band of lengths that can reach the
//! threshold, and each edit distance stops as soon as it exceeds what the threshold allows.

use pyo3::prelude::*;
use rayon::prelude::*;

/// The most edits two strings, the longer of length `n`, can differ by and still have a ratio of
/// at least `threshold`. The small slack keeps `1 - 2/10` from falling below `0.8` in floating
/// point.
fn max_edits(n: usize, threshold: f64) -> usize {
    ((1.0 - threshold) * n as f64 + 1e-9).floor() as usize
}

/// The edit distance between `a` and `b`, or `None` if it's more than `max`.
///
/// A common prefix and suffix are stripped first, then the dynamic program fills only the band of
/// cells within `max` of the diagonal and stops at the first row whose every cell exceeds `max`.
pub fn bounded_levenshtein(a: &[char], b: &[char], max: usize) -> Option<usize> {
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if b.len() - a.len() > max {
        return None;
    }
    let prefix = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[prefix..], &b[prefix..]);
    let suffix = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (a, b) = (&a[..a.len() - suffix], &b[..b.len() - suffix]);
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return (m <= max).then_some(m);
    }
    // Cells outside the band hold `big`, which is more than `max`, so they never win a minimum.
    let big = max + 1;
    let mut prev: Vec<usize> = (0..=m).map(|j| j.min(big)).collect();
    let mut cur = vec![big; m + 1];
    for i in 1..=n {
        let lo = i.saturating_sub(max).max(1);
        let hi = (i + max).min(m);
        cur[lo - 1] = if lo == 1 { i.min(big) } else { big };
        let mut row_min = cur[lo - 1];
        for j in lo..=hi {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let value = (prev[j - 1] + cost)
                .min(prev[j] + 1)
                .min(cur[j - 1] + 1)
                .min(big);
            cur[j] = value;
            row_min = row_min.min(value);
        }
        if hi < m {
            cur[hi + 1] = big;
        }
        if row_min > max {
            return None;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[m] <= max).then_some(prev[m])
}

/// The pairs of strings in the same block whose Levenshtein ratio is at least `threshold`.
///
/// `blocks[i]` is the block of `strings[i]`: strings in different blocks are never compared.
/// Returns `(i, j, ratio)` with `i < j`, sorted by `(i, j)`. Empty strings are never paired.
pub fn similar_pairs(
    strings: &[String],
    blocks: &[u64],
    threshold: f64,
) -> Vec<(usize, usize, f64)> {
    let chars: Vec<Vec<char>> = strings.iter().map(|s| s.chars().collect()).collect();
    let mut order: Vec<usize> = (0..chars.len()).filter(|&i| !chars[i].is_empty()).collect();
    order.sort_by_key(|&i| (blocks[i], chars[i].len(), i));
    let mut pairs: Vec<(usize, usize, f64)> = (0..order.len())
        .into_par_iter()
        .flat_map_iter(|p| {
            let i = order[p];
            let a = &chars[i];
            let mut found = Vec::new();
            for &j in &order[p + 1..] {
                if blocks[j] != blocks[i] {
                    break;
                }
                let b = &chars[j];
                // Lengths only grow from here, and the gap grows faster than the edits allowed.
                let max = max_edits(b.len(), threshold);
                if b.len() - a.len() > max {
                    break;
                }
                if let Some(d) = bounded_levenshtein(a, b, max) {
                    found.push((i.min(j), i.max(j), 1.0 - d as f64 / b.len() as f64));
                }
            }
            found
        })
        .collect();
    pairs.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    pairs
}

/// Python binding for `similar_pairs()`, which releases the GIL while it compares.
#[pyfunction]
#[pyo3(signature = (strings, blocks, threshold))]
pub fn similar_string_pairs(
    py: Python,
    strings: Vec<String>,
    blocks: Vec<u64>,
    threshold: f64,
) -> PyResult<Vec<(usize, usize, f64)>> {
    if strings.len() != blocks.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "strings and blocks must have the same length; got {} and {}",
            strings.len(),
            blocks.len()
        )));
    }
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "threshold must be greater than 0 and at most 1; got {}",
            threshold
        )));
    }
    Ok(py.allow_threads(|| similar_pairs(&strings, &blocks, threshold)))
}

/// The strings whose Levenshtein ratio to `query` is at least `threshold`, as `(i, ratio)` in
/// the order of `strings`. Empty strings never match.
pub fn scores_to(query: &str, strings: &[String], threshold: f64) -> Vec<(usize, f64)> {
    let query: Vec<char> = query.chars().collect();
    if query.is_empty() {
        return Vec::new();
    }
    strings
        .par_iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let s: Vec<char> = s.chars().collect();
            if s.is_empty() {
                return None;
            }
            let n = query.len().max(s.len());
            let d = bounded_levenshtein(&query, &s, max_edits(n, threshold))?;
            Some((i, 1.0 - d as f64 / n as f64))
        })
        .collect()
}

/// Python binding for `scores_to()`, which releases the GIL while it compares.
#[pyfunction]
#[pyo3(signature = (query, strings, threshold))]
pub fn string_scores(
    py: Python,
    query: String,
    strings: Vec<String>,
    threshold: f64,
) -> PyResult<Vec<(usize, f64)>> {
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "threshold must be greater than 0 and at most 1; got {}",
            threshold
        )));
    }
    Ok(py.allow_threads(|| scores_to(&query, &strings, threshold)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    /// The textbook dynamic program, to check the bounded one against.
    fn levenshtein(a: &[char], b: &[char]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for i in 1..=a.len() {
            let mut cur = vec![i; b.len() + 1];
            for j in 1..=b.len() {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                cur[j] = (prev[j - 1] + cost).min(prev[j] + 1).min(cur[j - 1] + 1);
            }
            prev = cur;
        }
        prev[b.len()]
    }

    #[test]
    fn known_distances() {
        let cases = [
            ("kitten", "sitting", 3),
            ("", "abc", 3),
            ("abc", "abc", 0),
            ("scrooge", "scroge", 1),
            ("flaw", "lawn", 2),
            ("ébène", "ebene", 2),
        ];
        for (a, b, d) in cases {
            assert_eq!(
                bounded_levenshtein(&chars(a), &chars(b), 10),
                Some(d),
                "{a} {b}"
            );
            assert_eq!(
                bounded_levenshtein(&chars(b), &chars(a), 10),
                Some(d),
                "{b} {a}"
            );
            if d > 0 {
                assert_eq!(
                    bounded_levenshtein(&chars(a), &chars(b), d - 1),
                    None,
                    "{a} {b}"
                );
            }
        }
    }

    #[test]
    fn bounded_matches_the_full_program() {
        let words = [
            "",
            "a",
            "ab",
            "ba",
            "abc",
            "acb",
            "bca",
            "abcd",
            "abdc",
            "dcba",
            "aabb",
            "abab",
            "banana",
            "bandana",
            "cabana",
            "ananas",
            "scrooge",
            "ebenezer",
            "ebeneezer",
        ];
        for a in words {
            for b in words {
                let (ca, cb) = (chars(a), chars(b));
                let d = levenshtein(&ca, &cb);
                for max in 0..6 {
                    let expected = (d <= max).then_some(d);
                    assert_eq!(
                        bounded_levenshtein(&ca, &cb, max),
                        expected,
                        "{a} {b} {max}"
                    );
                }
            }
        }
    }

    #[test]
    fn max_edits_at_exact_ratios() {
        assert_eq!(max_edits(10, 0.8), 2);
        assert_eq!(max_edits(10, 0.7), 3);
        assert_eq!(max_edits(5, 1.0), 0);
        assert_eq!(max_edits(9, 0.85), 1);
    }

    #[test]
    fn pairs_by_block_and_threshold() {
        let strings: Vec<String> = ["scrooge", "scroge", "marley", "scrooge", "", ""]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let pairs = similar_pairs(&strings, &[0, 0, 0, 1, 0, 0], 0.8);
        assert_eq!(pairs.len(), 1);
        assert_eq!((pairs[0].0, pairs[0].1), (0, 1));
        assert!((pairs[0].2 - (1.0 - 1.0 / 7.0)).abs() < 1e-12);
        let pairs = similar_pairs(&strings, &[0; 6], 0.8);
        let found: Vec<_> = pairs.iter().map(|&(i, j, _)| (i, j)).collect();
        assert_eq!(found, vec![(0, 1), (0, 3), (1, 3)]);
    }

    #[test]
    fn pairs_agree_with_every_pair_compared() {
        let words = [
            "banana", "bandana", "cabana", "ananas", "banan", "bananas", "abc", "abd", "xyz",
            "scrooge", "scroge", "scrooges",
        ];
        let strings: Vec<String> = words.iter().map(|s| s.to_string()).collect();
        for threshold in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0] {
            let mut expected = Vec::new();
            for i in 0..words.len() {
                for j in i + 1..words.len() {
                    let (a, b) = (chars(words[i]), chars(words[j]));
                    let ratio = 1.0 - levenshtein(&a, &b) as f64 / a.len().max(b.len()) as f64;
                    if ratio + 1e-9 >= threshold {
                        expected.push((i, j));
                    }
                }
            }
            let found: Vec<_> = similar_pairs(&strings, &vec![0; words.len()], threshold)
                .iter()
                .map(|&(i, j, _)| (i, j))
                .collect();
            assert_eq!(found, expected, "threshold {threshold}");
        }
    }

    #[test]
    fn scores_to_agree_with_every_string_compared() {
        let words = [
            "banana", "bandana", "", "cabana", "ananas", "banan", "bananas", "scrooge", "scroge",
        ];
        let strings: Vec<String> = words.iter().map(|s| s.to_string()).collect();
        for query in ["banana", "scrooge", "x"] {
            for threshold in [0.5, 0.7, 0.85, 1.0] {
                let q = chars(query);
                let mut expected = Vec::new();
                for (i, word) in words.iter().enumerate() {
                    let w = chars(word);
                    if w.is_empty() {
                        continue;
                    }
                    let ratio = 1.0 - levenshtein(&q, &w) as f64 / q.len().max(w.len()) as f64;
                    if ratio + 1e-9 >= threshold {
                        expected.push((i, ratio));
                    }
                }
                let found = scores_to(query, &strings, threshold);
                assert_eq!(found.len(), expected.len(), "{query} {threshold}");
                for ((i, a), (j, b)) in found.iter().zip(&expected) {
                    assert_eq!(i, j);
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
        assert!(scores_to("", &strings, 0.5).is_empty());
    }
}
