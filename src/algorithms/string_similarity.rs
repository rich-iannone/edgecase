//! Near-duplicate strings by Levenshtein ratio, for `Graph.find_duplicate_nodes()`.
//!
//! The ratio of two strings is `1 - d / n`, with `d` their edit distance (insertions, deletions and
//! substitutions of Unicode code points) and `n` the length of the longer. Two strings in the same
//! block are compared only if their lengths are close enough to reach the threshold and they
//! share a segment (see `similar_pairs()`), and each edit distance stops as soon as it exceeds
//! what the threshold allows.

use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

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

/// The length of the longest string that one of length `len` can reach the threshold with: past
/// it, the difference in length is more than the edits allowed (which grow more slowly).
fn longest_partner(len: usize, threshold: f64) -> usize {
    let mut n = len;
    while n + 1 - len <= max_edits(n + 1, threshold) {
        n += 1;
    }
    n
}

/// The start and length of each of the `parts` segments that a string of length `len` is cut
/// into, as even as they can be, the longer ones last. Segments are empty when `parts > len`.
fn segments(len: usize, parts: usize) -> Vec<(usize, usize)> {
    let (size, longer) = (len / parts, len % parts);
    let mut start = 0;
    (0..parts)
        .map(|i| {
            let segment = (start, size + usize::from(i >= parts - longer));
            start += segment.1;
            segment
        })
        .collect()
}

/// The pairs of strings in the same block whose Levenshtein ratio is at least `threshold`.
///
/// `blocks[i]` is the block of `strings[i]`: strings in different blocks are never compared.
/// Returns `(i, j, ratio)` with `i < j`, sorted by `(i, j)`. Empty strings are never paired.
///
/// Comparing every pair grows with the square of the strings, so they're compared only when
/// they share a segment, as in Pass-Join (Li, Deng, Wang and Feng, 2011). A string of length `m`
/// can be allowed at most `k` edits with any string as long or longer that can reach the
/// threshold, and it's cut into `k + 1` segments. A string within `k` edits of it leaves one of
/// the segments as it was (an edit changes at most one), and near where it was. So each string
/// looks up, in an index of the segments of the strings as long or shorter, the pieces of itself
/// near where each segment would be, and compares only the strings found.
pub fn similar_pairs(
    strings: &[String],
    blocks: &[u64],
    threshold: f64,
) -> Vec<(usize, usize, f64)> {
    let chars: Vec<Vec<char>> = strings.iter().map(|s| s.chars().collect()).collect();
    let mut cuts: FxHashMap<usize, Vec<(usize, usize)>> = FxHashMap::default();
    for a in chars.iter().filter(|a| !a.is_empty()) {
        cuts.entry(a.len()).or_insert_with(|| {
            let parts = max_edits(longest_partner(a.len(), threshold), threshold) + 1;
            let cut = segments(a.len(), parts);
            // A segment of one letter or none is in most strings, often in many places, so
            // strings that short for their segments (as at low thresholds) are all compared,
            // which they're filed for under one empty segment
            if cut[0].1 <= 1 {
                vec![(0, 0)]
            } else {
                cut
            }
        });
    }
    // (block, length, segment, its text) -> the strings with that segment, in order
    let mut index: FxHashMap<(u64, usize, usize, &[char]), Vec<usize>> = FxHashMap::default();
    for (i, a) in chars.iter().enumerate().filter(|(_, a)| !a.is_empty()) {
        for (s, &(start, size)) in cuts[&a.len()].iter().enumerate() {
            index
                .entry((blocks[i], a.len(), s, &a[start..start + size]))
                .or_default()
                .push(i);
        }
    }
    let mut pairs: Vec<(usize, usize, f64)> = (0..chars.len())
        .into_par_iter()
        .filter(|&j| !chars[j].is_empty())
        .flat_map_iter(|j| {
            let b = &chars[j];
            let n = b.len();
            let max = max_edits(n, threshold);
            let mut candidates: Vec<usize> = Vec::new();
            // A pair of equal lengths is found from both ends, and kept once
            let mut take = |found: &Vec<usize>, m: usize| {
                candidates.extend(found.iter().filter(|&&i| m < n || i < j));
            };
            // The strings as long or shorter, by as many as the edits allowed
            for m in n.saturating_sub(max).max(1)..=n {
                let Some(parts) = cuts.get(&m) else { continue };
                if parts[0].1 == 0 {
                    if let Some(found) = index.get(&(blocks[j], m, 0, &b[..0])) {
                        take(found, m);
                    }
                    continue;
                }
                // A segment moves by the insertions less the deletions before it. Those, with
                // the ones after it that make up the difference in length, are within `max`
                let gap = n - m;
                for (s, &(start, size)) in parts.iter().enumerate() {
                    let first = start.saturating_sub((max - gap) / 2);
                    let last = (start + (max + gap) / 2).min(n - size);
                    for at in first..=last {
                        if let Some(found) = index.get(&(blocks[j], m, s, &b[at..at + size])) {
                            take(found, m);
                        }
                    }
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            candidates
                .into_iter()
                .filter_map(|i| {
                    let d = bounded_levenshtein(&chars[i], b, max)?;
                    Some((i.min(j), i.max(j), 1.0 - d as f64 / n as f64))
                })
                .collect::<Vec<_>>()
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
    fn segments_cover_the_string() {
        assert_eq!(segments(10, 3), vec![(0, 3), (3, 3), (6, 4)]);
        assert_eq!(segments(2, 3), vec![(0, 0), (0, 1), (1, 1)]);
        assert_eq!(longest_partner(10, 0.8), 12);
        assert_eq!(longest_partner(3, 0.8), 3);
    }

    #[test]
    fn indexed_pairs_agree_with_every_pair_compared_on_random_strings() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        // Few letters, and copies with a few edits, so that many pairs are close
        let mut words: Vec<Vec<char>> = Vec::new();
        for _ in 0..300 {
            let len = rng.gen_range(0..=40);
            words.push(
                (0..len)
                    .map(|_| rng.gen_range(b'a'..=b'd') as char)
                    .collect(),
            );
        }
        for _ in 0..300 {
            let mut word = words[rng.gen_range(0..words.len())].clone();
            for _ in 0..rng.gen_range(1..=4) {
                let at = rng.gen_range(0..=word.len());
                match rng.gen_range(0..3) {
                    0 => word.insert(at, rng.gen_range(b'a'..=b'e') as char),
                    1 if at < word.len() => {
                        word.remove(at);
                    }
                    _ if at < word.len() => word[at] = rng.gen_range(b'a'..=b'e') as char,
                    _ => {}
                }
            }
            words.push(word);
        }
        let strings: Vec<String> = words.iter().map(|w| w.iter().collect()).collect();
        let blocks: Vec<u64> = (0..words.len()).map(|_| rng.gen_range(0..2)).collect();
        for threshold in [0.3, 0.5, 0.66, 0.75, 0.8, 0.85, 0.9, 1.0] {
            let mut expected = Vec::new();
            for i in 0..words.len() {
                for j in i + 1..words.len() {
                    let (a, b) = (&words[i], &words[j]);
                    if blocks[i] != blocks[j] || a.is_empty() || b.is_empty() {
                        continue;
                    }
                    let n = a.len().max(b.len());
                    if levenshtein(a, b) <= max_edits(n, threshold) {
                        expected.push((i, j, 1.0 - levenshtein(a, b) as f64 / n as f64));
                    }
                }
            }
            let found = similar_pairs(&strings, &blocks, threshold);
            assert!(!expected.is_empty(), "threshold {threshold}");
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
