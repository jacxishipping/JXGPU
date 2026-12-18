/// Minimum suffix n-gram length used for prompt-lookup matching.
pub const PROMPT_LOOKUP_MIN_MATCH: usize = 3;

/// Prompt-lookup draft proposal for greedy speculative decoding.
///
/// Finds the most recent earlier occurrence of the trailing `min_match` token n-gram in
/// `history` and proposes the tokens that followed it. `history` includes the pending token
/// as its final entry, so proposals continue after that token.
pub fn prompt_lookup_draft(history: &[u32], max_draft: usize, min_match: usize) -> Vec<u32> {
    let mut out = Vec::new();
    prompt_lookup_draft_into(history, max_draft, min_match, &mut out);
    out
}

/// Allocation-free variant writing proposals into `out` (cleared first).
pub fn prompt_lookup_draft_into(
    history: &[u32],
    max_draft: usize,
    min_match: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    if max_draft == 0 || min_match == 0 {
        return;
    }
    let len = history.len();
    if len <= min_match {
        return;
    }
    // Try longer suffix matches first for higher-confidence proposals.
    let max_match = (min_match + 2).min(len - 1);
    for n in (min_match..=max_match).rev() {
        if len <= n {
            continue;
        }
        let suffix = &history[len - n..];
        let mut found = None;
        for j in (0..=len - n - 1).rev() {
            if &history[j..j + n] == suffix {
                found = Some(j + n);
                break;
            }
        }
        if let Some(start) = found {
            let take = max_draft.min(len - start);
            out.extend_from_slice(&history[start..start + take]);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_proposes_continuation_of_most_recent_match() {
        // Last bigram is (2, 3); most recent earlier occurrence is at index 1, followed by 4, 5, 6.
        let history = [9, 2, 3, 4, 5, 6, 2, 3];
        let draft = prompt_lookup_draft(&history, 3, 2);
        assert_eq!(draft, vec![4, 5, 6]);
        assert_eq!(prompt_lookup_draft(&history, 2, 2), vec![4, 5]);
        assert!(prompt_lookup_draft(&history, 3, 3).is_empty());
        // Trigram repeat: suffix (7, 8, 9) matches at index 0, followed by 1, 2, 3.
        let trigram = [7, 8, 9, 1, 2, 3, 7, 8, 9];
        assert_eq!(prompt_lookup_draft(&trigram, 3, 3), vec![1, 2, 3]);
    }

    #[test]
    fn prompt_lookup_returns_empty_when_no_match_or_overlapping_only() {
        assert!(prompt_lookup_draft(&[1, 2, 3, 4], 3, 2).is_empty());
        // Only occurrence is the suffix itself.
        assert!(prompt_lookup_draft(&[1, 2], 3, 2).is_empty());
        assert!(prompt_lookup_draft(&[1, 2, 3], 0, 2).is_empty());
    }

    #[test]
    fn prompt_lookup_clamps_to_available_history() {
        let history = [1, 2, 1, 2];
        // Match at 0, continuation starts at 2 which is the suffix itself: length limited to 2.
        assert_eq!(prompt_lookup_draft(&history, 8, 2), vec![1, 2]);
    }
}
