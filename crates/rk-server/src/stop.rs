//! Streaming and non-streaming stop-sequence matcher (excluding matched stop strings).

/// Incremental substring matcher for up to 4 OpenAI `stop` sequences.
///
/// Buffers only the minimum trailing bytes that could be a prefix of any configured stop
/// sequence, emits safe prefix text immediately, and truncates cleanly at the earliest
/// stop sequence match (excluding the stop sequence itself).
#[derive(Debug, Clone)]
pub(crate) struct StopStringMatcher {
    stops: Vec<String>,
    pending: String,
    matched: bool,
}

impl StopStringMatcher {
    #[must_use]
    pub(crate) fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
            matched: false,
        }
    }

    #[must_use]
    pub(crate) fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    #[must_use]
    pub(crate) fn is_matched(&self) -> bool {
        self.matched
    }

    /// Push newly decoded UTF-8 text and return `(safe_text_to_emit, matched_stop)`.
    pub(crate) fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        if self.matched {
            return (String::new(), true);
        }
        if !piece.is_empty() {
            self.pending.push_str(piece);
        }

        if let Some(pos) = find_earliest_stop(&self.pending, &self.stops) {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.matched = true;
            return (emit, true);
        }

        let hold = longest_stop_prefix_suffix(&self.pending, &self.stops);
        let emit_len = self.pending.len() - hold;
        if emit_len > 0 {
            let emit = self.pending[..emit_len].to_string();
            self.pending.drain(..emit_len);
            (emit, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flush any remaining buffered bytes at end-of-stream (empty if a stop matched).
    pub(crate) fn finish(&mut self) -> String {
        if self.matched {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

fn find_earliest_stop(buf: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if let Some(pos) = buf.find(stop.as_str())
            && best.is_none_or(|b| pos < b)
        {
            best = Some(pos);
        }
    }
    best
}

fn longest_stop_prefix_suffix(buf: &str, stops: &[String]) -> usize {
    let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
    if max_stop <= 1 || buf.is_empty() {
        return 0;
    }
    let min_start = buf.len().saturating_sub(max_stop - 1);
    for start in min_start..buf.len() {
        if !buf.is_char_boundary(start) {
            continue;
        }
        let suffix = &buf[start..];
        if stops
            .iter()
            .any(|s| s.len() > suffix.len() && s.starts_with(suffix))
        {
            return suffix.len();
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_mid_token_and_split_chunk_stop_sequences() {
        let mut m = StopStringMatcher::new(vec!["\n".to_string()]);
        let (out, hit) = m.push("hello\nworld");
        assert!(hit);
        assert_eq!(out, "hello");
        assert_eq!(m.finish(), "");

        let mut m2 = StopStringMatcher::new(vec!["STOP".to_string()]);
        let mut acc = String::new();
        let (p1, h1) = m2.push("hi ST");
        assert!(!h1);
        acc.push_str(&p1);
        let (p2, h2) = m2.push("OP trailing");
        assert!(h2);
        acc.push_str(&p2);
        acc.push_str(&m2.finish());
        assert_eq!(acc, "hi ");
    }

    #[test]
    fn flushes_unmatched_partial_prefix_and_picks_earliest_of_multiple_stops() {
        let mut m = StopStringMatcher::new(vec!["STOP".to_string()]);
        let (p1, h1) = m.push("hi ST");
        assert!(!h1);
        let (p2, h2) = m.push("AR");
        assert!(!h2);
        let tail = m.finish();
        assert_eq!(format!("{p1}{p2}{tail}"), "hi STAR");

        let mut m2 = StopStringMatcher::new(vec!["==".to_string(), "--".to_string()]);
        let (out, hit) = m2.push("a--b==c");
        assert!(hit);
        assert_eq!(out, "a");
    }
}
