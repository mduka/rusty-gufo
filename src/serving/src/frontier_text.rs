//! Text matching for [`ComponentTextCache::align_to_live_frontier`]
//! (#1154; Gufo's `src/serving/text/frontier_text.{hpp,cpp}`, Gufo #1610).
//!
//! [`ComponentTextCache::align_to_live_frontier`]: crate::component_text_cache::ComponentTextCache::align_to_live_frontier

use gufo_core::text::{TextModelRunner, Token};

/// Unicode White_Space and the separators Python's `str.strip` also
/// removes: what chat templates trim from the ends of message content.
fn trimmed_whitespace(text: &[u8]) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < text.len() {
        let lead = text[i];
        let mut cp = u32::from(lead);
        let mut length = 1;
        if lead >= 0x80 {
            // No whitespace needs four bytes.
            if lead & 0xE0 == 0xC0 {
                cp = u32::from(lead & 0x1F);
                length = 2;
            } else if lead & 0xF0 == 0xE0 {
                cp = u32::from(lead & 0x0F);
                length = 3;
            } else {
                return false;
            }
            if i + length > text.len() {
                return false;
            }
            for &next in &text[i + 1..i + length] {
                if next & 0xC0 != 0x80 {
                    return false;
                }
                cp = (cp << 6) | u32::from(next & 0x3F);
            }
        }
        let whitespace = (0x09..=0x0D).contains(&cp)
            || cp == 0x20
            || (0x1C..=0x1F).contains(&cp)
            || cp == 0x85
            || cp == 0xA0
            || cp == 0x1680
            || (0x2000..=0x200A).contains(&cp)
            || cp == 0x2028
            || cp == 0x2029
            || cp == 0x202F
            || cp == 0x205F
            || cp == 0x3000;
        if !whitespace {
            return false;
        }
        i += length;
    }
    true
}

/// Where the text of all of a frontier ends in a prompt.
pub(crate) struct FrontierEnd {
    /// Prompt tokens the frontier's text covers.
    pub(crate) prompt: usize,
    /// Bytes of the last of them past the frontier's end, when it ends
    /// inside one, as a reply cut off by the token limit can.
    pub(crate) partial: Vec<u8>,
    /// Frontier tokens whose text the prompt covers: all of them, or fewer
    /// when the whole prompt is byte-identical text ending at a frontier
    /// token boundary (an unchanged retry of a prompt that was itself
    /// aligned).
    pub(crate) frontier: usize,
}

/// Where a chat template may have trimmed whitespace from a reply in the
/// frontier: at the start of a reply, or at its end or before its final
/// (end-of-turn) token. Without a template nothing was trimmed.
#[derive(Clone, Copy)]
pub(crate) struct TrimEdges<'a> {
    pub(crate) starts: &'a [usize],
    pub(crate) ends: &'a [usize],
}

/// Where the text of all of `frontier` ends in `prompt`, or `None` when the
/// texts differ first. A prompt whose whole text exactly equals a longer
/// prefix of the frontier, ending at one of its token boundaries, covers that
/// prefix. Only tokens past an ID mismatch are decoded; equal IDs at a shared
/// boundary are skipped as they are. Frontier whitespace the prompt lacks
/// matches only at the edges of a reply, where the frontier ends or both
/// continue with the same token.
pub(crate) fn frontier_text_end<R: TextModelRunner>(
    frontier: &[Token],
    prompt: &[Token],
    common: usize,
    runner: &R,
    edges: TrimEdges<'_>,
) -> Option<FrontierEnd> {
    let piece = |token: Token| runner.decode(&[token]).unwrap_or_default();
    let (mut f, mut p) = (common, common);
    // Bytes one side has consumed past the other's last token boundary.
    let mut ahead: Vec<u8> = Vec::new();
    let mut frontier_ahead = false;
    // Whitespace was just dropped at a reply edge. A prompt ending there
    // would gain whitespace it never had, unless later text follows the edge.
    let mut trimmed = false;
    loop {
        if ahead.is_empty() {
            if f == frontier.len() {
                return Some(FrontierEnd { prompt: p, partial: Vec::new(), frontier: f });
            }
            if p == prompt.len() {
                if trimmed || f == common {
                    return None;
                }
                return Some(FrontierEnd { prompt: p, partial: Vec::new(), frontier: f });
            }
            if frontier[f] == prompt[p] {
                f += 1;
                p += 1;
                trimmed = false;
                continue;
            }
            trimmed = false;
            ahead = piece(frontier[f]);
            f += 1;
            frontier_ahead = true;
            if ahead.is_empty() {
                return None;
            }
        }
        let (lagging, at) = if frontier_ahead { (prompt, &mut p) } else { (frontier, &mut f) };
        if *at == lagging.len() {
            if frontier_ahead {
                return None;
            }
            return Some(FrontierEnd { prompt: p, partial: ahead, frontier: f });
        }
        let next = piece(lagging[*at]);
        *at += 1;
        let n = ahead.len().min(next.len());
        if next.is_empty() || ahead[..n] != next[..n] {
            *at -= 1;
            if !frontier_ahead || !trimmed_whitespace(&ahead) {
                return None;
            }
            // `ahead` is the rest of frontier token f - 1; all of it when the
            // whitespace starts at that token.
            let first = f - 1;
            let whole = ahead.len() == piece(frontier[first]).len();
            while f < frontier.len()
                && frontier[f] != prompt[p]
                && trimmed_whitespace(&piece(frontier[f]))
            {
                f += 1;
            }
            if f < frontier.len() && frontier[f] != prompt[p] {
                return None;
            }
            if !edges.ends.contains(&f) && (!whole || !edges.starts.contains(&first)) {
                return None;
            }
            trimmed = true;
            ahead.clear();
            continue;
        }
        if next.len() <= ahead.len() {
            ahead.drain(..n);
        } else {
            ahead = next[n..].to_vec();
            frontier_ahead = !frontier_ahead;
        }
    }
}
