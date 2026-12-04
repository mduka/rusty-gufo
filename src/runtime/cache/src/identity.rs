//! Compatibility and input identities (`src/cache/identity.{hpp,cpp}`).

use crate::error::{Error, Result};
use crate::types::Rows;

/// Canonical opaque bytes supplied by adapters. They cover weights,
/// tokenizer/template, state ABI/precision, context policy, and all
/// model/speculative configuration that changes restored semantics.
pub type Identity = Vec<u8>;

/// Supplemental input identity for boundaries ending at or before
/// `token_count`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputPrefix {
    pub token_count: Rows,
    pub identity: Identity,
}

/// The input identity of a request's prompt: one identity for the complete
/// prompt, and nondecreasing boundaries with their own identities (the first
/// equal boundary wins).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputIdentity {
    token_count: Rows,
    complete: Identity,
    prefixes: Vec<InputPrefix>,
}

fn prefix_identity<'a>(complete: &'a [u8], prefixes: &'a [InputPrefix], count: Rows) -> &'a [u8] {
    prefixes
        .iter()
        .find(|prefix| count <= prefix.token_count)
        .map_or(complete, |prefix| &prefix.identity)
}

impl InputIdentity {
    /// Rejects boundaries that decrease or exceed the prompt length.
    pub fn new(token_count: Rows, complete: Identity, prefixes: Vec<InputPrefix>) -> Result<Self> {
        let mut previous = 0;
        for prefix in &prefixes {
            if prefix.token_count < previous || prefix.token_count > token_count {
                return Err(Error::InvalidArgument(
                    "input identity boundaries are invalid",
                ));
            }
            previous = prefix.token_count;
        }
        Ok(Self {
            token_count,
            complete,
            prefixes,
        })
    }

    /// The complete identity of a prompt of `token_count` tokens.
    pub fn plain(token_count: Rows, complete: Identity) -> Self {
        Self {
            token_count,
            complete,
            prefixes: Vec::new(),
        }
    }

    /// The identity of the first `count` tokens; refuses counts beyond the
    /// prompt.
    pub fn at(&self, count: Rows) -> Result<&[u8]> {
        if count > self.token_count {
            return Err(Error::InvalidArgument(
                "input identity query exceeds prompt length",
            ));
        }
        Ok(prefix_identity(&self.complete, &self.prefixes, count))
    }

    /// The identity of the first `count` tokens, keeping the boundaries within
    /// them. Counts past the prompt (generated tokens) keep the complete
    /// identity.
    pub fn through(&self, count: Rows) -> Self {
        let complete = prefix_identity(&self.complete, &self.prefixes, count.min(self.token_count));
        Self {
            token_count: count,
            complete: complete.to_vec(),
            prefixes: self
                .prefixes
                .iter()
                .filter(|prefix| prefix.token_count <= count)
                .cloned()
                .collect(),
        }
    }

    pub fn token_count(&self) -> Rows {
        self.token_count
    }

    pub fn complete(&self) -> &[u8] {
        &self.complete
    }

    pub fn prefixes(&self) -> &[InputPrefix] {
        &self.prefixes
    }

    /// Token prefix matching remains a separate requirement for lookup.
    pub fn matches(&self, other: &Self, count: Rows) -> Result<bool> {
        Ok(self.at(count)? == other.at(count)?)
    }
}
