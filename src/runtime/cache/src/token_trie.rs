//! A compressed token trie whose nodes, edges and splits are charged to the
//! ledger as metadata (`src/cache/token_trie.hpp`, Gufo #1474). Internal to
//! the cache: not part of the extension API.
//!
//! A node holds records `R` (anything [`TrieRecords`]); [`TokenTrie::prune`]
//! keeps a node while its records are not empty. Operations are caller
//! serialized. Only mutation lives here: lookups walk node edges and
//! children themselves.
//!
//! Nodes live in an arena that holds any number of roots; a [`NodeId`] stays
//! valid until its node is pruned. Dropping the arena frees every node
//! without recursion, so it needs no counterpart of the C++ `Clear`.
//!
//! Invariants callers rely on:
//! - Every edge but a root's is non-empty, and each child's map key is the
//!   first token of its edge.
//! - [`TokenTrie::place`] returns the node where the path ends exactly. A
//!   split inserts a new node above the existing one, so existing nodes, and
//!   IDs of them, are never replaced.
//! - [`TokenTrie::prune`] erases only record-less leaves and merges a
//!   record-less unary node into its surviving child, which keeps its ID. It
//!   tolerates a failed merge reservation under a full ledger and leaves the
//!   unary node.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::types::Token;

pub(crate) type NodeId = usize;

/// What a node holds; the trie keeps a node while it is not empty.
pub(crate) trait TrieRecords: Default {
    fn is_empty(&self) -> bool;
}

impl<K, V> TrieRecords for BTreeMap<K, V> {
    fn is_empty(&self) -> bool {
        BTreeMap::is_empty(self)
    }
}

pub(crate) struct Node<R> {
    pub(crate) parent: Option<NodeId>,
    pub(crate) edge: Vec<Token>,
    pub(crate) children: BTreeMap<Token, NodeId>,
    pub(crate) records: R,
    /// The charge for this node and its edge.
    pub(crate) bytes: usize,
    _metadata: ResourceCharge,
}

pub(crate) struct TokenTrie<R> {
    nodes: Vec<Option<Node<R>>>,
    free: Vec<NodeId>,
}

// Copies of the prefix index's checked arithmetic, whose `bytes` takes rows,
// so the trie stands alone for every user.
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow("token trie size overflow"))
}

fn bytes(count: usize, size: usize) -> Result<usize> {
    count.checked_mul(size).ok_or(Error::Overflow("token trie edge size overflow"))
}

/// An exact-capacity copy of an edge.
fn edge(tokens: &[Token]) -> Result<Vec<Token>> {
    let edge = tokens.to_vec();
    // The pinned standard library creates exact-capacity copies. Fail closed
    // if a different implementation adds unadmitted spare capacity.
    if edge.capacity() != tokens.len() {
        return Err(Error::Logic("unexpected token trie edge capacity"));
    }
    Ok(edge)
}

/// The length of the common prefix of `a` and `b`.
pub(crate) fn mismatch(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<R: TrieRecords> TokenTrie<R> {
    pub(crate) fn new() -> Self {
        Self { nodes: Vec::new(), free: Vec::new() }
    }

    pub(crate) fn node_bytes(token_capacity: usize) -> Result<usize> {
        add(
            std::mem::size_of::<Node<R>>() + std::mem::size_of::<(Token, NodeId)>(),
            bytes(token_capacity, std::mem::size_of::<Token>())?,
        )
    }

    pub(crate) fn node(&self, id: NodeId) -> &Node<R> {
        self.nodes[id].as_ref().expect("live token trie node")
    }

    pub(crate) fn node_mut(&mut self, id: NodeId) -> &mut Node<R> {
        self.nodes[id].as_mut().expect("live token trie node")
    }

    fn insert(&mut self, node: Node<R>) -> NodeId {
        match self.free.pop() {
            Some(id) => {
                self.nodes[id] = Some(node);
                id
            }
            None => {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            }
        }
    }

    fn remove(&mut self, id: NodeId) {
        self.nodes[id] = None;
        self.free.push(id);
    }

    /// A detached node; admitted before it exists.
    pub(crate) fn make_node(
        ledger: &ResourceLedger,
        tokens: &[Token],
        parent: Option<NodeId>,
    ) -> Result<Node<R>> {
        let size = Self::node_bytes(tokens.len())?;
        let mut reservation = ledger.reserve(ResourceCategory::Metadata, size)?;
        let edge = edge(tokens)?;
        Ok(Node {
            parent,
            edge,
            children: BTreeMap::new(),
            records: R::default(),
            bytes: size,
            _metadata: reservation.convert()?,
        })
    }

    /// Adds a root made by [`Self::make_node`] with an empty edge and no
    /// parent. Prune never removes a root.
    pub(crate) fn insert_root(&mut self, root: Node<R>) -> NodeId {
        self.insert(root)
    }

    /// Frees a root that has no children left, with its charge.
    pub(crate) fn remove_root(&mut self, root: NodeId) {
        self.remove(root);
    }

    /// The node where `tokens` ends below `root`, creating and splitting
    /// nodes as needed. All allocation/admission happens before changing an
    /// existing edge. `charged`, when given, follows the node bytes this
    /// adds.
    pub(crate) fn place(
        &mut self,
        ledger: &ResourceLedger,
        root: NodeId,
        tokens: &[Token],
        mut charged: Option<&mut usize>,
    ) -> Result<NodeId> {
        let mut node = root;
        let mut tokens = tokens;
        while let Some(&first) = tokens.first() {
            let Some(&old) = self.node(node).children.get(&first) else {
                let fresh = Self::make_node(ledger, tokens, Some(node))?;
                let bytes = fresh.bytes;
                let id = self.insert(fresh);
                self.node_mut(node).children.insert(first, id);
                if let Some(charged) = charged {
                    *charged += bytes;
                }
                return Ok(id);
            };
            let common = mismatch(&self.node(old).edge, tokens);
            if common == self.node(old).edge.len() {
                tokens = &tokens[common..];
                node = old;
                continue;
            }
            let split = Self::make_node(ledger, &tokens[..common], Some(node))?;
            let narrowed_bytes = Self::node_bytes(self.node(old).edge.len() - common)?;
            let mut narrowed = ledger.reserve(ResourceCategory::Metadata, narrowed_bytes)?;
            let suffix = edge(&self.node(old).edge[common..])?;
            let narrowed_charge = narrowed.convert()?;
            let fresh = if common < tokens.len() {
                Some(Self::make_node(ledger, &tokens[common..], None)?)
            } else {
                None
            };
            let added =
                split.bytes + narrowed_bytes + fresh.as_ref().map_or(0, |fresh| fresh.bytes);
            if let Some(charged) = charged.as_deref_mut() {
                *charged = *charged + added - self.node(old).bytes;
            }
            // Every admission succeeded: link without failure.
            let split_id = self.insert(split);
            let mut result = split_id;
            if let Some(mut fresh) = fresh {
                fresh.parent = Some(split_id);
                let fresh_id = self.insert(fresh);
                self.node_mut(split_id).children.insert(tokens[common], fresh_id);
                result = fresh_id;
            }
            let old_key = suffix[0];
            {
                // Release the former edge before its charge. Shrinking
                // capacity matters when long histories are inserted before
                // their shorter checkpoints. Existing node IDs remain valid
                // throughout the split.
                let old_node = self.node_mut(old);
                old_node.edge = suffix;
                old_node._metadata = narrowed_charge;
                old_node.bytes = narrowed_bytes;
                old_node.parent = Some(split_id);
            }
            self.node_mut(split_id).children.insert(old_key, old);
            self.node_mut(node).children.insert(first, split_id);
            return Ok(result);
        }
        Ok(node)
    }

    /// Removes record-less nodes from `node` toward the root and compacts
    /// unary ones without replacing the surviving child. Erasure must still
    /// succeed when headroom cannot fund the compaction's temporary
    /// replacement: it is skipped, and a later erasure can retry the harmless
    /// unary path. `charged`, when given, follows the node bytes this
    /// releases.
    pub(crate) fn prune(
        &mut self,
        ledger: &ResourceLedger,
        mut node: NodeId,
        mut charged: Option<&mut usize>,
    ) {
        loop {
            let (parent, empty_records, children, key) = {
                let n = self.node(node);
                (n.parent, n.records.is_empty(), n.children.len(), n.edge.first().copied())
            };
            let Some(parent) = parent else {
                return;
            };
            if !empty_records {
                return;
            }
            let Some(key) = key else {
                return;
            };
            if children == 0 {
                if let Some(charged) = charged.as_deref_mut() {
                    *charged -= self.node(node).bytes;
                }
                self.node_mut(parent).children.remove(&key);
                self.remove(node);
            } else if children == 1 {
                let Some(&child) = self.node(node).children.values().next() else {
                    return;
                };
                let Ok(count) = add(self.node(node).edge.len(), self.node(child).edge.len()) else {
                    return;
                };
                let Ok(size) = Self::node_bytes(count) else {
                    return;
                };
                let Ok(mut reservation) = ledger.reserve(ResourceCategory::Metadata, size) else {
                    return;
                };
                let mut merged = Vec::with_capacity(count);
                merged.extend_from_slice(&self.node(node).edge);
                merged.extend_from_slice(&self.node(child).edge);
                if merged.capacity() != count {
                    return;
                }
                let Ok(charge) = reservation.convert() else {
                    return;
                };
                if let Some(charged) = charged.as_deref_mut() {
                    *charged = *charged + size - self.node(child).bytes - self.node(node).bytes;
                }
                {
                    let c = self.node_mut(child);
                    c.edge = merged;
                    c.bytes = size;
                    c._metadata = charge;
                    c.parent = Some(parent);
                }
                self.node_mut(parent).children.insert(key, child);
                self.remove(node);
            } else {
                return;
            }
            node = parent;
        }
    }
    /// The node bytes [`Self::place`] of `tokens` below `root` would add,
    /// changing nothing.
    pub(crate) fn preview(&self, root: NodeId, tokens: &[Token]) -> Result<usize> {
        let mut node = root;
        let mut tokens = tokens;
        while let Some(first) = tokens.first() {
            let Some(&child) = self.node(node).children.get(first) else {
                return Self::node_bytes(tokens.len());
            };
            let old = self.node(child);
            let common = mismatch(&old.edge, tokens);
            if common == old.edge.len() {
                tokens = &tokens[common..];
                node = child;
                continue;
            }
            let mut bytes =
                add(Self::node_bytes(common)?, Self::node_bytes(old.edge.len() - common)?)?
                    - old.bytes;
            if common < tokens.len() {
                bytes = add(bytes, Self::node_bytes(tokens.len() - common)?)?;
            }
            return Ok(bytes);
        }
        Ok(0)
    }

    /// Whether the path from the root to `node`, `depth` tokens long, is a
    /// prefix of `tokens`. No allocation.
    pub(crate) fn path_is_prefix(
        &self,
        node: NodeId,
        depth: usize,
        tokens: &[Token],
    ) -> Result<bool> {
        if depth > tokens.len() {
            return Ok(false);
        }
        let mut depth = depth;
        let mut at = self.node(node);
        while let Some(parent) = at.parent {
            if at.edge.len() > depth {
                return Err(Error::Logic("token trie path shorter than its depth"));
            }
            depth -= at.edge.len();
            if at.edge[..] != tokens[depth..depth + at.edge.len()] {
                return Ok(false);
            }
            at = self.node(parent);
        }
        if depth != 0 {
            return Err(Error::Logic("token trie path longer than its depth"));
        }
        Ok(true)
    }

    /// Writes the path from the root to `node` into `out`, which must be
    /// exactly as long as that path.
    pub(crate) fn copy_path(&self, node: NodeId, out: &mut [Token]) -> Result<()> {
        let mut end = out.len();
        let mut at = self.node(node);
        while let Some(parent) = at.parent {
            if at.edge.len() > end {
                return Err(Error::Logic("token trie path shorter than its depth"));
            }
            end -= at.edge.len();
            out[end..end + at.edge.len()].copy_from_slice(&at.edge);
            at = self.node(parent);
        }
        if end != 0 {
            return Err(Error::Logic("token trie path longer than its depth"));
        }
        Ok(())
    }
}
