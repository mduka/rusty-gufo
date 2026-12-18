//! The bounded caches of compiled schemas (`JsonSchemaGrammarCache`, Gufo
//! #1976): a schema used twice within one cache-sized window is protected,
//! and one-offs leave in key order, so rotating through 17 tools does not
//! evict the tool needed next on every request.

use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{PoisonError, RwLock};

use super::CACHE_ENTRIES;

const CAPACITY: u64 = CACHE_ENTRIES as u64;

struct Entry<V> {
    grammar: V,
    /// The access that last touched the entry; every access has its own.
    last: u64,
    reused: bool,
}

struct State<K, V> {
    entries: BTreeMap<K, Entry<V>>,
    clock: u64,
    last_insert: u64,
    /// Fingerprints of the misses among the last [`CACHE_ENTRIES`]
    /// accesses, by access: a low-sorting schema may be evicted before its
    /// second lookup. A collision can affect eviction priority, but lookup
    /// always compares the whole key.
    misses: [Option<u64>; CACHE_ENTRIES],
}

pub(super) struct GrammarCache<K, V> {
    state: RwLock<State<K, V>>,
}

/// Keeps the options distinct without retaining another copy of a schema.
/// Upstream hashes only the schema and keeps the options; one hash of the
/// whole key serves the same purpose.
fn fingerprint<K: Hash>(key: &K) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

impl<V> Entry<V> {
    /// Once a schema has proved reusable since the last insertion, repeated
    /// hits need only the read lock. A stable working set stops updating
    /// the eviction history altogether.
    fn counted(&self, last_insert: u64) -> bool {
        self.reused && self.last >= last_insert
    }
}

impl<V: Clone> Entry<V> {
    fn hit(&mut self, clock: &mut u64, last_insert: u64, misses: &mut [Option<u64>]) -> V {
        if !self.counted(last_insert) {
            misses[(*clock % CAPACITY) as usize] = None;
            *clock += 1;
            self.reused = *clock - self.last <= CAPACITY;
            self.last = *clock;
        }
        self.grammar.clone()
    }
}

impl<K: Ord + Hash, V: Clone> GrammarCache<K, V> {
    pub(super) const fn new() -> Self {
        Self {
            state: RwLock::new(State {
                entries: BTreeMap::new(),
                clock: 0,
                last_insert: 0,
                misses: [None; CACHE_ENTRIES],
            }),
        }
    }

    pub(super) fn lookup(&self, key: &K) -> Option<V> {
        {
            let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
            let entry = state.entries.get(key)?;
            if entry.counted(state.last_insert) {
                return Some(entry.grammar.clone());
            }
        }
        // The entry can disappear while switching to the write lock.
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let State { entries, clock, last_insert, misses } = &mut *state;
        Some(entries.get_mut(key)?.hit(clock, *last_insert, misses))
    }

    /// Keeps `grammar` for `key` and returns the grammar the cache holds
    /// for it: an entry a concurrent insert of the same key left first
    /// wins, and evicts nothing.
    pub(super) fn insert(&self, key: K, grammar: V) -> V {
        // Compilation and hashing happen outside the lock.
        let fingerprint = fingerprint(&key);
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let State { entries, clock, last_insert, misses } = &mut *state;
        match entries.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => {
                return entry.into_mut().hit(clock, *last_insert, misses);
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(Entry {
                    grammar: grammar.clone(),
                    last: *clock + 1,
                    reused: misses.contains(&Some(fingerprint)),
                });
            }
        }
        misses[(*clock % CAPACITY) as usize] = Some(fingerprint);
        *clock += 1;
        *last_insert = *clock;
        if entries.len() > CACHE_ENTRIES {
            let now = *clock;
            // Only 15 older entries can have been touched in the last 16
            // recorded accesses, and each access stamps one entry, so a
            // victim always exists. Should that ever fail, the least
            // recently touched entry but the new one leaves instead, so the
            // bound holds.
            let victim = entries
                .values()
                .position(|entry| {
                    entry.last != now && (!entry.reused || now - entry.last >= CAPACITY)
                })
                .or_else(|| {
                    debug_assert!(false, "grammar cache found no eviction victim");
                    entries
                        .values()
                        .enumerate()
                        .filter(|(_, entry)| entry.last != now)
                        .min_by_key(|(_, entry)| entry.last)
                        .map(|(index, _)| index)
                });
            if let Some(victim) = victim {
                let mut index = 0;
                entries.retain(|_, _| {
                    let keep = index != victim;
                    index += 1;
                    keep
                });
            }
        }
        grammar
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key, in order, is looked up and inserted on a miss; the hits
    /// per round.
    fn round(cache: &GrammarCache<u32, u32>, keys: impl Iterator<Item = u32>) -> usize {
        keys.filter(|&key| match cache.lookup(&key) {
            Some(found) => {
                assert_eq!(found, key);
                true
            }
            None => {
                assert_eq!(cache.insert(key, key), key);
                false
            }
        })
        .count()
    }

    #[test]
    fn a_rotation_past_capacity_keeps_hitting() {
        let cache = GrammarCache::new();
        let keys = CACHE_ENTRIES as u32 + 1;
        round(&cache, 0..keys);
        for _ in 0..4 {
            assert!(round(&cache, 0..keys) >= keys as usize - 2);
        }
    }

    #[test]
    fn a_hot_entry_survives_one_offs() {
        let cache = GrammarCache::new();
        round(&cache, [1000, 1000].into_iter());
        for one_off in 0..32 {
            assert_eq!(round(&cache, [one_off, 1000].into_iter()), 1);
        }
    }

    #[test]
    fn a_concurrent_insert_of_one_key_keeps_the_first_and_evicts_nothing() {
        let cache = GrammarCache::new();
        round(&cache, 0..CACHE_ENTRIES as u32);
        assert_eq!(cache.insert(3, 99), 3);
        assert!((0..CACHE_ENTRIES as u32).all(|key| cache.lookup(&key).is_some()));
    }
}
