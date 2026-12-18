//! Gufo #1976's `TestSchemaCacheReuse`: the bounded schema caches keep
//! hitting while a tool list rotates one entry past their capacity, and a
//! frequently repeated schema survives one-offs. Its own binary, so the
//! process-wide caches start empty and no other test fills them.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use gufo_core::json::{Value, parse_str};
use gufo_core::json_constraint::{JsonConstraint, ToolFormat};

fn exercise(compile: impl Fn(&Value, bool) -> Arc<JsonConstraint>) {
    let get = |id: u32, strict: bool| {
        let name = format!("field{}", 1000 + id);
        let schema = format!(
            r#"{{"type":"object","properties":{{"{name}":{{"type":"string"}}}},"required":["{name}"],"additionalProperties":false}}"#
        );
        compile(&parse_str(&schema).unwrap(), strict)
    };
    // Holding the previous grammar keeps an address from being reused, which
    // would hide a miss. A tool list one entry over capacity must not miss
    // on every request.
    let mut previous: Vec<Option<Arc<JsonConstraint>>> = vec![None; 17];
    for round in 0..3 {
        let mut hits = 0;
        for (i, slot) in previous.iter_mut().enumerate() {
            // Adjacent tools share a schema with different strictness.
            let current = get(100 + i as u32 / 2, i % 2 != 0);
            hits += usize::from(slot.as_ref().is_some_and(|slot| Arc::ptr_eq(slot, &current)));
            *slot = Some(current);
        }
        if round != 0 {
            assert!(hits >= 15, "round {round}: {hits} hits");
        }
    }
    // A frequently repeated schema can arrive after the cache fills. Even
    // when it sorts first, one-off schemas must not displace it for good.
    get(0, false);
    get(200, false);
    let hot = get(0, false);
    for i in 1..=32 {
        get(200 + i, false);
        assert!(Arc::ptr_eq(&get(0, false), &hot), "one-off {i}");
    }
}

#[test]
fn schema_cache_reuse() {
    exercise(|schema, strict| JsonConstraint::compile_response(schema, strict).unwrap());
    for format in [ToolFormat::Json, ToolFormat::Qwen] {
        exercise(|schema, strict| {
            JsonConstraint::tool_parameters(schema, strict, format).unwrap().unwrap()
        });
    }
}
