//! The component cache's backing events reach the sinks the server sets:
//! cargo test -p gufo-core --test cache_log

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use gufo_core::text::{component_cache_hooks, set_cache_log};

#[test]
fn backing_events_reach_the_server_log() {
    let lines: Arc<Mutex<Vec<String>>> = Arc::default();
    let (info, warn) = (lines.clone(), lines.clone());
    let hooks = component_cache_hooks();
    // Unset, a line goes nowhere.
    (hooks.info)("dropped");
    set_cache_log(
        Arc::new(move |line: &str| info.lock().unwrap().push(format!("info {line}"))),
        Arc::new(move |line: &str| warn.lock().unwrap().push(format!("warn {line}"))),
    );
    // Hooks made before the sink was set route to it too.
    (hooks.info)("schema=component-cache-v1 event=backing_prepared");
    (component_cache_hooks().warn)("schema=component-cache-v1 event=backing_limited");
    assert_eq!(
        *lines.lock().unwrap(),
        [
            "info schema=component-cache-v1 event=backing_prepared",
            "warn schema=component-cache-v1 event=backing_limited",
        ]
    );
}
