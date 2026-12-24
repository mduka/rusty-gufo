//! `gufo model` against a scripted host over temporary stores.
//!
//! rusty-gufo: a test whose store comes from the environment runs in a child
//! process that starts with `GUFO_MODELS_DIR` set, since setting a variable in
//! this one needs `unsafe`. The registry test is not ported, the catalog test
//! checks that the extension store is not read, and the tests at the end
//! cover rusty-gufo's own checks.

use super::catalog::{self, Catalog, safe_relative_path};
use super::store::{self, Installed};
use super::*;
use crate::error::{Error, parse};
use crate::fs;
use crate::host::test::{Script, blob};
use std::path::{Path, PathBuf};

const REV: &str = "0123456789abcdef0123456789abcdef01234567";

fn sha(n: u8) -> String {
    format!("{n:x}").repeat(64)
}

fn config(builtin: &str) -> Config {
    Config {
        user_data_directory: None,
        builtin_models: builtin.as_bytes().to_vec(),
        ..Config::default()
    }
}

/// A built-in extension `name` with one model of `files` (path, sha digit,
/// size) in a required `--model` component and an optional `extra` one.
fn builtin(name: &str, id: &str, files: &[(&str, u8, u64)]) -> String {
    let files: Vec<String> = files
        .iter()
        .map(|(path, n, size)| {
            format!(r#"{{"path":"{path}","sha256":"{}","size":{size}}}"#, sha(*n))
        })
        .collect();
    let source = format!(r#"{{"hf":"o/r","revision":"{REV}"}}"#);
    format!(
        r#"{{"name":"{name}","version":"1.0.0","models":[{{"id":"{id}","provider":"p","license":"mit","description":"d","components":[
          {{"role":"weights","option":"--model","install":"required","entry":".","source":{source}}},
          {{"role":"extra","option":"--extra","install":"optional","source":{source}}}]}}],
          "lock":{{"models":{{"{id}":{{"weights":{{"source":{source},"files":[{}]}},
          "extra":{{"source":{source},"files":[{{"path":"x.bin","sha256":"{}","size":5}}]}}}}}}}}}}"#,
        files.join(","),
        sha(9)
    )
}

/// The child process's root, set by its parent.
const CHILD: &str = "GUFO_EXTENSION_MANAGER_TEST_ROOT";

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    /// In the child, the fixture of `test`, whose temporary root is `name`.
    /// In this process, `None` once `test` passed in a child whose
    /// `GUFO_MODELS_DIR` and `GUFO_EXTENSIONS_DIR` lie in that root.
    fn new(name: &str, test: &str) -> Option<Self> {
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            assert_eq!(fs::env("GUFO_MODELS_DIR"), Some(root.join("models").into()));
            return Some(Fixture { root });
        }
        let root = fs::scratch(name);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("model::tests::{test}")])
            .env(CHILD, &root)
            .env("GUFO_MODELS_DIR", root.join("models"))
            .env("GUFO_EXTENSIONS_DIR", root.join("extensions"))
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{test} failed in its child process:\n{report}");
        assert!(report.contains("1 passed"), "{test} did not run:\n{report}");
        None
    }

    fn store(&self) -> PathBuf {
        self.root.join("models")
    }
}

fn run_with(host: &mut Script, config: &Config, args: &[&str]) -> i32 {
    let args: Vec<&[u8]> = args.iter().map(|a| a.as_bytes()).collect();
    run(host, config, &args).unwrap()
}

fn message(result: crate::error::Result<impl std::fmt::Debug>) -> String {
    match result {
        Err(Error::Message(text)) => String::from_utf8(text).unwrap(),
        other => panic!("{other:?}"),
    }
}

fn parse_one(text: &str) -> crate::error::Result<Vec<catalog::Model>> {
    let entry = parse(text.as_bytes()).unwrap();
    let empty = catalog::empty();
    let lock = entry.get("lock").and_then(|l| l.get("models")).unwrap_or(&empty);
    catalog::parse_models(entry.get("models").unwrap(), lock, "e", "1")
}

#[test]
fn catalog_validation_messages() {
    let good = builtin("e", "m", &[("a.bin", 1, 3)]);
    assert_eq!(parse_one(&good).unwrap()[0].components[0].files[0].size, 3);
    for (token, expected) in [
        ("9007199254740993", Some(9007199254740993)),
        ("18446744073709551615", Some(u64::MAX)),
        ("18446744073709551616", None),
        ("9007199254740993.1", None),
        ("3.0000000000000001", None),
        ("184467440737095516150e-1", Some(u64::MAX)),
        ("0.3e1", Some(3)),
        ("-0.00", Some(0)),
    ] {
        let input = good.replace(r#""size":3"#, &format!(r#""size":{token}"#));
        assert_eq!(
            parse_one(&input).ok().map(|m| m[0].components[0].files[0].size),
            expected,
            "{token}"
        );
    }
    for (from, to, expected) in [
        (r#""id":"m""#, r#""id":"M""#, "invalid model id 'M'"),
        (r#""id":"m""#, r#""id":"a..b""#, "invalid model id 'a..b'"),
        (r#""provider":"p""#, r#""provider":"""#, "model m: missing provider"),
        (r#""role":"weights""#, r#""role":"9""#, "model m: invalid component role '9'"),
        (
            r#""option":"--extra""#,
            r#""option":"x""#,
            "model m: component extra: invalid option 'x'",
        ),
        (
            r#""install":"optional""#,
            r#""install":"x""#,
            "model m: install must be required, default or optional",
        ),
        (
            r#""install":"required""#,
            r#""install":"default""#,
            "model m: the --model component must be required",
        ),
        (
            r#""option":"--extra","install":"optional""#,
            r#""option":"--model","install":"required""#,
            "model m: exactly one component must fill --model",
        ),
        (r#""role":"extra""#, r#""role":"weights""#, "model m: duplicate component weights"),
        (
            r#""entry":".""#,
            r#""entry":"b.bin""#,
            "model m: component weights: entry b.bin is not one of its files",
        ),
        (r#""size":3"#, r#""size":-1"#, "model m: component weights: a.bin has no size"),
        (r#""size":3"#, r#""size":"3""#, "model m: component weights: a.bin has no size"),
        (
            r#""path":"a.bin""#,
            r#""path":"../a""#,
            "model m: component weights: unsafe file path '../a'",
        ),
    ] {
        let text = good.replacen(from, to, 1);
        assert_eq!(message(parse_one(&text)), expected, "{to}");
    }
    let stale = good.replacen(
        r#""files":[{"path":"a.bin""#,
        r#""include":["a"],"files":[{"path":"a.bin""#,
        1,
    );
    assert_eq!(
        message(parse_one(&stale)),
        "model m: component weights: models.lock.json is stale; run tools/models/lock.py"
    );
    let unlocked = good.replacen(r#""m":{"weights""#, r#""m":{"other""#, 1);
    assert_eq!(
        message(parse_one(&unlocked)),
        "model m: component weights: not in models.lock.json; run tools/models/lock.py"
    );
    let several =
        builtin("e", "m", &[("a.bin", 1, 3), ("b.bin", 2, 3)]).replacen(r#""entry":".","#, "", 1);
    assert!(
        message(parse_one(&several))
            .ends_with("several files: name the entry, or \".\" for the model directory")
    );
    let clash = builtin("e", "m", &[("x.bin", 1, 3)]);
    assert_eq!(message(parse_one(&clash)), "model m: two files at x.bin");
    let entry = parse(br#"{"models":{}}"#).unwrap();
    let models = catalog::parse_models(entry.get("models").unwrap(), &catalog::empty(), "e", "1");
    assert_eq!(message(models), "models must be an array");
}

#[test]
fn catalog_load_orders_sources_and_problems() {
    let Some(fixture) = Fixture::new("model-catalog", "catalog_load_orders_sources_and_problems")
    else {
        return;
    };
    let builtins = format!(
        "[{},{},{}]",
        builtin("b", "shared", &[("a.bin", 1, 3)]),
        builtin("a", "shared", &[("a.bin", 1, 3)]),
        builtin("c", "own", &[("a.bin", 1, 3)])
    );
    let extensions = fixture.root.join("extensions");
    std::fs::create_dir_all(extensions.join("c/source")).unwrap();
    std::fs::write(
        extensions.join("installed.json"),
        r#"{"schema":1,"extensions":[{"name":"c","version":"2.0.0"}]}"#,
    )
    .unwrap();
    std::fs::write(extensions.join("c/source/extension.json"), r#"{"name":"c","models":[]}"#)
        .unwrap();
    let mut host = Script::default();
    let catalog = catalog::load(&mut host, &config(&builtins), false).unwrap();
    let ids: Vec<(&str, &str, &str)> = catalog
        .models
        .iter()
        .map(|m| (m.id.as_str(), m.extension.as_str(), m.extension_status))
        .collect();
    // rusty-gufo: the extension store is not read, so the installed c does
    // not replace the built-in one, and a broken store is no problem.
    let built_in = [("own", "c", "built-in"), ("shared", "b", "built-in")];
    assert_eq!(ids, built_in, "the installed c is ignored");
    assert_eq!(catalog.problems, [b"a: model shared is already provided by b".to_vec()]);
    std::fs::write(extensions.join("installed.json"), "{").unwrap();
    let catalog = catalog::load(&mut host, &config(&builtins), false).unwrap();
    assert_eq!(catalog.models.len(), 2);
    assert_eq!(catalog.problems.len(), 1);
    assert!(host.calls.is_empty());
    assert!(
        catalog::load(&mut host, &config("{"), false).is_err(),
        "the built-in catalog must parse"
    );
}

#[test]
fn safe_relative_paths() {
    for (path, safe) in [
        ("a", true),
        ("a/b.c", true),
        ("..a", true),
        ("", false),
        ("/a", false),
        ("a/", false),
        ("a//b", false),
        ("./a", false),
        ("a/..", false),
        ("a\\b", false),
        ("c:a", false),
        ("a\0", false),
    ] {
        assert_eq!(safe_relative_path(path.as_bytes()), safe, "{path:?}");
    }
}

#[test]
fn source_matches_and_blob_ids() {
    use super::source::{git_blob_id, matches};
    assert!(matches("*.md", "README.md") && matches("*.md", "docs/a.md"));
    assert!(!matches("*.md", "docs/a.mdx") && !matches("d*", "docs/a.md"));
    assert!(matches("docs/*", "docs/a.md") && !matches("docs/*", "docs/x/a.md"));
    assert!(matches("", "") && !matches("", "a") && matches("*", ""));
    assert_eq!(git_blob_id(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
    assert_eq!(git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
}

fn resolved(components: &str) -> String {
    format!(
        r#"{{"id":"pkg","license":"apache-2.0","description":"D","provider":"loom","extension":"loom","extension_version":"0.2.0","components":[{components}]}}"#
    )
}

fn package(entry: &str, include: &str) -> String {
    format!(
        r#"{{"role":"model","option":"--model","repo":"o/pkg","revision":"{REV}","entry":"{entry}","include":[{include}],"exclude":["*.md"]}}"#
    )
}

#[test]
fn resolve_pins_lfs_and_git_files() {
    let Some(fixture) = Fixture::new("model-resolve", "resolve_pins_lfs_and_git_files") else {
        return;
    };
    let store = fixture.store();
    let mut host = Script::default();
    let tree = format!(
        r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}},{{"type":"file","path":"c.json","size":6,"oid":"ce013625030ba8dba906f756967f9e9ca394464a"}},{{"type":"file","path":"R.md","size":1}},{{"type":"directory","path":"d"}}]"#,
        sha(1)
    );
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.hub.insert(format!("o/pkg/{REV}/c.json").into_bytes(), b"hello\n".to_vec());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    let model = source::resolve(&mut host, b"o/pkg", &store).unwrap();
    let files: Vec<(&str, u64)> =
        model.components[0].files.iter().map(|f| (f.path.as_str(), f.size)).collect();
    assert_eq!(files, [("w.bin", 4), ("c.json", 6)]);
    let digest = &model.components[0].files[1].sha256;
    assert_eq!(std::fs::read(store::blob_path(&store, digest)).unwrap(), b"hello\n");
    assert_eq!((model.extension_status, model.license.as_str()), ("built-in", "apache-2.0"));
    for (components, expected) in [
        (package("../x", ""), "o/pkg: invalid component model"),
        (package(".", "").replace(REV, "x"), "o/pkg: invalid component model"),
        (package(".", r#""w.bin","gone""#), "o/pkg@01234567 lacks files the package names"),
        (
            package(".", "").replace("--model", "--other"),
            "o/pkg must resolve to exactly one --model component",
        ),
    ] {
        host.resolved.insert(b"o/pkg".to_vec(), resolved(&components).into_bytes());
        assert_eq!(message(source::resolve(&mut host, b"o/pkg", &store)), expected);
    }
    host.resolved.insert(
        b"o/pkg".to_vec(),
        resolved(&package(".", "")).replace(r#""pkg""#, r#""P""#).into_bytes(),
    );
    assert_eq!(
        message(source::resolve(&mut host, b"o/pkg", &store)),
        "o/pkg resolved to an invalid ID 'P'"
    );
    host.hub.insert(format!("o/pkg/{REV}/c.json").into_bytes(), b"hellO\n".to_vec());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    assert_eq!(
        message(source::resolve(&mut host, b"o/pkg", &store)),
        "o/pkg: c.json does not match its Git object ID"
    );
    assert_eq!(
        message(source::resolve(&mut host, b"no-slash", &store)),
        "no extension resolves no-slash"
    );
}

fn installed_model(id: &str, files: &[(&str, u8)]) -> Installed {
    let files = files
        .iter()
        .map(|(path, n)| catalog::File { path: path.to_string(), size: 1, sha256: sha(*n) })
        .collect();
    let component = catalog::Component {
        role: "weights".into(),
        option: "--model".into(),
        entry: "a/b".into(),
        files,
        ..Default::default()
    };
    Installed { id: id.into(), components: vec![component], ..Default::default() }
}

#[test]
fn store_round_trip_and_checks() {
    let Some(fixture) = Fixture::new("model-store", "store_round_trip_and_checks") else {
        return;
    };
    let store = fixture.store();
    let mut model = installed_model("m", &[("a/b", 1)]);
    model.source = "o/m".into();
    store::write(&store, &[model.clone(), installed_model("n", &[])]).unwrap();
    let text = std::fs::read_to_string(store.join("installed.json")).unwrap();
    assert!(text.starts_with(r#"{"schema":1,"models":[{"id":"m","extension":"","extension_version":"","source":"o/m","components":[{"role":"weights","option":"--model","repo":"","revision":"","entry":"a/b","files":[{"path":"a/b","size":1,"#));
    assert!(text.ends_with("}\n"));
    assert_eq!(store::read(&store).unwrap(), [model.clone(), installed_model("n", &[])]);
    model.components[0].files[0].size = u64::MAX - 2;
    store::write(&store, &[model.clone()]).unwrap();
    assert_eq!(store::read(&store).unwrap(), [model]);
    let path = store.join("installed.json");
    for (text, expected) in [
        (r#"{"schema":2}"#, ": unsupported schema"),
        (r#"{"schema":1,"models":[{"id":"../x"}]}"#, ": invalid model id"),
    ] {
        std::fs::write(&path, text).unwrap();
        assert_eq!(message(store::read(&store)), format!("{}{expected}", path.display()));
    }
    // rusty-gufo: with an entry, paths and digests, which read checks.
    let files = format!(
        r#"[{{"path":"a","sha256":"{}","size":-5}},{{"path":"b","sha256":"{}","size":1e30}}]"#,
        sha(1),
        sha(2)
    );
    let text = format!(
        r#"{{"schema":1,"models":[{{"id":"m","components":[{{"entry":".","files":{files}}}]}}]}}"#
    );
    std::fs::write(&path, text).unwrap();
    let sizes: Vec<u64> =
        store::read(&store).unwrap()[0].components[0].files.iter().map(|f| f.size).collect();
    assert_eq!(sizes, [0, u64::MAX], "difference (a): sizes saturate");
    let entry = store::entry_path(&store, "m", &installed_model("m", &[]).components[0]);
    assert_eq!(entry, store.join("m").join("a").join("b"));
}

#[test]
fn materialize_links_then_clones_then_copies() {
    let Some(fixture) =
        Fixture::new("model-materialize", "materialize_links_then_clones_then_copies")
    else {
        return;
    };
    let store = fixture.store();
    std::fs::create_dir_all(store.join("blobs")).unwrap();
    for n in [1, 2] {
        std::fs::write(store::blob_path(&store, &sha(n)), blob(&sha(n))).unwrap();
    }
    let model = installed_model("m", &[("a/b", 1), ("c", 2), ("c", 2)]);
    let mut host = Script::default();
    store::materialize(&mut host, &store, model, &mut Vec::new()).unwrap();
    assert_eq!(std::fs::read(store.join("m/a/b")).unwrap(), blob(&sha(1)));
    assert!(host.calls.is_empty(), "hard links need no clone");
    assert!(!store.join("_m.staging").exists());
    store::collect_garbage(&store, &[installed_model("m", &[("c", 2)])]);
    assert!(
        !store::blob_path(&store, &sha(1)).exists() && store::blob_path(&store, &sha(2)).exists()
    );
    // A missing blob cannot be linked, so the clone and then the copy run.
    let mut host = Script { reflinks: true, ..Script::default() };
    let missing = installed_model("x", &[("y", 7)]);
    assert!(store::materialize(&mut host, &store, missing, &mut Vec::new()).is_err());
    assert_eq!(host.names(), ["clone_file"]);
}

#[test]
fn failed_install_keeps_files_and_records_together() {
    let Some(fixture) = Fixture::new(
        "model-install-write-error",
        "failed_install_keeps_files_and_records_together",
    ) else {
        return;
    };
    let store = fixture.store();
    let old = config(&format!("[{}]", builtin("e", "m", &[("old.bin", 1, 3)])));
    let new = config(&format!("[{}]", builtin("e", "m", &[("new.bin", 2, 3)])));
    let mut host = Script::default();
    let temporary = store.join("installed.json.tmp");

    // Force a write failure after the new files have been linked.
    std::fs::create_dir_all(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &old, &["install", "m"]), 1);
    assert!(!store.join("m").exists());
    assert!(store::read(&store).unwrap().is_empty());

    std::fs::remove_dir(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &old, &["install", "m"]), 0);
    let installed = store::read(&store).unwrap();

    // A file cannot also be a directory. Staging must fail before recording it.
    let bad = config(&format!("[{}]", builtin("e", "m", &[("a", 2, 3), ("a/b", 3, 3)])));
    assert_eq!(run_with(&mut host, &bad, &["install", "m"]), 1);
    assert_eq!(store::read(&store).unwrap(), installed);

    std::fs::create_dir(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &new, &["install", "m"]), 1);
    assert_eq!(store::read(&store).unwrap(), installed);
    assert!(!store.join("m/new.bin").exists());
    assert_eq!(std::fs::read(store.join("m/old.bin")).unwrap(), blob(&sha(1)));

    // A leftover backup may be the only copy after a rollback failure.
    std::fs::remove_dir(&temporary).unwrap();
    let backup = store.join(".m.previous");
    std::fs::create_dir(&backup).unwrap();
    assert_eq!(run_with(&mut host, &new, &["install", "m"]), 1);
    assert_eq!(run_with(&mut host, &new, &["clean", "--delete"]), 0);
    std::fs::remove_dir(&backup).unwrap();
    assert_eq!(run_with(&mut host, &new, &["update", "m"]), 0);
    assert!(!backup.exists());
    assert_eq!(std::fs::read(store.join("m/new.bin")).unwrap(), blob(&sha(2)));
    assert!(!store.join("m/old.bin").exists());
    assert!(!store::blob_path(&store, &sha(1)).exists());
}

#[test]
fn connections_take_one_to_sixty_four() {
    let Some(fixture) = Fixture::new("model-connections", "connections_take_one_to_sixty_four")
    else {
        return;
    };
    let mut host = Script::default();
    for bad in ["0", "65", "1000x", "", "-1", "99999999999999999999"] {
        assert_eq!(run_with(&mut host, &config("[]"), &["update", "--connections", bad]), 2);
    }
    let err = host.err_text();
    assert_eq!(err.matches("for '--connections <N>': takes a number from 1 to 64\n").count(), 6);
    assert_eq!(run_with(&mut host, &config("[]"), &["update", "--connections", "064"]), 0);
    drop(fixture);
}

/// rusty-gufo: a model named by an option of its own.
#[test]
fn install_names_the_models_own_option() {
    let Some(fixture) = Fixture::new("model-option", "install_names_the_models_own_option") else {
        return;
    };
    let builtins = format!("[{}]", builtin("e", "m", &[("a.bin", 1, 3)]))
        .replace("--model", "--diarization-model");
    let with = config(&builtins);
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["install", "m"]), 0);
    let path = fixture.store().join("m").display().to_string();
    let out = host.out_text();
    assert!(
        out.ends_with(&format!("Installed m in {path}\nUse it with --diarization-model m\n")),
        "{out}"
    );
    assert_eq!(run_with(&mut Script::default(), &with, &["update"]), 0);
}

#[test]
fn install_update_remove_verify() {
    let Some(fixture) = Fixture::new("model-commands", "install_update_remove_verify") else {
        return;
    };
    let store = fixture.store();
    let builtins = format!("[{}]", builtin("e", "m", &[("a.bin", 1, 3)]));
    let with = config(&builtins);
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["install", "m", "--connections", "3"]), 0);
    let blobs: Vec<&str> = host.fetched.iter().map(|i| i.path.as_str()).collect();
    assert_eq!(blobs, ["a.bin"]);
    let out = host.out_text();
    assert!(out.starts_with("Installing m from e 1.0.0, license mit: weights (0 MB)\n"), "{out}");
    assert!(out.contains(&format!(
        "Installed m in {}\nUse it with --model m\n",
        store.join("m").display()
    )));
    assert!(host.calls.contains(&"fetch_models 3".to_string()));
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["update"]), 0);
    assert_eq!(host.out_text(), "m is up to date\n");
    // A component the extension no longer pins moves the model.
    let moved = format!("[{}]", builtin("e", "m", &[("a.bin", 2, 3)]));
    let mut host = Script::default();
    assert_eq!(
        run_with(
            &mut host,
            &Config { builtin_models: moved.into_bytes(), ..with.clone() },
            &["update", "M"]
        ),
        1
    );
    assert_eq!(host.err_text(), "Error: model M is not installed\n");
    // The scripted blobs do not match the lock's sizes.
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["verify", "m"]), 1);
    assert_eq!(
        host.out_text(),
        "m: a.bin: wrong size\nRun gufo model install <ID> again to repair a model.\n"
    );
    assert!(!store::blob_path(&store, &sha(1)).exists(), "the damaged blob goes");
    std::fs::remove_file(store.join("m/a.bin")).unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["verify"]), 1);
    assert!(host.out_text().starts_with("m: a.bin: missing\n"));
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &config("[]"), &["update"]), 1);
    assert_eq!(
        host.err_text(),
        "m: no loaded extension offers it any more (e 1.0.0); keeping the installed files\n"
    );
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    std::fs::write(store.join("downloads").join(sha(9) + ".part"), b"x").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 0);
    assert!(host.out_text().starts_with("Removed m. Running gufo processes"));
    assert!(!store.join("downloads").join(sha(9) + ".part").exists());
    std::fs::write(store.join("downloads").join(sha(9) + ".progress"), b"x").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 0);
    assert_eq!(host.out_text(), "Removed the partial download of m\n");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 1);
    assert_eq!(host.err_text(), "Error: model m is not installed\n");
}

#[test]
fn clean_lists_then_deletes() {
    let Some(fixture) = Fixture::new("model-clean", "clean_lists_then_deletes") else {
        return;
    };
    let store = fixture.store();
    let builtins = format!(
        "[{},{}]",
        builtin("e", "m", &[("a.bin", 1, 3)]),
        builtin("f", "n", &[("b.bin", 2, 3)])
    );
    let with = config(&builtins);
    for id in ["m", "n"] {
        assert_eq!(run_with(&mut Script::default(), &with, &["install", id]), 0);
    }
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
    std::fs::write(store.join("m/stale.bin"), b"xy").unwrap();
    std::fs::create_dir_all(store.join("old/sub")).unwrap();
    std::fs::write(store.join("my.gguf"), b"mine").unwrap();
    std::fs::create_dir_all(store.join("m.staging")).unwrap();
    std::fs::write(store.join(".sync.lock"), b"").unwrap();
    std::fs::write(store::blob_path(&store, &sha(7)), b"seven").unwrap();
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    for n in [8, 9] {
        std::fs::write(store.join("downloads").join(sha(n) + ".part"), b"p").unwrap();
    }
    let report = |model: &str| {
        format!(
            "blobs/{}  0 MB  no kept model lists it\n\
             downloads/{}.part  0 MB  no kept model pins it\n\
             m.staging  directory  left by an interrupted install\n\
             {model}\
             my.gguf  0 MB  not in installed.json; delete it yourself\n\
             old  directory  not in installed.json; delete it yourself\n",
            sha(7),
            sha(8)
        )
    };
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean"]), 0);
    let out = host.out_text();
    assert!(out.starts_with(&report("m/stale.bin  0 MB  not part of a kept model\n")), "{out}");
    assert!(out.contains("\n4 entries, 0 MB can be deleted from "), "{out}");
    assert!(out.ends_with("Run it again with --delete to delete them.\n"), "{out}");
    // The stray file goes with the model that holds it.
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n"]), 0);
    let out = host.out_text();
    assert!(out.starts_with(&report("m/  0 MB  installed, not kept\n")), "{out}");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "z", "--delete"]), 1);
    assert_eq!(
        host.err_text(),
        "Error: model z is neither installed nor offered by an extension\n"
    );
    assert!(store.join("m.staging").exists(), "a bad name deletes nothing");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n", "--delete"]), 0);
    let out = host.out_text();
    assert!(
        out.ends_with(
            "Deleted 4 entries, 0 MB. Running gufo processes keep open files until they exit.\n\
             Left 2 other entries; delete them yourself.\n"
        ),
        "{out}"
    );
    let ids: Vec<String> = store::read(&store).unwrap().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["n"]);
    assert!(!store.join("m").exists() && !store::blob_path(&store, &sha(1)).exists());
    assert!(store::blob_path(&store, &sha(2)).exists() && store.join("n/b.bin").exists());
    assert!(store.join(".sync.lock").exists(), "hidden entries stay");
    assert!(store.join("my.gguf").exists() && store.join("old/sub").exists(), "unknown ones too");
    assert!(store.join("downloads").join(sha(9) + ".part").exists(), "n pins it");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n", "--delete"]), 0);
    assert_eq!(host.out_text(), "Nothing to delete\nLeft 2 other entries; delete them yourself.\n");
    std::fs::remove_file(store.join("my.gguf")).unwrap();
    std::fs::remove_dir_all(store.join("old")).unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
}

#[test]
fn clean_keeps_repository_downloads_and_linked_models() {
    let Some(fixture) =
        Fixture::new("model-clean-source", "clean_keeps_repository_downloads_and_linked_models")
    else {
        return;
    };
    let store = fixture.store();
    let mut model = installed_model("s", &[("w", 3)]);
    model.source = "o/s".into();
    model.components[0].entry = ".".into();
    store::write(&store, &[model]).unwrap();
    // The model directory moved to another disk, linked back.
    let disk = fixture.root.join("disk");
    std::fs::create_dir_all(&disk).unwrap();
    std::fs::write(disk.join("w"), b"abc").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&disk, store.join("s")).unwrap();
    #[cfg(not(unix))]
    std::fs::create_dir_all(store.join("s")).unwrap();
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    // An update of o/s downloads files its record does not list yet.
    std::fs::write(store.join("downloads").join(sha(8) + ".part"), b"p").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &config("[]"), &["clean", "--keep", "o/s", "--delete"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
    assert_eq!(std::fs::read(store.join("s/w")).unwrap(), b"abc");
    assert!(store.join("downloads").join(sha(8) + ".part").exists());
}

#[cfg(unix)]
#[test]
fn clean_reports_what_it_cannot_delete() {
    use std::os::unix::fs::PermissionsExt;
    let Some(fixture) = Fixture::new("model-clean-fail", "clean_reports_what_it_cannot_delete")
    else {
        return;
    };
    let store = fixture.store();
    let locked = store.join("x.staging/locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::write(locked.join("f"), b"f").unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
    // Root ignores the mode; there is nothing to test then.
    let root = std::fs::write(locked.join("probe"), b"").is_ok();
    let mut host = Script::default();
    let status = run_with(&mut host, &config("[]"), &["clean", "--delete"]);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    if root {
        return;
    }
    assert_eq!(status, 1);
    assert!(host.err_text().starts_with("Error: cannot remove "), "{}", host.err_text());
    assert_eq!(
        host.out_text(),
        "Deleted 0 entries, 0 MB. Running gufo processes keep open files until they exit.\n"
    );
}

#[test]
fn update_of_resolved_models() {
    let Some(fixture) = Fixture::new("model-update-resolved", "update_of_resolved_models") else {
        return;
    };
    let store = fixture.store();
    let tree =
        format!(r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}}]"#, sha(1));
    let mut host = Script { sources: vec![("o".into(), "loom".into())], ..Script::default() };
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    let config = config("[]");
    assert_eq!(run_with(&mut host, &config, &["install", "o/pkg"]), 0);
    assert!(host.out_text().starts_with("Resolving o/pkg\nInstalling o/pkg (loom 0.2.0, license apache-2.0): model o/pkg@01234567 (0 MB)\n"));
    assert_eq!(run_with(&mut host, &config, &["install", "o/pkg", "--component", "x"]), 1);
    assert!(host.err_text().ends_with(
        "Error: --component applies to declared models; a resolved model installs every component\n"
    ));
    // The source now names another ID: the old record goes.
    host.resolved.insert(
        b"o/pkg".to_vec(),
        resolved(&package(".", "")).replace(r#""pkg""#, r#""pkg2""#).into_bytes(),
    );
    let tree =
        format!(r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}}]"#, sha(2));
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.out.clear();
    assert_eq!(run_with(&mut host, &config, &["update", "O/PKG"]), 0);
    assert_eq!(host.out_text(), "Updating o/pkg\nUpdated o/pkg\n");
    let ids: Vec<String> = store::read(&store).unwrap().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["pkg2"]);
    assert!(!store.join("pkg").exists());
    // An unresolvable source keeps its files with status 1.
    host.resolved.clear();
    host.err.clear();
    assert_eq!(run_with(&mut host, &config, &["update"]), 1);
    assert_eq!(
        host.err_text(),
        "o/pkg: no extension resolves o/pkg; keeping the installed files\n"
    );
}

#[test]
fn list_widths_and_json() {
    let Some(fixture) = Fixture::new("model-list", "list_widths_and_json") else {
        return;
    };
    let builtins = format!(
        "[{}]",
        builtin("extension-name", "a-long-model-id", &[("a.bin", 1, 2_500_000_000)])
    );
    let mut host = Script {
        sources: vec![("z".into(), "zz".into()), ("o".into(), "loom".into())],
        ..Script::default()
    };
    assert_eq!(run_with(&mut host, &config(&builtins), &["list"]), 0);
    let store = fixture.store();
    let expected = format!(
        "Models (installed in {}):\n  ID               EXTENSION       SIZE      STATUS     DESCRIPTION\n  a-long-model-id  extension-name  2.5 GB    available  d\n\nAny loom model installs by its repository: gufo model install o/<NAME>\n(https://huggingface.co/o)\n\nAny zz model installs by its repository: gufo model install z/<NAME>\n(https://huggingface.co/z)\n",
        store.display()
    );
    assert_eq!(host.out_text(), expected);
    host.out.clear();
    assert_eq!(run_with(&mut host, &config(&builtins), &["list", "--json"]), 0);
    assert!(
        host.out_text().contains(r#""defaultBytes":2500000000,"components":[{"role":"weights""#)
    );
    assert_eq!(run_with(&mut host, &config(&builtins), &["list", "x"]), 2);
    assert_eq!(bytes(999_999_999), "1000 MB");
    assert_eq!(bytes(1_050_000_000), "1.1 GB");
    assert_eq!(bytes(0), "0 MB");
    let _ = Catalog::default();
    let _ = Path::new("");
}

// rusty-gufo's own checks.

#[test]
fn list_takes_no_registry() {
    let Some(fixture) = Fixture::new("model-no-registry", "list_takes_no_registry") else {
        return;
    };
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &config("[]"), &["list", "--registry"]), 2);
    assert!(host.err_text().starts_with("error: unexpected argument '--registry' found\n"));
    assert_eq!(run_with(&mut host, &config("[]"), &["--help"]), 0);
    assert!(!host.out_text().contains("registry"));
    assert!(!fixture.store().exists(), "a refused command makes no store");
}

#[test]
fn installed_files_stay_in_the_store() {
    let Some(fixture) = Fixture::new("model-store-paths", "installed_files_stay_in_the_store")
    else {
        return;
    };
    let store = fixture.store();
    let path = store.join("installed.json");
    let mut entry = installed_model("m", &[("a/b", 1)]);
    entry.components[0].entry = ".".into();
    store::write(&store, std::slice::from_ref(&entry)).unwrap();
    assert_eq!(store::read(&store).unwrap(), [entry.clone()]);
    for (field, value) in [("path", "../x"), ("path", "/x"), ("sha256", "../../x"), ("entry", "")] {
        let mut model = entry.clone();
        let component = &mut model.components[0];
        match field {
            "path" => component.files[0].path = value.into(),
            "sha256" => component.files[0].sha256 = value.into(),
            _ => component.entry = value.into(),
        }
        store::write(&store, &[model]).unwrap();
        let expected = format!("{}: invalid file of model m", path.display());
        assert_eq!(message(store::read(&store)), expected, "{field} {value}");
    }
}

#[test]
fn sources_name_repositories_and_digests() {
    let Some(fixture) =
        Fixture::new("model-source-checks", "sources_name_repositories_and_digests")
    else {
        return;
    };
    let store = fixture.store();
    let mut host = Script::default();
    let oid = "../../../../../../../../../../../../../../../../../../../../../x";
    assert_eq!(oid.len(), 64);
    let tree = format!(r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{oid}"}}}}]"#);
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    assert_eq!(
        message(source::resolve(&mut host, b"o/pkg", &store)),
        "o/pkg: no SHA-256 for w.bin"
    );
    for repo in ["o/pkg/x", "o/../pkg", "/pkg"] {
        let components =
            package(".", "").replace(r#""repo":"o/pkg""#, &format!(r#""repo":"{repo}""#));
        host.resolved.insert(b"o/pkg".to_vec(), resolved(&components).into_bytes());
        assert_eq!(
            message(source::resolve(&mut host, b"o/pkg", &store)),
            "o/pkg: invalid component model",
            "{repo}"
        );
    }
    assert!(!store.exists(), "nothing was written");
}
