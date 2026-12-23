"""Selection invariants; these tests never load weights or start Gufo."""

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cluster
import impact


HERE = Path(__file__).resolve().parent


class RegistryTest(unittest.TestCase):
    def test_every_sdk_suite_has_a_dispatch_entry(self):
        import ast
        import suites
        tables = [{key.value for key in node.keys if isinstance(key, ast.Constant)}
                  for node in ast.walk(ast.parse((HERE / "openai_sdk.py").read_text()))
                  if isinstance(node, ast.Dict)]
        dispatch = max(tables, key=len)
        # `tools` dispatches as native-tools plus auto-tools.
        self.assertEqual(set(suites.SDK_SUITES) - dispatch, {"tools"})
        self.assertLessEqual({"native-tools", "auto-tools"}, dispatch)
        self.assertLessEqual(set(suites.INCLUDED_IN) | set(suites.INCLUDED_IN.values()) | set(suites.MIN_CONTEXT)
                             | set(suites.NEEDS_CACHE_RAM) | set(suites.NOT_IN_ALL) | set(suites.VISION),
                             set(suites.SUITES))


class ImpactTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((HERE / "impact.json").read_text())

    def test_registry_must_be_complete(self):
        names = impact.suite_names(HERE / "suites.py")
        impact.validate(self.manifest, names)
        with self.assertRaises(ValueError):
            impact.validate(self.manifest, [*names, "new-suite"])

    def test_private_continuation_overrides_runtime_scope(self):
        result = impact.plan(self.manifest, ["src/families/qwen/qwen4exp_engine/src/snapshot.rs"])
        self.assertEqual(result["paths"][0]["rules"], ["qwen4exp-continuation"])
        self.assertEqual({row["profile"] for row in result["selected"]},
                         {"flash-next-q4/off", "flash-next-q4/dflash2",
                          "qwen4-35b-a3b-q4/off", "qwen4-35b-a3b-q4/mtp",
                          "qwen4-35b-a3b-q4/dflash2"})
        names = {row["suite"] for row in result["selected"]}
        self.assertLessEqual({"cache", "long-context", "cache-edits", "discovery", "state-edges"}, names)

    def test_shared_qwen_is_not_private_qwen27(self):
        result = impact.plan(self.manifest, ["src/core/src/qwen_tokenizer.rs"])
        profiles = {row["profile"] for row in result["selected"]}
        self.assertIn("flash-next-q4/dflash2", profiles)
        self.assertIn("qwen27-q8/dflash2", profiles)
        self.assertNotIn("deepseek4/off", profiles)
        self.assertTrue(result["obligations"])

    def test_multiple_changes_preserve_independent_reasons(self):
        result = impact.plan(self.manifest, ["src/families/qwen/qwen4exp_engine/src/engine/mod.rs",
                                             "src/models/deepseek_v4_flash/src/engine.rs"])
        for row in result["selected"]:
            if row["profile"].startswith(("flash-next", "qwen4-35b-a3b")):
                self.assertTrue(all("qwen4exp_engine" in reason["path"] for reason in row["reasons"]))

    def test_unknown_paths_expand_and_deferred_are_visible(self):
        result = impact.plan(self.manifest, ["src/new_component.rs"], ["flash-next-q4"])
        self.assertEqual(result["paths"][0]["rules"], ["fallback"])
        self.assertTrue(result["selected"])
        self.assertTrue(result["out_of_scope"])
        self.assertIn("cache-pressure", {row["suite"] for row in result["deferred"]})
        self.assertNotIn("cache-pressure", {row["suite"] for row in result["selected"]})
        self.assertEqual(result["timing_qualification"], "not performed; candidate correctness only")

    def test_docs_select_nothing_but_graph_changes_expand(self):
        self.assertFalse(impact.plan(self.manifest, ["docs/SERVER.md"])["groups"])
        self.assertTrue(impact.plan(self.manifest, ["tests/functional/impact.json"])["groups"])

    def test_deleted_and_renamed_paths_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args], stderr=subprocess.DEVNULL)
            git("init")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test")
            (root / "old.cpp").write_text("old\n")
            (root / "deleted.cpp").write_text("deleted\n")
            git("add", ".")
            git("commit", "-m", "initial")
            base = git("rev-parse", "HEAD").decode().strip()
            (root / "old.cpp").rename(root / "new.cpp")
            (root / "deleted.cpp").unlink()
            git("add", "-A")
            git("commit", "-m", "rename and delete")
            self.assertEqual(set(impact.changed_paths(root, base, "HEAD")),
                             {"old.cpp", "new.cpp", "deleted.cpp"})

    def test_bad_tags_and_profile_filters_are_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad["rules"][0]["affects"] = ["typo"]
        with self.assertRaises(ValueError):
            impact.validate(bad, impact.suite_names(HERE / "suites.py"))
        with self.assertRaises(ValueError):
            impact.plan(self.manifest, [], ["typo"])

    def test_profile_filter_keeps_one_mode(self):
        paths = ["src/families/qwen/qwen4exp_engine/src/engine/mod.rs"]
        plan = impact.plan(self.manifest, paths, ["flash-next-q4/dflash2"])
        self.assertTrue(plan["groups"])
        self.assertEqual({group["profile"] for group in plan["groups"]}, {"flash-next-q4/dflash2"})
        self.assertIn("flash-next-q4/off", {row["profile"] for row in plan["out_of_scope"]})
        with self.assertRaises(ValueError):
            impact.plan(self.manifest, paths, ["flash-next-q4/typo"])

    def test_pr_tier_defers_release_suites_unless_escalated(self):
        dflash2 = ["flash-next-q4/dflash2"]
        full = impact.plan(self.manifest, ["src/serving/src/openai_chat/mod.rs"], dflash2)
        pr = impact.plan(self.manifest, ["src/serving/src/openai_chat/mod.rs"], dflash2, "pr")
        self.assertEqual((full["tier"], pr["tier"]), ("full", "pr"))
        self.assertFalse(full["release_only"])
        deferred = {row["suite"] for row in pr["release_only"]}
        self.assertLessEqual({"cache-stalls", "cache-depth", "reasoning-budget"}, deferred)
        self.assertEqual({group["configuration"] for group in pr["groups"]}, {"standard"})
        self.assertEqual({row["suite"] for row in full["selected"]},
                         deferred | {row["suite"] for row in pr["selected"]})
        # Cache code escalates the deep cache suites; model kernels escalate depth only.
        cache = impact.plan(self.manifest, ["src/runtime/cache/src/ledger.rs"], dflash2, "pr")
        self.assertNotIn("cache-stalls", {row["suite"] for row in cache["release_only"]})
        stalls = next(row for row in cache["selected"] if row["suite"] == "cache-stalls")
        self.assertEqual(stalls["escalated_by"], ["src/runtime/cache/src/ledger.rs"])
        kernel = impact.plan(self.manifest, ["src/families/qwen/qwen4exp_engine/src/engine/mod.rs"],
                             dflash2, "pr")
        names = {row["suite"] for row in kernel["selected"]}
        self.assertIn("cache-depth", names)
        self.assertNotIn("cache-stalls", names)
        # Editing a release suite runs it.
        own = impact.plan(self.manifest, ["tests/functional/cache_stalls.py"], dflash2, "pr")
        self.assertIn("cache-stalls", {row["suite"] for row in own["selected"]})
        with self.assertRaises(ValueError):
            impact.plan(self.manifest, [], dflash2, "nightly")
        broken = copy.deepcopy(self.manifest)
        broken["suites"]["discovery"]["escalate"] = ["src/**"]
        with self.assertRaises(ValueError):
            impact.validate(broken, impact.suite_names(HERE / "suites.py"))

    def test_executor_serves_each_model_from_its_layout(self):
        group = {"profile": "qwen4-35b-a3b-q4/dflash2", "configuration": "standard",
                 "suites": ["discovery"], "settings": {"context": 32768, "sessions": 2}}
        args = cluster.command(group, Path("/binary"), Path("/weights"), Path("/out"))
        served = args[args.index("--") + 1:]
        self.assertEqual(served[:4], ["/binary", "serve", "llm", "--model"])
        self.assertEqual(served[4], "/weights/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
        self.assertIn("/weights/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf", served)
        self.assertEqual(args[args.index("--sampling-preset") + 1], "provider")
        with self.assertRaises(ValueError):
            cluster.command({**group, "profile": "qwen27-q4/dflash2"},
                            Path("/binary"), Path("/weights"), Path("/out"))

    def test_executor_limits_a_model_to_its_own_suites_and_settings(self):
        group = {"profile": "nemochonk-nano/mtp", "configuration": "cache-pressure",
                 "suites": ["cache-bridge", "conversation"],
                 "settings": self.manifest["configurations"]["cache-pressure"]}
        servers = cluster.servers(group, self.manifest)
        self.assertEqual([server["suites"] for server in servers], [["cache-bridge"]])
        self.assertEqual(cluster.servers({**group, "suites": ["conversation"]}, self.manifest), [])
        args = cluster.command(servers[0], Path("/binary"), Path("/weights"), Path("/out"))
        self.assertIn("--thinking-off-reasons", args[:args.index("--")])
        self.assertEqual(args[args.index("--cache-ram-bytes") + 1], str(1024**3))
        self.assertIn("/weights/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", args)
        with self.assertRaises(ValueError):
            cluster.command({**servers[0], "profile": "nemochonk-nano/dflash2"},
                            Path("/binary"), Path("/weights"), Path("/out"))

    def test_executor_reports_the_plan_tier(self):
        plan = impact.plan(self.manifest, ["src/serving/src/openai_chat/mod.rs"],
                           ["flash-next-q4/dflash2"], "pr")
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            output = Path(directory) / "results"
            with patch("cluster.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0)):
                self.assertEqual(cluster.execute(plan, Path("/binary"), Path("/weights"), output), 0)
            report = json.loads((output / "summary.json").read_text())
        self.assertEqual(report["tier"], "pr")
        self.assertTrue(report["release_only"])
        # Every tier runs the same transport rotation; the runner takes no tier.
        self.assertNotIn("--tier", report["groups"][0]["command"])

    def test_suites_reading_server_wide_cache_state_get_servers_of_their_own(self):
        # Gufo's devlab split: shared suites first, then one server per
        # isolated suite, then one per named pool.
        group = {"profile": "flash-next-q4/dflash2", "configuration": "standard",
                 "settings": self.manifest["configurations"]["standard"],
                 "suites": ["discovery", "image-count", "cache-edits", "tool-images",
                            "cache-growth", "logprobs"]}
        servers = cluster.servers(group, self.manifest)
        self.assertEqual([(server["server"], server["suites"]) for server in servers],
                         [(1, ["discovery", "logprobs"]), (2, ["image-count"]),
                          (3, ["tool-images"]), (4, ["cache-edits", "cache-growth"])])
        shared = {**group, "suites": ["discovery", "logprobs"]}
        self.assertEqual(cluster.servers(shared, self.manifest), [shared])
        plan = {"groups": [group], "deferred": [], "out_of_scope": [], "obligations": []}
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            output = Path(directory) / "results"
            with patch("cluster.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0)) as run:
                self.assertEqual(cluster.execute(plan, Path("/binary"), Path("/weights"), output), 0)
            self.assertEqual(run.call_count, 4)
            outputs = [args[args.index("--output") + 1] for (args,), _ in run.call_args_list]
        self.assertEqual([Path(path).name for path in outputs],
                         [f"flash-next-q4-dflash2-standard-{number}" for number in range(1, 5)])

    def test_executor_retains_failed_groups_and_runs_both_modes(self):
        plan = impact.plan(self.manifest, ["src/families/qwen/qwen4exp_engine/src/engine/mod.rs"], ["flash-next-q4"])
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            output = Path(directory) / "results"
            servers = [server for group in plan["groups"]
                       for server in cluster.servers(group, self.manifest)]
            codes = [subprocess.CompletedProcess([], 1)] + [
                subprocess.CompletedProcess([], 0) for _ in servers[1:]]
            with patch("cluster.subprocess.run", side_effect=codes) as run:
                self.assertEqual(cluster.execute(plan, Path("/binary"), Path("/weights"), output), 1)
            self.assertEqual(run.call_count, len(servers))
            report = json.loads((output / "summary.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual({row["profile"] for row in report["groups"]},
                             {"flash-next-q4/off", "flash-next-q4/dflash2"})
            for row in report["groups"]:
                args = row["command"]
                self.assertIn("--dflash-model" if row["profile"].endswith("/dflash2")
                              else "--mtp-model", args)
                self.assertIn("--mmproj", args)
                self.assertIn("--record-baseline", args)

    def test_executor_reports_failure_detail_and_removes_disk_caches(self):
        plan = impact.plan(self.manifest, ["src/families/qwen/qwen4exp_engine/src/engine/mod.rs"], ["flash-next-q4"])

        def fake_run(args, stdout, stderr):
            group = Path(args[args.index("--output") + 1])
            (group / "disk").mkdir(parents=True)
            (group / "disk" / "segment").write_bytes(b"x")
            (group / "report.json").write_text(json.dumps({"error": "server exited 1"}))
            (group / "server.log").write_text("Failed to open GGUF\n")
            (group / "stops.json").write_text(json.dumps(
                {"suites": {"stops": {"status": "failed", "error": "sync close"}}}))
            stdout.write("baseline failed\n")
            return subprocess.CompletedProcess(args, 1)

        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            output = Path(directory) / "results"
            with patch("cluster.subprocess.run", side_effect=fake_run):
                self.assertEqual(cluster.execute(plan, Path("/binary"), Path("/weights"), output), 1)
            self.assertEqual(list(output.rglob("disk")), [])
            row = json.loads((output / "summary.json").read_text())["groups"][0]
            self.assertEqual(row["error"], "server exited 1")
            self.assertEqual(row["failures"], {"stops": "sync close"})
            self.assertIn("baseline failed", row["log_tail"])
            self.assertNotIn("Failed to open GGUF", row["log_tail"])


if __name__ == "__main__":
    unittest.main()
