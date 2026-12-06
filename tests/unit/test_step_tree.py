import json
import tempfile
import unittest
from pathlib import Path

from autotrade.environment.artifacts import new_revision_id
from autotrade.environment.step_tree import StepTree
from tests.unit.support.fixtures_sandbox import write_artifact

NODE = {"epoch_id": "epoch_001", "run_id": "run_x"}


class StepTreeTest(unittest.TestCase):
    def test_records_nodes_with_parent_lineage_and_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = write_artifact(tmp / "artifact")
            revision = new_revision_id("revision")
            tree = StepTree(tmp / "steps")
            node1 = tree.record_step(
                artifact,
                session_ref="session_ref_ab",
                result_name="valid_000",
                revision_id=revision,
                metrics={"total_return": 0.01},
                **NODE,
            )
            node2 = tree.record_step(
                artifact,
                session_ref="session_ref_ab",
                result_name="valid_001",
                revision_id=revision,
                metrics={"total_return": 0.02},
                **NODE,
            )
            reloaded = StepTree(tmp / "steps")
            self.assertEqual(reloaded.current_node_id, node2)
            nodes = {node["node_id"]: node for node in reloaded.nodes()}
            self.assertIsNone(nodes[node1]["parent_node_id"])
            self.assertEqual(nodes[node2]["parent_node_id"], node1)
            self.assertTrue((tmp / "steps" / node1 / "output" / "main.py").exists())
            self.assertEqual(nodes[node2]["revision_id"], revision)
            rendered = reloaded.render_ascii()
            self.assertIn(node1, rendered)
            self.assertIn("<- current", rendered)
            with self.assertRaisesRegex(ValueError, "already exists"):
                reloaded.record_step(
                    artifact,
                    session_ref="session_ref_ab",
                    result_name="valid_000",
                    revision_id=revision,
                    metrics={},
                    **NODE,
                )

    def test_run_and_epoch_ids_prevent_node_collisions(self):
        # result_name restarts at valid_000 in every run; a fold re-executed
        # (rerun_fold / post-rollback) must not collide with its earlier run,
        # nor the same run name with one of another epoch.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = write_artifact(tmp / "artifact")
            tree = StepTree(tmp / "steps")
            kwargs = {
                "epoch_id": "epoch_001",
                "session_ref": "session_ref_ab",
                "result_name": "valid_000",
                "revision_id": new_revision_id("revision"),
                "metrics": {},
            }
            node1 = tree.record_step(artifact, run_id="run_x", **kwargs)
            node2 = tree.record_step(artifact, run_id="run_y", **kwargs)
            self.assertNotEqual(node1, node2)
            self.assertEqual(node1, "epoch_001__session_ref_ab__run_x__valid_000")
            node3 = tree.record_step(artifact, run_id="run_x", **{**kwargs, "epoch_id": "epoch_002"})
            self.assertEqual(node3, "epoch_002__session_ref_ab__run_x__valid_000")
            with self.assertRaisesRegex(ValueError, "already exists"):
                tree.record_step(artifact, run_id="run_y", **kwargs)

    def test_set_position_validates_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = StepTree(Path(tmp) / "steps")
            with self.assertRaisesRegex(ValueError, "unknown"):
                tree.set_position("nope")
            tree.set_position(None)
            self.assertIsNone(tree.current_node_id)

    def test_failed_attempt_is_dead_end_without_moving_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = write_artifact(tmp / "artifact")
            tree = StepTree(tmp / "steps")
            good = tree.record_step(
                artifact,
                session_ref="session_ref_ab",
                result_name="valid_000",
                revision_id=new_revision_id("revision"),
                metrics={"total_return": 0.01},
                **NODE,
            )
            failed = tree.record_failed_attempt(
                epoch_id="epoch_001",
                session_ref="session_ref_ab",
                run_id="run_x",
                result_name="failed_abc",
                error="boom",
            )
            reloaded = StepTree(tmp / "steps")
            # A failed attempt never becomes the working position or a parent.
            self.assertEqual(reloaded.current_node_id, good)
            nodes = {node["node_id"]: node for node in reloaded.nodes()}
            self.assertEqual(nodes[failed]["parent_node_id"], good)
            self.assertFalse(nodes[failed]["complete_validation"])
            self.assertEqual(nodes[failed]["error"], "boom")
            self.assertIsNone(nodes[failed]["revision_id"])
            # No output snapshot is copied for a dead end.
            self.assertFalse((tmp / "steps" / failed).exists())

    def test_save_writes_readable_rendering_with_failed_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = write_artifact(tmp / "artifact")
            tree = StepTree(tmp / "steps")
            tree.record_step(
                artifact,
                session_ref="session_ref_ab",
                result_name="valid_000",
                revision_id=new_revision_id("revision"),
                metrics={"total_return": 0.01, "sharpe": 1.5},
                **NODE,
            )
            tree.record_failed_attempt(
                epoch_id="epoch_001",
                session_ref="session_ref_ab",
                run_id="run_x",
                result_name="failed_abc",
                error="boom",
            )
            rendered = (tmp / "steps" / "tree.txt").read_text(encoding="utf-8")
            self.assertIn("valid_000", rendered)
            self.assertIn("ret=0.0100", rendered)
            self.assertIn("sharpe=1.5000", rendered)
            self.assertIn("[failed]", rendered)
            self.assertIn("<- current", rendered)

    def test_attachments_must_not_shadow_snapshot_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact = write_artifact(tmp / "artifact")
            payload = tmp / "detail.json"
            payload.write_text("{}", encoding="utf-8")
            tree = StepTree(tmp / "steps")
            with self.assertRaisesRegex(ValueError, "shadow"):
                tree.record_step(
                    artifact,
                    session_ref="session_ref_ab",
                    result_name="valid_000",
                    revision_id=new_revision_id("revision"),
                    metrics={},
                    attachments={"output/x.json": payload},
                    **NODE,
                )
            for relpath in ("/absolute.json", "../escape.json"):
                with self.subTest(relpath=relpath), self.assertRaisesRegex(ValueError, "invalid step attachment"):
                    tree.record_step(
                        artifact,
                        session_ref="session_ref_ab",
                        result_name="valid_escape",
                        revision_id=new_revision_id("revision"),
                        metrics={},
                        attachments={relpath: payload},
                        **NODE,
                    )
            node_id = tree.record_step(
                artifact,
                session_ref="session_ref_ab",
                result_name="valid_001",
                revision_id=new_revision_id("revision"),
                metrics={},
                attachments={"detail.json": payload},
                **NODE,
            )
            stored = tree.get_node(node_id)["attachments"]["detail.json"]
            self.assertFalse(Path(stored).is_absolute())
            self.assertEqual(stored, f"{node_id}/detail.json")

    def test_failed_attempt_error_is_redacted_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tree = StepTree(tmp / "steps")
            tree.record_failed_attempt(
                epoch_id="epoch_001",
                session_ref="session_ref_ab",
                run_id="run_x",
                result_name="failed_secret",
                error="failed Authorization: Bearer secret-token-abc",
            )
            raw = (tmp / "steps" / "tree.json").read_text(encoding="utf-8")
            self.assertNotIn("secret-token-abc", raw)
            payload = json.loads(raw)
            self.assertIn("redacted", payload["nodes"][0]["error"].lower())
