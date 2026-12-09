from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from shieldbot.ui.feedback import FeedbackLogger
from shieldbot.ui.gradio_app import build_gradio_app


@unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio is not installed")
class GradioAppSmokeTests(unittest.TestCase):
    def test_builds_blocks_without_loading_models_or_calling_api(self):
        class FakeAssistant:
            conversational_retrieval = SimpleNamespace(clear_session=lambda _sid: None)

            def ask(self, *_args, **_kwargs):
                raise AssertionError("A request should not run while the Blocks UI is being built.")

        with tempfile.TemporaryDirectory() as tmp:
            feedback = FeedbackLogger(Path(tmp) / "feedback.jsonl", enabled=True)
            demo = build_gradio_app(FakeAssistant(), feedback)
            self.assertIsNotNone(demo)
            self.assertEqual(demo.title, "ShieldBot | Ceylon Shield Insurance")

            # Every component ID referenced by an event must belong to this
            # Blocks configuration. In particular, gr.State components created
            # outside the Blocks context are otherwise missing from demo.blocks
            # and trigger KeyError in Gradio's StateHolder at runtime.
            registered_ids = set(demo.blocks)
            for dependency in demo.config.get("dependencies", []):
                referenced_ids = set(dependency.get("inputs", [])) | set(
                    dependency.get("outputs", [])
                )
                self.assertTrue(
                    referenced_ids.issubset(registered_ids),
                    f"Event references components outside this Blocks context: "
                    f"{sorted(referenced_ids - registered_ids)}",
                )

    def test_state_components_are_registered_in_blocks_config(self):
        class FakeAssistant:
            conversational_retrieval = SimpleNamespace(clear_session=lambda _sid: None)

            def ask(self, *_args, **_kwargs):
                raise AssertionError("A request should not run while the Blocks UI is being built.")

        with tempfile.TemporaryDirectory() as tmp:
            feedback = FeedbackLogger(Path(tmp) / "feedback.jsonl", enabled=True)
            demo = build_gradio_app(FakeAssistant(), feedback)
            config = demo.config
            component_ids = {item["id"] for item in config["components"]}
            state_components = [
                item for item in config["components"] if item.get("type") == "state"
            ]

            self.assertGreaterEqual(len(state_components), 2)
            for dependency in config["dependencies"]:
                self.assertTrue(set(dependency.get("inputs", [])) <= component_ids)
                self.assertTrue(set(dependency.get("outputs", [])) <= component_ids)

    def test_rejects_invalid_retrieval_limits(self):
        class FakeAssistant:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            feedback = FeedbackLogger(Path(tmp) / "feedback.jsonl", enabled=False)
            with self.assertRaises(ValueError):
                build_gradio_app(FakeAssistant(), feedback, top_k=6, candidate_k=5)


    def test_ui_callbacks_are_private_api_events(self):
        class FakeAssistant:
            conversational_retrieval = SimpleNamespace(clear_session=lambda _sid: None)

            def ask(self, *_args, **_kwargs):
                raise AssertionError("A request should not run while the Blocks UI is being built.")

        with tempfile.TemporaryDirectory() as tmp:
            feedback = FeedbackLogger(Path(tmp) / "feedback.jsonl", enabled=True)
            demo = build_gradio_app(FakeAssistant(), feedback)
            visibility = [item.get("api_visibility") for item in demo.config["dependencies"]]
            self.assertTrue(visibility)
            self.assertTrue(all(item == "private" for item in visibility))


if __name__ == "__main__":
    unittest.main()
