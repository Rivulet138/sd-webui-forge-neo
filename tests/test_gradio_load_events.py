"""Regression tests for Gradio root load targets and layout pruning."""
import copy
import warnings

import gradio as gr
import pytest
from test_builtin_function_contracts import definitions

from modules.initialize_util import GradioLayoutIndexMiddleware


def prune(config):
    api = definitions("modules/gradio_extensions.py", ["prune_unknown_layout_blocks"], warnings=warnings)
    return api.prune_unknown_layout_blocks(config)


def test_real_gradio_blocks_root_load_event_survives_pruning():
    with gr.Blocks(analytics_enabled=False) as demo:
        box = gr.Textbox()
        demo.load(lambda: "ready", outputs=box).then(lambda text: text, inputs=box, outputs=box)
    config = demo.get_config_file()
    expected = copy.deepcopy(config["dependencies"])
    assert any(target[1] == "load" for dep in expected for target in dep["targets"])
    cleaned = prune(config)
    assert cleaned["dependencies"] == expected
    demo.close()


def test_root_is_valid_event_target_without_becoming_input_output_component():
    config = {
        "components": [{"id": 1}],
        "layout": {"id": 42, "children": [{"id": 1}, {"id": 999}]},
        "dependencies": [{"targets": [(42, "load"), (1, "click"), (999, "change"), (None, "then"), (-1, "load")],
                          "inputs": [1], "outputs": [1]}],
    }
    with pytest.warns(UserWarning, match="removed 1 layout"):
        cleaned = prune(config)
    dep = cleaned["dependencies"][0]
    assert dep["targets"] == [(42, "load"), (1, "click"), (None, "then"), (-1, "load")]
    assert dep["inputs"] == dep["outputs"] == [1]
    assert cleaned["layout"]["children"] == [{"id": 1}]


def test_config_without_layout_does_not_accept_arbitrary_event_targets():
    config = {"components": [{"id": 1}], "dependencies": [{"targets": [(42, "load"), (1, "click")]}]}
    assert prune(config)["dependencies"][0]["targets"] == [(1, "click")]


@pytest.mark.parametrize("field", ["inputs", "outputs"])
def test_invalid_component_discards_entire_event_without_changing_callback_arity(field):
    valid = {"id": 7, "targets": [(1, "click")], "inputs": [1, 2], "outputs": [2, 1]}
    invalid = {"id": 8, "targets": [(1, "change")], "inputs": [1, 2], "outputs": [2, 1]}
    invalid[field] = [1, 999, 2]
    before = copy.deepcopy(valid)
    config = {"components": [{"id": 1}, {"id": 2}], "dependencies": [valid, invalid]}
    with pytest.warns(UserWarning, match="event"):
        result = prune(config)
    assert result["dependencies"] == [before]
    assert invalid[field] == [1, 999, 2]


def test_events_chained_to_discarded_events_are_removed_transitively():
    deps = [
        {"id": 10, "targets": [(999, "click")], "inputs": [], "outputs": []},
        {"id": 11, "targets": [], "trigger_after": 10, "inputs": [1], "outputs": [1]},
        {"id": 12, "targets": [], "trigger_after": 11, "inputs": [1], "outputs": [1]},
        {"id": 13, "targets": [(1, "click")], "inputs": [1], "outputs": [1], "cancels": [10, 11]},
    ]
    config = {"components": [{"id": 1}], "dependencies": deps}
    with pytest.warns(UserWarning, match="event"):
        result = prune(config)
    assert [dep["id"] for dep in result["dependencies"]] == [13]
    assert result["dependencies"][0]["cancels"] == []


def test_pinned_gradio_bundle_applies_layout_index_patch():
    middleware = GradioLayoutIndexMiddleware(None)
    assert middleware._patched is not None
    payload, _ = middleware._patched
    for original, replacement in middleware._PATCHES:
        assert original.encode() not in payload
        assert payload.count(replacement.encode()) == 1
