"""Tests for stream_controls (pure Python; runs without torch or ComfyUI)."""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "stream_controls", Path(__file__).resolve().parents[1] / "stream_controls.py"
)
sc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sc)

DEPTH = "thibaud/controlnet-sd21-depth-diffusers"
HED = "thibaud/controlnet-sd21-hed-diffusers"


def _controlnets():
    return sc.parse_controlnets_json(
        f'[{{"model_id": "{DEPTH}", "preprocessor": "depth_tensorrt", "conditioning_scale": 0.5}},'
        f' {{"model_id": "{HED}", "preprocessor": "soft_edge", "conditioning_scale": 0.35}}]'
    )


def test_parse_fills_defaults_and_keeps_order():
    controlnets = _controlnets()
    assert [cn["model_id"] for cn in controlnets] == [DEPTH, HED]
    assert controlnets[0]["enabled"] is True
    assert controlnets[1]["preprocessor_params"] == {}
    assert sc.parse_controlnets_json("") is None
    assert sc.parse_controlnets_json(sc.CONTROLNET_DEFAULTS and '[{"model_id": "x"}]')[0][
        "preprocessor"
    ] == "passthrough"


@pytest.mark.parametrize("raw", ["[]", "{}", '[{"preprocessor": "canny"}]', "[1]", "not json"])
def test_parse_rejects_bad_lists(raw):
    with pytest.raises(ValueError):
        sc.parse_controlnets_json(raw)


def test_scales_by_index_list_and_model_id():
    controlnets = _controlnets()
    assert sc.apply_conditioning_scales(controlnets, '{"0": 0.9}')
    assert controlnets[0]["conditioning_scale"] == 0.9
    assert sc.apply_conditioning_scales(controlnets, [0.1, 0.2])
    assert [cn["conditioning_scale"] for cn in controlnets] == [0.1, 0.2]
    assert sc.apply_conditioning_scales(controlnets, {HED: 0.0})
    assert controlnets[1]["conditioning_scale"] == 0.0
    assert not sc.apply_conditioning_scales(controlnets, {HED: 0.0})
    assert not sc.apply_conditioning_scales(controlnets, "")


@pytest.mark.parametrize("raw", ['{"5": 0.1}', '{"nope": 0.1}', '"0.5"'])
def test_scales_reject_unknown_targets(raw):
    with pytest.raises(ValueError):
        sc.apply_conditioning_scales(_controlnets(), raw)


def test_prompt_transition_eases_on_wall_clock():
    now = [0.0]
    transition = sc.PromptTransition("cat", clock=lambda: now[0])
    assert transition.weights() == [("cat", 1.0)]
    transition.set("dog", 2.0)
    assert transition.weights() == [("cat", 1.0), ("dog", 0.0)]
    now[0] = 1.0
    assert transition.weights() == [("cat", 0.5), ("dog", 0.5)]
    now[0] = 2.5
    assert transition.weights() == [("dog", 1.0)]
    transition.set("bird", 0.0)
    assert transition.weights() == [("bird", 1.0)]


def test_prompt_change_mid_ease_starts_from_old_target():
    now = [0.0]
    transition = sc.PromptTransition("a", clock=lambda: now[0])
    transition.set("b", 4.0)
    now[0] = 1.0
    transition.set("c", 4.0)
    assert transition.weights()[0] == ("b", 1.0)


def test_changed_updates_compares_by_value():
    previous = {"t_index_list": [0, 10], "delta": 0.6}
    assert sc.changed_updates(previous, {"t_index_list": [0, 10], "delta": 0.6}) == {}
    assert sc.changed_updates(previous, {"t_index_list": [0, 12], "delta": 0.6}) == {
        "t_index_list": [0, 12]
    }


def test_prompt_cut_ends_an_ease_at_once():
    now = [0.0]
    transition = sc.PromptTransition("old", clock=lambda: now[0])
    transition.set("new", 4.0)
    now[0] = 1.0
    assert len(transition.weights()) == 2
    transition.cut("next")
    assert transition.weights() == [("next", 1.0)]
    transition.set("next", 4.0)  # same prompt: no ease starts
    assert transition.weights() == [("next", 1.0)]


def test_stream_switch_fires_once_per_new_id():
    switch = sc.StreamSwitch()
    assert switch.changed(None) is False  # input absent
    assert switch.changed("") is True  # first stream, even unnamed
    assert switch.changed("") is False
    assert switch.changed("session-a") is True
    assert switch.changed("session-a") is False
    assert switch.changed(None) is False
    assert switch.changed("") is True  # back to the idle stream
