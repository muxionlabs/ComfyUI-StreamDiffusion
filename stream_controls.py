"""Pure-Python helpers for live StreamDiffusion controls (no torch import).

* ``parse_controlnets_json``: declare several ControlNets on the config node.
* ``apply_conditioning_scales``: per-ControlNet strengths from the sampler.
* ``PromptTransition``: ease (slerp) from the old prompt to a new one over time.
* ``changed_updates``: only send params that changed since the last frame.
* ``StreamSwitch``: tell when the frames start coming from another stream.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any, Callable

CONTROLNET_DEFAULTS = {
    "preprocessor": "passthrough",
    "conditioning_scale": 0.5,
    "enabled": True,
}


def _load_json(raw: Any, field: str) -> Any:
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{field} must be valid JSON: {exc}") from None
    return raw


def parse_controlnets_json(raw: Any) -> list[dict[str, Any]] | None:
    """Return the ControlNet list declared in ``controlnets_json``, or None if unset.

    Each entry needs ``model_id``; ``preprocessor`` (default passthrough),
    ``conditioning_scale`` (0.5), ``enabled`` (true) and ``preprocessor_params``
    ({}) are optional. Every entry is loaded at boot, so a scale of 0 keeps the
    ControlNet resident and ready to be dialed up live.
    """
    data = _load_json(raw, "controlnets_json")
    if data is None:
        return None
    if not isinstance(data, list) or not data:
        raise ValueError("controlnets_json must be a non-empty JSON list")
    out: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not str(item.get("model_id", "")).strip():
            raise ValueError(f"controlnets_json[{index}] must be an object with a model_id")
        entry = {**CONTROLNET_DEFAULTS, **copy.deepcopy(item)}
        entry["conditioning_scale"] = float(entry["conditioning_scale"])
        entry["enabled"] = bool(entry["enabled"])
        params = entry.get("preprocessor_params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"controlnets_json[{index}].preprocessor_params must be an object")
        entry["preprocessor_params"] = params
        out.append(entry)
    return out


def apply_conditioning_scales(controlnets: list[dict[str, Any]], raw: Any) -> bool:
    """Set ``conditioning_scale`` per ControlNet in place; returns True when any changed.

    ``raw`` is JSON: a list of scales by position, or an object keyed by index
    ("0") or model_id.
    """
    data = _load_json(raw, "conditioning_scales")
    if data is None:
        return False
    if isinstance(data, list):
        pairs = list(enumerate(data))
    elif isinstance(data, dict):
        pairs = list(data.items())
    else:
        raise ValueError("conditioning_scales must be a JSON list or object")
    by_model = {str(cn.get("model_id")): i for i, cn in enumerate(controlnets)}
    changed = False
    for key, value in pairs:
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            index = int(key)
        elif str(key) in by_model:
            index = by_model[str(key)]
        else:
            raise ValueError(f"conditioning_scales: unknown ControlNet {key!r}")
        if not 0 <= index < len(controlnets):
            raise ValueError(
                f"conditioning_scales: index {index} out of range (have {len(controlnets)})"
            )
        scale = float(value)
        if controlnets[index].get("conditioning_scale") != scale:
            controlnets[index]["conditioning_scale"] = scale
            changed = True
    return changed


class PromptTransition:
    """Wall-clock ease from one prompt to the next, independent of frame rate."""

    def __init__(self, prompt: str, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self.source = prompt
        self.target = prompt
        self.started = 0.0
        self.duration = 0.0

    def set(self, prompt: str, duration_s: float) -> None:
        if prompt == self.target:
            return
        # A change mid-ease starts from the old target rather than the blend.
        self.source = self.target
        self.target = prompt
        self.started = self._clock()
        self.duration = max(0.0, float(duration_s))

    def cut(self, prompt: str) -> None:
        """Switch to ``prompt`` at once, ending any ease in progress."""
        self.source = self.target = prompt
        self.duration = 0.0

    def weights(self) -> list[tuple[str, float]]:
        """Prompt list for this frame; a single entry once the ease has finished."""
        if self.duration <= 0 or self.source == self.target:
            return [(self.target, 1.0)]
        progress = (self._clock() - self.started) / self.duration
        if progress >= 1.0:
            self.source = self.target
            return [(self.target, 1.0)]
        progress = max(0.0, progress)
        return [(self.source, 1.0 - progress), (self.target, progress)]


def changed_updates(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Keys of ``current`` whose values differ from ``previous`` (compared as JSON)."""

    def key(value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str)

    return {name: value for name, value in current.items()
            if name not in previous or key(previous[name]) != key(value)}


class StreamSwitch:
    """Tracks the sampler's ``stream_id`` input.

    A new id means a new viewer: their first frame must not show the last
    stream's look (an ease from its prompt, or its frames still in the
    denoising batch).
    """

    def __init__(self) -> None:
        self.current: str | None = None

    def changed(self, stream_id: Any) -> bool:
        """True the first time a new id is seen. ``None`` (input absent) never switches."""
        if stream_id is None or str(stream_id) == self.current:
            return False
        self.current = str(stream_id)
        return True
