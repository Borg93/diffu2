"""diffu_sglang_moss as the tests load it into SGLang when a test asks more of it (``SGLANG_EXTERNAL_MODEL_PACKAGE``
names this module, which imports the plugin, and the plugin registers itself), by a switch in the environment:

- ``DIFFU_TEST_RECORD=<file>``: one JSON line a call appended to the file for each of SGLang's fused helpers the
  plugin's joint block calls (``_norm_modulate``, ``residual_gate_add``): its name, its tensors' shapes and its
  result's; and one a call of a quantized projection (:mod:`diffu_sglang_moss.precision`): its class and which layer
  (``id``) it is.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

import diffu_sglang_moss  # noqa: F401  registers the pipeline
from diffu_sglang_moss import dit, precision


def _recorded(name: str, helper: Callable[..., Any], record: Path) -> Callable[..., Any]:
    def call(*args: Any) -> Any:
        result = helper(*args)
        shapes = [list(arg.shape) for arg in args if isinstance(arg, torch.Tensor)]
        line = {"helper": name, "shapes": shapes, "result": list(result.shape)}
        with record.open("a", encoding="utf-8") as lines:
            lines.write(json.dumps(line) + "\n")
        return result

    return call


def _recorded_forward(layer_class: type[precision.QuantizedLinear], record: Path) -> None:
    forward = layer_class.forward

    def call(self: precision.QuantizedLinear, x: torch.Tensor) -> torch.Tensor:
        with record.open("a", encoding="utf-8") as lines:
            lines.write(json.dumps({"helper": layer_class.__name__, "layer": id(self)}) + "\n")
        return forward(self, x)

    layer_class.forward = call


if record := os.environ.get("DIFFU_TEST_RECORD"):
    dit._norm_modulate = _recorded("_norm_modulate", dit._norm_modulate, Path(record))
    dit.residual_gate_add = _recorded("residual_gate_add", dit.residual_gate_add, Path(record))
    _recorded_forward(precision.MXFP8Linear, Path(record))
