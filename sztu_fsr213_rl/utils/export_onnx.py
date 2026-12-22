"""Single-file self-contained ONNX export utility for rsl_rl policies."""

from __future__ import annotations

import os
import torch


def export_rsl_rl_onnx(runner, export_dir: str, filename: str) -> str:
    """Export an rsl_rl actor (with EmpiricalNormalization baked in) as a single .onnx file."""
    os.makedirs(export_dir, exist_ok=True)
    onnx_path = os.path.join(export_dir, filename)
    try:
        onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
        onnx_model.to("cpu")
        onnx_model.eval()
        dummy_inputs = onnx_model.get_dummy_inputs()
        # dynamo=False prevents PyTorch 2.9+ from emitting an external .onnx.data sidecar file.
        torch.onnx.export(
            onnx_model,
            dummy_inputs,
            onnx_path,
            export_params=True,
            opset_version=17,
            input_names=onnx_model.input_names,
            output_names=onnx_model.output_names,
            dynamo=False,
        )
        sidecar = onnx_path + ".data"
        if os.path.exists(sidecar):
            os.remove(sidecar)
        print(f"[EXPORT] Saved self-contained ONNX to {onnx_path}", flush=True)
    except Exception as exc:
        print(f"[WARN] Direct ONNX export failed ({exc}), falling back to runner.export_policy_to_onnx", flush=True)
        runner.export_policy_to_onnx(export_dir, filename=filename)
        print(f"[EXPORT] Saved ONNX to {onnx_path}", flush=True)
    return onnx_path
