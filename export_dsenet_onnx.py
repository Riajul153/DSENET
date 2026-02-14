#!/usr/bin/env python3
"""
Export EnhancedDSENet checkpoint to ONNX.

Default behavior targets MATLAB import compatibility:
- legacy ONNX exporter (`dynamo=False`)
- static input shapes (no dynamic axes)
- single-file ONNX (`external_data=False`)
- optional IR clamp to 9

Model I/O:
  x     : [B, F, T, C] where C = 2 * num_mics
  doa   : [B, 1]
  width : [B, 1]
  mask  : [B, F, T, 2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.onnx

# Setup paths
REPO_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(REPO_ROOT / "enhanced_dsenet"))
sys.path.insert(1, str(REPO_ROOT / "enhanced_dsenet/models"))

from enhanced_dsenet.trainer import EnhancedTSEModule
from enhanced_dsenet.models.arch.base.linear_group import LinearGroup as LinearGroupEnhanced
try:
    from models.arch.base.linear_group import LinearGroup as LinearGroupRuntime
except Exception:
    LinearGroupRuntime = None

LINEAR_GROUP_CLASSES = [LinearGroupEnhanced]
if LinearGroupRuntime is not None and LinearGroupRuntime is not LinearGroupEnhanced:
    LINEAR_GROUP_CLASSES.append(LinearGroupRuntime)


class Wrapper(torch.nn.Module):
    """Return only DSENet mask output for cleaner ONNX signature."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, doa: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        out = self.model(x, doa, width, return_bottleneck=False)
        if isinstance(out, tuple):
            return out[0]
        return out


def _linear_group_forward_no_einsum(self, x: torch.Tensor) -> torch.Tensor:
    """
    Export-friendly replacement for LinearGroup.forward.
    Avoids Einsum, which MATLAB import may replace with PLACEHOLDER.
    """
    # x: [..., G, H], weight: [G, K, H], bias: [G, K]
    g = self.num_groups
    h = self.in_features
    k = self.out_features

    x_flat = x.reshape(-1, g, h)  # [N, G, H]
    y_chunks = []
    for gi in range(g):
        xg = x_flat[:, gi, :]                    # [N, H]
        wg = self.weight[gi, :, :]               # [K, H]
        yg = xg @ wg.transpose(0, 1)             # [N, K]
        if self.bias is not None:
            yg = yg + self.bias[gi, :]
        y_chunks.append(yg.unsqueeze(1))         # [N, 1, K]

    y = torch.cat(y_chunks, dim=1)               # [N, G, K]
    y = y.reshape(*x.shape[:-2], g, k)           # [..., G, K]
    return y


def _build_dummy_inputs(
    module: EnhancedTSEModule,
    batch: int,
    time_frames: int,
    doa_deg: float,
    width_deg: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dim_input = int(module.hparams.dim_input)  # 2 * num_mics
    n_fft = int(module.hparams.n_fft)
    num_freqs = n_fft // 2 + 1

    x = torch.randn(batch, num_freqs, time_frames, dim_input, dtype=torch.float32)
    doa = torch.full((batch, 1), float(doa_deg), dtype=torch.float32)
    width = torch.full((batch, 1), float(width_deg), dtype=torch.float32)
    return x, doa, width


def _build_dynamic_axes(dynamic_batch: bool, dynamic_time: bool) -> Optional[dict[str, dict[int, str]]]:
    if not dynamic_batch and not dynamic_time:
        return None

    axes: dict[str, dict[int, str]] = {
        "x": {},
        "doa": {},
        "width": {},
        "mask": {},
    }

    if dynamic_batch:
        axes["x"][0] = "batch"
        axes["doa"][0] = "batch"
        axes["width"][0] = "batch"
        axes["mask"][0] = "batch"

    if dynamic_time:
        axes["x"][2] = "time"
        axes["mask"][2] = "time"

    return axes


def _print_onnx_metadata(onnx_path: Path) -> None:
    try:
        import onnx
    except Exception as exc:
        print(f"Could not inspect ONNX metadata (onnx package unavailable): {exc}")
        return

    model = onnx.load(str(onnx_path))
    opsets = [(imp.domain or "ai.onnx", imp.version) for imp in model.opset_import]
    node_types = {node.op_type for node in model.graph.node}
    has_einsum = "Einsum" in node_types
    print(f"ONNX metadata: ir_version={model.ir_version}, opset_import={opsets}, has_einsum={has_einsum}")


def _maybe_force_ir_version(onnx_path: Path, target_ir: Optional[int]) -> None:
    if target_ir is None:
        return

    try:
        import onnx
    except Exception as exc:
        print(f"Skipping IR version rewrite (onnx package unavailable): {exc}")
        return

    model = onnx.load(str(onnx_path))
    current_ir = int(model.ir_version)
    if current_ir <= target_ir:
        print(f"IR version already <= target ({current_ir} <= {target_ir}).")
        return

    candidate = onnx.ModelProto()
    candidate.CopyFrom(model)
    candidate.ir_version = int(target_ir)

    try:
        onnx.checker.check_model(candidate)
    except Exception as exc:
        print(
            "IR rewrite skipped: checker rejected downgraded model "
            f"(from IR {current_ir} to {target_ir}): {exc}"
        )
        return

    onnx.save(candidate, str(onnx_path))
    print(f"Rewrote ONNX IR version from {current_ir} -> {target_ir}.")


def export_onnx(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    module = EnhancedTSEModule.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    module.eval()

    wrapper = Wrapper(module.model)
    wrapper.eval()

    x, doa, width = _build_dummy_inputs(
        module=module,
        batch=args.batch,
        time_frames=args.time_frames,
        doa_deg=args.doa,
        width_deg=args.width,
    )

    dynamic_axes = _build_dynamic_axes(args.dynamic_batch, args.dynamic_time)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {ckpt_path} -> {output_path}")
    print(f"Input shape: x={tuple(x.shape)}, doa={tuple(doa.shape)}, width={tuple(width.shape)}")
    print(
        "Export settings: "
        f"opset={args.opset}, dynamo={args.dynamo}, external_data={args.external_data}, "
        f"dynamic_batch={args.dynamic_batch}, dynamic_time={args.dynamic_time}"
    )

    # Disable MHA fast-path for legacy exporter compatibility with ONNX opset <= 17.
    prev_mha_fastpath = None
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "get_fastpath_enabled"):
        prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)

    # Avoid Einsum nodes from LinearGroup, which MATLAB may import as PLACEHOLDER.
    original_linear_group_forwards: dict[type, object] = {}
    for cls in LINEAR_GROUP_CLASSES:
        original_linear_group_forwards[cls] = cls.forward
        cls.forward = _linear_group_forward_no_einsum

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (x, doa, width),
                str(output_path),
                input_names=["x", "doa", "width"],
                output_names=["mask"],
                opset_version=args.opset,
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                export_params=True,
                keep_initializers_as_inputs=False,
                dynamo=args.dynamo,
                external_data=args.external_data,
            )
    finally:
        if (
            prev_mha_fastpath is not None
            and hasattr(torch.backends, "mha")
            and hasattr(torch.backends.mha, "set_fastpath_enabled")
        ):
            torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)
        for cls, original_forward in original_linear_group_forwards.items():
            cls.forward = original_forward

    _maybe_force_ir_version(output_path, args.force_ir_version)
    _print_onnx_metadata(output_path)
    print("Done.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DSENet checkpoint to ONNX")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Lightning checkpoint (.ckpt)")
    parser.add_argument("--output", type=str, required=True, help="Output ONNX file path")

    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--batch", type=int, default=1, help="Dummy export batch size (default: 1)")
    parser.add_argument("--time-frames", type=int, default=200, help="Dummy export T dimension (default: 200)")
    parser.add_argument("--doa", type=float, default=90.0, help="Dummy DOA value (default: 90)")
    parser.add_argument("--width", type=float, default=0.0, help="Dummy width value (default: 0)")

    parser.add_argument("--dynamic-batch", action="store_true", help="Enable dynamic batch axis")
    parser.add_argument("--dynamic-time", action="store_true", help="Enable dynamic time axis")

    parser.add_argument("--dynamo", action="store_true", help="Use new exporter path (default: off)")
    parser.add_argument("--external-data", action="store_true", help="Write ONNX weights to sidecar .data file")

    parser.add_argument("--matlab-compatible", dest="matlab_compatible", action="store_true")
    parser.add_argument("--no-matlab-compatible", dest="matlab_compatible", action="store_false")
    parser.set_defaults(matlab_compatible=True)

    parser.add_argument(
        "--force-ir-version",
        type=int,
        default=None,
        help="Optionally rewrite exported model IR version if checker allows it",
    )

    args = parser.parse_args()

    if args.matlab_compatible:
        # MATLAB import is generally most robust with static shapes and legacy exporter.
        if args.dynamo:
            print("MATLAB-compatible mode: overriding --dynamo to False.")
            args.dynamo = False
        if args.external_data:
            print("MATLAB-compatible mode: overriding --external-data to False.")
            args.external_data = False
        if args.force_ir_version is None:
            args.force_ir_version = 9
        if args.dynamic_batch or args.dynamic_time:
            print("MATLAB-compatible mode warning: dynamic axes can still break import.")

    return args


def main() -> None:
    args = parse_args()
    export_onnx(args)


if __name__ == "__main__":
    main()
