"""Export trained SZTU_FSR213Humanoid actor policy checkpoint to ONNX."""

from __future__ import annotations

import argparse
import torch
import torch.nn as nn


class ExportableActor(nn.Module):
    def __init__(self, obs_dim: int = 41, action_dim: int = 10, hidden_dim: int = 256, action_clip: float = 2.0):
        super().__init__()
        self.action_clip = float(action_clip)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs)) * self.action_clip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="SZTU_FSR213Humanoid.onnx")
    parser.add_argument("--clip_actions", type=float, default=2.0)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    obs_dim = ckpt.get("obs_dim", 41)
    act_dim = ckpt.get("action_dim", 10)
    model = ExportableActor(obs_dim=obs_dim, action_dim=act_dim, action_clip=args.clip_actions)
    model.actor.load_state_dict(ckpt["actor"])
    model.eval()

    dummy = torch.zeros(1, obs_dim)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {args.out} (obs_dim={obs_dim}, action_dim={act_dim})")


if __name__ == "__main__":
    main()
