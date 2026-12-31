"""Reconstruct the paper Direct actor with its actual trailing action view.

The previously recorded TwoRoom policy and both physical audit passes stay
unchanged. A second receipt binds the stride-preserving reviewer to each part.
"""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper

if __name__ == "__main__":
    gpu, rt = paper.device(), paper.start()

from analysis import mqr_jepa_room_plans as audit

run = audit.run
legacy = audit.reference.alternate


@torch.inference_mode()
def forward(model, x: dict) -> tuple:
    """Keep the last-input view in actor conditioning. Predictor still uses E5 windows."""
    device = next(model.parameters()).device
    def state(key: str) -> torch.Tensor:
        y = model.encoder(x[key][:, 0].to(device), interpolate_pos_encoding=True)
        return model.projector(y.last_hidden_state[:, 0])

    states, target = [state("pixels")], state("goal")
    commands = [x["action"][:, 0].to(device)]
    for _ in range(5):
        previous = torch.stack(commands, 1)[:, -1:]
        code = model.action_encoder(previous)[:, -1]
        mean, _ = model.inverse_actor(states[-1], target, code)
        commands.append(mean)
        states.append(legacy.predict(model, states, commands))
    return (torch.stack([states[0], target, *states[1:]], 1).cpu().numpy(),
            torch.stack(commands[1:], 1).cpu().numpy())


if __name__ == "__main__":
    args = run.options()
    run.check(args.version == "e5", "Use E5 only")
    key = run.sha(Path(__file__))
    with patch.object(legacy, "forward", forward):
        run.execute(args, gpu, rt, audit.verify)
    folder, _ = run.paths(args)
    run.check(run.sha(Path(__file__)) == key, "Reviewer changed")
    if args.verify:
        run.signed(folder/"audit.json")
    run.seal(folder/"layout.json", dict(reviewer=key, audit=run.sha(folder/"audit.json"),
             inputs=run.sha(folder/"submitted.json")), args.verify)
