import torch
from PIL import Image


def pil(frame):
    x = torch.as_tensor(frame).detach().cpu().float().clamp(0, 1)
    return Image.fromarray((x * 255).round().byte().permute(1, 2, 0).numpy())


def execute_images(heads, valid, ages, left, right, camera_valid):
    """The caller has deduplicated true frame identities and padded only masked slots."""
    images = []
    roles = []
    for i in range(len(heads)):
        if bool(valid[i]):
            images.append(pil(heads[i]))
            roles.append(f"main camera, {float(ages[i]):.3f} seconds before current observation")
    for frame, ok, role in [
        (left, camera_valid[1], "current left wrist"),
        (right, camera_valid[2], "current right wrist"),
    ]:
        if bool(ok):
            images.append(pil(frame))
            roles.append(role)
    if not images:
        raise ValueError("No legal Execute image")
    return images, roles


class GeometryResidual(torch.nn.Module):
    """PF Memory48-compatible observed-state residual, preserving validity bits."""

    def __init__(self, history_mlp, hidden=32):
        super().__init__()
        first, last = history_mlp[0], history_mlp[2]
        if first.in_features != 1320:
            raise ValueError("Expected PF EE20+validity20 Memory48")
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(1320 + 129, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, last.out_features),
        ).to(first.weight)
        self.gate = torch.nn.Parameter(first.weight.new_zeros(()))

    def forward(self, tokens, native, observed, mask):
        if observed.shape != (*tokens.shape[:2], 129):
            raise ValueError("Measured history schema differs")
        obs = observed.to(self.mlp[0].weight)
        states = obs[..., :123].reshape(*obs.shape[:2], 3, 41)
        valid = states[..., 20:40].bool().any(-1).any(-1)
        events = obs[..., 123:].reshape(*obs.shape[:2], 2, 3)
        valid = valid | events[..., -1].bool().any(-1)
        delta = self.mlp(torch.cat((native.to(obs), obs), -1)) * self.gate.tanh()
        return tokens + torch.where((mask & valid.to(mask.device))[..., None], delta.to(tokens), 0)
