"""Encode one history token per 32-step chunk.

Tokens follow the 256 condition tokens in the Cosmos text span. Cosmos has no
per-token text mask, so empty slots carry a learned null token instead.
Initialization avoids two simultaneously-zero factors: the MLP is randomly
initialized; age and type embeddings start at zero as single additive factors.
"""

import torch
import torch.nn as nn

CHUNK_STEPS = 32
NATIVE_DIM = 14


class ChunkHistoryEncoder(nn.Module):
    def __init__(self, max_chunks, output_dim, *, native_dim=NATIVE_DIM, device=None):
        super().__init__()
        self.max_chunks = int(max_chunks)
        self.native_dim = int(native_dim)
        if self.native_dim not in (14, 20, 40):
            raise ValueError("History supports joint14 or absolute EE20")
        width = (CHUNK_STEPS + 1) * self.native_dim
        self.mlp = nn.Sequential(
            nn.Linear(width, output_dim, device=device),
            nn.GELU(),
            nn.Linear(output_dim, output_dim, device=device),
        )
        self.age_embed = nn.Parameter(torch.zeros(self.max_chunks, output_dim, device=device))
        self.type_embed = nn.Parameter(torch.zeros(output_dim, device=device))
        self.null_history = nn.Parameter(torch.zeros(output_dim, device=device))

    def forward(self, chunks, chunk_state, mask):
        """Most-recent-first chunks [B,K,32,D], start states [B,K,D], bool [B,K]."""
        batch = chunks.shape[0]
        if (
            chunks.shape != (batch, self.max_chunks, CHUNK_STEPS, self.native_dim)
            or chunk_state.shape != (batch, self.max_chunks, self.native_dim)
            or mask.shape != (batch, self.max_chunks)
            or mask.dtype != torch.bool
        ):
            raise ValueError("chunk history input shape/mask mismatch")
        features = torch.cat((chunks.flatten(2), chunk_state), dim=-1).float()
        tokens = self.mlp(features) + self.age_embed + self.type_embed
        return torch.where(mask[..., None], tokens, self.null_history.expand_as(tokens))
