import math
import torch
import torch.nn as nn
from typing import Optional

from .utils import zero_pad_linear, clone_with_noise, cosine_similarity_params


class AttentionHead(nn.Module):

    def __init__(self, d_model: int, d_head: int):
        super().__init__()
        self.d_head = d_head
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.o_proj = nn.Linear(d_head, d_model, bias=False)
        self.scale = d_head ** -0.5

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        return self.o_proj(out)


class DynamicMultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, d_head: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.heads = nn.ModuleList([AttentionHead(d_model, d_head) for _ in range(n_heads)])

        self.register_buffer("utility_scores", torch.zeros(n_heads))
        self._head_outputs: list[Optional[torch.Tensor]] = []

    @property
    def n_heads(self) -> int:
        return len(self.heads)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._head_outputs = []
        total = torch.zeros_like(x)
        for head in self.heads:
            h_out = head(x, mask)
            h_out.retain_grad()
            self._head_outputs.append(h_out)
            total = total + h_out
        return total

    def update_utility(self, ema_decay: float = 0.99) -> None:
        new_scores = torch.zeros(self.n_heads, device=self.utility_scores.device)
        for i, h_out in enumerate(self._head_outputs):
            if h_out is not None and h_out.grad is not None:
                grad_norm = h_out.grad.detach().norm()
                out_norm = h_out.detach().norm()
                new_scores[i] = grad_norm * out_norm

        if new_scores.max() > 0:
            new_scores = new_scores / new_scores.max()

        if self.utility_scores.shape[0] != self.n_heads:
            self.utility_scores = torch.zeros(self.n_heads, device=self.utility_scores.device)

        self.utility_scores = ema_decay * self.utility_scores + (1 - ema_decay) * new_scores
        self._head_outputs = []

    def grow_d_model(self, new_d_model: int) -> None:
        for head in self.heads:
            head.q_proj = zero_pad_linear(head.q_proj, new_d_model, self.d_head)
            head.k_proj = zero_pad_linear(head.k_proj, new_d_model, self.d_head)
            head.v_proj = zero_pad_linear(head.v_proj, new_d_model, self.d_head)
            head.o_proj = zero_pad_linear(head.o_proj, self.d_head, new_d_model)
        self.d_model = new_d_model

    def split_head(self, idx: int, noise_scale: float = 0.01) -> None:
        head = self.heads[idx]
        new_head = AttentionHead(self.d_model, self.d_head).to(head.q_proj.weight.device)

        with torch.no_grad():
            new_head.q_proj.weight.copy_(clone_with_noise(head.q_proj.weight, noise_scale))
            new_head.k_proj.weight.copy_(clone_with_noise(head.k_proj.weight, noise_scale))
            new_head.v_proj.weight.copy_(clone_with_noise(head.v_proj.weight, noise_scale))
            head.o_proj.weight.mul_(0.5)
            new_head.o_proj.weight.copy_(head.o_proj.weight)

        self.heads.append(new_head)
        self.utility_scores = torch.cat([
            self.utility_scores,
            self.utility_scores[idx:idx+1]
        ])

    def prune_head(self, idx: int) -> None:
        del self.heads[idx]
        self.utility_scores = torch.cat([
            self.utility_scores[:idx],
            self.utility_scores[idx+1:]
        ])

    def merge_heads(self, idx_a: int, idx_b: int) -> None:
        ha, hb = self.heads[idx_a], self.heads[idx_b]
        with torch.no_grad():
            ha.q_proj.weight.copy_((ha.q_proj.weight + hb.q_proj.weight) / 2)
            ha.k_proj.weight.copy_((ha.k_proj.weight + hb.k_proj.weight) / 2)
            ha.v_proj.weight.copy_((ha.v_proj.weight + hb.v_proj.weight) / 2)
            ha.o_proj.weight.copy_(ha.o_proj.weight + hb.o_proj.weight)
        self.prune_head(idx_b)

    def head_similarity(self, idx_a: int, idx_b: int) -> float:
        def flat_params(h):
            return torch.cat([h.q_proj.weight.flatten(), h.k_proj.weight.flatten(), h.v_proj.weight.flatten()])
        return cosine_similarity_params(flat_params(self.heads[idx_a]), flat_params(self.heads[idx_b]))
