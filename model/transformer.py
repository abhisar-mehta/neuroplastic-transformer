import math
import torch
import torch.nn as nn
from typing import Optional

from .attention import DynamicMultiHeadAttention
from .utils import zero_pad_linear, zero_pad_layer_norm, zero_pad_embedding, count_parameters


class DynamicTransformerLayer(nn.Module):

    def __init__(self, d_model: int, n_heads: int, d_head: int = 64, ffn_mult: float = 4.0, alpha_init: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.attn = DynamicMultiHeadAttention(d_model, n_heads, d_head)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        d_ff = int(d_model * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.register_buffer("complexity_score", torch.tensor(0.0))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.attn(self.ln1(x), mask)
        x = x + self.alpha * attn_out
        ff_out = self.ffn(self.ln2(x))
        x = x + self.alpha * ff_out
        return x

    def update_complexity(self, ema_decay: float = 0.99) -> None:
        total_grad = 0.0
        count = 0
        for p in self.parameters():
            if p.grad is not None:
                total_grad += p.grad.detach().norm().item()
                count += 1
        if count > 0:
            score = total_grad / count
            self.complexity_score = ema_decay * self.complexity_score + (1 - ema_decay) * score

    def grow_d_model(self, new_d_model: int, ffn_mult: float = 4.0) -> None:
        old_d = self.d_model
        self.attn.grow_d_model(new_d_model)
        self.ln1 = zero_pad_layer_norm(self.ln1, new_d_model)
        self.ln2 = zero_pad_layer_norm(self.ln2, new_d_model)

        new_d_ff = int(new_d_model * ffn_mult)
        old_d_ff = self.ffn[0].out_features
        self.ffn[0] = zero_pad_linear(self.ffn[0], new_d_model, new_d_ff)
        self.ffn[2] = zero_pad_linear(self.ffn[2], new_d_ff, new_d_model)

        self.d_model = new_d_model


class NeuroplasticTransformer(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_model = config.d_model

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(0.1)

        self.layers = nn.ModuleList([
            DynamicTransformerLayer(config.d_model, config.n_heads, config.d_head, config.ffn_mult)
            for _ in range(config.n_layers)
        ])

        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        for layer in self.layers:
            for p in layer.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def heads_per_layer(self) -> list[int]:
        return [layer.attn.n_heads for layer in self.layers]

    @property
    def params_per_layer(self) -> list[int]:
        return [count_parameters(layer) for layer in self.layers]

    @property
    def total_params(self) -> int:
        return count_parameters(self)

    @property
    def connections(self) -> list[tuple[int, int]]:
        return []

    def param_count(self) -> int:
        return count_parameters(self)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        positions = torch.arange(S, device=input_ids.device).unsqueeze(0)

        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.drop(x)

        mask = torch.triu(torch.full((S, S), float("-inf"), device=x.device), diagonal=1)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.ln_f(x)
        return self.lm_head(x)

    def update_utilities(self, ema_decay: float = 0.99) -> None:
        for layer in self.layers:
            layer.attn.update_utility(ema_decay)
            layer.update_complexity(ema_decay)

    def grow_d_model(self, new_d_model: int) -> None:
        old_d = self.d_model

        self.token_emb = zero_pad_embedding(self.token_emb, new_d_model)
        self.pos_emb = zero_pad_embedding(self.pos_emb, new_d_model)
        self.ln_f = zero_pad_layer_norm(self.ln_f, new_d_model)

        for layer in self.layers:
            layer.grow_d_model(new_d_model, self.config.ffn_mult)

        self.lm_head = nn.Linear(new_d_model, self.config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.d_model = new_d_model
        self.config.d_model = new_d_model

    def split_layer(self, idx: int) -> None:
        import copy
        new_layer = copy.deepcopy(self.layers[idx])
        new_layer.alpha = nn.Parameter(torch.tensor(0.0, device=new_layer.alpha.device))
        new_layer.complexity_score = torch.tensor(0.0, device=new_layer.complexity_score.device)
        for i in range(new_layer.attn.n_heads):
            new_layer.attn.utility_scores[i] = 0.0
        self.layers.insert(idx + 1, new_layer)

    def prune_layer(self, idx: int) -> None:
        del self.layers[idx]

    def arch_summary(self) -> dict:
        layer_info = []
        for i, layer in enumerate(self.layers):
            layer_info.append({
                "idx": i,
                "n_heads": layer.attn.n_heads,
                "alpha": layer.alpha.item(),
                "complexity": layer.complexity_score.item(),
                "head_utilities": layer.attn.utility_scores.tolist(),
            })
        return {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "total_params": self.param_count(),
            "layers": layer_info,
        }
