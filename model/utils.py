import torch
import torch.nn as nn
from typing import Optional


def zero_pad_linear(linear: nn.Linear, new_in: int, new_out: int) -> nn.Linear:
    old_out, old_in = linear.weight.shape
    assert new_in >= old_in and new_out >= old_out

    new_linear = nn.Linear(new_in, new_out, bias=linear.bias is not None, device=linear.weight.device)
    nn.init.zeros_(new_linear.weight)
    if new_linear.bias is not None:
        nn.init.zeros_(new_linear.bias)

    with torch.no_grad():
        new_linear.weight[:old_out, :old_in].copy_(linear.weight)
        if linear.bias is not None and new_linear.bias is not None:
            new_linear.bias[:old_out].copy_(linear.bias)

    return new_linear


def zero_pad_embedding(emb: nn.Embedding, new_dim: int) -> nn.Embedding:
    vocab_size, old_dim = emb.weight.shape
    assert new_dim >= old_dim

    new_emb = nn.Embedding(vocab_size, new_dim, device=emb.weight.device)
    nn.init.zeros_(new_emb.weight)
    with torch.no_grad():
        new_emb.weight[:, :old_dim].copy_(emb.weight)
    return new_emb


def zero_pad_layer_norm(ln: nn.LayerNorm, new_dim: int) -> nn.LayerNorm:
    old_dim = ln.normalized_shape[0]
    assert new_dim >= old_dim

    new_ln = nn.LayerNorm(new_dim, elementwise_affine=ln.elementwise_affine, device=ln.weight.device)
    if ln.elementwise_affine:
        with torch.no_grad():
            new_ln.weight[:old_dim].copy_(ln.weight)
            new_ln.bias[:old_dim].copy_(ln.bias)
            new_ln.weight[old_dim:].fill_(1.0)
            new_ln.bias[old_dim:].fill_(0.0)
    return new_ln


def clone_with_noise(param: torch.Tensor, noise_scale: float = 0.01) -> torch.Tensor:
    return param.clone() + torch.randn_like(param) * noise_scale


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def cosine_similarity_params(p1: torch.Tensor, p2: torch.Tensor) -> float:
    v1 = p1.flatten().float()
    v2 = p2.flatten().float()
    return torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
