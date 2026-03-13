#!/usr/bin/env python3

import sys
import torch
from pathlib import Path
from transformers import GPT2Tokenizer

sys.path.insert(0, str(Path(__file__).parent))

from model.transformer import NeuroplasticTransformer, DynamicTransformerLayer
from model.attention import DynamicMultiHeadAttention, AttentionHead
from training.config import NeuroplasticConfig


def build_model_from_state_dict(state_dict, config_dict):
    import re

    layer_indices = set()
    for k in state_dict:
        m = re.match(r"layers\.(\d+)\.", k)
        if m:
            layer_indices.add(int(m.group(1)))
    n_layers = len(layer_indices)

    heads_per_layer = []
    for i in range(n_layers):
        heads = set()
        for k in state_dict:
            m = re.match(rf"layers\.{i}\.attn\.heads\.(\d+)\.", k)
            if m:
                heads.add(int(m.group(1)))
        heads_per_layer.append(len(heads))

    d_model = state_dict["token_emb.weight"].shape[1]
    vocab_size = state_dict["token_emb.weight"].shape[0]
    max_seq_len = state_dict["pos_emb.weight"].shape[0]
    d_head = config_dict.get("d_head", 64)
    ffn_mult = config_dict.get("ffn_mult", 4.0)

    config = NeuroplasticConfig(
        d_model=d_model,
        d_head=d_head,
        n_heads=heads_per_layer[0],
        n_layers=1,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        ffn_mult=ffn_mult,
    )

    model = NeuroplasticTransformer(config)
    model.layers = torch.nn.ModuleList()

    for i in range(n_layers):
        layer = DynamicTransformerLayer(
            d_model=d_model,
            n_heads=heads_per_layer[i],
            d_head=d_head,
            ffn_mult=ffn_mult,
        )
        model.layers.append(layer)

    model.load_state_dict(state_dict, strict=False)
    return model, config


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=0.9, device="cpu"):
    model.eval()
    _orig_retain = torch.Tensor.retain_grad
    torch.Tensor.retain_grad = lambda self: None
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    if input_ids.shape[1] >= model.config.max_seq_len:
        input_ids = input_ids[:, -model.config.max_seq_len + 1 :]

    for _ in range(max_new_tokens):
        if input_ids.shape[1] >= model.config.max_seq_len:
            break

        logits = model(input_ids)
        next_logits = logits[:, -1, :] / temperature

        if top_k > 0:
            topk_vals, _ = torch.topk(next_logits, top_k)
            next_logits[next_logits < topk_vals[:, -1:]] = float("-inf")

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[sorted_mask] = float("-inf")
            next_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    torch.Tensor.retain_grad = _orig_retain
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Chat with a NeuroplasticTransformer")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(__file__).parent.parent / "portig-results" / "checkpoints" / "step_30000.pt"),
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    print("Rebuilding model from state dict...")
    model, config = build_model_from_state_dict(ckpt["model_state"], ckpt["config"])
    model = model.to(args.device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {len(model.layers)} layers, d_model={config.d_model}, {n_params:,} params")
    print(f"Heads per layer: {[layer.attn.n_heads for layer in model.layers]}")
    print(f"Device: {args.device} | temp={args.temperature} top_k={args.top_k} top_p={args.top_p}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    print("\nReady! Type a prompt (or 'quit' to exit).\n")

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        output = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=args.device,
        )
        print(f"\n{output}\n")


if __name__ == "__main__":
    main()
