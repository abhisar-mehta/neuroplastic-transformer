#!/usr/bin/env python3

import argparse
import logging
import os
import sys

import torch
import torch.distributed as dist

from training.config import NeuroplasticConfig
from training.trainer import Trainer


def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        return rank
    return 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Train a Neuroplastic Transformer")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--plasticity-interval", type=int, default=None)
    parser.add_argument("--plasticity-warmup", type=int, default=None)
    args = parser.parse_args()

    rank = setup_distributed()

    handlers = []
    if rank == 0:
        handlers = [
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("training.log"),
        ]
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )

    config = NeuroplasticConfig()

    if args.max_steps is not None:
        config.max_steps = args.max_steps
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.d_model is not None:
        config.d_model = args.d_model
    if args.n_heads is not None:
        config.n_heads = args.n_heads
    if args.n_layers is not None:
        config.n_layers = args.n_layers
    if args.seq_len is not None:
        config.seq_len = args.seq_len
        config.max_seq_len = args.seq_len
    if args.wandb:
        config.wandb_enabled = True
    if args.save_dir is not None:
        config.save_dir = args.save_dir
    if args.plasticity_interval is not None:
        config.plasticity_interval = args.plasticity_interval
    if args.plasticity_warmup is not None:
        config.plasticity_warmup_steps = args.plasticity_warmup

    if rank == 0:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        logging.info(f"Config: {vars(config)}")
        logging.info(f"GPUs: {world_size}, Device: cuda:{int(os.environ.get('LOCAL_RANK', 0))}")

    trainer = Trainer(config)
    trainer.train()

    if rank == 0:
        logging.info(f"npviz data saved to {config.save_dir}/")
        logging.info(f"View with: python -m npviz serve {config.save_dir}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
