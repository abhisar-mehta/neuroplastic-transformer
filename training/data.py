import os
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader


class BinaryTokenDataset(Dataset):

    def __init__(self, data_path: str, seq_len: int, rank: int = 0, world_size: int = 1):
        self.seq_len = seq_len
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        n_chunks = len(self.data) // (seq_len + 1)
        self.n_samples = n_chunks // world_size
        self.offset = self.n_samples * rank * (seq_len + 1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = self.offset + idx * (self.seq_len + 1)
        chunk = self.data[start:start + self.seq_len + 1].astype(np.int64)
        return {
            "input_ids": torch.from_numpy(chunk[:-1]),
            "labels": torch.from_numpy(chunk[1:]),
        }


class FineWebEduDataset(IterableDataset):

    def __init__(self, config, rank: int = 0, world_size: int = 1):
        self.seq_len = config.seq_len
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.config = config
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        from datasets import load_dataset
        ds = load_dataset(
            self.config.dataset_name,
            name=self.config.dataset_subset,
            split="train",
            streaming=True,
        )
        buffer = []
        for idx, example in enumerate(ds):
            if idx % self.world_size != self.rank:
                continue
            tokens = self.tokenizer.encode(example["text"])
            buffer.extend(tokens)
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len:]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }


def create_dataloader(config, rank: int = 0, world_size: int = 1) -> DataLoader:
    data_path = getattr(config, "data_path", "data/train.bin")
    if os.path.exists(data_path):
        dataset = BinaryTokenDataset(data_path, config.seq_len, rank, world_size)
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=4,
        )
    else:
        dataset = FineWebEduDataset(config, rank=rank, world_size=world_size)
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            num_workers=2,
            pin_memory=True,
            prefetch_factor=4,
        )
