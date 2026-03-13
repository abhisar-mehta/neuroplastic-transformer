import logging
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from model.transformer import NeuroplasticTransformer
from model.plasticity import PlasticityController
from training.config import NeuroplasticConfig
from training.data import create_dataloader

sys.path.insert(0, os.path.expanduser("~"))
from npviz import Recorder
from npviz.schema import RewireEvent, ImportanceSnapshot

logger = logging.getLogger(__name__)

_EVENT_TYPE_MAP = {
    "head_split": "grow_head",
    "head_prune": "prune_head",
    "head_merge": "prune_head",
    "layer_split": "grow_layer",
    "layer_prune": "prune_layer",
    "dim_growth": "reconnect",
}


class Trainer:
    def __init__(self, config: NeuroplasticConfig):
        self.config = config

        self.distributed = dist.is_initialized()
        if self.distributed:
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
        else:
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.is_main = self.rank == 0

        self.model = NeuroplasticTransformer(config).to(self.device)
        self.controller = PlasticityController(self.model, config)
        self.optimizer = self._build_optimizer()
        self.scaler = GradScaler(self.device.type, enabled=(self.device.type == "cuda"))

        self.ddp_model = self._wrap_ddp()

        self.global_step = 0
        self.arch_history: list[dict] = []
        self._last_loss: float = 0.0

        self.recorder = None
        if self.is_main:
            self.recorder = Recorder(config.save_dir)
            self.recorder.attach(self.model)

        self.wandb_run = None
        if config.wandb_enabled and self.is_main:
            try:
                import wandb
                self.wandb_run = wandb.init(project=config.wandb_project, config=vars(config))
            except Exception as e:
                logger.warning(f"wandb init failed: {e}")

        if self.is_main:
            logger.info(
                f"Model initialized: {self.model.param_count():,} params on {self.device}, "
                f"world_size={self.world_size}"
            )

    def _wrap_ddp(self) -> nn.Module:
        if self.distributed:
            return DDP(
                self.model,
                device_ids=[self.local_rank],
                find_unused_parameters=True,
            )
        return self.model

    def _rebuild_ddp(self) -> None:
        if self.distributed:
            del self.ddp_model
            self.ddp_model = self._wrap_ddp()

    def _build_optimizer(self) -> torch.optim.AdamW:
        decay_params = []
        no_decay_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "bias" in name or "ln" in name or "alpha" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        return torch.optim.AdamW([
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=self.config.lr)

    def _rebuild_optimizer(self) -> None:
        old_id_to_state = {}
        for p, state in self.optimizer.state.items():
            old_id_to_state[id(p)] = state

        self.optimizer = self._build_optimizer()

        for group in self.optimizer.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in old_id_to_state:
                    self.optimizer.state[p] = old_id_to_state[pid]

    def _sync_utility_scores(self) -> None:
        if not self.distributed:
            return
        for layer in self.model.layers:
            scores = layer.attn.utility_scores.clone()
            dist.all_reduce(scores, op=dist.ReduceOp.AVG)
            layer.attn.utility_scores.copy_(scores)
            comp = layer.complexity_score.clone()
            dist.all_reduce(comp, op=dist.ReduceOp.AVG)
            layer.complexity_score.copy_(comp)
            alpha_data = layer.alpha.data.clone()
            dist.broadcast(alpha_data, src=0)
            layer.alpha.data.copy_(alpha_data)

    def _lr_schedule(self) -> float:
        step = self.global_step
        warmup = self.config.warmup_steps
        max_steps = self.config.max_steps
        if step < warmup:
            return self.config.lr * step / warmup
        progress = (step - warmup) / max(1, max_steps - warmup)
        return self.config.lr * 0.5 * (1 + math.cos(math.pi * progress))

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _log_rewire_events(self, events_before: int) -> None:
        if not self.is_main or self.recorder is None:
            return
        for event in self.controller.history[events_before:]:
            layer_idx = 0
            head_idx = None
            details = event.details
            if "layer" in event.action:
                parts = details.split(",")[0].split()
                for i, p in enumerate(parts):
                    if p == "layer":
                        layer_idx = int(parts[i + 1])
                        break
            else:
                if "head" in details:
                    parts = details.split(",")[0].split()
                    for i, p in enumerate(parts):
                        if p == "head":
                            head_idx = int(parts[i + 1]) if i + 1 < len(parts) else None
                            break

            npviz_type = _EVENT_TYPE_MAP.get(event.action, "reconnect")
            self.recorder.log_rewire(RewireEvent(
                step=self.global_step,
                event_type=npviz_type,
                layer_idx=layer_idx,
                head_idx=head_idx,
                reason=f"{event.action}: {details}",
                loss_before=self._last_loss,
            ))

    def _log_importance(self) -> None:
        if not self.is_main or self.recorder is None:
            return
        scores = []
        for layer in self.model.layers:
            scores.append(layer.attn.utility_scores.tolist())
        self.recorder.log_importance(ImportanceSnapshot(
            step=self.global_step,
            scores=scores,
        ))

    def train(self) -> None:
        dataloader = create_dataloader(self.config, rank=self.rank, world_size=self.world_size)
        data_iter = iter(dataloader)

        self.model.train()
        pbar = tqdm(total=self.config.max_steps, desc="Training", disable=not self.is_main)
        running_loss = 0.0
        micro_step = 0

        while self.global_step < self.config.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
                logits = self.ddp_model(input_ids)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                )
                loss = loss / self.config.grad_accum_steps

            self.scaler.scale(loss).backward()
            self.model.update_utilities(self.config.utility_ema_decay)

            micro_step += 1
            running_loss += loss.item() * self.config.grad_accum_steps

            if micro_step % self.config.grad_accum_steps != 0:
                continue

            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm).item()

            lr = self._lr_schedule()
            self._set_lr(lr)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

            self.global_step += 1
            avg_loss = running_loss / self.config.grad_accum_steps
            running_loss = 0.0
            self._last_loss = avg_loss

            self._sync_utility_scores()
            events_before = len(self.controller.history)
            arch_changed = self.controller.maybe_step(self.global_step)
            if arch_changed:
                self._rebuild_optimizer()
                self._rebuild_ddp()
                self._log_rewire_events(events_before)
                if self.is_main and self.recorder:
                    self.recorder.log_snapshot(self.global_step, self.model)
                summary = self.model.arch_summary()
                self.arch_history.append({"step": self.global_step, **summary})

            if self.global_step % self.config.log_interval == 0:
                if self.distributed:
                    loss_tensor = torch.tensor([avg_loss], device=self.device)
                    dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
                    avg_loss = loss_tensor.item()

                if self.is_main:
                    summary = self.model.arch_summary()
                    n_heads_total = sum(l["n_heads"] for l in summary["layers"])

                    if self.recorder:
                        self.recorder.log_metrics(self.global_step, avg_loss, grad_norm, lr)
                        self._log_importance()
                        self.recorder.log_snapshot(self.global_step, self.model)

                    pbar.set_postfix(
                        loss=f"{avg_loss:.4f}",
                        params=f"{summary['total_params']/1e6:.1f}M",
                        layers=summary["n_layers"],
                        heads=n_heads_total,
                    )

                    if self.wandb_run:
                        import wandb
                        wandb.log({
                            "loss": avg_loss, "lr": lr, "grad_norm": grad_norm,
                            "params": summary["total_params"],
                            "n_layers": summary["n_layers"],
                            "d_model": summary["d_model"],
                            "total_heads": n_heads_total,
                        }, step=self.global_step)

                    logger.info(
                        f"Step {self.global_step}: loss={avg_loss:.4f}, lr={lr:.2e}, "
                        f"params={summary['total_params']:,}, layers={summary['n_layers']}, "
                        f"heads={n_heads_total}"
                    )

            if self.global_step % self.config.save_interval == 0:
                self._save_checkpoint()

            pbar.update(1)

        pbar.close()
        self._save_checkpoint()
        if self.recorder:
            self.recorder.close()
        if self.is_main:
            logger.info("Training complete.")

    def _save_checkpoint(self) -> None:
        if not self.is_main:
            return
        os.makedirs(self.config.save_dir, exist_ok=True)
        path = os.path.join(self.config.save_dir, f"step_{self.global_step}.pt")
        torch.save({
            "step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": vars(self.config),
            "arch_history": self.arch_history,
            "plasticity_history": [
                {"step": e.step, "action": e.action, "details": e.details}
                for e in self.controller.history
            ],
        }, path)
        logger.info(f"Saved checkpoint: {path}")
