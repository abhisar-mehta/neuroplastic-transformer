import logging
from dataclasses import dataclass, field

import torch

from .transformer import NeuroplasticTransformer

logger = logging.getLogger(__name__)


@dataclass
class ArchEvent:
    step: int
    action: str
    details: str
    params_before: int
    params_after: int


class PlasticityController:

    def __init__(self, model: NeuroplasticTransformer, config):
        self.model = model
        self.config = config
        self.history: list[ArchEvent] = []

    def maybe_step(self, global_step: int) -> bool:
        if global_step < self.config.plasticity_warmup_steps:
            return False
        if (global_step - self.config.plasticity_warmup_steps) % self.config.plasticity_interval != 0:
            return False

        changed = False
        changed |= self._prune_heads()
        changed |= self._merge_heads()
        changed |= self._prune_layers()
        changed |= self._split_heads()
        changed |= self._split_layers()
        changed |= self._grow_dimensions()

        if changed:
            summary = self.model.arch_summary()
            logger.info(
                f"[Step {global_step}] Arch changed: "
                f"d={summary['d_model']}, layers={summary['n_layers']}, "
                f"params={summary['total_params']:,}"
            )
        return changed

    def _prune_heads(self) -> bool:
        changed = False
        for layer in self.model.layers:
            attn = layer.attn
            if attn.n_heads <= 1:
                continue
            to_prune = []
            for i in range(attn.n_heads):
                if attn.utility_scores[i].item() < self.config.head_prune_threshold:
                    to_prune.append(i)
            if len(to_prune) >= attn.n_heads:
                to_prune = to_prune[:attn.n_heads - 1]
            for i in reversed(to_prune):
                self._log_event("head_prune", f"layer head {i}, utility={attn.utility_scores[i]:.4f}")
                attn.prune_head(i)
                changed = True
        return changed

    def _merge_heads(self) -> bool:
        changed = False
        for layer in self.model.layers:
            attn = layer.attn
            if attn.n_heads <= 1:
                continue
            merged = set()
            for i in range(attn.n_heads):
                if i in merged:
                    continue
                for j in range(i + 1, attn.n_heads):
                    if j in merged:
                        continue
                    sim = attn.head_similarity(i, j)
                    if sim > self.config.head_merge_sim_threshold:
                        self._log_event("head_merge", f"heads {i},{j}, sim={sim:.4f}")
                        attn.merge_heads(i, j)
                        merged.add(j)
                        changed = True
                        break
        return changed

    def _prune_layers(self) -> bool:
        changed = False
        if self.model.n_layers <= 1:
            return False
        to_prune = []
        for i, layer in enumerate(self.model.layers):
            if abs(layer.alpha.item()) < self.config.layer_prune_alpha_threshold:
                to_prune.append(i)
        if len(to_prune) >= self.model.n_layers:
            to_prune = to_prune[:self.model.n_layers - 1]
        for i in reversed(to_prune):
            self._log_event("layer_prune", f"layer {i}, alpha={self.model.layers[i].alpha.item():.4f}")
            self.model.prune_layer(i)
            changed = True
        return changed

    def _split_heads(self) -> bool:
        changed = False
        if self.model.param_count() >= self.config.max_params:
            return False
        for layer in self.model.layers:
            attn = layer.attn
            if attn.n_heads >= self.config.max_heads_per_layer:
                continue
            to_split = []
            for i in range(attn.n_heads):
                if attn.utility_scores[i].item() > self.config.head_split_threshold:
                    to_split.append(i)
            for i in to_split:
                if self.model.param_count() >= self.config.max_params:
                    break
                self._log_event("head_split", f"layer head {i}, utility={attn.utility_scores[i]:.4f}")
                attn.split_head(i)
                changed = True
        return changed

    def _split_layers(self) -> bool:
        changed = False
        if self.model.param_count() >= self.config.max_params:
            return False
        if self.model.n_layers >= self.config.max_layers:
            return False

        complexities = torch.tensor([l.complexity_score.item() for l in self.model.layers])
        if complexities.max() > 0:
            complexities = complexities / complexities.max()

        to_split = []
        for i, c in enumerate(complexities):
            if c.item() > self.config.layer_split_threshold:
                to_split.append(i)

        for i in reversed(to_split):
            if self.model.param_count() >= self.config.max_params:
                break
            if self.model.n_layers >= self.config.max_layers:
                break
            self._log_event("layer_split", f"layer {i}, complexity={complexities[i]:.4f}")
            self.model.split_layer(i)
            changed = True
        return changed

    def _grow_dimensions(self) -> bool:
        if self.model.param_count() >= self.config.max_params:
            return False
        if self.model.d_model >= self.config.max_d_model:
            return False

        total_heads = 0
        saturated_heads = 0
        for layer in self.model.layers:
            attn = layer.attn
            total_heads += attn.n_heads
            for i in range(attn.n_heads):
                if attn.utility_scores[i].item() > self.config.head_split_threshold:
                    saturated_heads += 1

        if total_heads == 0:
            return False
        saturation_ratio = saturated_heads / total_heads
        if saturation_ratio < self.config.dim_growth_saturation:
            return False

        new_d = min(self.model.d_model + self.config.dim_growth_increment, self.config.max_d_model)
        if new_d == self.model.d_model:
            return False

        self._log_event("dim_growth", f"d_model {self.model.d_model} -> {new_d}")
        self.model.grow_d_model(new_d)
        return True

    def _log_event(self, action: str, details: str) -> None:
        event = ArchEvent(
            step=0,
            action=action,
            details=details,
            params_before=self.model.param_count(),
            params_after=0,
        )
        self.history.append(event)
        logger.info(f"  [Plasticity] {action}: {details}")
