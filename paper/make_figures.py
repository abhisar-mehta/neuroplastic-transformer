#!/usr/bin/env python3
"""Generate all figures for the neuroplastic transformer paper."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

DATA = Path("/home/abmehta/portig-results/checkpoints")
OUT = Path("/home/abmehta/portig/paper/figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Load data
metrics = [json.loads(l) for l in open(DATA / "metrics.jsonl")]
snapshots = [json.loads(l) for l in open(DATA / "snapshots.jsonl")]
events = [json.loads(l) for l in open(DATA / "events.jsonl")]
importance = [json.loads(l) for l in open(DATA / "importance.jsonl")]

steps_m = [m["step"] for m in metrics]
losses = [m["loss"] for m in metrics]
grad_norms = [m["grad_norm"] for m in metrics]
lrs = [m["learning_rate"] for m in metrics]

# Deduplicate snapshots by step (take first)
seen = set()
snaps_dedup = []
for s in snapshots:
    if s["step"] not in seen:
        seen.add(s["step"])
        snaps_dedup.append(s)
snapshots = snaps_dedup

steps_s = [s["step"] for s in snapshots]
n_layers = [s["n_layers"] for s in snapshots]
total_params = [s["total_params"] for s in snapshots]
total_heads = [sum(s["heads_per_layer"]) for s in snapshots]


# ── Figure 1: Training loss curve with architecture events ──
fig, ax1 = plt.subplots(figsize=(5.5, 2.8))
ax1.plot(steps_m, losses, color="#2c3e50", linewidth=0.8, label="Cross-entropy loss")
ax1.set_xlabel("Training step")
ax1.set_ylabel("Loss", color="#2c3e50")
ax1.tick_params(axis="y", labelcolor="#2c3e50")
ax1.set_xlim(0, 30000)
ax1.set_ylim(3.5, 11)

# Mark plasticity events as vertical lines
event_steps = sorted(set(e["step"] for e in events))
for es in event_steps:
    ax1.axvline(x=es, color="#e74c3c", alpha=0.15, linewidth=0.5)

ax1.legend(loc="upper right")
red_line = mpatches.Patch(color="#e74c3c", alpha=0.3, label="Plasticity event")
ax1.legend(handles=[plt.Line2D([0], [0], color="#2c3e50", lw=0.8, label="Cross-entropy loss"), red_line], loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "loss_curve.pdf")
print("Saved loss_curve.pdf")
plt.close()


# ── Figure 2: Architecture growth (layers, params, heads) ──
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.5, 5.0), sharex=True)

ax1.step(steps_s, n_layers, where="post", color="#2980b9", linewidth=1.0)
ax1.set_ylabel("Layers")
ax1.set_ylim(0, 22)
ax1.grid(axis="y", alpha=0.3)

ax2.step(steps_s, [p / 1e6 for p in total_params], where="post", color="#27ae60", linewidth=1.0)
ax2.set_ylabel("Parameters (M)")
ax2.set_ylim(5, 12)
ax2.grid(axis="y", alpha=0.3)

ax3.step(steps_s, total_heads, where="post", color="#8e44ad", linewidth=1.0)
ax3.set_ylabel("Total heads")
ax3.set_xlabel("Training step")
ax3.set_xlim(0, 30000)
ax3.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "arch_growth.pdf")
print("Saved arch_growth.pdf")
plt.close()


# ── Figure 3: Event timeline (scatter by type) ──
event_types = ["grow_layer", "prune_layer", "grow_head", "prune_head"]
colors = {"grow_layer": "#27ae60", "prune_layer": "#e74c3c", "grow_head": "#2980b9", "prune_head": "#e67e22"}
labels = {"grow_layer": "Layer split", "prune_layer": "Layer prune", "grow_head": "Head split", "prune_head": "Head merge/prune"}

fig, ax = plt.subplots(figsize=(5.5, 1.8))
for i, et in enumerate(event_types):
    ev_steps = [e["step"] for e in events if e["event_type"] == et]
    ax.scatter(ev_steps, [i] * len(ev_steps), c=colors[et], s=8, alpha=0.6, label=labels[et], edgecolors="none")

ax.set_yticks(range(len(event_types)))
ax.set_yticklabels([labels[et] for et in event_types])
ax.set_xlabel("Training step")
ax.set_xlim(0, 30000)
ax.set_title("Structural modification timeline")
fig.tight_layout()
fig.savefig(OUT / "event_timeline.pdf")
print("Saved event_timeline.pdf")
plt.close()


# ── Figure 4: Gradient norm and learning rate ──
fig, ax1 = plt.subplots(figsize=(5.5, 2.2))
ax1.plot(steps_m, grad_norms, color="#e67e22", linewidth=0.6, alpha=0.8)
ax1.set_xlabel("Training step")
ax1.set_ylabel("Gradient norm", color="#e67e22")
ax1.tick_params(axis="y", labelcolor="#e67e22")
ax1.set_xlim(0, 30000)

ax2 = ax1.twinx()
ax2.plot(steps_m, lrs, color="#3498db", linewidth=0.8)
ax2.set_ylabel("Learning rate", color="#3498db")
ax2.tick_params(axis="y", labelcolor="#3498db")
ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

fig.tight_layout()
fig.savefig(OUT / "grad_lr.pdf")
print("Saved grad_lr.pdf")
plt.close()


# ── Figure 5: Final architecture heatmap (heads per layer with alpha) ──
final_snap = snapshots[-1]
final_heads = final_snap["heads_per_layer"]
# Get alpha values from checkpoint
import sys
sys.path.insert(0, "/home/abmehta/portig")
import torch
ckpt = torch.load(DATA / "step_30000.pt", map_location="cpu", weights_only=False)
sd = ckpt["model_state"]
alphas = [sd[f"layers.{i}.alpha"].item() for i in range(len(final_heads))]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 2.5), sharex=True)

bars1 = ax1.bar(range(len(final_heads)), final_heads, color=["#8e44ad" if h > 2 else "#bdc3c7" for h in final_heads], edgecolor="white", linewidth=0.5)
ax1.set_ylabel("Heads")
ax1.set_ylim(0, 5)
ax1.set_title("Final architecture (step 30,000)")

bar_colors = ["#27ae60" if a > 0 else "#e74c3c" for a in alphas]
ax2.bar(range(len(alphas)), alphas, color=bar_colors, edgecolor="white", linewidth=0.5)
ax2.set_ylabel("Alpha")
ax2.set_xlabel("Layer index")
ax2.axhline(y=0, color="black", linewidth=0.3)
ax2.set_xticks(range(len(alphas)))

fig.tight_layout()
fig.savefig(OUT / "final_arch.pdf")
print("Saved final_arch.pdf")
plt.close()


# ── Figure 6: Heads-per-layer evolution as stacked area ──
# Sample snapshots at key steps
key_steps = [0, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 25000, 27500, 30000]
key_snaps = []
for ks in key_steps:
    matches = [s for s in snapshots if s["step"] == ks]
    if matches:
        key_snaps.append(matches[0])

fig, ax = plt.subplots(figsize=(5.5, 2.8))
max_layers = max(s["n_layers"] for s in key_snaps)
for ks_snap in key_snaps:
    hpl = ks_snap["heads_per_layer"]
    padded = hpl + [0] * (max_layers - len(hpl))
    ax.barh(ks_snap["step"], len(hpl), height=800, color="#2980b9", alpha=0.6, edgecolor="white", linewidth=0.3)

# Better: show as a 2D image
# Build matrix: step x layer_idx -> n_heads (0 if layer doesn't exist)
all_steps = sorted(set(s["step"] for s in snapshots))
# Sample every 500 steps
sampled = [s for s in snapshots if s["step"] % 500 == 0]
mat = np.zeros((len(sampled), max(s["n_layers"] for s in sampled)))
step_labels = []
for i, s in enumerate(sampled):
    for j, h in enumerate(s["heads_per_layer"]):
        mat[i, j] = h
    step_labels.append(s["step"])

plt.close()
fig, ax = plt.subplots(figsize=(5.5, 3.5))
im = ax.imshow(mat.T, aspect="auto", cmap="YlOrRd", interpolation="nearest", origin="lower", vmin=0, vmax=4)
ax.set_xlabel("Training step")
ax.set_ylabel("Layer index")
# Set x ticks to show actual steps
tick_positions = list(range(0, len(step_labels), max(1, len(step_labels) // 8)))
ax.set_xticks(tick_positions)
ax.set_xticklabels([str(step_labels[t]) for t in tick_positions], rotation=45)
ax.set_title("Heads per layer over training")
plt.colorbar(im, ax=ax, label="Number of heads", shrink=0.8)
fig.tight_layout()
fig.savefig(OUT / "heads_heatmap.pdf")
print("Saved heads_heatmap.pdf")
plt.close()


# ── Figure 7: Loss vs parameters scatter ──
# Align metrics and snapshots by step
param_at_step = {}
for s in snapshots:
    param_at_step[s["step"]] = s["total_params"]
# Forward fill
last_p = snapshots[0]["total_params"]
aligned_params = []
aligned_losses = []
for m in metrics:
    if m["step"] in param_at_step:
        last_p = param_at_step[m["step"]]
    aligned_params.append(last_p)
    aligned_losses.append(m["loss"])

fig, ax = plt.subplots(figsize=(5.5, 2.5))
sc = ax.scatter([p / 1e6 for p in aligned_params], aligned_losses, c=steps_m, cmap="viridis", s=3, alpha=0.6, edgecolors="none")
ax.set_xlabel("Parameters (M)")
ax.set_ylabel("Loss")
ax.set_title("Loss vs. model size (color = training step)")
plt.colorbar(sc, ax=ax, label="Step", shrink=0.8)
fig.tight_layout()
fig.savefig(OUT / "loss_vs_params.pdf")
print("Saved loss_vs_params.pdf")
plt.close()

print("\nAll figures generated.")
