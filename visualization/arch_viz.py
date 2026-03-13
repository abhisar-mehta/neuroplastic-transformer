import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def plot_architecture_evolution(arch_history: list[dict], save_path: str = "arch_evolution.png") -> None:
    if not arch_history:
        print("No architecture history to plot.")
        return

    steps = [h["step"] for h in arch_history]
    params = [h["total_params"] / 1e6 for h in arch_history]
    n_layers = [h["n_layers"] for h in arch_history]
    d_models = [h["d_model"] for h in arch_history]
    total_heads = [sum(l["n_heads"] for l in h["layers"]) for h in arch_history]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Neuroplastic Transformer — Architecture Evolution", fontsize=14)

    axes[0, 0].plot(steps, params, "b-o", markersize=3)
    axes[0, 0].set_ylabel("Parameters (M)")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_title("Total Parameters")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(steps, n_layers, "r-o", markersize=3)
    axes[0, 1].set_ylabel("Layers")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_title("Number of Layers")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(steps, total_heads, "g-o", markersize=3)
    axes[1, 0].set_ylabel("Total Heads")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_title("Total Attention Heads")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(steps, d_models, "m-o", markersize=3)
    axes[1, 1].set_ylabel("d_model")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_title("Model Dimension")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved architecture evolution plot to {save_path}")
    plt.close()


def plot_layer_detail(arch_history: list[dict], save_path: str = "layer_detail.png") -> None:
    if not arch_history:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Per-Layer Details Over Training", fontsize=14)

    steps = [h["step"] for h in arch_history]
    max_layers = max(h["n_layers"] for h in arch_history)
    for layer_idx in range(max_layers):
        heads = []
        layer_steps = []
        for h in arch_history:
            if layer_idx < len(h["layers"]):
                heads.append(h["layers"][layer_idx]["n_heads"])
                layer_steps.append(h["step"])
        if heads:
            ax1.plot(layer_steps, heads, "-", label=f"Layer {layer_idx}", alpha=0.7)
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Heads")
    ax1.set_title("Heads per Layer")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(True, alpha=0.3)

    for layer_idx in range(max_layers):
        alphas = []
        layer_steps = []
        for h in arch_history:
            if layer_idx < len(h["layers"]):
                alphas.append(h["layers"][layer_idx]["alpha"])
                layer_steps.append(h["step"])
        if alphas:
            ax2.plot(layer_steps, alphas, "-", label=f"Layer {layer_idx}", alpha=0.7)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Alpha")
    ax2.set_title("Residual Alpha per Layer")
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved layer detail plot to {save_path}")
    plt.close()
