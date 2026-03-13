from dataclasses import dataclass, field


@dataclass
class NeuroplasticConfig:
    d_model: int = 128
    d_head: int = 64
    n_heads: int = 2
    n_layers: int = 2
    vocab_size: int = 50257
    max_seq_len: int = 512

    ffn_mult: float = 4.0

    head_split_threshold: float = 0.8
    layer_split_threshold: float = 0.85
    dim_growth_saturation: float = 0.8
    head_prune_threshold: float = 0.05
    head_merge_sim_threshold: float = 0.95
    layer_prune_alpha_threshold: float = 0.01

    plasticity_warmup_steps: int = 1000
    plasticity_interval: int = 500
    dim_growth_increment: int = 64

    max_params: int = 100_000_000
    max_layers: int = 24
    max_heads_per_layer: int = 16
    max_d_model: int = 1024

    batch_size: int = 64
    seq_len: int = 512
    lr: float = 6e-4
    weight_decay: float = 0.1
    warmup_steps: int = 300
    max_steps: int = 30_000
    grad_accum_steps: int = 2
    max_grad_norm: float = 1.0

    utility_ema_decay: float = 0.99

    log_interval: int = 50
    save_interval: int = 5000
    wandb_project: str = "neuroplastic-transformer"
    wandb_enabled: bool = False
    save_dir: str = "checkpoints"

    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_subset: str = "sample-10BT"
