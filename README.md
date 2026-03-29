# Neuroplastic Transformer

A transformer language model that grows its own architecture during training. Starts small (2 layers, 6.9M params) and figures out how many layers, heads, and dimensions it needs by watching gradient signals while it trains.

Trained on FineWeb-Edu on a single A100. Took about 2 hours. Ended up at 19 layers, 10.4M params, loss 4.17.

## What it does

Every 500 steps, a plasticity controller looks at two things:

- **Head utility**: how much each attention head matters to the loss (gradient norm * output norm)
- **Layer complexity**: how hard each layer is working (mean gradient magnitude)

Based on those signals it can:

- Split a high-utility head into two
- Merge two heads that learned the same thing
- Prune a head that's doing nothing
- Duplicate a high-complexity layer
- Remove a layer whose residual weight (alpha) dropped to zero
- Grow the hidden dimension if everything is saturated

All of these are function-preserving. The model's output doesn't change at the moment of modification. New layers start with alpha=0 (contributing nothing) and have to earn their keep through gradient descent.

## What happened

Over 30k steps the controller made 236 structural changes. Most of them were layer splits and prunes, it kept trying to add depth, and if a new layer didn't develop useful weights it got removed. Kind of like how brains overproduce synapses and then prune the ones that aren't used.

The interesting part: the model ended up with a non-uniform architecture. Middle layers (9-12) grew 3 attention heads, everything else stayed at 2. Nobody told it to do that. Several layers also learned negative alpha values, meaning the model subtracts their output from the residual stream instead of adding it.

Between steps 10k-20k nothing happened architecturally. The model just sat at 9 layers and refined its weights. Then around step 25k it went through a second growth burst and doubled in depth.

## Project structure

```
portig/
  train.py              entry point (single gpu, torchrun, multi-node)
  chat.py               interactive inference
  model/
    transformer.py       NeuroplasticTransformer, DynamicTransformerLayer
    attention.py         independent per-head attention with split/merge/prune
    plasticity.py        PlasticityController (the decision maker)
    utils.py             zero-pad operations for function-preserving growth
  training/
    trainer.py           DDP training loop with plasticity integration
    config.py            all hyperparameters
    data.py              memory-mapped binary loader + streaming fallback
    prepare_data.py      pre-tokenize FineWeb-Edu to binary
  visualization/
    arch_viz.py          matplotlib plots for architecture evolution
  paper/
    neuroplastic_transformer.tex    the paper
    make_figures.py                 generates all figures from training logs
    figures/                        generated pdfs
```

## Training

```bash
# single gpu
python train.py

# multi-gpu
torchrun --nproc_per_node=4 train.py

# with options
python train.py --max-steps 50000 --d-model 256 --save-dir checkpoints --wandb
```

You can pre-tokenize the data first for faster loading:

```bash
python -m training.prepare_data --output data/train.bin --num-tokens 100000000
```

If data/train.bin exists, the trainer uses it (memory-mapped, very fast). Otherwise it streams from HuggingFace.

## Inference

```bash
cd portig
.venv/bin/python chat.py
```

Loads the step_30000 checkpoint and gives you a prompt. The model is small so don't expect miracles, but it can string together grammatical sentences about educational topics (that's what it trained on).

```
>>> The history of mathematics begins
with the work of a group of scientists who studied mathematics at the
University of Maryland. The book was published in the year 2011...
```

Options:

```bash
python chat.py --checkpoint path/to/step_XXXXX.pt --temperature 0.7 --top-k 40 --max-tokens 150
```

## Requirements

- Python 3.10+
- PyTorch >= 2.1
- transformers >= 4.36
- datasets >= 2.16
- matplotlib
- tqdm
- (optional) wandb

```bash
pip install -r requirements.txt
```

## The paper

The full writeup is in `paper/neuroplastic_transformer.tex`. Build it with:

```bash
cd paper
pdflatex neuroplastic_transformer.tex
pdflatex neuroplastic_transformer.tex  # twice for references
```

Figures are generated from the training logs:

```bash
python paper/make_figures.py
```

## npviz

There's a companion visualization toolkit at `~/npviz` that records architecture snapshots, rewiring events, and importance scores during training. The trainer hooks into it automatically. You can view the data with:

```bash
python -m npviz serve checkpoints/
```

## Numbers

| | Start | End |
|---|---|---|
| Layers | 2 | 19 |
| Params | 6.9M | 10.4M |
| Heads | 4 | 42 |
| d_model | 128 | 128 |
| Loss | 10.69 | 4.17 |
| Structural events | - | 236 |
| Wall time | - | ~2h16m |
