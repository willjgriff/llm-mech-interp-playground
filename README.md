# Mechanistic Interpretability: Probe + Steering Intro

A hands-on introduction to mechanistic interpretability (mech interp), built around two foundational techniques:

1. **Linear probing** — training a simple classifier on a model's internal activations to detect concepts
2. **Activation steering** — modifying the model's residual stream at inference time to influence its behavior

The notebook uses `EleutherAI/pythia-70m` (a ~150MB model) via the `TransformerLens` library and runs comfortably on a CPU laptop.

## Why this project?

Mech interp is one of the most concrete areas of AI safety research. The core empirical finding that makes it work is that **concepts tend to be linearly represented in activation space** — meaning you can both *read* a model's "thoughts" (probing) and *write* to them (steering). This notebook lets you observe both phenomena firsthand on a real model.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook mech_interp_intro.ipynb
```

The first run will download Pythia-70m (~150MB) from HuggingFace automatically.

## What's in the notebook

1. Setup & mech interp concepts (residual stream, hooks, linear representations)
2. Load Pythia-70m via TransformerLens and inspect its architecture
3. Build a small labeled dataset (positive vs negative sentiment)
4. Extract residual stream activations using hooks
5. Train linear probes at each layer, plot accuracy by depth
6. Compute a steering vector (difference of class means)
7. Steer the model during generation and observe behavioral shifts
8. Reflection + pointers to further reading

## Further reading

- [Neel Nanda's mech interp resources](https://www.neelnanda.io/mechanistic-interpretability)
- "Representation Engineering" (Zou et al., 2023) — [https://arxiv.org/abs/2310.01405](https://arxiv.org/abs/2310.01405)
- "Activation Addition" (Turner et al., 2023) — [https://arxiv.org/abs/2308.10248](https://arxiv.org/abs/2308.10248)
- Anthropic's "Toy Models of Superposition" — [https://transformer-circuits.pub/2022/toy_model/index.html](https://transformer-circuits.pub/2022/toy_model/index.html)
- Anthropic's circuits work — [https://transformer-circuits.pub/](https://transformer-circuits.pub/)

