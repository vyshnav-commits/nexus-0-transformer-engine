# NEXUS-0 Transformer Engine

A modular, from-scratch decoder-only Transformer and AI systems prototyping engine built in **pure PyTorch** (no high-level LLM wrapper libraries). Focused on tensor shape contracts `(B, T, D)`, numerical stability, and architecture-level experiments.

## Architecture & Modules

- **Tokenization & Embeddings:** Multi-script text handling with Unicode NFC normalization, vocabulary mapping, padding/masking, and embedding lookup checks.
- **Normalization (`RMSNorm`):** FP32-safe root-mean-square normalization with learnable scale parameters and stability/gradient checks.
- **Positional Encoding (`RoPE`):** Rotary Position Embeddings applied to `Q` and `K` projections for relative position awareness.
- **Attention (`CausalMHA`):** Bias-free `Q, K, V, W_O` projections, multi-head split/merge, causal masking, and scaled dot-product attention.
- **Transformer Block (`Pre-Norm`):** Residual `x + sublayer(norm(x))` wiring combining `RMSNorm`, `CausalMHA`, and feed-forward layers.
- **Stability Experiments:** Comparative gradient norm and residual-flow studies (`Pre-Norm` vs `Post-Norm`) and speed/throughput exploration.

## Planned Repository Layout

```text
nexus-0-transformer-engine/
├── README.md
├── .gitignore
├── notebooks/
│   ├── 01_preprocessing/
│   ├── 02_core_components/
│   ├── 03_transformer_block/
│   └── 04_experiments/
└── src/
