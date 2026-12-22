# Experiment report — training_compare_model_f

- Architecture: `dpgm_hybrid` (Dual-Path Gated Mamba + Sliding-Window GQA)
- Composition: {'dualpath': 6, 'gqa': 3, 'mamba': 3}
- Total parameters: 9,665,024
- Trainable parameters: 9,665,024
- Global steps: 5
- Optimizer steps: 5
- Tokens seen: 620
- Best validation loss: 5.613892586000504
- Last validation loss: 5.613892586000504
- Elapsed seconds: 4.081232070922852
- Precision / device: fp32 / cpu
- Git commit: `750645b05de35e93184f4b7209549a80e6278ec9`

Metrics are in `metrics.jsonl`; checkpoints are `latest.pt` and `best.pt`; the resolved configuration is in `resolved_config.json` and `config.toml`.
