# Experiment report — training_compare_model_c

- Architecture: `conv_mamba_gqa` (Local-Global Conv-Mamba-GQA Hybrid)
- Composition: {'conv': 4, 'mamba': 4, 'gqa': 4}
- Total parameters: 9,728,256
- Trainable parameters: 9,728,256
- Global steps: 5
- Optimizer steps: 5
- Tokens seen: 620
- Best validation loss: 5.4993586386403726
- Last validation loss: 5.4993586386403726
- Elapsed seconds: 5.164303302764893
- Precision / device: fp32 / cpu
- Git commit: `750645b05de35e93184f4b7209549a80e6278ec9`

Metrics are in `metrics.jsonl`; checkpoints are `latest.pt` and `best.pt`; the resolved configuration is in `resolved_config.json` and `config.toml`.
