# Benchmark report — bench_20261222T161330Z

Created: 2026-12-22T16:14:29.902066+00:00
Git commit: `750645b05de35e93184f4b7209549a80e6278ec9`
PyTorch: 2.16.0+cpu | Python: 3.12.3
Hardware: Linux-4.19.0-gvisor-x86_64-with-glibc2.39 | CPU count: 2 | CUDA: False

All numbers are measured on real constructed models with synthetic random tokens. They measure speed/memory only, not language quality. GPU memory fields are `n/a` on CPU.

| Model | Arch | Params | Device / precision | Batch | Seq | Init (s) | Infer tok/s | Fwd+Bwd tok/s | Opt-step tok/s | Peak GPU alloc | CPU max RSS |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | baseline | 11,705,856 | cpu / fp32 | 1 | 32 | 0.217 | 1123 | 266 | 274 | n/a (CPU) | 922.7 MiB |
| base | baseline | 11,705,856 | cpu / fp32 | 2 | 32 | 0.217 | 2466 | 319 | 262 | n/a (CPU) | 952.7 MiB |
| model_a | mamba_gqa | 11,698,432 | cpu / fp32 | 1 | 32 | 0.173 | 585 | 69 | 54 | n/a (CPU) | 1121.2 MiB |
| model_a | mamba_gqa | 11,698,432 | cpu / fp32 | 2 | 32 | 0.173 | 353 | 69 | 64 | n/a (CPU) | 1322.3 MiB |
| model_b | deltanet_gqa_mamba | 11,690,800 | cpu / fp32 | 1 | 32 | 0.158 | 380 | 93 | 81 | n/a (CPU) | 1322.3 MiB |
| model_b | deltanet_gqa_mamba | 11,690,800 | cpu / fp32 | 2 | 32 | 0.158 | 737 | 113 | 107 | n/a (CPU) | 1322.3 MiB |
| model_c | conv_mamba_gqa | 11,759,872 | cpu / fp32 | 1 | 32 | 0.173 | 950 | 117 | 96 | n/a (CPU) | 1322.3 MiB |
| model_c | conv_mamba_gqa | 11,759,872 | cpu / fp32 | 2 | 32 | 0.173 | 1278 | 136 | 96 | n/a (CPU) | 1322.3 MiB |
| model_d | retnet_mamba | 11,708,160 | cpu / fp32 | 1 | 32 | 0.139 | 575 | 162 | 86 | n/a (CPU) | 1322.3 MiB |
| model_d | retnet_mamba | 11,708,160 | cpu / fp32 | 2 | 32 | 0.139 | 1330 | 157 | 149 | n/a (CPU) | 1322.3 MiB |
| model_e | pure_mamba | 11,675,904 | cpu / fp32 | 1 | 32 | 0.163 | 257 | 35 | 26 | n/a (CPU) | 1452.5 MiB |
| model_e | pure_mamba | 11,675,904 | cpu / fp32 | 2 | 32 | 0.163 | 247 | 29 | 36 | n/a (CPU) | 1969.9 MiB |
| model_f | dpgm_hybrid | 11,696,640 | cpu / fp32 | 1 | 32 | 0.150 | 817 | 146 | 128 | n/a (CPU) | 1969.9 MiB |
| model_f | dpgm_hybrid | 11,696,640 | cpu / fp32 | 2 | 32 | 0.150 | 1194 | 208 | 179 | n/a (CPU) | 1969.9 MiB |
| model_g | gated_conv_hybrid | 9,201,920 | cpu / fp32 | 1 | 32 | 0.123 | 1468 | 481 | 300 | n/a (CPU) | 1969.9 MiB |
| model_g | gated_conv_hybrid | 9,201,920 | cpu / fp32 | 2 | 32 | 0.123 | 2600 | 767 | 523 | n/a (CPU) | 1969.9 MiB |
| model_h | lfm3 | 10,436,720 | cpu / fp32 | 1 | 32 | 0.124 | 1069 | 307 | 220 | n/a (CPU) | 1969.9 MiB |
| model_h | lfm3 | 10,436,720 | cpu / fp32 | 2 | 32 | 0.124 | 1801 | 310 | 326 | n/a (CPU) | 1969.9 MiB |

## Measurement modes

- **Inference**: eval mode, `torch.inference_mode`, forward only.
- **Forward+Bwd**: `model(x)` + shifted cross-entropy + backward, no optimizer update.
- **Optimizer step**: zero_grad + forward + loss + backward + AdamW(lr=1e-4) step.
- CUDA timings are synchronized before and after the timed region; warmup iterations run before timing.

Charts and their exact data are in `charts/` and `chart_data/`.
