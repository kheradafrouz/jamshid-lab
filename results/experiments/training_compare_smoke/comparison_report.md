# Training comparison report — training_compare_smoke

Created: 2026-12-22T16:15:43.396314+00:00
Git commit: `750645b05de35e93184f4b7209549a80e6278ec9` | PyTorch 2.16.0+cpu | Python 3.12.3
Hardware: Linux-4.19.0-gvisor-x86_64-with-glibc2.39 | CPU count: 2 | CUDA: False
Preset: `smoke` | max_steps: 5 | eval_every: 5 | seed: 42 | device: cpu | precision: fp32

All completed runs use the same data, tokenizer, context, batch size, optimizer settings and evaluation procedure through the shared overrides. Model parameter counts differ by design and are reported below.

| Model | Arch | Status | Params | Optimizer steps | Tokens | Best val loss | Best ppl | Final val loss | Tokens/s | Elapsed (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | baseline | completed | 9,551,360 | 5 | 620 | 5.582992061491935 | 265.8659040325282 | 5.582992061491935 | 262.6086213622509 | 2.3609278202056885 |
| model_a | mamba_gqa | completed | 9,666,816 | 5 | 620 | 5.603594380040323 | 271.4001716984293 | 5.603594380040323 | 63.16832141092219 | 9.815046310424805 |
| model_b | deltanet_gqa_mamba | completed | 9,659,184 | 5 | 620 | 5.548994495022681 | 256.97903225814684 | 5.548994495022681 | 120.32658154446881 | 5.15264368057251 |
| model_c | conv_mamba_gqa | completed | 9,728,256 | 5 | 620 | 5.4993586386403726 | 244.5350466294234 | 5.4993586386403726 | 120.05491615259334 | 5.164303302764893 |
| model_d | retnet_mamba | completed | 9,676,544 | 5 | 620 | 5.5254610123172885 | 251.00202637774132 | 5.5254610123172885 | 132.4202234229441 | 4.6820642948150635 |
| model_e | pure_mamba | completed | 9,644,288 | 5 | 620 | 6.036274571572581 | 418.3316636322928 | 6.036274571572581 | 29.887732134266585 | 20.74429726600647 |
| model_f | dpgm_hybrid | completed | 9,665,024 | 5 | 620 | 5.613892586000504 | 274.2095475009976 | 5.613892586000504 | 151.91490932781116 | 4.081232070922852 |
| model_g | gated_conv_hybrid | completed | 7,170,304 | 5 | 620 | 5.5806161203692035 | 265.23497212334536 | 5.5806161203692035 | 355.13886637425793 | 1.7457959651947021 |
| model_h | lfm3 | completed | 9,166,960 | 5 | 620 | 5.562233217300907 | 260.40372556072543 | 5.562233217300907 | 291.02738219795094 | 2.1303837299346924 |

Training loss, validation loss and perplexity curves are in `charts/` with their exact plotted values in `chart_data/`.
