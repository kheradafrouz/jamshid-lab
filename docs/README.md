# Jamshid Lab Documentation

English (primary) and Persian (فارسی) documentation.

## English

| Document | Content |
|---|---|
| [Final engineering report](reports/final_report.md) | Cleanup, structure, registry, models, tests, measurements, limitations, commits |
| [Repository audit](reports/audit_report.md) | Original problems and archived material (Phase Zero) |
| [Model Base](architectures/base.md) | GPT-2 baseline |
| [Model A](architectures/model_a.md) | Mamba + GQA hybrid |
| [Model B](architectures/model_b.md) | Gated DeltaNet + GQA + Mamba hybrid |
| [Model C](architectures/model_c.md) | Conv + Mamba + GQA hybrid |
| [Model D](architectures/model_d.md) | RetNet + Mamba hybrid |
| [Model E](architectures/model_e.md) | Pure Mamba |
| [Model F](architectures/model_f.md) | DPGM dual-path hybrid design |
| [Model G](architectures/model_g.md) | Gated dual-scale conv-attention hypothesis |
| [Model H / LFM3](architectures/model_h_lfm3.md) | Parameter-constrained LFM3 backbone |
| [Laboratory guide](guides/laboratory_guide.md) | Config/registry lifecycle, adding models, data, training, pilot, eval, benchmark, reproduce |
| [Benchmarking](benchmarks/benchmarking.md) | Performance benchmarking and chart generation |
| [Experiments & results](experiments/results.md) | Historical evidence, real CPU measurements, interpretation |

## فارسی

| سند | محتوا |
|---|---|
| [README.fa.md](../README.fa.md) | معرفی پروژه، نصب، اجرای سریع |
| [راهنمای آزمایشگاه](fa/laboratory_guide_fa.md) | ساختار، رجیستری، افزودن مدل، آموزش و ارزیابی |
| [معماری‌ها](fa/architectures_fa.md) | معرفی Base، مدل‌های A تا F، G و H (LFM3) |
| [آموزش و پایلوت](fa/training_fa.md) | خط لوله آموزش، چک‌پوینت، پایلوت و مقایسه |
| [بنچمارک](fa/benchmarking_fa.md) | اندازه‌گیری کارایی و نمودارها |
