# آزمایشگاه جمشید (Jamshid Lab)

یک آزمایشگاه پژوهشی کوچک، ماژولار و بازتولیدپذیر برای مدل‌های زبانی خودبازگشتی.
این مخزن شامل ۹ معماری کوچک (**Base، مدل‌های A تا F، مدل G و مدل H / LFM3**)،
یک لایه پیکربندی و رجیستری مشترک، یک موتور آموزش مشترک و ابزارهای یکپارچه
آموزش، پایلوت، ارزیابی، چک‌پوینت و بنچمارک است. همه مدل‌ها در سقف
**۱۲٬۰۰۰٬۰۰۰ پارامتر** (با احتساب وزن‌های گره‌خورده یک بار) باقی می‌مانند.

[English](README.md) · [فهرست مستندات](docs/README.md) ·
[گزارش نهایی مهندسی](docs/reports/final_report.md)

## 1. فهرست مدل‌ها و تعداد پارامترها

پیکربندی تولیدی در `configs/models/*.toml` (واژگان ۸۱۹۲، طول زمینه ۵۱۲):

| مدل | فایل پیکربندی | شناسه معماری | ترکیب | کل پارامترها |
|---|---|---|---|---:|
| Base | `configs/models/base.toml` | `baseline` | ۱۲ بلوک GPT-2 | 11,705,856 |
| A | `configs/models/model_a.toml` | `mamba_gqa` | ۸ Mamba + ۴ GQA | 11,698,432 |
| B | `configs/models/model_b.toml` | `deltanet_gqa_mamba` | ۶ Gated DeltaNet + ۴ GQA + ۲ Mamba | 11,690,800 |
| C | `configs/models/model_c.toml` | `conv_mamba_gqa` | ۴ کانولوشن کوتاه + ۴ Mamba + ۴ GQA | 11,759,872 |
| D | `configs/models/model_d.toml` | `retnet_mamba` | ۶ RetNet + ۶ Mamba | 11,708,160 |
| E | `configs/models/model_e.toml` | `pure_mamba` | ۱۲ Mamba بدون توجه | 11,675,904 |
| F | `configs/models/model_f.toml` | `dpgm_hybrid` | ۶ مسیر دوگانه + ۳ GQA پنجره‌ای + ۳ Mamba | 11,696,640 |
| G | `configs/models/model_g.toml` | `gated_conv_hybrid` | ۸ کانولوشن دو‌مقیاس + ۳ GQA پنجره‌ای + ۱ GQA سراسری | 9,201,920 |
| H | `configs/models/model_h.toml` | `lfm3` | ۱۳ کانولوشن کوتاه (k=7) + ۵ توجه پنجره‌ای + ۶ توجه سراسری | 10,436,720 |

در همه مدل‌ها `max_parameters = 12000000` است و کارخانه مدل پیش از ساخت، سقف
بودجه را بررسی می‌کند (`ParameterBudgetError`).

## 2. ساختار پروژه

```
configs/models/       پیکربندی هر مدل (Base و A تا H)
configs/experiments/  نمونه پیکربندی کامل آزمایش
configs/benchmarks/   تنظیمات بنچمارک
src/core/             پیکربندی، رجیستری، کارخانه مدل، فراداده آزمایش
src/architectures/    baseline (gpt2)، architecture_a..g، lfm3_h، common
src/data/             داده مصنوعی و بارگذار فایل‌های بسته u13
src/training/         موتور آموزش، بهینه‌ساز، اجراکننده، مقایسه چندمدلی
src/evaluation/       زیان، perplexity، تولید متن
src/checkpointing/    ذخیره و بارگذاری چک‌پوینت
src/benchmarking/     اندازه‌گیری کارایی، مجموعه بنچمارک، نمودار SVG
scripts/              train.py, pilot.py, evaluate.py, benchmark.py,
                      benchmark_training.py, inspect_models.py, ...
tests/                آزمون‌های واحد، معماری، علیت، عددی، آموزش، بنچمارک
docs/                 مستندات انگلیسی و فارسی، نمودارها، گزارش‌ها
archive/              پروژه آرشیوی داده/توکنایزر و کدهای قدیمی
results/              نتایج اندازه‌گیری‌شده CPU، آزمایش‌ها و گزارش‌ها
```

## 3. نصب

```bash
python3 -m venv .venv
# فعال‌سازی محیط، سپس:
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

پایتون ۳٫۱۰ به بالا و PyTorch 2.1 به بالا پشتیبانی می‌شود (آزموده‌شده روی
Python 3.12.3، PyTorch 2.16.0+cpu، NumPy 2.5.5، pytest 9.2.0). CUDA اختیاری
است و `device = "auto"` در صورت نبود GPU روی CPU اجرا می‌شود.

## 4. اجرای سریع

```bash
# مشاهده کاتالوگ و تعداد پارامترها
python3 scripts/inspect_models.py --arch all

# آموزش دودی (smoke) بدون پیکره و توکنایزر
python3 scripts/train.py --model model_g --preset smoke \
  --set training.max_steps=4 --set training.device=cpu

# پایلوت سریع مصنوعی برای چند مدل
python3 scripts/pilot.py --models model_a,model_g,model_h --steps 5 --tag pilot

# بنچمارک کارایی
python3 scripts/benchmark.py --models all --config configs/benchmarks/quick_cpu.toml

# مقایسه آموزش همه مدل‌ها با شرایط برابر (داده مصنوعی)
python3 scripts/benchmark_training.py --models all --max-steps 5 --eval-every 5 \
  --eval-batches 2 --batch-size 4 --sequence-length 32 --seed 42 --device cpu \
  --precision fp32 --output-root results/experiments --run-tag training_compare_smoke \
  --set data.synthetic_vocab_size=256 --set data.synthetic_n_samples=256 \
  --set data.synthetic_seq_len=32 --set data.context_length=32 \
  --set model.vocab_size=256 --set model.context_length=32 \
  --set model.n_positions=32 --set training.val_interval=5

# آزمون‌ها
python3 -m pytest -q
```

هر اجرای آموزش پوشه‌ای خودکفا می‌سازد: `config.toml`، `resolved_config.json`،
`environment.json`، `model_metadata.json`، `metrics.jsonl`، `summary.json`،
چک‌پوینت‌ها (`latest.pt`، `best.pt`، `step_*.pt`) و `reports/report.md`.
اجرای مجدد با همان پوشه/نام به‌طور خودکار از `latest.pt` ادامه می‌دهد
(`--no-resume` برای شروع تازه).

پیکره واقعی باید به‌صورت فایل‌های بسته‌شده `.u13` همراه `manifest.json` و
`verification_report.json` در `data/tokenized` (یا `JAMSHID_DATASET_DIR` یا
`--set data.dataset_dir=...`) قرار گیرد. **هیچ پیکره واقعی، فایل توکنایزر،
چک‌پوینت آموزش‌دیده یا منحنی آموزش تاریخی در این مخزن وجود ندارد.**

## 5. مستندات بیشتر

- [فهرست مستندات](docs/README.md)
- [راهنمای آزمایشگاه](docs/fa/laboratory_guide_fa.md)
- [معماری‌ها](docs/fa/architectures_fa.md)
- [آموزش و پایلوت](docs/fa/training_fa.md)
- [بنچمارک](docs/fa/benchmarking_fa.md)
- [گزارش نهایی مهندسی](docs/reports/final_report.md)
