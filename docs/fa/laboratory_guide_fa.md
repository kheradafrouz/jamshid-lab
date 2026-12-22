# راهنمای آزمایشگاه

## ۱. ساختار و چرخه حیات

```mermaid
flowchart TD
    M["configs/models/*.toml<br/>[model] و max_parameters=12M"] --> L["core.config<br/>بارگذاری TOML، بازنویسی، اعتبارسنجی"]
    E["configs/experiments/*.toml"] --> L
    P["configs/training/{smoke,pilot}.toml"] --> L
    L --> R["core.registry<br/>ArchitectureSpec و نام‌های مستعار"]
    R --> F["core.model_factory<br/>create_model، بررسی بودجه، تفکیک پارامتر"]
    F --> T["training.engine.Trainer"]
    L --> T
    X["core.experiment.manager<br/>پوشه اجرا و عکس‌برداری محیط"] --> T
    T --> A["خروجی‌ها: config، محیط، فراداده مدل، متریک‌ها، چک‌پوینت، گزارش"]
    A --> EV["evaluation: زیان/perplexity/تولید"]
    A --> B["benchmarking: کارایی و نمودار"]
    T --> C["training.compare: مقایسه چندمدلی"]
```

## ۲. پیکربندی و رجیستری

- `configs/models/*.toml`: شناسه مدل در فایل (`id`)، `architecture` و بخش
  `[model]`؛ فیلد `max_parameters = 12000000` برای اعمال سقف بودجه الزامی است.
  توابع `available_model_ids()` و `load_model_config_by_id(id)` در
  `core.config` آن‌ها را فهرست و بارگذاری می‌کنند.
- `configs/experiments/*.toml`: پیکربندی کامل آزمایش شامل بخش‌های `[model]`،
  `[data]`، `[training]`، `[checkpointing]` و `[eval]`.
- بازنویسی با `--set section.field=value` (قابل تکرار). فیلد ناشناخته خطای
  اعتبارسنجی می‌دهد.
- رجیستری در `src/core/registry/__init__.py` هر معماری را با `ArchitectureSpec`
  (کلید، حرف، عنوان، ترکیب، مراجع، کلاس مدل، فایل پیکربندی) ثبت می‌کند.
  نام‌های مستعار: `gpt2`/`base` → `baseline` و `model_a`..`model_h` → کلیدهای
  معماری.

## ۳. افزودن مدل جدید

### الف) گونه‌ای از معماری موجود (فقط TOML)

هیچ تغییر پایتونی لازم نیست. فایل `configs/models/model_g.toml` را کپی کنید،
`id` و فیلدهای `[model]` را تغییر دهید و با
`python3 scripts/inspect_models.py --arch <id>` بررسی کنید.

### ب) معماری کاملاً جدید (پایتون + رجیستری)

تغییر پایتونی فقط زمانی لازم است که **معنای لایه‌ها/عملگرها تازه باشد**:

1. ماژول `src/architectures/<name>/model.py` را با کلاسی که
   `forward(input_ids, ...) -> {"logits": ...}` (و در صورت امکان
   `forward_incremental`) دارد بسازید.
2. در صورت امکان از بلوک‌های `src/architectures/common/` استفاده کنید.
3. یک `ArchitectureSpec` در `_load_builtin_architectures()` ثبت کنید.
4. فایل `configs/models/<id>.toml` با `max_parameters = 12000000` اضافه کنید.
5. آزمون در `tests/architectures/` اضافه کنید و `python3 -m pytest -q` را اجرا کنید.

پس از ثبت، همه ابزارها (بودجه، آموزش TOML، پایلوت، ادامه آموزش، ارزیابی،
چک‌پوینت، بنچمارک، مقایسه، نمودارها) به‌طور خودکار پشتیبانی می‌شوند.

## ۴. داده

- **مصنوعی:** `synthetic_enabled = true` با `synthetic_n_samples`،
  `synthetic_seq_len`، `synthetic_vocab_size`، الگو (`markov`، `repeat`، ...).
- **واقعی:** فایل‌های `.u13` (بسته‌بندی ۱۳ بیتی) همراه `manifest.json` و
  `verification_report.json` در `data/tokenized` یا `JAMSHID_DATASET_DIR` یا
  `data.dataset_dir`. برای بررسی سلامت:
  `python3 scripts/prepare_data.py --dataset-dir <path>`.

**در این مخزن هیچ پیکره واقعی یا فایل توکنایزر وجود ندارد.**

## ۵. آموزش، پایلوت و ارزیابی

```bash
python3 scripts/train.py --config configs/experiments/pilot_model_a.toml \
  --set data.dataset_dir=/path/to/tokenized_data

python3 scripts/train.py --model model_h --preset smoke --name h_smoke \
  --set training.max_steps=4 --set training.device=cpu

python3 scripts/pilot.py --models all --steps 5 --batch-size 4 \
  --sequence-length 32 --device cpu --tag pilot

python3 scripts/evaluate.py --checkpoint <run>/best.pt --split validation \
  --output results/reports/eval.json
```

- ادامه آموزش: اجرای مجدد با همان پوشه/نام به‌طور خودکار `latest.pt` را
  بازیابی می‌کند؛ `--no-resume` شروع تازه می‌دهد.
- قابلیت‌ها: AdamW، برنامه کسینوسی با گرم‌کردن، برش گرادیان، انباشت گرادیان،
  چک‌پوینت گرادیان، دقت ترکیبی (`auto/fp32/bf16/fp16`)، ارزیابی دوره‌ای،
  ذخیره بهترین چک‌پوینت، توقف با بودجه توکن (`max_tokens`)، شمارش `tokens_seen`،
  ذخیره `config.toml`، `resolved_config.json`، `environment.json`،
  `model_metadata.json`، `metrics.jsonl`، `summary.json` و `reports/report.md`.
- پایلوت از همان موتور و اجراکننده استفاده می‌کند و برای هر مدل یک پوشه اجرا
  به‌همراه `comparison_results.json/csv` و گزارش و نمودارها می‌سازد.

## ۶. بازتولید و نمودارها

هر اجرا پیکربندی نهایی، محیط (نسخه پایتون/PyTorch/NumPy، سخت‌افزار) و
commit گیت را ذخیره می‌کند. برای بازتولید، همان `config.toml`، داده، بذر،
دستگاه و دقت را به کار ببرید. نمودارها به‌صورت SVG بدون وابستگی خارجی در
`src/benchmarking/charts.py` ساخته می‌شوند و داده CSV هر نمودار کنار آن ذخیره
می‌شود.
