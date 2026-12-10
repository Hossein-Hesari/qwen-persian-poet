<div dir="rtl">

# Qwen-Persian-Poet | فاین‌تیون Qwen3.5-4B برای شعر فارسی با LoRA

[![Open In Colab — 01 Baseline](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hossein-Hesari/qwen-persian-poet/blob/main/notebooks/01_baseline_inference.ipynb)
[![Open In Colab — 02 Data](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hossein-Hesari/qwen-persian-poet/blob/main/notebooks/02_prepare_dataset.ipynb)
[![Open In Colab — 03 Train](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hossein-Hesari/qwen-persian-poet/blob/main/notebooks/03_finetune_lora.ipynb)
[![Open In Colab — 04 Eval](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hossein-Hesari/qwen-persian-poet/blob/main/notebooks/04_inference_eval.ipynb)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![GPU](https://img.shields.io/badge/GPU-Colab%20T4-9cf)

**پایپ‌لاین کامل و آماده‌ی Google Colab** برای:

1. **ارزیابی پایه** — اجرای [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) **بدون هیچ داده‌ی فارسی** و ثبت کیفیت شعرسرایی خام آن
2. **آماده‌سازی دیتا** — ساخت دیتاست SFT فارسی از **۴ منبع** (هزاران نمونه‌ی شعر، پرسش‌وپاسخ شعری، instruct فارسی و کتاب)
3. **فاین‌تیون LoRA** — آموزش کارآمد با **Unsloth** روی **T4 رایگان کولب**
4. **مقایسه‌ی قبل/بعد** — تولید مجدد همان پرامپت‌ها با مدل فاین‌تیون‌شده و سنجش کمی

---

## چرا این پروژه؟

Qwen3.5-4B مدلی قدرتمند چندزبانه (پشتیبانی رسمی از ۲۰۱ زبان) است، اما «قوی بودن چندزبانه» با «شاعر بودن» فرق دارد. این ریپو آزمایشی قابل‌تکرار می‌سازد که:

- **اول** نشان می‌دهد مدل خام در سرودن/خواندن شعر فارسی چه وضعیتی دارد (قافیه؟ وزن؟ دستور زبان فارسی؟)
- **بعد** با LoRA روی دیتای فارسی اصیل آموزش می‌بیند
- **در انتها** همان آزمون‌ها با مدل آموزش‌دیده تکرار می‌شود تا بهبود، قابل‌اندازه‌گیری باشد

```mermaid
flowchart LR
    A["Qwen3.5-4B خام"] -->|نوت‌بوک ۰۱| B["ارزیابی پایه<br/>شعر فارسی"]
    B -->|نوت‌بوک ۰۲| C["دیتاست SFT فارسی<br/>~۷۰–۸۵ هزار نمونه"]
    C -->|نوت‌بوک ۰۳| D["LoRA Fine-tuning<br/>Unsloth روی T4"]
    D -->|نوت‌بوک ۰۴| E["مقایسه قبل/بعد<br/>کیفی + کمی"]
    E --> F["خروجی: Adapter / Merged / GGUF / HF Hub"]
```

---

## شروع سریع (Google Colab)

نوت‌بوک‌ها را **به همین ترتیب** اجرا کنید (هر کدام خودکفاست):

| گام | نوت‌بوک | چه می‌کند؟ | زمان تقریبی (T4) |
| --- | --- | --- | --- |
| ۱ | `01_baseline_inference.ipynb` | لود Qwen3.5-4B خام و آزمون ۷ سناریوی شعر فارسی؛ ذخیره‌ی نتایج در `results/baseline_samples.json` | ~۱۵ دقیقه |
| ۲ | `02_prepare_dataset.ipynb` | دانلود و پاک‌سازی ۴ منبع دیتا؛ ساخت `train.jsonl` / `val.jsonl` (+ ذخیره در Drive) | ~۱۵–۲۵ دقیقه |
| ۳ | `03_finetune_lora.ipynb` | آموزش LoRA با Unsloth (r=16)؛ Smoke-test با `MAX_STEPS=50`؛ ذخیره‌ی آداپتور در Drive | ~۱–۴ ساعت |
| ۴ | `04_inference_eval.ipynb` | لود آداپتور، تولید مجدد همان پرامپت‌ها، جدول مقایسه + متریک‌های تنوع/تکرار/فارس‌بودن | ~۲۰ دقیقه |

راهنمای کامل گام‌به‌گام (Runtime، Drive، عیب‌یابی) → [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md)

## شروع سریع (CLI / سرور)

```bash
git clone https://github.com/Hossein-Hesari/qwen-persian-poet.git
cd qwen-persian-poet
pip install -r requirements.txt

python src/check_env.py                                   # وضعیت GPU و نسخه‌ها
python src/data_prep.py --output-dir data/processed       # ساخت دیتاست
python src/train_lora.py --max-steps 50                   # smoke test
python src/train_lora.py                                  # آموزش کامل
python src/inference.py --adapter outputs/qwen-persian-poet-lora \
                        --out results/finetuned_samples.json
python src/merge_export.py --adapter outputs/qwen-persian-poet-lora --mode gguf
```

---

## دیتاست‌ها (هر ۴ منبع)

| منبع | نوع داده | حجم استفاده‌شده | لایسنس |
| --- | --- | --- | --- |
| [kakooch/persian-poetry-qa](https://huggingface.co/datasets/kakooch/persian-poetry-qa) | پرسش‌وپاسخ شعری (۱.۳۷M ردیف، از Ganjoor) | 30,000 | GPL-2.0 |
| [Persian-Poem-Dataset (GitHub)](https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset) | متن کامل شعرها به تفکیک شاعر (حافظ، مولوی، فردوسی و…) | 10,000 | CC BY 4.0 |
| [کالکشن masoudmarandi/persian-datasets](https://huggingface.co/collections/masoudmarandi/persian-datasets) | زیرمجموعه‌ی ۵ دیتاسته‌ی instruct فارسی + شاهنامه | 44,000 | هر دیتاست، لایسنس خودش |
| [PersianBooks (Kaggle)](https://www.kaggle.com/datasets/saeedtqp/persian-books-dataset) | توضیحات ۱۶هزار کتاب طاقچه (مرجع نوت‌بوک: mpwolke) | 15,000 | مطابق صفحه‌ی کگل |

جزئیات کامل اسکیما، تبدیل‌ها و استناد → [docs/DATASETS.md](docs/DATASETS.md)

قالب خروجی هر سطر (JSONL):

```json
{
  "messages": [
    {"role": "user", "content": "یک نمونه از شعر حافظ"},
    {"role": "assistant", "content": "الا یا ایها الساقی ادر کأساً و ناولها …"}
  ],
  "source": "persian-poetry-qa"
}
```

---

## تنظیمات آموزش

| پارامتر | مقدار | یادداشت |
| --- | --- | --- |
| مدل | `unsloth/Qwen3.5-4B` (fallback: `Qwen/Qwen3.5-4B`) | Apache-2.0 |
| روش | fp16/bf16 LoRA (Unsloth) | VRAM ≈ 10GB → روی T4 جواب می‌دهد |
| QLoRA 4-bit | **خاموش (پیش‌فرض)** | طبق مستندات Unsloth برای Qwen3.5 توصیه نمی‌شود؛ در صورت OOM با `--load-in-4bit` فعال کنید |
| LoRA | r=16, alpha=16, dropout=0 | روی q/k/v/o + gate/up/down |
| `max_seq_length` | 2048 | |
| Batch مؤثر | 2 × 4 = 8 | OOM → batch=1 |
| Learning rate | 2e-4, cosine, warmup 3٪ | |
| Optimizer | adamw_8bit | |
| Epochs | 1 | برای شعر کافی است؛ با دیتای بیشتر ۲ epoch |

نکته‌ی مهم T4: کامپایل اولیه‌ی کرنل‌های Triton/Mamba این معماری روی T4 کند است — اولین اجرا طول می‌کشد و طبیعی است.

---

## نکات فنی مهم

- **thinking mode**: Qwen3.5 به‌صورت پیش‌فرض قبل از پاسخ `<think>…</think>` تولید می‌کند. در استنتاج `enable_thinking=False` پاس داده می‌شود و تابع `strip_think` هم خروجی را پاک‌سازی می‌کند. آموزش با **پاسخ مستقیم** انجام می‌شود (بدون بلاک فکر) — مطابق توصیه‌ی Unsloth برای کارهایی که به reasoning نیاز ندارند.
- **چت‌تمپلیت یکسان**: فرمت داده‌ی آموزش و پرامپت استنتاج هر دو با `apply_chat_template` خود مدل ساخته می‌شوند. بعد از export هم باید همان تمپلیت استفاده شود (شایع‌ترین علت افت کیفیت بعد از export، تغییر تمپلیت است).
- **transformers v5**: Qwen3.5 فقط با نسخه‌ی ۵ به بالا کار می‌کند؛ سلول‌های نصب نوت‌بوک‌ها این را تضمین می‌کنند.
- **سروینگ**: نسخه‌ی 0.16.0 ولت، Qwen3.5 را ساپورت نمی‌کند؛ برای deploy از nightly/0.17+ یا SGLang استفاده کنید.
- **مولتی‌مودال بودن**: Qwen3.5 مدل یکپارچه‌ی متنی-تصویری است؛ این پروژه کاملاً متنی کار می‌کند و به تصویری نیاز ندارد.

---

## خروجی گرفتن از مدل آموزش‌دیده

| فرمت | دستور / سلول | کاربرد |
| --- | --- | --- |
| فقط آداپتور | `model.save_pretrained(dir)` | ادامه‌ی آموزش / peft |
| Merged 16-bit | `save_pretrained_merged(dir, tokenizer, "merged_16bit")` | vLLM / SGLang |
| GGUF (q4_k_m/q8_0/f16) | `save_pretrained_gguf(dir, tokenizer, method)` | llama.cpp / Ollama |
| آپلود به HF Hub | `push_to_hub_merged("user/model", tokenizer, "lora", token=…)` | انتشار |

---

## الگوی گزارش نتایج

بعد از اجرای نوت‌بوک‌های ۰۱ و ۰۴، جدول زیر را با نتایج خودتان تکمیل کنید (در نوت‌بوک ۰۴ جدول مقایسه به‌صورت خودکار ساخته می‌شود):

| سناریو | مدل خام (۰۱) | فاین‌تیون‌شده (۰۴) | تغییر کیفی |
| --- | --- | --- | --- |
| سرودن شعر آزاد (باران/غزل) | ثبت کنید | ثبت کنید | قافیه/وزن |
| خواندن بیت از شاعر | ثبت کنید | ثبت کنید | دقت/اصالت بیت |
| توضیح معنی بیت | ثبت کنید | ثبت کنید | روانی فارسی |
| متریک distinct-2 / تکرار | عدد | عدد | تنوع |
| نسبت کاراکتر فارسی | عدد | عدد | بی‌دقتی زبانی |

انتظار عملی (بر اساس رفتار معمول این نوع SFT): بهبود چشمگیر در **روانی و اصالت زبان فارسی** و خواندن دقیق شعر؛ بهبود سبکی در سرودن آزاد (قافیه/وزن کامل‌تر)، اگرچه وزن عروضیِ بی‌نقص به دیتای تخصصی عروض و آموزش بیشتر نیاز دارد.

---

## ساختار ریپو

```text
qwen-persian-poet/
├── notebooks/
│   ├── 01_baseline_inference.ipynb   # ارزیابی مدل خام (بدون دیتای فارسی)
│   ├── 02_prepare_dataset.ipynb      # دانلود + پاک‌سازی + ترکیب ۴ منبع
│   ├── 03_finetune_lora.ipynb        # آموزش LoRA با Unsloth (کولب T4)
│   └── 04_inference_eval.ipynb       # مقایسه قبل/بعد + متریک‌ها
├── src/
│   ├── config.py                     # ثابت‌های پروژه
│   ├── utils.py                      # نرمال‌سازی فارسی، فرمت چت، متریک‌ها
│   ├── data_prep.py                  # CLI ساخت دیتاست SFT
│   ├── train_lora.py                 # CLI آموزش Unsloth
│   ├── inference.py                  # CLI تولید (base یا adapter)
│   ├── merge_export.py               # merge / GGUF / push to Hub
│   └── check_env.py                  # چک محیط و GPU
├── configs/train_config.yaml         # همه‌ی هایپرپارامترها
├── docs/
│   ├── COLAB_GUIDE.md                # راهنمای گام‌به‌گام کولب
│   └── DATASETS.md                   # اسکیما و لایسنس دیتاست‌ها
├── data/README.md                    # قالب داده‌ها + نحوه‌ی تولید
├── results/                          # خروجی JSON ارزیابی‌ها (کامیت نمی‌شود)
├── requirements.txt
├── LICENSE                           # MIT (کد) + لایسنس‌های داده
└── README.md
```

## عیب‌یابی سریع

| مشکل | راه‌حل |
| --- | --- |
| خطا هنگام لود مدل | transformers را به v5 ارتقا دهید و runtime را restart کنید |
| CUDA out of memory | batch=1 → کاهش seq length به 1024 → `--load-in-4bit` |
| آموزش کند بود | اولین اجرا = کامپایل کرنل‌ها؛ Smoke-test با `MAX_STEPS=50` |
| خروجی مدل پر از `<think>` | `strip_think` خودکار حذف می‌کند؛ مطمئن شوید `enable_thinking=False` است |
| کیفیت پایین بعد از export | همان چت‌تمپلیتِ آموزش را در استنتاج استفاده کنید |
| دانلود Kaggle خطا داد | `pip install kagglehub` و اجرای مجدد سلول |

## نقشه‌ی راه

- [ ] اضافه‌کردن متریک rhyme/weight (عروض ساده‌شده) به نوت‌بوک ۰۴
- [ ] دیتای جفت‌شده‌ی «موضوع → شعر دست‌ساز» برای بهبود سرودن آزاد
- [ ] آموزش DPO روی جفت بیت‌های خوب/ضعیف
- [ ] سروینگ با vLLM 0.17+ پس از پشتیبانی رسمی

## استناد

```bibtex
@software{hesari2026qwenpersianpoet,
  author  = {Hesari, Hossein},
  title   = {Qwen-Persian-Poet: LoRA Fine-tuning of Qwen3.5-4B on Persian Poetry},
  year    = {2026},
  url     = {https://github.com/Hossein-Hesari/qwen-persian-poet}
}
```

### تشکر و منابع

- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) — Apache-2.0 · [Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) · [Ganjoor](https://ganjoor.net) · [mohammadreza-mohammadi94](https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset) · [kakooch](https://huggingface.co/datasets/kakooch/persian-poetry-qa) · [masoudmarandi](https://huggingface.co/collections/masoudmarandi/persian-datasets) · [saeedtqp / mpwolke (Kaggle)](https://www.kaggle.com/code/mpwolke/persian-books)

## لایسنس

- **کد این ریپو**: MIT — فایل [LICENSE](LICENSE)
- **دیتاست‌ها**: هر یک با لایسنس منبع خودش (GPL-2.0 / CC BY 4.0 / …) — بازتوزیع فقط با رعایت همان لایسنس‌ها

</div>

---

# English Quickstart

Fine-tune **Qwen3.5-4B** on Persian poetry & literature with **Unsloth LoRA**, designed for a **free Colab T4 (16GB)**.

```bash
git clone https://github.com/Hossein-Hesari/qwen-persian-poet.git
cd qwen-persian-poet
pip install -r requirements.txt
python src/check_env.py
python src/data_prep.py            # builds ~70–85k chat-format samples from 4 sources
python src/train_lora.py           # bf16 LoRA (~10GB VRAM); add --max-steps 50 for a smoke test
python src/inference.py --adapter outputs/qwen-persian-poet-lora --out results/ft.json
python src/merge_export.py --adapter outputs/qwen-persian-poet-lora --mode gguf
```

**Pipeline**: baseline eval of raw [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on Persian poetry prompts → SFT dataset from [persian-poetry-qa](https://huggingface.co/datasets/kakooch/persian-poetry-qa) (1.37M rows), [Persian-Poem-Dataset](https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset), the [masoudmarandi Persian-datasets collection](https://huggingface.co/collections/masoudmarandi/persian-datasets), and the [Kaggle PersianBooks dataset](https://www.kaggle.com/datasets/saeedtqp/persian-books-dataset) → Unsloth LoRA (r=16, transformers v5, thinking-mode aware) → before/after evaluation with diversity, repetition and Persian-ratio metrics.

**Notes**: QLoRA 4-bit is not recommended for Qwen3.5 (per Unsloth docs); bf16 LoRA for 4B fits on T4. vLLM 0.16.0 does not support Qwen3.5 — use SGLang or vLLM nightly for serving. Code is MIT; datasets keep their own licenses (GPL-2.0, CC BY 4.0, …).
