# راهنمای گام‌به‌گام Google Colab

این راهنما اجرای کامل پروژه (ارزیابی پایه → داده → آموزش LoRA → مقایسه) روی **Google Colab رایگان (T4 16GB)** را از صفر توضیح می‌دهد.

---

## ۰. پیش‌نیازها

- یک حساب Google + حساب Kaggle (برای دیتاست کتاب‌ها؛ دانلود با `kagglehub` برای دیتاست‌های عمومی به API-key نیاز ندارد)
- حدود **۱۵–۲۵ گیگابایت فضای دیسک** در Colab (مدل ~۹GB + دیتاست‌ها + چک‌پوینت‌ها)
- اختیاری: توکن Hugging Face فقط اگر بخواهید مدل آموزش‌دیده را به Hub پوش کنید

## ۱. تنظیم Runtime

`Runtime → Change runtime type → T4 GPU`

اگر روی Colab Pro هستید و GPU قوی‌تری دارید، فقط باید `batch-size` را در نوت‌بوک ۰۳ بالا ببرید؛ بقیه‌ی کد بدون تغییر کار می‌کند.

## ۲. ترتیب اجرای نوت‌بوک‌ها

| # | نوت‌بوک | کار | زمان تقریبی روی T4 |
| --- | --- | --- | --- |
| ۱ | `01_baseline_inference.ipynb` | اجرای Qwen3.5-4B **بدون هیچ دیتای فارسی** و ثبت پاسخ‌ها به پرامپت‌های شعر فارسی | ~۱۵ دقیقه |
| ۲ | `02_prepare_dataset.ipynb` | دانلود ۴ منبع دیتا، پاک‌سازی، ترکیب و ساخت `train/val.jsonl` | ~۱۵–۲۵ دقیقه |
| ۳ | `03_finetune_lora.ipynb` | آموزش LoRA با Unsloth | ~۱–۴ ساعت (بسته به حجم دیتا) |
| ۴ | `04_inference_eval.ipynb` | بارگذاری آداپتور، تولید مجدد همان پرامپت‌ها و مقایسه قبل/بعد | ~۲۰ دقیقه |

نکته: نوت‌بوک‌ها از خودکفا هستند — با badge بالای هر کدام در README مستقیم باز می‌شوند و نیازی به clone کردن ریپو نیست.

## ۳. ذخیره‌سازی ماندگار با Google Drive

دیسک Colab با قطع runtime پاک می‌شود. در نوت‌بوک ۰۳ سلولِ Mount Drive را اجرا کنید تا:

- `train/val.jsonl` از Drive خوانده شود (نیازی به اجرای دوباره نوت‌بوک ۰۲ نیست)
- آداپتور نهایی و چک‌پوینت‌ها در `MyDrive/qwen-persian-poet/` ذخیره شوند

```python
from google.colab import drive
drive.mount('/content/drive')
WORK_DIR = '/content/drive/MyDrive/qwen-persian-poet'
```

## ۴. توصیه‌ی اجرا: اول Smoke Test بعد آموزش کامل

قبل از آموزش کامل، در نوت‌بوک ۰۳ مقدار `MAX_STEPS = 50` را فعال کنید (~۵ دقیقه). اگر loss کاهش پیدا کرد و استنتاج درست بود، `MAX_STEPS = -1` کنید تا آموزش کامل اجرا شود.

## ۵. تنظیمات آموزش برای T4 (خلاصه)

| پارامتر | مقدار | توضیح |
| --- | --- | --- |
| روش آموزش | bf16/fp16 LoRA | مصرف VRAM حدود ۱۰GB برای مدل ۴B |
| QLoRA (4bit) | **پیش‌فرض خاموش** | طبق مستندات Unsloth برای Qwen3.5 توصیه نمی‌شود (خطای کوانتیزاسیون بالاتر). اگر VRAM کم آمد با پرچم `--load-in-4bit` فعال کنید |
| `max_seq_length` | 2048 | بیشتر از این روی T4 توصیه نمی‌شود |
| `per_device_train_batch_size` | 2 | با OOM → 1 |
| `gradient_accumulation_steps` | 4 | batch مؤثر = 8 |
| LoRA | r=16, alpha=16 | روی ۷ ماژول خطی |

## ۶. نکات مهم و عیب‌یابی

| مشکل | راه‌حل |
| --- | --- |
| خطای `transformers` هنگام لود Qwen3.5 | Qwen3.5 به **transformers v5** نیاز دارد؛ سلول نصب نوت‌بوک‌ها این را برطرف می‌کند. سلول را دوباره اجرا کنید و runtime را restart کنید |
| اولین آموزش خیلی کند است | طبیعی است — کامپایل کرنل‌های Triton/Mamba روی T4 زمان‌بر است؛ از آموزش دوم سرعت می‌گیرد |
| `CUDA out of memory` | batch=1، کاهش `max_seq_length` به 1024، یا فعال‌کردن `load_in_4bit` |
| خروجی مدل پر از متن «فکر کردن» (`<think>…`) | `strip_think` این را حذف می‌کند؛ همچنین `enable_thinking=False` پاس داده می‌شود |
| پاسخ‌های بعد از export بی‌کیفیت‌تر شدند | در زمان استنتاج باید **همان چت‌تمپلیت زمان آموزش** استفاده شود — پیام Warning رسمی Unsloth |
| دانلود Kaggle خطا داد | `pip install kagglehub` و اجرای مجدد؛ برای دیتاست‌های عمومی توکن لازم نیست |
| `vLLM` مدل را نمی‌شناسد | نسخه 0.16.0 از Qwen3.5 پشتیبانی ندارد — از nightly/0.17+ یا SGLang استفاده کنید |

## ۷. بعد از آموزش

- آداپتور: `outputs/qwen-persian-poet-lora` (و در Drive)
- ادغام با مدل پایه: `model.save_pretrained_merged(..., "merged_16bit")` → سرفصل «خروجی گرفتن» در README
- GGUF برای llama.cpp/Ollama: `save_pretrained_gguf(..., "q4_k_m")`
- پوش به Hub: `model.push_to_hub_merged("user/model", tokenizer, "lora", token=...)`
