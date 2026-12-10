# داده‌ها (Datasets)

این پوشه **شامل خودِ داده‌ها نیست** — همه‌ی دیتاست‌ها در زمان اجرا از منابع اصلی دانلود می‌شوند (هیچ فایل حجیمی در ریپو کامیت نشده است).

## تولید دیتاست SFT

```bash
# نصب پیش‌نیازها (اگر نصب نیستند)
pip install datasets kagglehub pandas

# ساخت کامل (تقریباً ۶۰ تا ۸۰ هزار نمونه)
python src/data_prep.py --output-dir data/processed

# اجرای سریع برای تست
python src/data_prep.py --poetry-qa-max 3000 --poems-max 1000 \
                        --books-max 1000 --collection-max-per-source 1000 \
                        --output-dir data/processed
```

## خروجی‌ها

| فایل | توضیح |
| --- | --- |
| `data/processed/train.jsonl` | نمونه‌های آموزش (~۹۸٪) |
| `data/processed/val.jsonl` | نمونه‌های اعتبارسنجی (~۲٪) |
| `data/processed/stats.json` | آمار هر منبع + تعداد حذف‌شده‌های تکراری |
| `data/raw/` | کش دانلود (دیتاست شعر گیت‌هاب اینجا clone می‌شود) |

## قالب هر سطر (JSONL)

```json
{
  "messages": [
    {"role": "user", "content": "یک نمونه از شعر حافظ"},
    {"role": "assistant", "content": "الا یا ایها الساقی ادر کأساً و ناولها ...\nز عشق ناپدید آمد رمق اما و عشوه‌ها"}
  ],
  "source": "persian-poetry-qa"
}
```

نوت‌بوک ۰۲ (`notebooks/02_prepare_dataset.ipynb`) همین منطق را به‌صورت خودکفا و مرحله‌به‌مرحله اجرا می‌کند و امکان ذخیره‌سازی روی Google Drive را هم دارد.

جزئیات کامل هر منبع (لایسنس، اسکیما، نمونه) → [`docs/DATASETS.md`](../docs/DATASETS.md)
