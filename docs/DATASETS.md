# مستندات دیتاست‌ها

چهار منبعی که در این پروژه استفاده می‌شوند — همراه با لایسنس، اسکیما و نحوه‌ی تبدیل به قالب چت.

---

## ۱) kakooch/persian-poetry-qa — هسته‌ی اصلی داده‌ی شعر

| | |
| --- | --- |
| آدرس | https://huggingface.co/datasets/kakooch/persian-poetry-qa |
| تعداد ردیف | ۱٬۳۶۶٬۶۲۵ |
| لایسنس | GPL-2.0 (ارث‌رسیده از پروژه‌ی Ganjoor) |
| نقش در پروژه | پرسش/پاسخ شعری: «یک نمونه از شعر X» → بیت‌ها |

### اسکیما

| ستون | نوع | توضیح |
| --- | --- | --- |
| `context` | str | مقدار ثابت «Persian Poetry / شعر فارسی» |
| `question` | str | قالب «یک نمونه از شعر [نام شاعر]» |
| `answer` | str | بیت‌ها؛ مصراع‌ها با **تب (TAB)** جدا شده‌اند |
| `answer_start` | int | همیشه -۱ (پاسخ زیرمجموعه‌ی context نیست) |

### تبدیل در پروژه

- مصراع‌ها: `\t` → خط جدید
- سه قالب پرامپت چرخشی: «یک نمونه از شعر {poet}» / «یک بیت از شعرهای {poet} بگو» / «از اشعار {poet} یک نمونه بنویس»
- استریمینگ و نمونه‌گیری (پیش‌فرض ۳۰هزار نمونه) + فیلتر فارسی‌بودن
- حذف پرامپت‌های تکراری در سطح شاعر

---

## ۲) mohammadreza-mohammadi94/Persian-Poem-Dataset — شعرهای کامل

| | |
| --- | --- |
| آدرس | https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset |
| قالب | هر شعر یک فایل `.txt` (UTF-8) داخل پوشه‌ی شاعر (مولوی، حافظ، فردوسی و…) |
| لایسنس | CC BY 4.0 |
| نقش در پروژه | یادگیری ساختار کل شعر (بیت‌بندی، قافیه، طول) |

### تبدیل در پروژه

- `git clone --depth 1` و پیمایش پوشه‌ها؛ نام پوشه = نام شاعر
- فیلتر طول ۵۰ تا ۱۵۰۰ کاراکتر؛ شعرهای بلندتر در مرز خط بریده می‌شوند
- پرامپت‌های «بخوان/بشنوم/بگو» (بیان صادقانه: مدل **خواندن** شعر کلاسیک را یاد می‌گیرد — برای سرودنِ آزاد، کیفیت سبکی به‌صورت غیرمستقیم بهبود می‌یابد؛ اگر هدفِ صرفِ «سرودن» است، دیتای جفت‌شده‌ی پرامپت/شعر دست‌ساز اضافه کنید)

---

## ۳) کالکشن masoudmarandi/persian-datasets — زیرمجموعه‌ی منتخب

| | |
| --- | --- |
| آدرس | https://huggingface.co/collections/masoudmarandi/persian-datasets |
| توضیح | بزرگ‌ترین کالکشن دیتاست فارسی در HF (+۱۰۰ دیتاست) |
| نقش در پروژه | سیالی عمومی زبان فارسی، دستورالعمل‌محور بودن (instruction-following)، شعر شاهنامه |

### زیرمجموعه‌ی استفاده‌شده (قابل تنظیم در `configs/train_config.yaml`)

| دیتاست | حجم کل | سهم نمونه‌گیری | فرمت |
| --- | --- | --- | --- |
| `mshojaei77/merged_persian_alpaca` | 527k | 12,000 | alpaca |
| `ParsBench/Persian-NoRobots` | 10k | 8,000 | instruct |
| `universitytehran/SlimOrca` | 50k | 8,000 | orca (conversations) |
| `xmanii/Maux-Persian-SFT-30k` | 30k | 8,000 | SFT چت |
| `fibonacciai/shahname` | 99k | 8,000 | شاهنامه |

هر دیتاست با لودر عمومی (`normalize_example` در `src/utils.py`) خوانده می‌شود که چهار فرمت رایج (alpaca، prompt/completion، messages، conversations) را پشتیبانی می‌کند؛ اگر دیتاستی لود نشود یا اسکیمای ناشناخته داشته باشد، **با هشدار رد می‌شود** و بقیه‌ی پایپ‌لاین ادامه پیدا می‌کند. لایسنس هر دیتاست را قبل از انتشار مجدد در صفحه‌ی خودش بررسی کنید.

---

## ۴) PersianBooks (Kaggle) — معرفی کتاب‌های فارسی

| | |
| --- | --- |
| آدرس | https://www.kaggle.com/datasets/saeedtqp/persian-books-dataset |
| تعداد | ۱۶٬۰۰۰ کتاب منتشرشده در طاقچه (تا سال ۲۰۲۰) |
| ستون‌ها | `book_id`, `title`, `description`, `price`, `number_of_page`, `PhysicalPrice`, `publishDate`, `rating` |
| دانلود | `kagglehub.dataset_download("saeedtqp/persian-books-dataset")` — بدون نیاز به API-key |
| نقش در پروژه | دانش متنی عمومی فارسی (نثر مدرن، معرفی/توصیف) |

### تبدیل در پروژه

- فقط ردیف‌های با توضیحات معتبر (≥۴۰ کاراکتر)
- سه قالب پرامپت: «درباره کتاب «X» توضیح بده» و…
- توضیحات طولانی تا ۹۰۰ کاراکتر بریده می‌شوند
- مرجع استفاده در نوت‌بوک: `www.kaggle.com/code/mpwolke/persian-books`

---

## ترکیب نهایی (پیش‌فرض)

| منبع | نمونه |
| --- | --- |
| persian-poetry-qa | 30,000 |
| شعرهای گیت‌هاب | 10,000 |
| کالکشن masoudmarandi (۵ دیتاست) | 44,000 |
| کتاب‌های کگل | 15,000 |
| **جمع (قبل از حذف تکراری)** | **~۹۹,۰۰۰** |
| تکراری‌ها + فیلتر کیفیت | معمولاً ~۱۰–۲۰٪ حذف |
| **خروجی نهایی train+val** | **~۷۰–۸۵ هزار نمونه** |

زمان آموزش یک epoch روی T4 تقریباً ۲–۴ ساعت است؛ برای تست سریع از `--limit-rows` / `MAX_STEPS` استفاده کنید.

## استناد

اگر از این پروژه یا دیتاست‌های آن استفاده کردید، لطفاً منابع اصلی را استناد دهید:

```bibtex
@misc{ganjoor,
  title  = {Ganjoor Digital Library},
  url    = {https://ganjoor.net},
  note   = {Source of Persian poetry data (GPL-2.0)}
}
@misc{persian-poem-dataset,
  author = {Mohammadi, Mohammadreza},
  title  = {Persian-Poem-Dataset},
  url    = {https://github.com/mohammadreza-mohammadi94/Persian-Poem-Dataset},
  note   = {CC BY 4.0}
}
@misc{persian-poetry-qa,
  author = {kakooch},
  title  = {persian-poetry-qa},
  url    = {https://huggingface.co/datasets/kakooch/persian-poetry-qa},
  note   = {GPL-2.0}
}
```
