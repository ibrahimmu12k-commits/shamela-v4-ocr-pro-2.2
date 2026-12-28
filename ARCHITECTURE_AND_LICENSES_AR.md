# التوثيق المعماري الشامل وسجل الاعتماديات والتراخيص (الإصدار 3.0 — OCR التراثي المتقدم + MCP)

## 1. النظرة المعمارية العامة

صُمّمت منظومة **المكتبة الشاملة المطورة (OCR المتقدم + MCP)** فوق **المكتبة الشاملة الأصلية (الإصدار 4)** وفق مبدأ **الإضافة المعيارية الصرفة غير الإتلافية (`Strict Additive-Only Modular Extension` + `Isolated Offline Runtime`)** دون تعديل أو حذف أي جدول أو فهرس أو خوارزمية في نواة الشاملة الأصلية:

```
┌────────────────────────────────────────────────────────────────────────────┐
│            المكتبة الشاملة الأصلية v4 (Python 3.7 + PySide2 + JVM)         │
│  • library.zip (مع حفظ library.zip.orig للتراجع الفوري في ثانية واحدة)     │
│  • shamela_ext\ (ui_add_books, layers_store, heritage_spell, shamela_sync) │
│  • قواعد البيانات الأصلية (master.db + book/<xxx>/<id>.db + Lucene 10.6.1) │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ IPC JSON (UTF-8 / PYTHONSAFEPATH=1)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│        بيئة التشغيل المعزولة 100% محلياً: D:\shamela\ext_runtime\          │
│                     (Python 3.12 + Rust + ONNX + Vulkan)                   │
│  [المرحلة 0] qalam_bridge.py        -> misraj-ai/qalam 0.1.3 + pypdfium2   │
│  [المرحلة 1] preprocess_heritage.py -> تسطيح الإضاءة + Deskew + فصل الحواشي│
│  [المرحلة 2] turath.py / waraqa     -> Waraqa 0.1.2 ONNX + Paddle/Tesseract│
│  [المرحلة 3] vlm_local.py           -> Nuqta-Arabic-OCR-4B / 0.8B (Vulkan0)│
│  [المرحلة 4] ocr_arbitrate.py       -> التحكيم التكيفي + حارس التشكيل NFC  │
│  [خادم البحث] shamela_mcp_server.py -> Read-Only Local MCP (SQLite+Lucene) │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. منظومة الطبقات الأربع لحماية الأمانة النصية (`custom_books_ext.db`)

1. **الطبقة الأولى (`layer1_sources` + `custom_vault\`):** حفظ ملف `PDF` أو `TXT` الأصلي حرفياً دون أي ضغط أو تعديل مع التحقق الإلزامي ببصمة `SHA-256` قبل كل عملية تحويل أو استئناف.
2. **الطبقة الثانية (`layer2_raw_pages` — محمية بمشغل `trg_layer2_immutable_update`):** حفظ النص الخام المستخرج لكل صفحة (`raw_body` للمتن و`raw_foot` للحاشية) مع بيانات المحرك والثقة، ويمنع مشغل SQLite تعديلها منعاً باتاً.
3. **الطبقة الثالثة (`layer3_patches` — `heritage_spell.py`):** طبقة تصحيح بصري تراثي محافظة وغير إتلافية، تحمي الأعلام والأسانيد والآيات القرآنية والكلمات المشكولة والمصطلحات العلمية، مع إمكانية الاعتماد أو التراجع الفردي/الكلي أو التعطيل الفوري دون إعادة OCR.
4. **الطبقة الرابعة (`layer4_rendered_pages`):** النص النهائي المولّد حتمياً والمُفهرس ذرياً في قواعد الشاملة ومحرك `Apache Lucene 10.6.1` مع ربط الصفحات بملف `PDF` المصور الأصلي.

---

## 3. أوضاع دقة التحويل في واجهة «إضافة كتب»

1. **تلقائي هجين ذكي (`smart_hybrid` — موصى به):**
   - يستخرج الصفحات الرقمية العربية السليمة فوراً عبر `Qalam 0.1.3` بسرعة فائقة ودقة `100%`.
   - يعالج الصفحات المصوّرة الواضحة عبر `Waraqa 0.1.2 ONNX`، ويوجّه تلقائياً أي صفحة معقدة أو مزخرفة أو كثيفة التشكيل أو أي سطر تقل ثقته عن `90%` إلى نموذج الرؤية اللغوية **`Nuqta-Arabic-OCR-4B`** المسرّع على بطاقة **NVIDIA RTX 4050 (`Vulkan0`)**.
2. **دقة قصوى للخطوط المعقدة والتشكيل الكامل (`vlm_max`):**
   - يمرر جميع الصفحات عبر المعالجة البصرية التراثية (`460 DPI`) ونموذج **`Nuqta-Arabic-OCR-4B VLM`** مباشرةً مع الفصل الهندسي الدقيق بين المتن والحاشية والأعمدة المزدوجة.
3. **سريع اقتصادي (`cpu_fast` — CPU فقط):**
   - يستخدم `Qalam 0.1.3` + `Waraqa 0.1.2 ONNX` على المعالج المركزي فقط بصفر استهلاك لذاكرة البطاقة الرسومية `VRAM`.

---

## 4. توثيق التراخيص والالتزام القانوني الكامل

جميع المحركات والنماذج المضافة داخل `D:\shamela\ext_runtime\` تعمل محلياً 100% (`Offline`) ومرخصة بتراخيص مفتوحة المصدر صريحة ومرفقة:

| المكون / النموذج | الإصدار | الترخيص | المسار داخل `ext_runtime\` |
|---|---|---|---|
| **Nuqta-Arabic-OCR-4B-GGUF** & **0.8B-GGUF** | `Q4_K_M` + `mmproj-f16` | **Apache License 2.0** | `ocr_core\models\nuqta\LICENSE` |
| **nuqta-ocr** (أدوات تحضير الصور وفحص الحلقات) | `0.4.0` | **Apache License 2.0** | `python\Lib\site-packages\nuqta\` |
| **misraj-ai/qalam** (استخراج PDF الرقمي العربي) | `0.1.3` | **MIT / Apache-2.0** | `python\Lib\site-packages\qalam\` |
| **llama.cpp (`llama-server.exe` Vulkan)** | `b13714` | **MIT License** (+ LLVM OpenMP) | `bin\llama\LICENSE-LLVM-OpenMP` |
| **Waraqa OCR ONNX** (`v1.onnx` + `lines.onnx`) | `0.1.2` | **Apache License 2.0** | `ocr_core\waraqa\LICENSE` & `NOTICE` |
| **PaddleOCR-v5-ar ONNX** & **Tesseract LSTM** | `v5` / `ara_best` | **Apache License 2.0** | `ocr_core\tessdata\LICENSE` |
| **Python Embedded Runtime** | `3.12` | **PSF-2.0** | `python\LICENSE.txt` |
| **ONNX Runtime, RapidFuzz, FastMCP, Starlette, Uvicorn** | قياسي | **MIT License** | `python\Lib\site-packages\` |
| **OpenCV-Headless, NumPy, Pillow, pypdfium2, JPype1** | قياسي | **Apache-2.0 / BSD-3-Clause / HPND** | `python\Lib\site-packages\` |
| **PyMuPDF (`fitz`)** | `1.26.7` | **AGPL-3.0** (استخدام محلي شخصي فقط) | `python\Lib\site-packages\pymupdf\` |

- **المكتبة الشاملة الأصلية (الإصدار 4):** بقيت نواتها وقواعد بياناتها الأصلية ومحرك بحثها دون أي مساس أو فك تشفير، مع إمكانية التراجع الفوري الكامل إلى الحالة الأصلية حرفياً في ثانية واحدة عبر `Rollback-Shamela.ps1`.
