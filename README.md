# المكتبة الشاملة المطورة 2.0 (Shamela v4 OCR Pro 2.2)

نسخة متطورة ومتكاملة من المكتبة الشاملة (الإصدار الرابع) تضم محرك OCR التراثي الهجين، خادم البحث العلمي المحلي (`MCP`) لربطه مع `ChatGPT`، حارس البحث، وجسر استيراد كتب مكتبة أهل البيت.

---

## التشغيل الفوري على سطح المكتب (للمستخدمين)

1. اذهب إلى صفحة الإصدار الجاهز:
   **[تحميل الإصدار v2.2.0](https://github.com/ibrahimmu12k-commits/shamela-v4-ocr-pro-2.2/releases/tag/v2.2.0)**
2. حمّل الملف **`Shamela-v4-OCR-Pro-2.2-Portable.zip`** وفك الضغط عنه في مجلد على سطح المكتب (أو في أي مسار مثل `D:\shamela-v4-ocr-pro`).
3. شغّل **`Setup-And-Launch.cmd`** (ينشئ اختصاراً على سطح المكتب ويشغّل **`shamela.exe`** فوراً بدون أي إعدادات إضافية).

### (اختياري) تفعيل نماذج Nuqta VLM للبطاقة الرسومية (GPU)
تعمل المكتبة والبحث وحارس البحث وMCP وOCR الأساسي (`Qalam + Waraqa + Tesseract`) فوراً من الملف المحمول أعلاه.
لتفعيل وضع الدقة القصوى `Nuqta-4B / 0.8B VLM`، حمّل ملفات النماذج من نفس صفحة الإصدار `v2.2.0` إلى مجلد `Downloads` أو داخل مجلد المكتبة، ثم شغّل **`Setup-And-Launch.cmd`** وسيقوم تلقائياً بتجميعها ونقلها إلى `ext_runtime\ocr_core\models\nuqta\`:
- `nuqta-ocr-4b-Q4_K_M.gguf.part01` و `nuqta-ocr-4b-Q4_K_M.gguf.part02`
- `nuqta-ocr-4b-mmproj-f16.gguf`
- `nuqta-ocr-0.8b-Q4_K_M.gguf`
- `nuqta-ocr-0.8b-mmproj-f16.gguf`

---

## المكونات الرئيسية في الشيفرة المصدرية
- **واجهة وإضافات الشاملة (`app/win/64/112/lib/shamela_ext/`)**: واجهة إضافة كتب `PDF` و`TXT`، جسر مكتبة أهل البيت (`abl_bridge/`)، إدارة الطبقات (`layers_store.py`)، وحارس البحث (`search_guard.py`).
- **خادم MCP والعمال (`ext_runtime/src/`)**: ربط المكتبة مع `ChatGPT` عبر نفق محلي آمن (`shamela_mcp_server.py`) وإدارة الاعتمادات (`mcp_cred_store.py`).
- **محرك OCR التراثي الهجين (`ext_runtime/ocr_core/`)**: دمج `Qalam` و`Waraqa` و`Nuqta-4B VLM` مع كشف المخطوطات (`manuscript_detector.py`) والتحكيم الذكي (`ocr_arbitrate.py`).

## الأدلة والوثائق
- [دليل البدء السريع](QUICK_START_GUIDE_AR.md)
- [دليل ضبط محرك OCR](OCR_PRO_TUNING_GUIDE_AR.md)
- [معايير ومقارنات OCR](OCR_UPGRADE_BENCHMARK_AR.md)
- [دليل ربط ChatGPT عبر MCP](CHATGPT_MCP_GUIDE_AR.md)
- [البنية التحتية والتراخيص](ARCHITECTURE_AND_LICENSES_AR.md)
- [وثيقة التسليم الكاملة](SHAMELA_1.3_COMPLETE_HANDOFF_AR.md)
