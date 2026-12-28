# المكتبة الشاملة المطورة 2.0 (Shamela v4 OCR Pro + MCP + ABL Bridge)

حزمة التطوير والترقية المتقدمة للمكتبة الشاملة (الإصدار الرابع)، وتشمل:

- **محرك OCR التراثي الهجين (`ext_runtime/ocr_core/`)**: دمج `Qalam` و`Waraqa` و`Nuqta-4B VLM` مع كشف المخطوطات (`manuscript_detector.py`)، والتحكيم الذكي بين المحركات (`ocr_arbitrate.py`)، ومعالجة الصور التراثية (`preprocess_heritage.py`).
- **خادم MCP للبحث العلمي المحلي (`ext_runtime/src/shamela_mcp_server.py`)**: ربط المكتبة مع ChatGPT عبر نفق محلي آمن وإدارة الاعتمادات (`mcp_cred_store.py`).
- **جسر مكتبة أهل البيت (`app/win/64/112/lib/shamela_ext/abl_bridge/` و`ext_runtime/src/abl_worker.py`)**: استيراد وفهرسة الكتب من مكتبة أهل البيت إلى الشاملة.
- **حارس البحث وفهرسة الكتب المضافة (`app/win/64/112/lib/shamela_ext/`)**: واجهة إضافة كتب `PDF` و`TXT`، إدارة الطبقات (`layers_store.py`)، وحماية البحث (`search_guard.py`).

## الأدلة والوثائق
- [دليل البدء السريع](QUICK_START_GUIDE_AR.md)
- [دليل ضبط محرك OCR](OCR_PRO_TUNING_GUIDE_AR.md)
- [معايير ومقارنات OCR](OCR_UPGRADE_BENCHMARK_AR.md)
- [دليل ربط ChatGPT عبر MCP](CHATGPT_MCP_GUIDE_AR.md)
- [البنية التحتية والتراخيص](ARCHITECTURE_AND_LICENSES_AR.md)
- [وثيقة التسليم الكاملة](SHAMELA_1.3_COMPLETE_HANDOFF_AR.md)

## ملاحظة
هذا المستودع يحتوي على الشيفرة البرمجية المصدرية (Python) والوثائق ونصوص التراجع (`Rollback-Shamela.ps1`) فقط، ولا يتضمن الملفات التنفيذية أو قواعد البيانات أو أوزان النماذج الضخمة.
