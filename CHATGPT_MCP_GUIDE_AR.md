# دليل التشغيل والربط الرسمي لخادم المكتبة الشاملة (Local MCP) مع ChatGPT على Windows 11

يوفّر زر **«الذكاء»** في الشريط العلوي للمكتبة الشاملة الأصلية مدير ربط رسمي وخفيف للقراءة فقط (`Read-Only`) يتيح لـ **ChatGPT** (وعملاء OpenAI المتوافقين مع بروتوكول `Model Context Protocol`) البحث العلمي الموثق في جميع كتب المكتبة الشاملة المحمّلة والكتب المضافة حديثاً دون تعديل أو نسخ قاعدة البيانات.

---

## أولاً: المسار الرسمي للربط مع تطبيق وسحابة ChatGPT (OpenAI Secure MCP Tunnel)

نظراً لأن موصلات `Custom MCP` في ChatGPT تتصل عبر بنية OpenAI السحابية الآمنة، يُحظر تعريض جهاز المستخدم لمنفذ عام مفتوح على الإنترنت؛ وبدلاً من ذلك جرى تضمين العميل الرسمي الصادر فقط من OpenAI (`ext_runtime\bin\tunnel-client.exe`):

1. افتح لوحة المنظمة في منصة OpenAI (`https://platform.openai.com` ← **Settings** ← **Tunnels**) وأنشئ نفقاً جديداً لتحصل على:
   - معرّف النفق (`Tunnel ID`).
   - مفتاح التحكم (`Control Plane API Key`).
2. داخل المكتبة الشاملة، اضغط على خانة **«الذكاء»** في الشريط العلوي.
3. في قسم **«الربط الرسمي مع سحابة وتطبيق ChatGPT (OpenAI Secure MCP Tunnel)»**، أدخل `Tunnel ID` والمفتاح ثم اضغط **«حفظ في مخزن Windows»** (تُخزّن الأسرار مشفّرةً في `Windows Credential Manager` عبر `CredWriteW` ولا تُحفظ في أي ملف نصي).
4. اضغط **«تشغيل ربط ChatGPT»** لبدء اتصال النفق الصادر المشفر (`Outbound TLS`).
5. في تطبيق **ChatGPT** على Windows 11 (أو واجهة الويب لحساب Plus/Pro/Team بعد تفعيل **Developer Mode** من الإعدادات):
   - انتقل إلى **Settings** ← **Connectors / Plugins** ← **Add custom MCP server**.
   - اختر نوع الاتصال **Tunnel** وحدد `Tunnel ID` الخاص بك.

---

## ثانياً: المسار المباشر للعملاء المحليين على نفس الجهاز (`stdio` و `Streamable HTTP`)

يدعم الخادم أيضاً الاتصال المحلي المباشر على نفس جهاز Windows 11 (لأدوات مثل **OpenAI Codex CLI** و **MCP Inspector**):

1. **وضع النقل القياسي المباشر (`stdio`) — لا يتطلب تشغيل منفذ شبكي:**
   - افتح خانة **«الذكاء»** واضغط **«نسخ أمر stdio»**، أو استخدم الأمر:
     ```powershell
     "D:\shamela\ext_runtime\python\python.exe" -B -X utf8 -m shamela_mcp_server --shamela-home "D:\shamela" --transport stdio
     ```
2. **وضع `Streamable HTTP` المحلي المحصّن (`127.0.0.1:18755` فقط):**
   - من خانة **«الذكاء»** اضغط **«تشغيل الخادم المحلي»** ثم **«نسخ رمز المصادقة (Bearer)»**.
   - عنوان الاتصال: `http://127.0.0.1:18755/mcp`
   - ترويسة المصادقة الإلزامية: `Authorization: Bearer <TOKEN>`

---

## ثالثاً: الأدوات العلمية الـ 16 المتاحة والمزامنة التلقائية

- **أدوات الفحص والفهرسة:** `health_check`, `library_stats`, `list_categories`, `list_authors`, `list_books`, `get_book_info`, `get_book_toc`.
- **أدوات البحث والاستقصاء الشامل (مع بيانات تغطية صريحة `coverage` ومعرفات متابعة `next_cursor` لمنع البتر):** `search_exact` (حرفي دقيق)، `search_expanded` (صرفي موسّع بمحلل الخليل الأصلي)، `search`, `fetch`.
- **أدوات القراءة والتوثيق والتحقق من المصدر:** `get_page`, `get_context_window`, `get_book_chunk`, `get_citation`, `verify_source` (يرجع الطبقة الخام وسجل تصحيحات الطبقة الثالثة وبصمة ملف PDF الأصلي).
- **المزامنة الفورية:** بمجرد إضافة أي كتاب جديد عبر خانة **«إضافة كتب»** واكتمال فهرسته، يكتشفه خادم MCP تلقائياً عبر `DirectoryReader.openIfChanged()` دون الحاجة لإعادة تشغيل الخادم أو إعادة ربط الإضافة، مع استبعاد أي كتاب ما زال قيد التحويل آلياً.
