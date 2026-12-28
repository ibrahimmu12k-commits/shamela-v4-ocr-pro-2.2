<#
.SYNOPSIS
    أداة التراجع الآمن والفوري (Rollback) لتعديلات المكتبة الشاملة الأصلية (OCR المتقدم + MCP) على Windows 11.
.DESCRIPTION
    تستعيد الملف الأصلي غير المعدل library.zip من library.zip.orig في جميع مجلدات النسخ المرقمة،
    وتنهي أي عمليات تحويل أو خوادم VLM/MCP معزولة تابعة للمسار المستهدف بأمان،
    وتزيل حزمة الإضافة البرمجية shamela_ext (واختيارياً أوزان VLM المتقدمة أو ext_runtime بالكامل)
    مع الحفاظ التام على جميع كتب وقواعد بيانات ومذكرات المستخدم دون المساس بها.
#>
param(
    [string]$ShamelaPath = "D:\shamela-v4-ocr-pro",
    [switch]$RemoveExtRuntime = $false,
    [switch]$RemoveAdvancedVlmOnly = $false,
    [switch]$RestorePreSyncMasterBackup = $false
)

$ErrorActionPreference = "Stop"

Write-Host "=== بدء عملية التراجع الآمن للمكتبة الشاملة في: $ShamelaPath ===" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath "$ShamelaPath\shamela.exe")) {
    throw "لم يتم العثور على المكتبة الشاملة في المسار: $ShamelaPath"
}

$normRoot = [System.IO.Path]::GetFullPath($ShamelaPath).TrimEnd('\') + '\'

# 1. إغلاق أي عملية نشطة للمكتبة الشاملة أو خوادم/عمال ext_runtime داخل المسار المستهدف فقط
foreach ($procName in @("shamela", "llama-server", "llama-mtmd-cli", "tunnel-client", "python", "pythonw")) {
    Get-Process -Name $procName -ErrorAction SilentlyContinue | Where-Object {
        $_.Path -and ([System.IO.Path]::GetFullPath($_.Path).StartsWith($normRoot, [System.StringComparison]::OrdinalIgnoreCase))
    } | ForEach-Object {
        Write-Host "إيقاف العملية التابعة للمسار ($($_.ProcessName) - PID: $($_.Id))..." -ForegroundColor Yellow
        if ($_.ProcessName -ieq "shamela") {
            $_.CloseMainWindow() | Out-Null
            Start-Sleep -Seconds 2
        }
        if (-not $_.HasExited) {
            Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

# 2. استعادة library.zip الأصلي حرفياً من library.zip.orig وإزالة حزمة shamela_ext
$win64Dir = Join-Path $ShamelaPath "app\win\64"
if (Test-Path -LiteralPath $win64Dir) {
    Get-ChildItem -LiteralPath $win64Dir -Directory | Where-Object { $_.Name -match '^\d+$' } | ForEach-Object {
        $libDir  = Join-Path $_.FullName "lib"
        $origZip = Join-Path $libDir "library.zip.orig"
        $liveZip = Join-Path $libDir "library.zip"
        $extPkg  = Join-Path $libDir "shamela_ext"

        if (Test-Path -LiteralPath $origZip) {
            Copy-Item -LiteralPath $origZip -Destination $liveZip -Force
            Write-Host "[تم] استعادة library.zip الأصلي في الإصدار الفرعي $($_.Name)" -ForegroundColor Green
        }
        if (Test-Path -LiteralPath $extPkg) {
            Remove-Item -LiteralPath $extPkg -Recurse -Force
            Write-Host "[تم] إزالة حزمة shamela_ext من الإصدار الفرعي $($_.Name)" -ForegroundColor Green
        }
    }
}

# 3. استعادة نسخة master.db الاحتياطية السابقة للمزامنة عند الطلب
if ($RestorePreSyncMasterBackup) {
    $preMaster = Join-Path $ShamelaPath "database\user\backups\master_pre_custom_sync.db"
    if (Test-Path -LiteralPath $preMaster) {
        Copy-Item -LiteralPath $preMaster -Destination (Join-Path $ShamelaPath "database\master.db") -Force
        Write-Host "[تم] استعادة نسخة master.db الاحتياطية السابقة للمزامنة." -ForegroundColor Green
    }
}

# 4. إزالة إضافات VLM المتقدمة فقط (llama-server + Nuqta GGUF) عند الطلب دون حذف بيئة MCP/Waraqa
if ($RemoveAdvancedVlmOnly -and (-not $RemoveExtRuntime)) {
    foreach ($sub in @("ext_runtime\bin\llama", "ext_runtime\ocr_core\models\nuqta")) {
        $targetSub = Join-Path $ShamelaPath $sub
        if (Test-Path -LiteralPath $targetSub) {
            Remove-Item -LiteralPath $targetSub -Recurse -Force
            Write-Host "[تم] إزالة مكون المحرك المتقدم: $sub" -ForegroundColor Green
        }
    }
}

# 5. إزالة بيئة التشغيل المعزولة ext_runtime بالكامل عند الطلب
if ($RemoveExtRuntime) {
    $rtDir = Join-Path $ShamelaPath "ext_runtime"
    if (Test-Path -LiteralPath $rtDir) {
        Remove-Item -LiteralPath $rtDir -Recurse -Force
        Write-Host "[تم] إزالة بيئة التشغيل المعزولة ext_runtime بالكامل." -ForegroundColor Green
    }
}

Write-Host "=== اكتمل التراجع بنجاح وعادت المكتبة الشاملة لحالتها الأصلية 100% ===" -ForegroundColor Cyan
