---
pageClass: compact-tables
---

# 图片与本地 OCR 基准

Markitai 直接在 Rust 内核中离线运行本地 OCR，不依赖 Python 或 PyTorch 运行时，同时提供跨平台便携引擎（`qppocr`，在 Apple Silicon Metal GPU 或 CPU 上运行官方 PP-OCRv6 small ONNX 权重）和隔离进程版 macOS Vision（`markitai-vision-reader`）。它优先保证零配置多语种精度、双栏阅读顺序、完整原生图片解码与极小体积，而将历史手写草书与 LaTeX 公式重建明确交由视觉大模型（`--ocr --llm`）。

> [!NOTE]
> **测试范围与协议披露：** 洁净树编译的 release CLI 二进制 `7841d948`（`31.13 MB`，`git_dirty=false`）在 `Darwin arm64`（18 核、128 GB 内存）上与独立 `.venv` 中的 Python 同行（使用相同 PP-OCRv6 ONNX 权重的 `rapidocr 3.10.1`、`ocrmac 1.0.1`、`easyocr 1.7.2`）同场评测，严格隔离 `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` 并固定 `TZ=UTC`，每行均标注实际执行设备。**执行顺序与基线说明：** Suite 1 的单 PDF 耗时采用 2 轮反序交替测试（Markitai 批处理另行计时），而 Suite 2–5 按固定引擎分块顺序执行（Suite 4–5 中 Markitai 为全新单次批处理进程，Python 同行则在跨 Suite 复用的常驻工作进程中运行，其 `ru_maxrss` 会延续前序套件峰值）。仅 Suite 0、1、5 中的 `markitai-qppocr-metal` 在同一次会话中与 `baseline-84fdad67` 配对运行；其余所有 `84fdad67` 对比（含全部 `markitai-vision` 基线行）均来自先前独立历史会话，下文标 `‡`。

## 先看结论 {#key-takeaways}

- **`SROIE`（150 张真实票据）与 48 页合成 PDF 精度全面第一：** `markitai-qppocr-metal`（`Apple Silicon Metal GPU`）在 48 页合成 PDF 上达到 **`0.0022` CER / `0.9984` NID**（双栏阅读顺序 `1.0000`），并在 `SROIE` 上拿下全部精度指标第一：**`0` 报错、`0.1092` CER (CI)、`0.1628` WER、`0.9039` BoW F1、`0.7324` NID、4 字段实体召回 `98.8%`**（`total` `99.3%`，匹配口径详见[评测方法](#methodology)）。在完全相同的 PP-OCRv6 权重下对比 `rapidocr-ppocrv6`（**CPU**，`0.709 s/张`），`markitai-qppocr` 在 **Metal GPU 上快 `7.3×`**（`0.097 s/张`），在**同为 CPU（NEON CPU）条件下快 `2.4×`**（`0.293 s/张`）。*（SROIE 峰值 RSS 不可直接横向比较：Python 同行工作进程跨越 Suite 1–5 复用，其 `ru_maxrss` 延续了前序套件峰值。）*
- **唯一零配置四语混排引擎且原生解码 `20/20` 图片格式：** 默认 `ocr.lang: "en"` 在 12 张中日韩与混排图片上取得 **`0.0107` CER**（四语混排 EN+ZH+JA+KO 仅 **`0.0034`**），与显式指定语言完全持平。Markitai 两个后端均原生支持 **`20/20`** 种格式（含 HEIC、AVIF、双页 TIFF、SVG）并自动校正 `90°`/`180°`/`270°` 像素旋转（CER `0.0000–0.0035`，同行普遍为 `0.55–0.87`）。
- **`0.148 s` 真实冷启动与 `31–76 MB` 磁盘占用：** `markitai-qppocr-metal` 真冷启动仅 **`0.148 s`**（`12 ms` 加载 + Metal），对比首次编译 E5RT 的 Apple Vision 需 **`25.0 s`**、`rapidocr-ppocrv6` 需 `1.305 s`、`easyocr-mps` 需 `3.930 s`。完整磁盘占用仅 **`31.13 MB`**（`vision`）或 **`62.88–76.37 MB`**（`qppocr`），而 `rapidocr` 为 **`340.15 MB`**（`4.5×`）、`easyocr` 为 **`1,321.27 MB`**（`17.3×`）。
- **纯文本本地 OCR 与 VLM 的清晰边界：** 在 `olmOCR-Bench old_scans`（98 份历史扫描 PDF，含大量 18/19 世纪手写草书）上，所有本地印刷体 OCR 均触及 `12–22%` 天花板（`markitai-qppocr-metal` 居首：`115/526 = 21.9%`，`0.397 s/p`）。在 `old_scans_math`（`36` 份 / `458` 项断言）上，因 `MathTest` 要求 LaTeX 定界符（`$...$`/`$$...$$`，本套 OCR 评测按精确字符串定界符提取而非 Playwright+KaTeX 渲染），所有纯文本本地 OCR 均为 **`0/458 (0.0%)`**；辅助指标公式字母数字召回上，`rapidocr-ppocrv6`（`0.929`）高于 `markitai-qppocr`（`0.870`）。手写草书与 LaTeX 公式场景请启用 `--ocr --llm`。

## 该选哪种引擎？ {#which-tool}

| 如果你需要…… | 可以先试 |
|---|---|
| 高速离线印刷体 OCR（`0.05–0.10 s/张`）、零配置中英日韩混排、双栏阅读顺序、`20/20` 格式（含 SVG/HEIC/AVIF）及 `63–76 MB` 轻量体积 | **`markitai-qppocr`** *（默认；Metal GPU 或 CPU）* |
| 零模型下载（仅 `31.13 MB` 主程序）、更低 CPU 内存（`37–353 MiB`），或 macOS 下最高英文散文/韩文识别精度（可接受首次约 `25 s` E5RT 编译） | **`markitai-vision`** *（仅 macOS）* |
| Python 流程中历史数学扫描页更高的原始字母数字词元召回（辅助诊断 `0.929`） | **`rapidocr-ppocrv6`** |
| 历史手写草书或带 `$...$` / `$$...$$` 的 LaTeX 公式重建 | **Markitai 搭配 VLM（`--ocr --llm`）** |

## 快速对比 {#at-a-glance}

每张表均标明实际执行设备。`↓` 越低越好，`↑` 越高越好。展开[完整结果](#full-results)可查看全部 7 个套件、分类切片与精确字节占用。

### 48 页合成 PDF 与真实 `SROIE` 票据（`n=150`） {#hero-accuracy}

Suite 1（`8` 份扫描 PDF 共 `48` 页，涵盖 `prose`/`numbers`/`cjk`/`columns` × `300-DPI PNG` 与 `150-DPI` 退化扫描，2 轮交替）与 Suite 5（`150` 张 ICDAR 2019 票据，含 24 张 `600-DPI` A4 扫描图 `34.8 MP`）。

<BenchmarkChart id="ocr-cer-comparison" />

| 引擎 | 执行设备标签 | 合成 CER ↓ | 合成 NID ↑ | 合成批处理 s/p ↓ | SROIE 报错 ↓ | SROIE CER_ci ↓ | SROIE 4 字段 ↑ | SROIE s/张 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.0022** | **0.9984** | **0.050** | **0** | **0.1092** | **98.8%** | **0.097** |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0.0022** | **0.9984** | 0.190 | **0** | **0.1092** | **98.8%** | 0.293 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0.0041 | 0.9972 | 0.127 | **0** | 0.1213 | 96.2% | 0.344 |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 0.2896 | 0.8280 | 0.364* | **0** | 0.1125 | 98.2% | 0.709 |
| `ocrmac-vision` | macOS **Vision ANE/GPU**（原生） | 0.3739 | 0.7737 | 0.127* | **0** | 0.1867 | 96.8% | 0.610 |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0.3914 | 0.7412 | 0.346* | **0** | 0.2065 | 84.5% | 0.510 |

*\*Python 同行耗时为常驻工作进程单 PDF 中位数 `s/p`；Markitai 的单 PDF CLI 中位数为 `0.069`（Metal）、`0.232`（CPU）与 `0.156`（Vision）。*

### 零配置多语种（`n=12`）、图片格式（`n=20`）与历史扫描（`olmOCR`） {#hero-multilang-olmocr}

| 引擎 | 零配置 CJK CER ↓ | 显式语言 CJK CER ↓ | 格式解码数 | ROT180 / 270 CER ↓ | `old_scans` 通过 (526) ↑ | `old_scans` s/p ↓ | `old_scans_math` 通过 / 辅助召回 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | **0.0107** | **0.0107** | **20/20** | **0.0035 / 0.0035** | **115 (21.9%)** | **0.397** | 0.0% / 0.870 |
| **`markitai-qppocr-cpu`** | **0.0107** | **0.0107** | **20/20** | **0.0035 / 0.0035** | **115 (21.9%)** | 0.919 | 0.0% / 0.870 |
| **`markitai-vision`** | 0.0289 | 0.0282 | **20/20** | **0.0000 / 0.0000** | 114 (21.7%) | 0.906 | 0.0% / 0.694 |
| `rapidocr-ppocrv6` | 0.1642 | 0.0539 | 19/20 *（不支持 SVG）* | 0.7228 / 0.5579 | 97 (18.4%) | 0.803 | 0.0% / **0.929** |
| `ocrmac-vision` | 0.8053 | 0.1217 | 19/20 *（不支持 SVG）* | 0.7193 / 0.5544 | 102 (19.4%) | 1.228 | 0.0% / 0.837 |
| `easyocr-mps` | 0.9294 | 0.0948 | 19/20 *（不支持 SVG）* | 0.8596 / 0.8702 | 62 (11.8%) | 1.818 | 0.0% / 0.768 |

### 冷启动 / E5RT 编译与磁盘占用 {#hero-startup-footprint}

探针样本为单页退化扫描图（`prose-01-scan.jpg`）与单页历史 PDF（`old_scans/1.pdf`）。磁盘占用按精确十进制 MB（`10^6` 字节）统计，排除软链接重复计数。

<BenchmarkChart id="ocr-sroie-footprint" />

| 技术栈 | 设备标签 | 真冷启动（含首次编译） ↓ | 缓存后冷启动 ↓ | 热态单页 ↓ | 磁盘占用（含 Python） ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.148 s** | **0.148 s** | **0.134 s** *（批处理 0.050）* | 62.88 MB *（核心）* / 76.37 MB *（含韩语）* |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0.253 s | 0.253 s | 0.259 s *（批处理 0.190）* | 62.88 MB *（核心）* / 76.37 MB *（含韩语）* |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 25.012 s *（E5RT 编译）* | 0.479 s‡ | 0.230 s *（批处理 0.127）* | **31.13 MB** *（系统内置模型）* |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | 24.186 s§ *（全新 Python）* | 0.775 s | 0.133 s *（工作进程）* | 112.63 MB *（不含 Py 44.07）* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 1.305 s | 1.305 s | 0.363 s *（工作进程）* | 340.15 MB *（不含 Py 271.59）* |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 3.930 s | 3.930 s | 0.357 s *（工作进程）* | 1,321.27 MB *（不含 Py 1,252.72）* |

*‡来自历史 `baseline-84fdad67` 会话实测（`7841d948` 会话未单独重测 Vision 缓存冷启动）。§来自先前全新 Python 二进制的首次 E5RT 观测值，在 `7841d948` 运行脚本中作为常量记录，未在同一次会话重测。*

## 相比基线版本的改进（`84fdad67` → `7841d948`） {#before-vs-after}

全部 7 项 OCR 与图片管线修复均**零回归**；其中 `markitai-qppocr-metal` 在 Suite 1 与 Suite 5 中于同一次会话配对对比（批处理稳态由 `0.0499` 变为 `0.0500 s/p`，在三位小数显示精度 `0.050 s/p` 下持平），而 Suite 2–4 及全部 `markitai-vision` 基线行取自先前独立的 `baseline-84fdad67` 会话（跨会话历史对照，下文标 `‡`）：

- **`qppocr` CER 降至 1/11.3（`0.0245 → 0.0022`，`-91.2%`），`vision` CER‡ 降至 1/16.3（`0.0675 → 0.0041`，`-93.9%`）：** 保护带横线表格不被插图裁切逻辑误删（`numbers` 表格 CER 在 `qppocr` 上降低 **20.9×**、在 `vision`‡ 上降低 **40.9×**；`cjk` 分别降低 **3.8×** 与 **7.4×**‡），同时修复双栏下方跨栏页脚归属，使 `qppocr` 双栏阅读顺序 NID 从 `0.9895` 提升至 **`1.0000`**。
- **`SROIE` 600-DPI 报错清零（`24 → 0`，`16.0% → 0.0%`）并拿下全精度指标第一：** 放宽独立图片像素上限以支持 `34.81 MP` 标准 600-DPI A4 扫描（同时保留 `>64 MP` 预分配解压炸弹拦截），`qppocr-metal` CER_ci 由 `0.2392` 降至 **`0.1092`**，4 字段实体召回由 `82.2%` 升至 **`98.8%`**（`vision`‡：`81.0% → 96.2%`）。
- **修复 `qppocr` `ROT180` / `ROT270` 倒置识别‡：** 对与整页朝向共识冲突的行重新翻转识别，将 `ROT180` CER 由 `0.3263` 降至 **`0.0035`**（`-98.9%`），`ROT270` 由 `0.1509` 降至 **`0.0035`**（`-97.7%`）。
- **Vision 零配置 CJK 误差降至 1/4.9 且提速 `28.9%–34.7%`‡：** 将纯数字行移出 `en-US` 置信判定后，`markitai-vision` 零配置 CJK CER 从 `0.1420` 降至 **`0.0289`**（`zh_table`：`0.318 → 0.013`，降 `24.5×`；四语 `mixed`：`0.419 → 0.099`，降 `4.2×`），Suite 1 批处理提速 `28.9%`（`0.1783 → 0.1267 s/p`），`old_scans` 提速 `34.7%`（`1.386 → 0.906 s/p`，通过率 `20.9% → 21.7%`）。
- **Markitai 输出中误判斜杠为粗斜体 `***` 清零（`7/20 → 0/20`）‡：** 像素倾斜检测器现跳过非字母标点词元，`/` 分隔符不再输出 `*** / ZH / JA / ***`（仅统计 Markitai 输出；Suite 3 基线为跨会话对照）。

<details>
<summary>完整 84fdad67 → 7841d948 改进审计表（全部 17 项核心指标）</summary>

下表所有倍率与降幅均按原始全精度 JSON 数值计算。标 `‡` 的行对比先前独立的 `baseline-84fdad67` 会话，而非同场配对基线二进制。

| 套件 / 指标 | 后端 | 基线（`84fdad67`） | 终版（`7841d948`） | 变化 |
|---|---|---:|---:|---|
| Suite 1：48 页合成 PDF 汇总 CER ↓ | `qppocr-metal` | 0.0245 | **0.0022** | 误差 -91.2%（11.3× 降低） |
| Suite 1：48 页合成 PDF WER / NID | `qppocr-metal` | 0.0300 / 0.9872 | **0.0078 / 0.9984** | WER -73.9% / NID +1.12 pp |
| Suite 1：`numbers` 表格 CER ↓ | `qppocr-metal` | 0.0645 | **0.0031** | 误差 -95.2%（20.9× 降低） |
| Suite 1：`cjk` 扫描 PDF CER ↓ | `qppocr-metal` | 0.0377 | **0.0099** | 误差 -73.7%（3.8× 降低） |
| Suite 1：`columns` 阅读顺序 NID ↑ | `qppocr-metal` | 0.9895 | **1.0000** | +1.05 pp（100% 完美） |
| Suite 1：48 页合成 PDF 汇总 CER ↓‡ | `vision`（默认） | 0.0675‡ | **0.0041** | 误差 -93.9%（16.3× 降低）‡ |
| Suite 1：`numbers` / `cjk` CER ↓‡ | `vision`（默认） | 0.217 / 0.217‡ | **0.0053 / 0.0293** | 误差分别降 40.9× / 7.4×‡ |
| Suite 1：48 页批处理热态速度 ↓‡ | `vision`（默认） | 0.1783 s/p‡ | **0.1267 s/p** | 提速 -28.9%‡ |
| Suite 2：零配置 CJK（12 图）CER ↓‡ | `vision`（默认） | 0.1420‡ | **0.0289** | 误差 -79.6%（4.9× 降低）‡ |
| Suite 2：`zh_table` / `mixed`（4 语）CER ↓‡ | `vision`（默认） | 0.318 / 0.419‡ | **0.013 / 0.099** | 误差分别降 24.5× / 4.2×‡ |
| Suite 3：`ROT180` / `ROT270` CER ↓‡ | `qppocr-metal` | 0.3263 / 0.1509‡ | **0.0035 / 0.0035** | 误差 -98.9% / -97.7%‡ |
| Suite 3：误判斜杠 `***` 图片数 ↓‡ | `qppocr` & `vision` | 7 / 20 张‡ | **0 / 20 张** | 100% 消除（仅查 Markitai）‡ |
| Suite 4：`olmOCR old_scans`（526 断言） ↑‡ | `qppocr-metal` | 112/526 (21.3%)‡ | **115/526 (21.9%)** | +0.6 pp（全场第一）‡ |
| Suite 4：`olmOCR old_scans` 通过 / 速度‡ | `vision`（默认） | 110 (20.9%), 1.386 s/p‡ | **114 (21.7%), 0.906 s/p** | +0.8 pp 且提速 -34.7%‡ |
| Suite 5：`SROIE`（150 票据）报错数 ↓ | `qppocr` & `vision`‡ | 24 / 150 (16.0%) | **0 / 150 (0.0%)** | 600-DPI A4 全数修复 |
| Suite 5：`SROIE` CER_ci / WER / BoW / Ent4 | `qppocr-metal` | 0.2392 / 0.2832 / 0.8403 / 82.2% | **0.1092 / 0.1628 / 0.9039 / 98.8%** | 全部工具精度指标第一 |
| Suite 5：`SROIE` CER_ci / WER / BoW / Ent4‡ | `vision`（默认） | 0.2467 / 0.2926 / 0.8353 / 81.0%‡ | **0.1213 / 0.1831 / 0.8910 / 96.2%** | CER -50.8% / Ent4 +15.2 pp‡ |

</details>

## 完整结果 {#full-results}

展开下方各套件，可查看标注执行设备的完整明细表、分类指标与精确字节占用。

### Suite 0：冷启动 / E5RT 编译与热态耗时 {#suite-0-cold-warm}

<details>
<summary>首次编译、缓存冷启动与热态单页图/PDF 耗时（全部 6 个引擎）</summary>

探针输入为单页退化扫描图（`synthetic/images/prose-01-scan.jpg`）与单页历史 PDF（`olmocr/pdfs/old_scans/1.pdf`）。macOS 上 `ru_maxrss` 仅统计 CPU 进程常驻内存（Metal、MPS 与 ANE 显存/神经引擎缓冲位于 CPU RSS 之外）。为如实测出 Apple Vision 首次 E5RT 编译耗时，测试将二进制复制为新文件名并重新 ad-hoc 签名（生成全新 CDHash）且使用空白隔离 `HOME`。

| 引擎 | 执行设备标签 | 真冷启动（首次编译 / 进程） | 缓存二进制冷启动 | 热态单页（`prose-01`） | 热态单页 PDF | CPU 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.148 s** *（12 ms 加载 + Metal）* | **0.148 s** | **0.134 s** CLI / **0.050 s/p** 批处理 | **0.409 s** CLI | 277 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0.253 s | 0.253 s | 0.259 s CLI / 0.190 s/p 批处理 | 0.547 s CLI | 531 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 25.012 s *（新 CDHash E5RT：24,469 ms）* | 0.479 s‡ | 0.230 s CLI / 0.127 s/p 批处理 | 0.722 s CLI | **37*** |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 1.305 s *（0.716 初始化 + 0.588 首推）* | 1.305 s | 0.363 s *（工作进程）* | 0.553 s *（工作进程）* | 1,659 |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | 24.186 s§ *（全新 Python 首次运行）* | 0.775 s *（0.541 + 0.234）* | 0.133 s *（工作进程）* | 0.829 s *（工作进程）* | 466 |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 3.930 s *（3.342 初始化 + 0.587 首推）* | 3.930 s | 0.357 s *（工作进程）* | 1.001 s *（工作进程）* | 1,575 |

*\*父进程 CLI RSS；`markitai-vision` 将 Apple Vision 隔离在可终止的 `markitai-vision-reader` 子进程内（详见[本地 OCR 说明](../ocr.md#backends)）。‡来自历史 `baseline-84fdad67` 会话实测（`7841d948` 会话未单独重测）。§来自先前全新 Python 二进制的首次 E5RT 观测值，在 `7841d948` 运行脚本中作为常量记录，未在同一次会话重测。*

</details>

### Suite 1：合成扫描 PDF（`8` 份 PDF，`48` 页） {#suite-1-synthetic}

<details>
<summary>总体精度、吞吐以及按体裁与退化程度分层的完整表格（2 轮交替）</summary>

#### 总体精度与吞吐（`48` 页）

| 引擎 | 设备标签 | 汇总 CER ↓ | 汇总 WER ↓ | 汇总 BoW F1 ↑ | 阅读顺序 NID ↑ | 单 PDF p50 s/p ↓ | 批处理热态 s/p ↓ | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0.0022** | **0.0078** | **0.9930** | **0.9984** | **0.069** | **0.050** | 1,223 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0.0022** | **0.0078** | **0.9930** | **0.9984** | 0.232 | 0.190 | 1,984 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0.0041 | 0.0168 | 0.9881 | 0.9972 | 0.156 | 0.127 | 873 |
| `markitai-baseline-84fdad67` *（参考）* | Apple Silicon **Metal GPU** | *0.0245* | *0.0300* | *0.9870* | *0.9872* | *0.069* | *0.050* | *1,224* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 0.2896 | 0.3132 | 0.9530 | 0.8280 | 0.364 | *（工作进程）* | 1,679 |
| `ocrmac-vision` | macOS **Vision ANE/GPU**（原生） | 0.3739 | 0.6000 | 0.7892 | 0.7737 | 0.127 | *（工作进程）* | **346** |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0.3914 | 0.6132 | 0.7178 | 0.7412 | 0.346 | *（工作进程）* | 1,459 |

#### 按体裁与扫描退化分层（`300-DPI PNG` 对 `150-DPI JPEG q55`）

| 引擎 | `prose` CER / NID | `numbers` CER / NID | `cjk` CER / NID | `columns` BoW F1 / **NID** | `300-DPI PNG` CER | `150-DPI scan` CER |
|---|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | 0.0023 / 0.9977 | **0.0031 / 0.9979** | **0.0099 / 0.9942** | **1.0000 / 1.0000** | **0.0020** | **0.0024** |
| **`markitai-qppocr-cpu`** | 0.0023 / 0.9977 | **0.0031 / 0.9979** | **0.0099 / 0.9942** | **1.0000 / 1.0000** | **0.0020** | **0.0024** |
| **`markitai-vision`** | **0.0009 / 0.9994** | 0.0053 / 0.9956 | 0.0293 / 0.9816 | 0.9978 / 0.9997 | 0.0045 | 0.0038 |
| `rapidocr-ppocrv6` | 0.0024 / 0.9977 | 0.0130 / 0.9923 | 0.1661 / 0.9076 | 0.9994 / 0.6313 | 0.2806 | 0.2986 |
| `ocrmac-vision` | **0.0009** / 0.9993 | 0.1422 / 0.9103 | 0.8196 / 0.3011 | 0.9994 / 0.6308 | 0.3662 | 0.3817 |
| `easyocr-mps` | 0.0575 / 0.9651 | 0.0640 / 0.9571 | 0.9009 / 0.2731 | 0.9408 / 0.6161 | 0.3813 | 0.4015 |

</details>

### Suite 2 与 Suite 3：零配置多语种（`n=12`）及格式/旋转矩阵（`n=20`） {#suite-2-3-cjk-formats}

<details>
<summary>零配置对显式语言 CJK 精度（12 图）与 10 种图片格式/旋转矩阵（20 图）</summary>

#### Suite 2：零配置多语种对比显式语言（`12` 张 CJK / 混排图片）

| 引擎 | 模式 | 汇总 CER ↓ | 汇总 BoW F1 ↑ | `zh` CER | `zh_table` CER | `zhtw` CER | `ja` CER | `ko` CER | `mixed`（4 语）CER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | 零配置（`en`） | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-qppocr-metal`** | 显式语言（`ocr.lang`） | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-qppocr-cpu`** | 零配置（`en`） | **0.0107** | **0.9911** | **0.0000** | **0.0130** | **0.0000** | **0.0119** | 0.0400 | **0.0034** |
| **`markitai-vision`** | 零配置（默认） | 0.0289 | 0.9776 | **0.0000** | **0.0130** | 0.0098 | 0.0143 | **0.0000** | 0.0990 |
| **`markitai-vision`** | 显式语言（`ocr.lang`） | 0.0282 | 0.9776 | **0.0000** | **0.0130** | 0.0098 | **0.0095** | **0.0000** | 0.0990 |
| `rapidocr-ppocrv6` | 零配置（默认） | 0.1642 | 0.8756 | **0.0000** | **0.0130** | **0.0000** | 0.0143 | 0.8675 | 0.0956 |
| `rapidocr-ppocrv6` | 显式语言（`LangRec`） | 0.0539 | 0.9612 | **0.0000** | **0.0130** | **0.0000** | 0.0143 | 0.1725 | 0.0956 |
| `ocrmac-vision` | 零配置（`None`） | 0.8053 | 0.0950 | 0.9974 | 0.5877 | 1.0000 | 0.9452 | 0.9275 | 0.4782 |
| `ocrmac-vision` | 显式语言（`lang_pref`） | 0.1217 | 0.9400 | **0.0000** | 0.0455 | 0.0098 | **0.0095** | **0.0000** | 0.4782 |
| `easyocr-mps` | 零配置（`['en']`） | 0.9294 | 0.1009 | 1.1572 | 0.6331 | 1.2000 | 0.9881 | 1.2875 | 0.4664 |
| `easyocr-mps` | 显式语言（`[lang,'en']`） | 0.0948 | 0.9422 | 0.0464 | 0.0844 | 0.0683 | 0.0595 | 0.0700 | 0.1913 |

#### Suite 3：独立图片格式解码与朝向矩阵（`20` 张图）

测试格式：`PNG`、`JPEG`、`WebP`、`HEIC`、`TIFF`（单页与双页）、`AVIF`、`GIF`、`BMP`、`SVG`，外加 `90°`/`180°`/`270°` 像素旋转与 `JPEG EXIF-6`。格式边界详见[图片与共享资源](../images.md#format-specifics)。归档的 `7841d948` 运行脚本仅在 Markitai 输出上检查 `***`（任意字面 `***` 出现次数），因此同行行记为 `n/m`（未测）。

| 引擎 | 成功解码 | 原生支持格式 | 英文格式 CER ↓ | 多语卡片 CER ↓ | 双页 TIFF BoW F1 ↑ | `ROT90` CER ↓ | `ROT180` CER ↓ | `ROT270` CER ↓ | `EXIF-6` CER ↓ | Markitai `***` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | **20/20** | 全部 10 种含 HEIC/AVIF/双页 TIFF/**SVG** | 0.0058 | **0.0057** | **0.9707** | **0.0000** | **0.0035** | **0.0035** | 0.0070 | **0** |
| **`markitai-qppocr-cpu`** | **20/20** | 全部 10 种含 HEIC/AVIF/双页 TIFF/**SVG** | 0.0058 | **0.0057** | **0.9707** | **0.0000** | **0.0035** | **0.0035** | 0.0070 | **0** |
| **`markitai-vision`** | **20/20** | 全部 10 种含 HEIC/AVIF/双页 TIFF/**SVG** | **0.0000** | 0.1477 | 0.8858 | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0** |
| `rapidocr-ppocrv6` | 19/20 | 9/10 *（不支持 SVG；HEIC 依赖 `pillow-heif`）* | 0.0039 | 0.1307 | 0.9032 | 0.7228 | 0.7228 | 0.5579 | 0.0070 | n/m |
| `ocrmac-vision` | 19/20 | 9/10 *（不支持 SVG；HEIC 依赖 `pillow-heif`）* | **0.0000** | 0.3684 | 0.6519 | 0.7228 | 0.7193 | 0.5544 | **0.0000** | n/m |
| `easyocr-mps` | 19/20 | 9/10 *（不支持 SVG；HEIC 依赖 `pillow-heif`）* | 0.0596 | 0.5010 | 0.5949 | 0.8596 | 0.8596 | 0.8702 | 0.0912 | n/m |

</details>

### Suite 4：`olmOCR-Bench` 历史扫描件（`old_scans` + `old_scans_math`） {#suite-4-olmocr}

<details>
<summary>98 份历史 PDF（526 项断言）与 36 份数学扫描 PDF（458 项断言；纯本地 OCR 公平口径）</summary>

> [!NOTE]
> **纯文本本地 OCR 边界与评分器口径：** `old_scans` 包含大量 18/19 世纪手写草书信件，所有本地印刷体 OCR 引擎均受限于 `~12–22%` 天花板。`old_scans_math` 的 `olmOCR-Bench` `MathTest` 要求输出 LaTeX 定界符（`$...$` / `$$...$$`）；本套 OCR 评测采用精确 LaTeX 定界符字符串提取而非启动 Playwright+KaTeX（不同于完整 [PDF 抽取基准](./pdf-benchmarks.md) 评分器），且所有纯文本本地 OCR 均输出零个公式块（两种口径下均为 `0/458`）。评测时在 `old_scans_math` 上关闭了 `ocr.per_page_routing`（`false`），以保证 15 份带隐藏文本层的混合 PDF 按纯 OCR 口径公平对比。Suite 4 与 Suite 5 按固定引擎分块顺序执行，将全新 Markitai 批处理进程与跨套件复用的常驻 Python 工作进程对比（后者 `ru_maxrss` 延续前序套件峰值，下文标 `†`）。手写草书与 LaTeX 公式场景请启用 `--ocr --llm`。

#### Part B1：`old_scans`（`98` 份历史 PDF，`526` 项官方断言）

| 引擎 | 设备标签 | 官方通过率 ↑ | `present` (279) | `absent` (70) | `order` (177) | 均值 s/p ↓ | 总耗时 (s) | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **115/526 (21.9%)** | **44 (15.8%)** | 47 (67.1%) | **24 (13.6%)** | **0.397** | **38.9** | 3,601 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **115/526 (21.9%)** | **44 (15.8%)** | 47 (67.1%) | **24 (13.6%)** | 0.919 | 90.1 | 3,405 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 114/526 (21.7%) | 42 (15.1%) | 54 (77.1%) | 18 (10.2%) | 0.906 | 88.7 | 2,737 |
| `ocrmac-vision` | macOS **Vision ANE/GPU**（原生） | 102/526 (19.4%) | 40 (14.3%) | 47 (67.1%) | 15 (8.5%) | 1.228 | 120.3 | 2,486† |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 97/526 (18.4%) | 40 (14.3%) | 37 (52.9%) | 20 (11.3%) | 0.803 | 78.7 | 4,513† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 62/526 (11.8%) | 4 (1.4%) | **55 (78.6%)** | 3 (1.7%) | 1.818 | 178.2 | 4,595† |

#### Part B2：`old_scans_math`（`36` 份历史数学扫描，`458` 项 `math` 断言）

| 引擎 | 设备标签 | 精确公式定界符通过 ↑ | 辅助诊断：公式字母数字词元召回 | 均值 s/p ↓ | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | 0/458 (0.0%) | 0.870 | 0.192 | 1,042 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | 0/458 (0.0%) | 0.870 | 0.549 | 1,272 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | 0/458 (0.0%) | 0.694 | 0.443 | **648** |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | 0/458 (0.0%) | **0.929** | 0.595 | 4,513† |
| `ocrmac-vision` | macOS **Vision ANE/GPU**（原生） | 0/458 (0.0%) | 0.837 | **0.124** | 2,486† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | 0/458 (0.0%) | 0.768 | 0.460 | 4,616† |

</details>

### Suite 5 与 Suite 6：`SROIE` 票据（`n=150`）与磁盘占用 {#suite-5-6-sroie-footprint}

<details>
<summary>全部 150 张 ICDAR 2019 票据（含 600-DPI A4 扫描）及精确磁盘占用</summary>

#### Suite 5：`SROIE`（ICDAR 2019，`150` 张扫描票据，CC-BY-4.0）

| 引擎 | 设备标签 | 报错数 | 汇总 CER (CI) ↓ | 汇总 WER ↓ | 汇总 BoW F1 ↑ | 阅读顺序 NID ↑ | 4 字段实体召回 ↑ | `total` 召回 ↑ | 均值 s/张 ↓ | 峰值内存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon **Metal GPU** | **0** | **0.1092** | **0.1628** | **0.9039** | **0.7324** | **98.8%** | **99.3%** | **0.097** | 787 |
| **`markitai-qppocr-cpu`** | Apple Silicon **NEON CPU** | **0** | **0.1092** | **0.1628** | **0.9039** | **0.7324** | **98.8%** | **99.3%** | 0.293 | 910 |
| **`markitai-vision`** | macOS **Vision ANE/GPU** | **0** | 0.1213 | 0.1831 | 0.8910 | 0.7259 | 96.2% | 98.0% | 0.344 | **353** |
| `markitai-baseline-84fdad67` *（参考）* | Apple Silicon **Metal GPU** | *24* | *0.2392* | *0.2832* | *0.8403* | *0.6850* | *82.2%* | *83.3%* | *0.056* | *533* |
| `rapidocr-ppocrv6` | Apple Silicon **CPU**（ONNX） | **0** | 0.1125 | 0.1754 | 0.8900 | 0.7312 | 98.2% | **99.3%** | 0.709 | 4,513† |
| `ocrmac-vision` | macOS **Vision ANE/GPU** | **0** | 0.1867 | 0.2562 | 0.8934 | 0.6999 | 96.8% | 97.3% | 0.610 | 3,186† |
| `easyocr-mps` | Apple Silicon **MPS GPU** | **0** | 0.2065 | 0.4653 | 0.6631 | 0.6602 | 84.5% | 74.7% | 0.510 | 5,518† |

*†Python 同行工作进程在 Suite 1–5 期间保持常驻，其 `ru_maxrss` 延续了前序套件的历史峰值（例如 `rapidocr-ppocrv6` 在 Suite 4 与 Suite 5 均停留在 `4,513 MiB`），而 Markitai 每个套件独立启动新批处理进程。`SROIE` 速度对比：`markitai-qppocr-metal`（Metal GPU，`0.097 s/张`）比 `rapidocr-ppocrv6`（CPU，`0.709 s/张`）快 `7.3×`，而同为 CPU 对比下 `markitai-qppocr-cpu`（NEON CPU，`0.293 s/张`）快 `2.4×`。*

`markitai-qppocr`（`7841d948`）的分字段实体召回：`company` `98.7%`、`date` `98.7%`、`address` `98.7%`、`total` `99.3%`（4 字段均值 `98.8%`）。

#### Suite 6：运行时与模型磁盘占用（精确字节，十进制 MB）

| 技术栈 | 主程序 / 虚拟环境 (MB) | 模型文件 (MB) | 合计不含 Python (MB) | 合计含 Python 3.12 (MB) |
|---|---:|---:|---:|---:|
| **`markitai-vision`** *（仅 macOS）* | **31.13** | **0.00** *（系统内置）* | **31.13** | **31.13** |
| **`markitai-qppocr`（EN/ZH/JA 核心）** | **31.13** | **31.75** | **62.88** | **62.88** |
| **`markitai-qppocr`（默认含韩语）** | **31.13** | **45.24** | **76.37** | **76.37** |
| `ocrmac-vision` | 44.07 | 0.00 *（系统内置）* | 44.07 | 112.63 |
| `rapidocr-ppocrv6` | 226.35 | 45.24 | 271.59 | 340.15 *（4.5× Markitai）* |
| `easyocr-mps` | 873.00 | 379.71 | 1,252.72 | 1,321.27 *（17.3× Markitai）* |

</details>

## 评测方法与公平性 {#methodology}

<details>
<summary>工具版本、设备隔离、PDF 光栅化一致性与指标定义</summary>

- **环境、执行顺序与进程生命周期：** 在 `Darwin arm64`（18 核、128 GB 内存）上运行，`rustc 1.100.1`，各 Python 同行分别安装在独立 `.venv`（Python `3.12.16`），严格隔离 `HOME`/`USERPROFILE`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR` 并固定 `TZ=UTC`。Suite 1 的单 PDF 耗时采用 2 轮反序交替测试（Markitai 批处理另行计时），而 Suite 2–5 按固定引擎分块顺序执行；Suite 4–5 中 Markitai 每次独立启动单批处理进程，Python 同行则在跨越 Suite 1–5 复用的常驻工作进程内运行（导致 `ru_maxrss` 峰值延续至后续套件）。仅 Suite 0、1、5 中的 `markitai-qppocr-metal` 与 `baseline-84fdad67` 同场配对运行，其余 `84fdad67` 对比行均来自先前独立历史会话。
- **PDF 光栅化一致：** 全部 Python 同行均使用 `pypdfium2 5.16.0` 按 `150 DPI` 渲染 PDF 页面，与 Markitai `pdf_media.rs` 中的 `DPI = 150.0` 保持一致。
- **参评引擎配置：**
  - `markitai-qppocr-metal` / `markitai-qppocr-cpu`（`7841d948`，`31.13 MB`，默认 macOS release 特性）：纯 Rust `qppocr`，加载 4 个经校验的 Apache-2.0 ONNX 模型（共 `45.24 MB`：`31.75 MB` PP-OCRv6 EN/ZH/JA 核心 + `13.49 MB` 韩语回退）。
  - `markitai-vision`（`7841d948`）：经由可终止的 `markitai-vision-reader` 子进程调用 Apple Vision，再经 Markitai 版面与 CJK 装配。
  - `rapidocr-ppocrv6`：`rapidocr 3.10.1` + `onnxruntime 1.32.0`（`CPUExecutionProvider`），运行与 `markitai-qppocr` 完全相同的 PP-OCRv6 small ONNX 权重。
  - `ocrmac-vision`：`ocrmac 1.0.1` + `pyobjc-framework-vision 13.1`（独立原生 Apple Vision 框序）。
  - `easyocr-mps`：`easyocr 1.7.2` + `torch 2.16.0`（`gpu=True`，Apple Silicon MPS GPU）。
- **指标定义与评分口径说明：** `CER` / `CER (CI)`（SROIE 忽略大小写）、`WER` 与 `BoW F1` 均在剥离 Markdown 标记后按 CJK 感知口径计算；`Reading-Order NID` 按归一化编辑距离惩罚跨栏错序。`olmOCR-Bench` 的 `present`/`absent`/`order` 直接执行上游单元断言，而 `old_scans_math` 按精确 LaTeX 定界符字符串匹配（未启动 Playwright+KaTeX，不同于 [PDF 抽取基准](./pdf-benchmarks.md)；所有纯文本引擎均输出零个 LaTeX 公式块）。在 `SROIE` 上，归档的 `7841d948` 评分脚本（`scorer_sha256` `d896fd06…`）对 `total` 使用去除符号后的数字子串包含匹配（可能令较短金额匹配进更大数字中）、将缺失参考字段计为通过，并对 `company`/`address` 采用 `partial_ratio >= 85`、`date` 采用精确或 `partial_ratio >= 90` 模糊阈值。运行调优见[本地图片 OCR](../ocr.md)与[转换性能](./performance.md)。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>Tier 1：运行仓库内 CI 回归门禁</summary>

Markitai 在 `crates/markitai-core/tests/ocr_image_gate.rs` 中内置了 5 项全平台确定性合成测试，亚秒级完成、无需下载模型且零外部文件，覆盖 `600-DPI` A4 扫描解码（`4961×7016 = 34.81 MP`）、PNG/BMP/JPEG/16-bit RGBA 预分配解压炸弹与 `>64 MP` 拒绝、10 种位图/矢量解码（含 Alpha 合成与双页 TIFF）、EXIF 朝向（`1`/`3`/`6`/`8`）及 OCR 语言/模型清单契约。

```sh
# 5 项合成图片与本地 OCR CI 门禁（零模型下载）
cargo test -p markitai-core --locked ocr_image_gate
```

</details>

<details>
<summary>Tier 2：外部公开数据集、隔离同行与 SHA-256 溯源摘要</summary>

第三方扫描数据集绝不提交进仓库。如需在本地复现 Tier 2 结果，请在独立隔离的 `.venv` 中安装可选同行工具（`rapidocr`、`ocrmac`、`easyocr`、`pypdfium2`），通过 `markitai doctor --fix` 预下载 Markitai 的 Apache-2.0 ONNX 模型，并拉取下表锁定的公开数据集：

| 语料 | 上游公开来源 | 锁定版本 | 许可证 | 规模 / SHA-256（前缀） |
|---|---|---|---|---|
| Part A1：合成扫描件 | 评测框架生成器 + `docs/validation/drivers/portable-raster-r1/make-scanned.py` | 仓库内置 | CC0-1.0 | 48 图 / 8 PDF（`c20e80acec604a34`） |
| Part A2：格式与旋转矩阵 | 评测框架生成器（10 格式 + 旋转） | 评测框架内置 | CC0-1.0 | 20 张图（`6224f84f5fb5e718`） |
| Part B：`olmOCR-Bench`（`old_scans` + `old_scans_math`） | `huggingface.co/datasets/allenai/olmOCR-bench` | `54a96a6fb6a2` | ODC-BY-1.0 | 98 + 36 PDF（`09dd60ed43f8a81d`） |
| Part C：`SROIE`（ICDAR 2019） | `huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE`（等距抽样 150） | `bffe40c26759` | CC-BY-4.0 | 150 张票据（`72529d756f994a78`） |

完整运行溯源摘要（`2026-12-25T02:05:56Z`，`Darwin arm64`）：

```text
markitai_after_commit:    7841d9480e84052a4a744f052e3d624f6dfe00e9
markitai_before_commit:   84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:    0b090d5248cd9b0889233a3edfefe90356630042d40045e7d8050620bc6e6e52
markitai_before_binary:   4793e3373f27af7f37746e18de21f9a587b8666df899f55f37e2dd54ac51a52b
cargo_lock_sha256:        b1b0c3dcfc99b91cbcec1a9bcfeb38b05f60fa0af12001b354b8b49598f0c01f
scorer_sha256:            d896fd06582e35343b37b810101e5ed95413c934de352e27b07863d921926870
corpus_aggregate_sha256:  54f7f76b761d16c972c05d742e31967f3b71f256c7ac66d0e7a1e0e6a8bbcb66
```

</details>
