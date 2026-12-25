---
pageClass: compact-tables
---

# 图片与本地 OCR 基准

Markitai 以纯 Rust 原生运行离线本地 OCR，支持跨平台便携式 PP-OCRv6（`qppocr`，Metal GPU 或 NEON CPU）与隔离的 macOS Vision 辅助进程（`markitai-vision-reader`）。它面向免配置多语种印刷体识别、原生图片解码与轻量分发，无需 Python 或 PyTorch。

> 本地 OCR 于 Apple Silicon（`Darwin arm64`）实测并逐行标注已验证设备（`v2.12.0`，`a26c00f4`）；各套件计时、工作进程与基线口径差异见下方说明。

## 先看结论 {#key-takeaways}

- **合成扫描与真实票据错误率最低：** `markitai-qppocr-metal` 在 48 页合成扫描 PDF 达 **0.0022** 汇总 CER（`0.9984` NID、双栏 `1.0000` NID），在 `SROIE`（`150` 张票据）达 `98.7%` 4 字段召回（`0` 报错、`0.1092` CER_ci）。
- **同权重下快于 RapidOCR 且体积更小：** 按套件重启独立 Python 工作进程测 `SROIE` 时，`markitai-qppocr` 在 Metal GPU 上快 **5.0×**（`0.093` 对 `0.469 s/img`），在匹配 NEON CPU 上快 `1.6×`（`0.291 s/img`），磁盘体积仅 `31.4–76.7 MB`（同类 `340.2–1,321.3 MB`）。
- **手写草书与扫描公式边界：** 印刷体本地 OCR 在历史 `old_scans` 约达 `22%` 上限且在 `old_scans_math` 均为 **0/458**；手写草书与 LaTeX 公式请用 `--ocr --llm`。

## 快速对比 {#at-a-glance}

<a id="hero-multilang-olmocr"></a><a id="suite-1-synthetic"></a><a id="suite-2-3-cjk-formats"></a><a id="suite-4-olmocr"></a>

### 不同任务的准确率 {#hero-accuracy}

<BenchmarkChart id="ocr-cer-comparison" />

在独立图片矩阵（`20` 张图片覆盖 `10` 种格式/变体与旋转用例）上，Markitai 两套后端均原生解码 `20/20`（含 HEIC、AVIF、双页 TIFF 与 SVG；Python 同类为 `19/20`，SVG 失败）并自动纠正 `90°`/`180°`/`270°` 像素旋转（CER `0.0000–0.0035` 对同类 `0.55–0.87`），`v2.12.0` 对称斜杠检测下全部 6 个引擎均为 `0/20`。

在历史扫描集（`old_scans`：`98` 份 PDF、`526` 条断言）上，本地印刷体 OCR 约受限于 `12–22%` 草书上限；在 `old_scans_math`（`36` 份 PDF、`458` 条断言）上，所有纯文本引擎均得 `0/458`（辅助公式词元召回由 `rapidocr-ppocrv6` 的 `0.929` 领先 `markitai-qppocr` 的 `0.870`）。草书手稿与公式合成请用 `--ocr --llm`。

<a id="suite-0-cold-warm"></a><a id="suite-5-6-sroie-footprint"></a>

### 启动与磁盘占用 {#hero-startup-footprint}

<BenchmarkChart id="ocr-sroie-footprint" />

| 引擎 | 设备 | 真实冷启动 s ↓ | 缓存冷启动 s ↓ | 热态单页 s ↓ | CPU RSS MiB ↓ |
|---|---|---:|---:|---:|---:|
| **`markitai-qppocr-metal`** | Apple Silicon Metal GPU | **0.150** | **0.150** | **0.130** | 277.5 |
| **`markitai-qppocr-cpu`** | Apple Silicon NEON CPU | 0.252 | 0.252 | 0.258 | 526.3 |
| **`markitai-vision`** | macOS Vision ANE/GPU, helper | 24.415 | 0.479‡ | 0.215 | **36.9\*** |
| `rapidocr-ppocrv6` | Apple Silicon CPU, ONNX | 1.107 | 1.107 | 0.327 | 1,646.6 |
| `ocrmac-vision` | macOS Vision ANE/GPU, raw | n/m | 0.808 | 0.136 | 465.5 |
| `easyocr-mps` | Apple Silicon MPS GPU | 3.897 | 3.897 | 0.357 | 1,573.4 |

单图探针 `prose-01-scan.jpg`；Markitai 热态值为单次 CLI 调用（48 页批处理 `0.050`/`0.188`/`0.131 s/p`），Python 同类为常驻工作进程推理。`markitai-vision` 真实冷启动强制新鲜 CDHash E5RT 编译（Vision 内部 `23,798 ms`）；`\*`为父 CLI `RUSAGE_SELF` 不含辅助子进程；`‡`已缓存编译结果的冷启动借自 `baseline-84fdad67`；`ocrmac-vision` 真实冷启动在 `a26c00f4` 为未测量（`n/m`，历史 `24.186 s§` 记录见[评测方法](#methodology)）。在 `SROIE` 上，采用完全相同 PP-OCRv6 权重时 `markitai-qppocr` 较 `rapidocr-ppocrv6` CPU 在 Metal GPU 快 `5.0×`、在匹配 NEON CPU 快 `1.6×`。

<a id="before-vs-after"></a>

相比同场配对的 `84fdad67`（`markitai-qppocr-metal` Suite 0、1、5），合成扫描 CER 降低 `11.3×`（`0.0245 → 0.0022`），`SROIE` 报错由 `24` 降至 `0`（`CER_ci 0.2392 → 0.1092`，4 字段 `82.0% → 98.7%`）；`markitai-vision` 的跨会话历史基线对比 `‡`（合成 CER `0.0675 → 0.0041`、免配置 CJK CER `0.1420 → 0.0289`、`old_scans` `20.9% → 21.7%`）均对照历史 `baseline-84fdad67`。

## 该选哪款工具？ {#which-tool}

| 如果你需要 | 可考虑 |
|---|---|
| 快速多语种印刷体 OCR | **Markitai qppocr** |
| macOS 免下载模型 | **Markitai Vision** |
| 历史公式词元召回 | `rapidocr-ppocrv6` |
| 草书手稿或 LaTeX 公式 | Markitai 配合 `--ocr --llm` |

<a id="full-results"></a>

## 评测方法 {#methodology}

<details>
<summary>测量口径、公平性与数据集限制</summary>

- **执行与权重。** `Darwin arm64`（18 核、`TZ=UTC`、隔离 `HOME`/`MARKITAI_HOME`/`XDG_*`/`TMPDIR`），`rustc 1.100.1`，发布版 CLI `markitai`（`31.43 MB`，默认 macOS 特性：portable-ocr + CoreGraphics + Vision），Python `3.12` 独立 `.venv`（`rapidocr 3.10.1` + `onnxruntime 1.32.0` CPU、`ocrmac 1.0.1` + `pyobjc-framework-vision 13.1`、`easyocr 1.7.2` + `torch 2.16.0` MPS）。`qppocr` 与 `rapidocr-ppocrv6` 共用完全相同的 Apache-2.0 PP-OCRv6 小型 ONNX 权重（`31.75 MB` 中英日核心 + `13.49 MB` 韩语回退 = `45.24 MB`）。
- **套件顺序。** Suite 1 按单 PDF 两轮反向交替（Markitai 批处理单独计时）；Suite 2–5 按固定引擎分块运行。
- **工作进程周期。** `v2.12.0`（`run_final_bench.py` `21ff7d01…`）在 Suite 1–5 均按套件重启全新 Python 工作进程（消除跨套件 `ru_maxrss` 延续，如 `rapidocr-ppocrv6` SROIE RSS 为 `2,649.5 MiB` 对 Markitai 全新批处理 `783.5 MiB`）。归档 `7841d948` 会话中 Python 进程跨 Suite 1–5 复用并延续峰值 RSS（历史标记 `†`）。
- **RSS 解读。** CPU 常驻内存不含 Metal、MPS 与 ANE 显存；`markitai-vision` 运行于可终止子进程 `markitai-vision-reader`，故 `\*`父进程 `RUSAGE_SELF` 不含子进程占用（见[本地 OCR 后端](../ocr.md#backends)）。
- **基线配对。** 仅 `markitai-qppocr-metal` 的 Suite 0、1、5 与 `84fdad67` 同场配对；其余 `84fdad67` 对比（含全部 `markitai-vision` 基线）均为跨会话历史基线，标注 `‡`。
- **冷启动探针。** 新文件名加新鲜 ad-hoc `codesign` 构造全新 CDHash 以实测 Vision E5RT 编译（`24.415 s` 真实冷启动对 `0.479 s‡` 缓存冷启动与 `0.215 s` 热态 CLI）。`ocrmac-vision` 真实冷启动在 `a26c00f4` 置空（`n/m`）；归档 `7841d948` 脚本曾以常量记录历史 `24.186 s§` 新鲜 Python 观测值。
- **PDF 栅格化。** Python 同类均以 `pypdfium2` 按 `150 DPI` 栅格化，与 Markitai `150 DPI` 渲染一致。
- **合成与 CJK 评分。** CJK 感知汇总 CER、大小写不敏感票据 `CER_ci` 与阅读顺序 NID，覆盖 `48` 页合成扫描 PDF 与 `12` 张 CJK/混排图，对比默认免配置（`ocr.lang: "en"`）与显式 `ocr.lang`。
- **图片检查。** `v2.12.0` 对全部 6 个引擎对称运行斜杠斜体检测器（均 `0/20`）；归档 `7841d948` 仅在 Markitai 输出检测字面 `***`（同类为 `n/m`）。
- **历史扫描。** `old_scans_math` 校验精确 LaTeX 定界符提取（`0/458`）而非像[PDF 抽取基准](./pdf-benchmarks.md)启动 Playwright+KaTeX，并设 `ocr.per_page_routing=false` 强制对 `15` 份混合 PDF 执行 OCR。
- **SROIE 评分。** `150` 张 ICDAR 2019 票据（含 `24` 张 `600-DPI` A4 扫描）计算 4 字段均值：`company`/`address` 为 `partial_ratio >= 85`，`date` 为精确/紧缩包含或 `partial_ratio >= 90`，`v2.12.0`（`scorer.py` `4593bb07…`）对 `total` 要求完整数字词元匹配并将缺失参考字段排除出分母。
- **历史评分器说明。** 归档 `7841d948` 评分器（`d896fd06…`）对 `total` 采用数字子串匹配并将缺失参考字段计为命中；跨版本对比须统一评分器后再解读。
- **磁盘占用。** 精确十进制 `MB = 10^6 B`，软链接只计一次：`markitai-vision` `31.43 MB`（`0 MB` 系统内置模型）、`markitai-qppocr` 核心 `63.18 MB` / 默认含韩语 `76.67 MB`、`ocrmac-vision` `112.63`（不含 Python `44.07`）、`rapidocr-ppocrv6` `340.15`（`271.59`）、`easyocr-mps` `1,321.27`（`1,252.72`）。另见[转换性能](./performance.md)。

</details>

## 复现方式 {#reproducibility}

<details>
<summary>CI 门禁、数据集版本与 SHA-256 校验值</summary>

Tier 1 门禁无需下载模型（Tier 2 可通过 `markitai doctor --fix` 预下载 ONNX 模型）：

```sh
cargo test -p markitai-core --locked ocr_image_gate
```

| 语料 | 来源 | 固定版本 | 许可 | 规模/SHA-256 前缀 |
|---|---|---|---|---|
| 合成扫描集 | 评测生成器 + `portable-raster-r1/make-scanned.py` | 仓库内置 | CC0-1.0 | 48 页 / 8 PDF（`c20e80acec604a34`） |
| 格式与旋转矩阵 | 评测生成器（10 格式 + 旋转） | 评测内置 | CC0-1.0 | 20 图（`6224f84f5fb5e718`） |
| `olmOCR-Bench`（`old_scans*`） | `huggingface.co/datasets/allenai/olmOCR-bench` | `54a96a6fb6a2` | ODC-BY-1.0 | 98 + 36 PDF（`09dd60ed43f8a81d`） |
| `SROIE`（ICDAR 2019） | `huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE`（等距 150） | `bffe40c26759` | CC-BY-4.0 | 150 张票据（`72529d756f994a78`） |

```text
markitai_after_commit:    a26c00f4baf2acc4bc6522405bed1cdb563d7df7
markitai_before_commit:   84fdad67aee8d6977b55ca2f0adc494684ef12ba
markitai_after_binary:    e51e9f2f55ffbd89e89cb5484753cfb2c1caebfc3d93f86a392b3b0136cbc246
markitai_before_binary:   4793e3373f27af7f37746e18de21f9a587b8666df899f55f37e2dd54ac51a52b
cargo_lock_sha256:        7fc57a9facb8bc3ce3e5743c73bc0d9c8cf9bc9f8dd1a3beaaf1102d47196ef2
scorer_sha256:            4593bb07917b9d3909902f5ff61a0b08c98a48d80bb8c413156ba36ed09aab94
run_final_bench_sha256:   21ff7d0138e7d0dc2d0ee4562d8f1abfc2a0444602b4bf2548b91968757f4c99
run_bench_sha256:         8865ab73645bc2252033419f115328ac2940c4e7b8f40f51451c75349c7f57db
corpus_aggregate_sha256:  54f7f76b761d16c972c05d742e31967f3b71f256c7ac66d0e7a1e0e6a8bbcb66
```

</details>
