/**
 * Single source of truth for all 12 bilingual benchmark charts across the
 * 5 Markitai benchmark guides (`docs/{html,pdf,office,ocr,format}-benchmarks.md`
 * and `docs/zh/*`).
 *
 * Every numeric value, denominator, device tag, and cross-session / exposure
 * footnote mirrors the verified numbers published on the corresponding page.
 */

export interface BiText {
  en: string
  zh: string
}

export type SeriesRole = 'primary' | 'accent' | 'baseline' | 'peer' | 'gpu' | 'reference'

export interface HorizontalBarItem {
  label: string | BiText
  value: number
  /** Exact formatted value shown at the right edge of the row. */
  valueLabel: string
  /** Optional concise secondary metric(s) shown next to the primary value. */
  secondary?: string | BiText
  /** Optional compact tier / runtime / device pill beside the tool name. */
  badge?: string | BiText
  badgeTone?: 'neutral' | 'accent' | 'gpu' | 'muted'
  role: SeriesRole
}

export interface HorizontalBarPanel {
  id: string
  /** Optional panel heading when a chart displays multiple stacked panels. */
  heading?: BiText
  /** Short scale/direction hint (e.g. "↑ Higher is better" or "Log scale · ↓ Lower is better"). */
  direction: BiText
  scale: 'linear' | 'log'
  /** Linear max value or log domain [min, max]. */
  domain: [number, number]
  ticks: { value: number; label: string }[]
  /** Optional axis unit suffix. */
  axisLabel?: BiText
  items: HorizontalBarItem[]
}

export interface HorizontalBarView {
  id: string
  tabLabel: BiText
  panel: HorizontalBarPanel
}

export interface HorizontalBarsChart {
  id: string
  kind: 'horizontal-bars'
  eyebrow: BiText
  title: BiText
  subtitle: BiText
  /** Stacked panels (rendered simultaneously so readers see all data without clicking). */
  panels?: HorizontalBarPanel[]
  /** Interactive metric/format tabs sharing the same chart card. */
  views?: HorizontalBarView[]
  footnote?: BiText
}

export interface GroupedDeltaItem {
  label: BiText
  /** Normalized bar percent [0, 100] for baseline and current. */
  beforePct: number
  afterPct: number
  beforeLabel: string
  afterLabel: string
  deltaLabel: string | BiText
  deltaTone?: 'gain' | 'neutral'
}

export interface GroupedDeltaChart {
  id: string
  kind: 'grouped-delta'
  eyebrow: BiText
  title: BiText
  subtitle: BiText
  beforeLegend: BiText
  afterLegend: BiText
  axisTicks: { pct: number; label: string }[]
  items: GroupedDeltaItem[]
  footnote?: BiText
}

export interface ScatterPoint {
  id: string
  label: string
  /** Optional short secondary annotation line under the label (e.g. "0.870 · 2.58 ms"). */
  sublabel?: string
  /** Full detail text for hover/focus readout. */
  detail: BiText
  x: number
  y: number
  role: SeriesRole
  /** Pixel offset from point center in SVG viewBox coordinates (580x350). */
  dx: number
  dy: number
  anchor: 'start' | 'middle' | 'end'
  leader?: boolean
}

export interface ScatterFrontierChart {
  id: string
  kind: 'scatter-frontier'
  eyebrow: BiText
  title: BiText
  subtitle: BiText
  xLabel: BiText
  yLabel: BiText
  optimalHint: BiText
  xDomain: [number, number]
  yDomain: [number, number]
  xTicks: { value: number; label: string }[]
  yTicks: { value: number; label: string }[]
  /** Ordered point IDs forming the Pareto frontier polyline (optional). */
  frontierIds?: string[]
  /** Progression arrows showing baseline -> current movement. */
  arrows?: { from: string; to: string }[]
  points: ScatterPoint[]
  legend: { role: SeriesRole; label: BiText }[]
  footnote?: BiText
}

export type BenchmarkChartSpec =
  | HorizontalBarsChart
  | GroupedDeltaChart
  | ScatterFrontierChart

export const BENCHMARK_CHARTS = {
  // =========================================================================
  // 1. HTML Benchmarks (docs/html-benchmarks.md & docs/zh/html-benchmarks.md)
  // =========================================================================
  'html-frontier': {
    id: 'html-frontier',
    kind: 'scatter-frontier',
    eyebrow: { en: 'Quality vs. Speed Frontier', zh: '质量与速度帕累托前沿' },
    title: {
      en: 'WCXB Body S3-F1 vs. WebMainBench Warm Latency',
      zh: 'WCXB 正文 S3-F1 对比 WebMainBench 热态耗时',
    },
    subtitle: {
      en: 'Top-left is optimal: higher extraction F1 (n=505) at lower median ms/page (log scale, n=545)',
      zh: '越靠左上越优：更高正文抽取 F1（n=505）与更低中位耗时 ms/页（对数刻度，n=545）',
    },
    xLabel: {
      en: '← Faster · WMB-545 Warm Median Latency (ms/page, log scale)',
      zh: '← 更快 · WMB-545 热态中位耗时（ms/页，对数刻度）',
    },
    yLabel: { en: 'WCXB S3-F1 ↑', zh: 'WCXB S3-F1 ↑' },
    optimalHint: { en: '↖ Faster + Higher F1', zh: '↖ 更快且更高 F1' },
    xDomain: [0.65, 55],
    yDomain: [0.802, 0.851],
    xTicks: [
      { value: 1, label: '1 ms' },
      { value: 2, label: '2' },
      { value: 5, label: '5' },
      { value: 10, label: '10' },
      { value: 20, label: '20' },
      { value: 50, label: '50' },
    ],
    yTicks: [
      { value: 0.81, label: '0.81' },
      { value: 0.82, label: '0.82' },
      { value: 0.83, label: '0.83' },
      { value: 0.84, label: '0.84' },
    ],
    arrows: [{ from: 'markitai-v211', to: 'markitai-after' }],
    points: [
      {
        id: 'markitai-after',
        label: 'Markitai (38e539e8)',
        sublabel: '0.839 · 1.01 ms',
        detail: {
          en: 'Markitai 38e539e8 (Rust, dev-exposed on WCXB): 0.839 S3-F1, 1.01 ms p50, 90.6 MiB/s',
          zh: 'Markitai 38e539e8（Rust，WCXB 开发期看过）：S3-F1 0.839，热态 p50 1.01 ms，90.6 MiB/s',
        },
        x: 1.01,
        y: 0.839,
        role: 'primary',
        dx: 14,
        dy: -4,
        anchor: 'start',
      },
      {
        id: 'markitai-v211',
        label: 'Markitai (v2.11.0)',
        detail: {
          en: 'Markitai v2.11.0 baseline (Rust): 0.823 S3-F1, 1.01 ms p50, 90.2 MiB/s',
          zh: 'Markitai v2.11.0 基线（Rust）：S3-F1 0.823，热态 p50 1.01 ms，90.2 MiB/s',
        },
        x: 1.01,
        y: 0.823,
        role: 'baseline',
        dx: 13,
        dy: -2,
        anchor: 'start',
      },
      {
        id: 'dom-smoothie',
        label: 'dom-smoothie',
        detail: {
          en: 'dom-smoothie (Rust): 0.818 S3-F1, 1.16 ms p50, 78.3 MiB RSS',
          zh: 'dom-smoothie（Rust）：S3-F1 0.818，热态 p50 1.16 ms，峰值内存 78.3 MiB',
        },
        x: 1.16,
        y: 0.818,
        role: 'peer',
        dx: 12,
        dy: 14,
        anchor: 'start',
      },
      {
        id: 'webxtract',
        label: 'webxtract',
        detail: {
          en: 'webxtract (Node ESM): 0.812 S3-F1, 2.24 ms p50, 40.0 MiB/s',
          zh: 'webxtract（Node ESM）：S3-F1 0.812，热态 p50 2.24 ms，40.0 MiB/s',
        },
        x: 2.24,
        y: 0.812,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'rs-trafilatura',
        label: 'rs-trafilatura*',
        detail: {
          en: 'rs-trafilatura (Rust, shares WCXB author/draft): 0.838 S3-F1, 6.23 ms p50',
          zh: 'rs-trafilatura（Rust，与 WCXB 同作者/草稿来源）：S3-F1 0.838，热态 p50 6.23 ms',
        },
        x: 6.23,
        y: 0.838,
        role: 'peer',
        dx: 0,
        dy: -12,
        anchor: 'middle',
      },
      {
        id: 'readability-linkedom',
        label: 'readability-linkedom',
        detail: {
          en: 'readability-stock-linkedom (Node): 0.810 S3-F1, 6.24 ms p50',
          zh: 'readability-stock-linkedom（Node）：S3-F1 0.810，热态 p50 6.24 ms',
        },
        x: 6.24,
        y: 0.81,
        role: 'peer',
        dx: 0,
        dy: 17,
        anchor: 'middle',
      },
      {
        id: 'trafilatura-py',
        label: 'trafilatura-py',
        detail: {
          en: 'trafilatura-py (Python): 0.835 S3-F1, 10.37 ms p50, 7.6 MiB/s',
          zh: 'trafilatura-py（Python）：S3-F1 0.835，热态 p50 10.37 ms，7.6 MiB/s',
        },
        x: 10.37,
        y: 0.835,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'readability-jsdom',
        label: 'readability-jsdom',
        detail: {
          en: 'readability-stock-jsdom (Node): 0.810 S3-F1, 23.97 ms p50',
          zh: 'readability-stock-jsdom（Node）：S3-F1 0.810，热态 p50 23.97 ms',
        },
        x: 23.97,
        y: 0.81,
        role: 'peer',
        dx: 0,
        dy: 17,
        anchor: 'middle',
      },
      {
        id: 'defuddle',
        label: 'defuddle',
        detail: {
          en: 'defuddle (Node, timed 544/545): 0.832 S3-F1, 29.65 ms p50',
          zh: 'defuddle（Node，计时 544/545 页）：S3-F1 0.832，热态 p50 29.65 ms',
        },
        x: 29.65,
        y: 0.832,
        role: 'peer',
        dx: 0,
        dy: 18,
        anchor: 'middle',
      },
    ],
    legend: [
      { role: 'primary', label: { en: 'Markitai (38e539e8)', zh: 'Markitai（38e539e8）' } },
      { role: 'baseline', label: { en: 'Baseline (v2.11.0)', zh: '基线（v2.11.0）' } },
      { role: 'peer', label: { en: 'Peer extractors', zh: '同类工具' } },
    ],
    footnote: {
      en: 'Single-session warm library calls on Darwin arm64 (defuddle timed 544/545 on WMB). Disclosures: Markitai 38e539e8 is dev-exposed on wcxb_test; *rs-trafilatura shares WCXB author and 504/511 draft markers.',
      zh: 'Darwin arm64 单次会话热态库调用（defuddle 在 WMB 计时 544/545 页）。披露：Markitai 38e539e8 在 wcxb_test 属开发期看过；*rs-trafilatura 与 WCXB 同作者且 504/511 份参考带草稿标记。',
    },
  },

  'html-meta-delta': {
    id: 'html-meta-delta',
    kind: 'grouped-delta',
    eyebrow: { en: 'Before → After Upgrade', zh: '升级前后对比' },
    title: {
      en: 'Metadata, Body & Technical Content (v2.11.0 → 38e539e8)',
      zh: '元数据、正文与技术内容保真度（v2.11.0 → 38e539e8）',
    },
    subtitle: {
      en: 'Paired interleaved comparison on WCXB test and independent WebMainBench-545',
      zh: '在 WCXB 测试集与独立 WebMainBench-545 上的同场配对交替对比',
    },
    beforeLegend: { en: 'v2.11.0 (afa7a161)', zh: 'v2.11.0 基线（afa7a161）' },
    afterLegend: { en: 'Current (38e539e8)', zh: '升级版（38e539e8）' },
    axisTicks: [
      { pct: 0, label: '0%' },
      { pct: 25, label: '25%' },
      { pct: 50, label: '50%' },
      { pct: 75, label: '75%' },
      { pct: 100, label: '100%' },
    ],
    items: [
      {
        label: { en: 'WCXB Title Exact (n=509)', zh: 'WCXB 标题精确匹配（n=509）' },
        beforePct: 56.4,
        afterPct: 74.3,
        beforeLabel: '56.4%',
        afterLabel: '74.3%',
        deltaLabel: '+17.9pp',
      },
      {
        label: { en: 'WCXB Author Exact (n=188)', zh: 'WCXB 作者精确匹配（n=188）' },
        beforePct: 38.8,
        afterPct: 66.0,
        beforeLabel: '38.8%',
        afterLabel: '66.0%',
        deltaLabel: '+27.2pp',
      },
      {
        label: { en: 'WCXB Published Date (n=264)', zh: 'WCXB 发布日期（n=264）' },
        beforePct: 68.6,
        afterPct: 85.6,
        beforeLabel: '68.6%',
        afterLabel: '85.6%',
        deltaLabel: '+17.0pp',
      },
      {
        label: { en: 'WMB-545 Language Exact (n=451)', zh: 'WMB-545 语言标识匹配（n=451）' },
        beforePct: 0.0,
        afterPct: 66.1,
        beforeLabel: '0.0%',
        afterLabel: '66.1%',
        deltaLabel: '+66.1pp',
      },
      {
        label: { en: 'WCXB Body S3-F1 (n=505)', zh: 'WCXB 正文 S3-F1（n=505）' },
        beforePct: 82.3,
        afterPct: 83.9,
        beforeLabel: '0.823',
        afterLabel: '0.839',
        deltaLabel: '+0.016',
      },
      {
        label: { en: 'WMB-545 Code-Edit (n=91)', zh: 'WMB-545 代码相似度（n=91）' },
        beforePct: 87.3,
        afterPct: 87.3,
        beforeLabel: '0.873',
        afterLabel: '0.873',
        deltaLabel: { en: '#1 held', zh: '保持第一' },
        deltaTone: 'neutral',
      },
      {
        label: { en: 'WMB-545 Formula (n=131)', zh: 'WMB-545 公式相似度（n=131）' },
        beforePct: 81.9,
        afterPct: 82.0,
        beforeLabel: '0.819',
        afterLabel: '0.820',
        deltaLabel: { en: '+0.001 · #1', zh: '+0.001 · 第一' },
      },
    ],
    footnote: {
      en: 'Bars map both % match rates and 0–1 similarity scores to a 0–100% scale. Uncredited-author false positives rose slightly from 0.0% to 0.8% (2/256 consensus-filtered); Defuddle code/formula also rose 0.905 → 0.954 / 0.843 → 0.900.',
      zh: '柱长统一将百分比命中率与 0–1 相似度映射到 0–100% 刻度。无署名作者误报率从 0.0% 略升至 0.8%（共识过滤 2/256）；Defuddle 套件代码与公式亦由 0.905/0.843 升至 0.954/0.900。',
    },
  },

  // =========================================================================
  // 2. PDF Benchmarks (docs/pdf-benchmarks.md & docs/zh/pdf-benchmarks.md)
  // =========================================================================
  'pdf-odl-frontier': {
    id: 'pdf-odl-frontier',
    kind: 'scatter-frontier',
    eyebrow: { en: 'Stratum 1 · Quality vs. Latency', zh: '分层 1 · 质量与延迟前沿' },
    title: {
      en: 'OpenDataLoader-200 Overall Score vs. Warm Latency',
      zh: 'OpenDataLoader-200 综合得分对比热态单页延迟',
    },
    subtitle: {
      en: '200 digital PDFs: Tier A CPU peers (circles) vs. Tier B GPU/OCR stacks (diamonds/teal)',
      zh: '200 份数字 PDF：Tier A 纯 CPU 工具（圆点）对比 Tier B GPU/OCR 栈（菱形/青色）',
    },
    xLabel: {
      en: '← Faster · Warm Median Latency (ms/page, log scale)',
      zh: '← 更快 · 热态中位耗时（ms/页，对数刻度）',
    },
    yLabel: { en: 'ODL-200 Overall ↑', zh: 'ODL-200 综合分 ↑' },
    optimalHint: { en: '↖ Faster + Higher Score', zh: '↖ 更快且更高得分' },
    xDomain: [1.2, 135],
    yDomain: [0.5, 0.99],
    xTicks: [
      { value: 2, label: '2 ms' },
      { value: 5, label: '5' },
      { value: 10, label: '10' },
      { value: 20, label: '20' },
      { value: 50, label: '50' },
      { value: 100, label: '100' },
    ],
    yTicks: [
      { value: 0.55, label: '0.55' },
      { value: 0.65, label: '0.65' },
      { value: 0.75, label: '0.75' },
      { value: 0.85, label: '0.85' },
      { value: 0.9, label: '0.90' },
    ],
    frontierIds: ['pdf-inspector-stock', 'markitai-native', 'markitai-ocr-paddle', 'docling-mps'],
    arrows: [{ from: 'markitai-baseline', to: 'markitai-native' }],
    points: [
      {
        id: 'markitai-native',
        label: 'markitai-native',
        sublabel: '0.870 · 2.58 ms',
        detail: {
          en: 'markitai-native (2c318922, Tier A CPU NEON): 0.870 Overall, 0.820 TEDS, 0.874 DP Tab-F1, 2.58 ms/pg p50',
          zh: 'markitai-native（2c318922，Tier A CPU NEON）：综合 0.870，TEDS 0.820，DP Tab-F1 0.874，p50 2.58 ms/页',
        },
        x: 2.58,
        y: 0.87,
        role: 'primary',
        dx: 15,
        dy: -17,
        anchor: 'start',
      },
      {
        id: 'markitai-ocr-paddle',
        label: 'markitai-ocr-paddle',
        sublabel: '0.874 · 16.6 ms',
        detail: {
          en: 'markitai-ocr-paddle (2c318922, Tier B Metal GPU): 0.874 Overall, 0.915 NID, 0.840 TEDS, 16.62 ms/pg p50',
          zh: 'markitai-ocr-paddle（2c318922，Tier B Metal GPU）：综合 0.874，NID 0.915，TEDS 0.840，p50 16.62 ms/页',
        },
        x: 16.62,
        y: 0.874,
        role: 'accent',
        dx: 0,
        dy: 32,
        anchor: 'middle',
        leader: true,
      },
      {
        id: 'docling-mps',
        label: 'docling-mps (GPU)',
        sublabel: '0.887 · 67.7 ms',
        detail: {
          en: 'docling-mps (Tier B Apple Silicon MPS GPU, 1.32 GiB disk): 0.887 Overall, 0.884 TEDS, 67.71 ms/pg p50',
          zh: 'docling-mps（Tier B MPS GPU，1.32 GiB 体积）：综合 0.887，TEDS 0.884，p50 67.71 ms/页',
        },
        x: 67.71,
        y: 0.887,
        role: 'gpu',
        dx: 48,
        dy: -30,
        anchor: 'end',
        leader: true,
      },
      {
        id: 'pymupdf4llm',
        label: 'pymupdf4llm',
        detail: {
          en: 'pymupdf4llm (Tier A CPU, AGPL-3.0): 0.863 Overall, 0.773 TEDS, 55.50 ms/pg p50 (21.5× slower warm p50)',
          zh: 'pymupdf4llm（Tier A CPU，AGPL-3.0）：综合 0.863，TEDS 0.773，p50 55.50 ms/页（热态 p50 慢 21.5×）',
        },
        x: 55.5,
        y: 0.863,
        role: 'peer',
        dx: -4,
        dy: 36,
        anchor: 'middle',
        leader: true,
      },
      {
        id: 'markitai-baseline',
        label: '84fdad67',
        detail: {
          en: 'markitai-native baseline (84fdad67, Tier A CPU): 0.850 Overall, 0.744 TEDS, 2.48 ms/pg p50',
          zh: 'markitai-native 基线（84fdad67，Tier A CPU）：综合 0.850，TEDS 0.744，p50 2.48 ms/页',
        },
        x: 2.48,
        y: 0.85,
        role: 'baseline',
        dx: 22,
        dy: 22,
        anchor: 'start',
        leader: true,
      },
      {
        id: 'pdf-inspector-stock',
        label: 'pdf-inspector-stock',
        detail: {
          en: 'pdf-inspector-stock 1.25.2 (Tier A CPU, unpatched): 0.870 Overall, 0.800 TEDS, 1.99 ms/pg p50',
          zh: 'pdf-inspector-stock 1.25.2（Tier A CPU，未打补丁）：综合 0.870，TEDS 0.800，p50 1.99 ms/页',
        },
        x: 1.99,
        y: 0.87,
        role: 'peer',
        dx: -26,
        dy: 68,
        anchor: 'start',
        leader: true,
      },
      {
        id: 'kreuzberg',
        label: 'kreuzberg',
        detail: {
          en: 'kreuzberg (Tier A CPU): 0.691 Overall, 0.018 TEDS, 6.45 ms/pg p50',
          zh: 'kreuzberg（Tier A CPU）：综合 0.691，TEDS 0.018，p50 6.45 ms/页',
        },
        x: 6.45,
        y: 0.691,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'markitdown',
        label: 'markitdown',
        detail: {
          en: 'markitdown (Tier A CPU): 0.589 Overall, 0.273 TEDS, 36.74 ms/pg p50',
          zh: 'markitdown（Tier A CPU）：综合 0.589，TEDS 0.273，p50 36.74 ms/页',
        },
        x: 36.74,
        y: 0.589,
        role: 'peer',
        dx: 10,
        dy: -4,
        anchor: 'start',
      },
      {
        id: 'pypdf',
        label: 'pypdf',
        detail: {
          en: 'pypdf (Tier A CPU): 0.578 Overall, 0.000 TEDS, 5.10 ms/pg p50',
          zh: 'pypdf（Tier A CPU）：综合 0.578，TEDS 0.000，p50 5.10 ms/页',
        },
        x: 5.1,
        y: 0.578,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'liteparse',
        label: 'liteparse',
        detail: {
          en: 'liteparse (Tier A CPU): 0.572 Overall, 0.000 TEDS, 2.75 ms/pg p50',
          zh: 'liteparse（Tier A CPU）：综合 0.572，TEDS 0.000，p50 2.75 ms/页',
        },
        x: 2.75,
        y: 0.572,
        role: 'peer',
        dx: -4,
        dy: -12,
        anchor: 'middle',
      },
      {
        id: 'pdfplumber',
        label: 'pdfplumber',
        detail: {
          en: 'pdfplumber (Tier A CPU): 0.562 Overall, 0.000 TEDS, 22.20 ms/pg p50',
          zh: 'pdfplumber（Tier A CPU）：综合 0.562，TEDS 0.000，p50 22.20 ms/页',
        },
        x: 22.2,
        y: 0.562,
        role: 'peer',
        dx: 0,
        dy: 17,
        anchor: 'middle',
      },
    ],
    legend: [
      { role: 'primary', label: { en: 'Markitai CPU', zh: 'Markitai CPU' } },
      { role: 'accent', label: { en: 'Markitai Metal OCR', zh: 'Markitai Metal OCR' } },
      { role: 'gpu', label: { en: 'Tier B GPU (docling)', zh: 'Tier B GPU（docling）' } },
      { role: 'baseline', label: { en: 'Baseline 84fdad67', zh: '基线 84fdad67' } },
      { role: 'peer', label: { en: 'Tier A CPU peers', zh: 'Tier A CPU 同类' } },
    ],
    footnote: {
      en: 'Single-session interleaved run on Darwin arm64 (ODL-200, n=200). Dashed polyline traces the Pareto frontier; markitai-native matches pdf-inspector-stock Overall (0.870) while raising TEDS (+0.020) and DP Tab-F1 (+0.010).',
      zh: 'Darwin arm64 单次交替会话（ODL-200，n=200）。虚线为帕累托前沿；markitai-native 与 pdf-inspector-stock 综合分同为 0.870，同时表格 TEDS 提升 +0.020、DP Tab-F1 提升 +0.010。',
    },
  },

  'pdf-readoc-speed': {
    id: 'pdf-readoc-speed',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Stratum 2 · Multi-Page Throughput', zh: '分层 2 · 多页吞吐量' },
    title: {
      en: 'READoc-100 Throughput (881 Pages Across 100 Multi-Page PDFs)',
      zh: 'READoc-100 处理吞吐（100 份多页 PDF，共 881 页）',
    },
    subtitle: {
      en: '50 GitHub docs (332p) + 50 arXiv papers (549p), 2 interleaved warm rounds on Darwin arm64',
      zh: '50 份 GitHub 文档（332 页）+ 50 份 arXiv 论文（549 页），Darwin arm64 两轮热态交替实测',
    },
    panels: [
      {
        id: 'readoc-throughput',
        direction: { en: '↑ Higher pages/s is faster (linear)', zh: '↑ 页/秒越高越快（线性刻度）' },
        scale: 'linear',
        domain: [0, 400],
        ticks: [
          { value: 0, label: '0' },
          { value: 100, label: '100' },
          { value: 200, label: '200' },
          { value: 300, label: '300' },
          { value: 400, label: '400 p/s' },
        ],
        items: [
          {
            label: 'markitai-native (2c318922)',
            value: 376.3,
            valueLabel: '376.3 p/s',
            secondary: '1.28 ms/pg · BoW 0.906',
            badge: 'CPU NEON',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'pdf-inspector-stock',
            value: 370.2,
            valueLabel: '370.2 p/s',
            secondary: '1.45 ms/pg · BoW 0.888',
            badge: 'CPU NEON',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'liteparse',
            value: 254.7,
            valueLabel: '254.7 p/s',
            secondary: '2.17 ms/pg · BoW 0.960',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: { en: 'pypdf (1 err)', zh: 'pypdf（1 错误）' },
            value: 112.6,
            valueLabel: '112.6 p/s',
            secondary: '5.76 ms/pg · BoW 0.707',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'kreuzberg',
            value: 104.8,
            valueLabel: '104.8 p/s',
            secondary: '5.92 ms/pg · NID 0.910',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'pymupdf4llm',
            value: 11.5,
            valueLabel: '11.5 p/s',
            secondary: '59.46 ms/pg · MHS 0.618',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
        ],
      },
    ],
    footnote: {
      en: 'markitai-native runs 32.7× faster than pymupdf4llm on READoc-100 and 13.9× faster than Tier B docling-mps on matched READoc-20 (138p: 0.0046 vs 0.0644 s/pg). kreuzberg (0.910) leads raw NID.',
      zh: 'markitai-native 在 READoc-100 上比 pymupdf4llm 快 32.7×，在匹配 READoc-20（138 页）上比 Tier B docling-mps 快 13.9×（0.0046 对 0.0644 s/pg）。原始阅读顺序 NID 由 kreuzberg（0.910）领先。',
    },
  },

  'pdf-olmocr-cpu': {
    id: 'pdf-olmocr-cpu',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Stratum 3 · Full olmOCR-Bench (Tier A CPU)', zh: '分层 3 · 完整 olmOCR-Bench（Tier A 纯 CPU）' },
    title: {
      en: 'All 9 CPU Configurations Across 1,403 PDFs (8,413 Assertions)',
      zh: '全部 9 组 CPU 配置在 1,403 份 PDF（8,413 条断言）上的通过率',
    },
    subtitle: {
      en: 'Toggle Overall (8-bucket) vs. Digital macro (5-split); mean speed shown beside each bar',
      zh: '可切换 8 桶总分与 5 切分数字宏均；每行右侧标注平均单页耗时',
    },
    views: [
      {
        id: 'overall',
        tabLabel: { en: 'Overall (8 buckets)', zh: '总分（8 桶）' },
        panel: {
          id: 'olmocr-overall',
          direction: { en: '↑ Higher pass rate is better', zh: '↑ 通过率越高越好' },
          scale: 'linear',
          domain: [0, 45],
          ticks: [
            { value: 0, label: '0%' },
            { value: 15, label: '15%' },
            { value: 30, label: '30%' },
            { value: 45, label: '45%' },
          ],
          items: [
            {
              label: 'markitai-native (2c318922)',
              value: 38.6,
              valueLabel: '38.6%',
              secondary: { en: 'Digital 39.8% · 0.0068 s/pg', zh: '数字 39.8% · 0.0068 s/pg' },
              badge: 'CPU NEON',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'pymupdf4llm',
              value: 36.6,
              valueLabel: '36.6%',
              secondary: { en: 'Digital 38.5% · 0.1202 s/pg', zh: '数字 38.5% · 0.1202 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai-native (84fdad67)',
              value: 36.2,
              valueLabel: '36.2%',
              secondary: { en: 'Digital 36.1% · 0.0066 s/pg', zh: '数字 36.1% · 0.0066 s/pg' },
              badge: { en: 'Baseline', zh: '基线' },
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'pdf-inspector-stock',
              value: 32.4,
              valueLabel: '32.4%',
              secondary: { en: 'Digital 33.1% · 0.0043 s/pg', zh: '数字 33.1% · 0.0043 s/pg' },
              badge: 'CPU NEON',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'kreuzberg',
              value: 32.3,
              valueLabel: '32.3%',
              secondary: { en: 'Digital 31.6% · 0.0169 s/pg', zh: '数字 31.6% · 0.0169 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pypdf',
              value: 30.3,
              valueLabel: '30.3%',
              secondary: { en: 'Digital 28.4% · 0.0139 s/pg', zh: '数字 28.4% · 0.0139 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 28.7,
              valueLabel: '28.7%',
              secondary: { en: 'Digital 25.8% · 0.0770 s/pg', zh: '数字 25.8% · 0.0770 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'liteparse',
              value: 28.2,
              valueLabel: '28.2%',
              secondary: { en: 'arxiv_math 64.4% · 0.0062 s/pg', zh: 'arxiv_math 64.4% · 0.0062 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pdfplumber',
              value: 20.0,
              valueLabel: '20.0%',
              secondary: { en: 'Digital 12.0% · 0.0507 s/pg', zh: '数字 12.0% · 0.0507 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
      {
        id: 'digital',
        tabLabel: { en: 'Digital macro (5 splits)', zh: '数字宏均（5 切分）' },
        panel: {
          id: 'olmocr-digital',
          direction: { en: '↑ Higher digital macro pass rate is better', zh: '↑ 数字切分通过率越高越好' },
          scale: 'linear',
          domain: [0, 45],
          ticks: [
            { value: 0, label: '0%' },
            { value: 15, label: '15%' },
            { value: 30, label: '30%' },
            { value: 45, label: '45%' },
          ],
          items: [
            {
              label: 'markitai-native (2c318922)',
              value: 39.8,
              valueLabel: '39.8%',
              secondary: { en: 'Overall 38.6% · 0.0068 s/pg', zh: '总分 38.6% · 0.0068 s/pg' },
              badge: 'CPU NEON',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'pymupdf4llm',
              value: 38.5,
              valueLabel: '38.5%',
              secondary: { en: 'Overall 36.6% · 0.1202 s/pg', zh: '总分 36.6% · 0.1202 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai-native (84fdad67)',
              value: 36.1,
              valueLabel: '36.1%',
              secondary: { en: 'Overall 36.2% · 0.0066 s/pg', zh: '总分 36.2% · 0.0066 s/pg' },
              badge: { en: 'Baseline', zh: '基线' },
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'pdf-inspector-stock',
              value: 33.1,
              valueLabel: '33.1%',
              secondary: { en: 'Overall 32.4% · 0.0043 s/pg', zh: '总分 32.4% · 0.0043 s/pg' },
              badge: 'CPU NEON',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'kreuzberg',
              value: 31.6,
              valueLabel: '31.6%',
              secondary: { en: 'Overall 32.3% · 0.0169 s/pg', zh: '总分 32.3% · 0.0169 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pypdf',
              value: 28.4,
              valueLabel: '28.4%',
              secondary: { en: 'Overall 30.3% · 0.0139 s/pg', zh: '总分 30.3% · 0.0139 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 25.8,
              valueLabel: '25.8%',
              secondary: { en: 'Overall 28.7% · 0.0770 s/pg', zh: '总分 28.7% · 0.0770 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'liteparse',
              value: 25.1,
              valueLabel: '25.1%',
              secondary: { en: 'arxiv_math 64.4% · 0.0062 s/pg', zh: 'arxiv_math 64.4% · 0.0062 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pdfplumber',
              value: 12.0,
              valueLabel: '12.0%',
              secondary: { en: 'Overall 20.0% · 0.0507 s/pg', zh: '总分 20.0% · 0.0507 s/pg' },
              badge: 'CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
    ],
    footnote: {
      en: 'markitai-native leads all 9 CPU tools at 17.8× higher mean speed than pymupdf4llm (0.0068 vs 0.1202 s/pg) and +6.2pp over unpatched pdf-inspector-stock. Tier B GPU docling-mps ran only on matched Digital-200 (59.4% vs markitai-native 41.9%, 52× slower).',
      zh: 'markitai-native 位居全部 9 组 CPU 工具第一，平均速度比 pymupdf4llm 快 17.8×（0.0068 对 0.1202 s/pg），总分领先未打补丁 pdf-inspector-stock +6.2pp。Tier B GPU docling-mps 仅测匹配 Digital-200（59.4% 对 markitai-native 41.9%，慢 52×）。',
    },
  },

  // =========================================================================
  // 3. Office Benchmarks (docs/office-benchmarks.md & docs/zh/office-benchmarks.md)
  // =========================================================================
  'office-docx-quality': {
    id: 'office-docx-quality',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Real-World Stress · Pandoc DOCX Torture', zh: '真实压力测试 · Pandoc DOCX 套件' },
    title: {
      en: 'Unbiased S3-F1 Across 82 Real-World DOCX Fixtures',
      zh: '82 份真实 DOCX 压力样本上的无偏 S3-F1 与热态耗时',
    },
    subtitle: {
      en: 'Markitai ranks #1 among unbiased peers (0.912 @ 0.29 ms p50, 0 errors); pandoc* shown as GT ceiling',
      zh: 'Markitai 在无偏同行中排名第一（0.912 @ 0.29 ms p50，零报错）；pandoc* 为自生参考上限',
    },
    panels: [
      {
        id: 'pandoc-docx-f1',
        direction: { en: '↑ Higher S3-F1 is better (warm p50 ms beside value)', zh: '↑ S3-F1 越高越好（右侧附热态 p50 ms）' },
        scale: 'linear',
        domain: [0, 1],
        ticks: [
          { value: 0, label: '0.0' },
          { value: 0.25, label: '0.25' },
          { value: 0.5, label: '0.50' },
          { value: 0.75, label: '0.75' },
          { value: 1, label: '1.00' },
        ],
        items: [
          {
            label: 'markitai (025421bf)',
            value: 0.912,
            valueLabel: '0.912',
            secondary: { en: '0.29 ms p50 · 0 err', zh: '0.29 ms p50 · 0 错' },
            badge: 'Rust · #1',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'markitdown',
            value: 0.909,
            valueLabel: '0.909',
            secondary: { en: '6.74 ms p50 · 0 err', zh: '6.74 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'mammoth',
            value: 0.909,
            valueLabel: '0.909',
            secondary: { en: '2.56 ms p50 · 0 err', zh: '2.56 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'markitai (84fdad67)',
            value: 0.904,
            valueLabel: '0.904',
            secondary: { en: '0.29 ms p50 · 0 err', zh: '0.29 ms p50 · 0 错' },
            badge: { en: 'Baseline', zh: '基线' },
            badgeTone: 'muted',
            role: 'baseline',
          },
          {
            label: 'anydoc-stock 0.2.4',
            value: 0.896,
            valueLabel: '0.896',
            secondary: { en: '0.26 ms p50 · 0 err', zh: '0.26 ms p50 · 0 错' },
            badge: 'Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'docling',
            value: 0.868,
            valueLabel: '0.868',
            secondary: { en: '4.06 ms p50 · 0 err', zh: '4.06 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: { en: 'kreuzberg (1 err)', zh: 'kreuzberg（1 错）' },
            value: 0.86,
            valueLabel: '0.860',
            secondary: { en: '1.32 ms p50 · 1 err', zh: '1.32 ms p50 · 1 错' },
            badge: 'Py+Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'pandoc*',
            value: 0.981,
            valueLabel: '0.981*',
            secondary: { en: '89.3 ms p50 · GT ref', zh: '89.3 ms p50 · 参考上限' },
            badge: { en: 'GT ceiling', zh: '参考上限' },
            badgeTone: 'muted',
            role: 'reference',
          },
        ],
      },
    ],
    footnote: {
      en: 'jgm/pandoc DOCX torture suite (n=82, 3 interleaved warm rounds on Darwin arm64). *Reference Markdown derives from Pandoc golden .native ASTs, so pandoc* is shown as ceiling reference only.',
      zh: 'jgm/pandoc DOCX 压力套件（n=82，Darwin arm64 三轮热态交替）。*参考答案由 Pandoc 自有 .native 黄金 AST 渲染而来，pandoc* 仅作上限参考，不计入无偏排名。',
    },
  },

  'office-cold-start': {
    id: 'office-cold-start',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Cold Single-File Startup (Log Scale)', zh: '单文件冷启动耗时（对数刻度）' },
    title: {
      en: 'Process Spawn-to-Exit Latency: Native Rust Driver vs. Peers',
      zh: '进程拉起到退出墙钟耗时：原生 Rust 驱动对比同类工具',
    },
    subtitle: {
      en: '5 interleaved runs (p50 ms). Markitai uses dedicated library driver markitai-office-bench (7.6–10.1 ms across 5 formats)',
      zh: '5 轮交替实测（p50 ms）。Markitai 测自纯库基准驱动 markitai-office-bench（5 格式共 7.6–10.1 ms）',
    },
    views: [
      {
        id: 'docx',
        tabLabel: { en: 'DOCX (7 tools)', zh: 'DOCX（7 工具）' },
        panel: {
          id: 'cold-docx',
          direction: { en: 'Log scale · ↓ Lower ms is faster', zh: '对数刻度 · ↓ 耗时越低越快' },
          scale: 'log',
          domain: [1, 2500],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 9.2,
              valueLabel: '9.20 ms',
              secondary: '12 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (025421bf)*',
              value: 10.1,
              valueLabel: '10.1 ms',
              secondary: { en: '15 MiB · 7.6–10.1 ms (5 fmts)', zh: '15 MiB · 全 5 格式 7.6–10.1 ms' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 60.4,
              valueLabel: '60.4 ms',
              secondary: '45 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'mammoth',
              value: 159.2,
              valueLabel: '159.2 ms',
              secondary: { en: '50 MiB · DOCX only', zh: '50 MiB · 仅 DOCX' },
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pandoc',
              value: 191.1,
              valueLabel: '191.1 ms',
              secondary: '121 MiB RSS',
              badge: 'Haskell CLI',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 476.6,
              valueLabel: '476.6 ms',
              secondary: '159 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1681.2,
              valueLabel: '1,681.2 ms',
              secondary: { en: '365 MiB · 1,623–1,737 ms (3 fmts)', zh: '365 MiB · 3 格式 1,623–1,737 ms' },
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
      {
        id: 'xlsx',
        tabLabel: { en: 'XLSX (5 tools)', zh: 'XLSX（5 工具）' },
        panel: {
          id: 'cold-xlsx',
          direction: { en: 'Log scale · ↓ Lower ms is faster', zh: '对数刻度 · ↓ 耗时越低越快' },
          scale: 'log',
          domain: [1, 2500],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 6.56,
              valueLabel: '6.56 ms',
              secondary: '7 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (025421bf)*',
              value: 7.91,
              valueLabel: '7.91 ms',
              secondary: { en: '12 MiB · 220× vs docling', zh: '12 MiB · 比 docling 快 220×' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 61.3,
              valueLabel: '61.3 ms',
              secondary: '43 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 431.2,
              valueLabel: '431.2 ms',
              secondary: '142 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1736.9,
              valueLabel: '1,736.9 ms',
              secondary: '359 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
      {
        id: 'pptx',
        tabLabel: { en: 'PPTX (5 tools)', zh: 'PPTX（5 工具）' },
        panel: {
          id: 'cold-pptx',
          direction: { en: 'Log scale · ↓ Lower ms is faster', zh: '对数刻度 · ↓ 耗时越低越快' },
          scale: 'log',
          domain: [1, 2500],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 7.39,
              valueLabel: '7.39 ms',
              secondary: '8 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (025421bf)*',
              value: 8.31,
              valueLabel: '8.31 ms',
              secondary: { en: '12 MiB · 195× vs docling', zh: '12 MiB · 比 docling 快 195×' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 62.5,
              valueLabel: '62.5 ms',
              secondary: '42 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 434.2,
              valueLabel: '434.2 ms',
              secondary: '141 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1622.6,
              valueLabel: '1,622.6 ms',
              secondary: '360 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
    ],
    footnote: {
      en: '*Disclosure: Markitai cold timings invoke the library-only Rust benchmark driver (markitai-office-bench, default-features=false), not the full packaged markitai CLI binary. ODT/RTF cold driver medians are 7.57 / 7.73 ms.',
      zh: '*口径披露：Markitai 冷启动测自专用纯库 Rust 基准驱动（markitai-office-bench，default-features=false），并非完整打包的 markitai CLI 二进制。ODT/RTF 驱动冷启动中位数为 7.57 / 7.73 ms。',
    },
  },

  'office-meta-delta': {
    id: 'office-meta-delta',
    kind: 'grouped-delta',
    eyebrow: { en: 'Before → After Upgrade', zh: '升级前后对比' },
    title: {
      en: 'Metadata & Structural Gains (84fdad67 → 025421bf)',
      zh: '元数据与结构保真提升（84fdad67 → 025421bf）',
    },
    subtitle: {
      en: 'Paired single-session audit across Canonical (76), SpreadsheetBench V2 (60), and Pandoc DOCX (82)',
      zh: '同次会话配对审计：标准套件（76）、SpreadsheetBench V2（60）与 Pandoc DOCX（82）',
    },
    beforeLegend: { en: 'Baseline (84fdad67)', zh: '基线（84fdad67）' },
    afterLegend: { en: 'Current (025421bf)', zh: '新版（025421bf）' },
    axisTicks: [
      { pct: 0, label: '0%' },
      { pct: 25, label: '25%' },
      { pct: 50, label: '50%' },
      { pct: 75, label: '75%' },
      { pct: 100, label: '100%' },
    ],
    items: [
      {
        label: { en: 'Title & Author Meta (70 OOXML/ODF/RTF)', zh: '标题与作者元数据（70 份 OOXML/ODF/RTF）' },
        beforePct: 0,
        afterPct: 100,
        beforeLabel: '0.0%',
        afterLabel: '100.0%',
        deltaLabel: '0% → 100%',
      },
      {
        label: { en: 'Canonical PPTX Head-F1 (n=14)', zh: '标准 PPTX 标题 Head-F1（n=14）' },
        beforePct: 96.2,
        afterPct: 98.6,
        beforeLabel: '0.962',
        afterLabel: '0.986',
        deltaLabel: '+0.024',
      },
      {
        label: { en: 'Canonical PPTX S3-F1 (n=14)', zh: '标准 PPTX 正文 S3-F1（n=14）' },
        beforePct: 91.6,
        afterPct: 92.5,
        beforeLabel: '0.916',
        afterLabel: '0.925',
        deltaLabel: '+0.009',
      },
      {
        label: { en: 'Canonical XLSX S3-F1 (n=14)', zh: '标准 XLSX 正文 S3-F1（n=14）' },
        beforePct: 90.6,
        afterPct: 92.4,
        beforeLabel: '0.906',
        afterLabel: '0.924',
        deltaLabel: '+0.018',
      },
      {
        label: { en: 'SpreadsheetBench V2 Head-F1 (n=60)', zh: 'SpreadsheetBench V2 标题 Head-F1（n=60）' },
        beforePct: 96.2,
        afterPct: 98.0,
        beforeLabel: '0.962',
        afterLabel: '0.980',
        deltaLabel: '+0.018',
      },
      {
        label: { en: 'SpreadsheetBench V2 S3-F1 (n=60)', zh: 'SpreadsheetBench V2 正文 S3-F1（n=60）' },
        beforePct: 63.0,
        afterPct: 64.2,
        beforeLabel: '0.630',
        afterLabel: '0.642',
        deltaLabel: '+0.012',
      },
      {
        label: { en: 'Pandoc DOCX Torture S3-F1 (n=82)', zh: 'Pandoc DOCX 压力套件 S3-F1（n=82）' },
        beforePct: 90.4,
        afterPct: 91.2,
        beforeLabel: '0.904',
        afterLabel: '0.912',
        deltaLabel: { en: '+0.008 · #1', zh: '+0.008 · 第一' },
      },
    ],
    footnote: {
      en: 'Canonical XLSX Tbl-Cell also rose 0.932 → 0.951 (+0.019). Zero errors and zero panics across all 263 documents and 9 formats.',
      zh: '标准 XLSX 单元格 Tbl-Cell 亦由 0.932 升至 0.951（+0.019）。全部 263 份文档、9 种格式实现零报错、零崩溃。',
    },
  },

  // =========================================================================
  // 4. OCR & Images Benchmarks (docs/ocr-benchmarks.md & docs/zh/ocr-benchmarks.md)
  // =========================================================================
  'ocr-cer-comparison': {
    id: 'ocr-cer-comparison',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Suite 1 · 48-Page Synthetic Scanned PDFs', zh: 'Suite 1 · 48 页合成扫描 PDF' },
    title: {
      en: 'Character Error Rate (CER ↓): 11.3×–16.3× Error Drop vs. Baseline & Peers',
      zh: '字符错误率（CER ↓）：较基线降低 11.3×–16.3× 并大幅领先同行',
    },
    subtitle: {
      en: '8 PDFs / 48 pages (prose, numbers, CJK, 2-column × 300-DPI & 150-DPI); log scale shows 178× error span',
      zh: '8 份 PDF 共 48 页（散文、数字表、CJK、双栏 × 300/150 DPI）；对数刻度清晰呈现 178× 误差跨度',
    },
    panels: [
      {
        id: 'suite1-cer',
        direction: { en: 'Log scale · ↓ Lower CER is better', zh: '对数刻度 · ↓ CER 越低越好' },
        scale: 'log',
        domain: [0.001, 0.6],
        ticks: [
          { value: 0.001, label: '0.001' },
          { value: 0.01, label: '0.01' },
          { value: 0.1, label: '0.10' },
          { value: 0.5, label: '0.50' },
        ],
        items: [
          {
            label: 'markitai-qppocr-metal (7841d948)',
            value: 0.0022,
            valueLabel: '0.0022',
            secondary: { en: 'NID 0.9984 · -91.2% (11.3×)', zh: 'NID 0.9984 · 降 91.2% (11.3×)' },
            badge: 'Metal GPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'markitai-qppocr-cpu (7841d948)',
            value: 0.0022,
            valueLabel: '0.0022',
            secondary: 'NID 0.9984 · 0.190 s/p',
            badge: 'NEON CPU',
            badgeTone: 'neutral',
            role: 'primary',
          },
          {
            label: 'markitai-vision (7841d948)',
            value: 0.0041,
            valueLabel: '0.0041',
            secondary: { en: 'NID 0.9972 · -93.9% (16.3×‡)', zh: 'NID 0.9972 · 降 93.9% (16.3×‡)' },
            badge: 'Vision ANE',
            badgeTone: 'accent',
            role: 'accent',
          },
          {
            label: 'markitai-qppocr (84fdad67)',
            value: 0.0245,
            valueLabel: '0.0245',
            secondary: 'NID 0.9872',
            badge: { en: 'Baseline', zh: '基线' },
            badgeTone: 'muted',
            role: 'baseline',
          },
          {
            label: 'markitai-vision (84fdad67)‡',
            value: 0.0675,
            valueLabel: '0.0675‡',
            secondary: { en: 'Cross-session baseline', zh: '跨会话历史基线' },
            badge: { en: 'Baseline‡', zh: '基线‡' },
            badgeTone: 'muted',
            role: 'baseline',
          },
          {
            label: 'rapidocr-ppocrv6',
            value: 0.2896,
            valueLabel: '0.2896',
            secondary: { en: 'NID 0.8280 · same weights', zh: 'NID 0.8280 · 相同权重' },
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'ocrmac-vision',
            value: 0.3739,
            valueLabel: '0.3739',
            secondary: { en: 'NID 0.7737 · raw boxes', zh: 'NID 0.7737 · 原始框序' },
            badge: 'Vision ANE',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'easyocr-mps',
            value: 0.3914,
            valueLabel: '0.3914',
            secondary: 'NID 0.7412',
            badge: 'MPS GPU',
            badgeTone: 'gpu',
            role: 'gpu',
          },
        ],
      },
    ],
    footnote: {
      en: '2 interleaved rounds on Darwin arm64. Ratios (11.3× / 16.3×) computed from full-precision raw JSON. ‡markitai-vision 84fdad67 is a cross-session historical reference from baseline-84fdad67; qppocr-metal was paired in-session.',
      zh: 'Darwin arm64 两轮交替实测。倍率（11.3× / 16.3×）按原始全精度 JSON 计算。‡markitai-vision 84fdad67 为先前独立 baseline-84fdad67 会话的历史基线；qppocr-metal 为同场配对实测。',
    },
  },

  'ocr-sroie-footprint': {
    id: 'ocr-sroie-footprint',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Suites 5 & 6 · Real Receipts & Footprint', zh: 'Suite 5 & 6 · 真实票据速度与磁盘体积' },
    title: {
      en: 'SROIE 150-Receipt Speed & Accuracy vs. On-Disk Install Footprint',
      zh: 'SROIE 150 张票据速度/实体召回 与 完整磁盘占用',
    },
    subtitle: {
      en: '7.3× faster than rapidocr on Metal GPU (2.4× on matched CPU) at 4.5×–17.3× smaller on-disk footprint',
      zh: '同权重下 Metal GPU 快 7.3×（同 CPU 快 2.4×），完整磁盘体积缩小 4.5×–17.3×',
    },
    panels: [
      {
        id: 'sroie-speed',
        heading: { en: 'A. SROIE 150 Receipts — Mean Time per Image & 4-Field Entity Recall', zh: 'A. SROIE 150 张票据 — 单张平均耗时与 4 字段实体召回' },
        direction: { en: 'Linear · ↓ Lower s/img is faster', zh: '线性刻度 · ↓ 单张耗时越低越快' },
        scale: 'linear',
        domain: [0, 0.8],
        ticks: [
          { value: 0, label: '0' },
          { value: 0.2, label: '0.2' },
          { value: 0.4, label: '0.4' },
          { value: 0.6, label: '0.6' },
          { value: 0.8, label: '0.8 s/img' },
        ],
        items: [
          {
            label: 'markitai-qppocr-metal',
            value: 0.097,
            valueLabel: '0.097 s/img',
            secondary: { en: 'Ent4 98.8% · CER 0.1092 · 0 err', zh: '4 字段 98.8% · CER 0.1092 · 0 错' },
            badge: 'Metal GPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'markitai-qppocr-cpu',
            value: 0.293,
            valueLabel: '0.293 s/img',
            secondary: { en: 'Ent4 98.8% · 2.4× vs rapidocr CPU', zh: '4 字段 98.8% · 比 rapidocr CPU 快 2.4×' },
            badge: 'NEON CPU',
            badgeTone: 'neutral',
            role: 'primary',
          },
          {
            label: 'markitai-vision',
            value: 0.344,
            valueLabel: '0.344 s/img',
            secondary: { en: 'Ent4 96.2% · CER 0.1213', zh: '4 字段 96.2% · CER 0.1213' },
            badge: 'Vision ANE',
            badgeTone: 'accent',
            role: 'accent',
          },
          {
            label: 'easyocr-mps',
            value: 0.51,
            valueLabel: '0.510 s/img',
            secondary: { en: 'Ent4 84.5% · CER 0.2065', zh: '4 字段 84.5% · CER 0.2065' },
            badge: 'MPS GPU',
            badgeTone: 'gpu',
            role: 'gpu',
          },
          {
            label: 'ocrmac-vision',
            value: 0.61,
            valueLabel: '0.610 s/img',
            secondary: { en: 'Ent4 96.8% · CER 0.1867', zh: '4 字段 96.8% · CER 0.1867' },
            badge: 'Vision ANE',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'rapidocr-ppocrv6',
            value: 0.709,
            valueLabel: '0.709 s/img',
            secondary: { en: 'Ent4 98.2% · CER 0.1125', zh: '4 字段 98.2% · CER 0.1125' },
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
        ],
      },
      {
        id: 'ocr-footprint',
        heading: { en: 'B. On-Disk Runtime & Model Footprint (Exact Decimal MB incl. Python 3.12)', zh: 'B. 运行时与模型磁盘占用（精确十进制 MB，含 Python 3.12）' },
        direction: { en: 'Log scale · ↓ Smaller MB is lighter', zh: '对数刻度 · ↓ 体积越小越轻' },
        scale: 'log',
        domain: [10, 2000],
        ticks: [
          { value: 10, label: '10 MB' },
          { value: 30, label: '30' },
          { value: 100, label: '100' },
          { value: 300, label: '300' },
          { value: 1000, label: '1,000 MB' },
        ],
        items: [
          {
            label: 'markitai-vision',
            value: 31.13,
            valueLabel: '31.13 MB',
            secondary: { en: '0 MB models (macOS built-in)', zh: '0 MB 模型（macOS 系统内置）' },
            badge: 'Vision ANE',
            badgeTone: 'accent',
            role: 'accent',
          },
          {
            label: { en: 'markitai-qppocr (EN/ZH/JA core)', zh: 'markitai-qppocr（中英日核心）' },
            value: 62.88,
            valueLabel: '62.88 MB',
            secondary: '31.13 + 31.75 MB',
            badge: 'Metal / CPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: { en: 'markitai-qppocr (default +KO)', zh: 'markitai-qppocr（默认含韩语）' },
            value: 76.37,
            valueLabel: '76.37 MB',
            secondary: '31.13 + 45.24 MB',
            badge: 'Metal / CPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'ocrmac-vision',
            value: 112.63,
            valueLabel: '112.63 MB',
            secondary: { en: '44.07 MB excl. Python', zh: '不含 Python 44.07 MB' },
            badge: 'Vision ANE',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'rapidocr-ppocrv6',
            value: 340.15,
            valueLabel: '340.15 MB',
            secondary: { en: '4.5× · 271.59 MB excl. Python', zh: '4.5× · 不含 Python 271.59 MB' },
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'easyocr-mps',
            value: 1321.27,
            valueLabel: '1,321.27 MB',
            secondary: { en: '17.3× · 1,252.72 MB excl. Python', zh: '17.3× · 不含 Python 1,252.72 MB' },
            badge: 'MPS GPU',
            badgeTone: 'gpu',
            role: 'gpu',
          },
        ],
      },
    ],
    footnote: {
      en: 'SROIE (n=150 ICDAR 2019 receipts, 0 errors across all 6 current engines; fresh Markitai batch vs persistent Python workers). Footprints use exact decimal MB (10^6 bytes) without symlink double-counting.',
      zh: 'SROIE（n=150 张 ICDAR 2019 票据，全部 6 个现行引擎均零报错；Markitai 为单次全新批处理，Python 同行为常驻工作进程）。磁盘体积按精确十进制 MB（10^6 字节）统计且排除软链接重复计数。',
    },
  },

  // =========================================================================
  // 5. Other Formats Benchmarks (docs/format-benchmarks.md & docs/zh/format-benchmarks.md)
  // =========================================================================
  'format-epub-numbers': {
    id: 'format-epub-numbers',
    kind: 'horizontal-bars',
    eyebrow: { en: 'EPUB & Apple .numbers Highlights', zh: 'EPUB 与 Apple .numbers 核心表现' },
    title: {
      en: 'EPUB Quality & Runtime (n=43) and Apple .numbers Speed (n=107)',
      zh: 'EPUB 质量与耗时（n=43）及 Apple .numbers 速度对比（n=107）',
    },
    subtitle: {
      en: 'Native Rust beats pypandoc by 36× on EPUB (42/42 valid OK) and numbers-parser by 16× on .numbers',
      zh: '纯 Rust 原生内核在 EPUB 上快 pypandoc 36×（42/42 全通过），在 .numbers 上快 numbers-parser 16×',
    },
    panels: [
      {
        id: 'epub-nid',
        heading: { en: 'A. EPUB Spine Reading-Order NID (n=43: 42 valid + 1 negative)', zh: 'A. EPUB 书脊阅读顺序 NID（n=43：42 有效 + 1 负例）' },
        direction: { en: 'Linear · ↑ Higher NID is better', zh: '线性刻度 · ↑ NID 越高越好' },
        scale: 'linear',
        domain: [0, 1],
        ticks: [
          { value: 0, label: '0.0' },
          { value: 0.25, label: '0.25' },
          { value: 0.5, label: '0.50' },
          { value: 0.75, label: '0.75' },
          { value: 1, label: '1.00' },
        ],
        items: [
          {
            label: 'markitai (025421bf)',
            value: 0.9694,
            valueLabel: '0.9694',
            secondary: { en: 'S3-F1 0.9300 · 112.3 ms total · 42/42 OK', zh: 'S3-F1 0.9300 · 总耗时 112.3 ms · 42/42 通过' },
            badge: 'Rust · #1',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'pypandoc',
            value: 0.9276,
            valueLabel: '0.9276',
            secondary: { en: 'S3-F1 0.9117 · 4,041.9 ms (36×) · 41/42', zh: 'S3-F1 0.9117 · 4,041.9 ms (36×) · 41/42' },
            badge: 'Haskell',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'anydoc-stock 0.2.4',
            value: 0.9002,
            valueLabel: '0.9002',
            secondary: { en: 'S3-F1 0.8522 · 158.8 ms · 41/42', zh: 'S3-F1 0.8522 · 158.8 ms · 41/42' },
            badge: 'Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'markitdown',
            value: 0.7468,
            valueLabel: '0.7468',
            secondary: { en: 'S3-F1 0.7086 · 1,110.2 ms (9.9×) · 41/42', zh: 'S3-F1 0.7086 · 1,110.2 ms (9.9×) · 41/42' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
        ],
      },
      {
        id: 'numbers-total-ms',
        heading: { en: 'B. Apple .numbers Total Suite Runtime (107 MIT Fixtures; .numbers Only)', zh: 'B. Apple .numbers 全套总耗时（107 份 MIT 样本；仅限 .numbers）' },
        direction: { en: 'Log scale · ↓ Lower total ms is faster', zh: '对数刻度 · ↓ 总耗时越低越快' },
        scale: 'log',
        domain: [50, 5000],
        ticks: [
          { value: 50, label: '50 ms' },
          { value: 150, label: '150' },
          { value: 500, label: '500' },
          { value: 1500, label: '1,500' },
          { value: 4000, label: '4,000 ms' },
        ],
        items: [
          {
            label: 'markitai (025421bf)',
            value: 160.1,
            valueLabel: '160.1 ms',
            secondary: { en: '92/93 valid · 52/52 merges · 0.9963 equiv · 172.5 MiB', zh: '92/93 有效 · 52/52 合并 · 0.9963 等价 · 172.5 MiB' },
            badge: { en: 'Rust · 16× faster', zh: 'Rust · 快 16×' },
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'numbers-parser 4.23.2',
            value: 2603.1,
            valueLabel: '2,603.1 ms',
            secondary: { en: '93/93 valid · 52/52 merges · 1.0000 GT · 515.4 MiB', zh: '93/93 有效 · 52/52 合并 · 1.0000 参考 · 515.4 MiB' },
            badge: { en: 'Python · GT ref', zh: 'Python · 参考' },
            badgeTone: 'muted',
            role: 'peer',
          },
        ],
      },
    ],
    footnote: {
      en: 'Single-session interleaved run (rounds=3, Darwin arm64). Markitai supports Apple .numbers spreadsheets only (.pages and .key are not supported); .numbers ground truth is generated by numbers-parser.',
      zh: 'Darwin arm64 单次交替会话（rounds=3）。Markitai 仅支持 Apple .numbers 电子表格（不支持 .pages 与 .key）；.numbers 参考答案由 numbers-parser 自身导出。',
    },
  },

  'format-before-after': {
    id: 'format-before-after',
    kind: 'grouped-delta',
    eyebrow: { en: 'Before → After Upgrade', zh: '升级前后对比' },
    title: {
      en: 'Format Reliability & Quality Gains (84fdad67 → 025421bf)',
      zh: '多格式解析通过率与质量提升（84fdad67 → 025421bf）',
    },
    subtitle: {
      en: 'Paired interleaved comparison across all 317 fixtures (EPUB, .numbers, .msg, .ipynb, .tex)',
      zh: '全部 317 份样本同场交替对比（EPUB、.numbers、.msg、.ipynb、.tex）',
    },
    beforeLegend: { en: 'Baseline (84fdad67)', zh: '基线（84fdad67）' },
    afterLegend: { en: 'Current (025421bf)', zh: '新版（025421bf）' },
    axisTicks: [
      { pct: 0, label: '0%' },
      { pct: 25, label: '25%' },
      { pct: 50, label: '50%' },
      { pct: 75, label: '75%' },
      { pct: 100, label: '100%' },
    ],
    items: [
      {
        label: { en: 'EPUB Valid OK (n=42)', zh: 'EPUB 有效通过（n=42）' },
        beforePct: 95.24,
        afterPct: 100,
        beforeLabel: '40/42',
        afterLabel: '42/42',
        deltaLabel: { en: '+2 · 0 err', zh: '+2 · 零错' },
      },
      {
        label: { en: '.numbers Valid OK (n=93)', zh: '.numbers 有效通过（n=93）' },
        beforePct: 94.62,
        afterPct: 98.92,
        beforeLabel: '88/93',
        afterLabel: '92/93',
        deltaLabel: '+4.3pp',
      },
      {
        label: { en: '.numbers Merge Spans (n=52)', zh: '.numbers 合并跨度（n=52）' },
        beforePct: 84.62,
        afterPct: 100,
        beforeLabel: '44/52',
        afterLabel: '52/52',
        deltaLabel: '+15.4pp',
      },
      {
        label: { en: '.numbers Directory Packages (n=4)', zh: '.numbers 目录包（n=4）' },
        beforePct: 25,
        afterPct: 100,
        beforeLabel: '1/4',
        afterLabel: '4/4',
        deltaLabel: '+75.0pp',
      },
      {
        label: { en: 'Outlook .msg Body Recall (n=9)', zh: 'Outlook .msg 正文召回（n=9）' },
        beforePct: 81.48,
        afterPct: 100,
        beforeLabel: '0.8148',
        afterLabel: '1.0000',
        deltaLabel: '+0.1852',
      },
      {
        label: { en: 'IPYNB Term Recall (n=7)', zh: 'IPYNB 词元召回（n=7）' },
        beforePct: 95,
        afterPct: 100,
        beforeLabel: '0.9500',
        afterLabel: '1.0000',
        deltaLabel: '+0.0500',
      },
      {
        label: { en: 'TeX S3-F1 vs. Pandoc (n=11)', zh: 'TeX 对 Pandoc S3-F1（n=11）' },
        beforePct: 63.55,
        afterPct: 72.15,
        beforeLabel: '0.6355',
        afterLabel: '0.7215',
        deltaLabel: '+0.0860',
      },
    ],
    footnote: {
      en: 'Bars map pass ratios and 0–1 scores onto a common 0–100% scale; exact counts and 4-decimal metrics appear on every row. Synthetic .eml security cleanliness also rose 11/12 → 12/12 and Org 1/2 → 2/2.',
      zh: '柱长统一将通过率与 0–1 指标映射到 0–100% 刻度；每行直接标明精确篇数与四位小数得分。合成 .eml 安全清洗亦由 11/12 升至 12/12，Org 由 1/2 升至 2/2。',
    },
  },
} as const satisfies Record<string, BenchmarkChartSpec>

export type BenchmarkChartId = keyof typeof BENCHMARK_CHARTS
