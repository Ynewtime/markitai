/**
 * Single source of truth for all 12 bilingual benchmark charts across the
 * 5 Markitai benchmark guides (`docs/{html,pdf,office,ocr,format}-benchmarks.md`
 * and `docs/zh/*`).
 *
 * Every numeric value, denominator, device tag, and cross-session / exposure
 * footnote mirrors the verified v2.13.0 (`558ca3cf`) results published on the
 * corresponding page.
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
  /** Optional short secondary annotation line under the label (e.g. "0.870 · 2.54 ms"). */
  sublabel?: string
  /** Full detail text for hover/focus readout. */
  detail: BiText
  x: number
  y: number
  role: SeriesRole
  /** Pixel offset from point center in SVG viewBox coordinates (540x346). */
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
    eyebrow: { en: 'Quality vs. Speed (Two Corpora)', zh: '质量与速度对比（双语料）' },
    title: {
      en: 'WCXB Body S3-F1 vs. WebMainBench Warm Latency',
      zh: 'WCXB 正文 S3-F1 对比 WebMainBench 热态耗时',
    },
    subtitle: {
      en: 'Selected configurations (9 of 10): WCXB quality (n=505) plotted against separate WebMainBench median latency (ms/page, log scale, n=545)',
      zh: '精选配置（10 项中的 9 项）：纵轴为 WCXB 正文质量（n=505），横轴为另一独立语料 WebMainBench 热态中位耗时（ms/页，对数刻度，n=545）',
    },
    xLabel: {
      en: '← Faster · WebMainBench-545 Warm Median Latency (ms/page, log scale)',
      zh: '← 更快 · WebMainBench-545 热态中位耗时（ms/页，对数刻度）',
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
        label: 'Markitai (v2.13.0)',
        sublabel: '0.839 · 1.00 ms',
        detail: {
          en: 'Markitai v2.13.0 (558ca3cf, Rust, dev-exposed on WCXB): 0.839 WCXB S3-F1, 1.00 ms WMB p50, 90.2 MiB/s (0/1,672 diffs vs paired v2.12.0)',
          zh: 'Markitai v2.13.0（558ca3cf，Rust，WCXB 开发期间查看过测试样本）：WCXB S3-F1 0.839，WMB 热态 p50 1.00 ms，90.2 MiB/s（对比同场 v2.12.0 零差异）',
        },
        x: 1.005,
        y: 0.8387,
        role: 'primary',
        dx: 14,
        dy: -4,
        anchor: 'start',
      },
      {
        id: 'markitai-v211',
        label: 'Markitai (v2.11.0)‡',
        detail: {
          en: 'Markitai v2.11.0 historical baseline (afa7a161‡, Rust, cross-session): 0.823 WCXB S3-F1, 0.99 ms WMB p50, 91.7 MiB/s',
          zh: 'Markitai v2.11.0 历史基线（afa7a161‡，Rust，跨会话参考）：WCXB S3-F1 0.823，WMB 热态 p50 0.99 ms，91.7 MiB/s',
        },
        x: 0.991,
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
          en: 'dom-smoothie (Rust): 0.818 WCXB S3-F1, 1.16 ms WMB p50, 74.3 MiB RSS',
          zh: 'dom-smoothie（Rust）：WCXB S3-F1 0.818，WMB 热态 p50 1.16 ms，峰值 RSS 74.3 MiB',
        },
        x: 1.155,
        y: 0.8175,
        role: 'peer',
        dx: 12,
        dy: 14,
        anchor: 'start',
      },
      {
        id: 'webxtract',
        label: 'webxtract',
        detail: {
          en: 'webxtract (Node ESM): 0.812 WCXB S3-F1, 2.22 ms WMB p50, 40.9 MiB/s',
          zh: 'webxtract（Node ESM）：WCXB S3-F1 0.812，WMB 热态 p50 2.22 ms，40.9 MiB/s',
        },
        x: 2.219,
        y: 0.8122,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'rs-trafilatura',
        label: 'rs-trafilatura*',
        detail: {
          en: 'rs-trafilatura (Rust, shares WCXB author/draft): 0.838 WCXB S3-F1, 6.18 ms WMB p50',
          zh: 'rs-trafilatura（Rust，与 WCXB 同作者/草稿来源）：WCXB S3-F1 0.838，WMB 热态 p50 6.18 ms',
        },
        x: 6.181,
        y: 0.8375,
        role: 'peer',
        dx: 0,
        dy: -12,
        anchor: 'middle',
      },
      {
        id: 'readability-linkedom',
        label: 'readability-linkedom',
        detail: {
          en: 'readability-stock-linkedom (Node): 0.810 WCXB S3-F1, 6.06 ms WMB p50',
          zh: 'readability-stock-linkedom（Node）：WCXB S3-F1 0.810，WMB 热态 p50 6.06 ms',
        },
        x: 6.064,
        y: 0.8097,
        role: 'peer',
        dx: 0,
        dy: 17,
        anchor: 'middle',
      },
      {
        id: 'trafilatura-py',
        label: 'trafilatura-py',
        detail: {
          en: 'trafilatura-py (Python): 0.835 WCXB S3-F1, 10.45 ms WMB p50, 7.7 MiB/s',
          zh: 'trafilatura-py（Python）：WCXB S3-F1 0.835，WMB 热态 p50 10.45 ms，7.7 MiB/s',
        },
        x: 10.445,
        y: 0.8345,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'readability-jsdom',
        label: 'readability-jsdom',
        detail: {
          en: 'readability-stock-jsdom (Node): 0.810 WCXB S3-F1, 23.05 ms WMB p50',
          zh: 'readability-stock-jsdom（Node）：WCXB S3-F1 0.810，WMB 热态 p50 23.05 ms',
        },
        x: 23.053,
        y: 0.8097,
        role: 'peer',
        dx: 0,
        dy: 17,
        anchor: 'middle',
      },
      {
        id: 'defuddle',
        label: 'defuddle',
        detail: {
          en: 'defuddle (Node, timed 544/545 on WMB): 0.832 WCXB S3-F1, 30.48 ms WMB p50',
          zh: 'defuddle（Node，WMB 计时 544/545 页）：WCXB S3-F1 0.832，WMB 热态 p50 30.48 ms',
        },
        x: 30.482,
        y: 0.8315,
        role: 'peer',
        dx: 0,
        dy: 18,
        anchor: 'middle',
      },
    ],
    legend: [
      { role: 'primary', label: { en: 'Markitai v2.13.0 (558ca3cf)', zh: 'Markitai v2.13.0（558ca3cf）' } },
      { role: 'baseline', label: { en: 'Baseline v2.11.0 (afa7a161)‡', zh: '历史基线 v2.11.0（afa7a161）‡' } },
      { role: 'peer', label: { en: 'Peer extractors', zh: '同类工具' } },
    ],
    footnote: {
      en: 'Axes come from two separate corpora in one warm Darwin arm64 session (omits readability-tuned-linkedom at 0.810 / 6.25 ms; defuddle timed 544/545 on WMB). In-session paired v2.12.0 (4e8ea104) matches v2.13.0 at 0.839 / 1.00 ms with 0/1,672 diffs; ‡v2.11.0 (afa7a161) is a cross-session reference. Markitai v2.13.0 is dev-exposed on wcxb_test; *rs-trafilatura shares WCXB author and 504/511 draft markers.',
      zh: '两轴来自同次 Darwin arm64 热态会话中的两份独立语料（省略重叠项 readability-tuned-linkedom 0.810 / 6.25 ms；defuddle 在 WMB 计时 544/545 页）。同场配对 v2.12.0（4e8ea104）与 v2.13.0 同为 0.839 / 1.00 ms 且 0/1,672 差异；‡v2.11.0（afa7a161）为跨会话参考。Markitai v2.13.0 在 wcxb_test 属开发期间查看过测试样本；*rs-trafilatura 与 WCXB 同作者且 504/511 份参考带草稿标记。',
    },
  },

  'html-meta-delta': {
    id: 'html-meta-delta',
    kind: 'grouped-delta',
    eyebrow: { en: 'Baseline → v2.13.0', zh: '基线 → v2.13.0' },
    title: {
      en: 'Metadata, Body & Technical Content (v2.11.0‡ → v2.13.0)',
      zh: '元数据、正文与技术内容保真度（v2.11.0‡ → v2.13.0）',
    },
    subtitle: {
      en: 'WCXB test and independent WebMainBench-545 (0/1,672 diffs vs in-session paired v2.12.0)',
      zh: 'WCXB 测试集与独立 WebMainBench-545（对比同场配对 v2.12.0 为 0/1,672 差异）',
    },
    beforeLegend: { en: 'v2.11.0 (afa7a161)‡', zh: 'v2.11.0 历史基线（afa7a161）‡' },
    afterLegend: { en: 'v2.13.0 (558ca3cf)', zh: 'v2.13.0（558ca3cf）' },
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
        deltaLabel: '0.000',
        deltaTone: 'neutral',
      },
      {
        label: { en: 'WMB-545 Formula (n=131)', zh: 'WMB-545 公式相似度（n=131）' },
        beforePct: 81.9,
        afterPct: 82.0,
        beforeLabel: '0.819',
        afterLabel: '0.820',
        deltaLabel: '+0.001',
      },
    ],
    footnote: {
      en: 'Bars map % match rates and 0 to 1 similarities onto 0 to 100%. Uncredited-author false positives rose 0.0% → 0.8% (2/256 consensus-filtered; 2.1%, 6/291 HTML-meta-only). Defuddle code/formula rose 0.905 → 0.954 / 0.843 → 0.899.',
      zh: '柱长统一将百分比命中率与 0 到 1 相似度映射到 0 到 100% 刻度。无署名作者误报率由 0.0% 升至 0.8%（共识过滤 2/256；仅按 HTML 元数据过滤为 2.1%，6/291）。Defuddle 套件代码/公式由 0.905/0.843 升至 0.954/0.899。',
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
        sublabel: '0.870 · 2.57 ms',
        detail: {
          en: 'markitai-native v2.13.0 (558ca3cf, Tier A CPU NEON): 0.870 Overall (0.8703), 0.820 TEDS, 0.783 MHS, 0.874 DP Tab-F1, 2.57 ms/pg p50',
          zh: 'markitai-native v2.13.0（558ca3cf，Tier A CPU NEON）：综合 0.870（0.8703），TEDS 0.820，MHS 0.783，DP Tab-F1 0.874，p50 2.57 ms/页',
        },
        x: 2.57,
        y: 0.8703,
        role: 'primary',
        dx: 15,
        dy: -17,
        anchor: 'start',
      },
      {
        id: 'markitai-ocr-paddle',
        label: 'markitai-ocr-paddle',
        sublabel: '0.874 · 16.5 ms',
        detail: {
          en: 'markitai-ocr-paddle v2.13.0 (558ca3cf, Tier B Metal GPU): 0.874 Overall, 0.916 NID, 0.840 TEDS, 16.49 ms/pg p50',
          zh: 'markitai-ocr-paddle v2.13.0（558ca3cf，Tier B Metal GPU）：综合 0.874，NID 0.916，TEDS 0.840，p50 16.49 ms/页',
        },
        x: 16.49,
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
        sublabel: '0.887 · 66.5 ms',
        detail: {
          en: 'docling-mps (Tier B Apple Silicon MPS GPU, 1.32 GiB disk): 0.887 Overall, 0.884 TEDS, 66.50 ms/pg p50',
          zh: 'docling-mps（Tier B MPS GPU，1.32 GiB 体积）：综合 0.887，TEDS 0.884，p50 66.50 ms/页',
        },
        x: 66.5,
        y: 0.8874,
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
          en: 'pymupdf4llm (Tier A CPU, AGPL-3.0): 0.863 Overall, 0.773 TEDS, 55.36 ms/pg p50 (21.5× slower warm p50)',
          zh: 'pymupdf4llm（Tier A CPU，AGPL-3.0）：综合 0.863，TEDS 0.773，p50 55.36 ms/页（热态 p50 慢 21.5×）',
        },
        x: 55.36,
        y: 0.8632,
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
          en: 'markitai-native baseline (84fdad67, Tier A CPU): 0.850 Overall, 0.744 TEDS, 2.46 ms/pg p50',
          zh: 'markitai-native 基线（84fdad67，Tier A CPU）：综合 0.850，TEDS 0.744，p50 2.46 ms/页',
        },
        x: 2.46,
        y: 0.8502,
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
          en: 'pdf-inspector-stock 1.25.2 (Tier A CPU, unpatched): 0.870 Overall (0.8698), 0.800 TEDS, 1.98 ms/pg p50',
          zh: 'pdf-inspector-stock 1.25.2（Tier A CPU，未打补丁）：综合 0.870（0.8698），TEDS 0.800，p50 1.98 ms/页',
        },
        x: 1.98,
        y: 0.8698,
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
          en: 'kreuzberg (Tier A CPU): 0.691 Overall, 0.018 TEDS, 6.46 ms/pg p50',
          zh: 'kreuzberg（Tier A CPU）：综合 0.691，TEDS 0.018，p50 6.46 ms/页',
        },
        x: 6.46,
        y: 0.6914,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'markitdown',
        label: 'markitdown',
        detail: {
          en: 'markitdown (Tier A CPU): 0.589 Overall, 0.273 TEDS, 35.69 ms/pg p50',
          zh: 'markitdown（Tier A CPU）：综合 0.589，TEDS 0.273，p50 35.69 ms/页',
        },
        x: 35.69,
        y: 0.5885,
        role: 'peer',
        dx: 10,
        dy: -4,
        anchor: 'start',
      },
      {
        id: 'pypdf',
        label: 'pypdf',
        detail: {
          en: 'pypdf (Tier A CPU): 0.578 Overall, 0.000 TEDS, 5.04 ms/pg p50',
          zh: 'pypdf（Tier A CPU）：综合 0.578，TEDS 0.000，p50 5.04 ms/页',
        },
        x: 5.04,
        y: 0.5777,
        role: 'peer',
        dx: 10,
        dy: 4,
        anchor: 'start',
      },
      {
        id: 'liteparse',
        label: 'liteparse',
        detail: {
          en: 'liteparse (Tier A CPU): 0.572 Overall, 0.000 TEDS, 2.74 ms/pg p50',
          zh: 'liteparse（Tier A CPU）：综合 0.572，TEDS 0.000，p50 2.74 ms/页',
        },
        x: 2.74,
        y: 0.5719,
        role: 'peer',
        dx: -4,
        dy: -12,
        anchor: 'middle',
      },
      {
        id: 'pdfplumber',
        label: 'pdfplumber',
        detail: {
          en: 'pdfplumber (Tier A CPU): 0.562 Overall, 0.000 TEDS, 22.05 ms/pg p50',
          zh: 'pdfplumber（Tier A CPU）：综合 0.562，TEDS 0.000，p50 22.05 ms/页',
        },
        x: 22.05,
        y: 0.5621,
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
      en: 'Single-session interleaved run on Darwin arm64 (ODL-200, n=200). Dashed polyline connects unrounded non-dominated points (pdf-inspector-stock 0.8698 → markitai-native 0.8703 → markitai-ocr-paddle 0.8740 → docling-mps 0.8874).',
      zh: 'Darwin arm64 单次交替会话（ODL-200，n=200）。虚线按未舍入精度连接帕累托非支配点（pdf-inspector-stock 0.8698 → markitai-native 0.8703 → markitai-ocr-paddle 0.8740 → docling-mps 0.8874）。',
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
            label: 'markitai-native (v2.13.0)',
            value: 377.4,
            valueLabel: '377.4 p/s',
            secondary: '1.29 ms/pg · BoW 0.906',
            badge: 'CPU NEON',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'pdf-inspector-stock',
            value: 370.4,
            valueLabel: '370.4 p/s',
            secondary: '1.44 ms/pg · BoW 0.888',
            badge: 'CPU NEON',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'liteparse',
            value: 255.8,
            valueLabel: '255.8 p/s',
            secondary: '2.16 ms/pg · BoW 0.960',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: { en: 'pypdf (1 err)', zh: 'pypdf（1 错误）' },
            value: 113.3,
            valueLabel: '113.3 p/s',
            secondary: '5.75 ms/pg · BoW 0.707',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'kreuzberg',
            value: 104.6,
            valueLabel: '104.6 p/s',
            secondary: '5.96 ms/pg · NID 0.910',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'pymupdf4llm',
            value: 11.5,
            valueLabel: '11.5 p/s',
            secondary: '59.65 ms/pg · MHS 0.618',
            badge: 'CPU',
            badgeTone: 'neutral',
            role: 'peer',
          },
        ],
      },
    ],
    footnote: {
      en: 'markitai-native runs 32.9× faster than pymupdf4llm on READoc-100 and 13.7× faster than Tier B docling-mps on matched READoc-20 (138p: 0.0047 vs 0.0642 s/pg). kreuzberg (0.910) leads raw NID; only 1 ground-truth doc is eligible for TEDS (n=1).',
      zh: 'markitai-native 在 READoc-100 上比 pymupdf4llm 快 32.9×，在匹配 READoc-20（138 页）上比 Tier B docling-mps 快 13.7×（0.0047 对 0.0642 s/pg）。原始阅读顺序 NID 由 kreuzberg（0.910）领先；仅 1 份参考文档具备 TEDS 评分表格（n=1）。',
    },
  },

  'pdf-olmocr-cpu': {
    id: 'pdf-olmocr-cpu',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Stratum 3 · Full olmOCR-Bench & Matched Digital-200', zh: '分层 3 · 完整 olmOCR-Bench 与匹配 Digital-200' },
    title: {
      en: 'olmOCR-Bench accuracy and matched digital comparisons',
      zh: 'olmOCR-Bench 准确率与数字文档匹配对比',
    },
    subtitle: {
      en: 'Full CPU suite covers 1,403 PDFs (8,413 assertions); Matched 200 compares CPU peers and Tier B GPU docling-mps on the same 40×5 PDFs',
      zh: '完整纯 CPU 测试覆盖 1,403 份 PDF（8,413 条断言）；匹配 200 份在同一 40×5 子集上对比纯 CPU 工具与 Tier B GPU docling-mps',
    },
    views: [
      {
        id: 'overall',
        tabLabel: { en: 'Overall', zh: '总分' },
        panel: {
          id: 'olmocr-overall',
          direction: { en: 'Full 8-bucket CPU macro · ↑ Higher pass rate is better', zh: '完整 8 桶纯 CPU 宏均 · ↑ 通过率越高越好' },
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
              label: 'markitai-native (v2.13.0)',
              value: 38.29,
              valueLabel: '38.3%',
              secondary: { en: 'Digital 39.4% · 0.0066 s/pg', zh: '数字 39.4% · 0.0066 s/pg' },
              badge: 'Tier A · CPU NEON',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'pymupdf4llm',
              value: 36.63,
              valueLabel: '36.6%',
              secondary: { en: 'Digital 38.5% · 0.1220 s/pg', zh: '数字 38.5% · 0.1220 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai-native (84fdad67)',
              value: 36.23,
              valueLabel: '36.2%',
              secondary: { en: 'Digital 36.1% · 0.0066 s/pg', zh: '数字 36.1% · 0.0066 s/pg' },
              badge: { en: 'Baseline · CPU NEON', zh: '基线 · CPU NEON' },
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'pdf-inspector-stock',
              value: 32.39,
              valueLabel: '32.4%',
              secondary: { en: 'Digital 33.1% · 0.0043 s/pg', zh: '数字 33.1% · 0.0043 s/pg' },
              badge: 'Tier A · CPU NEON',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'kreuzberg',
              value: 32.32,
              valueLabel: '32.3%',
              secondary: { en: 'Digital 31.6% · 0.0171 s/pg', zh: '数字 31.6% · 0.0171 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pypdf',
              value: 30.31,
              valueLabel: '30.3%',
              secondary: { en: 'Digital 28.4% · 0.0140 s/pg', zh: '数字 28.4% · 0.0140 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 28.66,
              valueLabel: '28.7%',
              secondary: { en: 'Digital 25.8% · 0.0787 s/pg', zh: '数字 25.8% · 0.0787 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'liteparse',
              value: 28.23,
              valueLabel: '28.2%',
              secondary: { en: 'arxiv_math 64.4% · 0.0062 s/pg', zh: 'arxiv_math 64.4% · 0.0062 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pdfplumber',
              value: 20.01,
              valueLabel: '20.0%',
              secondary: { en: 'Digital 12.0% · 0.0501 s/pg', zh: '数字 12.0% · 0.0501 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
      {
        id: 'digital',
        tabLabel: { en: 'Digital', zh: '数字文档' },
        panel: {
          id: 'olmocr-digital',
          direction: { en: 'Full 5-split CPU macro · ↑ Higher pass rate is better', zh: '完整 5 切分纯 CPU 宏均 · ↑ 通过率越高越好' },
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
              label: 'markitai-native (v2.13.0)',
              value: 39.41,
              valueLabel: '39.4%',
              secondary: { en: 'Overall 38.3% · 0.0066 s/pg', zh: '总分 38.3% · 0.0066 s/pg' },
              badge: 'Tier A · CPU NEON',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'pymupdf4llm',
              value: 38.52,
              valueLabel: '38.5%',
              secondary: { en: 'Overall 36.6% · 0.1220 s/pg', zh: '总分 36.6% · 0.1220 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai-native (84fdad67)',
              value: 36.15,
              valueLabel: '36.1%',
              secondary: { en: 'Overall 36.2% · 0.0066 s/pg', zh: '总分 36.2% · 0.0066 s/pg' },
              badge: { en: 'Baseline · CPU NEON', zh: '基线 · CPU NEON' },
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'pdf-inspector-stock',
              value: 33.08,
              valueLabel: '33.1%',
              secondary: { en: 'Overall 32.4% · 0.0043 s/pg', zh: '总分 32.4% · 0.0043 s/pg' },
              badge: 'Tier A · CPU NEON',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'kreuzberg',
              value: 31.59,
              valueLabel: '31.6%',
              secondary: { en: 'Overall 32.3% · 0.0171 s/pg', zh: '总分 32.3% · 0.0171 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pypdf',
              value: 28.38,
              valueLabel: '28.4%',
              secondary: { en: 'Overall 30.3% · 0.0140 s/pg', zh: '总分 30.3% · 0.0140 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 25.83,
              valueLabel: '25.8%',
              secondary: { en: 'Overall 28.7% · 0.0787 s/pg', zh: '总分 28.7% · 0.0787 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'liteparse',
              value: 25.05,
              valueLabel: '25.1%',
              secondary: { en: 'arxiv_math 64.4% · 0.0062 s/pg', zh: 'arxiv_math 64.4% · 0.0062 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pdfplumber',
              value: 12.0,
              valueLabel: '12.0%',
              secondary: { en: 'Overall 20.0% · 0.0501 s/pg', zh: '总分 20.0% · 0.0501 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
      {
        id: 'digital-200',
        tabLabel: { en: 'Matched 200', zh: '匹配 200 份' },
        panel: {
          id: 'olmocr-digital-200',
          direction: { en: 'Same 40×5 PDFs (CPU vs. GPU) · ↑ Higher pass rate is better', zh: '同一 40×5 份 PDF（CPU 对比 GPU）· ↑ 通过率越高越好' },
          scale: 'linear',
          domain: [0, 65],
          ticks: [
            { value: 0, label: '0%' },
            { value: 20, label: '20%' },
            { value: 40, label: '40%' },
            { value: 60, label: '60%' },
          ],
          items: [
            {
              label: 'docling-mps',
              value: 59.38,
              valueLabel: '59.4%',
              secondary: { en: '0.3402 s/pg · 51.9× slower', zh: '0.3402 s/pg · 慢 51.9×' },
              badge: 'Tier B · MPS GPU',
              badgeTone: 'gpu',
              role: 'gpu',
            },
            {
              label: 'markitai-native (v2.13.0)',
              value: 41.27,
              valueLabel: '41.3%',
              secondary: '0.0066 s/pg',
              badge: 'Tier A · CPU NEON',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'pymupdf4llm',
              value: 37.32,
              valueLabel: '37.3%',
              secondary: '0.1606 s/pg',
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai-native (84fdad67)',
              value: 36.41,
              valueLabel: '36.4%',
              secondary: '0.0059 s/pg',
              badge: { en: 'Baseline · CPU NEON', zh: '基线 · CPU NEON' },
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'pdf-inspector-stock',
              value: 35.58,
              valueLabel: '35.6%',
              secondary: '0.0039 s/pg',
              badge: 'Tier A · CPU NEON',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'kreuzberg',
              value: 30.76,
              valueLabel: '30.8%',
              secondary: '0.0234 s/pg',
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pypdf',
              value: 28.3,
              valueLabel: '28.3%',
              secondary: '0.0150 s/pg',
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 26.45,
              valueLabel: '26.5%',
              secondary: '0.0791 s/pg',
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'liteparse',
              value: 21.99,
              valueLabel: '22.0%',
              secondary: { en: 'arxiv_math 60.4% · 0.0070 s/pg', zh: 'arxiv_math 60.4% · 0.0070 s/pg' },
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pdfplumber',
              value: 10.23,
              valueLabel: '10.2%',
              secondary: '0.0519 s/pg',
              badge: 'Tier A · CPU',
              badgeTone: 'neutral',
              role: 'peer',
            },
          ],
        },
      },
    ],
    footnote: {
      en: 'Full CPU suite (1,403 PDFs, 8,413 assertions): markitai-native runs 18.5× faster than pymupdf4llm (0.0066 vs 0.1220 s/pg) and leads pdf-inspector-stock by +5.9pp. Tier B GPU docling-mps ran only on matched Digital-200 (40×5 PDFs, 51.9× slower than markitai-native matched 0.0066 s/pg); subset RSS is omitted because CPU workers ran the full suite.',
      zh: '完整纯 CPU 套件（1,403 份 PDF，8,413 条断言）：markitai-native 平均速度比 pymupdf4llm 快 18.5×（0.0066 对 0.1220 s/pg），总分领先 pdf-inspector-stock +5.9pp。Tier B GPU docling-mps 仅在匹配 Digital-200（40×5 份 PDF）上运行，耗时慢 51.9×（对比 markitai-native 匹配 0.0066 s/pg）；纯 CPU 进程内存来自完整套件运行，故子集视图不展示 RSS。',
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
      en: 'Markitai leads independent peers (0.912 @ 0.26 ms p50, 0 errors); pandoc* shown as GT ceiling',
      zh: 'Markitai 在独立同行中排名首位（0.912 @ 0.26 ms p50，零报错）；pandoc* 仅作参考上限',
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
            label: 'markitai (v2.13.0)',
            value: 0.912,
            valueLabel: '0.912',
            secondary: { en: '0.26 ms p50 · 0 err', zh: '0.26 ms p50 · 0 错' },
            badge: 'Rust',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'markitdown',
            value: 0.909,
            valueLabel: '0.909',
            secondary: { en: '5.82 ms p50 · 0 err', zh: '5.82 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'mammoth',
            value: 0.909,
            valueLabel: '0.909',
            secondary: { en: '2.31 ms p50 · 0 err', zh: '2.31 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'markitai (84fdad67)‡',
            value: 0.904,
            valueLabel: '0.904',
            secondary: { en: '0.24 ms p50 · 0 err', zh: '0.24 ms p50 · 0 错' },
            badge: { en: 'Baseline‡', zh: '历史基线‡' },
            badgeTone: 'muted',
            role: 'baseline',
          },
          {
            label: 'anydoc-stock 0.2.4',
            value: 0.896,
            valueLabel: '0.896',
            secondary: { en: '0.21 ms p50 · 0 err', zh: '0.21 ms p50 · 0 错' },
            badge: 'Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'docling',
            value: 0.868,
            valueLabel: '0.868',
            secondary: { en: '3.25 ms p50 · 0 err', zh: '3.25 ms p50 · 0 错' },
            badge: 'Python',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: { en: 'kreuzberg (1 err)', zh: 'kreuzberg（1 错）' },
            value: 0.86,
            valueLabel: '0.860',
            secondary: { en: '1.08 ms p50 · 1 err', zh: '1.08 ms p50 · 1 错' },
            badge: 'Py+Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'pandoc*',
            value: 0.981,
            valueLabel: '0.981*',
            secondary: { en: '83.5 ms p50 · GT ref', zh: '83.5 ms p50 · 参考上限' },
            badge: { en: 'GT ceiling', zh: '参考上限' },
            badgeTone: 'muted',
            role: 'reference',
          },
        ],
      },
    ],
    footnote: {
      en: 'jgm/pandoc DOCX torture suite (n=82, 3 interleaved warm rounds on Darwin arm64). In-session paired v2.12.0 (4e8ea104) matched 0.912 @ 0.25 ms with 0/263 diffs; ‡84fdad67 is a cross-session baseline. *Reference Markdown derives from Pandoc golden .native ASTs, so pandoc* is shown as a ceiling reference only.',
      zh: 'jgm/pandoc DOCX 压力套件（n=82，Darwin arm64 三轮热态交替）。同场配对 v2.12.0（4e8ea104）同为 0.912 @ 0.25 ms 且 0/263 差异；‡84fdad67 为跨会话历史基线。*参考答案由 Pandoc 自有 .native 黄金 AST 渲染而来，pandoc* 仅作参考上限，不计入独立排名。',
    },
  },

  'office-cold-start': {
    id: 'office-cold-start',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Cold Single-File Driver Startup (Log Scale)', zh: '单文件基准驱动冷启动（对数刻度）' },
    title: {
      en: 'Process Spawn-to-Exit Latency: Native Rust Driver vs. Peers',
      zh: '进程拉起到退出墙钟耗时：原生 Rust 驱动对比同类工具',
    },
    subtitle: {
      en: '5 interleaved runs (p50 ms). Markitai uses dedicated library driver markitai-office-bench (6.0 to 9.1 ms across 5 formats)',
      zh: '5 轮交替实测（p50 ms）。Markitai 测自纯库基准驱动 markitai-office-bench（5 格式共 6.0 到 9.1 ms）',
    },
    views: [
      {
        id: 'docx',
        tabLabel: { en: 'DOCX (7 tools)', zh: 'DOCX（7 工具）' },
        panel: {
          id: 'cold-docx',
          direction: { en: 'Log scale · ↓ Lower ms is faster', zh: '对数刻度 · ↓ 耗时越低越快' },
          scale: 'log',
          domain: [1, 2000],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 8.74,
              valueLabel: '8.74 ms',
              secondary: '12 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (v2.13.0)*',
              value: 9.08,
              valueLabel: '9.08 ms',
              secondary: { en: '15 MiB · 6.0-9.1 ms (5 fmts)', zh: '15 MiB · 全 5 格式 6.0-9.1 ms' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 51.5,
              valueLabel: '51.5 ms',
              secondary: '45 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'mammoth',
              value: 137.8,
              valueLabel: '137.8 ms',
              secondary: { en: '50 MiB · DOCX only', zh: '50 MiB · 仅 DOCX' },
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'pandoc',
              value: 175.9,
              valueLabel: '175.9 ms',
              secondary: '121 MiB RSS',
              badge: 'Haskell CLI',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 411.1,
              valueLabel: '411.1 ms',
              secondary: '159 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1308.9,
              valueLabel: '1,308.9 ms',
              secondary: { en: '365 MiB · 144× vs markitai', zh: '365 MiB · 慢 144×' },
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
          domain: [1, 2000],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 5.51,
              valueLabel: '5.51 ms',
              secondary: '7 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (v2.13.0)*',
              value: 7.46,
              valueLabel: '7.46 ms',
              secondary: { en: '12 MiB · 180× vs docling', zh: '12 MiB · 比 docling 快 180×' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 51.3,
              valueLabel: '51.3 ms',
              secondary: '43 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 341.9,
              valueLabel: '341.9 ms',
              secondary: '143 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1339.6,
              valueLabel: '1,339.6 ms',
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
          domain: [1, 2000],
          ticks: [
            { value: 1, label: '1 ms' },
            { value: 10, label: '10' },
            { value: 100, label: '100' },
            { value: 1000, label: '1,000 ms' },
          ],
          items: [
            {
              label: 'anydoc-stock 0.2.4',
              value: 6.58,
              valueLabel: '6.58 ms',
              secondary: '8 MiB RSS',
              badge: { en: 'Rust driver', zh: 'Rust 驱动' },
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitai (v2.13.0)*',
              value: 7.16,
              valueLabel: '7.16 ms',
              secondary: { en: '12 MiB · 183× vs docling', zh: '12 MiB · 比 docling 快 183×' },
              badge: { en: 'Rust driver*', zh: 'Rust 驱动*' },
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'kreuzberg',
              value: 50.5,
              valueLabel: '50.5 ms',
              secondary: '42 MiB RSS',
              badge: 'Py+Rust',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'markitdown',
              value: 342.6,
              valueLabel: '342.6 ms',
              secondary: '141 MiB RSS',
              badge: 'Python',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'docling',
              value: 1306.7,
              valueLabel: '1,306.7 ms',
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
      en: '*Scope: Markitai cold timings invoke the library-only Rust benchmark driver (markitai-office-bench, default-features=false), not the full packaged markitai CLI binary. ODT/RTF cold driver medians are 6.22 / 5.98 ms.',
      zh: '*测量口径：Markitai 冷启动测自专用纯库 Rust 基准驱动（markitai-office-bench，default-features=false），并非完整打包的 markitai CLI 二进制。ODT/RTF 驱动冷启动中位数为 6.22 / 5.98 ms。',
    },
  },

  'office-meta-delta': {
    id: 'office-meta-delta',
    kind: 'grouped-delta',
    eyebrow: { en: 'Baseline → v2.13.0', zh: '基线 → v2.13.0' },
    title: {
      en: 'Metadata & Structural Gains (84fdad67‡ → v2.13.0)',
      zh: '元数据与结构保真提升（84fdad67‡ → v2.13.0）',
    },
    subtitle: {
      en: 'Canonical (76), SpreadsheetBench V2 (60), and Pandoc DOCX (82); 0/263 diffs vs in-session paired v2.12.0',
      zh: '标准套件（76）、SpreadsheetBench V2（60）与 Pandoc DOCX（82）；对比同场配对 v2.12.0 为 0/263 差异',
    },
    beforeLegend: { en: 'Baseline (84fdad67)‡', zh: '历史基线（84fdad67）‡' },
    afterLegend: { en: 'v2.13.0 (558ca3cf)', zh: 'v2.13.0（558ca3cf）' },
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
        deltaLabel: '+100.0pp',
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
        deltaLabel: '+0.008',
      },
    ],
    footnote: {
      en: 'Canonical XLSX Tbl-Cell also rose 0.932 → 0.951 (+0.019). Zero errors and zero panics across all 263 documents and 9 formats.',
      zh: '标准 XLSX 单元格 Tbl-Cell 亦由 0.932 升至 0.951（+0.019）。全部 263 份文档、9 种格式零报错、零崩溃。',
    },
  },

  // =========================================================================
  // 4. OCR & Images Benchmarks (docs/ocr-benchmarks.md & docs/zh/ocr-benchmarks.md)
  // =========================================================================
  'ocr-cer-comparison': {
    id: 'ocr-cer-comparison',
    kind: 'horizontal-bars',
    eyebrow: { en: 'Suites 1, 2 & 4 · Accuracy by Workload', zh: 'Suite 1 / 2 / 4 · 分任务准确率' },
    title: {
      en: 'Local OCR accuracy across three workloads',
      zh: '三类任务的本地 OCR 准确率',
    },
    subtitle: {
      en: 'Toggle Synthetic 48p PDFs (CER ↓), Zero-Config CJK 12 images (CER ↓), and Historical 98p scans (pass rate ↑)',
      zh: '可切换合成 48 页扫描 PDF（CER ↓）、免配置 CJK 12 图（CER ↓）与历史扫描 98 页（通过率 ↑）',
    },
    views: [
      {
        id: 'synthetic',
        tabLabel: { en: 'Synthetic', zh: '合成扫描' },
        panel: {
          id: 'suite1-cer',
          direction: { en: '48p scanned PDFs · Log scale · ↓ Lower CER is better', zh: '48 页合成扫描 PDF · 对数刻度 · ↓ CER 越低越好' },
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
              label: 'markitai-qppocr-metal (v2.13.0)',
              value: 0.002163,
              valueLabel: '0.0022',
              secondary: { en: 'NID 0.9984 · 11.3×‡ vs baseline', zh: 'NID 0.9984 · 较基线降 11.3×‡' },
              badge: 'Apple Silicon Metal GPU',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'markitai-qppocr-cpu (v2.13.0)',
              value: 0.002163,
              valueLabel: '0.0022',
              secondary: { en: 'NID 0.9984 · 0.185 s/p batch', zh: 'NID 0.9984 · 批处理 0.185 s/p' },
              badge: 'Apple Silicon NEON CPU',
              badgeTone: 'neutral',
              role: 'primary',
            },
            {
              label: 'markitai-vision (v2.13.0)',
              value: 0.004136,
              valueLabel: '0.0041',
              secondary: { en: 'NID 0.9972 · 16.3×‡ vs baseline', zh: 'NID 0.9972 · 较基线降 16.3×‡' },
              badge: 'macOS Vision ANE/GPU, helper',
              badgeTone: 'accent',
              role: 'accent',
            },
            {
              label: { en: 'markitai-qppocr-metal (84fdad67 baseline)‡', zh: 'markitai-qppocr-metal（84fdad67 基线）‡' },
              value: 0.024474,
              valueLabel: '0.0245‡',
              secondary: { en: 'NID 0.9872 · cross-session', zh: 'NID 0.9872 · 跨会话历史基线' },
              badge: 'Apple Silicon Metal GPU',
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: { en: 'markitai-vision (84fdad67 baseline)‡', zh: 'markitai-vision（84fdad67 基线）‡' },
              value: 0.067504,
              valueLabel: '0.0675‡',
              secondary: { en: 'NID 0.9649 · cross-session', zh: 'NID 0.9649 · 跨会话历史基线' },
              badge: 'macOS Vision ANE/GPU, helper',
              badgeTone: 'muted',
              role: 'baseline',
            },
            {
              label: 'rapidocr-ppocrv6',
              value: 0.289596,
              valueLabel: '0.2896',
              secondary: { en: 'NID 0.8280 · same weights', zh: 'NID 0.8280 · 相同权重' },
              badge: 'Apple Silicon CPU, ONNX',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'ocrmac-vision',
              value: 0.373947,
              valueLabel: '0.3739',
              secondary: { en: 'NID 0.7737 · raw boxes', zh: 'NID 0.7737 · 原始框序' },
              badge: 'macOS Vision ANE/GPU, raw',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'easyocr-mps',
              value: 0.391402,
              valueLabel: '0.3914',
              secondary: 'NID 0.7412',
              badge: 'Apple Silicon MPS GPU',
              badgeTone: 'gpu',
              role: 'gpu',
            },
          ],
        },
      },
      {
        id: 'cjk',
        tabLabel: { en: 'CJK', zh: '中日韩' },
        panel: {
          id: 'suite2-cjk-cer',
          direction: { en: '12 CJK/mixed images (zero-config) · Log scale · ↓ Lower CER is better', zh: '12 张中日韩与混排图（免配置）· 对数刻度 · ↓ CER 越低越好' },
          scale: 'log',
          domain: [0.005, 1.2],
          ticks: [
            { value: 0.01, label: '0.01' },
            { value: 0.05, label: '0.05' },
            { value: 0.2, label: '0.20' },
            { value: 1.0, label: '1.00' },
          ],
          items: [
            {
              label: 'markitai-qppocr-metal (v2.13.0)',
              value: 0.0107,
              valueLabel: '0.0107',
              secondary: { en: 'Explicit 0.0107 · 4-script 0.0034', zh: '显式配置 0.0107 · 四文字 0.0034' },
              badge: 'Apple Silicon Metal GPU',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'markitai-qppocr-cpu (v2.13.0)',
              value: 0.0107,
              valueLabel: '0.0107',
              secondary: { en: 'Explicit 0.0107 · 4-script 0.0034', zh: '显式配置 0.0107 · 四文字 0.0034' },
              badge: 'Apple Silicon NEON CPU',
              badgeTone: 'neutral',
              role: 'primary',
            },
            {
              label: 'markitai-vision (v2.13.0)',
              value: 0.0289,
              valueLabel: '0.0289',
              secondary: { en: 'Explicit 0.0282 · 4.9×‡ vs baseline', zh: '显式配置 0.0282 · 较基线降 4.9×‡' },
              badge: 'macOS Vision ANE/GPU, helper',
              badgeTone: 'accent',
              role: 'accent',
            },
            {
              label: 'rapidocr-ppocrv6',
              value: 0.1642,
              valueLabel: '0.1642',
              secondary: { en: 'Explicit 0.0539', zh: '显式配置 0.0539' },
              badge: 'Apple Silicon CPU, ONNX',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'ocrmac-vision',
              value: 0.8053,
              valueLabel: '0.8053',
              secondary: { en: 'Explicit 0.1217', zh: '显式配置 0.1217' },
              badge: 'macOS Vision ANE/GPU, raw',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'easyocr-mps',
              value: 0.9294,
              valueLabel: '0.9294',
              secondary: { en: 'Explicit 0.0948', zh: '显式配置 0.0948' },
              badge: 'Apple Silicon MPS GPU',
              badgeTone: 'gpu',
              role: 'gpu',
            },
          ],
        },
      },
      {
        id: 'old-scans',
        tabLabel: { en: 'Historical', zh: '历史扫描' },
        panel: {
          id: 'suite4-old-scans',
          direction: { en: 'olmOCR old_scans (98 PDFs, 526 assertions) · ↑ Higher pass rate is better', zh: 'olmOCR old_scans（98 份 PDF，526 条断言）· ↑ 通过率越高越好' },
          scale: 'linear',
          domain: [0, 25],
          ticks: [
            { value: 0, label: '0%' },
            { value: 5, label: '5%' },
            { value: 10, label: '10%' },
            { value: 15, label: '15%' },
            { value: 20, label: '20%' },
            { value: 25, label: '25%' },
          ],
          items: [
            {
              label: 'markitai-qppocr-metal (v2.13.0)',
              value: 21.86,
              valueLabel: '21.9%',
              secondary: '115/526 · 0.368 s/p',
              badge: 'Apple Silicon Metal GPU',
              badgeTone: 'accent',
              role: 'primary',
            },
            {
              label: 'markitai-qppocr-cpu (v2.13.0)',
              value: 21.86,
              valueLabel: '21.9%',
              secondary: '115/526 · 0.884 s/p',
              badge: 'Apple Silicon NEON CPU',
              badgeTone: 'neutral',
              role: 'primary',
            },
            {
              label: 'markitai-vision (v2.13.0)',
              value: 21.67,
              valueLabel: '21.7%',
              secondary: '114/526 · 0.877 s/p',
              badge: 'macOS Vision ANE/GPU, helper',
              badgeTone: 'accent',
              role: 'accent',
            },
            {
              label: 'ocrmac-vision',
              value: 19.39,
              valueLabel: '19.4%',
              secondary: '102/526 · 1.209 s/p',
              badge: 'macOS Vision ANE/GPU, raw',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'rapidocr-ppocrv6',
              value: 18.44,
              valueLabel: '18.4%',
              secondary: '97/526 · 0.765 s/p',
              badge: 'Apple Silicon CPU, ONNX',
              badgeTone: 'neutral',
              role: 'peer',
            },
            {
              label: 'easyocr-mps',
              value: 11.79,
              valueLabel: '11.8%',
              secondary: '62/526 · 1.809 s/p',
              badge: 'Apple Silicon MPS GPU',
              badgeTone: 'gpu',
              role: 'gpu',
            },
          ],
        },
      },
    ],
    footnote: {
      en: 'Darwin arm64 (v2.13.0, 558ca3cf). Suite 1 ran 2 interleaved rounds (0/48 diffs vs in-session paired v2.12.0 4e8ea104); Suites 2 and 4 ran fixed-order blocks with fresh per-suite Python workers. ‡Historical 84fdad67 values are cross-session references from baseline-84fdad67.',
      zh: 'Darwin arm64（v2.13.0，558ca3cf）。Suite 1 采用两轮交替（对比同场配对 v2.12.0 4e8ea104 为 0/48 差异），Suite 2 与 Suite 4 采用固定顺序分块且每个套件重启全新 Python 工作进程。‡84fdad67 历史数值均来自先前独立 baseline-84fdad67 会话的跨会话参考。',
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
      en: '5.0× faster than rapidocr on Metal GPU (1.6× on matched CPU) with fresh per-suite workers, at 4.4× to 17.1× smaller footprint',
      zh: '同权重且每套件独立工作进程下 Metal GPU 快 5.0×（同 CPU 快 1.6×），完整磁盘体积缩小 4.4× 至 17.1×',
    },
    panels: [
      {
        id: 'sroie-speed',
        heading: { en: 'A. SROIE 150 Receipts: Mean Time per Image & 4-Field Entity Recall', zh: 'A. SROIE 150 张票据：单张平均耗时与 4 字段实体召回' },
        direction: { en: 'Linear · ↓ Lower s/img is faster', zh: '线性刻度 · ↓ 单张耗时越低越快' },
        scale: 'linear',
        domain: [0, 0.7],
        ticks: [
          { value: 0, label: '0' },
          { value: 0.2, label: '0.2' },
          { value: 0.4, label: '0.4' },
          { value: 0.6, label: '0.6 s/img' },
        ],
        items: [
          {
            label: 'markitai-qppocr-metal',
            value: 0.0932,
            valueLabel: '0.093 s/img',
            secondary: { en: 'Ent4 98.7% · CER 0.1092 · 0 err', zh: '4 字段 98.7% · CER 0.1092 · 0 错' },
            badge: 'Apple Silicon Metal GPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'markitai-qppocr-cpu',
            value: 0.295,
            valueLabel: '0.295 s/img',
            secondary: { en: 'Ent4 98.7% · 1.6× vs rapidocr CPU', zh: '4 字段 98.7% · 比 rapidocr CPU 快 1.6×' },
            badge: 'Apple Silicon NEON CPU',
            badgeTone: 'neutral',
            role: 'primary',
          },
          {
            label: 'markitai-vision',
            value: 0.334,
            valueLabel: '0.334 s/img',
            secondary: { en: 'Ent4 95.5% · CER 0.1213', zh: '4 字段 95.5% · CER 0.1213' },
            badge: 'macOS Vision ANE/GPU, helper',
            badgeTone: 'accent',
            role: 'accent',
          },
          {
            label: 'rapidocr-ppocrv6',
            value: 0.4659,
            valueLabel: '0.466 s/img',
            secondary: { en: 'Ent4 98.0% · CER 0.1125', zh: '4 字段 98.0% · CER 0.1125' },
            badge: 'Apple Silicon CPU, ONNX',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'easyocr-mps',
            value: 0.4794,
            valueLabel: '0.479 s/img',
            secondary: { en: 'Ent4 82.7% · CER 0.2065', zh: '4 字段 82.7% · CER 0.2065' },
            badge: 'Apple Silicon MPS GPU',
            badgeTone: 'gpu',
            role: 'gpu',
          },
          {
            label: 'ocrmac-vision',
            value: 0.5993,
            valueLabel: '0.599 s/img',
            secondary: { en: 'Ent4 96.0% · CER 0.1867', zh: '4 字段 96.0% · CER 0.1867' },
            badge: 'macOS Vision ANE/GPU, raw',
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
            value: 31.88,
            valueLabel: '31.88 MB',
            secondary: { en: '0 MB models (macOS built-in)', zh: '0 MB 模型（macOS 系统内置）' },
            badge: 'macOS Vision ANE/GPU, helper',
            badgeTone: 'accent',
            role: 'accent',
          },
          {
            label: { en: 'markitai-qppocr (EN/ZH/JA core)', zh: 'markitai-qppocr（中英日核心）' },
            value: 63.63,
            valueLabel: '63.63 MB',
            secondary: '31.88 + 31.75 MB',
            badge: 'Metal GPU / NEON CPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: { en: 'markitai-qppocr (default +KO)', zh: 'markitai-qppocr（默认含韩语）' },
            value: 77.11,
            valueLabel: '77.11 MB',
            secondary: '31.88 + 45.24 MB',
            badge: 'Metal GPU / NEON CPU',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'ocrmac-vision',
            value: 112.63,
            valueLabel: '112.63 MB',
            secondary: { en: '44.07 MB excl. Python', zh: '不含 Python 44.07 MB' },
            badge: 'macOS Vision ANE/GPU, raw',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'rapidocr-ppocrv6',
            value: 340.15,
            valueLabel: '340.15 MB',
            secondary: { en: '4.4× · 271.59 MB excl. Python', zh: '4.4× · 不含 Python 271.59 MB' },
            badge: 'Apple Silicon CPU, ONNX',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'easyocr-mps',
            value: 1321.27,
            valueLabel: '1,321.27 MB',
            secondary: { en: '17.1× · 1,252.72 MB excl. Python', zh: '17.1× · 不含 Python 1,252.72 MB' },
            badge: 'Apple Silicon MPS GPU',
            badgeTone: 'gpu',
            role: 'gpu',
          },
        ],
      },
    ],
    footnote: {
      en: 'SROIE (n=150 ICDAR 2019 receipts, 0 errors across all 6 current engines; fresh Markitai batch vs fresh per-suite Python workers; scorer 4593bb07 enforces complete-token totals and excludes missing GT fields). Footprints use decimal MB (10^6 B), symlinks counted once.',
      zh: 'SROIE（n=150 张 ICDAR 2019 票据，全部 6 个现行引擎零报错；Markitai 为全新批处理，Python 同行为按套件重启的独立工作进程；评分器 4593bb07 采用完整数字词元匹配金额并排除缺失参考字段）。磁盘体积按精确十进制 MB（10^6 字节）统计且软链接只计一次。',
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
      en: 'Native Rust runs 34× faster total than pypandoc on EPUB (42/42 valid) and 15.7× faster total than numbers-parser on .numbers',
      zh: '纯 Rust 原生内核在 EPUB 总耗时上快 pypandoc 34×（42/42 全通过），在 .numbers 总耗时上快 numbers-parser 15.7×',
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
            label: 'markitai (v2.13.0)',
            value: 0.9694,
            valueLabel: '0.9694',
            secondary: { en: 'S3-F1 0.9300 · 90.4 ms total (0.19 ms p50) · 42/42', zh: 'S3-F1 0.9300 · 总计 90.4 ms（p50 0.19 ms）· 42/42' },
            badge: 'Rust',
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'pypandoc',
            value: 0.9276,
            valueLabel: '0.9276',
            secondary: { en: 'S3-F1 0.9117 · 3,068.8 ms total (30.0 ms p50) · 41/42', zh: 'S3-F1 0.9117 · 总计 3,068.8 ms（p50 30.0 ms）· 41/42' },
            badge: 'Haskell',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'anydoc-stock 0.2.4',
            value: 0.9002,
            valueLabel: '0.9002',
            secondary: { en: 'S3-F1 0.8522 · 125.7 ms total (0.17 ms p50) · 41/42', zh: 'S3-F1 0.8522 · 总计 125.7 ms（p50 0.17 ms）· 41/42' },
            badge: 'Rust',
            badgeTone: 'neutral',
            role: 'peer',
          },
          {
            label: 'markitdown',
            value: 0.7468,
            valueLabel: '0.7468',
            secondary: { en: 'S3-F1 0.7086 · 861.8 ms total (2.78 ms p50) · 41/42', zh: 'S3-F1 0.7086 · 总计 861.8 ms（p50 2.78 ms）· 41/42' },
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
            label: 'markitai (v2.13.0)',
            value: 135.52,
            valueLabel: '135.5 ms',
            secondary: { en: '0.43 ms p50 · 92/93 valid · 52/52 merges · 170.2 MiB', zh: 'p50 0.43 ms · 92/93 有效 · 52/52 合并 · 170.2 MiB' },
            badge: { en: 'Rust · 15.7× faster', zh: 'Rust · 快 15.7×' },
            badgeTone: 'accent',
            role: 'primary',
          },
          {
            label: 'numbers-parser 4.23.2',
            value: 2132.26,
            valueLabel: '2,132.3 ms',
            secondary: { en: '7.26 ms p50 · 93/93 valid · 1.0000 GT · 505.8 MiB', zh: 'p50 7.26 ms · 93/93 有效 · 1.0000 参考 · 505.8 MiB' },
            badge: { en: 'Python · GT ref', zh: 'Python · 参考' },
            badgeTone: 'muted',
            role: 'reference',
          },
        ],
      },
    ],
    footnote: {
      en: 'Single-session interleaved run (rounds=3, Darwin arm64). EPUB distinguishes total suite runtime from per-file p50. Markitai supports Apple .numbers spreadsheets only (.pages and .key are unsupported); .numbers ground truth is self-generated by numbers-parser.',
      zh: 'Darwin arm64 单次交替会话（rounds=3）。EPUB 同时标出总耗时与单文件 p50。Markitai 仅支持 Apple .numbers 电子表格（不支持 .pages 与 .key）；.numbers 参考答案由 numbers-parser 自身导出。',
    },
  },

  'format-before-after': {
    id: 'format-before-after',
    kind: 'grouped-delta',
    eyebrow: { en: 'Baseline → v2.13.0', zh: '基线 → v2.13.0' },
    title: {
      en: 'Format Reliability & Quality Gains (84fdad67 → v2.13.0)',
      zh: '多格式解析通过率与质量提升（84fdad67 → v2.13.0）',
    },
    subtitle: {
      en: 'Paired interleaved comparison across all 317 fixtures (EPUB, .numbers, .msg, .ipynb, .tex)',
      zh: '全部 317 份样本同场交替对比（EPUB、.numbers、.msg、.ipynb、.tex）',
    },
    beforeLegend: { en: 'Baseline (84fdad67)', zh: '基线（84fdad67）' },
    afterLegend: { en: 'v2.13.0 (558ca3cf)', zh: 'v2.13.0（558ca3cf）' },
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
      en: 'Bars map pass ratios and 0 to 1 scores onto 0 to 100%; exact counts and 4-decimal metrics appear on every row. Synthetic .eml clean output also rose 11/12 → 12/12 and Org 1/2 → 2/2.',
      zh: '柱长统一将通过率与 0 到 1 指标映射到 0 到 100% 刻度；每行直接标明精确篇数与四位小数得分。合成 .eml 输出清洗亦由 11/12 升至 12/12，Org 由 1/2 升至 2/2。',
    },
  },
} as const satisfies Record<string, BenchmarkChartSpec>

export type BenchmarkChartId = keyof typeof BENCHMARK_CHARTS
