<script setup lang="ts">
/**
 * Responsive, zero-dependency, SSR-safe visual charts for Markitai's bilingual
 * benchmark guides (`docs/*-benchmarks.md` and `docs/zh/*-benchmarks.md`).
 *
 * Reads VitePress locale automatically via `useData().lang` so EN and ZH pages
 * embed the exact same `<BenchmarkChart id="..." />` tag with zero data drift.
 *
 * Supports three editorial layouts:
 *  - `horizontal-bars`: Ranked bars (linear or log scale, multi-panel or tabbed)
 *  - `grouped-delta`: Paired baseline → current comparison bars with delta pills
 *  - `scatter-frontier`: Log-X / linear-Y Pareto frontier SVG plot with hover/focus inspector
 */
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import {
  BENCHMARK_CHARTS,
  type BenchmarkChartId,
  type BenchmarkChartSpec,
  type BiText,
  type HorizontalBarPanel,
  type ScatterFrontierChart,
  type ScatterPoint,
} from './benchmarks-data'

const props = defineProps<{
  id: BenchmarkChartId
}>()

const { lang } = useData()
const zh = computed(() => lang.value.startsWith('zh'))

const spec = computed<BenchmarkChartSpec>(() => BENCHMARK_CHARTS[props.id])

function t(value?: string | BiText): string {
  if (value === undefined) return ''
  if (typeof value === 'string') return value
  return zh.value ? value.zh : value.en
}

// ---------------------------------------------------------------------------
// Horizontal bars helpers
// ---------------------------------------------------------------------------
const activeViewIdx = ref(0)

const activePanels = computed<HorizontalBarPanel[]>(() => {
  const s = spec.value
  if (s.kind !== 'horizontal-bars') return []
  if (s.views && s.views.length > 0) {
    const view = s.views[activeViewIdx.value] ?? s.views[0]
    return [view.panel]
  }
  return s.panels ?? []
})

function barValueToPct(value: number, panel: HorizontalBarPanel): number {
  const [min, max] = panel.domain
  if (panel.scale === 'log') {
    const lo = Math.log10(Math.max(min, 1e-9))
    const hi = Math.log10(Math.max(max, 1e-9))
    const v = Math.log10(Math.max(value, min))
    return Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100))
  }
  if (max === min) return 0
  return Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))
}

function tickAlignClass(pct: number): string {
  if (pct <= 2) return 'is-left'
  if (pct >= 96) return 'is-right'
  return 'is-center'
}

// ---------------------------------------------------------------------------
// Scatter frontier SVG geometry (540 x 346 viewBox)
// ---------------------------------------------------------------------------
const SVG_W = 540
const SVG_H = 346
const PAD_L = 52
const PAD_R = 18
const PAD_T = 22
const PAD_B = 50
const PLOT_W = SVG_W - PAD_L - PAD_R
const PLOT_H = SVG_H - PAD_T - PAD_B

const hoveredPointId = ref<string | null>(null)
const focusedPointId = ref<string | null>(null)
const pinnedPointId = ref<string | null>(null)
const activePointId = computed(
  () => hoveredPointId.value ?? pinnedPointId.value ?? focusedPointId.value,
)

function togglePinPoint(id: string) {
  if (pinnedPointId.value === id) {
    pinnedPointId.value = null
    hoveredPointId.value = null
    focusedPointId.value = null
  } else {
    pinnedPointId.value = id
  }
}

const optimalCueWidth = computed(() => {
  const s = spec.value
  if (s.kind !== 'scatter-frontier') return 132
  const text = t(s.optimalHint)
  return zh.value ? Math.max(98, text.length * 11 + 16) : Math.max(122, text.length * 6.4 + 16)
})

function scatterX(x: number, chart: ScatterFrontierChart): number {
  const [xMin, xMax] = chart.xDomain
  const ratio =
    (Math.log10(x) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))
  return PAD_L + Math.max(0, Math.min(1, ratio)) * PLOT_W
}

function scatterY(y: number, chart: ScatterFrontierChart): number {
  const [yMin, yMax] = chart.yDomain
  const ratio = (y - yMin) / (yMax - yMin)
  return PAD_T + PLOT_H - Math.max(0, Math.min(1, ratio)) * PLOT_H
}

interface ComputedScatterPoint extends ScatterPoint {
  px: number
  py: number
  lx: number
  ly: number
  leaderLine: { x1: number; y1: number; x2: number; y2: number } | null
}

const scatterModel = computed(() => {
  const s = spec.value
  if (s.kind !== 'scatter-frontier') return null

  const byId = new Map<string, ComputedScatterPoint>()
  const points: ComputedScatterPoint[] = s.points.map((pt) => {
    const px = scatterX(pt.x, s)
    const py = scatterY(pt.y, s)
    const lx = px + pt.dx
    const ly = py + pt.dy
    let leaderLine: { x1: number; y1: number; x2: number; y2: number } | null = null
    if (pt.leader) {
      // Aim at the edge of the label closest to the dot so lines never cross text.
      const targetY = ly < py ? (pt.sublabel ? ly + 17 : ly + 4) : ly - 11
      const targetX =
        pt.anchor === 'end'
          ? lx - 28
          : pt.anchor === 'start'
            ? lx + 12
            : lx
      const vx = targetX - px
      const vy = targetY - py
      const dist = Math.hypot(vx, vy)
      if (dist > 10) {
        const startPad = pt.role === 'primary' || pt.role === 'accent' ? 9 : 7
        const endPad = 2
        leaderLine = {
          x1: px + (vx / dist) * startPad,
          y1: py + (vy / dist) * startPad,
          x2: targetX - (vx / dist) * endPad,
          y2: targetY - (vy / dist) * endPad,
        }
      }
    }
    const item: ComputedScatterPoint = { ...pt, px, py, lx, ly, leaderLine }
    byId.set(pt.id, item)
    return item
  })

  const frontierPolyline =
    s.frontierIds && s.frontierIds.length >= 2
      ? s.frontierIds
          .map((id) => byId.get(id))
          .filter((p): p is ComputedScatterPoint => Boolean(p))
          .map((p) => `${p.px.toFixed(1)},${p.py.toFixed(1)}`)
          .join(' ')
      : ''

  const arrows = (s.arrows ?? [])
    .map((a) => {
      const from = byId.get(a.from)
      const to = byId.get(a.to)
      if (!from || !to) return null
      const dx = to.px - from.px
      const dy = to.py - from.py
      const dist = Math.hypot(dx, dy)
      if (dist < 16) return null
      return {
        x1: from.px + (dx / dist) * 7,
        y1: from.py + (dy / dist) * 7,
        x2: to.px - (dx / dist) * 12,
        y2: to.py - (dy / dist) * 12,
      }
    })
    .filter((a): a is NonNullable<typeof a> => Boolean(a))

  const xTicks = s.xTicks.map((tick) => ({
    ...tick,
    px: scatterX(tick.value, s),
  }))

  const yTicks = s.yTicks.map((tick) => ({
    ...tick,
    py: scatterY(tick.value, s),
  }))

  const activePoint = activePointId.value ? byId.get(activePointId.value) ?? null : null

  return { points, frontierPolyline, arrows, xTicks, yTicks, activePoint }
})

function diamondPoints(cx: number, cy: number, r = 6.5): string {
  return `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`
}

const inspectorHint = computed(() =>
  zh.value
    ? '悬停或点击任意数据点查看完整指标'
    : 'Hover, tap, or focus any point for exact metrics',
)

const figureAriaLabel = computed(() => `${t(spec.value.title)}. ${t(spec.value.subtitle)}`)
</script>

<template>
  <figure class="mk-chart" :class="`mk-chart--${spec.kind}`" :aria-label="figureAriaLabel">
    <header class="mk-chart-head">
      <div class="mk-chart-head-text">
        <div class="mk-chart-eyebrow">{{ t(spec.eyebrow) }}</div>
        <div class="mk-chart-title">{{ t(spec.title) }}</div>
        <div class="mk-chart-subtitle">{{ t(spec.subtitle) }}</div>
      </div>

      <!-- Segmented view switcher for tabbed horizontal-bars -->
      <div
        v-if="spec.kind === 'horizontal-bars' && spec.views && spec.views.length > 1"
        class="mk-chart-tabs"
        role="tablist"
        :aria-label="t(spec.title)"
      >
        <button
          v-for="(view, idx) in spec.views"
          :key="view.id"
          type="button"
          role="tab"
          class="mk-chart-tab"
          :class="{ 'is-active': activeViewIdx === idx }"
          :aria-selected="activeViewIdx === idx"
          @click="activeViewIdx = idx"
        >
          {{ t(view.tabLabel) }}
        </button>
      </div>
    </header>

    <!-- =================================================================== -->
    <!-- Layout 1: Horizontal Bars (single panel, multi-panel, or tabbed)    -->
    <!-- =================================================================== -->
    <div v-if="spec.kind === 'horizontal-bars'" class="mk-chart-body">
      <div
        v-for="(panel, pIdx) in activePanels"
        :key="panel.id"
        class="mk-bar-panel"
        :class="{ 'has-divider': pIdx > 0 }"
      >
        <div class="mk-bar-panel-meta">
          <span v-if="panel.heading" class="mk-bar-panel-heading">{{ t(panel.heading) }}</span>
          <span class="mk-bar-direction">{{ t(panel.direction) }}</span>
        </div>

        <div class="mk-bar-list">
          <div
            v-for="item in panel.items"
            :key="t(item.label)"
            class="mk-bar-row"
            :class="`is-${item.role}`"
          >
            <div class="mk-bar-row-top">
              <div class="mk-bar-name-wrap">
                <span class="mk-bar-name">{{ t(item.label) }}</span>
                <span
                  v-if="item.badge"
                  class="mk-chart-pill"
                  :class="`is-tone-${item.badgeTone ?? 'neutral'}`"
                >
                  {{ t(item.badge) }}
                </span>
              </div>
              <div class="mk-bar-val-wrap">
                <span v-if="item.secondary" class="mk-bar-secondary">{{ t(item.secondary) }}</span>
                <span class="mk-bar-val">{{ item.valueLabel }}</span>
              </div>
            </div>

            <div class="mk-bar-track" aria-hidden="true">
              <span
                v-for="tick in panel.ticks"
                :key="tick.label"
                class="mk-bar-gridline"
                :style="{ left: `${barValueToPct(tick.value, panel)}%` }"
              />
              <span
                class="mk-bar-fill"
                :class="`is-${item.role}`"
                :style="{ width: `${barValueToPct(item.value, panel)}%` }"
              />
            </div>
          </div>
        </div>

        <div class="mk-bar-axis" aria-hidden="true">
          <span
            v-for="tick in panel.ticks"
            :key="tick.label"
            class="mk-bar-tick"
            :class="tickAlignClass(barValueToPct(tick.value, panel))"
            :style="{ left: `${barValueToPct(tick.value, panel)}%` }"
          >
            {{ tick.label }}
          </span>
        </div>
      </div>
    </div>

    <!-- =================================================================== -->
    <!-- Layout 2: Grouped Delta (Before -> After paired comparison bars)    -->
    <!-- =================================================================== -->
    <div v-else-if="spec.kind === 'grouped-delta'" class="mk-chart-body">
      <div class="mk-delta-legend">
        <span class="mk-legend-item">
          <span class="mk-swatch is-baseline" aria-hidden="true" />
          {{ t(spec.beforeLegend) }}
        </span>
        <span class="mk-legend-item">
          <span class="mk-swatch is-primary" aria-hidden="true" />
          {{ t(spec.afterLegend) }}
        </span>
      </div>

      <div class="mk-delta-list">
        <div v-for="item in spec.items" :key="t(item.label)" class="mk-delta-row">
          <div class="mk-delta-row-top">
            <span class="mk-delta-name">{{ t(item.label) }}</span>
            <div class="mk-delta-stats">
              <span class="mk-delta-pair">
                <span class="mk-delta-before">{{ item.beforeLabel }}</span>
                <span class="mk-delta-arrow" aria-hidden="true">→</span>
                <span class="mk-delta-after">{{ item.afterLabel }}</span>
              </span>
              <span
                class="mk-delta-badge"
                :class="item.deltaTone === 'neutral' ? 'is-neutral' : 'is-gain'"
              >
                {{ t(item.deltaLabel) }}
              </span>
            </div>
          </div>

          <div class="mk-delta-tracks" aria-hidden="true">
            <span
              v-for="tick in spec.axisTicks"
              :key="tick.label"
              class="mk-bar-gridline"
              :style="{ left: `${tick.pct}%` }"
            />
            <div class="mk-delta-track is-before">
              <span
                class="mk-delta-bar is-before"
                :class="{ 'is-zero': item.beforePct <= 0 }"
                :style="{ width: `${item.beforePct}%` }"
              />
            </div>
            <div class="mk-delta-track is-after">
              <span
                class="mk-delta-bar is-after"
                :style="{ width: `${item.afterPct}%` }"
              />
            </div>
          </div>
        </div>
      </div>

      <div class="mk-bar-axis" aria-hidden="true">
        <span
          v-for="tick in spec.axisTicks"
          :key="tick.label"
          class="mk-bar-tick"
          :class="tickAlignClass(tick.pct)"
          :style="{ left: `${tick.pct}%` }"
        >
          {{ tick.label }}
        </span>
      </div>
    </div>

    <!-- =================================================================== -->
    <!-- Layout 3: Scatter Frontier (Log-X / Linear-Y Pareto SVG Plot)       -->
    <!-- =================================================================== -->
    <div v-else-if="spec.kind === 'scatter-frontier' && scatterModel" class="mk-chart-body">
      <div class="mk-scatter-legend">
        <span v-for="entry in spec.legend" :key="entry.role" class="mk-legend-item">
          <span class="mk-dot-swatch" :class="`is-${entry.role}`" aria-hidden="true" />
          {{ t(entry.label) }}
        </span>
      </div>

      <div class="mk-chart-svg-scroll">
        <svg
          class="mk-scatter-svg"
          :viewBox="`0 0 ${SVG_W} ${SVG_H}`"
          role="img"
          :aria-label="figureAriaLabel"
        >
          <defs>
            <radialGradient :id="`mk-pareto-${spec.id}`" cx="0%" cy="0%" r="65%">
              <stop offset="0%" class="mk-pareto-stop-start" />
              <stop offset="100%" class="mk-pareto-stop-end" />
            </radialGradient>
            <marker
              :id="`mk-arrow-${spec.id}`"
              viewBox="0 0 8 8"
              refX="6"
              refY="4"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 1 1 L 7 4 L 1 7 z" class="mk-arrow-head" />
            </marker>
          </defs>

          <!-- Subtle top-left optimal Pareto corner highlight -->
          <rect
            :x="PAD_L"
            :y="PAD_T"
            :width="PLOT_W"
            :height="PLOT_H"
            :fill="`url(#mk-pareto-${spec.id})`"
            rx="4"
          />

          <!-- Horizontal gridlines & Y ticks -->
          <g v-for="tick in scatterModel.yTicks" :key="`y-${tick.label}`">
            <line
              :x1="PAD_L"
              :x2="PAD_L + PLOT_W"
              :y1="tick.py"
              :y2="tick.py"
              class="mk-svg-grid"
            />
            <text
              :x="PAD_L - 8"
              :y="tick.py + 4"
              text-anchor="end"
              class="mk-svg-tick"
            >
              {{ tick.label }}
            </text>
          </g>

          <!-- Vertical log-scale gridlines & X ticks -->
          <g v-for="tick in scatterModel.xTicks" :key="`x-${tick.label}`">
            <line
              :x1="tick.px"
              :x2="tick.px"
              :y1="PAD_T"
              :y2="PAD_T + PLOT_H"
              class="mk-svg-grid"
            />
            <text
              :x="tick.px"
              :y="PAD_T + PLOT_H + 17"
              text-anchor="middle"
              class="mk-svg-tick"
            >
              {{ tick.label }}
            </text>
          </g>

          <!-- Axes -->
          <line
            :x1="PAD_L"
            :x2="PAD_L"
            :y1="PAD_T"
            :y2="PAD_T + PLOT_H"
            class="mk-svg-axis"
          />
          <line
            :x1="PAD_L"
            :x2="PAD_L + PLOT_W"
            :y1="PAD_T + PLOT_H"
            :y2="PAD_T + PLOT_H"
            class="mk-svg-axis"
          />

          <!-- Axis titles -->
          <text
            :x="PAD_L + PLOT_W / 2"
            :y="SVG_H - 10"
            text-anchor="middle"
            class="mk-svg-axis-label"
          >
            {{ t(spec.xLabel) }}
          </text>
          <text
            :x="15"
            :y="PAD_T + PLOT_H / 2"
            text-anchor="middle"
            :transform="`rotate(-90 15 ${PAD_T + PLOT_H / 2})`"
            class="mk-svg-axis-label"
          >
            {{ t(spec.yLabel) }}
          </text>

          <!-- Top-left optimal direction cue -->
          <g class="mk-svg-optimal-cue" :transform="`translate(${PAD_L + 8}, ${PAD_T + 5})`">
            <rect x="0" y="0" :width="optimalCueWidth" height="20" rx="5" class="mk-svg-cue-bg" />
            <text x="8" y="13.5" class="mk-svg-cue-text">{{ t(spec.optimalHint) }}</text>
          </g>

          <!-- Optional Pareto frontier polyline -->
          <polyline
            v-if="scatterModel.frontierPolyline"
            :points="scatterModel.frontierPolyline"
            fill="none"
            class="mk-svg-frontier"
          />

          <!-- Baseline -> Current progression arrows -->
          <line
            v-for="(arr, idx) in scatterModel.arrows"
            :key="`arr-${idx}`"
            :x1="arr.x1"
            :y1="arr.y1"
            :x2="arr.x2"
            :y2="arr.y2"
            class="mk-svg-progress-arrow"
            :marker-end="`url(#mk-arrow-${spec.id})`"
          />

          <!-- Leader lines (rendered underneath dots and labels) -->
          <line
            v-for="pt in scatterModel.points"
            v-show="pt.leaderLine"
            :key="`ldr-${pt.id}`"
            :x1="pt.leaderLine?.x1"
            :y1="pt.leaderLine?.y1"
            :x2="pt.leaderLine?.x2"
            :y2="pt.leaderLine?.y2"
            class="mk-svg-leader"
          />

          <!-- Data points + direct labels -->
          <g
            v-for="pt in scatterModel.points"
            :key="pt.id"
            class="mk-svg-point"
            :class="[`is-${pt.role}`, { 'is-active': activePointId === pt.id }]"
            tabindex="0"
            role="button"
            :aria-label="t(pt.detail)"
            @mouseenter="hoveredPointId = pt.id"
            @mouseleave="hoveredPointId = null"
            @focus="focusedPointId = pt.id"
            @blur="focusedPointId = null"
            @click="togglePinPoint(pt.id)"
            @keydown.enter.prevent="togglePinPoint(pt.id)"
            @keydown.space.prevent="togglePinPoint(pt.id)"
          >
            <!-- Outer halo for highlighted points -->
            <circle
              v-if="pt.role === 'primary' || pt.role === 'accent'"
              :cx="pt.px"
              :cy="pt.py"
              r="10.5"
              class="mk-svg-halo"
            />

            <!-- Distinct shape for Tier B GPU -->
            <polygon
              v-if="pt.role === 'gpu'"
              :points="diamondPoints(pt.px, pt.py, activePointId === pt.id ? 8 : 6.5)"
              class="mk-svg-marker"
            />
            <circle
              v-else
              :cx="pt.px"
              :cy="pt.py"
              :r="
                pt.role === 'primary' || pt.role === 'accent'
                  ? activePointId === pt.id
                    ? 6.5
                    : 5.5
                  : activePointId === pt.id
                    ? 5.8
                    : 4.5
              "
              class="mk-svg-marker"
            />

            <!-- Invisible hit target for easy touch/mouse selection -->
            <circle :cx="pt.px" :cy="pt.py" r="14" fill="transparent" />

            <text
              :x="pt.lx"
              :y="pt.ly"
              :text-anchor="pt.anchor"
              class="mk-svg-label"
              :class="`is-${pt.role}`"
            >
              <tspan :x="pt.lx" dy="0">{{ pt.label }}</tspan>
              <tspan
                v-if="pt.sublabel"
                :x="pt.lx"
                dy="13"
                class="mk-svg-sublabel"
              >
                {{ pt.sublabel }}
              </tspan>
            </text>
          </g>
        </svg>
      </div>

      <div class="mk-chart-inspector" :class="{ 'has-selection': Boolean(scatterModel.activePoint) }">
        <span
          v-if="scatterModel.activePoint"
          class="mk-dot-swatch"
          :class="`is-${scatterModel.activePoint.role}`"
          aria-hidden="true"
        />
        <span>
          {{ scatterModel.activePoint ? t(scatterModel.activePoint.detail) : inspectorHint }}
        </span>
      </div>
    </div>

    <figcaption v-if="spec.footnote" class="mk-chart-footnote">
      {{ t(spec.footnote) }}
    </figcaption>
  </figure>
</template>
