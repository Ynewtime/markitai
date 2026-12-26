// Unified KPI strip shared by ItemInspector, JobInspector, and Overview (P2).
// Marks itself `data-overlay-avoid` so HelpTooltip popovers never occlude KPI cells,
// and adapts column count strictly to the cells present (never renders empty placeholders).
import type { ComponentChildren } from "preact";

export interface KpiCell {
  key: string;
  label: string;
  value: ComponentChildren;
  title?: string;
  tone?: "default" | "done" | "failed" | "running" | "queued" | "skipped" | "stopped" | "retained" | "unknown";
  numeric?: boolean;
}

export function KpiStrip({ cells }: { cells: readonly KpiCell[] }) {
  if (!cells.length) return null;
  return (
    <div class="insp-kpis" data-overlay-avoid="" style={{ "--kpi-cols": String(cells.length) }}>
      {cells.map((cell) => {
        const valClasses = [
          "insp-kpi-val",
          cell.numeric ? "insp-kpi-num" : "",
          cell.tone && cell.tone !== "default" ? `is-${cell.tone}` : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <div key={cell.key} class="insp-kpi">
            <div class="insp-kpi-label">{cell.label}</div>
            <div class={valClasses} title={cell.title}>
              {cell.value}
            </div>
          </div>
        );
      })}
    </div>
  );
}
