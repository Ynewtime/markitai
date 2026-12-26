// The workbench's addresses. Each view is a real path the backend answers with
// the page, so reloads, Back and new tabs keep it; the selected conversion and
// the open preview ride in the query (`?sel=<job>/<item>&view=preview`).

import type { Capabilities } from "../api/types.ts";

export type Section = "appearance" | "models" | "access" | "config";
export const SECTIONS: Section[] = ["appearance", "models", "access", "config"];
/** Sections only the admin token opens (v1.13); a user token sees Appearance only. */
export const ADMIN_SECTIONS: ReadonlySet<Section> = new Set(["models", "access", "config"]);

/** The settings sections the sidebar and the phone's index list, and the only ones a settings address opens.
 * v1.13: a user token's are Appearance, and with v1.15 its own Models and Edit config. v1.29: a supervised
 * server's token belongs to the app that started it, so there is no Access token. Until the capabilities say
 * who is asking, Appearance alone, which every token has: an entry listed sooner would vanish for some (the
 * first frame paints before the capabilities are asked for). A token they refused (`refused`) keeps Access
 * token, where another one is entered. */
export function settingsSections(caps: Pick<Capabilities, "access" | "features" | "supervised"> | null, refused = false): Section[] {
  if (caps === null && !refused) return ["appearance"];
  const features = caps?.features;
  if ((caps?.access?.role ?? "admin") === "admin") {
    const showAccess = caps?.supervised !== true && (refused || caps?.access?.auth_required !== false);
    return ["appearance", "models", ...(showAccess ? (["access"] as const) : []), ...(features?.config_edit === true ? (["config"] as const) : [])];
  }
  if (features?.user_models === true) return ["appearance", "models", ...(features.user_config === true ? (["config"] as const) : [])];
  return ["appearance"];
}

export type Route =
  | { view: "convert" }
  | { view: "jobs" }
  /** `section` null: the phone's settings index (wide screens show Models). */
  | { view: "settings"; section: Section | null }
  /** An address that is no page of the workbench (the server answers it with 404). */
  | { view: "missing"; path: string };

export function parseRoute(pathname: string): Route {
  const path = pathname.replace(/\/+$/, "") || "/";
  if (path === "/" || path === "/index.html") return { view: "convert" };
  if (path === "/jobs") return { view: "jobs" };
  if (path === "/settings") return { view: "settings", section: null };
  const section = /^\/settings\/(models|appearance|access|config)$/.exec(path)?.[1] as Section | undefined;
  if (section) return { view: "settings", section };
  return { view: "missing", path };
}

export function routePath(route: Route): string {
  if (route.view === "jobs") return "/jobs";
  if (route.view === "settings") return route.section ? `/settings/${route.section}` : "/settings";
  if (route.view === "missing") return route.path;
  return "/";
}

export type PaneMode = "inspector" | "preview" | "compare" | "files";
/** A conversion opens on its Preview (Details for a submission, or a conversion without a result). */
export const OPEN_MODE: PaneMode = "preview";

export interface ListState {
  selected: string | null;
  mode: PaneMode;
}

export function parseListState(search: string): ListState {
  const params = new URLSearchParams(search);
  const selected = params.get("sel");
  const view = params.get("view");
  return {
    selected: selected && /^(?:job:)?[\w-]{1,64}(?:\/[\w-]{1,64})?$/.test(selected) ? selected : null,
    mode: view === "details" ? "inspector" : view === "compare" ? "compare" : view === "files" ? "files" : OPEN_MODE,
  };
}

export function listQuery(state: ListState): string {
  const params = new URLSearchParams();
  if (state.selected) params.set("sel", state.selected);
  if (state.selected && state.mode !== OPEN_MODE) params.set("view", state.mode === "inspector" ? "details" : state.mode);
  const text = params.toString();
  return text ? `?${text}` : "";
}

/** The history entries the Conversions list adds, so each Back goes one level back: a conversion's
 * window (`depth`: the window levels it stands on, the summary or a submission's window below an item
 * opened from it, so closing goes back over all of them), the summary of everything listed, and the list
 * narrowed by a notice's "Show items". `only` rides along, so an entry comes back narrowed as it was. */
export const DIALOG_ENTRY = "dialog";
export const SUMMARY_ENTRY = "summary";
export const ONLY_ENTRY = "only";
/** The Convert page's options dialog: Back closes it instead of leaving the page. */
export const OPTIONS_ENTRY = "options";

export interface ListEntry {
  wb?: string;
  depth?: number;
  only?: string[];
}

export function listEntry(state: unknown = history.state): ListEntry | null {
  return state !== null && typeof state === "object" ? (state as ListEntry) : null;
}

/** The items a history entry narrows the list to, or null. */
export function entryOnly(entry: ListEntry | null): string[] | null {
  return Array.isArray(entry?.only) && entry.only.every((key) => typeof key === "string") ? entry.only : null;
}

/** A plain left click on a same-origin link: the page handles it instead of the browser. */
export function ownClick(event: MouseEvent): boolean {
  return event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey && !event.defaultPrevented;
}
