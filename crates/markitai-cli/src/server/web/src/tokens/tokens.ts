// Single source of truth for Markitai's core workbench + native desktop color tokens.
// Authored in perceptual OKLCH with gamut-mapped sRGB hex values verified by WCAG 2.2 AA
// across app.css (light, automatic dark, explicit dark), public/index.html, and the
// three native desktop shells (macOS, Windows, Linux) plus desktop/native/core/mw_view.c.

export interface TokenSpec {
  readonly light: string;
  readonly dark: string;
  readonly oklchLight?: string;
  readonly oklchDark?: string;
}

export const CORE_TOKENS = {
  "--bg": {
    light: "#fafafa",
    dark: "#09090b",
    oklchLight: "oklch(0.985 0 0)",
    oklchDark: "oklch(0.141 0.005 285.82)",
  },
  "--surface": {
    light: "#ffffff",
    dark: "#18181b",
    oklchLight: "oklch(1 0 0)",
    oklchDark: "oklch(0.21 0.006 285.88)",
  },
  "--surface-bar": {
    light: "#ffffff",
    dark: "#1c1c20",
    oklchLight: "oklch(1 0 0)",
    oklchDark: "oklch(0.228 0.007 285.8)",
  },
  "--surface-overlay": {
    light: "#ffffff",
    dark: "#232328",
    oklchLight: "oklch(1 0 0)",
    oklchDark: "oklch(0.258 0.008 285.8)",
  },
  "--text-1": {
    light: "#18181b",
    dark: "#fafafa",
  },
  "--text-2": {
    light: "#52525b",
    dark: "#a1a1aa",
  },
  "--text-3": {
    light: "#6b6b73",
    dark: "#8b8b94",
  },
  "--diff-gutter": {
    light: "#6b6b73",
    dark: "#a1a1aa",
  },
  "--hairline": {
    light: "#e4e4e7",
    dark: "#27272a",
  },
  "--hairline-strong": {
    light: "#d4d4d8",
    dark: "#3f3f46",
  },
  "--control-border": {
    light: "#82828c",
    dark: "#82828c",
  },
  "--accent": {
    light: "#18181b",
    dark: "#fafafa",
  },
  "--accent-contrast": {
    light: "#ffffff",
    dark: "#18181b",
  },
  "--danger-fill": {
    light: "#b91c1c",
    dark: "#cf3030",
    oklchLight: "oklch(0.505 0.195 27.5)",
    oklchDark: "oklch(0.577 0.205 26.5)",
  },
  "--danger-fill-hover": {
    light: "#991b1b",
    dark: "#d53232",
  },
  "--danger-on-fill": {
    light: "#ffffff",
    dark: "#ffffff",
  },
} as const satisfies Record<string, TokenSpec>;

export const NATIVE_WINDOW_BG = {
  light: CORE_TOKENS["--bg"].light,
  dark: CORE_TOKENS["--bg"].dark,
} as const;
