// Display formatting. Every output reads well in the monospaced, tabular-figure columns.

export function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Duration split once, so the printed and the spoken forms cannot disagree:
 * under a minute tenths of a second survive; above it, whole minutes and seconds. */
export function durParts(ms: number): { minutes: number; seconds: number } {
  const tenths = Math.round(Math.max(0, ms) / 100) / 10;
  if (tenths < 60) return { minutes: 0, seconds: tenths };
  const whole = Math.round(tenths);
  return { minutes: Math.floor(whole / 60), seconds: whole % 60 };
}

/** "240 ms", "4.2 s", then "1:23", then "1:02:03". */
export function fmtDur(ms: number): string {
  if (ms < 1000) return `${Math.max(0, Math.round(ms))} ms`;
  const { minutes, seconds } = durParts(ms);
  if (minutes === 0) return `${seconds.toFixed(1)} s`;
  const s = String(seconds).padStart(2, "0");
  if (minutes < 60) return `${minutes}:${s}`;
  return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}:${s}`;
}

/** "$0.0123"; trailing zeros dropped, zero reads "$0". */
export function fmtCost(usd: number): string {
  const text = usd.toFixed(4).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
  return `$${text}`;
}

/** Milliseconds of an RFC 3339 timestamp, parsed by hand: some engines reject
 * long fractional seconds. null when it is not one. */
export function timestampMs(value: string | null | undefined): number | null {
  if (!value) return null;
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|([+-])(\d{2}):(\d{2}))$/.exec(value);
  if (match === null) return null;
  const [, y, mo, d, h, mi, s, fraction = "", zone, sign, zh, zm] = match;
  const utc = Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s), Number((fraction + "000").slice(0, 3)));
  if (!Number.isFinite(utc)) return null;
  if (zone === "Z") return utc;
  const offset = (Number(zh) * 60 + Number(zm)) * 60_000;
  return sign === "+" ? utc - offset : utc + offset;
}

const pad = (n: number) => String(n).padStart(2, "0");

/** "2026-10-02" in the reader's zone. */
export function fmtDate(value: string): string {
  const ms = timestampMs(value);
  if (ms === null) return value.slice(0, 10);
  const date = new Date(ms);
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

/** "10-02 14:30" in the reader's zone; "-" when absent. */
export function fmtDateTime(value: string | null): string {
  if (value === null || value.length < 16) return "-";
  const ms = timestampMs(value);
  const date = ms === null ? new Date(value) : new Date(ms);
  if (Number.isNaN(date.getTime())) return `${value.slice(5, 10)} ${value.slice(11, 16)}`;
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

// Kana, CJK Extension A, Unified Ideographs, compatibility ideographs and the
// supplementary planes; neighbouring scripts still count per word.
const CJK = /[぀-ヿ㐀-䶿一-鿿豈-﫿\u{20000}-\u{3ffff}]/gu;

/** Latin words plus CJK characters, so Chinese documents count sensibly. */
export function countWords(text: string): number {
  const cjk = text.match(CJK)?.length ?? 0;
  const words = text.replace(CJK, " ").match(/\S+/g)?.length ?? 0;
  return cjk + words;
}

export function utf8Bytes(text: string): number {
  return new TextEncoder().encode(text).length;
}

/** Display name of an item: a URL without its scheme. */
/** A web address without its scheme, its escapes decoded for reading. */
export const displayName = (name: string): string => readable(name.replace(/^https?:\/\//, ""));

const HEX = /^[0-9a-f]{2}$/i;
/** Characters an escape keeps standing for: what would change how the text reads as a path or
 * address (separators, `%` itself), controls, and invisible or direction-changing marks. */
const KEEP_ESCAPED = /[\u0000-\u001f\u007f-\u009f/\\?#%\u00ad\u061c\u115f\u1160\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\u3164\ufeff\uffa0\ufff9-\ufffb]/;
const strict = typeof TextDecoder === "function" ? new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }) : null;

/** One UTF-8 sequence's length from its lead byte (0 = not a lead byte). */
const sequenceLength = (lead: number): number => (lead < 0x80 ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2 : lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0);

/**
 * Percent-encoded text as a person reads it (`20260314-%E5%B1%B1%E9%97%B4` → `20260314-山间`), for
 * display only: names, addresses and links keep their own text. Each run of escapes is decoded as
 * UTF-8 one character at a time; an escape that is not part of a valid character, or whose
 * character is in KEEP_ESCAPED, stays as written.
 */
export function readable(text: string): string {
  if (!text.includes("%") || strict === null) return text;
  return text.replace(/(?:%[0-9a-f]{2})+/gi, (run) => {
    const bytes = run.split("%").slice(1).map((pair) => (HEX.test(pair) ? parseInt(pair, 16) : -1));
    let out = "";
    for (let index = 0; index < bytes.length; ) {
      const length = sequenceLength(bytes[index] ?? 0);
      let char: string | null = null;
      if (length > 0 && index + length <= bytes.length) {
        try {
          char = strict.decode(new Uint8Array(bytes.slice(index, index + length)));
        } catch {
          char = null;
        }
      }
      if (char !== null && char !== "" && !KEEP_ESCAPED.test(char)) {
        out += char;
        index += length;
      } else {
        out += run.slice(index * 3, index * 3 + 3);
        index += 1;
      }
    }
    return out;
  });
}

export function basename(path: string): string {
  return path.split("/").pop() ?? path;
}

const LOCALE_TAGS: Record<string, string> = { en: "en", zh: "zh-CN", ja: "ja" };
export const localeTag = (locale: string): string => LOCALE_TAGS[locale] ?? "en";

/** "22:51" today, "Oct 9, 22:51" (in the reader's language) on another day; "" when absent. */
export function fmtClock(value: string | null, locale: string, now: Date = new Date()): string {
  const ms = timestampMs(value);
  if (ms === null) return "";
  const date = new Date(ms);
  const time = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  if (date.toDateString() === now.toDateString()) return time;
  const day = new Intl.DateTimeFormat(localeTag(locale), { month: "short", day: "numeric", ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }) }).format(date);
  return `${day} ${time}`;
}

/** A whole date in the reader's language: "Oct 18". */
export function fmtDay(ms: number, locale: string): string {
  return new Intl.DateTimeFormat(localeTag(locale), { month: "short", day: "numeric" }).format(new Date(ms));
}

/** Keep the head and tail of a long filesystem path, replacing middle folders with "…". */
export function shortenPath(path: string, max = 48): string {
  if (path.length <= max) return path;
  const sep = path.includes("\\") && !path.includes("/") ? "\\" : "/";
  const parts = path.split(sep);
  if (parts.length <= 3) return path;
  // Preserve leading "/" on POSIX (parts[0] === "") or drive root ("C:") on Windows.
  const headCount = parts[0] === "" ? 3 : 2;
  const tailCount = 2;
  if (parts.length <= headCount + tailCount) return path;
  const candidate = `${parts.slice(0, headCount).join(sep)}${sep}…${sep}${parts.slice(-tailCount).join(sep)}`;
  if (candidate.length <= max) return candidate;
  const compactHead = parts[0] === "" ? 2 : 1;
  return `${parts.slice(0, compactHead).join(sep)}${sep}…${sep}${parts.slice(-1).join(sep)}`;
}

