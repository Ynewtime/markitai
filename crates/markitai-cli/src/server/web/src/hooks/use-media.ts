import { useEffect, useState } from "preact/hooks";

/** The single compact shell tier of the stylesheet (`<= 760px`). */
export const COMPACT = "(max-width: 760px)";

/** Whether a media query matches, following viewport changes. Copy that must
 * change with the layout is chosen here, never with CSS `content`. */
export function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() => typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(query).matches);
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const list = window.matchMedia(query);
    const update = () => setMatches(list.matches);
    update();
    list.addEventListener("change", update);
    return () => list.removeEventListener("change", update);
  }, [query]);
  return matches;
}
