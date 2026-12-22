// Folded `<details>` in Compare's original. The Markdown holds their text in full, so a
// folded section is one line on the left and pages of text on the right: Compare unfolds
// the sections whose body the Markdown shows, and the reader can fold them again.
//
// Whether a section hides an element is read from the elements themselves, never from
// their size: Chromium and WebKit hide the body with `content-visibility: hidden`, where
// every element still reports a box, thousands of pixels below the fold.

/** The part of a folded `<details>` that stays visible: its first direct `<summary>`. */
export function summaryOf(details: Element): Element | null {
  for (const child of details.children) if (child.tagName === "SUMMARY") return child;
  return null;
}

/** Every `<details>` that holds `element` in its body (not its summary), innermost first. */
export function sectionsAround(element: Element): HTMLDetailsElement[] {
  const found: HTMLDetailsElement[] = [];
  let child = element;
  for (let parent = element.parentElement; parent; parent = parent.parentElement) {
    if (parent.tagName === "DETAILS" && child !== summaryOf(parent)) found.push(parent as HTMLDetailsElement);
    child = parent;
  }
  return found;
}

/** The outermost folded `<details>` hiding `element`, or null when none does. */
export function foldedIn(element: Element): HTMLDetailsElement | null {
  return sectionsAround(element).filter((details) => !details.open).pop() ?? null;
}

/** Hidden by the page itself (`display`, `visibility`), or by a fold. */
export function isHidden(element: Element): boolean {
  return element.checkVisibility?.({ visibilityProperty: true }) === false;
}

const POPUP_ROLE = /^(?:menu|listbox|dialog|alertdialog|tooltip|tree|grid)$/;

/** A menu, dialog or popover built on `<details>`: unfolding it would cover the page. */
export function isPopup(details: Element, view: Pick<Window, "getComputedStyle"> | null): boolean {
  if (details.closest("nav, [popover]")) return true;
  const summary = summaryOf(details);
  if (/^(?:true|menu|listbox|dialog|tree|grid)$/.test(summary?.getAttribute("aria-haspopup") ?? "")) return true;
  for (const child of details.children) {
    if (child === summary) continue;
    if (child.tagName === "DETAILS-MENU" || child.tagName === "DETAILS-DIALOG" || child.hasAttribute("popover")) return true;
    if (POPUP_ROLE.test(child.getAttribute("role") ?? "")) return true;
    const position = view?.getComputedStyle(child).position;
    if (position === "absolute" || position === "fixed") return true;
  }
  return false;
}

/** The sections to unfold so that every one of `elements` shows. A popup, and all it holds, is left out. */
export function sectionsToShow(elements: Iterable<Element>, view: Pick<Window, "getComputedStyle"> | null): HTMLDetailsElement[] {
  const popups = new Map<Element, boolean>();
  const popup = (details: Element): boolean => {
    let known = popups.get(details);
    if (known === undefined) popups.set(details, (known = isPopup(details, view)));
    return known;
  };
  const found = new Set<HTMLDetailsElement>();
  for (const element of elements) {
    const around = sectionsAround(element);
    if (around.some(popup)) continue;
    for (const details of around) found.add(details);
  }
  return [...found];
}

/** Unfolds and refolds sections, remembering which ones it opened and which the reader set by hand. */
export class Folds {
  /** Sections opened here, with the `name` taken off them (same-named sections close each other). */
  private readonly opened = new Map<HTMLDetailsElement, string | null>();
  private byHand = new WeakSet<Element>();
  private readonly observer: MutationObserver;
  private readonly view: Pick<Window, "getComputedStyle"> | null;

  constructor(root: Node, view: Pick<Window, "getComputedStyle"> | null) {
    this.view = view;
    // An observer of the workbench's own: WebKit runs no listener (`toggle`, `click`) in a page
    // that may run no script, but it does report the attribute.
    this.observer = new MutationObserver((records) => this.note(records));
    this.observer.observe(root, { attributes: true, attributeFilter: ["open"], subtree: true });
  }

  private note(records: MutationRecord[]) {
    for (const { target } of records) this.byHand.add(target as Element);
  }

  /** Changes made in `write` are the workbench's, not the reader's. */
  private own(write: () => void) {
    this.note(this.observer.takeRecords());
    write();
    this.observer.takeRecords();
  }

  private open(sections: readonly HTMLDetailsElement[]) {
    const closed = sections.filter((details) => !details.open);
    if (!closed.length) return;
    this.own(() => {
      for (const details of closed) {
        if (!this.opened.has(details)) this.opened.set(details, details.getAttribute("name"));
        details.removeAttribute("name");
        details.open = true;
      }
      // Some menus are positioned only while open: fold those again.
      const popups = closed.filter((details) => isPopup(details, this.view));
      for (const details of popups) this.close(details);
    });
  }

  private close(details: HTMLDetailsElement) {
    details.open = false;
    const name = this.opened.get(details);
    if (name != null) details.setAttribute("name", name);
    this.opened.delete(details);
  }

  /** Unfold what hides `elements`, except the sections the reader set by hand. */
  unfold(elements: Iterable<Element>) {
    this.note(this.observer.takeRecords());
    this.open(sectionsToShow(elements, this.view).filter((details) => !this.byHand.has(details)));
  }

  /** The reader asked to see `element`: unfold it whatever was set by hand. */
  reveal(element: Element) {
    this.open(sectionsToShow([element], this.view));
  }

  /** Unfold everything again, or put back what was unfolded here. */
  set(open: boolean, elements: Iterable<Element>) {
    this.byHand = new WeakSet();
    if (open) this.open(sectionsToShow(elements, this.view));
    else this.own(() => [...this.opened.keys()].forEach((details) => this.close(details)));
  }

  get count(): number {
    return this.opened.size;
  }

  disconnect() {
    this.observer.disconnect();
  }
}
