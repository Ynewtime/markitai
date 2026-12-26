// Zero-dependency Preact DOM test harness (P9).
// Lives under `web/tests/helpers/` (outside `src/`) so `scripts/test_web_dist.py`
// `source_digest()` stays unaffected while `src/**/*.test.ts` can render Preact
// components and assert real DOM/event/geometry behavior instead of grepping source strings.
import { options, render, type ComponentChild } from "preact";

export interface RectSpec {
  left: number;
  top: number;
  width: number;
  height: number;
  right?: number;
  bottom?: number;
}

export class StubNode {
  parentNode: StubNode | null = null;
  childNodes: StubNode[] = [];
  nodeType = 1;
  ownerDocument: StubDocument | null = null;

  get parentElement(): StubElement | null {
    return this.parentNode instanceof StubElement ? this.parentNode : null;
  }

  get isConnected(): boolean {
    let cur: StubNode | null = this;
    while (cur) {
      if (cur === cur.ownerDocument?.body || cur === cur.ownerDocument?.documentElement) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  get firstChild(): StubNode | null {
    return this.childNodes[0] ?? null;
  }

  get lastChild(): StubNode | null {
    return this.childNodes[this.childNodes.length - 1] ?? null;
  }

  get nextSibling(): StubNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
  }

  get previousSibling(): StubNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx > 0 ? (this.parentNode.childNodes[idx - 1] ?? null) : null;
  }

  contains(target: unknown): boolean {
    let cur = target as StubNode | null | undefined;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode ?? null;
    }
    return false;
  }

  insertBefore(node: StubNode, ref: StubNode | null): StubNode {
    if (node.parentNode) node.parentNode.removeChild(node);
    node.parentNode = this;
    if (this.ownerDocument) propagateDoc(node, this.ownerDocument);
    const idx = ref ? this.childNodes.indexOf(ref) : -1;
    if (idx >= 0) this.childNodes.splice(idx, 0, node);
    else this.childNodes.push(node);
    return node;
  }

  appendChild(node: StubNode): StubNode {
    return this.insertBefore(node, null);
  }

  removeChild(node: StubNode): StubNode {
    const idx = this.childNodes.indexOf(node);
    if (idx >= 0) this.childNodes.splice(idx, 1);
    node.parentNode = null;
    return node;
  }

  remove(): void {
    this.parentNode?.removeChild(this);
  }

  get textContent(): string {
    return this.childNodes.map((child) => child.textContent).join("");
  }

  set textContent(value: string) {
    this.childNodes = [];
    if (value) {
      const t = new StubText(value);
      t.ownerDocument = this.ownerDocument;
      this.appendChild(t);
    }
  }
}

function propagateDoc(node: StubNode, doc: StubDocument): void {
  node.ownerDocument = doc;
  for (const child of node.childNodes) propagateDoc(child, doc);
}

export class StubText extends StubNode {
  data: string;
  override nodeType = 3;

  constructor(data: string) {
    super();
    this.data = String(data);
  }

  override get textContent(): string {
    return this.data;
  }

  override set textContent(value: string) {
    this.data = String(value);
  }
}

export class StubClassList {
  private el: StubElement;

  constructor(el: StubElement) {
    this.el = el;
  }

  private tokens(): string[] {
    return this.el.className.split(/\s+/).filter(Boolean);
  }

  contains(name: string): boolean {
    return this.tokens().includes(name);
  }

  add(...names: string[]): void {
    const set = new Set(this.tokens());
    for (const name of names) if (name) set.add(name);
    this.el.className = [...set].join(" ");
  }

  remove(...names: string[]): void {
    const drop = new Set(names);
    this.el.className = this.tokens().filter((t) => !drop.has(t)).join(" ");
  }

  toggle(name: string, force?: boolean): boolean {
    const on = force === undefined ? !this.contains(name) : Boolean(force);
    if (on) this.add(name);
    else this.remove(name);
    return on;
  }
}

export class StubElement extends StubNode {
  tagName: string;
  attributes = new Map<string, string>();
  style: Record<string, string> & { setProperty: (k: string, v: string) => void; removeProperty: (k: string) => void };
  listeners = new Map<string, Set<(ev: unknown) => void>>();
  captureListeners = new Map<string, Set<(ev: unknown) => void>>();
  className = "";
  classList: StubClassList;
  dataset: Record<string, string> = {};
  value = "";
  checked = false;
  disabled = false;
  hidden = false;
  focusVisible = false;
  tabIndex = 0;
  scrollTop = 0;
  scrollLeft = 0;
  scrollHeight = 100;
  scrollWidth = 100;
  clientHeight = 100;
  clientWidth = 100;
  offsetHeight = 32;
  offsetWidth = 120;
  private rectOverride: RectSpec | null = null;

  constructor(tagName: string, doc: StubDocument | null = null) {
    super();
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = doc;
    this.classList = new StubClassList(this);
    const backing: Record<string, string> = {};
    this.style = Object.assign(backing, {
      setProperty(k: string, v: string) {
        backing[k] = v;
      },
      removeProperty(k: string) {
        delete backing[k];
      },
    });
  }

  get id(): string {
    return this.attributes.get("id") ?? "";
  }

  set id(val: string) {
    this.setAttribute("id", val);
  }

  setRect(rect: RectSpec): void {
    this.rectOverride = rect;
    this.offsetWidth = rect.width;
    this.offsetHeight = rect.height;
  }

  setAttribute(name: string, value: string): void {
    const str = String(value);
    if (name === "class") this.className = str;
    if (name === "disabled") this.disabled = true;
    if (name === "hidden") this.hidden = true;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c: string) => c.toUpperCase());
      this.dataset[camel] = str;
    }
    this.attributes.set(name, str);
  }

  removeAttribute(name: string): void {
    if (name === "class") this.className = "";
    if (name === "disabled") this.disabled = false;
    if (name === "hidden") this.hidden = false;
    if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c: string) => c.toUpperCase());
      delete this.dataset[camel];
    }
    this.attributes.delete(name);
  }

  getAttribute(name: string): string | null {
    if (name === "class") return this.className || null;
    if (name === "disabled") return this.disabled ? (this.attributes.get("disabled") ?? "") : null;
    return this.attributes.has(name) ? (this.attributes.get(name) ?? null) : null;
  }

  hasAttribute(name: string): boolean {
    if (name === "disabled") return this.disabled;
    if (name === "hidden") return this.hidden;
    return this.attributes.has(name);
  }

  addEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }): void {
    const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
    const map = isCap ? this.captureListeners : this.listeners;
    let set = map.get(type);
    if (!set) {
      set = new Set();
      map.set(type, set);
    }
    set.add(fn);
  }

  removeEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }): void {
    const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
    const map = isCap ? this.captureListeners : this.listeners;
    map.get(type)?.delete(fn);
  }

  dispatch(type: string, extra: Record<string, unknown> = {}): boolean {
    let defaultPrevented = false;
    let stopped = false;
    let immediate = false;
    const event: Record<string, unknown> = {
      type,
      target: this as StubElement,
      currentTarget: this as StubElement,
      bubbles: true,
      get defaultPrevented() {
        return defaultPrevented;
      },
      preventDefault() {
        defaultPrevented = true;
      },
      stopPropagation() {
        stopped = true;
      },
      stopImmediatePropagation() {
        stopped = true;
        immediate = true;
      },
      ...extra,
    };

    // Build ancestor path from root down to target.
    const path: StubElement[] = [];
    let cur: StubNode | null = this;
    while (cur) {
      if (cur instanceof StubElement) path.unshift(cur);
      cur = cur.parentNode;
    }

    // Capture phase (window -> document -> ancestors -> target).
    const doc = this.ownerDocument;
    if (doc) {
      doc.dispatchCapture(type, event, () => stopped, () => immediate);
    }
    for (const node of path) {
      if (stopped) break;
      event.currentTarget = node;
      for (const fn of [...(node.captureListeners.get(type) ?? [])]) {
        fn.call(node, event);
        if (immediate) break;
      }
    }
    // Bubble phase (target -> ancestors).
    for (let i = path.length - 1; i >= 0; i -= 1) {
      if (stopped) break;
      const node = path[i]!;
      event.currentTarget = node;
      for (const fn of [...(node.listeners.get(type) ?? [])]) {
        fn.call(node, event);
        if (immediate) break;
      }
      if (!event.bubbles) break;
    }
    return !defaultPrevented;
  }

  click(): void {
    if (this.disabled) return;
    this.dispatch("click", { button: 0, detail: 1 });
  }

  focus(): void {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
    this.dispatch("focus", { bubbles: false });
    this.dispatch("focusin", { bubbles: true });
  }

  blur(): void {
    if (this.ownerDocument?.activeElement === this) this.ownerDocument.activeElement = this.ownerDocument.body;
    this.dispatch("blur", { bubbles: false });
    this.dispatch("focusout", { bubbles: true });
  }

  select(): void {}

  scrollTo(): void {}

  getContext(): null {
    return null;
  }

  getBoundingClientRect(): DOMRect {
    const r = this.rectOverride ?? { left: 100, top: 100, width: this.offsetWidth || 120, height: this.offsetHeight || 28 };
    const right = r.right ?? r.left + r.width;
    const bottom = r.bottom ?? r.top + r.height;
    return {
      left: r.left,
      top: r.top,
      right,
      bottom,
      width: r.width,
      height: r.height,
      x: r.left,
      y: r.top,
      toJSON: () => ({}),
    } as DOMRect;
  }

  getClientRects(): DOMRect[] {
    return this.hidden ? [] : [this.getBoundingClientRect()];
  }

  matches(selector: string): boolean {
    return selector
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .some((part) => matchSimpleSelector(this, part));
  }

  closest(selector: string): StubElement | null {
    let cur: StubNode | null = this;
    while (cur) {
      if (cur instanceof StubElement && cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  queryAll(pred: (el: StubElement) => boolean): StubElement[] {
    const out: StubElement[] = [];
    const walk = (node: StubNode) => {
      for (const child of node.childNodes) {
        if (child instanceof StubElement) {
          if (pred(child)) out.push(child);
          walk(child);
        }
      }
    };
    walk(this);
    return out;
  }

  querySelectorAll(selector: string): StubElement[] {
    return this.queryAll((el) => el.matches(selector));
  }

  querySelector(selector: string): StubElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

function matchSimpleSelector(el: StubElement, selector: string): boolean {
  // Support basic compound selectors: tag, .class, #id, [attr], [attr="val"], :not(...), descendant chains.
  const parts = selector.trim().split(/\s+/);
  if (parts.length > 1) {
    const last = parts[parts.length - 1]!;
    if (!matchAtom(el, last)) return false;
    let cur = el.parentNode;
    let idx = parts.length - 2;
    while (cur && idx >= 0) {
      if (cur instanceof StubElement && matchAtom(cur, parts[idx]!)) idx -= 1;
      cur = cur.parentNode;
    }
    return idx < 0;
  }
  return matchAtom(el, parts[0]!);
}

function matchAtom(el: StubElement, atom: string): boolean {
  let rest = atom;
  // Handle :not(...)
  const nots: string[] = [];
  rest = rest.replace(/:not\(([^)]+)\)/g, (_, inner: string) => {
    nots.push(inner);
    return "";
  });
  for (const neg of nots) {
    if (matchAtom(el, neg)) return false;
  }
  // Handle :focus-visible
  if (rest.includes(":focus-visible")) {
    if (!el.focusVisible) return false;
    rest = rest.replace(":focus-visible", "");
  }
  // Handle :disabled
  if (rest.includes(":disabled")) {
    if (!el.disabled) return false;
    rest = rest.replace(":disabled", "");
  }
  // Extract [attr...]
  const attrs: { name: string; op?: string; val?: string }[] = [];
  rest = rest.replace(/\[([\w-]+)(?:(\^?=)(?:"([^"]*)"|'([^']*)'))?\]/g, (_, name: string, op?: string, dq?: string, sq?: string) => {
    attrs.push({ name, op, val: dq ?? sq });
    return "";
  });
  for (const a of attrs) {
    const got = el.getAttribute(a.name);
    if (a.op === undefined) {
      if (!el.hasAttribute(a.name)) return false;
    } else if (a.op === "=") {
      if (got !== a.val) return false;
    } else if (a.op === "^=") {
      if (!got?.startsWith(a.val ?? "")) return false;
    }
  }
  // Extract #id
  const idMatch = /#([\w-]+)/.exec(rest);
  if (idMatch) {
    if (el.id !== idMatch[1]) return false;
    rest = rest.replace(idMatch[0], "");
  }
  // Extract .classes
  const classes = [...rest.matchAll(/\.([\w-]+)/g)].map((m) => m[1]!);
  for (const cls of classes) {
    if (!el.classList.contains(cls)) return false;
  }
  rest = rest.replace(/\.[\w-]+/g, "");
  // Remaining tag name
  if (rest && rest !== "*" && el.tagName !== rest.toUpperCase()) return false;
  return true;
}

export class StubDocument {
  documentElement: StubElement;
  body: StubElement;
  activeElement: StubElement | null = null;
  fonts = { ready: Promise.resolve() };
  private docListeners = new Map<string, Set<(ev: unknown) => void>>();
  private docCapture = new Map<string, Set<(ev: unknown) => void>>();
  private winCapture: (type: string, ev: unknown, isStopped: () => boolean, isImmediate: () => boolean) => void;

  constructor(winCapture: (type: string, ev: unknown, isStopped: () => boolean, isImmediate: () => boolean) => void) {
    this.winCapture = winCapture;
    this.documentElement = new StubElement("html", this);
    this.body = new StubElement("body", this);
    this.documentElement.appendChild(this.body);
    this.activeElement = this.body;
  }

  createElement(tag: string): StubElement {
    return new StubElement(tag, this);
  }

  createElementNS(_ns: string, tag: string): StubElement {
    return new StubElement(tag, this);
  }

  createTextNode(text: string): StubText {
    const node = new StubText(text);
    node.ownerDocument = this;
    return node;
  }

  addEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }): void {
    const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
    const map = isCap ? this.docCapture : this.docListeners;
    let set = map.get(type);
    if (!set) {
      set = new Set();
      map.set(type, set);
    }
    set.add(fn);
  }

  removeEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }): void {
    const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
    const map = isCap ? this.docCapture : this.docListeners;
    map.get(type)?.delete(fn);
  }

  dispatchCapture(type: string, ev: unknown, isStopped: () => boolean, isImmediate: () => boolean): void {
    this.winCapture(type, ev, isStopped, isImmediate);
    if (isStopped()) return;
    for (const fn of [...(this.docCapture.get(type) ?? [])]) {
      fn(ev);
      if (isImmediate()) break;
    }
  }

  dispatchEvent(ev: { type: string; [key: string]: unknown }): boolean {
    let defaultPrevented = false;
    let stopped = false;
    let immediate = false;
    const wrapped = {
      preventDefault() {
        defaultPrevented = true;
      },
      stopPropagation() {
        stopped = true;
      },
      stopImmediatePropagation() {
        stopped = true;
        immediate = true;
      },
      ...ev,
    };
    this.dispatchCapture(ev.type, wrapped, () => stopped, () => immediate);
    if (!stopped) {
      for (const fn of [...(this.docListeners.get(ev.type) ?? [])]) {
        fn(wrapped);
        if (immediate) break;
      }
    }
    return !defaultPrevented;
  }

  querySelector(selector: string): StubElement | null {
    return this.documentElement.querySelector(selector);
  }

  querySelectorAll(selector: string): StubElement[] {
    return this.documentElement.querySelectorAll(selector);
  }

  getElementById(id: string): StubElement | null {
    return this.documentElement.queryAll((el) => el.id === id)[0] ?? null;
  }
}

export interface StubDomContext {
  host: StubElement;
  body: StubElement;
  document: StubDocument;
  window: {
    innerWidth: number;
    innerHeight: number;
    dispatchEvent: (ev: { type: string; [key: string]: unknown }) => boolean;
  };
  renderView: (vnode: ComponentChild) => void;
  dispatchWindow: (type: string, ev?: Record<string, unknown>) => { defaultPrevented: boolean; stopped: boolean };
  flush: (ms?: number) => Promise<void>;
}

export function withStubDom<T>(
  fn: (ctx: StubDomContext) => Promise<T> | T,
  opts?: { width?: number; height?: number },
): Promise<T> {
  const width = opts?.width ?? 1280;
  const height = opts?.height ?? 800;

  const saved: Record<string, PropertyDescriptor | undefined> = {};
  const keys = [
    "document",
    "window",
    "history",
    "getComputedStyle",
    "Node",
    "Element",
    "HTMLElement",
    "CustomEvent",
    "requestAnimationFrame",
    "cancelAnimationFrame",
    "ResizeObserver",
  ] as const;
  for (const k of keys) saved[k] = Object.getOwnPropertyDescriptor(globalThis, k);

  const winListeners = new Map<string, Set<(ev: unknown) => void>>();
  const winCapture = new Map<string, Set<(ev: unknown) => void>>();

  const stubWin = {
    innerWidth: width,
    innerHeight: height,
    location: { origin: "http://127.0.0.1:8787", href: "http://127.0.0.1:8787/", pathname: "/" },
    addEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }) {
      const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
      const map = isCap ? winCapture : winListeners;
      let set = map.get(type);
      if (!set) {
        set = new Set();
        map.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type: string, fn: (ev: unknown) => void, capture?: boolean | { capture?: boolean }) {
      const isCap = typeof capture === "boolean" ? capture : Boolean(capture?.capture);
      const map = isCap ? winCapture : winListeners;
      map.get(type)?.delete(fn);
    },
    dispatchEvent(ev: { type: string; [key: string]: unknown }) {
      let defaultPrevented = false;
      let stopped = false;
      let immediate = false;
      const wrapped = {
        preventDefault() {
          defaultPrevented = true;
        },
        stopPropagation() {
          stopped = true;
        },
        stopImmediatePropagation() {
          stopped = true;
          immediate = true;
        },
        ...ev,
      };
      for (const fn of [...(winCapture.get(ev.type) ?? [])]) {
        fn(wrapped);
        if (immediate) break;
      }
      if (!stopped) {
        for (const fn of [...(winListeners.get(ev.type) ?? [])]) {
          fn(wrapped);
          if (immediate) break;
        }
      }
      return !defaultPrevented;
    },
    matchMedia(query: string) {
      const maxM = /max-width:\s*(\d+)px/.exec(query);
      const minM = /min-width:\s*(\d+)px/.exec(query);
      const matches = (maxM ? stubWin.innerWidth <= Number(maxM[1]) : true) && (minM ? stubWin.innerWidth >= Number(minM[1]) : true);
      return {
        matches,
        media: query,
        addEventListener() {},
        removeEventListener() {},
      };
    },
    setTimeout,
    clearTimeout,
  };

  const stubDoc = new StubDocument((type, ev, _isStopped, isImmediate) => {
    for (const fn of [...(winCapture.get(type) ?? [])]) {
      fn(ev);
      if (isImmediate()) break;
    }
  });
  stubDoc.documentElement.clientWidth = width;
  stubDoc.documentElement.clientHeight = height;

  const host = stubDoc.createElement("div");
  stubDoc.body.appendChild(host);

  class StubCustomEvent {
    type: string;
    detail: unknown;
    constructor(type: string, init?: { detail?: unknown }) {
      this.type = type;
      this.detail = init?.detail;
    }
  }

  class StubResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  Object.defineProperty(globalThis, "document", { configurable: true, value: stubDoc });
  Object.defineProperty(globalThis, "window", { configurable: true, value: stubWin });
  Object.defineProperty(globalThis, "history", {
    configurable: true,
    value: { state: null, pushState() {}, replaceState() {}, back() {} },
  });
  Object.defineProperty(globalThis, "getComputedStyle", {
    configurable: true,
    value: () => ({
      font: "400 14px Inter",
      fontSize: "14px",
      fontFamily: "Inter",
      fontWeight: "400",
      fontStyle: "normal",
      letterSpacing: "normal",
      getPropertyValue: () => "",
    }),
  });
  Object.defineProperty(globalThis, "Node", { configurable: true, value: StubNode });
  Object.defineProperty(globalThis, "Element", { configurable: true, value: StubElement });
  Object.defineProperty(globalThis, "HTMLElement", { configurable: true, value: StubElement });
  Object.defineProperty(globalThis, "CustomEvent", { configurable: true, value: StubCustomEvent });
  Object.defineProperty(globalThis, "ResizeObserver", { configurable: true, value: StubResizeObserver });
  Object.defineProperty(globalThis, "requestAnimationFrame", {
    configurable: true,
    value: (cb: () => void) => setTimeout(cb, 0),
  });
  Object.defineProperty(globalThis, "cancelAnimationFrame", {
    configurable: true,
    value: (id: ReturnType<typeof setTimeout>) => clearTimeout(id),
  });

  const origOptRaf = options.requestAnimationFrame;
  options.requestAnimationFrame = (cb: () => void) => {
    setTimeout(cb, 0);
  };

  const flush = (ms = 10) => new Promise<void>((resolve) => setTimeout(resolve, ms));

  const restore = async () => {
    try {
      render(null, host as unknown as Element);
      await flush(25);
    } finally {
      options.requestAnimationFrame = origOptRaf;
      for (const k of keys) {
        if (saved[k]) Object.defineProperty(globalThis, k, saved[k]!);
        else delete (globalThis as Record<string, unknown>)[k];
      }
    }
  };

  const ctx: StubDomContext = {
    host,
    body: stubDoc.body,
    document: stubDoc,
    window: stubWin,
    renderView(vnode: ComponentChild) {
      render(vnode, host as unknown as Element);
    },
    dispatchWindow(type: string, ev: Record<string, unknown> = {}) {
      let defaultPrevented = false;
      let stopped = false;
      stubWin.dispatchEvent({
        type,
        preventDefault() {
          defaultPrevented = true;
        },
        stopPropagation() {
          stopped = true;
        },
        stopImmediatePropagation() {
          stopped = true;
        },
        ...ev,
      });
      return { defaultPrevented, stopped };
    },
    flush,
  };

  return Promise.resolve()
    .then(() => fn(ctx))
    .finally(restore);
}
