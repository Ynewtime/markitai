import assert from "node:assert/strict";
import test from "node:test";
import { buildBookmarkletHref, captureFilename, packageCapturedHtml, parseCapturePayload, READONLY_SERIALIZE_EXPR, sanitizeCaptureUrl } from "./page-capture.ts";

test("sanitizeCaptureUrl allows http(s), strips credentials, secret query params (including SPA hash routes), and anchor fragments", () => {
  assert.equal(sanitizeCaptureUrl("https://user:secret@medium.com/@a/b?x=1&access_token=abc&session=xyz#top"), "https://medium.com/@a/b?x=1");
  assert.equal(sanitizeCaptureUrl("https://app.example/#/private?token=123"), "https://app.example/#/private");
  assert.equal(sanitizeCaptureUrl("https://app.example/#/nav?token=dummy&page=2&api_key=secret#sec"), "https://app.example/#/nav?page=2");
  assert.equal(sanitizeCaptureUrl("https://app.example/#!/item?access_token=abc&id=5"), "https://app.example/#!/item?id=5");
  assert.equal(sanitizeCaptureUrl("https://app.example/#!secret=abc&tab=1"), "https://app.example/#!tab=1");
  assert.equal(sanitizeCaptureUrl("http://127.0.0.1:3600/"), "http://127.0.0.1:3600/");
  assert.equal(sanitizeCaptureUrl("javascript:alert(1)"), null);
  assert.equal(sanitizeCaptureUrl("file:///etc/passwd"), null);
});

test("packageCapturedHtml embeds saved-from-url comment and base href cleanly", () => {
  const url = "https://www.bilibili.com/opus/1278577056406306839";
  const packed = packageCapturedHtml(
    "<!DOCTYPE html><html><head><title>Test</title></head><body><div class=\"opus-module-content\"><p>Hello</p></div></body></html>",
    url,
    "Bilibili Opus: Test",
  );
  assert.ok(packed);
  assert.equal(packed.filename, "Bilibili Opus Test.html");
  assert.ok(packed.content.startsWith(`<!-- saved from url=(0049)${url} -->\n`), packed.content.slice(0, 80));
  assert.ok(packed.content.includes(`<head><base href="${url}"><title>Test</title>`));
  assert.equal(packed.file.name, packed.filename);
  assert.equal(packed.file.type, "text/html;charset=utf-8");

  // Does not duplicate existing leading saved-from-url comment or absolute <base href>.
  const again = packageCapturedHtml(packed.content, url, "Test");
  assert.ok(again);
  assert.equal(again.content.match(/saved from url=/g)?.length, 1);
  assert.equal(again.content.match(/<base href=/g)?.length, 1);
});

test("packageCapturedHtml handles tricky head attributes, commented base, relative base, and body saved-from-url", () => {
  const url = "https://example.test/posts/hello/";

  // 1. Quoted `>` inside `<head data-page="1>0">` must not split the attribute.
  const quotedHead = packageCapturedHtml(`<html><head data-page="1>0"><title>A</title></head><body><p>Hi</p></body></html>`, url, "A");
  assert.ok(quotedHead);
  assert.ok(quotedHead.content.includes(`<head data-page="1>0"><base href="${url}"><title>A</title>`), quotedHead.content);

  // 2. Commented `<base>` must not block inserting the real `<base>`.
  const commentedBase = packageCapturedHtml(`<html><head><!-- <base href="https://old.test/"> --><title>B</title></head><body><p>Hi</p></body></html>`, url, "B");
  assert.ok(commentedBase);
  assert.ok(commentedBase.content.includes(`<head><base href="${url}"><!-- <base href="https://old.test/"> -->`), commentedBase.content);

  // 3. Relative `<base href="../media/">` must be resolved to an absolute URL.
  const relBase = packageCapturedHtml(`<html><head><base href="../media/"><title>C</title></head><body><p>Hi</p></body></html>`, url, "C");
  assert.ok(relBase);
  assert.ok(relBase.content.includes(`<base href="https://example.test/posts/media/">`), relBase.content);

  // 4. Body comment mentioning `saved from url=` must not block prepending the authoritative top comment.
  const bodySaved = packageCapturedHtml(`<html><head></head><body><!-- saved from url=(0018)https://old.test/ --><p>Hi</p></body></html>`, url, "D");
  assert.ok(bodySaved);
  assert.ok(bodySaved.content.startsWith(`<!-- saved from url=(0033)${url} -->\n`), bodySaved.content);

  // 5. Existing absolute and relative `<base href>` URLs are sanitized with the same policy (including SPA hash queries).
  const absBase = packageCapturedHtml(
    `<html><head><base href="https://user:pw@site.test/app/?secret=1&amp;keep=2#/nav?token=dummy&amp;tab=3"><title>E</title></head><body><p>Hi</p></body></html>`,
    "https://site.test/app/#/nav?token=dummy&tab=3",
    "E",
  );
  assert.ok(absBase);
  assert.ok(!absBase.content.includes("token=dummy"), absBase.content);
  assert.ok(!absBase.content.includes("secret=1"), absBase.content);
  assert.ok(!absBase.content.includes("user:pw"), absBase.content);
  assert.ok(absBase.content.includes(`<base href="https://site.test/app/?keep=2#/nav?tab=3">`), absBase.content);
  assert.ok(absBase.content.startsWith(`<!-- saved from url=(0033)https://site.test/app/#/nav?tab=3 -->\n`), absBase.content);

  const relSecretBase = packageCapturedHtml(
    `<html><head><base href="../view?access_token=abc&amp;p=1#/r?sig=xyz&amp;k=9"></head><body><p>Hi</p></body></html>`,
    url,
    "F",
  );
  assert.ok(relSecretBase);
  assert.ok(!relSecretBase.content.includes("access_token=abc"), relSecretBase.content);
  assert.ok(!relSecretBase.content.includes("sig=xyz"), relSecretBase.content);
  assert.ok(relSecretBase.content.includes(`<base href="https://example.test/posts/view?p=1#/r?k=9">`), relSecretBase.content);

  // 6. Non-http(s) `<base href>` falls back to the sanitized page URL instead of persisting javascript:
  const badBase = packageCapturedHtml(`<html><head><base href="javascript:alert(1)"></head><body><p>Hi</p></body></html>`, url, "G");
  assert.ok(badBase);
  assert.ok(!badBase.content.includes("javascript:"), badBase.content);
  assert.ok(badBase.content.includes(`<base href="${url}">`), badBase.content);
});

test("captureFilename falls back to host and path when title is absent", () => {
  assert.equal(captureFilename("https://medium.com/@suresh02abi09/what-is-cloudflare-f3900478205c"), "medium.com-what-is-cloudflare-f3900478205c.html");
});

test("parseCapturePayload rejects malformed, non-http, or oversized UTF-8 payloads", () => {
  assert.equal(parseCapturePayload({ type: "other", html: "<p>a</p>", url: "https://example.com" }, true), null);
  assert.equal(parseCapturePayload({ type: "markitai:capture", html: "<p>a</p>", url: "javascript:alert(1)" }, true), null);
  const ok = parseCapturePayload({ type: "markitai:capture", html: "<p>a</p>", url: "https://medium.com/p/1", title: "Post" }, true);
  assert.deepEqual(ok, { html: "<p>a</p>", url: "https://medium.com/p/1", title: "Post" });
});

test("buildBookmarkletHref produces a valid encoded javascript URL with nonce handshake, SPA query sanitization, and offline CSP fallback", () => {
  const href = buildBookmarkletHref("http://127.0.0.1:23600/settings/config");
  assert.ok(href.startsWith("javascript:"));
  const decoded = decodeURIComponent(href.slice("javascript:".length));
  assert.ok(decoded.includes("http://127.0.0.1:23600"));
  assert.ok(decoded.includes("markitai:relay-ready"));
  assert.ok(decoded.includes("markitai:capture"));
  assert.ok(decoded.includes("e.source!==w"));
  assert.ok(decoded.includes("nonce"));
  assert.ok(decoded.includes("script-src"));
  assert.ok(!decoded.includes("markitai.service-token"));

  // Execute the bookmarklet in offline-download fallback mode and confirm SPA query params
  // and existing `<base href>` secrets are stripped from the downloaded HTML.
  let downloadedHtml = "";
  const mockRoot = {
    nodeType: 1,
    tagName: "HTML",
    childNodes: [],
    shadowRoot: null,
    sheet: null,
    cloneNode() {
      return {
        nodeType: 1,
        tagName: "HTML",
        querySelector: () => null,
        outerHTML: `<html><head><base href="https://user:pw@spa.test/app/#/nav?token=base_secret&amp;tab=2"></head><body><p>OK</p></body></html>`,
      };
    },
  };
  const mockDoc = {
    title: "SPA",
    doctype: null,
    documentElement: mockRoot,
    adoptedStyleSheets: [],
    body: { appendChild() {} },
    createTreeWalker: () => ({ nextNode: () => null }),
    createElement: () => ({ href: "", download: "", click() {}, remove() {} }),
  };
  const FakeBlob = class {
    constructor(parts: string[]) {
      downloadedHtml = parts.join("");
    }
  };
  const FakeURL = class extends URL {
    static override createObjectURL() {
      return "blob:test";
    }
    static override revokeObjectURL() {}
  };
  const runner = new Function(
    "window",
    "location",
    "document",
    "URL",
    "Blob",
    "TextEncoder",
    "XMLSerializer",
    "addEventListener",
    "removeEventListener",
    "setTimeout",
    "alert",
    decoded,
  );
  runner(
    { open: () => null },
    { href: "https://spa.test/app/?api_key=outer#/nav?token=inner_secret&page=4", hostname: "spa.test" },
    mockDoc,
    FakeURL,
    FakeBlob,
    TextEncoder,
    class { serializeToString() { return ""; } },
    () => {},
    () => {},
    () => 0,
    (msg: unknown) => {
      throw new Error(`Unexpected alert: ${String(msg)}`);
    },
  );
  assert.ok(downloadedHtml.includes("https://spa.test/app/#/nav?page=4"), downloadedHtml);
  assert.ok(downloadedHtml.includes(`<base href="https://spa.test/app/#/nav?tab=2">`), downloadedHtml);
  assert.ok(!downloadedHtml.includes("inner_secret"), downloadedHtml);
  assert.ok(!downloadedHtml.includes("base_secret"), downloadedHtml);
  assert.ok(!downloadedHtml.includes("api_key"), downloadedHtml);
  assert.ok(!downloadedHtml.includes("user:pw"), downloadedHtml);
});

test("READONLY_SERIALIZE_EXPR preserves adoptedStyleSheets and nested Shadow DOM without index drift", () => {
  type MockNode = {
    nodeType: number;
    tagName?: string;
    id?: string;
    childNodes: MockNode[];
    textContent: string;
    shadowRoot?: { childNodes: MockNode[]; adoptedStyleSheets?: { cssRules: { cssText: string }[] }[] } | null;
    sheet?: { cssRules: { cssText: string }[] } | null;
    cloneNode: (deep?: boolean) => MockNode;
    appendChild: (node: MockNode) => MockNode;
    querySelector: (selector: string) => MockNode | null;
    readonly outerHTML: string;
  };

  const makeEl = (tag: string, id = "", text = ""): MockNode => {
    const node: MockNode = {
      nodeType: 1,
      tagName: tag.toUpperCase(),
      id,
      childNodes: [],
      textContent: text,
      shadowRoot: null,
      sheet: null,
      cloneNode(deep = false) {
        const copy = makeEl(tag, id, text);
        if (deep) {
          for (const child of node.childNodes) copy.childNodes.push(child.cloneNode(true));
        }
        return copy;
      },
      appendChild(child: MockNode) {
        if (child.nodeType === 11) {
          node.childNodes.push(...child.childNodes);
        } else {
          node.childNodes.push(child);
        }
        return child;
      },
      querySelector(selector: string) {
        const target = selector.toUpperCase();
        const walk = (n: MockNode): MockNode | null => {
          for (const ch of n.childNodes) {
            if (ch.nodeType === 1 && ch.tagName === target) return ch;
            const found = walk(ch);
            if (found) return found;
          }
          return null;
        };
        return walk(node);
      },
      get outerHTML(): string {
        const attrs = id ? ` id="${id}"` : "";
        const inner = node.childNodes.length ? node.childNodes.map((c) => c.outerHTML).join("") : node.textContent;
        return `<${tag}${attrs}>${inner}</${tag}>`;
      },
    };
    return node;
  };

  const html = makeEl("html");
  const head = makeEl("head");
  const body = makeEl("body");
  const outerHost = makeEl("div", "outer-host");
  const sibling = makeEl("div", "sibling");
  html.appendChild(head);
  html.appendChild(body);
  body.appendChild(outerHost);
  body.appendChild(sibling);

  // Nested 2-level open Shadow DOM inside outerHost, including shadow adoptedStyleSheets and CSSOM rule deletion
  const innerHost = makeEl("section", "inner-host");
  const innerLeaf = makeEl("p", "leaf", "Deep Shadow Content");
  innerHost.shadowRoot = {
    childNodes: [innerLeaf],
    adoptedStyleSheets: [{ cssRules: [{ cssText: ".deep { font-weight: 700; }" }] }],
  };
  const dynStyle = makeEl("style", "", "/* stale long text that was deleted via CSSOM */ .gone { display: none; }");
  dynStyle.sheet = { cssRules: [{ cssText: ".kept { color: green; }" }] };
  head.appendChild(dynStyle);
  outerHost.shadowRoot = { childNodes: [innerHost] };

  const flattenElements = (root: MockNode): MockNode[] => {
    const list: MockNode[] = [];
    const visit = (n: MockNode) => {
      for (const ch of n.childNodes) {
        if (ch.nodeType === 1) {
          list.push(ch);
          visit(ch);
        }
      }
    };
    visit(root);
    return list;
  };

  const mockDocument = {
    documentElement: html,
    doctype: null,
    adoptedStyleSheets: [{ cssRules: [{ cssText: "body { color: red; }" }] }],
    createElement: (tag: string) => makeEl(tag),
    createDocumentFragment: () => ({
      nodeType: 11,
      childNodes: [] as MockNode[],
      appendChild(child: MockNode) {
        this.childNodes.push(child);
        return child;
      },
    }),
    createTreeWalker: (root: MockNode) => {
      const nodes = flattenElements(root);
      let idx = 0;
      return { nextNode: () => (idx < nodes.length ? nodes[idx++]! : null) };
    },
  };

  const fn = new Function("document", "XMLSerializer", `return ${READONLY_SERIALIZE_EXPR};`);
  const serialized = fn(mockDocument, class { serializeToString() { return ""; } }) as string;

  // Adopted stylesheet inserted in <head> and CSSOM deletion reflected without shifting shadow content!
  assert.ok(serialized.includes("<style>.kept { color: green; }</style><style>body { color: red; }</style></head>"), serialized);
  assert.ok(!serialized.includes(".gone"), serialized);
  assert.ok(
    serialized.includes('<div id="outer-host"><section id="inner-host"><style>.deep { font-weight: 700; }</style><p id="leaf">Deep Shadow Content</p></section></div><div id="sibling"></div>'),
    serialized,
  );
  // Original live DOM must remain unmutated
  assert.equal(head.childNodes.length, 1);
  assert.equal(outerHost.childNodes.length, 0);
});
