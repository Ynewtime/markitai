import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import {
  addRelayDomains,
  extractBaseDomain,
  hostMatchesDomain,
  matchesRelayDomain,
  normalizeDomainList,
  readRelayDomains,
  RELAY_DOMAINS_KEY,
  removeRelayDomain,
} from "./relay-session.ts";

test("extractBaseDomain normalizes URLs, leading dots, and common multipart TLDs", () => {
  assert.equal(extractBaseDomain("https://www.bilibili.com/opus/1278577056406306839"), "bilibili.com");
  assert.equal(extractBaseDomain(".passport.bilibili.com."), "bilibili.com");
  assert.equal(extractBaseDomain("news.sina.com.cn"), "sina.com.cn");
  assert.equal(extractBaseDomain("www.bbc.co.uk"), "bbc.co.uk");
  assert.equal(extractBaseDomain("mp.weixin.qq.com"), "qq.com");
  assert.equal(extractBaseDomain("127.0.0.1"), "127.0.0.1");
  assert.equal(extractBaseDomain(""), null);
});

test("hostMatchesDomain and matchesRelayDomain isolate exact/subdomains and exclude local or redacted URLs", () => {
  assert.equal(hostMatchesDomain("www.bilibili.com", "bilibili.com"), true);
  assert.equal(hostMatchesDomain("bilibili.com", "bilibili.com"), true);
  assert.equal(hostMatchesDomain("notbilibili.com", "bilibili.com"), false);

  const domains = ["bilibili.com", "zhihu.com"];
  assert.equal(matchesRelayDomain("https://www.bilibili.com/opus/123", domains), true);
  assert.equal(matchesRelayDomain("https://zhuanlan.zhihu.com/p/456", domains), true);
  assert.equal(matchesRelayDomain("https://zh.wikipedia.org/wiki/Test", domains), false);
  assert.equal(matchesRelayDomain("https://www.bilibili.com/opus/REDACTED", domains), false);
  assert.equal(matchesRelayDomain("http://127.0.0.1:8080/test", ["127.0.0.1"]), false);
  assert.equal(matchesRelayDomain("http://localhost/test", ["localhost"]), false);
  assert.equal(matchesRelayDomain("javascript:alert(1)", domains), false);
});

test("normalizeDomainList deduplicates, sorts, and drops local/private entries", () => {
  assert.deepEqual(
    normalizeDomainList(["www.bilibili.com", ".bilibili.com", "localhost", "192.168.1.2", "https://zhuanlan.zhihu.com/p/1"]),
    ["bilibili.com", "zhihu.com"],
  );
});

test("relay domain storage adds, deduplicates, and removes cleanly", () => {
  const store = new Map<string, string>();
  const orig = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => void store.set(k, v),
      removeItem: (k: string) => void store.delete(k),
    },
  });
  try {
    assert.deepEqual(readRelayDomains(), []);
    assert.deepEqual(addRelayDomains(["www.bilibili.com", "zhihu.com"]), ["bilibili.com", "zhihu.com"]);
    assert.deepEqual(readRelayDomains(), ["bilibili.com", "zhihu.com"]);
    assert.deepEqual(removeRelayDomain("bilibili.com"), ["zhihu.com"]);
    assert.deepEqual(removeRelayDomain("zhihu.com"), []);
    assert.equal(store.has(RELAY_DOMAINS_KEY), false);
  } finally {
    if (orig) Object.defineProperty(globalThis, "localStorage", orig);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
});

test("workbench UI fixes: slogan window titles, unified peek controls, distinct menu icons, sticky tasks header, and fixed recent timestamps", () => {
  assert.equal(zh.titleHome, "万物皆可 Markdown · Markitai");
  assert.equal(en.titleHome, "Everything, ready in Markdown · Markitai");
  assert.equal(ja.titleHome, "すべてを、美しい Markdown に · Markitai");

  const boot = readFileSync(new URL("../../public/boot.js", import.meta.url), "utf8");
  assert.ok(boot.includes("万物皆可 Markdown · Markitai"));
  assert.ok(boot.includes("すべてを、美しい Markdown に · Markitai"));

  const inspector = readFileSync(new URL("../components/inspector.tsx", import.meta.url), "utf8");
  assert.match(inspector, /key:\s*"live-browser"[^}]*icon:\s*"PlugsConnected"/);
  assert.match(inspector, /key:\s*"reconvert"[^}]*icon:\s*"Sliders"/);
  assert.match(inspector, /key:\s*"relay"[^}]*icon:\s*"Globe"/);
  assert.match(inspector, /key:\s*"cookie-import"[^}]*icon:\s*"Key"/);

  const peek = readFileSync(new URL("../components/peek.tsx", import.meta.url), "utf8");
  assert.ok(!peek.includes('act.primary ? "btn btn-primary" : "btn"'));

  const conversionsPage = readFileSync(new URL("../components/conversions-page.tsx", import.meta.url), "utf8");
  assert.ok(conversionsPage.includes("conv-sticky"));
  assert.ok(conversionsPage.includes("conv-cols"));
  assert.ok(conversionsPage.includes("t.colTask"));
  assert.ok(conversionsPage.includes("t.colDuration"));
  assert.ok(conversionsPage.includes("t.colCompleted"));

  const conversionList = readFileSync(new URL("../components/conversion-list.tsx", import.meta.url), "utf8");
  assert.ok(conversionList.includes("fmtDateTime"));
  assert.ok(conversionList.includes("row-dur"));
  assert.ok(conversionList.includes("row-time"));
  assert.ok(conversionList.includes("group-dur"));
  assert.ok(conversionList.includes("group-time"));
  assert.ok(conversionList.includes("group-failed"));
  assert.ok(!conversionList.includes("row-stamp"));

  const css = readFileSync(new URL("../styles/app.css", import.meta.url), "utf8");
  const block = (selector: string) => new RegExp(`\\n${selector.replace(/[.]/g, "\\.")} \\{\\n([^}]*)\\}`).exec(css)?.[1] ?? "";
  const columns = (selector: string) => /grid-template-columns: ([^;]+);/.exec(block(selector))?.[1];
  assert.equal(columns(".conv-cols"), columns(".row"));
  assert.equal(columns(".conv-cols.has-check"), columns(".row.has-check"));
  assert.equal(columns(".group-head"), columns(".row"));
  assert.equal(columns(".group-head.has-check"), columns(".row.has-check"));

  const convertPage = readFileSync(new URL("../components/convert-page.tsx", import.meta.url), "utf8");
  assert.ok(convertPage.includes("recent-failed"));
  assert.ok(convertPage.includes("recent-time"));
  assert.ok(convertPage.includes("fmtDateTime"));
});

