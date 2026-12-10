import assert from "node:assert/strict";
import test from "node:test";
import { en } from "../i18n/en.ts";
import { ja } from "../i18n/ja.ts";
import { zh } from "../i18n/zh.ts";
import { resolveDesktopUpdateEvent, triggerDesktopInstall, type DesktopUpdateOutcome, type DesktopUpdateWindow } from "./desktop-update.ts";

function expectNote(outcome: DesktopUpdateOutcome): Extract<DesktopUpdateOutcome, { kind: "note" }> {
  assert.equal(outcome.kind, "note");
  return outcome as Extract<DesktopUpdateOutcome, { kind: "note" }>;
}

const cmp = (a: string, b: string): number => {
  const pa = a.replace(/^v/i, "").split(".").map(Number);
  const pb = b.replace(/^v/i, "").split(".").map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return 0;
};

test("desktop update result with canInstall=true offers primary Update now CTA and secondary Release notes", () => {
  const installed: string[] = [];
  const outcome = expectNote(
    resolveDesktopUpdateEvent(
      {
        phase: "result",
        latest: "2.4.1",
        current: "2.4.0",
        notesUrl: "https://github.com/Ynewtime/markitai/releases/tag/v2.4.1",
        canInstall: true,
      },
      {
        words: zh,
        running: "2.4.0",
        sourceUrl: "https://github.com/Ynewtime/markitai",
        compareSemver: cmp,
        onInstall: (v) => installed.push(v),
      },
    ),
  );
  assert.equal(outcome.armTimer, false);
  assert.equal(outcome.note.text, "有新版本 2.4.1");
  assert.equal(outcome.note.sticky, true);
  assert.equal(outcome.note.action?.label, "立即更新");
  assert.equal(outcome.note.action?.primary, true);
  assert.equal(outcome.note.secondaryAction?.label, "发行说明");
  assert.equal(outcome.note.secondaryAction?.href, "https://github.com/Ynewtime/markitai/releases/tag/v2.4.1");

  outcome.note.action?.run?.();
  assert.deepEqual(installed, ["2.4.1"]);
});

test("desktop update result with canInstall=false offers Download link instead of dead-end Release notes", () => {
  for (const [dict, expected] of [
    [zh, "前往下载"],
    [en, "Download"],
    [ja, "ダウンロード"],
  ] as const) {
    const outcome = expectNote(
      resolveDesktopUpdateEvent(
        {
          phase: "result",
          latest: "2.4.1",
          current: "2.4.0",
          notesUrl: "https://github.com/Ynewtime/markitai/releases/tag/v2.4.1",
          canInstall: false,
        },
        {
          words: dict,
          running: "2.4.0",
          sourceUrl: "https://github.com/Ynewtime/markitai",
          compareSemver: cmp,
          onInstall: () => undefined,
        },
      ),
    );
    assert.equal(outcome.note.action?.label, expected);
    assert.equal(outcome.note.action?.href, "https://github.com/Ynewtime/markitai/releases/tag/v2.4.1");
    assert.equal(outcome.note.secondaryAction, undefined);
  }
});

test("desktop update progress phases render busy/success/error toasts cleanly across locales", () => {
  const base = {
    running: "2.4.0",
    sourceUrl: "https://github.com/Ynewtime/markitai",
    compareSemver: cmp,
    onInstall: () => undefined,
  };

  const dl = expectNote(resolveDesktopUpdateEvent({ phase: "downloading", latest: "2.4.1" }, { ...base, words: zh }));
  assert.equal(dl.armTimer, false);
  assert.equal(dl.note.busy, true);
  assert.equal(dl.note.text, "正在下载 2.4.1…");

  const ver = expectNote(resolveDesktopUpdateEvent({ phase: "verifying", latest: "2.4.1" }, { ...base, words: zh }));
  assert.equal(ver.note.busy, true);
  assert.equal(ver.note.text, "正在校验安装包…");

  const inst = expectNote(resolveDesktopUpdateEvent({ phase: "installing", latest: "2.4.1" }, { ...base, words: zh }));
  assert.equal(inst.note.busy, true);
  assert.equal(inst.note.text, "正在安装并重启…");

  const dmg = expectNote(resolveDesktopUpdateEvent({ phase: "downloaded", latest: "2.4.1" }, { ...base, words: zh }));
  assert.equal(dmg.note.tone, "success");
  assert.equal(dmg.note.busy, undefined);
  assert.equal(dmg.note.sticky, true);
  assert.equal(dmg.note.text, "已下载 2.4.1 安装包，请从已打开的镜像拖拽覆盖安装");

  const errWithDetail = expectNote(
    resolveDesktopUpdateEvent(
      { phase: "error", message: "SHA-256 verification failed", detail: "expected abc, got def" },
      { ...base, words: en },
    ),
  );
  assert.equal(errWithDetail.note.tone, "error");
  assert.equal(errWithDetail.note.text, "SHA-256 verification failed");
  assert.equal(errWithDetail.note.detail, "expected abc, got def");

  const errOffline = expectNote(resolveDesktopUpdateEvent({ phase: "error", host: "github.com" }, { ...base, words: en }));
  assert.equal(errOffline.note.tone, "error");
  assert.equal(errOffline.note.text, "Can't reach github.com");

  const cancel = resolveDesktopUpdateEvent({ phase: "cancel" }, { ...base, words: en });
  assert.deepEqual(cancel, { kind: "cancel" });

  // English and Japanese progress labels are non-empty and accurate.
  const enDl = expectNote(resolveDesktopUpdateEvent({ phase: "downloading", latest: "2.4.1" }, { ...base, words: en }));
  assert.equal(enDl.note.text, "Downloading 2.4.1…");
  const jaDl = expectNote(resolveDesktopUpdateEvent({ phase: "downloading", latest: "2.4.1" }, { ...base, words: ja }));
  assert.equal(jaDl.note.text, "2.4.1 をダウンロード中…");
});

test("triggerDesktopInstall calls WKWebView messageHandler and dispatches markitai:install-update event", () => {
  const posted: unknown[] = [];
  const events: Event[] = [];
  const fakeWin: DesktopUpdateWindow = {
    webkit: {
      messageHandlers: {
        markitaiUpdate: {
          postMessage: (msg) => posted.push(msg),
        },
      },
    },
    dispatchEvent: (event) => {
      events.push(event);
      return true;
    },
  };
  triggerDesktopInstall("2.4.1", fakeWin);
  assert.deepEqual(posted, [{ action: "install", version: "2.4.1" }]);
  assert.equal(events.length, 1);
  assert.equal(events[0]?.type, "markitai:install-update");
  assert.deepEqual((events[0] as CustomEvent).detail, { version: "2.4.1" });
});
