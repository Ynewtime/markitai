import assert from "node:assert/strict";
import test from "node:test";
import { activeLayers, hasOpenLayer, isTopLayer, pushLayer, resetLayersForTest, topModalHost, topRegisteredLayer } from "./layer-stack.ts";

test("LayerStack tracks Peek -> Menu -> Confirm nesting and unwinds one layer at a time", () => {
  resetLayersForTest();
  const fakeModalHost = { isConnected: true } as unknown as HTMLElement;
  const fakeMenuHost = { isConnected: true } as unknown as HTMLElement;

  const popPeek = pushLayer({ id: "peek", kind: "modal", modal: true, getHost: () => fakeModalHost });
  assert.equal(hasOpenLayer(), true);
  assert.equal(isTopLayer("peek"), true);
  assert.equal(topModalHost(), fakeModalHost);

  const popMenu = pushLayer({ id: "menu", kind: "menu", modal: false, getHost: () => fakeMenuHost });
  assert.equal(isTopLayer("peek"), false);
  assert.equal(isTopLayer("menu"), true);
  // Topmost modal host remains the open Peek dialog so nested popovers mount inside it.
  assert.equal(topModalHost(), fakeModalHost);

  const popConfirm = pushLayer({ id: "confirm", kind: "popover", modal: false, getHost: () => null, isBusy: () => true });
  assert.equal(topRegisteredLayer()?.id, "confirm");
  assert.equal(topRegisteredLayer()?.isBusy?.(), true);
  assert.equal(activeLayers().length, 3);

  popConfirm();
  assert.equal(topRegisteredLayer()?.id, "menu");
  popMenu();
  assert.equal(topRegisteredLayer()?.id, "peek");
  popPeek();
  assert.equal(hasOpenLayer(), false);
  assert.equal(topRegisteredLayer(), null);
});
