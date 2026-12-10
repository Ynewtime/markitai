import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { EventParser, EventStream, ReconnectBackoff, type StreamEvent } from "./events.ts";

const ORIGIN = "http://127.0.0.1:3600";
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

test("the parser reads named events across arbitrary chunk boundaries and line endings", () => {
  const parser = new EventParser();
  const events: StreamEvent[] = [];
  const text = '﻿:ping\n\nevent: snapshot\ndata: {"a":\ndata: 1}\n\nevent:item\r\ndata:x\r\n\r\ndata: plain\r\rretry: 1500\nevent: job\ndata: {"status":"done"}\n\n';
  // Every split point must give the same events.
  for (let size = 1; size <= text.length; size++) {
    const each = new EventParser();
    const found: StreamEvent[] = [];
    for (let at = 0; at < text.length; at += size) found.push(...each.push(text.slice(at, at + size)));
    assert.deepEqual(
      found,
      [
        { type: "snapshot", data: '{"a":\n1}' },
        { type: "item", data: "x" },
        { type: "message", data: "plain" },
        { type: "job", data: '{"status":"done"}' },
      ],
      `chunk size ${size}`,
    );
    assert.equal(each.retry, 1500);
  }
  // An event without a final blank line is never dispatched.
  events.push(...parser.push("event: item\ndata: half"));
  assert.deepEqual(events, []);
});

function streamResponse(chunks: string[], { status = 200, type = "text/event-stream" } = {}) {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, { status, headers: { "content-type": type } });
}

test("a stream sends the header token, dispatches events and reconnects after the connection ends", async () => {
  const calls: { url: string; init: RequestInit }[] = [];
  const responses = [
    streamResponse(['event: snapshot\ndata: {"n":1}\n\n', 'event: item\ndata: {"n":2}\n\n']),
    streamResponse(['event: snapshot\ndata: {"n":3}\n\n']),
  ];
  const timers: (() => void)[] = [];
  const stream = new EventStream("/api/jobs/abc/events", {
    origin: ORIGIN,
    headers: () => ({ Authorization: "Bearer secret" }),
    fetch: async (url, init) => {
      calls.push({ url: String(url), init: init ?? {} });
      const next = responses.shift();
      if (!next) throw new TypeError("offline");
      return next;
    },
    setTimeout: (callback) => timers.push(callback),
  });
  const seen: string[] = [];
  const states: number[] = [];
  for (const type of ["snapshot", "item", "open", "error"]) {
    stream.addEventListener(type, (event) => {
      seen.push(`${event.type}:${event.data}`);
      states.push(stream.readyState);
    });
  }
  assert.equal(stream.readyState, EventStream.CONNECTING);
  for (let i = 0; i < 10; i++) await tick();
  assert.equal(calls.length, 1);
  assert.equal(calls[0]?.url, `${ORIGIN}/api/jobs/abc/events`);
  assert.ok(!calls[0]?.url.includes("token"));
  assert.deepEqual(calls[0]?.init.headers, { Accept: "text/event-stream", Authorization: "Bearer secret" });
  assert.equal(calls[0]?.init.redirect, "error");
  assert.deepEqual(seen, ["open:", 'snapshot:{"n":1}', 'item:{"n":2}', "error:"]);
  // The end of the body is a dropped connection: CONNECTING, retried after a delay.
  assert.equal(stream.readyState, EventStream.CONNECTING);
  assert.equal(timers.length, 1);
  timers.shift()?.();
  for (let i = 0; i < 10; i++) await tick();
  assert.equal(calls.length, 2);
  assert.deepEqual(seen.slice(4), ["open:", 'snapshot:{"n":3}', "error:"]);
  // A failing network keeps retrying, like EventSource.
  timers.shift()?.();
  for (let i = 0; i < 10; i++) await tick();
  assert.equal(stream.readyState, EventStream.CONNECTING);
  assert.equal(timers.length, 1);
  stream.close();
  assert.equal(stream.readyState, EventStream.CLOSED);
  timers.shift()?.();
  for (let i = 0; i < 10; i++) await tick();
  assert.equal(calls.length, 3, "a closed stream never reconnects");
  assert.ok(states.includes(EventStream.OPEN));
});

test("a refused stream is final, and only service API URLs are accepted", async () => {
  for (const response of [
    () => streamResponse(['{"reason":"job_not_found"}'], { status: 404, type: "application/json" }),
    () => streamResponse(["data: x\n\n"], { status: 200, type: "text/html" }),
  ]) {
    const timers: (() => void)[] = [];
    const stream = new EventStream("/api/jobs/gone/events", { origin: ORIGIN, headers: () => ({}), fetch: async () => response(), setTimeout: (callback) => timers.push(callback) });
    const errors: number[] = [];
    stream.addEventListener("error", () => errors.push(stream.readyState));
    stream.addEventListener("message", () => assert.fail("no events from a refused stream"));
    for (let i = 0; i < 10; i++) await tick();
    assert.deepEqual(errors, [EventStream.CLOSED]);
    assert.equal(timers.length, 0);
  }
  assert.throws(() => new EventStream("/ui/app.js", { origin: ORIGIN }), /restricted/);
  assert.throws(() => new EventStream("https://evil.example/api/x", { origin: ORIGIN }), /External/);
});

test("closing while connected stops dispatch and aborts the request", async () => {
  let aborted = false;
  let push: ((text: string) => void) | null = null;
  const stream = new EventStream("/api/jobs/abc/events", {
    origin: ORIGIN,
    headers: () => ({}),
    fetch: async (_url, init) => {
      init?.signal?.addEventListener("abort", () => {
        aborted = true;
      });
      const encoder = new TextEncoder();
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          push = (text) => controller.enqueue(encoder.encode(text));
          init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
        },
      });
      return new Response(body, { headers: { "content-type": "text/event-stream; charset=utf-8" } });
    },
    setTimeout: () => assert.fail("no reconnection after close"),
  });
  const seen: string[] = [];
  stream.addEventListener("item", (event) => {
    seen.push(event.data);
    stream.close();
  });
  for (let i = 0; i < 10; i++) await tick();
  (push as unknown as (text: string) => void)("event: item\ndata: 1\n\nevent: item\ndata: 2\n\n");
  for (let i = 0; i < 10; i++) await tick();
  assert.deepEqual(seen, ["1"]);
  assert.equal(aborted, true);
  assert.equal(stream.readyState, EventStream.CLOSED);
});

test("closed-stream reconnect backoff grows exponentially up to 30 s, resets on open and cleans up on unmount", async () => {
  type Scheduled = { id: number; delay: number; run: () => void; cleared: boolean };
  let nextId = 1;
  const scheduled: Scheduled[] = [];
  const backoff = new ReconnectBackoff({
    setTimeout: (callback, ms) => {
      const entry: Scheduled = { id: nextId++, delay: ms, run: callback, cleared: false };
      scheduled.push(entry);
      return entry;
    },
    clearTimeout: (handle) => {
      (handle as Scheduled).cleared = true;
    },
  });

  let streamAttempts = 0;
  let openOnAttempt = 7;
  const active: { current: EventStream | null } = { current: null };
  let unmounted = false;

  const listen = (jobId: string) => {
    backoff.cancel(jobId);
    active.current?.close();
    const attempt = ++streamAttempts;
    const stream = new EventStream(`/api/jobs/${jobId}/events`, {
      origin: ORIGIN,
      headers: () => ({}),
      fetch: async () =>
        attempt >= openOnAttempt
          ? streamResponse(['event: snapshot\ndata: {"status":"running"}\n\n'])
          : streamResponse(['{"detail":"proxy error"}'], { status: 503, type: "application/json" }),
      setTimeout: () => 0,
    });
    active.current = stream;
    stream.addEventListener("open", () => {
      if (active.current === stream && !unmounted) backoff.reset(jobId);
    });
    stream.addEventListener("error", () => {
      if (active.current !== stream || unmounted || stream.readyState !== EventStream.CLOSED) return;
      // Mirrors use-conversions.ts: snapshot still says running after a CLOSED refusal.
      backoff.schedule(jobId, () => {
        if (!unmounted) listen(jobId);
      });
    });
  };

  listen("job-1");
  for (let i = 0; i < 6; i++) {
    for (let t = 0; t < 10; t++) await tick();
    // Without firing the backoff timer, no spin loop occurs: only one attempt ran.
    assert.equal(streamAttempts, i + 1);
    assert.equal(backoff.pending("job-1"), true);
    const next = scheduled[scheduled.length - 1]!;
    assert.equal(next.cleared, false);
    next.run();
  }
  // 1s -> 2s -> 4s -> 8s -> 16s -> 30s (capped).
  assert.deepEqual(
    scheduled.map((entry) => entry.delay),
    [1000, 2000, 4000, 8000, 16_000, 30_000],
  );
  // Attempt 7 opens cleanly and resets the backoff back to 1 s.
  for (let t = 0; t < 10; t++) await tick();
  assert.equal(streamAttempts, 7);
  assert.equal(backoff.pending("job-1"), false);

  // Subsequent CLOSED refusal starts fresh at 1000 ms, and unmount cancels the pending timer.
  openOnAttempt = 99;
  listen("job-1");
  for (let t = 0; t < 10; t++) await tick();
  assert.equal(streamAttempts, 8);
  assert.equal(scheduled[scheduled.length - 1]?.delay, 1000);
  assert.equal(backoff.pending("job-1"), true);

  const pendingHandle = scheduled[scheduled.length - 1]!;
  unmounted = true;
  backoff.clear();
  active.current?.close();
  assert.equal(pendingHandle.cleared, true);
  assert.equal(backoff.pending("job-1"), false);
  // Even if a timer callback were somehow invoked late, it must be a no-op.
  pendingHandle.run();
  for (let t = 0; t < 10; t++) await tick();
  assert.equal(streamAttempts, 8);

  // Verify use-conversions.ts uses ReconnectBackoff for CLOSED streams, resets on open/events, and clears on unmount.
  const hook = readFileSync(new URL("../hooks/use-conversions.ts", import.meta.url), "utf8");
  assert.match(hook, /const reconnects = useRef\(new ReconnectBackoff\(\)\);/);
  assert.match(hook, /source\.addEventListener\("open", \(\) => \{\s*if \(live\(\)\) reconnects\.current\.reset\(jobId\);/);
  assert.match(hook, /reconnects\.current\.schedule\(jobId, \(\) => \{\s*if \(current\(\)\) listen\(jobId\);/);
  assert.match(hook, /pending\.clear\(\);/);
});
