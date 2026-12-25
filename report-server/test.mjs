// node --test report-server/test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { fenced, parse } from "./src/index.js";

const good = { kind: "panic", version: "0.11.0", system: "macos aarch64", signature: "src/a.rs:1", log: "x" };

test("accepts a report and drops unknown fields", () => {
  assert.deepEqual(parse(JSON.stringify({ ...good, extra: 1 })), good);
});

test("rejects anything else", () => {
  const bad = [
    "", "null", "[]", "{", JSON.stringify({}),
    ...[
      { kind: "spam" }, { version: "1; DROP" }, { system: "<b>" }, { signature: "a\nb" },
      { signature: "" }, { log: 5 }, { log: "x".repeat(70_001) },
    ].map((change) => JSON.stringify({ ...good, ...change })),
  ];
  for (const text of bad) assert.equal(parse(text), null, text.slice(0, 60));
});

test("a log can't break out of its code block", () => {
  const block = fenced("a\n````\n# title");
  assert.ok(block.startsWith("`````text\n") && block.endsWith("\n`````"));
});
