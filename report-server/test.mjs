// node --test report-server/test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import worker, { fenced, parse, parseFeedback } from "./src/index.js";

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

const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 0x0a, 3];
const id = "0123456789abcdef0123456789abcdef";
const full = {
  id, description: "The keys\nstay lit @someone", contact: "me@example.com", version: "0.13.0",
  system: "macos aarch64", setup: "Save battery (automatic), MIDI piano",
  connection: "Session 7F3A-92C1, hosting\nDropped once", log: "log </details>",
};
const pack = (json, png = []) =>
  new Uint8Array([...new TextEncoder().encode(`${typeof json === "string" ? json : JSON.stringify(json)}\n`), ...png]);

test("reads feedback with any of its parts", () => {
  assert.deepEqual(parseFeedback(pack(full, PNG)), { ...full, screenshot: new Uint8Array(PNG) });
  const none = { description: null, contact: null, version: null, system: null, setup: null, connection: null, log: null, screenshot: null };
  assert.deepEqual(parseFeedback(pack({ id, description: "x" })), { ...none, id, description: "x" });
  assert.deepEqual(parseFeedback(pack({ id }, PNG)), { ...none, id, screenshot: new Uint8Array(PNG) });
});

test("rejects feedback that is empty or malformed", () => {
  const bad = [
    new Uint8Array(), pack(""), pack("null"), pack({ id }), pack({ description: "x" }), pack({ id, description: "" }),
    pack({ id: "x", description: "x" }), pack({ id, description: "x".repeat(10_001) }),
    pack({ id, description: "x" }, [1, 2, 3]), pack({ id, version: "0.13.0" }), pack({ id, system: "macos" }),
    pack({ ...full, setup: "[link](x)" }), pack({ ...full, log: 5 }),
    pack({ ...full, connection: "x".repeat(2_001) }),
    new TextEncoder().encode(JSON.stringify(full)), pack({ id }, [...PNG, ...new Array(1_500_000).fill(0)]),
  ];
  for (const [i, bytes] of bad.entries()) assert.equal(parseFeedback(bytes), null, `case ${i}`);
});

/** The service with a real SQL database and stand-ins for the rest. */
function service({ githubWorks = true } = {}) {
  const db = new DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("schema.sql", import.meta.url), "utf8"));
  const statement = (sql, values = []) => ({
    bind: (...v) => statement(sql, v),
    first: async (column) => {
      const row = db.prepare(sql).get(...values) ?? null;
      return column && row ? row[column] : row;
    },
    all: async () => ({ results: db.prepare(sql).all(...values) }),
    run: async () => ({ meta: { changes: Number(db.prepare(sql).run(...values).changes) } }),
  });
  const pictures = new Map();
  const issues = [];
  const state = { githubWorks };
  const env = {
    GITHUB_TOKEN: "t", GITHUB_REPO: "o/r",
    LIMIT: { limit: async () => ({ success: true }) },
    DB: { prepare: (sql) => statement(sql) },
    SCREENSHOTS: { put: async (k, v) => pictures.set(k, v), get: async (k) => pictures.get(k) ?? null },
  };
  const call = async (method, path, body) => {
    const waiting = [];
    globalThis.fetch = async (_url, { body }) => {
      if (!state.githubWorks) return new Response("", { status: 500 });
      issues.push(JSON.parse(body));
      return Response.json({ number: issues.length });
    };
    const headers = body ? { "content-length": String(body.length) } : {};
    const response = await worker.fetch(
      new Request(`https://service.example${path}`, { method, body, headers }), env,
      { waitUntil: (p) => waiting.push(p) },
    );
    await Promise.all(waiting);
    return response;
  };
  return { call, db, issues, state };
}

test("feedback becomes one issue with everything in it, even when sent twice", async () => {
  const { call, issues } = service();
  for (let i = 0; i < 2; i++) assert.equal((await call("POST", "/feedback", pack(full, PNG))).status, 201);
  assert.equal(issues.length, 1);
  const [{ title, body, labels }] = issues;
  assert.equal(title, "Feedback: The keys");
  assert.deepEqual(labels, ["feedback"]);
  for (const part of ["stay lit @someone", full.contact, full.version, full.system, full.setup, full.connection, full.log]) {
    assert.ok(body.includes(part), part);
  }
  const link = body.match(/https:\/\/service\.example(\/screenshot\/[0-9a-f]{32})/)[1];
  const picture = await call("GET", link);
  assert.equal(picture.headers.get("content-type"), "image/png");
  assert.deepEqual(new Uint8Array(await picture.arrayBuffer()), new Uint8Array(PNG));
  assert.equal((await call("GET", `/screenshot/${id}`)).status, 404);
  assert.equal((await call("GET", "/feedback")).status, 404);
});

test("feedback GitHub didn't take gets its issue later", async () => {
  const { call, issues, state } = service({ githubWorks: false });
  assert.equal((await call("POST", "/feedback", pack({ id, description: "first" }))).status, 201);
  assert.equal(issues.length, 0);
  state.githubWorks = true;
  await call("POST", "/feedback", pack({ id: id.replace("0", "f"), description: "second" }));
  assert.deepEqual(issues.map((i) => i.title).sort(), ["Feedback: first", "Feedback: second"]);
});

test("there is a daily limit, and old feedback is deleted", async () => {
  const { call, db } = service();
  const add = db.prepare("INSERT INTO feedback (id, description, received, issue) VALUES (?, 'x', datetime('now', ?), 1)");
  for (let i = 0; i < 49; i++) add.run(`n${i}`, "+0 days");
  add.run("old", "-91 days");
  assert.equal((await call("POST", "/feedback", pack({ id, description: "x" }))).status, 201);
  assert.equal(db.prepare("SELECT count(*) AS n FROM feedback WHERE id = 'old'").get().n, 0);
  assert.equal((await call("POST", "/feedback", pack({ id: id.replace("0", "f"), description: "x" }))).status, 429);
});
