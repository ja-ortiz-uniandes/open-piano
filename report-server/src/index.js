// Receives problem reports from open-piano (src/report.rs), keeps them for 90 days
// and opens one GitHub issue per distinct problem in a private repository. Also
// receives what players write under Help > Send feedback (src/feedback.rs), which
// gets one issue each.
//
// Anyone can post here, since the app can't hold a secret. So everything is
// checked, limited per sender and per day, and only ever shown as plain text.

const MAX_BODY = 100_000;
const MAX_PER_DAY = 300;
const KINDS = ["panic", "crash", "unexpected exit", "error"];

const DAYS_KEPT = 90;
const MAX_SCREENSHOT = 1_500_000;
/** Feedback: a line of JSON, then the screenshot. */
const MAX_FEEDBACK_BODY = MAX_BODY + MAX_SCREENSHOT;
const MAX_FEEDBACK_PER_DAY = 50;
/** Screenshots kept at once, so nobody can fill up the storage. */
const MAX_SCREENSHOTS = 200;
const PNG_START = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

export default {
  async fetch(request, env, ctx) {
    const { pathname, origin } = new URL(request.url);
    if (request.method === "GET" && pathname.startsWith("/screenshot/")) {
      return screenshot(env, pathname.slice("/screenshot/".length));
    }
    const route = { "/report": [receiveReport, MAX_BODY], "/feedback": [receiveFeedback, MAX_FEEDBACK_BODY] }[pathname];
    if (request.method !== "POST" || !route) return answer("not found", 404);
    const [receive, maxBody] = route;

    const sender = request.headers.get("cf-connecting-ip") ?? "unknown";
    if (!(await env.LIMIT.limit({ key: sender })).success) return answer("too many reports", 429);
    if (Number(request.headers.get("content-length") ?? Infinity) > maxBody) return answer("too large", 413);
    return receive(request, env, ctx, origin);
  },
};

function answer(text, status) {
  return new Response(`${text}\n`, { status });
}

async function receiveReport(request, env, ctx) {
  const report = parse(await request.text());
  if (!report) return answer("not a report", 400);

  const today = await env.DB.prepare(
    "SELECT count(*) AS n FROM reports WHERE received >= date('now')",
  ).first("n");
  if (today >= MAX_PER_DAY) return answer("too many reports", 429);

  const before = await env.DB.prepare("SELECT version FROM problems WHERE signature = ?")
    .bind(report.signature)
    .first();
  const [, , , problem] = await env.DB.batch([
    env.DB.prepare(`DELETE FROM reports WHERE received < datetime('now', '-${DAYS_KEPT} days')`),
    env.DB.prepare("INSERT INTO reports (signature, version, system, log) VALUES (?, ?, ?, ?)")
      .bind(report.signature, report.version, report.system, report.log),
    env.DB.prepare(
      `INSERT INTO problems (signature, kind, version) VALUES (?1, ?2, ?3)
       ON CONFLICT (signature) DO UPDATE
       SET count = count + 1, last_seen = datetime('now'), version = ?3`,
    ).bind(report.signature, report.kind, report.version),
    env.DB.prepare("SELECT * FROM problems WHERE signature = ?").bind(report.signature),
  ]);
  if (env.GITHUB_TOKEN) {
    // The report is safe already, so the app doesn't wait for GitHub.
    ctx.waitUntil(
      updateIssue(env, report, problem.results[0], before?.version)
        .catch((e) => console.error(`GitHub: ${e.message}`)),
    );
  }
  return answer("thanks", 201);
}

async function receiveFeedback(request, env, ctx, origin) {
  const feedback = parseFeedback(new Uint8Array(await request.arrayBuffer()));
  if (!feedback) return answer("not feedback", 400);

  // The app sends again when it didn't hear back, even if this did arrive.
  const known = await env.DB.prepare("SELECT 1 AS n FROM feedback WHERE id = ?").bind(feedback.id).first("n");
  if (known) return answer("thanks", 201);

  await env.DB.prepare(`DELETE FROM feedback WHERE received < datetime('now', '-${DAYS_KEPT} days')`).run();
  const kept = await env.DB.prepare(
    "SELECT count(CASE WHEN received >= date('now') THEN 1 END) AS today, count(screenshot) AS screenshots FROM feedback",
  ).first();
  if (kept.today >= MAX_FEEDBACK_PER_DAY) return answer("too many reports", 429);

  let key = null;
  if (feedback.screenshot && kept.screenshots < MAX_SCREENSHOTS) {
    // Whoever knows the key can see the picture, so it is long and random.
    key = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
    try {
      await env.SCREENSHOTS.put(key, feedback.screenshot, { expirationTtl: DAYS_KEPT * 24 * 3600 });
    } catch (e) {
      console.error(`screenshot: ${e.message}`);
      key = null; // the words still count
    }
  }
  await env.DB.prepare(
    `INSERT OR IGNORE INTO feedback (id, description, contact, version, system, setup, connection, log, screenshot, screenshot_lost)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).bind(
    feedback.id, feedback.description, feedback.contact, feedback.version, feedback.system, feedback.setup,
    feedback.connection, feedback.log, key, feedback.screenshot && !key ? 1 : 0,
  ).run();
  if (env.GITHUB_TOKEN) {
    ctx.waitUntil(openFeedbackIssues(env, origin).catch((e) => console.error(`GitHub: ${e.message}`)));
  }
  return answer("thanks", 201);
}

async function screenshot(env, key) {
  const image = /^[0-9a-f]{32}$/.test(key) ? await env.SCREENSHOTS.get(key, "stream") : null;
  if (!image) return answer("not found", 404);
  return new Response(image, {
    headers: {
      "content-type": "image/png",
      "x-content-type-options": "nosniff",
      "content-security-policy": "default-src 'none'",
      "cache-control": "private, no-store",
      "x-robots-tag": "noindex",
    },
  });
}

/** Opens the issues of new feedback, and of any that GitHub didn't take before. */
async function openFeedbackIssues(env, origin) {
  const waiting = await env.DB.prepare("SELECT * FROM feedback WHERE issue IS NULL ORDER BY received LIMIT 5").all();
  for (const feedback of waiting.results) {
    // Taken first, so two requests at once don't both open it.
    const taken = await env.DB.prepare("UPDATE feedback SET issue = 0 WHERE id = ? AND issue IS NULL")
      .bind(feedback.id)
      .run();
    if (taken.meta.changes === 0) continue;
    const setIssue = (number) =>
      env.DB.prepare("UPDATE feedback SET issue = ? WHERE id = ?").bind(number, feedback.id).run();
    try {
      await setIssue((await github(env, "POST", "issues", feedbackIssue(feedback, origin))).number);
    } catch (e) {
      await setIssue(null);
      throw e;
    }
  }
}

export function feedbackIssue(feedback, origin) {
  const summary = feedback.description?.trim().split(/[\r\n]/)[0].slice(0, 80) || "(no description)";
  const parts = [];
  if (feedback.description) parts.push(`**What's wrong**\n\n${fenced(feedback.description)}`);
  if (feedback.contact) parts.push(`**How to reach them**\n\n${fenced(feedback.contact)}`);
  if (feedback.version) parts.push(`Version ${feedback.version}, ${feedback.system}, ${feedback.setup}`);
  if (feedback.connection) parts.push(`**Connection to the other player**\n\n${fenced(feedback.connection)}`);
  if (feedback.screenshot) {
    parts.push(`[Screenshot](${origin}/screenshot/${feedback.screenshot}) (deleted after ${DAYS_KEPT} days)`);
  } else if (feedback.screenshot_lost) {
    parts.push("A screenshot was sent too, but there was no room to keep it.");
  }
  if (feedback.log) {
    parts.push(`<details><summary>Technical log</summary>\n\n${fenced(feedback.log.slice(-45_000))}\n\n</details>`);
  }
  return {
    title: `Feedback: ${summary}`.replaceAll("@", "(at)"),
    body: parts.join("\n\n"),
    labels: ["feedback"],
  };
}

/** The feedback in `bytes`, or null if it isn't well-formed or has nothing in it. */
export function parseFeedback(bytes) {
  if (bytes.length > MAX_FEEDBACK_BODY) return null;
  const end = bytes.indexOf(0x0a);
  if (end < 0 || end > MAX_BODY) return null;
  let f;
  try {
    f = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(0, end)));
  } catch {
    return null;
  }
  if (f === null || typeof f !== "object") return null;
  const isText = (v, max) => typeof v === "string" && v.length > 0 && v.length <= max;
  const optional = (v, max) => v == null || isText(v, max);
  const screenshot = bytes.length > end + 1 ? bytes.slice(end + 1) : null;
  const ok =
    isText(f.id, 32) && /^[0-9a-f]{32}$/.test(f.id) &&
    optional(f.description, 10_000) && optional(f.contact, 400) && optional(f.log, 70_000) &&
    optional(f.connection, 2_000) &&
    (f.version == null
      ? f.system == null && f.setup == null
      : isVersion(f.version) && isSystem(f.system) && isText(f.setup, 200) && /^[\w ,.:()-]+$/.test(f.setup)) &&
    (!screenshot || (screenshot.length <= MAX_SCREENSHOT && PNG_START.every((b, i) => screenshot[i] === b)));
  if (!ok) return null;
  const feedback = {
    id: f.id, description: f.description ?? null, contact: f.contact ?? null, version: f.version ?? null,
    system: f.system ?? null, setup: f.setup ?? null, connection: f.connection ?? null, log: f.log ?? null, screenshot,
  };
  const { id, ...content } = feedback;
  return Object.values(content).some((v) => v !== null) ? feedback : null;
}

function isVersion(v) {
  return typeof v === "string" && v.length <= 20 && /^\d+\.\d+\.\d+(-[\w.]+)?$/.test(v);
}

function isSystem(v) {
  return typeof v === "string" && v.length <= 40 && /^[\w .-]+$/.test(v);
}

/** The report in `text`, or null if it isn't a well-formed one. */
export function parse(text) {
  if (text.length > MAX_BODY) return null;
  let r;
  try {
    r = JSON.parse(text);
  } catch {
    return null;
  }
  const isText = (v, max) => typeof v === "string" && v.length > 0 && v.length <= max;
  const ok =
    r !== null && typeof r === "object" &&
    KINDS.includes(r.kind) &&
    isVersion(r.version) &&
    isSystem(r.system) &&
    isText(r.signature, 200) && !/[\r\n]/.test(r.signature) &&
    isText(r.log, 70_000);
  return ok ? { kind: r.kind, version: r.version, system: r.system, signature: r.signature, log: r.log } : null;
}

/** Shows `text` literally: a fence longer than any run of backticks inside it. */
export function fenced(text) {
  const longest = Math.max(2, ...(text.match(/`+/g) ?? []).map((run) => run.length));
  const fence = "`".repeat(longest + 1);
  return `${fence}text\n${text}\n${fence}`;
}

async function updateIssue(env, report, problem, previousVersion) {
  const details = `Version ${report.version}, ${report.system}\n\n${fenced(report.log.slice(-55_000))}`;
  if (!problem.issue) {
    const issue = await github(env, "POST", "issues", {
      // Quoted as code, so nothing in it can mention or link anything.
      title: `${report.kind}: ${report.signature}`.replaceAll("@", "(at)").slice(0, 200),
      body: details,
    });
    await env.DB.prepare("UPDATE problems SET issue = ? WHERE signature = ?")
      .bind(issue.number, report.signature)
      .run();
  } else if (previousVersion !== report.version) {
    // It is in another version too, so it isn't fixed, whatever the issue says.
    await github(env, "POST", `issues/${problem.issue}/comments`, { body: details });
    await github(env, "PATCH", `issues/${problem.issue}`, { state: "open" });
  } else if ([10, 100, 1000].includes(problem.count)) {
    await github(env, "POST", `issues/${problem.issue}/comments`, {
      body: `Reported ${problem.count} times so far.`,
    });
  }
}

async function github(env, method, path, body) {
  const response = await fetch(`https://api.github.com/repos/${env.GITHUB_REPO}/${path}`, {
    method,
    headers: {
      authorization: `Bearer ${env.GITHUB_TOKEN}`,
      accept: "application/vnd.github+json",
      "user-agent": "open-piano-reports",
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`${method} ${path}: ${response.status}`);
  return response.json();
}
