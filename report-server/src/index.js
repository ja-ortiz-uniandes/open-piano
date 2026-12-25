// Receives problem reports from open-piano (src/report.rs), keeps them for 90 days
// and opens one GitHub issue per distinct problem in a private repository.
//
// Anyone can post here, since the app can't hold a secret. So everything is
// checked, limited per sender and per day, and only ever shown as plain text.

const MAX_BODY = 100_000;
const MAX_PER_DAY = 300;
const KINDS = ["panic", "crash", "unexpected exit", "error"];

export default {
  async fetch(request, env, ctx) {
    if (request.method !== "POST" || new URL(request.url).pathname !== "/report") {
      return new Response("not found\n", { status: 404 });
    }
    const sender = request.headers.get("cf-connecting-ip") ?? "unknown";
    if (!(await env.LIMIT.limit({ key: sender })).success) {
      return new Response("too many reports\n", { status: 429 });
    }
    if (Number(request.headers.get("content-length") ?? Infinity) > MAX_BODY) {
      return new Response("too large\n", { status: 413 });
    }
    const report = parse(await request.text());
    if (!report) return new Response("not a report\n", { status: 400 });

    const today = await env.DB.prepare(
      "SELECT count(*) AS n FROM reports WHERE received >= date('now')",
    ).first("n");
    if (today >= MAX_PER_DAY) return new Response("too many reports\n", { status: 429 });

    const before = await env.DB.prepare("SELECT version FROM problems WHERE signature = ?")
      .bind(report.signature)
      .first();
    const [, , , problem] = await env.DB.batch([
      env.DB.prepare("DELETE FROM reports WHERE received < datetime('now', '-90 days')"),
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
    return new Response("thanks\n", { status: 201 });
  },
};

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
    isText(r.version, 20) && /^\d+\.\d+\.\d+(-[\w.]+)?$/.test(r.version) &&
    isText(r.system, 40) && /^[\w .-]+$/.test(r.system) &&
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
