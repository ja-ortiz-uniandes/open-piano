CREATE TABLE IF NOT EXISTS problems (
  signature  TEXT PRIMARY KEY,
  kind       TEXT NOT NULL,
  version    TEXT NOT NULL,              -- the latest one that reported it
  first_seen TEXT NOT NULL DEFAULT (datetime('now')),
  last_seen  TEXT NOT NULL DEFAULT (datetime('now')),
  count      INTEGER NOT NULL DEFAULT 1,
  issue      INTEGER                     -- GitHub issue number, once there is one
);

CREATE TABLE IF NOT EXISTS reports (
  id        INTEGER PRIMARY KEY,
  received  TEXT NOT NULL DEFAULT (datetime('now')),
  signature TEXT NOT NULL,
  version   TEXT NOT NULL,
  system    TEXT NOT NULL,
  log       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_received ON reports (received);

-- What players write under Help > Send feedback. Every part is optional.
CREATE TABLE IF NOT EXISTS feedback (
  id              TEXT PRIMARY KEY,      -- chosen by the app, the same when it sends again
  received        TEXT NOT NULL DEFAULT (datetime('now')),
  description     TEXT,
  contact         TEXT,
  version         TEXT,
  system          TEXT,
  setup           TEXT,
  connection      TEXT,                  -- between the two players, since 0.14.0
  log             TEXT,
  screenshot      TEXT,                  -- key in the SCREENSHOTS storage
  screenshot_lost INTEGER NOT NULL DEFAULT 0,
  issue           INTEGER                -- GitHub issue number, 0 while it is being opened
);
CREATE INDEX IF NOT EXISTS feedback_received ON feedback (received);
