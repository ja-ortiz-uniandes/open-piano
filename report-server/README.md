# Problem report service

Receives the reports the app sends when it crashes or something in it breaks
(`src/report.rs`). A Cloudflare Worker keeps them in a D1 database for 90 days and
opens one issue per distinct problem in a private GitHub repository.

It also receives what players write under Help > Send feedback (`src/feedback.rs`).
Each message becomes an issue with the label `feedback`. Its screenshot is kept in
Workers KV for 90 days; the issue links to it, and whoever has the link can see it.
Two messages with the same session code are about the same session between two players.
The code belongs to the host, so it stays the same in all sessions that player hosts.

```sh
npx wrangler deploy                                        # publish a change
npx wrangler d1 execute open-piano-reports --remote \
  --command "SELECT signature, version, count, last_seen FROM problems ORDER BY last_seen DESC"
node --test test.mjs                                       # tests
```

Set up from scratch: `npx wrangler d1 create open-piano-reports` and `npx wrangler kv
namespace create open-piano-screenshots`, put their ids into `wrangler.toml`, `npx wrangler d1 execute open-piano-reports --remote --file schema.sql`,
deploy, and put the address into `SERVICE` in `src/report.rs`.

For the issues, create a fine-grained GitHub token that can only access the private
repository, with read and write permission for *Issues* and nothing else, and store it
with `npx wrangler secret put GITHUB_TOKEN`. When it expires, reports still reach the
database.
