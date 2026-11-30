# Brian's Dashboard AI

A tiny custom MCP server that gives Brian's Dashboard (the Claude Dashboard
artifact) a way to call Claude live, on demand - something the dashboard
can't do on its own, since its sandbox only lets it call approved
connectors, not the Anthropic API directly.

First tool: `get_reminder` - reads a fresh random sample of Brian's life-log
data (bundled in `data/`) and asks Claude to surface one genuinely
interesting, possibly-forgotten memory. Every call is a real, live Claude
request - nothing here is pre-written or cached. Add more tools the same
way later (one function + `@mcp.tool(...)`, redeploy) as more AI features
come up - that's the point of this being its own small service rather than
a one-off script.

## 1. Push this to GitLab

```bash
cd brians-dashboard-mcp
git init
git add .
git commit -m "Initial Brian's Dashboard AI MCP server"
git remote add origin <your-gitlab-repo-url>
git push -u origin main
```

(If you'd rather I prep this as a proper git repo with that first commit
already made before you push, just ask - I can do that part here, you only
need to add the remote and push.)

## 2. Deploy to Render

Easiest: in Render, **New -> Blueprint**, point it at this repo - it'll read
`render.yaml` and set up the web service for you on the free plan. Otherwise,
manually: **New -> Web Service**, connect the repo, and set:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `python server.py`
- **Plan:** Free is fine to start (cold-starts after ~15 min idle; upgrade
  to the $7/mo tier later if that delay ever bothers you)

Either way, you set two environment variables yourself in Render's dashboard
(Render reads them at runtime - nothing in this repo ever holds the real
values):

- `ANTHROPIC_API_KEY` - from your own Anthropic Console account
  (console.anthropic.com -> API Keys). This is billed separately from your
  Claude subscription, pay-as-you-go; this feature costs a small fraction of
  a cent per click.
- `MCP_AUTH_TOKEN` - any long random string you make up (e.g. run
  `openssl rand -hex 24` locally and paste the result). This is the shared
  secret that keeps random strangers on the internet from finding your
  Render URL and burning your API credits. You'll enter this same string
  again in claude.ai's connector setup in step 3.

Once deployed, Render gives you a URL like
`https://brians-dashboard-ai.onrender.com`. The MCP endpoint is at
`/mcp` off that (e.g. `https://brians-dashboard-ai.onrender.com/mcp`).

## 3. Register it as a custom connector in claude.ai

In claude.ai, go to **Settings -> Connectors -> Add custom connector**, and
give it:

- **URL:** your Render URL + `/mcp`
- **Auth:** Bearer token, value = the same `MCP_AUTH_TOKEN` you set in Render

Approve it. That makes its one tool (`get_reminder`) available to any
artifact you grant it to - including Brian's Dashboard.

## 4. Tell me when it's live

Once steps 1-3 are done, let me know and I'll wire the Remind Me button in
Brian's Dashboard's Tools tab to actually call this connector's
`get_reminder` tool live, instead of the fixed 41-item list it uses today.

## Keeping the data current

The life-log data this reads from (`data/life_days.csv`,
`data/month_highlights.csv`) is a snapshot from when this was built. There's
no scheduled refresh (on purpose, per your earlier call) - when you want it
updated, ask me and I'll pull the latest from the dashboard's datasets,
replace these two files, and you push + Render auto-redeploys.

## Local testing (optional)

```bash
pip install -r requirements.txt
ANTHROPIC_API_KEY=sk-ant-... MCP_AUTH_TOKEN=test123 python server.py
```

Runs on `http://localhost:8000/mcp`. I already smoke-tested the server logic
itself (data loading, prompt building, JSON parsing, the full MCP handshake
and a tool call with a stubbed model response) before handing this over, so
this step is only needed if you want to see it respond with your own real
API key before deploying.
