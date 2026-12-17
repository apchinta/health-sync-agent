# health-sync-agent

A personal, single-user Google Health sync service and conversational ADK Python agent.

- **Deterministic 30-minute sync (`app/sync.py`):** Pulls reconciled data from the [Google Health API v4](https://developers.google.com/health) (`health.googleapis.com/v4`) using read-only OAuth 2.0 scopes, deduplicates and upserts into Cloud Firestore (daily summaries, hourly-bucketed intraday samples, sleep sessions, and respiratory rate summaries), and computes non-clinical rolling-baseline anomaly flags. Zero LLM calls run during background syncs.
- **ADK 2.x Coordinator, specialists & workflows (`app/agent.py`, `app/sub_agents.py`, `app/workflows.py`, `app/tools.py`):**
  - **Coordinator/Dispatcher (`health_sync_agent`, `mode="chat"`):** Routes requests, handles out-of-scope and read-only/secret refusals directly, and synthesizes concise Markdown replies (with no raw Firestore or sync-triggering tools attached directly).
  - **Least-privilege specialists (`mode="single_turn"`, isolated sub-branches):** `health_data_agent` (`get_daily_summary`, `query_intraday_metrics`, `get_sleep_sessions`), `anomaly_analyst_agent` (`get_anomalies`, `get_daily_summary`), and `sync_ops_agent` (`get_sync_status`, `trigger_sync`, `run_sync_if_stale`).
  - **Deterministic ADK 2.x graph `Workflow` pipelines:** `sync_if_stale_workflow` (sequential status check → conditional sync/skip routing → normalized report, via `run_sync_if_stale`) and `health_review_workflow` (validate → parallel fan-out across daily/sleep/anomalies → `JoinNode` → completeness evaluation → non-clinical safety gate, via `run_health_review`).

See [.agents-cli-spec.md](.agents-cli-spec.md) for the full design and Phase 2/3 roadmap.

## Phase 1 scope

| Category | Google Health API v4 data types |
|---|---|
| Activity & steps | `steps`, `distance`, `total-calories` (daily rollup), `active-energy-burned`, `active-minutes`, `active-zone-minutes` |
| Heart rate & HRV | `heart-rate`, `daily-resting-heart-rate`, `heart-rate-variability`, `daily-heart-rate-variability` |
| Sleep | `sleep`, `respiratory-rate-sleep-summary`, `daily-respiratory-rate` |

Planned for **Phase 2**: Workouts (`exercise`) and additional vitals (`oxygen-saturation`, `daily-oxygen-saturation`, `blood-glucose`, `core-body-temperature`, `daily-sleep-temperature-derivations`). Note: `blood-pressure` is not currently present in the Google Health API `v4` schema.

## Setup

### 1. Install dependencies

```bash
uv sync
```

*(Optional: upgrade `google-agents-cli` to match the v1.18 skills if your environment permits: `uv tool install --upgrade "google-agents-cli~=1.18.0"`.)*

### 2. Configure a dedicated Google Cloud project

Use a **separate, dedicated standard GCP project** for your personal health data (not a shared work project and not a free Starter Tier sandbox, since `health.googleapis.com` must be enabled):

1. Enable the APIs on your dedicated project:
   ```bash
   gcloud services enable health.googleapis.com firestore.googleapis.com \
     --project=YOUR_HEALTH_PROJECT_ID --quiet
   ```
2. Create a Firestore database (for example, Firestore Enterprise with `--free-tier-limited`) and deploy `firestore.rules` (default-deny for all direct client-SDK access; the Python backend uses ADC/IAM):
   ```bash
   gcloud alpha firebase security-rules release 'cloud.firestore/(default)' \
     --source=firestore.rules --project=YOUR_HEALTH_PROJECT_ID --quiet
   ```
   *(If you set `FIRESTORE_DATABASE` to a named database, replace `(default)` with that database ID, e.g. `cloud.firestore/<FIRESTORE_DATABASE>`.)*
3. Configure the **OAuth consent screen** in the Google Cloud Console:
   - Keep publishing status in **Testing** for personal use (avoids full OAuth verification/CASA) and add your Google Health / Fitbit account as a test user.
   - Note: in **Testing** mode, refresh tokens typically expire every **7 days**; re-run `uv run python -m app.sync auth` when prompted.
   - Add the three read-only scopes:
     - `https://www.googleapis.com/auth/googlehealth.activity_and_fitness.readonly`
     - `https://www.googleapis.com/auth/googlehealth.health_metrics_and_measurements.readonly`
     - `https://www.googleapis.com/auth/googlehealth.sleep.readonly`
4. Create an **OAuth 2.0 Client ID** of type **Desktop app**, download the JSON, and save it outside the repo (for example `~/.config/health-sync-agent/client_secret.json`, `chmod 600`).
5. Copy `.env.example` to `.env` and fill in `GOOGLE_CLOUD_PROJECT` (or `HEALTH_FIRESTORE_PROJECT` + `GEMINI_API_KEY`) and `GOOGLE_HEALTH_CLIENT_SECRETS_FILE`.
6. Authenticate Application Default Credentials for Firestore (and Vertex/Gemini platform if not using `GEMINI_API_KEY`):
   ```bash
   gcloud auth application-default login
   ```

### 3. Link your Google Health account & sync

```bash
# One-time (and after 7-day Testing-mode token expiry) loopback PKCE OAuth flow on 127.0.0.1
uv run python -m app.sync auth

# Run a single sync (defaults to a 7-day backfill on the first run, then incremental)
uv run python -m app.sync once

# Optional: backfill up to 90 days or restrict categories
uv run python -m app.sync once --backfill-days 30 --category activity --category sleep

# Check secret-free token health, latest run, and per-stream watermarks
uv run python -m app.sync status

# Run continuously every 30 minutes in the foreground (Ctrl-C stops cleanly)
uv run python -m app.sync daemon --interval-minutes 30
```

For unattended execution while your Mac is awake, see the optional template in `scripts/com.health-sync-agent.sync.plist.example` (not installed automatically).

### 4. Chat with the agent

```bash
# Local web UI (binds to 127.0.0.1)
agents-cli playground

# Single non-interactive prompt
agents-cli run "Compare my steps, resting heart rate, HRV, and sleep over the last 7 days."
```

## Local testing without live GCP / Google Health

### Unit tests

```bash
uv run pytest tests/unit
```

### Firestore emulator

Start the Firestore emulator on `127.0.0.1:8085`, then seed synthetic sample data:

```bash
export FIRESTORE_EMULATOR_HOST=127.0.0.1:8085
export HEALTH_USER_ID=demo-user-001
uv run python scripts/seed_emulator.py
```

`scripts/seed_emulator.py` refuses to run unless `FIRESTORE_EMULATOR_HOST` is set.

### Agent evals (using the synthetic fixture)

With `GEMINI_API_KEY` or `GOOGLE_CLOUD_PROJECT` (ADC) configured in `.env`:

```bash
HEALTH_STORE_BACKEND=memory \
HEALTH_TOKEN_BACKEND=memory \
HEALTH_USER_ID=demo-user-001 \
HEALTH_MEMORY_FIXTURE=tests/eval/fixtures/sample_health_data.json \
agents-cli eval run
```

*(If running on `agents-cli` 1.10.0, check `tests/eval/eval_config.yaml` and upgrade to `~=1.18.0` for `thresholds` exit-code gating.)*

## Security & privacy notes

- Only `.readonly` Google Health scopes are requested; `app/health_client.py` has no `create`, `patch`, or `batchDelete` methods.
- OAuth tokens are stored atomically with mode `0600` inside a `0700` directory (`~/.config/health-sync-agent/token.json` by default), never in Firestore, ADK session state, logs, or tool outputs. For Phase 3 Cloud Run deployment, replace `LocalFileTokenStore` with a Secret Manager backend.
- `firestore.rules` denies all direct client-SDK reads and writes; review and verify before any broader deployment.
- Anomaly flags are statistical comparisons against your own trailing baseline (not clinical thresholds or medical advice).
