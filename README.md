# Multi-Model Trust Council

A small FastAPI demo for the A2B2 **Part 4, Brief B** (multi-model trust orchestration). One user prompt is routed to two or more OpenRouter models in parallel. Each model must return cited, structured claims. The app validates every claim before display, then groups them into four outcome categories so users see where models agree, where they conflict, and where evidence is too thin to trust.

Default council models:

- `deepseek/deepseek-v4-flash`
- `xiaomi/mimo-v2.5`

## How the orchestration workflow works

```
User prompt
    |
    +--> Model A (OpenRouter + web search + JSON schema) --+
    |                                                       |
    +--> Model B (OpenRouter + web search + JSON schema) --+--> Validate each response
    |                                                       |         |
    +--> Model N ...                                        |         v
                                                            +--> Aggregate by topic_key + stance
                                                                      |
                                                                      v
                                                            Council report (4 categories)
```

1. **Route one prompt to every council model.** `POST /api/council/stream` (or `/api/council`) takes a single prompt and calls each configured model concurrently via OpenRouter chat completions. Models are listed in `COUNCIL_MODELS` or default to the pair above.

2. **Ground each model with live web search.** Every request enables OpenRouter's `web` plugin (`max_results: 3`) so claims are tied to retrieved sources, not pure parametric recall.

3. **Require structured output at the provider.** Supported models get a strict `response_format` JSON schema (`topic_key`, `topic`, `stance`, `claim`, `confidence`, `citations`). The system prompt caps output at 3-5 claims and requires at least one cited URL per claim.

4. **Validate before anything is shown.** Raw model text is parsed to JSON, then each claim is checked with Pydantic. A claim is rejected if structure is wrong, citations are missing, URLs are not `http(s)`, or a citation URL does not appear in OpenRouter's response annotations (the anti-hallucination gate). Failed models land in `rejected_outputs` with a plain-language reason; they are never silently merged into consensus.

5. **Group validated claims and classify.** Claims sharing the same `topic_key` are compared by `stance` (`positive`, `negative`, `neutral`, `uncertain`). The aggregator scores the winning stance and assigns the topic to exactly one of four categories (below).

6. **Stream progress to the UI.** The streaming endpoint emits NDJSON events (`model_start`, `model_done`, `model_rejected`, `aggregate`, `result`) so the user watches each model complete before the final report renders.

7. **Optional follow-up round.** Disagreements and insufficient-support topics can trigger `POST /api/deepen` (one round max) to re-query missing or conflicting models on that topic only.

### Shared `topic_key` vocabulary

Models may phrase topics differently in free text, but every claim must pick one shared key so grouping stays comparable:

`main_answer`, `benefit`, `risk`, `tradeoff`, `historical_evidence`, `recommendation`

## Citations on every claim

Each claim carries a `citations` array (`url` + `title`). Two rules keep citations trustworthy:

- **Schema rule:** at least one citation per claim; URLs must be absolute `http://` or `https://`.
- **Annotation rule:** every citation URL must also appear in OpenRouter's `message.annotations` for that response. URLs the model invented but the search layer did not return are rejected.

Validated citations are rendered in the UI under each consensus or disagreement card. If validation fails, the model output is excluded from consensus math and listed under **Rejected outputs**.

## Validation and sanitization (before display)

Validation happens in layers:

| Layer | What it checks |
|-------|----------------|
| Provider JSON schema | OpenRouter enforces field types, enums, and required keys at generation time. |
| JSON extraction | Strips markdown fences or extracts the outer `{...}` object if the model wraps JSON in prose. |
| Pydantic (`Claim`) | Trims text, normalizes stance/topic_key, bounds confidence to 0-1, validates citation shape. |
| Annotation cross-check | Ensures each citation URL was actually returned by the web-search layer. |
| Error sanitization | HTTP failures (401, 402, 429, etc.) are mapped to short, actionable messages instead of raw stack traces. |

Nothing from an unvalidated model response is shown as consensus. Partial or malformed payloads do not get a "best effort" display.

## Prompt design

**System prompt** tells each model it is one member of a trust council, must use web evidence, must pick a shared `topic_key`, return 3-5 short claims, and cite every claim.

**User prompt** is the user's question on the first pass. On a deepen round it becomes:

- the original question,
- the disputed topic to resolve,
- the first-round stances grouped by model,

so follow-up calls stay focused instead of re-answering the entire prompt.

Temperature is held low (`0.2`) to keep runs comparable across models.

## Fallback behavior

Two recovery paths exist; both are explicit in the UI and API events:

1. **JSON formatting retry.** If a model returns non-JSON once, the backend retries the same request one time before rejecting the model.

2. **Model fallback map.** `MODEL_FALLBACKS` can map a primary model to a backup (currently empty for the default pair). If the primary fails validation or the HTTP call errors, one attempt is made with the fallback. Both outcomes are recorded: the primary rejection reason plus either a validated fallback response or a second rejection.

Rejected models reduce the effective council size, which affects consensus scoring and can push topics into **Insufficient support** rather than **Strong consensus**.

## How consensus is scored

For each `topic_key`, claims are bucketed by `stance`. Stances are ranked by **stance weight**:

```
stance_weight = sum of (max confidence per model for that stance)
```

If one model returns multiple claims on the same topic with the same stance, only its highest confidence counts once.

From the winning stance:

| Field | Formula | Meaning |
|-------|---------|---------|
| `confidence` | `stance_weight / number of supporting models` | How sure the agreeing models are, on average. |
| `consensus_score` | `stance_weight / total expected models` | How much of the full council backs this stance (penalizes absent or rejected models). |

Scores are rounded to two decimal places. High-confidence dissent can block a partial-consensus label even when a bare majority of models agree on one side.

## The four outcome categories

Every validated topic lands in exactly one bucket:

### 1. Strong consensus

- **Condition:** exactly one stance across all models, and every expected model contributed a claim on that stance.
- **Meaning:** unanimous agreement with full council participation. Safest bucket to treat as a settled answer.
- **Example:** Model A and Model B both say `cash buffer` is `positive`.

### 2. Partial consensus

- **Condition:** multiple stances exist, but the winning stance has support from **more than half** of the expected models **and** its stance weight is **more than half** of the total weight across all stances.
- **Meaning:** a majority view exists, but dissent remains visible in `conflicting_stances`. The UI does not hide the minority.
- **Example:** Two models say `positive`, one says `neutral` with low weight.

### 3. Disagreement

- **Condition:** conflicting stances without a clear majority on both model count and confidence weight.
- **Meaning:** models materially conflict. The report shows each viewpoint with its own claim, confidence, supporting models, and citations. The UI offers **Deepen council: 1 round max** to re-check web evidence on that topic.
- **Example:** One model says liquidity risk is `positive`, another says `negative` with comparable confidence.

### 4. Insufficient support

- **Condition:** only one stance appears, but **not all** expected models contributed (a peer failed, was rejected, or simply did not address that topic).
- **Meaning:** there is no contradiction yet, but also not enough peer support to call it consensus. This is intentionally **not** labeled disagreement, because absent evidence is not the same as conflicting evidence.
- **Example:** Model A returns a claim on `gold income`; Model B failed validation or never spoke on that topic.

## Resolving insufficient support

Insufficient support is resolved with the same deepen machinery as disagreements, but scoped to the missing models:

1. The UI lists which models already support the topic and which are missing.
2. Clicking **Ask other model and re-evaluate** calls `POST /api/deepen` with:
   - the original prompt,
   - the topic and known stances,
   - `existing_claims` from the insufficient item (so prior validated work is preserved),
   - only the missing model IDs in `models`.
3. The backend merges `existing_claims` back into the council inputs, fetches the missing model(s), and re-runs aggregation.
4. If the new model agrees on the same stance, the topic can promote to **Strong consensus** (one eval case: Model A alone, then Model B joins on deepen).
5. The UI merges the updated topic back into the report without discarding unrelated sections.

Round cap is **1**; deepen does not loop indefinitely.

## Run locally

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace `sk-or-v1-replace-me` with a real OpenRouter key. Then run:

```bash
python3 -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

If `OPENROUTER_API_KEY` is missing or still has the placeholder value, the UI loads and shows a setup warning. API calls return a clear local error before contacting OpenRouter.

OpenRouter's web-search plugin can require account credits even when the selected models are free. If both model cards are rejected with a billing or credit message, the key is valid but the account needs credits for live search.

## Eval harness

The eval is deterministic and does not call OpenRouter.

```bash
python3 -m pytest -q
```

It measures **disagreement detection** and **citation correctness**, among other gates:

| Test area | What it proves |
|-----------|----------------|
| Unanimous agreement | Two models, same stance -> **Strong consensus** |
| Partial vs strong | Three models, two agree -> **Partial consensus**, not strong |
| High-confidence dissent | Majority on one side but strong minority -> **Disagreement**, not partial |
| Conflicting stances | Opposed claims on one topic -> **Disagreement** with per-viewpoint detail |
| One-sided topic | Single model spoke, two expected -> **Insufficient support**, not disagreement |
| Peer failure | One valid model, one rejected -> insufficient, not strong |
| Deepen merge | Existing claim + missing model on follow-up -> can reach strong consensus |
| Citation rejection | Empty URL, missing citation, or URL not in annotations -> validation error |
| Structured output shape | OpenRouter request includes strict JSON schema and `require_parameters` |
| JSON retry | Non-JSON first response triggers one retry before failure |
| Error sanitization | HTTP 401/402 mapped to readable messages |

Live search is nondeterministic, so the repeatable quality gate uses mocked model payloads in `tests/test_eval.py`.

## API surface

Intentionally small: no database, auth, persistence, queue, or frontend build step.

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Single-page HTML UI |
| `GET /api/config` | Model list, fallback map, API key state |
| `POST /api/council` | Run council, return report |
| `POST /api/council/stream` | Same, with NDJSON progress events |
| `POST /api/deepen` | One capped follow-up on a disputed or under-supported topic |

## AI-use disclosure

Codex drafted the initial FastAPI/Pydantic implementation, vanilla UI, README, and eval harness from the written plan. I hand-verified the model IDs against OpenRouter's public models API, kept the repo within the requested file budget, and checked the eval behavior locally with deterministic mocked outputs.
