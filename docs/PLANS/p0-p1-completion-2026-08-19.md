# Implementation Plan — P0+P1 Completion (2026-08-19)

This plan completes the remaining P1 fragility, duplication, dead-code,
deliverability, and App Check test work identified in
`docs/PLANS/fixes_2026-08-19.md`.

Execution is intentionally deferred. This document is a complete execution
plan only.

## Scope

Included:

- Centralize the failed-summary placeholder.
- Remove duplicated LLM and URL helper logic.
- Add concurrency locks to Gemini throttling and quota state.
- Delete confirmed dead code and its tests.
- Fix stale comments, prompts, and source-specific boilerplate handling.
- Complete SMTP batching, reconnect, authentication-abort, plain-text MIME,
  and CSS inlining work.
- Add per-source User-Agent overrides.
- Add Cloud Functions App Check tests.
- Document the App Check deployment action.

Excluded:

- Splitting `__main__.py` or `summarizer.py`.
- Moving BBC parsing into `sources/bbc.py`.
- Subscriber schema changes.
- Internationalized email chrome.
- Staging Firebase infrastructure.
- Dockerfile or dependency lockfile work.
- Signed unsubscribe tokens.
- Bounce/complaint suppression.
- Firebase Auth or Cloud Functions v2 migration.
- Firestore rules emulator tests.
- Test fixture consolidation.
- Script test coverage.

## Decisions

| Topic | Decision |
|---|---|
| SMTP scope | Include connection reuse per batch, reconnect-on-drop, authentication-failure abort, plain-text MIME, and CSS inlining. |
| CSS inlining | Add `premailer` as a runtime dependency. |
| App Check | Add server-side tests and documentation only. Do not modify the public client yet. |
| Dead code | Delete dead code and tests that exist only to exercise it. |
| Compatibility | Preserve existing public Python APIs unless the item explicitly removes unused code. |
| Verification | Every behavior change gets a regression test. |

## Current Baseline

The previous implementation phase established:

- 275 passing Python tests.
- Ruff clean and formatted.
- Strict mypy clean.
- Firestore rules wired through `firebase.json`.
- App Check verifier present in `functions/index.js`, but gated by
  `REQUIRE_APP_CHECK` and not yet tested.
- HTTP retries, argparse, registry settings plumbing, config validation,
  circuit-breaker fixes, and transactional summary append support.

## Phase A — Deduplication and Dead Code

### A.1 Centralize `FAILED_PLACEHOLDER`

**Files:**

- `src/daily_bot/models.py`
- `src/daily_bot/__main__.py`
- `src/daily_bot/summarizer.py`
- `tests/unit/test_summarizer.py`

**Problem:**

`"Summary generation failed."` is duplicated in `__main__.py` and four
locations in `summarizer.py`. A future change could break
`--retry-failed` matching.

**Change:**

1. Add this module-level constant to `models.py`:

   ```python
   FAILED_PLACEHOLDER = "Summary generation failed."
   ```

2. Import it in `__main__.py` and remove the local definition.
3. Import it in `summarizer.py`.
4. Replace every failed-summary literal in `summarizer.py` with the constant.

**Tests:**

- Add a summarization failure-path test asserting the returned summary uses
  `models.FAILED_PLACEHOLDER`.
- Search `src/daily_bot/` to confirm the literal exists only at the constant
  definition.

### A.2 Deduplicate `generate_many`

**Files:**

- `src/daily_bot/llm_client.py`
- `src/daily_bot/summarizer.py`
- `src/daily_bot/groq_client.py`
- New `tests/unit/test_llm_client.py`

**Problem:**

Gemini and Groq contain identical semaphore/gather implementations.

**Change:**

1. Add a shared async `generate_many(client, prompts, concurrency)` function
   to `llm_client.py`.
2. Keep each concrete client's `generate_many` method as a thin delegate.
3. Preserve result ordering and `None` values.
4. Preserve the existing behavior for empty prompt lists.

**Tests:**

- Add a focused test using a stub `LLMClient`.
- Keep the existing Gemini and Groq behavior tests unchanged.
- Confirm all existing ordering and failure tests pass.

### A.3 Deduplicate URL normalization

**Files:**

- `src/daily_bot/scraper.py`
- `src/daily_bot/sources/g1.py`
- `tests/unit/test_scraper.py`
- `tests/unit/test_g1_scraper.py`

**Problem:**

`_normalize_url` is duplicated between the generic scraper and G1 source.

**Change:**

1. Rename the shared scraper helper to `normalize_url`.
2. Update all scraper call sites.
3. Remove the G1 copy.
4. Import and use `normalize_url` in `g1.py`.

**Tests:**

- Keep existing URL normalization tests.
- Add a G1 test proving it uses the shared behavior.

### A.4 Delete dead code and obsolete files

**Files to inspect and change:**

- `src/daily_bot/sources/base.py`
- `src/daily_bot/summarizer.py`
- `src/daily_bot/models.py`
- `src/daily_bot/scraper.py`
- `tests/unit/test_sources.py`
- `tests/unit/test_g1_scraper.py`
- `tests/unit/test_summarizer.py`
- `tests/unit/test_scraper.py`
- Root `requirements.txt`
- `stubs/google/generativeai.pyi`
- `.vscode/settings.json`

**Delete:**

1. `NewsSourceProtocol` and now-unused `Protocol`/`runtime_checkable` imports.
2. `_build_category_prompt` and `_validate_category`.
3. `EmailSendResult`, because no production code persists or consumes it.
4. `scrape_many`, after confirming there are no production callers.
5. Root `requirements.txt`, because it is unpinned, drifts from
   `pyproject.toml`, and omits Groq.
6. `stubs/google/generativeai.pyi`, because it targets the deprecated SDK.

**Update:**

- Replace tests that only check `NewsSourceProtocol` with direct
  `NewsSource` checks where useful.
- Delete tests that only exercise removed category prompt/validator code.
- Delete the `scrape_many` test with the function.
- Remove Windows-specific Python paths and the obsolete stub path from
  `.vscode/settings.json`.

**Tests:**

- Run the complete suite.
- Confirm coverage does not fall materially after deleting uncalled code.
- Grep `src/`, `tests/`, and `scripts/` for removed symbols.

### A.5 Fix stale model/provider documentation

**Files:**

- `src/daily_bot/groq_client.py`
- `src/daily_bot/config.py`

**Change:**

Replace stale `Llama 3.1 70B` references with the actual default model
description, `Llama 3.3 70B`.

**Tests:**

No dedicated test required. Mypy and existing provider tests remain required.

## Phase B — Comments, Boilerplate, and Prompts

### B.1 Fix stale `__main__.py` comments

**File:** `src/daily_bot/__main__.py`

**Change:**

1. Fix or remove the retry comment that cites the wrong line and claims image
   behavior is mirrored when it is not.
2. Fix or remove the comment claiming a Firestore write only occurs when
   there are no new articles.
3. Describe the current `append_summary_transactional` behavior accurately.

**Tests:**

No dedicated test required; run the full suite.

### B.2 Fix scraper section docstring

**File:** `src/daily_bot/scraper.py`

**Change:**

Remove the nonexistent `_normalize_section` reference. Explain that raw
section metadata is consumed by the classifier.

**Tests:**

No dedicated test required.

### B.3 Make boilerplate filtering source-aware

**Files:**

- `src/daily_bot/summarizer.py`
- `src/daily_bot/sources/bbc.py`
- `src/daily_bot/__main__.py`
- `tests/unit/test_summarizer.py`
- Relevant pipeline tests

**Problem:**

`clean_article_text` strips BBC-specific phrases from all sources.

**Change:**

1. Add an optional `boilerplate: list[str] | None = None` parameter to
   `clean_article_text`.
2. Keep generic timestamp and duplicate handling independent.
3. Add BBC filters to `BBCSource`, for example:

   ```python
   BOILERPLATE_FILTERS = ("Follow BBC", "Related Topics")
   ```

4. Thread the source filters into normal and retry summarization paths.
5. Ensure G1 has no BBC filters.

**Tests:**

- Add a direct custom-boilerplate test.
- Confirm BBC text still strips its known boilerplate.
- Confirm G1 text containing `Follow BBC` is not stripped unless explicitly
  configured.
- Confirm retry mode receives the same filters as normal mode.

### B.4 Make prompts source-agnostic

**File:** `src/daily_bot/summarizer.py`

**Change:**

Replace:

- `BBC-style news summarizer` with `news summarizer`.
- `BBC News article` with `the provided article`.

Apply this to chunk, final, fallback, and any surviving prompt builders.

**Tests:**

- Existing prompt tests must pass.
- Add assertions that generated prompts do not contain stale BBC branding.

## Phase C — Gemini Concurrency Safety

### C.1 Lock throttle and quota state

**File:** `src/daily_bot/summarizer.py`

**Problem:**

Concurrent `generate()` calls race on `_last_call_at` and quota latch fields.
The current `summarize_concurrency=1` default masks the issue.

**Change:**

1. Add `self._throttle_lock = asyncio.Lock()`.
2. Add `self._quota_lock = asyncio.Lock()`.
3. Protect the full throttle read/sleep/write sequence with the throttle lock.
4. Protect quota latch check, expiry, reset, and set operations with the quota
   lock.
5. Preserve the existing time-based latch expiry.
6. Update the configuration description to state that concurrency is now safe,
   while still respecting provider rate limits.

**Important implementation detail:**

Do not hold the quota lock across the network request. Do not allow a second
request to bypass the throttle while the first request is sleeping.

**Tests:**

- Spawn multiple concurrent `generate()` calls with a small test interval.
- Record call timestamps and assert spacing is respected.
- Test concurrent quota latch reads/writes.
- Preserve existing quota-latch and retry tests.

## Phase D — SMTP and Email Deliverability

This is the highest-risk phase. Keep it isolated in one PR and avoid changing
the external dispatch result contract.

### D.1 Reuse SMTP connections per batch

**Files:**

- `src/daily_bot/emailer.py`
- `tests/unit/test_emailer.py`
- Relevant integration tests

**Problem:**

Each recipient currently creates a new SSL connection and logs in again.

**Change:**

1. Add a private `_open_smtp(settings)` helper.
2. Open one connection per configured batch.
3. Authenticate once per batch.
4. Send all recipients in that batch through the connection.
5. Close the connection in `finally`.
6. Preserve the existing batch delay.

**Tests:**

- Five recipients with batch size 10 create exactly one SMTP connection.
- Five recipients with batch size 2 create three connections.
- Existing successful and partial-failure behavior remains intact.

### D.2 Abort on authentication failure

**File:** `src/daily_bot/emailer.py`

**Change:**

1. Treat `SMTPAuthenticationError` as a dispatch-level failure, not a
   recipient-level failure.
2. Stop opening further connections or attempting further recipients.
3. Record failed results for the affected batch if the existing result
   contract requires it.
4. Propagate a private dispatch exception or return a clearly documented
   failure result; do not silently continue against a locked account.

**Tests:**

- Authentication failure on the first batch prevents later batch connections.
- Failure logging remains safe and does not crash the pipeline unexpectedly.

### D.3 Reconnect after connection drops

**File:** `src/daily_bot/emailer.py`

**Change:**

1. Catch `SMTPServerDisconnected` during a send.
2. Close the stale connection if possible.
3. Open and authenticate a replacement connection.
4. Retry the interrupted recipient once.
5. Mark the recipient failed if the retry also fails.

**Tests:**

- Simulate a connection drop mid-batch.
- Assert reconnection occurs.
- Assert the interrupted recipient is attempted again once.
- Assert later recipients continue.

### D.4 Add a plain-text MIME part

**Files:**

- `src/daily_bot/emailer.py`
- `tests/unit/test_emailer.py`

**Change:**

1. Add `render_email_text(summaries)`.
2. Include title, summary, and URL for each article.
3. Update `_build_message` to attach `MIMEText(text, "plain")` before the
   HTML part.
4. Keep the current HTML rendering unchanged apart from URL safety and CSS
   transformation.

**Tests:**

Parse the generated MIME message and assert both `text/plain` and `text/html`
parts exist.

### D.5 Inline CSS with `premailer`

**Files:**

- `pyproject.toml`
- `src/daily_bot/emailer.py`
- `tests/unit/test_emailer.py`

**Change:**

1. Add `premailer>=3.10` to runtime dependencies.
2. Run `premailer.transform()` on rendered email HTML.
3. Keep Jinja autoescaping enabled.
4. Verify the dependency installs successfully in the project environment.

**Tests:**

- Rendered email contains inline `style=` attributes.
- Rendered email does not contain the original `<style>` block.
- Existing XSS and source badge tests continue to pass.

## Phase E — Per-Source User-Agent Overrides

### E.1 Add the source hook

**Files:**

- `src/daily_bot/sources/base.py`
- `src/daily_bot/scraper.py`
- `src/daily_bot/__main__.py`

**Change:**

1. Add a default `NewsSource.user_agent` property returning `None`.
2. Extend `_build_client(settings, user_agent=None)`.
3. Use the override when supplied, otherwise use
   `DEFAULT_USER_AGENT`.
4. Pass the relevant source override at the HTTP client construction site.
5. Preserve the current Chrome 126 default.

**Tests:**

- Default client uses `DEFAULT_USER_AGENT`.
- A source override appears in the client headers.
- Existing source and pipeline tests pass.

## Phase F — Cloud Functions App Check Tests

### F.1 Add `functions/index.test.js`

**Files:**

- New `functions/index.test.js`
- `functions/package.json`
- Potentially `functions/.eslintrc.js`

**Current behavior:**

`REQUIRE_APP_CHECK` is false unless explicitly enabled. The verifier exists
but is untested. The public site does not currently attach a token.

**Change:**

1. Add a Node test script using the built-in `node:test` runner or the
   supported `firebase-functions-test` invocation pattern.
2. Mock Firebase Admin Firestore and App Check behavior.
3. Keep tests isolated from production credentials.
4. Ensure environment state is reset between tests.

**Required tests:**

- `addSubscriber` rejects missing App Check when
  `REQUIRE_APP_CHECK=true`.
- `addSubscriber` rejects invalid App Check tokens.
- `addSubscriber` accepts valid App Check tokens.
- `unsubscribeUser` rejects missing App Check when enforcement is enabled.
- `latestNews` remains public and does not require App Check.
- Duplicate subscriber creation returns `409`.
- Invalid email input returns `400`.
- Disallowed CORS origins are not reflected.
- URL/image fields are escaped in `latestNews` responses.
- Geolocation uses the HTTPS country endpoint and degrades safely on failure.

### F.2 Document App Check deployment

**Files:**

- `README.md`
- `AGENTS.md`

**Change:**

Add a deployment checklist explaining:

1. Register the production web app with Firebase App Check.
2. Configure the reCAPTCHA provider/site key.
3. Update the public site to obtain an App Check token and attach
   `X-Firebase-AppCheck` to subscription/unsubscribe POST requests.
4. Set `REQUIRE_APP_CHECK=true` in the Functions environment.
5. Deploy Functions after the client is ready.
6. Verify missing-token requests return `401`.

Do not enable enforcement in this phase because the public client still lacks
the site-specific Firebase App Check configuration.

## Sequencing

```text
A.1-A.5  Deduplication/dead code/docstrings
   |
   +--> B.1-B.4  Comments, boilerplate, prompts
   |
   +--> C.1      Gemini lock safety
   |
   +--> E.1      User-Agent override
   |
   +--> D.1-D.5  SMTP overhaul, isolated review
   |
   +--> F.1-F.2  Cloud Functions tests/documentation
```

Recommended order:

1. A.1-A.3: low-risk deduplication.
2. A.4-A.5: dead code and documentation cleanup.
3. B.1-B.4: prompt and source-cleaning behavior.
4. C.1: concurrency lock regression tests.
5. E.1: User-Agent hook.
6. D.1-D.5: SMTP/email deliverability overhaul.
7. F.1-F.2: Cloud Functions tests and App Check runbook.

## PR Breakdown

Recommended 8-PR sequence:

1. Placeholder and helper deduplication.
2. Dead-code and obsolete-file cleanup.
3. Comments, boilerplate, and prompt cleanup.
4. Gemini throttle/quota locking.
5. Per-source User-Agent override.
6. SMTP connection/retry/deliverability changes.
7. Cloud Functions tests.
8. App Check deployment documentation.

Keep SMTP isolated because it changes connection lifecycle and MIME output.

## Verification

Run after each PR:

```bash
pytest
ruff check src/daily_bot/ tests/
ruff format --check src/daily_bot/ tests/
mypy src/daily_bot/
node --check functions/index.js
git diff --check
```

Run after the complete phase:

```bash
cd functions && npm test
```

Final acceptance criteria:

- All Python tests pass.
- Coverage remains at or above the current baseline unless deleted dead code
  causes a documented decrease.
- Ruff and strict mypy remain clean.
- SMTP tests prove batching, reconnect, auth-abort, and MIME behavior.
- App Check tests prove enforcement when explicitly enabled.
- No application deployment is performed as part of this implementation
  phase.

## Follow-up After This Phase

The next architectural/product phase should address, in order:

1. Consolidate duplicated test fixtures.
2. Split `summarizer.py` into client, prompts, text utilities, and classifier.
3. Split `__main__.py` into pipeline stages while preserving test seams.
4. Move BBC selectors and metadata parsing into source-owned modules.
5. Add the subscriber schema fields with read-time defaults.
6. Add i18n email chrome.
7. Add signed unsubscribe tokens and bounce suppression.
8. Establish staging Firebase infrastructure and rules emulator tests.
