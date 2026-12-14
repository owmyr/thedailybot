# Scheduled digest delivery

The delivery target is Gmail’s final SMTP acceptance from 10:00 to 10:30 a.m. in
`America/Sao_Paulo`. Use a test inbox to measure the additional time to inbox
arrival.

| Command | Local time | Cloud Run task timeout |
| --- | --- | --- |
| `prep` | 09:30 to 09:55 | 28 minutes |
| `send` | 10:00 to 10:30 | 30 minutes |
| `watchdog` | 10:30 | 5 minutes |

Cloud Run task retries are disabled. Cloud Scheduler can retry a failed trigger
for up to five minutes. The application enforces the local time windows if a
job starts late.

Preparation saves usable stories as they finish in `scheduledSummaries`.
Scheduled preparation defaults to BBC and G1, a 90-second Gemini request
timeout, and two overload retries before failover. These defaults can be
adjusted with `SOURCES`, `GEMINI_REQUEST_TIMEOUT_SECONDS`, and
`GEMINI_BUSY_RETRIES`.

The first send invocation freezes the articles and source preferences for the
edition. A partial digest names any missing selected sources. Recipients with
zero usable stories are recorded as skipped. Live delivery also publishes the
edition to the existing website preview collections.

The `dailyDigestRuns` collection contains the frozen editions and per-recipient
delivery records. Shadow and live use distinct Firestore document keys. A
transaction grants one attempt per recipient at a time. Expired attempts can
be reclaimed until an attempt is recorded as about to transmit SMTP data.
After that point, an unknown outcome is quarantined for review. A recorded
acceptance is final for that edition, including for partial digests.

## Set up the shadow run

1. Enable Cloud Run, Artifact Registry, Cloud Build, Cloud Scheduler, Secret
   Manager, and Cloud Monitoring in the Firebase project. Use the existing
   Firestore database. Give the Cloud Run runtime identity
   `roles/datastore.user` and grant it Secret Manager access on the three
   secrets it uses. Use a second service account for Scheduler to invoke the
   jobs. The deployment script binds this account to the three jobs when
   scheduling them. The deployer needs permission to attach both identities.
2. Build the image using the repository Dockerfile. Use an existing Docker
   repository in Artifact Registry and a new tag or immutable digest for each
   release. Set the following in your deployment shell. The secret variables
   reference Secret Manager versions.

   ```bash
   export DIGEST_PROJECT=news-summary-3baaa
   export DIGEST_REGION=us-central1
   export DIGEST_IMAGE='us-central1-docker.pkg.dev/news-summary-3baaa/REPOSITORY/daily-bot:REVISION'
   export DIGEST_RUNTIME_SA='RUNTIME_ACCOUNT@news-summary-3baaa.iam.gserviceaccount.com'
   export DIGEST_INVOKER_SA='SCHEDULER_ACCOUNT@news-summary-3baaa.iam.gserviceaccount.com'
   export DIGEST_GEMINI_SECRET='daily-bot-shadow-gemini-key:1'
   export DIGEST_SENDER_SECRET='daily-bot-sender-address:1'
   export DIGEST_SMTP_SECRET='daily-bot-smtp-password:1'
   export DIGEST_TEST_INBOX='controlled-test-inbox@example.com'

   gcloud builds submit --project="$DIGEST_PROJECT" --tag="$DIGEST_IMAGE" .
   scripts/deploy_digest_jobs.sh deploy shadow
   scripts/deploy_digest_jobs.sh schedule shadow
   ```

   The example region is configurable. Set `DIGEST_SCHEDULER_REGION` if the
   Scheduler location differs. A separate Gemini credential for shadow avoids
   competing with production for quota when it belongs to a separate quota
   project. Each shadow edition sends only to the specified inbox and uses
   isolated staging, delivery records, and preview behavior.

3. Create and verify a Cloud Monitoring notification channel independent of
   the bot’s Gmail credentials. Install the policy once, replacing
   `CHANNEL_RESOURCE_ID` with the channel resource ID. The watchdog checks
   for a missing send invocation, unaccepted recipients, and late acceptance.
   The policy also listens for scheduler trigger errors.

   ```bash
   gcloud alpha monitoring policies create --project="$DIGEST_PROJECT" \
     --policy-from-file=docs/digest-alert-policy.json \
     --notification-channels="projects/$DIGEST_PROJECT/notificationChannels/CHANNEL_RESOURCE_ID"
   ```

4. For seven days, compare Cloud Run job start, final SMTP acceptance, inbox
   arrival, and source coverage. Inspect each `digest_watchdog` report and the
   corresponding shadow edition in Firestore. In shadow, verify that invoking
   send twice inside the window produces one email and that forcing a prep
   timeout retains completed stories. Confirm an unhealthy watchdog report
   reaches the notification channel.

## Cut over and recover

Deploy live jobs with `scripts/deploy_digest_jobs.sh deploy live` using the
production secret references. After the shadow checks pass, pause the shadow
schedules. Between editions, confirm that no legacy digest execution is
queued or running. Set the GitHub repository variable
`DAILY_BOT_CLOUD_ACTIVE` to `true` and then schedule the live jobs.

```bash
export DIGEST_GITHUB_REPO=owmyr/thedailybot
gh variable set DAILY_BOT_CLOUD_ACTIVE --repo "$DIGEST_GITHUB_REPO" --body true
scripts/deploy_digest_jobs.sh schedule live
```

With the variable set, GitHub’s scheduled job skips dispatch. The GitHub manual
`full` mode runs scheduled delivery against the same Firestore records, within
the 10:00 to 10:30 window. The `retry-failed` mode resumes preparation during
the 09:30 to 09:55 window. The direct recovery command is
`python -m daily_bot.scheduled send --live`. It can also take `--to EMAIL` to
target a recipient in the frozen edition. For local commands, set
`FIRESTORE_PROJECT_ID` with Application Default Credentials, or use the
existing `FIREBASE_CREDENTIALS` environment variable.

Check ambiguous delivery outcomes against mail logs before any manual recovery
outside the scheduled sender. To roll back, pause the three live schedules and
let current executions finish. Re-enable the legacy workflow starting with the
next edition so its full send cannot overlap an edition already sent by Cloud Run.
