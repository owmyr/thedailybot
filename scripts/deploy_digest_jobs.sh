#!/usr/bin/env bash
set -euo pipefail

action=${1:-}
mode=${2:-}
if [[ ! "$action" =~ ^(deploy|schedule)$ || ! "$mode" =~ ^(shadow|live)$ ]]; then
    echo "Usage: $0 {deploy|schedule} {shadow|live}" >&2
    exit 2
fi

: "${DIGEST_PROJECT:?Set DIGEST_PROJECT}"
: "${DIGEST_REGION:?Set DIGEST_REGION}"
scheduler_region=${DIGEST_SCHEDULER_REGION:-$DIGEST_REGION}
prefix="daily-digest-$mode"

dc() {
    gcloud --project="$DIGEST_PROJECT" "$@"
}

if [[ "$action" == "deploy" ]]; then
    : "${DIGEST_IMAGE:?Set DIGEST_IMAGE to a built image URI}"
    : "${DIGEST_RUNTIME_SA:?Set DIGEST_RUNTIME_SA to the runtime service account email}"
    : "${DIGEST_GEMINI_SECRET:?Set DIGEST_GEMINI_SECRET to secret-name:version}"
    : "${DIGEST_SENDER_SECRET:?Set DIGEST_SENDER_SECRET to secret-name:version}"
    : "${DIGEST_SMTP_SECRET:?Set DIGEST_SMTP_SECRET to secret-name:version}"

    if [[ "$mode" == "shadow" ]]; then
        : "${DIGEST_TEST_INBOX:?Set DIGEST_TEST_INBOX to a test email address}"
        if [[ "$DIGEST_TEST_INBOX" != *@*.* || "$DIGEST_TEST_INBOX" == *,* ]]; then
            echo "DIGEST_TEST_INBOX must be a single email address" >&2
            exit 2
        fi
        mode_args="--test-inbox,$DIGEST_TEST_INBOX"
    else
        mode_args="--live"
    fi

    deploy() {
        local phase=$1
        local timeout=$2
        shift 2
        dc run jobs deploy "$prefix-$phase" --region="$DIGEST_REGION" --image="$DIGEST_IMAGE" \
            --service-account="$DIGEST_RUNTIME_SA" --args="$phase,$mode_args" \
            --tasks=1 --max-retries=0 --task-timeout="$timeout" "$@"
    }

    common_env="FIRESTORE_PROJECT_ID=$DIGEST_PROJECT"
    deploy prep 28m \
        --set-env-vars="$common_env" \
        --set-secrets="GOOGLE_API_KEY=$DIGEST_GEMINI_SECRET"
    deploy send 30m --set-env-vars="$common_env" \
        --set-secrets="SENDER_EMAIL=$DIGEST_SENDER_SECRET,SENDER_PASSWORD=$DIGEST_SMTP_SECRET"
    deploy watchdog 5m --set-env-vars="$common_env"
    exit
fi

: "${DIGEST_INVOKER_SA:?Set DIGEST_INVOKER_SA to the scheduler invoker service account email}"
if [[ "$mode" == "live" ]]; then
    : "${DIGEST_GITHUB_REPO:?Set DIGEST_GITHUB_REPO to the owner/repository for the legacy workflow}"
    if [[ "$(gh variable get DAILY_BOT_CLOUD_ACTIVE --repo "$DIGEST_GITHUB_REPO")" != "true" ]]; then
        echo "Set the GitHub DAILY_BOT_CLOUD_ACTIVE variable before scheduling live jobs" >&2
        exit 2
    fi
fi

schedule() {
    local phase=$1
    local cron=$2
    local job="$prefix-$phase"
    local operation=create
    dc run jobs add-iam-policy-binding "$job" --region="$DIGEST_REGION" \
        --member="serviceAccount:$DIGEST_INVOKER_SA" --role=roles/run.invoker --quiet
    if dc scheduler jobs describe "$job" --location="$scheduler_region" >/dev/null 2>&1; then
        operation=update
    fi
    dc scheduler jobs "$operation" http "$job" --location="$scheduler_region" \
        --schedule="$cron" --time-zone=America/Sao_Paulo --http-method=POST \
        --uri="https://run.googleapis.com/v2/projects/$DIGEST_PROJECT/locations/$DIGEST_REGION/jobs/$job:run" \
        --oauth-service-account-email="$DIGEST_INVOKER_SA" --max-retry-attempts=2 \
        --max-retry-duration=5m --min-backoff=30s --quiet
}

schedule watchdog '30 10 * * *'
schedule prep '30 9 * * *'
schedule send '0 10 * * *'
