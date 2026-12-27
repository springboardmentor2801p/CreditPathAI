#!/usr/bin/env bash
# Deploys IMAGE to the EC2 instance through SSM. Needs AWS credentials, jq, and
# INSTANCE_ID, AWS_REGION and IMAGE in the environment. SITE_ADDRESS is optional.
set -euo pipefail
: "${INSTANCE_ID:?}" "${AWS_REGION:?}" "${IMAGE:?}"
SITE_ADDRESS="${SITE_ADDRESS:-:80}"
[[ "$SITE_ADDRESS" =~ ^[A-Za-z0-9.:-]+$ ]] || { echo "Invalid SITE_ADDRESS" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"

# tr strips CRLF in case the files were checked out on Windows
compose=$(tr -d '\r' < "$here/docker-compose.yml" | base64 | tr -d '\n')
caddyfile=$(tr -d '\r' < "$here/Caddyfile" | base64 | tr -d '\n')
registry="${IMAGE%%/*}"

# Runs on the instance. A release that never turns healthy is rolled back.
remote=$(cat <<REMOTE
set -eu
cloud-init status --wait >/dev/null
mkdir -p /opt/creditpath
cd /opt/creditpath
[ -f .env ] && cp .env .env.previous
echo $compose | base64 -d > docker-compose.yml
echo $caddyfile | base64 -d > Caddyfile
printf 'IMAGE=%s\nSITE_ADDRESS=%s\n' '$IMAGE' '$SITE_ADDRESS' > .env
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $registry
docker compose pull
if ! docker compose up -d --wait --wait-timeout 180 --force-recreate; then
  docker compose logs --tail 50
  if [ -f .env.previous ]; then
    cp .env.previous .env
    docker compose up -d --wait --force-recreate
  fi
  exit 1
fi
docker image prune -af
REMOTE
)

command_id=$(aws ssm send-command \
  --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --document-name AWS-RunShellScript \
  --parameters "$(jq -n --arg script "$remote" '{commands: [$script], executionTimeout: ["900"]}')" \
  --query Command.CommandId --output text)

for _ in $(seq 1 180); do
  sleep 5
  status=$(aws ssm get-command-invocation --region "$AWS_REGION" --command-id "$command_id" \
    --instance-id "$INSTANCE_ID" --query Status --output text 2>/dev/null || echo Pending)
  case "$status" in Pending|InProgress|Delayed) continue ;; *) break ;; esac
done

aws ssm get-command-invocation --region "$AWS_REGION" --command-id "$command_id" \
  --instance-id "$INSTANCE_ID" --query '[StandardOutputContent,StandardErrorContent]' --output text
echo "Deployment status: $status"
[ "$status" = Success ]
