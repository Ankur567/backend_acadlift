#!/usr/bin/env bash
# Nightly Postgres backup: pg_dump from the acadlift-postgres container -> S3.
#
# Cron (crontab -e on the Lightsail host, server clock is UTC; 21:00 UTC = 02:30 IST):
#   0 21 * * * /home/ec2-user/acadlift-backend/scripts/backup_db.sh >> /home/ec2-user/backup_db.log 2>&1
#
# Restore (into an empty acadlift DB):
#   aws s3 cp s3://acad-lift-repo/db-backups/acadlift-YYYY-MM-DD.dump /tmp/r.dump && \
#   docker cp /tmp/r.dump acadlift-postgres:/tmp/r.dump && \
#   docker exec acadlift-postgres pg_restore --clean --if-exists --no-owner --no-acl -U acadlift -d acadlift /tmp/r.dump
#
# Objects under db-backups/ expire after 30 days via an S3 lifecycle rule.
set -euo pipefail

CONTAINER="${PG_CONTAINER:-acadlift-postgres}"
BUCKET="${S3_BUCKET:-acad-lift-repo}"
PREFIX="${BACKUP_PREFIX:-db-backups}"
export AWS_PROFILE="${AWS_PROFILE:-bsm-cognito}"
export AWS_REGION="${AWS_REGION:-ap-south-1}"

STAMP="$(date -u +%Y-%m-%d)"
TMP="$(mktemp /tmp/acadlift-XXXXXX.dump)"
trap 'rm -f "$TMP"' EXIT

docker exec "$CONTAINER" pg_dump -Fc --no-owner --no-acl -U acadlift -d acadlift > "$TMP"
aws s3 cp "$TMP" "s3://${BUCKET}/${PREFIX}/acadlift-${STAMP}.dump" --only-show-errors

echo "$(date -u +%FT%TZ) backup ok: s3://${BUCKET}/${PREFIX}/acadlift-${STAMP}.dump ($(stat -c %s "$TMP") bytes)"
