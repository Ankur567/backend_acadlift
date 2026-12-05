#!/usr/bin/env bash
# Provision Cognito User Pool + RDS Postgres (dev public, prod private) for AcadLift.
# Usage: AWS_PROFILE=bsm-cognito ./scripts/provision_auth_infra.sh
set -euo pipefail

PROFILE="${AWS_PROFILE:-bsm-cognito}"
REGION="${AWS_REGION:-ap-south-1}"
ACCOUNT_ID="$(aws sts get-caller-identity --profile "$PROFILE" --query Account --output text)"
MY_IP="$(curl -s https://checkip.amazonaws.com | tr -d '[:space:]')"
OUT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_FILE="${OUT_DIR}/.env.auth.generated"
DB_PASSWORD="$(openssl rand -base64 24 | tr -d '/+=' | cut -c1-24)Aa1"

echo "==> Account=$ACCOUNT_ID Region=$REGION MyIP=$MY_IP"

export AWS_PROFILE="$PROFILE" AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"

# ---- VPC ----
DEFAULT_VPC="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text 2>/dev/null || true)"
if [[ -z "$DEFAULT_VPC" || "$DEFAULT_VPC" == "None" ]]; then
  echo "==> Creating default VPC"
  DEFAULT_VPC="$(aws ec2 create-default-vpc --query 'Vpc.VpcId' --output text)"
  # Wait for subnets to appear
  sleep 5
fi
echo "VPC=$DEFAULT_VPC"

SUBNETS="$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$DEFAULT_VPC" --query 'Subnets[].SubnetId' --output text)"
SUBNET_ARR=($SUBNETS)
if [[ ${#SUBNET_ARR[@]} -lt 2 ]]; then
  echo "Need at least 2 subnets in $DEFAULT_VPC; got: $SUBNETS" >&2
  exit 1
fi
echo "Subnets=${SUBNET_ARR[*]}"

# ---- Security groups ----
ensure_sg() {
  local name="$1" desc="$2"
  local id
  id="$(aws ec2 describe-security-groups \
    --filters Name=vpc-id,Values="$DEFAULT_VPC" Name=group-name,Values="$name" \
    --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)"
  if [[ -z "$id" || "$id" == "None" ]]; then
    id="$(aws ec2 create-security-group \
      --group-name "$name" \
      --description "$desc" \
      --vpc-id "$DEFAULT_VPC" \
      --query GroupId --output text)"
  fi
  echo "$id"
}

DEV_SG="$(ensure_sg acadlift-rds-dev "AcadLift RDS dev (Postgres from developer IP)")"
PROD_SG="$(ensure_sg acadlift-rds-prod "AcadLift RDS prod (Postgres VPC only)")"
echo "DEV_SG=$DEV_SG PROD_SG=$PROD_SG"

# Allow 5432 from MY_IP on dev (idempotent: ignore Duplicate)
aws ec2 authorize-security-group-ingress \
  --group-id "$DEV_SG" \
  --protocol tcp --port 5432 \
  --cidr "${MY_IP}/32" 2>/dev/null || true

# Prod: no public ingress (app in VPC later). Allow self for completeness.
aws ec2 authorize-security-group-ingress \
  --group-id "$PROD_SG" \
  --protocol tcp --port 5432 \
  --source-group "$PROD_SG" 2>/dev/null || true

# ---- DB subnet group ----
SUBNET_GROUP="acadlift-default"
if ! aws rds describe-db-subnet-groups --db-subnet-group-name "$SUBNET_GROUP" &>/dev/null; then
  echo "==> Creating DB subnet group"
  aws rds create-db-subnet-group \
    --db-subnet-group-name "$SUBNET_GROUP" \
    --db-subnet-group-description "AcadLift default VPC subnets" \
    --subnet-ids "${SUBNET_ARR[@]}" >/dev/null
fi

# ---- Cognito IAM role for SMS (optional; email works without) ----
ROLE_NAME="AcadLiftCognitoSMSRole"
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}"
if ! aws iam get-role --role-name "$ROLE_NAME" &>/dev/null; then
  echo "==> Creating Cognito SMS IAM role"
  cat > /tmp/acadlift-cognito-trust.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": { "Service": "cognito-idp.amazonaws.com" },
    "Action": "sts:AssumeRole",
    "Condition": {
      "StringEquals": { "sts:ExternalId": "acadlift-cognito-sms" }
    }
  }]
}
EOF
  aws iam create-role \
    --role-name "$ROLE_NAME" \
    --assume-role-policy-document file:///tmp/acadlift-cognito-trust.json >/dev/null
  cat > /tmp/acadlift-cognito-sms-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["sns:Publish"],
    "Resource": ["*"]
  }]
}
EOF
  aws iam put-role-policy \
    --role-name "$ROLE_NAME" \
    --policy-name CognitoSNSPublish \
    --policy-document file:///tmp/acadlift-cognito-sms-policy.json
  sleep 8
fi

# ---- Cognito User Pools (separate for local/dev vs prod) ----
# Returns "POOL_ID CLIENT_ID" for a given pool name.
ensure_cognito_pool() {
  local pool_name="$1"
  local client_name="acadlift-web"
  local pool_id client_id

  pool_id="$(aws cognito-idp list-user-pools --max-results 60 \
    --query "UserPools[?Name=='${pool_name}'].Id | [0]" --output text)"
  if [[ -n "$pool_id" && "$pool_id" != "None" ]]; then
    echo "==> Reusing Cognito pool ${pool_name} ($pool_id)" >&2
  else
    echo "==> Creating Cognito user pool ${pool_name}" >&2
    pool_id="$(aws cognito-idp create-user-pool \
      --pool-name "$pool_name" \
      --policies "PasswordPolicy={MinimumLength=8,RequireUppercase=true,RequireLowercase=true,RequireNumbers=true,RequireSymbols=false}" \
      --auto-verified-attributes email phone_number \
      --username-attributes email phone_number \
      --username-configuration "CaseSensitive=false" \
      --schema \
        Name=email,Required=false,Mutable=true \
        Name=phone_number,Required=false,Mutable=true \
        Name=name,Required=false,Mutable=true \
      --mfa-configuration OFF \
      --account-recovery-setting "RecoveryMechanisms=[{Priority=1,Name=verified_email},{Priority=2,Name=verified_phone_number}]" \
      --sms-configuration "SnsCallerArn=${ROLE_ARN},ExternalId=acadlift-cognito-sms,SnsRegion=${REGION}" \
      --query 'UserPool.Id' --output text)"
  fi

  client_id="$(aws cognito-idp list-user-pool-clients --user-pool-id "$pool_id" \
    --query "UserPoolClients[?ClientName=='${client_name}'].ClientId | [0]" --output text)"
  if [[ -n "$client_id" && "$client_id" != "None" ]]; then
    echo "==> Reusing app client ${client_name} on ${pool_name} ($client_id)" >&2
  else
    echo "==> Creating app client ${client_name} on ${pool_name}" >&2
    client_id="$(aws cognito-idp create-user-pool-client \
      --user-pool-id "$pool_id" \
      --client-name "$client_name" \
      --no-generate-secret \
      --explicit-auth-flows ALLOW_USER_PASSWORD_AUTH ALLOW_USER_SRP_AUTH ALLOW_REFRESH_TOKEN_AUTH \
      --prevent-user-existence-errors ENABLED \
      --enable-token-revocation \
      --query 'UserPoolClient.ClientId' --output text)"
  fi

  echo "$pool_id $client_id"
}

read -r POOL_ID_DEV CLIENT_ID_DEV < <(ensure_cognito_pool "acadlift")
read -r POOL_ID_PROD CLIENT_ID_PROD < <(ensure_cognito_pool "acadlift-prod")
# Local/backend default = dev pool
POOL_ID="$POOL_ID_DEV"
CLIENT_ID="$CLIENT_ID_DEV"
echo "DEV_POOL_ID=$POOL_ID_DEV DEV_CLIENT_ID=$CLIENT_ID_DEV"
echo "PROD_POOL_ID=$POOL_ID_PROD PROD_CLIENT_ID=$CLIENT_ID_PROD"

# ---- RDS instances ----
create_rds() {
  local id="$1" public="$2" sg="$3"
  if aws rds describe-db-instances --db-instance-identifier "$id" &>/dev/null; then
    echo "==> RDS $id already exists"
    return 0
  fi
  echo "==> Creating RDS $id (publicly-accessible=$public)"
  local args=(
    --db-instance-identifier "$id"
    --db-instance-class db.t4g.micro
    --engine postgres
    --engine-version 16.15
    --master-username acadlift
    --master-user-password "$DB_PASSWORD"
    --allocated-storage 20
    --storage-type gp3
    --db-name acadlift
    --vpc-security-group-ids "$sg"
    --db-subnet-group-name "$SUBNET_GROUP"
    --backup-retention-period 1
    --no-multi-az
    --publicly-accessible
    --storage-encrypted
  )
  if [[ "$public" == "false" ]]; then
    args=(
      --db-instance-identifier "$id"
      --db-instance-class db.t4g.micro
      --engine postgres
      --engine-version 16.15
      --master-username acadlift
      --master-user-password "$DB_PASSWORD"
      --allocated-storage 20
      --storage-type gp3
      --db-name acadlift
      --vpc-security-group-ids "$sg"
      --db-subnet-group-name "$SUBNET_GROUP"
      --backup-retention-period 7
      --no-multi-az
      --no-publicly-accessible
      --storage-encrypted
    )
  fi
  aws rds create-db-instance "${args[@]}" >/dev/null
}

create_rds acadlift-dev true "$DEV_SG"
create_rds acadlift-prod false "$PROD_SG"

echo "==> Waiting for acadlift-dev to become available (this can take ~10 minutes)..."
aws rds wait db-instance-available --db-instance-identifier acadlift-dev
DEV_HOST="$(aws rds describe-db-instances --db-instance-identifier acadlift-dev \
  --query 'DBInstances[0].Endpoint.Address' --output text)"
echo "DEV_HOST=$DEV_HOST"

# Prod may still be creating; don't block forever if we only need dev for local work
PROD_STATUS="$(aws rds describe-db-instances --db-instance-identifier acadlift-prod \
  --query 'DBInstances[0].DBInstanceStatus' --output text 2>/dev/null || echo creating)"
PROD_HOST=""
if [[ "$PROD_STATUS" == "available" ]]; then
  PROD_HOST="$(aws rds describe-db-instances --db-instance-identifier acadlift-prod \
    --query 'DBInstances[0].Endpoint.Address' --output text)"
fi

{
  echo "# Generated by scripts/provision_auth_infra.sh — $(date -u +%Y-%m-%dT%H:%MZ)"
  echo "COGNITO_REGION=$REGION"
  echo "# Local / dev Cognito (use these in backend/.env + frontend/.env.local)"
  echo "COGNITO_USER_POOL_ID=$POOL_ID_DEV"
  echo "COGNITO_APP_CLIENT_ID=$CLIENT_ID_DEV"
  echo "COGNITO_USER_POOL_ID_DEV=$POOL_ID_DEV"
  echo "COGNITO_APP_CLIENT_ID_DEV=$CLIENT_ID_DEV"
  echo "# Production Cognito (set on prod frontend + backend hosts only)"
  echo "COGNITO_USER_POOL_ID_PROD=$POOL_ID_PROD"
  echo "COGNITO_APP_CLIENT_ID_PROD=$CLIENT_ID_PROD"
  echo "NEXT_PUBLIC_COGNITO_USER_POOL_ID_PROD=$POOL_ID_PROD"
  echo "NEXT_PUBLIC_COGNITO_CLIENT_ID_PROD=$CLIENT_ID_PROD"
  echo "DATABASE_URL=postgresql+psycopg://acadlift:${DB_PASSWORD}@${DEV_HOST}:5432/acadlift"
  echo "DATABASE_URL_DEV=postgresql+psycopg://acadlift:${DB_PASSWORD}@${DEV_HOST}:5432/acadlift"
  if [[ -n "$PROD_HOST" && "$PROD_HOST" != "None" ]]; then
    echo "DATABASE_URL_PROD=postgresql+psycopg://acadlift:${DB_PASSWORD}@${PROD_HOST}:5432/acadlift"
  else
    echo "# DATABASE_URL_PROD=postgresql+psycopg://acadlift:${DB_PASSWORD}@<prod-endpoint>:5432/acadlift"
    echo "# Prod RDS status: $PROD_STATUS — re-run describe when available"
  fi
  echo "RDS_MASTER_PASSWORD=$DB_PASSWORD"
} > "$OUT_FILE"
chmod 600 "$OUT_FILE"

echo ""
echo "==> Wrote $OUT_FILE"
echo "Local: merge COGNITO_* (dev) + DATABASE_URL into backend/.env and NEXT_PUBLIC_* into frontend/.env.local"
echo "Prod host: set COGNITO_USER_POOL_ID / COGNITO_APP_CLIENT_ID (backend) and NEXT_PUBLIC_COGNITO_* (frontend) to the *_PROD values"
cat "$OUT_FILE"
