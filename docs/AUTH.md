# AcadLift authentication

## Stack

- **AuthN:** AWS Cognito User Pools — email **or** phone + password  
  - **Local / dev:** `acadlift`  
  - **Production:** `acadlift-prod` (separate pool — users do not collide with local)
- **AuthZ + profiles:** Amazon RDS Postgres — roles and teacher/student profile data (not Cognito groups)

## Provisioned resources (ap-south-1, profile `bsm-cognito`)

| Resource | Name / id |
|----------|-----------|
| Cognito pool (dev/local) | `acadlift` |
| Cognito pool (prod) | `acadlift-prod` |
| App client (each pool) | `acadlift-web` (public, no secret) |
| RDS dev | `acadlift-dev` (public, SG locked to developer IP) |
| RDS prod | `acadlift-prod` (private / VPC only) |

Re-run / create: `AWS_PROFILE=bsm-cognito ./scripts/provision_auth_infra.sh`  
Outputs land in `backend/.env.auth.generated` (gitignored).

## Local env

**backend/.env** — use the **dev** Cognito pool

```
COGNITO_REGION=ap-south-1
COGNITO_USER_POOL_ID=…          # from COGNITO_USER_POOL_ID_DEV
COGNITO_APP_CLIENT_ID=…         # from COGNITO_APP_CLIENT_ID_DEV
DATABASE_URL=postgresql+psycopg://acadlift:…@acadlift-dev.…:5432/acadlift
```

**frontend/.env.local** — same **dev** pool

```
NEXT_PUBLIC_COGNITO_USER_POOL_ID=…
NEXT_PUBLIC_COGNITO_CLIENT_ID=…
NEXT_PUBLIC_COGNITO_REGION=ap-south-1
```

## Production env

On the **prod** frontend host, set as **Config** (not Secret) — `NEXT_PUBLIC_*` is exposed to the browser:

```
NEXT_PUBLIC_COGNITO_USER_POOL_ID=<COGNITO_USER_POOL_ID_PROD>
NEXT_PUBLIC_COGNITO_CLIENT_ID=<COGNITO_APP_CLIENT_ID_PROD>
NEXT_PUBLIC_COGNITO_REGION=ap-south-1
```

On the **prod** backend host:

```
COGNITO_REGION=ap-south-1
COGNITO_USER_POOL_ID=<COGNITO_USER_POOL_ID_PROD>
COGNITO_APP_CLIENT_ID=<COGNITO_APP_CLIENT_ID_PROD>
DATABASE_URL=<DATABASE_URL_PROD>
```

Then **rebuild/redeploy** the frontend so `NEXT_PUBLIC_*` values are baked in.

IDs are written to `backend/.env.auth.generated` after provisioning.

## Flow

1. `/signup` — email or phone + password + Teacher/Student role  
2. Confirm code (email or SMS)  
3. `/onboarding` — role-specific profile → RDS  
4. `/app`, `/teacher`, `/student` require Cognito session + completed profile  

## API

- `GET /api/v1/me` — upsert user by Cognito `sub`, return roles + profile  
- `POST /api/v1/me/role` — assign `teacher` or `student`  
- `PUT /api/v1/me/profile` — save teacher/student profile  
- Submission routes require `Authorization: Bearer <Cognito ID token>`  

## Migrations

```bash
cd backend && source acadvenv/bin/activate
alembic upgrade head
```

On API boot, `init_db()` also ensures tables exist and seeds roles (`teacher`, `student`, `principal`, `school_admin`).

## Notes

- Phone signup needs Cognito SMS (SNS). New accounts may need SNS sandbox / production access; email signup works immediately.  
- If your public IP changes, update the `acadlift-rds-dev` security group to allow `5432` from your new IP.  
- Prod RDS is not reachable from a laptop; use the **dev** `DATABASE_URL` for local work.  
- Do **not** point prod at the `acadlift` (dev) pool — that causes “user already exists” collisions with local signups.
