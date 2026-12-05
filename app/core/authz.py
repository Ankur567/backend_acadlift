"""Resource-level authorization helpers (ownership / IDOR guards)."""

from __future__ import annotations

from fastapi import HTTPException

from app.core.auth import CognitoClaims

_REVIEWER_ROLES = {"teacher", "principal", "school_admin", "admin", "reviewer"}


def extract_user_roles(user: CognitoClaims) -> set[str]:
    """Extract normalized role identifiers from Cognito JWT claims."""
    raw = user.raw or {}
    roles: set[str] = set()
    groups = raw.get("cognito:groups")
    if isinstance(groups, list):
        for g in groups:
            if isinstance(g, str) and g.strip():
                roles.add(g.strip().lower())
    elif isinstance(groups, str) and groups.strip():
        roles.add(groups.strip().lower())
    custom_role = raw.get("custom:role") or raw.get("role")
    if isinstance(custom_role, str) and custom_role.strip():
        roles.add(custom_role.strip().lower())
    return roles


def assert_teacher_reviewer(user: CognitoClaims) -> str:
    """Enforce that only authorized teacher/admin reviewers can modify assessment evidence."""
    roles = extract_user_roles(user)
    matched = sorted(roles & _REVIEWER_ROLES)
    if not matched:
        raise HTTPException(
            status_code=403,
            detail="Only authorized teachers or school administrators may modify assessment evidence.",
        )
    return matched[0]


def assert_submission_owner(owner_sub: str | None, user: CognitoClaims) -> None:
    """Ensure a signed-in user can only access their own submissions.

    Legacy submissions created before account-linking have ``owner_sub=None`` and
    remain reachable by direct ``job_id`` link, while any account-linked submission
    strictly requires ``owner_sub == user.sub``. Returns 404 on mismatch to avoid
    leaking whether another user's submission ID exists.
    """
    if owner_sub and owner_sub != user.sub:
        raise HTTPException(status_code=404, detail="Submission not found")
