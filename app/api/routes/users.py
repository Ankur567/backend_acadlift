"""Current-user endpoints backed by Cognito identity + RDS authorization."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.schemas_users import (
    MeResponse,
    PrincipalProfileOut,
    ProfileUpdate,
    RoleUpdate,
    StudentProfileOut,
    TeacherProfileOut,
)
from app.core.auth import CognitoClaims, CurrentUser
from app.db.models import (
    Affiliation,
    Board,
    PrincipalProfile,
    Role,
    StudentProfile,
    TeacherProfile,
    User,
)
from app.db.session import database_enabled, get_db

router = APIRouter(tags=["users"])

ASSIGNABLE_ROLES = {"teacher", "student", "principal"}


def _claims_stub(claims: CognitoClaims) -> MeResponse:
    """Fallback when Postgres/RDS is unreachable (local Google-mode development)."""
    return MeResponse(
        id=uuid.uuid5(uuid.NAMESPACE_URL, f"acadlift:cognito:{claims.sub}"),
        cognito_sub=claims.sub,
        email=claims.email,
        phone=claims.phone,
        full_name=claims.name,
        roles=["student", "teacher"],
        profile_complete=True,
        teacher_profile=None,
        student_profile=None,
        principal_profile=None,
    )


def _profile_complete(user: User) -> bool:
    role_names = {role.name for role in user.roles}
    if "teacher" in role_names:
        return user.teacher_profile is not None and bool(user.full_name)
    if "student" in role_names:
        return user.student_profile is not None and bool(user.full_name)
    if "principal" in role_names or "school_admin" in role_names:
        return user.principal_profile is not None and bool(user.full_name)
    return False


def _serialize(user: User) -> MeResponse:
    teacher = None
    if user.teacher_profile is not None:
        tp = user.teacher_profile
        teacher = TeacherProfileOut(
            affiliation=tp.affiliation.value if hasattr(tp.affiliation, "value") else str(tp.affiliation),
            school_name=tp.school_name,
            city=tp.city,
            subjects=list(tp.subjects or []),
            classes=list(tp.classes or []),
        )
    student = None
    if user.student_profile is not None:
        sp = user.student_profile
        student = StudentProfileOut(
            board=sp.board.value if hasattr(sp.board, "value") else str(sp.board),
            class_grade=sp.class_grade,
            school_name=sp.school_name,
            city=sp.city,
        )
    principal = None
    if user.principal_profile is not None:
        pp = user.principal_profile
        principal = PrincipalProfileOut(
            school_name=pp.school_name,
            city=pp.city,
        )
    return MeResponse(
        id=user.id,
        cognito_sub=user.cognito_sub,
        email=user.email,
        phone=user.phone,
        full_name=user.full_name,
        roles=[role.name for role in user.roles],
        profile_complete=_profile_complete(user),
        teacher_profile=teacher,
        student_profile=student,
        principal_profile=principal,
    )


def _upsert_user(session: Session, claims: CognitoClaims) -> User:
    user = session.scalar(select(User).where(User.cognito_sub == claims.sub))
    if user is None:
        user = User(
            cognito_sub=claims.sub,
            email=claims.email,
            phone=claims.phone,
            full_name=claims.name,
        )
        session.add(user)
        try:
            session.flush()
        except IntegrityError:
            # Concurrent first login can race on cognito_sub; recover the winner.
            session.rollback()
            user = session.scalar(select(User).where(User.cognito_sub == claims.sub))
            if user is None:
                raise
    if claims.email and user.email != claims.email:
        user.email = claims.email
    if claims.phone and user.phone != claims.phone:
        user.phone = claims.phone
    if claims.name and not user.full_name:
        user.full_name = claims.name
    session.commit()
    session.refresh(user)
    return user


def _get_role(session: Session, name: str) -> Role:
    role = session.scalar(select(Role).where(Role.name == name))
    if role is None:
        raise HTTPException(status_code=500, detail=f"Role {name!r} is not seeded")
    return role


@router.get("/api/v1/me", response_model=MeResponse)
def get_me(claims: CurrentUser) -> MeResponse:
    if not database_enabled():
        return _claims_stub(claims)
    try:
        from app.db.session import get_session_factory

        db = get_session_factory()()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"Postgres unavailable: {exc}",
        ) from exc
    try:
        user = _upsert_user(db, claims)
        return _serialize(user)
    finally:
        db.close()


@router.post("/api/v1/me/role", response_model=MeResponse)
def set_role(
    body: RoleUpdate,
    claims: CurrentUser,
    session: Session = Depends(get_db),
) -> MeResponse:
    if body.role not in ASSIGNABLE_ROLES:
        raise HTTPException(status_code=400, detail="Role must be teacher, student, or principal")
    user = _upsert_user(session, claims)
    existing = {role.name for role in user.roles}
    # Allow setting initial role; ignore no-op if already has this role alone.
    if existing and body.role not in existing and existing & ASSIGNABLE_ROLES:
        # First assignable role is sticky for v1 (can expand later for multi-role).
        raise HTTPException(
            status_code=409,
            detail=f"User already has role(s): {', '.join(sorted(existing))}",
        )
    if body.role not in existing:
        user.roles.append(_get_role(session, body.role))
        session.commit()
        session.refresh(user)
    return _serialize(user)


@router.put("/api/v1/me/profile", response_model=MeResponse)
def update_profile(
    body: ProfileUpdate,
    claims: CurrentUser,
    session: Session = Depends(get_db),
) -> MeResponse:
    user = _upsert_user(session, claims)
    role_names = {role.name for role in user.roles}
    if body.role not in role_names:
        if role_names & ASSIGNABLE_ROLES:
            raise HTTPException(status_code=409, detail="Role does not match assigned role")
        user.roles.append(_get_role(session, body.role))

    if body.role == "teacher":
        if body.teacher is None:
            raise HTTPException(status_code=400, detail="teacher profile payload required")
        data = body.teacher
        if data.affiliation == "school" and not (data.school_name or "").strip():
            raise HTTPException(status_code=400, detail="school_name is required for school-affiliated teachers")
        user.full_name = data.full_name.strip()
        profile = user.teacher_profile
        if profile is None:
            profile = TeacherProfile(user_id=user.id)
            session.add(profile)
        profile.affiliation = Affiliation(data.affiliation)
        profile.school_name = (data.school_name or "").strip() or None
        profile.city = (data.city or "").strip() or None
        profile.subjects = [s.strip() for s in data.subjects if s.strip()]
        profile.classes = [c.strip() for c in data.classes if c.strip()]
    elif body.role == "student":
        if body.student is None:
            raise HTTPException(status_code=400, detail="student profile payload required")
        data = body.student
        user.full_name = data.full_name.strip()
        profile = user.student_profile
        if profile is None:
            profile = StudentProfile(user_id=user.id)
            session.add(profile)
        profile.board = Board(data.board)
        profile.class_grade = data.class_grade.strip()
        profile.school_name = data.school_name.strip()
        profile.city = (data.city or "").strip() or None
    else:
        if body.principal is None:
            raise HTTPException(status_code=400, detail="principal profile payload required")
        data = body.principal
        user.full_name = data.full_name.strip()
        profile = user.principal_profile
        if profile is None:
            profile = PrincipalProfile(user_id=user.id)
            session.add(profile)
        profile.school_name = data.school_name.strip()
        profile.city = (data.city or "").strip() or None

    session.commit()
    session.refresh(user)
    return _serialize(user)
