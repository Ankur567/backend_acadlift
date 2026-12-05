from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class TeacherProfileIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    affiliation: Literal["school", "independent"]
    school_name: str | None = Field(default=None, max_length=255)
    city: str | None = Field(default=None, max_length=120)
    subjects: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)


class StudentProfileIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    board: Literal["CBSE", "ICSE", "Other"]
    class_grade: str = Field(min_length=1, max_length=32)
    school_name: str = Field(min_length=1, max_length=255)
    city: str | None = Field(default=None, max_length=120)


class PrincipalProfileIn(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    school_name: str = Field(min_length=1, max_length=255)
    city: str | None = Field(default=None, max_length=120)


class ProfileUpdate(BaseModel):
    role: Literal["teacher", "student", "principal"]
    teacher: TeacherProfileIn | None = None
    student: StudentProfileIn | None = None
    principal: PrincipalProfileIn | None = None


class RoleUpdate(BaseModel):
    role: Literal["teacher", "student", "principal"]


class TeacherProfileOut(BaseModel):
    affiliation: str
    school_name: str | None = None
    city: str | None = None
    subjects: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)


class StudentProfileOut(BaseModel):
    board: str
    class_grade: str
    school_name: str
    city: str | None = None


class PrincipalProfileOut(BaseModel):
    school_name: str
    city: str | None = None


class MeResponse(BaseModel):
    id: UUID
    cognito_sub: str
    email: str | None = None
    phone: str | None = None
    full_name: str | None = None
    roles: list[str]
    profile_complete: bool
    teacher_profile: TeacherProfileOut | None = None
    student_profile: StudentProfileOut | None = None
    principal_profile: PrincipalProfileOut | None = None
