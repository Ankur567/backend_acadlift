"""submissions table

Revision ID: 003_submissions
Revises: 002_principal_profiles
Create Date: 2026-11-29
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "003_submissions"
down_revision: Union[str, Sequence[str], None] = "002_principal_profiles"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "submissions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("owner_sub", sa.String(128), nullable=False),
        sa.Column("owner_email", sa.String(320), nullable=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="queued"),
        sa.Column("message", sa.Text(), nullable=False, server_default=""),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("assessment_name", sa.String(500), nullable=True),
        sa.Column("subject", sa.String(200), nullable=True),
        sa.Column("board", sa.String(64), nullable=True),
        sa.Column("class_name", sa.String(120), nullable=True),
        sa.Column("manifest", postgresql.JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_submissions_owner_sub", "submissions", ["owner_sub"])


def downgrade() -> None:
    op.drop_index("ix_submissions_owner_sub", table_name="submissions")
    op.drop_table("submissions")
