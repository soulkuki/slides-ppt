"""add generation_debug_info to pages

Revision ID: b8f3c6d4e2a1
Revises: 9ad736fec43d
Create Date: 2026-03-27 15:30:00

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b8f3c6d4e2a1'
down_revision = '9ad736fec43d'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('pages', sa.Column('generation_debug_info', sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column('pages', 'generation_debug_info')
