"""Add async_operations.execution_lane: the lane whose slot a processing row's execution holds.

The shared-pool claim deals free slots to the lighter of two lanes, bulk and
non-bulk (``claim_rank_sql``), counting the executions each already has
running. A slot runs one execution, and the worker folds up to 16 queued
retains of a document into the row it claims, so one execution can hold rows
of both lanes. Its lane is the lane of the row the claim chose, and that is a
decision, not something its rows can be made to say afterwards:

* the fold reads its peers in a later statement than the claim, so a peer
  older than the chosen row can become visible in between and be folded in
  behind it — the oldest member is then not the one that was chosen;
* the worker settles a fold one member at a time, the chosen row first, so
  for a moment the execution is held only by peers.

So the claim records the decision on every row it marks ``processing``: the
chosen rows take their own lane, and folded peers take the lane of the row they
were folded into, in the same transaction. Readers count a processing group's
lane from this column, whatever its members are and whichever remain.

The column is only meaningful while a row is ``processing``; every write that
makes a row ``processing`` sets it, and nothing reads it otherwise. Rows that
were already processing when this ran stay NULL until they are claimed again.
The CHECK keeps it to the two lanes ``claim_rank_sql`` produces. It is added
``NOT VALID`` and then validated, but all three statements run in the one
migration transaction (``alembic/env.py``), so the ACCESS EXCLUSIVE lock the
first ALTER takes is held through the validating scan until commit: every read
and write of ``async_operations`` waits for the whole migration. It is meant to
run at API start with the worker stopped, as the service restart does, not
beside live writers.

Oracle gets nothing: its claim has no lanes and never reads or writes the
column.

Revision ID: a6d2e8c41f07
Revises: f3b9d2c71a46
Create Date: 2026-11-07
"""

from collections.abc import Sequence

from alembic import context, op

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "a6d2e8c41f07"
down_revision: str | Sequence[str] | None = "f3b9d2c71a46"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHECK = "ck_async_operations_execution_lane"


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _pg_upgrade() -> None:
    prefix = _pg_schema_prefix()
    op.execute(f"ALTER TABLE {prefix}async_operations ADD COLUMN IF NOT EXISTS execution_lane SMALLINT")
    op.execute(
        f"ALTER TABLE {prefix}async_operations DROP CONSTRAINT IF EXISTS {_CHECK}, "
        f"ADD CONSTRAINT {_CHECK} CHECK (execution_lane IN (0, 1)) NOT VALID"
    )
    op.execute(f"ALTER TABLE {prefix}async_operations VALIDATE CONSTRAINT {_CHECK}")


def _pg_downgrade() -> None:
    prefix = _pg_schema_prefix()
    op.execute(f"ALTER TABLE {prefix}async_operations DROP CONSTRAINT IF EXISTS {_CHECK}")
    op.execute(f"ALTER TABLE {prefix}async_operations DROP COLUMN IF EXISTS execution_lane")


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=None)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=None)
