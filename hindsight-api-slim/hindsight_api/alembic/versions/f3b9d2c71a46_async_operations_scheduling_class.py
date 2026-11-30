"""Add async_operations.scheduling_class so bulk imports cannot bury a bank's live writes.

The shared-pool claim gives each bank one slot per turn (#3861), but inside a
bank nothing told a bulk backfill apart from the writes arriving while it
drains: the turn's row was whichever the index returned first, and the FIFO
tier serves the oldest rows, which during a backfill are the backfill's. A
bank that accepted a few hundred thousand import operations therefore made its
own new writes wait behind all of them.

``scheduling_class`` records what the submitter declared:

* ``'bulk'``     — a retain submitted with ``bulk=true``. Its operations yield
  the bank's rotation slot to non-bulk work, and drain oldest-first within the
  bulk lane of the claim's second tier.
* ``'standard'`` — everything else queued from now on (the column default).
* NULL           — rows queued before this column existed. Their provenance is
  unknown, and stays visibly unknown rather than being guessed; the claim
  treats them as non-bulk, which is how they were scheduled before.

The column is added *without* a default and the default is set afterwards, so
existing rows stay NULL instead of being stamped ``'standard'``.

The partial index orders a bank's pending rows by (rank, age), rank being 0
for non-bulk and 1 for bulk (``claim_rank_sql`` in ``engine/db/ops.py``, whose
text it must match exactly). That is what the rotation tier reads: a bank's
oldest non-bulk row, or failing that its oldest bulk row, is one index seek. It
covers only claim-eligible rows, so it stays the size of the queue, not of the
operation history.

The index is built CONCURRENTLY so a large, busy queue table keeps taking
writes, which puts it in an ``autocommit_block()`` after the column changes have
committed. A build interrupted partway (cancellation, lock timeout, signal)
leaves the index behind as *invalid* while the version table still names the
previous revision, and ``IF NOT EXISTS`` alone would skip that leftover on the
retry and record success with an index the planner cannot use. So the upgrade
drops an invalid leftover of this name first, as c4e8a1b7d2f6 and 2071c7518f88
do, and after the build checks the catalog and fails unless the index is
valid, so the revision is only ever recorded with a usable index.

Oracle gets the column and default only: its claim path has no bank rotation,
so there is nothing for the index to serve, and the column keeps the shared
INSERT statements valid on both dialects.

Revision ID: f3b9d2c71a46
Revises: c8e2f4a6b1d3
Create Date: 2026-11-04
"""

from collections.abc import Sequence

from alembic import context, op
from sqlalchemy import text

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "f3b9d2c71a46"
down_revision: str | Sequence[str] | None = "c8e2f4a6b1d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "idx_async_operations_claim_rotation"
_CHECK = "ck_async_operations_scheduling_class"


def _pg_schema_prefix() -> str:
    """Schema-qualifier for raw SQL on PG (multi-tenant search_path)."""
    schema = context.config.get_main_option("target_schema")
    return f'"{schema}".' if schema else ""


def _pg_upgrade() -> None:
    prefix = _pg_schema_prefix()
    op.execute(f"ALTER TABLE {prefix}async_operations ADD COLUMN IF NOT EXISTS scheduling_class TEXT")
    # NOT VALID + VALIDATE: the check is proven without holding an exclusive
    # lock on a queue table that may be large and busy.
    op.execute(
        f"ALTER TABLE {prefix}async_operations DROP CONSTRAINT IF EXISTS {_CHECK}, "
        f"ADD CONSTRAINT {_CHECK} CHECK (scheduling_class IN ('standard', 'bulk')) NOT VALID"
    )
    op.execute(f"ALTER TABLE {prefix}async_operations VALIDATE CONSTRAINT {_CHECK}")
    op.execute(f"ALTER TABLE {prefix}async_operations ALTER COLUMN scheduling_class SET DEFAULT 'standard'")
    with op.get_context().autocommit_block():
        if _pg_index_valid() is False:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {prefix}{_INDEX}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_INDEX} "
            f"ON {prefix}async_operations "
            f"(bank_id, (CASE WHEN scheduling_class = 'bulk' THEN 1 ELSE 0 END), created_at) "
            f"WHERE status = 'pending' AND task_payload IS NOT NULL"
        )
        if _pg_index_valid() is not True:
            raise RuntimeError(f"{_INDEX} is missing or invalid after CREATE INDEX CONCURRENTLY; rerun the migration")


def _pg_index_valid() -> bool | None:
    """The rotation index's ``indisvalid`` in the target schema, or None when it does not exist."""
    # `or None` collapses an unset option and an explicit empty string into NULL
    # so the COALESCE falls back to current_schema() in both cases.
    return (
        op.get_bind()
        .execute(
            text(
                "SELECT i.indisvalid "
                "FROM pg_class c "
                "JOIN pg_index i ON c.oid = i.indexrelid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE c.relname = :index_name "
                "  AND n.nspname = COALESCE(:target_schema, current_schema())"
            ),
            {"index_name": _INDEX, "target_schema": context.config.get_main_option("target_schema") or None},
        )
        .scalar()
    )


def _pg_downgrade() -> None:
    prefix = _pg_schema_prefix()
    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {prefix}{_INDEX}")
    op.execute(f"ALTER TABLE {prefix}async_operations DROP CONSTRAINT IF EXISTS {_CHECK}")
    op.execute(f"ALTER TABLE {prefix}async_operations DROP COLUMN IF EXISTS scheduling_class")


def _oracle_upgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql("ALTER TABLE async_operations ADD (scheduling_class VARCHAR2(16))")
    bind.exec_driver_sql(
        f"ALTER TABLE async_operations ADD CONSTRAINT {_CHECK} CHECK (scheduling_class IN ('standard', 'bulk'))"
    )
    bind.exec_driver_sql("ALTER TABLE async_operations MODIFY (scheduling_class DEFAULT 'standard')")


def _oracle_downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql(f"ALTER TABLE async_operations DROP CONSTRAINT {_CHECK}")
    bind.exec_driver_sql("ALTER TABLE async_operations DROP COLUMN scheduling_class")


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
