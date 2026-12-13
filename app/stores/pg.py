"""Postgres (Neon) access layer: pool, schema bootstrap, small helpers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import asyncpg

log = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


class PgStore:
    def __init__(self, dsn: str):
        self.dsn = dsn
        self.pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        if self.pool:
            return
        # Neon requires TLS; asyncpg wants sslmode handled explicitly.
        dsn = self.dsn
        self.pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=5, command_timeout=60,
                                              ssl="require" if "neon.tech" in dsn or "sslmode=require" in dsn else None)
        log.info("postgres pool ready")

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()
            self.pool = None

    async def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text()
        async with self.pool.acquire() as con:
            await con.execute(sql)
        log.info("schema ensured")

    # ---- helpers -------------------------------------------------------
    async def fetch(self, sql: str, *args: Any) -> list[asyncpg.Record]:
        async with self.pool.acquire() as con:
            return await con.fetch(sql, *args)

    async def fetchrow(self, sql: str, *args: Any) -> Optional[asyncpg.Record]:
        async with self.pool.acquire() as con:
            return await con.fetchrow(sql, *args)

    async def fetchval(self, sql: str, *args: Any) -> Any:
        async with self.pool.acquire() as con:
            return await con.fetchval(sql, *args)

    async def execute(self, sql: str, *args: Any) -> str:
        async with self.pool.acquire() as con:
            return await con.execute(sql, *args)

    async def executemany(self, sql: str, args: Iterable[Sequence[Any]]) -> None:
        async with self.pool.acquire() as con:
            await con.executemany(sql, args)

    # ---- vector helper -------------------------------------------------
    @staticmethod
    def vec(values: Sequence[float]) -> str:
        return "[" + ",".join(f"{v:.6f}" for v in values) + "]"

    async def corpus_stats(self) -> dict:
        row = await self.fetchrow(
            """SELECT count(*) AS chunks, coalesce(avg(token_count),1) AS avgdl,
                      coalesce(max(chunk_id),0) AS max_id
               FROM chunks WHERE level = 1""")
        return {"chunks": row["chunks"], "avgdl": float(row["avgdl"] or 1), "max_id": row["max_id"]}


def rows_to_dicts(rows: Iterable[asyncpg.Record]) -> list[dict]:
    return [dict(r) for r in rows]


def jsonable(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value
