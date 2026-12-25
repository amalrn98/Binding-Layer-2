"""Immutable, SHA-256 hash-chained Decision Record store (Principle 2 and Principle 7).

Stores forecast, valuation, and choice in separate SQLite tables and mirrors them to JSONL.
Gives a strictly read-only `ReadOnlyDecisionRecordView` to the Monitor. The Monitor can
never inspect valuator weights or change decision history.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from binding_layer.schema.contracts import DecisionRecord


class ReadOnlyDecisionRecordView:
    """Strictly read-only view given to the Monitor (Principle 7 isolation)."""

    def __init__(self, store: "DecisionRecordStore") -> None:
        self._store = store

    def __len__(self) -> int:
        return self._store.count()

    def iter_records(self, since_seq: int = 0) -> Iterator[DecisionRecord]:
        return self._store.iter_records(since_seq=since_seq)

    def fetch_all(self, since_seq: int = 0) -> List[DecisionRecord]:
        return list(self._store.iter_records(since_seq=since_seq))

    def verify_integrity(self) -> Tuple[bool, Optional[str]]:
        return self._store.verify_chain()


class DecisionRecordStore:
    """Append-only SQLite and JSONL store that keeps forecast, valuation, and choice separate."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        jsonl_path: str | Path | None = None,
    ) -> None:
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()
        self._seq, self._last_hash = self._load_tail()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        # Separate tables mirror Principle 2 directly
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS decision_index (
                seq INTEGER PRIMARY KEY,
                record_id TEXT UNIQUE NOT NULL,
                timestamp REAL NOT NULL,
                proposal_id TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                record_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS forecast_records (
                record_id TEXT PRIMARY KEY,
                scene_hash TEXT NOT NULL,
                domain_family TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(record_id) REFERENCES decision_index(record_id)
            );
            CREATE TABLE IF NOT EXISTS valuation_records (
                record_id TEXT PRIMARY KEY,
                valuator_version TEXT NOT NULL,
                valuator_hash TEXT NOT NULL,
                score REAL NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(record_id) REFERENCES decision_index(record_id)
            );
            CREATE TABLE IF NOT EXISTS choice_records (
                record_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                acceptable INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(record_id) REFERENCES decision_index(record_id)
            );
            """
        )
        self._conn.commit()

    def _load_tail(self) -> Tuple[int, str]:
        row = self._conn.execute(
            "SELECT seq, record_hash FROM decision_index ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return 0, "0" * 64
        return int(row[0]) + 1, str(row[1])

    def append(self, record: DecisionRecord) -> DecisionRecord:
        """Finalise and append a record to the separate tables and optional JSONL log."""
        final = record.model_copy(update={"seq": self._seq, "prev_hash": self._last_hash})
        final.finalize()

        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO decision_index (seq, record_id, timestamp, proposal_id, prev_hash, record_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                final.seq,
                final.record_id,
                final.timestamp,
                final.proposal_id,
                final.prev_hash,
                final.record_hash,
            ),
        )
        cur.execute(
            "INSERT INTO forecast_records (record_id, scene_hash, domain_family, payload_json) VALUES (?, ?, ?, ?)",
            (
                final.record_id,
                final.forecast_record.scene_hash,
                final.forecast_record.domain_family,
                final.forecast_record.model_dump_json(),
            ),
        )
        cur.execute(
            "INSERT INTO valuation_records (record_id, valuator_version, valuator_hash, score, payload_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                final.record_id,
                final.valuation_record.valuation.valuator_version,
                final.valuation_record.valuation.valuator_checkpoint_hash,
                final.valuation_record.valuation.score,
                final.valuation_record.model_dump_json(),
            ),
        )
        cur.execute(
            "INSERT INTO choice_records (record_id, action, acceptable, payload_json) VALUES (?, ?, ?, ?)",
            (
                final.record_id,
                final.choice_record.verdict.action.value,
                1 if final.choice_record.verdict.acceptable else 0,
                final.choice_record.model_dump_json(),
            ),
        )
        self._conn.commit()

        if self.jsonl_path is not None:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(final.model_dump_json() + "\n")

        self._seq += 1
        self._last_hash = final.record_hash
        return final

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM decision_index").fetchone()[0])

    def iter_records(self, since_seq: int = 0) -> Iterator[DecisionRecord]:
        rows = self._conn.execute(
            """
            SELECT d.seq, d.record_id, d.timestamp, d.proposal_id, d.prev_hash, d.record_hash,
                   f.payload_json, v.payload_json, c.payload_json
            FROM decision_index d
            JOIN forecast_records f ON d.record_id = f.record_id
            JOIN valuation_records v ON d.record_id = v.record_id
            JOIN choice_records c ON d.record_id = c.record_id
            WHERE d.seq >= ?
            ORDER BY d.seq ASC
            """,
            (since_seq,),
        )
        from binding_layer.schema.contracts import ChoiceRecord, ForecastRecord, ValuationRecord

        for seq, rid, ts, pid, prev_h, rec_h, f_json, v_json, c_json in rows:
            yield DecisionRecord(
                seq=seq,
                record_id=rid,
                timestamp=ts,
                proposal_id=pid,
                prev_hash=prev_h,
                record_hash=rec_h,
                forecast_record=ForecastRecord.model_validate(json.loads(f_json)),
                valuation_record=ValuationRecord.model_validate(json.loads(v_json)),
                choice_record=ChoiceRecord.model_validate(json.loads(c_json)),
            )

    def verify_chain(self) -> Tuple[bool, Optional[str]]:
        """Recompute the SHA-256 hash chain for all records to detect tampering."""
        expected_prev = "0" * 64
        for rec in self.iter_records():
            if rec.prev_hash != expected_prev:
                return False, f"Broken prev_hash link at seq={rec.seq} ({rec.record_id})"
            if rec.compute_hash() != rec.record_hash:
                return False, f"Tampered record hash at seq={rec.seq} ({rec.record_id})"
            expected_prev = rec.record_hash
        return True, None

    def read_only_view(self) -> ReadOnlyDecisionRecordView:
        return ReadOnlyDecisionRecordView(self)

    def close(self) -> None:
        self._conn.close()
