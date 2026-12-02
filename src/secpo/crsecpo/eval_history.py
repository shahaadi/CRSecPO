"""Retain displaced observations before a held-out evaluation repair is published."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import sqlite3
import zlib

from .artifact_versions import _sync_directory, temporary_artifacts
from .collection_exports import lock_data_paths
from .evaluation import _hash, _verify_protocol
from .json_io import _canonical_json, has_stored_jsonl, iter_jsonl


def _encoded(value):
    return _canonical_json(value).encode("utf-8")


def _displaced(previous, replacement, protocol, fingerprint):
    names = ["results.jsonl", "judge_requests.jsonl"]
    names.extend("generation_" + _hash(label)[:16] + ".jsonl" for label in protocol["checkpoints"])
    for name in names:
        old = previous / name
        if not has_stored_jsonl(old):
            continue
        fingerprint.update(_encoded(name))
        current = replacement / name
        # A results row pins its own protocol. Identical journal rows can also
        # be adopted byte-for-byte across protocols. Only store what disappears.
        retained = ({hashlib.sha256(_encoded(row)).digest() for row in iter_jsonl(current)}
                    if has_stored_jsonl(current) else set())
        for row in iter_jsonl(old):
            key = hashlib.sha256(_encoded(row)).digest()
            fingerprint.update(key)
            if key not in retained:
                yield name, key, row


def _insert_record(db, protocol_key, artifact, row_hash, record):
    fields = dict(record)
    references = {}
    for name in ("request", "response", "response_history", "answer", "grade"):
        if name not in fields:
            continue
        raw = _encoded(fields.pop(name))
        key = hashlib.sha256(raw).hexdigest()
        if db.execute("SELECT 1 FROM objects WHERE id=?", (key,)).fetchone() is None:
            db.execute("INSERT INTO objects VALUES (?,?)", (key, zlib.compress(raw, 3)))
        references[name] = key
    db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?)",
               (protocol_key, artifact, row_hash, zlib.compress(_encoded([fields, references]), 3)))


def preserve_displaced(previous, replacement, slot):
    """Publish a self-contained, deduplicated audit before retiring the source."""
    if not (previous / "protocol.json").is_file():
        # An interrupted prepare can have a receipt but no generated data.
        if ((previous / ".crsecpo-journal-chunks").exists()
                or any(path.name.endswith((".jsonl", ".jsonl.gz", ".jsonl.refs.gz"))
                       for path in previous.iterdir())):
            raise ValueError(f"Missing protocol for interrupted evaluation: {previous}")
        return
    protocol = _verify_protocol(previous)
    fingerprint = hashlib.sha256(_encoded(protocol))
    changed = _displaced(previous, replacement, protocol, fingerprint)
    with closing(changed):
        first = next(changed, None)
        if first is None:
            return
        from .progress import report

        destination = slot.with_name(slot.name + ".history.sqlite3")
        report(slot, "preserving displaced response and grading records")
        with lock_data_paths(destination), temporary_artifacts(slot.parent, members={destination.name}) as stage:
            staged = stage / destination.name
            if destination.exists():
                shutil.copyfile(destination, staged)
            with closing(sqlite3.connect(staged)) as db:
                # The working copy is private. Only publish a closed database.
                db.execute("PRAGMA journal_mode=OFF")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS protocols(id TEXT PRIMARY KEY, document TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS objects(id TEXT PRIMARY KEY, payload BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS revisions(id TEXT PRIMARY KEY, protocol TEXT, origin TEXT);
                    CREATE TABLE IF NOT EXISTS members(
                        revision TEXT, artifact TEXT, row_hash BLOB, PRIMARY KEY(artifact,row_hash,revision)) WITHOUT ROWID;
                    CREATE TABLE IF NOT EXISTS observations(
                        protocol TEXT, artifact TEXT, row_hash BLOB, payload BLOB NOT NULL,
                        PRIMARY KEY(protocol,artifact,row_hash)) WITHOUT ROWID;
                """)
                key = protocol["protocol_sha256"]
                db.execute("INSERT OR IGNORE INTO protocols VALUES (?,?)", (key, _canonical_json(protocol)))
                displaced_keys = []
                for artifact, row_hash, row in chain((first,), changed):
                    _insert_record(db, key, artifact, row_hash, row)
                    displaced_keys.append((artifact, row_hash))
                revision = fingerprint.hexdigest()
                origin = "interrupted repair" if previous.name.endswith(".repair") else "superseded evaluation"
                db.execute("INSERT OR IGNORE INTO revisions VALUES (?,?,?)", (revision, key, origin))
                db.executemany("INSERT OR IGNORE INTO members VALUES (?,?,?)",
                               ((revision, artifact, h) for artifact, h in displaced_keys))
                db.commit()
            with staged.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(staged, destination)
            _sync_directory(destination.parent)


def iter_displaced_records(database, *, artifact=None):
    """Stream exact historical rows together with their source protocol and journal name."""
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        query = "SELECT protocol, artifact, row_hash, payload FROM observations"
        params = ()
        if artifact is not None:
            query += " WHERE artifact=?"
            params = (artifact,)
        for protocol, name, row_hash, payload in db.execute(query, params):
            row, refs = json.loads(zlib.decompress(payload))
            for field, key in refs.items():
                value, = db.execute("SELECT payload FROM objects WHERE id=?", (key,)).fetchone()
                row[field] = json.loads(zlib.decompress(value))
            if hashlib.sha256(_encoded(row)).digest() != row_hash:
                raise ValueError(f"Corrupt historical record in {database}")
            revisions = [r[0] for r in db.execute(
                """SELECT revision FROM members JOIN revisions ON revisions.id=members.revision
                   WHERE artifact=? AND row_hash=? AND revisions.protocol=?""", (name, row_hash, protocol))]
            yield {"protocol_sha256": protocol, "source_revisions": revisions, "artifact": name, "record": row}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("database", type=Path)
    cli.add_argument("--artifact", help="e.g. results.jsonl or judge_requests.jsonl")
    args = cli.parse_args()
    for observation in iter_displaced_records(args.database, artifact=args.artifact):
        print(_canonical_json(observation))
