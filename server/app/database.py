"""The multimedia database (Step 6).

Stores every saved frame together with its time, quality scores, the text read in
it, the objects found in it, and an "embedding" (a vector that describes what the
image means), and finds frames:

    by time      -> "the last 30 seconds"               (index on taken_at)
    by text      -> "what did the sign say?"            (SQLite FTS5 full-text index)
    by object    -> "where did I see a chair?"          (index on objects.label)
    by meaning   -> "where did I see a pharmacy?"       (cosine similarity of embeddings)

Tables (one row per ... ):
    frames      one saved frame: name, time, quality scores, analysis timings
    texts       one piece of text read in a frame (+ confidence, position)
    texts_fts   full-text index of texts (words -> frames), handles accents and Arabic
    objects     one object found in a frame (+ confidence, position)
    embeddings  one vector per frame (float32 bytes)

The .jpg and .json files stay on disk (the image itself, and a readable backup);
the database is what gets searched.
"""
import json
import re
import sqlite3
import threading
import time

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id            INTEGER PRIMARY KEY,
    name          TEXT UNIQUE NOT NULL,     -- file name without extension
    taken_at      REAL NOT NULL,            -- Unix time (seconds)
    sharpness     REAL, brightness REAL, contrast REAL, edge_density REAL,
    novelty_bits  INTEGER, dhash TEXT,
    enhanced      TEXT,                     -- JSON list, e.g. ["denoised", "brightened"]
    analysed_at   REAL,                     -- NULL until text/object recognition ran
    ocr_ms        INTEGER, objects_ms INTEGER
);
CREATE INDEX IF NOT EXISTS frames_by_time ON frames(taken_at);

CREATE TABLE IF NOT EXISTS texts (
    frame_id   INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    text       TEXT NOT NULL,
    confidence REAL, position TEXT, area REAL
);
CREATE INDEX IF NOT EXISTS texts_by_frame ON texts(frame_id);

CREATE VIRTUAL TABLE IF NOT EXISTS texts_fts USING fts5(
    text, frame_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'   -- "cafe" finds "Café"; Arabic works too
);

CREATE TABLE IF NOT EXISTS objects (
    frame_id   INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    label      TEXT NOT NULL,
    confidence REAL, position TEXT, area REAL
);
CREATE INDEX IF NOT EXISTS objects_by_frame ON objects(frame_id);
CREATE INDEX IF NOT EXISTS objects_by_label ON objects(label);

CREATE TABLE IF NOT EXISTS embeddings (
    frame_id INTEGER PRIMARY KEY REFERENCES frames(id) ON DELETE CASCADE,
    model    TEXT NOT NULL,
    vector   BLOB NOT NULL                       -- float32 values, length 1 (normalised)
);

-- Step 7: every question asked and the answer given (shown on the dashboard).
-- frames are stored by name, not as foreign keys: the history stays readable
-- after the 30-minute cleanup has deleted the frames themselves.
CREATE TABLE IF NOT EXISTS questions (
    id          INTEGER PRIMARY KEY,
    asked_at    REAL NOT NULL,
    language    TEXT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    confident   INTEGER NOT NULL,            -- 0 = the assistant said it isn't sure
    frames      TEXT,                        -- JSON list of frame names shown to the AI
    latency_ms  INTEGER
);
"""

QUALITY_FIELDS = ("sharpness", "brightness", "contrast", "edge_density", "novelty_bits", "dhash")


class MediaDB:
    def __init__(self, path):
        # One connection shared by the web server and the background threads,
        # protected by a lock (SQLite allows one writer at a time anyway).
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")   # needed for ON DELETE CASCADE
            self._conn.execute("PRAGMA journal_mode = WAL")  # readers don't block the writer
            self._conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ writing

    def add_frame(self, name, meta):
        """Insert a saved frame (meta = the content of its .json file). Ignored if already there."""
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT OR IGNORE INTO frames (name, taken_at, enhanced, {', '.join(QUALITY_FIELDS)}) "
                f"VALUES (?, ?, ?, {', '.join('?' * len(QUALITY_FIELDS))})",
                (name, meta["time"], json.dumps(meta.get("enhanced", [])),
                 *(meta.get(f) for f in QUALITY_FIELDS)),
            )
        if "analysis" in meta:
            self.add_analysis(name, meta["analysis"])

    def add_analysis(self, name, analysis, analysed_at=None):
        """Store the text and objects found in a frame (replaces any previous analysis)."""
        with self._lock, self._conn:
            frame_id = self._frame_id(name)
            if frame_id is None:
                return
            self._conn.execute("DELETE FROM texts WHERE frame_id = ?", (frame_id,))
            self._conn.execute("DELETE FROM texts_fts WHERE frame_id = ?", (frame_id,))
            self._conn.execute("DELETE FROM objects WHERE frame_id = ?", (frame_id,))
            for t in analysis["text"]:
                self._conn.execute("INSERT INTO texts VALUES (?, ?, ?, ?, ?)",
                                   (frame_id, t["text"], t["confidence"], t["position"], t["area"]))
                self._conn.execute("INSERT INTO texts_fts (text, frame_id) VALUES (?, ?)", (t["text"], frame_id))
            for o in analysis["objects"]:
                self._conn.execute("INSERT INTO objects VALUES (?, ?, ?, ?, ?)",
                                   (frame_id, o["label"], o["confidence"], o["position"], o["area"]))
            timing = analysis.get("timing_ms", {})
            self._conn.execute("UPDATE frames SET analysed_at = ?, ocr_ms = ?, objects_ms = ? WHERE id = ?",
                               (analysed_at or time.time(), timing.get("ocr"), timing.get("objects"), frame_id))

    def add_embedding(self, name, model, vector):
        with self._lock, self._conn:
            frame_id = self._frame_id(name)
            if frame_id is not None:
                self._conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                                   (frame_id, model, np.asarray(vector, np.float32).tobytes()))

    def add_question(self, question, answer, language, confident, frames, latency_ms):
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO questions (asked_at, language, question, answer, confident, frames, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (time.time(), language, question, answer, int(confident), json.dumps(frames), latency_ms))

    def recent_questions(self, limit=20):
        with self._lock:
            rows = self._conn.execute("SELECT * FROM questions ORDER BY asked_at DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "confident": bool(r["confident"]), "frames": json.loads(r["frames"] or "[]")}
                for r in rows]

    def delete_frame(self, name):
        with self._lock, self._conn:
            frame_id = self._frame_id(name)
            if frame_id is not None:
                # texts_fts is a virtual table: no foreign key, delete by hand.
                self._conn.execute("DELETE FROM texts_fts WHERE frame_id = ?", (frame_id,))
                self._conn.execute("DELETE FROM frames WHERE id = ?", (frame_id,))  # cascades to the rest

    def sync_with_folder(self, frames_dir):
        """Make the database match the files: add frames missing from it, drop rows whose files are gone.

        Runs at start-up, so frames saved before Step 6 existed (or while the database
        file was deleted) are found too.
        """
        on_disk = {}
        for meta_path in frames_dir.glob("*.json"):
            try:
                on_disk[meta_path.stem] = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                continue
        with self._lock:
            in_db = {r["name"]: r["analysed_at"] for r in self._conn.execute("SELECT name, analysed_at FROM frames")}
        for name in in_db.keys() - on_disk.keys():
            self.delete_frame(name)
        for name, meta in on_disk.items():
            if name not in in_db:
                self.add_frame(name, meta)
            elif in_db[name] is None and "analysis" in meta:
                self.add_analysis(name, meta["analysis"])
        return {"added": len(on_disk.keys() - in_db.keys()), "removed": len(in_db.keys() - on_disk.keys())}

    # ------------------------------------------------------------------ reading

    def stats(self):
        with self._lock:
            row = self._conn.execute(
                "SELECT (SELECT COUNT(*) FROM frames) AS frames,"
                "       (SELECT COUNT(*) FROM frames WHERE analysed_at IS NOT NULL) AS analysed,"
                "       (SELECT COUNT(*) FROM texts) AS texts,"
                "       (SELECT COUNT(*) FROM objects) AS objects,"
                "       (SELECT COUNT(*) FROM embeddings) AS embeddings").fetchone()
        return dict(row)

    def recent(self, limit=12, since=None, has_text=False, label=None):
        """Newest frames first. since = Unix time; has_text / label filter the results."""
        sql = "SELECT * FROM frames f WHERE 1=1"
        args = []
        if since is not None:
            sql += " AND f.taken_at >= ?"
            args.append(since)
        if has_text:
            sql += " AND EXISTS (SELECT 1 FROM texts t WHERE t.frame_id = f.id)"
        if label:
            sql += " AND EXISTS (SELECT 1 FROM objects o WHERE o.frame_id = f.id AND o.label = ?)"
            args.append(label)
        sql += " ORDER BY f.taken_at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
            return [self._frame_dict(r) for r in rows]

    def frames_without_embedding(self, limit=20, model=None):
        """Frames with no vector (or none from `model`, e.g. after the model or its preparation changed)."""
        same_model = " AND e.model = ?" if model else ""
        args = ([model] if model else []) + [limit]
        with self._lock:
            return [r["name"] for r in self._conn.execute(
                f"SELECT name FROM frames f WHERE NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.frame_id = f.id{same_model}) "
                "ORDER BY taken_at DESC LIMIT ?", args)]

    def drop_embeddings_except(self, model):
        """Delete vectors made by another model version: they can't be compared with the current ones."""
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM embeddings WHERE model != ?", (model,)).rowcount

    def search_text(self, query, since=None, limit=20, any_word=False):
        """Frames whose OCR text contains all the words of the query (word starts count: 'secour' finds 'secours').

        any_word=True: at least one of the words is enough (used for the keywords of a spoken question).
        Returns {frame_id: score 0..1}. Ranking uses FTS5's bm25 (rarer words and
        shorter texts rank higher).
        """
        words = re.findall(r"\w+", query)
        if not words:
            return {}
        # Quoted: the user's words can't break the query syntax.
        match = (" OR " if any_word else " ").join(f'"{w}"*' for w in words)
        # Two steps, because SQLite only allows bm25() in a plain query on the FTS table
        # (inside a join or GROUP BY it refuses): rank the matching texts, then filter by time.
        with self._lock:
            hits = self._conn.execute(
                "SELECT frame_id, bm25(texts_fts) AS rank FROM texts_fts WHERE texts_fts MATCH ? ORDER BY rank",
                (match,)).fetchall()
            allowed = None
            if since is not None:
                allowed = {r["id"] for r in self._conn.execute("SELECT id FROM frames WHERE taken_at >= ?", (since,))}
        best = {}
        for h in hits:  # best (lowest) rank per frame; hits are already sorted best first
            if (allowed is None or h["frame_id"] in allowed) and h["frame_id"] not in best:
                best[h["frame_id"]] = h["rank"]
        ranked = list(best.items())[:limit]
        if not ranked:
            return {}
        # bm25 is negative (more negative = better match). Rescale: 1.0 for the best hit, at least 0.3 for the others.
        top = ranked[0][1] or -1.0
        return {fid: round(max(0.3, rank / top), 3) for fid, rank in ranked}

    def search_objects(self, query, since=None, limit=20):
        """Frames containing an object whose label is one of the query's words. Returns {frame_id: confidence}."""
        words = [w.lower() for w in re.findall(r"\w+", query)]
        words += [w[:-1] for w in words if w.endswith("s")]  # "chairs" -> "chair"
        if not words:
            return {}
        sql = (f"SELECT o.frame_id AS frame_id, MAX(o.confidence) AS conf FROM objects o "
               f"JOIN frames f ON f.id = o.frame_id WHERE o.label IN ({', '.join('?' * len(words))})")
        args = list(words)
        if since is not None:
            sql += " AND f.taken_at >= ?"
            args.append(since)
        sql += " GROUP BY o.frame_id ORDER BY conf DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return {r["frame_id"]: r["conf"] for r in self._conn.execute(sql, args)}

    def search_meaning(self, query_vector, since=None, limit=20, model=None):
        """Frames whose image embedding is closest to the query's (cosine similarity).

        Brute force: compare with every stored vector. With the 30-minute retention there
        are at most a few hundred frames, so this takes about a millisecond; an index
        (FAISS, pgvector) only pays off with hundreds of thousands of vectors.
        Returns {frame_id: similarity}.
        """
        sql = "SELECT e.frame_id, e.vector FROM embeddings e JOIN frames f ON f.id = e.frame_id WHERE 1=1"
        args = []
        if since is not None:
            sql += " AND f.taken_at >= ?"
            args.append(since)
        if model is not None:  # only vectors from the same model version are comparable
            sql += " AND e.model = ?"
            args.append(model)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        if not rows:
            return {}
        ids = [r["frame_id"] for r in rows]
        matrix = np.stack([np.frombuffer(r["vector"], np.float32) for r in rows])
        sims = matrix @ np.asarray(query_vector, np.float32)   # vectors are normalised: dot product = cosine
        order = np.argsort(-sims)[:limit]
        return {ids[i]: round(float(sims[i]), 4) for i in order}

    def frames_by_id(self, frame_ids):
        if not frame_ids:
            return {}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM frames WHERE id IN ({', '.join('?' * len(frame_ids))})", list(frame_ids)).fetchall()
            return {r["id"]: self._frame_dict(r) for r in rows}

    # ------------------------------------------------------------------ helpers

    def _frame_id(self, name):
        row = self._conn.execute("SELECT id FROM frames WHERE name = ?", (name,)).fetchone()
        return row["id"] if row else None

    def _frame_dict(self, row):
        """A frame row + its texts and objects, in the same shape as the .json files (for the dashboard)."""
        frame = {"id": row["id"], "name": row["name"], "time": row["taken_at"],
                 "url": f"/frames/{row['name']}.jpg",
                 "enhanced": json.loads(row["enhanced"] or "[]"),
                 **{f: row[f] for f in QUALITY_FIELDS}}
        if frame["enhanced"]:
            frame["original_url"] = f"/frames/{row['name']}.orig.jpg"
        if row["analysed_at"] is not None:
            texts = self._conn.execute(
                "SELECT text, confidence, position, area FROM texts WHERE frame_id = ?", (row["id"],)).fetchall()
            objects = self._conn.execute(
                "SELECT label, confidence, position, area FROM objects WHERE frame_id = ?", (row["id"],)).fetchall()
            frame["analysis"] = {"text": [dict(t) for t in texts], "objects": [dict(o) for o in objects],
                                 "timing_ms": {"ocr": row["ocr_ms"], "objects": row["objects_ms"]}}
        return frame
