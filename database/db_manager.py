import sqlite3
import json
import os
from datetime import datetime, timedelta


class DatabaseManager:
    """Minimal SQLite database manager for sentiment analysis results."""

    def __init__(self, db_path: str = "data/sentiment.db"):
        self.db_path = db_path
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_database(self):
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    total_posts INTEGER NOT NULL,
                    results_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracked_videos (
                    topic TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (topic, video_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_comments (
                    topic TEXT NOT NULL,
                    comment_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (topic, comment_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracking_meta (
                    topic TEXT PRIMARY KEY,
                    last_video_search_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_items (
                    comment_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    video_title TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    url TEXT NOT NULL,
                    split TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stance_labels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comment_id TEXT NOT NULL,
                    claim TEXT NOT NULL,
                    label TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(comment_id, claim)
                )
                """
            )
            conn.commit()

    def store_analysis_results(self, topic: str, sentiment_results):
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO analyses (topic, created_at, total_posts, results_json) VALUES (?, ?, ?, ?)",
                (
                    topic,
                    datetime.now().isoformat(),
                    len(sentiment_results) if sentiment_results else 0,
                    json.dumps(sentiment_results, default=str),
                ),
            )
            conn.commit()

    def get_search_history(self, limit: int = 20):
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id, topic, created_at, total_posts FROM analyses ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_platform_statistics(self):
        return {}

    def get_sentiment_trends(self, topic: str = None, days: int = 7):
        since = (datetime.now() - timedelta(days=days)).isoformat()
        with self._get_conn() as conn:
            if topic:
                rows = conn.execute(
                    "SELECT topic, created_at, total_posts FROM analyses WHERE topic = ? AND created_at >= ? ORDER BY created_at ASC",
                    (topic, since),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT topic, created_at, total_posts FROM analyses WHERE created_at >= ? ORDER BY created_at ASC",
                    (since,),
                ).fetchall()
            return [dict(r) for r in rows]

    def export_analysis_data(self, topic: str, format_type: str = "json"):
        return {"url": "", "filename": f"{topic}.{format_type}"}

    def get_tracked_videos(self, topic: str):
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT video_id FROM tracked_videos WHERE topic = ?",
                (topic,),
            ).fetchall()
            return [r["video_id"] for r in rows]

    def save_tracked_videos(self, topic: str, video_ids):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            for vid in video_ids:
                conn.execute(
                    "INSERT OR IGNORE INTO tracked_videos (topic, video_id, added_at) VALUES (?, ?, ?)",
                    (topic, vid, now),
                )
            conn.commit()

    def get_seen_comment_ids(self, topic: str):
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT comment_id FROM seen_comments WHERE topic = ?",
                (topic,),
            ).fetchall()
            return {r["comment_id"] for r in rows}

    def save_seen_comments(self, topic: str, comments):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            for c in comments:
                cid = c.get("id")
                if not cid:
                    continue
                vid = c.get("video_id", "")
                conn.execute(
                    "INSERT OR IGNORE INTO seen_comments (topic, comment_id, video_id, created_at) VALUES (?, ?, ?, ?)",
                    (topic, cid, vid, c.get("created_at", now)),
                )
            conn.commit()

    def get_last_video_search_at(self, topic: str):
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT last_video_search_at FROM tracking_meta WHERE topic = ?",
                (topic,),
            ).fetchone()
            return row["last_video_search_at"] if row else None

    def set_last_video_search_at(self, topic: str, ts: str):
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO tracking_meta (topic, last_video_search_at) VALUES (?, ?)
                ON CONFLICT(topic) DO UPDATE SET last_video_search_at = excluded.last_video_search_at
                """,
                (topic, ts),
            )
            conn.commit()

    def get_existing_video_splits(self):
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT video_id, split FROM eval_items"
            ).fetchall()
            return {r["video_id"]: r["split"] for r in rows}

    def sync_eval_items_from_analyses(self, topic: str = None, tuning_ratio: float = 0.3, seed: int = 42):
        """Import stored relevant YouTube comments into eval_items with a fixed by-video split."""
        from evaluation import detect_language, extract_video_id, split_by_video

        with self._get_conn() as conn:
            if topic:
                rows = conn.execute(
                    "SELECT topic, created_at, results_json FROM analyses WHERE topic = ? ORDER BY id DESC",
                    (topic,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT topic, created_at, results_json FROM analyses ORDER BY id DESC"
                ).fetchall()

        candidates = []
        seen_cids = set()
        for row in rows:
            try:
                items = json.loads(row["results_json"] or "[]")
            except Exception:
                continue
            for item in items:
                if (item.get("platform") or "").lower() != "youtube":
                    continue
                cid = str(item.get("id") or "").strip()
                text = str(item.get("text") or "").strip()
                if not cid or not text or cid in seen_cids:
                    continue
                seen_cids.add(cid)
                vid = extract_video_id(item)
                candidates.append(
                    {
                        "comment_id": cid,
                        "video_id": vid,
                        "video_title": str(item.get("video_title") or ""),
                        "topic": str(item.get("topic") or row["topic"] or ""),
                        "text": text,
                        "language": str(item.get("language") or "").strip() or detect_language(text),
                        "url": str(item.get("url") or ""),
                        "created_at": str(item.get("created_at") or row["created_at"] or datetime.now().isoformat()),
                    }
                )

        existing_splits = self.get_existing_video_splits()
        video_splits = split_by_video(
            candidates,
            existing_video_splits=existing_splits,
            tuning_ratio=tuning_ratio,
            seed=seed,
        )

        inserted = 0
        with self._get_conn() as conn:
            for item in candidates:
                split = video_splits[item["video_id"]]
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO eval_items
                        (comment_id, video_id, video_title, topic, text, language, url, split, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["comment_id"],
                        item["video_id"],
                        item["video_title"],
                        item["topic"],
                        item["text"],
                        item["language"],
                        item["url"],
                        split,
                        item["created_at"],
                    ),
                )
                inserted += cur.rowcount
            conn.commit()

        return {
            "candidates_found": len(candidates),
            "inserted": inserted,
            "total_videos": len(video_splits),
        }

    def get_eval_progress(self, claim: str, topic: str = None):
        with self._get_conn() as conn:
            if topic:
                total_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_items,
                        SUM(CASE WHEN split = 'tuning' THEN 1 ELSE 0 END) AS tuning_total,
                        SUM(CASE WHEN split = 'test' THEN 1 ELSE 0 END) AS test_total
                    FROM eval_items
                    WHERE topic = ?
                    """,
                    (topic,),
                ).fetchone()
                labelled_row = conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN l.label != 'SKIP' AND e.split = 'tuning' THEN 1 ELSE 0 END) AS tuning_labelled,
                        SUM(CASE WHEN l.label != 'SKIP' AND e.split = 'test' THEN 1 ELSE 0 END) AS test_labelled,
                        SUM(CASE WHEN l.label = 'SKIP' THEN 1 ELSE 0 END) AS skipped
                    FROM stance_labels l
                    JOIN eval_items e ON e.comment_id = l.comment_id
                    WHERE l.claim = ? AND e.topic = ?
                    """,
                    (claim, topic),
                ).fetchone()
            else:
                total_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_items,
                        SUM(CASE WHEN split = 'tuning' THEN 1 ELSE 0 END) AS tuning_total,
                        SUM(CASE WHEN split = 'test' THEN 1 ELSE 0 END) AS test_total
                    FROM eval_items
                    """
                ).fetchone()
                labelled_row = conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN l.label != 'SKIP' AND e.split = 'tuning' THEN 1 ELSE 0 END) AS tuning_labelled,
                        SUM(CASE WHEN l.label != 'SKIP' AND e.split = 'test' THEN 1 ELSE 0 END) AS test_labelled,
                        SUM(CASE WHEN l.label = 'SKIP' THEN 1 ELSE 0 END) AS skipped
                    FROM stance_labels l
                    JOIN eval_items e ON e.comment_id = l.comment_id
                    WHERE l.claim = ?
                    """,
                    (claim,),
                ).fetchone()

        return {
            "total_items": int(total_row["total_items"] or 0),
            "tuning_total": int(total_row["tuning_total"] or 0),
            "test_total": int(total_row["test_total"] or 0),
            "tuning_labelled": int(labelled_row["tuning_labelled"] or 0),
            "test_labelled": int(labelled_row["test_labelled"] or 0),
            "skipped": int(labelled_row["skipped"] or 0),
        }

    def get_next_unlabelled_item(self, claim: str, topic: str = None):
        with self._get_conn() as conn:
            if topic:
                row = conn.execute(
                    """
                    SELECT e.comment_id, e.video_id, e.video_title, e.topic, e.text, e.language, e.url, e.split
                    FROM eval_items e
                    LEFT JOIN stance_labels l
                        ON l.comment_id = e.comment_id AND l.claim = ?
                    WHERE l.comment_id IS NULL AND e.topic = ?
                    ORDER BY e.split DESC, e.rowid ASC
                    LIMIT 1
                    """,
                    (claim, topic),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT e.comment_id, e.video_id, e.video_title, e.topic, e.text, e.language, e.url, e.split
                    FROM eval_items e
                    LEFT JOIN stance_labels l
                        ON l.comment_id = e.comment_id AND l.claim = ?
                    WHERE l.comment_id IS NULL
                    ORDER BY e.split DESC, e.rowid ASC
                    LIMIT 1
                    """,
                    (claim,),
                ).fetchone()
        return dict(row) if row else None

    def save_stance_label(self, comment_id: str, claim: str, label: str):
        label_up = (label or "").strip().upper()
        if label_up not in {"SUPPORTS", "OPPOSES", "UNCLEAR", "SKIP"}:
            raise ValueError(f"Invalid label: {label}")
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            exists = conn.execute(
                "SELECT 1 FROM eval_items WHERE comment_id = ?",
                (comment_id,),
            ).fetchone()
            if not exists:
                raise ValueError(f"Unknown comment_id: {comment_id}")
            conn.execute(
                """
                INSERT INTO stance_labels (comment_id, claim, label, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(comment_id, claim) DO UPDATE SET
                    label = excluded.label,
                    updated_at = excluded.updated_at
                """,
                (comment_id, claim, label_up, now),
            )
            conn.commit()

    def undo_last_stance_label(self, claim: str):
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT l.id, l.comment_id, l.label,
                       e.video_id, e.video_title, e.topic, e.text, e.language, e.url, e.split
                FROM stance_labels l
                JOIN eval_items e ON e.comment_id = l.comment_id
                WHERE l.claim = ?
                ORDER BY l.updated_at DESC, l.id DESC
                LIMIT 1
                """,
                (claim,),
            ).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM stance_labels WHERE id = ?", (row["id"],))
            conn.commit()
            item = dict(row)
            item.pop("id", None)
            item.pop("label", None)
            return item

    def get_labeled_eval_rows(self, claim: str, split: str = None):
        with self._get_conn() as conn:
            if split:
                rows = conn.execute(
                    """
                    SELECT e.comment_id, e.video_id, e.video_title, e.topic, e.text, e.language, e.url, e.split, l.label
                    FROM stance_labels l
                    JOIN eval_items e ON e.comment_id = l.comment_id
                    WHERE l.claim = ? AND e.split = ? AND l.label != 'SKIP'
                    ORDER BY l.id ASC
                    """,
                    (claim, split),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT e.comment_id, e.video_id, e.video_title, e.topic, e.text, e.language, e.url, e.split, l.label
                    FROM stance_labels l
                    JOIN eval_items e ON e.comment_id = l.comment_id
                    WHERE l.claim = ? AND l.label != 'SKIP'
                    ORDER BY l.id ASC
                    """,
                    (claim,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_eval_topics(self):
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT topic, COUNT(*) AS count FROM eval_items GROUP BY topic ORDER BY count DESC"
            ).fetchall()
            return [dict(r) for r in rows]
