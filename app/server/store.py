"""SQLite 存储层：设置、会话、音频文件、转写段、说话人。"""
import datetime
import json
import os
import sqlite3
import threading

DATA_DIR = os.environ.get("AUDIOLOG_DATA", "/data")
DB_PATH = os.path.join(DATA_DIR, "audiolog.db")

DEFAULT_SETTINGS = {
    "mode": "always",           # always | schedule | off
    "days": [0, 1, 2, 3, 4, 5, 6],  # 0=周一 .. 6=周日
    "start": "09:00",
    "end": "22:00",
    # ---- 大模型总结配置 ----
    "llm_base_url": "https://api.deepseek.com/v1",
    "llm_model": "deepseek-chat",
    "llm_api_key": "",
    "summary_dir": "/summary",
    "summary_auto": True,
    "summary_daily_time": "00:10",
    # ---- 语音识别模型配置 ----
    "asr_backend": "qwen",      # qwen | sensevoice
    "qwen_size": "1.7b",        # 1.7b | 0.6b
    "model_initialized": False, # 首次启动按硬件推荐模型自动初始化一次
    # ---- 采集设备（只支持 USB 麦克风）----
    "mic_device": "",           # 空=自动选择第一个 USB 麦克风
}

SCHEDULE_KEYS = ("mode", "days", "start", "end")
SUMMARY_SETTING_KEYS = ("llm_base_url", "llm_model", "llm_api_key", "summary_dir",
                        "summary_auto", "summary_daily_time")
ASR_SETTING_KEYS = ("asr_backend", "qwen_size", "model_initialized")
MIC_SETTING_KEYS = ("mic_device",)

_lock = threading.RLock()
_conn = None


def _init(c):
    c.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT, ended_at TEXT, status TEXT DEFAULT 'recording');
        CREATE TABLE IF NOT EXISTS audio_files(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER, path TEXT, start_ms INTEGER, end_ms INTEGER,
            compressed INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS segments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER, audio_file_id INTEGER,
            abs_start_ms INTEGER, abs_end_ms INTEGER, offset_ms INTEGER,
            speaker INTEGER, text TEXT, ts TEXT);
        CREATE TABLE IF NOT EXISTS speakers(slot INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE IF NOT EXISTS summaries(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, period_key TEXT, content TEXT, path TEXT,
            created_at TEXT, updated_at TEXT, model TEXT, stats TEXT,
            UNIQUE(kind, period_key));
        CREATE INDEX IF NOT EXISTS idx_seg_ts ON segments(ts);
        CREATE INDEX IF NOT EXISTS idx_seg_session ON segments(session_id);
        """
    )
    for i in range(1, 5):
        c.execute("INSERT OR IGNORE INTO speakers(slot, name) VALUES(?, ?)", (i, "说话人%d" % i))
    _ensure_column(c, "audio_files", "transcribed", "transcribed INTEGER DEFAULT 0")
    _ensure_column(c, "segments", "source", "source TEXT DEFAULT 'live'")
    _ensure_column(c, "segments", "category", "category TEXT")
    c.commit()


def _ensure_column(c, table, col, ddl):
    cols = [r[1] for r in c.execute("PRAGMA table_info(%s)" % table).fetchall()]
    if col not in cols:
        c.execute("ALTER TABLE %s ADD COLUMN %s" % (table, ddl))


def db():
    global _conn
    if _conn is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _init(_conn)
    return _conn


def get_settings():
    with _lock:
        rows = db().execute("SELECT k, v FROM settings").fetchall()
    s = dict(DEFAULT_SETTINGS)
    for r in rows:
        try:
            s[r["k"]] = json.loads(r["v"])
        except Exception:
            pass
    return s


def set_settings(new):
    s = get_settings()
    for k in DEFAULT_SETTINGS.keys():
        if k in new:
            s[k] = new[k]
    with _lock:
        c = db()
        for k, v in s.items():
            c.execute("INSERT INTO settings(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                      (k, json.dumps(v, ensure_ascii=False)))
        c.commit()
    return s


# ---------- speakers ----------

def get_speakers():
    with _lock:
        rows = db().execute("SELECT slot, name FROM speakers ORDER BY slot").fetchall()
    return [{"slot": r["slot"], "name": r["name"]} for r in rows]


def set_speaker(slot, name):
    name = (name or "").strip()[:32] or ("说话人%d" % slot)
    with _lock:
        c = db()
        c.execute("UPDATE speakers SET name=? WHERE slot=?", (name, slot))
        c.commit()
    return {"slot": slot, "name": name}


# ---------- sessions ----------

def create_session(started: datetime.datetime):
    with _lock:
        c = db()
        cur = c.execute("INSERT INTO sessions(started_at, status) VALUES(?, 'recording')",
                        (started.strftime("%Y-%m-%d %H:%M:%S"),))
        c.commit()
        return cur.lastrowid


def end_session(session_id):
    with _lock:
        c = db()
        c.execute("UPDATE sessions SET ended_at=?, status='done' WHERE id=?",
                  (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), session_id))
        c.commit()


def get_session(session_id):
    with _lock:
        r = db().execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
    return dict(r) if r else None


def cleanup_open_sessions():
    """服务重启时把上次残留的 recording 会话标记为结束。"""
    with _lock:
        c = db()
        c.execute("UPDATE sessions SET status='done', ended_at=COALESCE(ended_at, started_at) WHERE status='recording'")
        c.commit()


def list_sessions(date=None, limit=40):
    with _lock:
        c = db()
        if date:
            rows = c.execute(
                """SELECT s.id, s.started_at, s.ended_at, s.status,
                          (SELECT COUNT(*) FROM segments g WHERE g.session_id=s.id) AS n
                   FROM sessions s WHERE s.started_at LIKE ? ORDER BY s.id DESC LIMIT ?""",
                (date + "%", limit)).fetchall()
        else:
            rows = c.execute(
                """SELECT s.id, s.started_at, s.ended_at, s.status,
                          (SELECT COUNT(*) FROM segments g WHERE g.session_id=s.id) AS n
                   FROM sessions s ORDER BY s.id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


# ---------- audio files ----------

def add_audio_file(session_id, path, start_ms):
    with _lock:
        c = db()
        cur = c.execute("INSERT INTO audio_files(session_id, path, start_ms) VALUES(?, ?, ?)",
                        (session_id, path, start_ms))
        c.commit()
        return cur.lastrowid


def update_audio_file(file_id, path, compressed):
    with _lock:
        c = db()
        c.execute("UPDATE audio_files SET path=?, compressed=? WHERE id=?", (path, compressed, file_id))
        c.commit()


def get_audio_file(file_id):
    with _lock:
        r = db().execute("SELECT * FROM audio_files WHERE id=?", (file_id,)).fetchone()
    return dict(r) if r else None


# ---------- 离线批量转写 ----------

def uncompressed_files():
    with _lock:
        rows = db().execute(
            "SELECT * FROM audio_files WHERE COALESCE(compressed,0)=0 AND path LIKE '%.wav'").fetchall()
    return [dict(r) for r in rows]


def files_pending_transcribe():
    with _lock:
        rows = db().execute(
            "SELECT id FROM audio_files WHERE compressed=1 AND COALESCE(transcribed,0)=0 ORDER BY id").fetchall()
    return [r["id"] for r in rows]


def mark_transcribed(file_id):
    with _lock:
        c = db()
        c.execute("UPDATE audio_files SET transcribed=1 WHERE id=?", (file_id,))
        c.commit()


def replace_file_segments(file_id, session_id, rows):
    """用离线整段转写结果替换该分片此前的实时段落。rows: [{abs_start_ms, abs_end_ms, offset_ms, speaker, text, ts}]"""
    with _lock:
        c = db()
        c.execute("DELETE FROM segments WHERE audio_file_id=?", (file_id,))
        for r in rows:
            c.execute(
                """INSERT INTO segments(session_id, audio_file_id, abs_start_ms, abs_end_ms, offset_ms,
                                        speaker, text, ts, source) VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'batch')""",
                (session_id, file_id, r["abs_start_ms"], r["abs_end_ms"], r["offset_ms"],
                 r["speaker"], r["text"], r["ts"]))
        c.commit()


# ---------- segments ----------

def add_segment(session_id, audio_file_id, abs_start_ms, abs_end_ms, offset_ms, speaker, text, ts):
    with _lock:
        c = db()
        cur = c.execute(
            """INSERT INTO segments(session_id, audio_file_id, abs_start_ms, abs_end_ms, offset_ms, speaker, text, ts)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, audio_file_id, abs_start_ms, abs_end_ms, offset_ms, speaker, text, ts))
        c.commit()
        return cur.lastrowid


def _seg_dict(r):
    keys = r.keys()
    return {
        "id": r["id"], "session_id": r["session_id"], "audio_file_id": r["audio_file_id"],
        "ts": r["ts"], "speaker": r["speaker"], "speaker_name": r["speaker_name"],
        "text": r["text"], "offset_ms": r["offset_ms"],
        "abs_start_ms": r["abs_start_ms"], "abs_end_ms": r["abs_end_ms"],
        "category": (r["category"] if "category" in keys else None),
    }


def recent_session_segments(session_id, limit=40):
    with _lock:
        rows = db().execute(
            """SELECT g.*, COALESCE(sp.name, '说话人' || g.speaker) AS speaker_name
               FROM segments g LEFT JOIN speakers sp ON sp.slot = g.speaker
               WHERE g.session_id = ? ORDER BY g.abs_start_ms DESC, g.id DESC LIMIT ?""",
            (session_id, limit)).fetchall()
    out = [_seg_dict(r) for r in rows]
    out.reverse()
    return out


def session_segments(session_id):
    with _lock:
        rows = db().execute(
            """SELECT g.*, COALESCE(sp.name, '说话人' || g.speaker) AS speaker_name
               FROM segments g LEFT JOIN speakers sp ON sp.slot = g.speaker
               WHERE g.session_id = ? ORDER BY g.abs_start_ms ASC, g.id ASC""",
            (session_id,)).fetchall()
    return [_seg_dict(r) for r in rows]


def search(q="", date_from=None, date_to=None, limit=300, hide_invalid=False):
    sql = """SELECT g.*, COALESCE(sp.name, '说话人' || g.speaker) AS speaker_name
             FROM segments g LEFT JOIN speakers sp ON sp.slot = g.speaker WHERE 1=1"""
    args = []
    if q:
        sql += " AND g.text LIKE ?"
        args.append("%" + q + "%")
    if date_from:
        sql += " AND g.ts >= ?"
        args.append(date_from + " 00:00:00")
    if date_to:
        sql += " AND g.ts <= ?"
        args.append(date_to + " 23:59:59")
    if hide_invalid:
        sql += " AND (g.category IS NULL OR g.category='useful')"
    sql += " ORDER BY g.ts DESC, g.id DESC LIMIT ?"
    args.append(limit)
    with _lock:
        rows = db().execute(sql, args).fetchall()
    return [_seg_dict(r) for r in rows]


# ---------- 段落分类（无效消息识别） ----------

def segments_between(ts_from, ts_to, only_missing_category=False):
    """ts_from <= ts < ts_to 的段落（含说话人名字与类别）。"""
    sql = """SELECT g.*, COALESCE(sp.name, '说话人' || g.speaker) AS speaker_name
             FROM segments g LEFT JOIN speakers sp ON sp.slot = g.speaker
             WHERE g.ts >= ? AND g.ts < ?"""
    if only_missing_category:
        sql += " AND (g.category IS NULL OR g.category='')"
    sql += " ORDER BY g.ts ASC, g.id ASC"
    with _lock:
        rows = db().execute(sql, (ts_from, ts_to)).fetchall()
    return [_seg_dict(r) for r in rows]


def set_segments_category(pairs):
    """pairs: [(category, segment_id), ...]"""
    if not pairs:
        return 0
    with _lock:
        c = db()
        c.executemany("UPDATE segments SET category=? WHERE id=?", pairs)
        c.commit()
    return len(pairs)


def category_counts(ts_from, ts_to):
    with _lock:
        rows = db().execute(
            """SELECT COALESCE(category,'') AS cat, COUNT(*) AS n FROM segments
               WHERE ts >= ? AND ts < ? GROUP BY COALESCE(category,'')""",
            (ts_from, ts_to)).fetchall()
    return {(r["cat"] or ""): r["n"] for r in rows}


# ---------- 总结 ----------

def get_summary(kind, period_key):
    with _lock:
        r = db().execute("SELECT * FROM summaries WHERE kind=? AND period_key=?",
                         (kind, period_key)).fetchone()
    return dict(r) if r else None


def get_summary_by_id(sid):
    with _lock:
        r = db().execute("SELECT * FROM summaries WHERE id=?", (sid,)).fetchone()
    return dict(r) if r else None


def upsert_summary(kind, period_key, content, path, model, stats):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stats_json = json.dumps(stats or {}, ensure_ascii=False)
    with _lock:
        c = db()
        old = c.execute("SELECT id, created_at FROM summaries WHERE kind=? AND period_key=?",
                        (kind, period_key)).fetchone()
        if old:
            c.execute("""UPDATE summaries SET content=?, path=?, updated_at=?, model=?, stats=?
                         WHERE id=?""",
                      (content, path, now, model, stats_json, old["id"]))
            sid = old["id"]
        else:
            cur = c.execute(
                """INSERT INTO summaries(kind, period_key, content, path, created_at, updated_at, model, stats)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
                (kind, period_key, content, path, now, now, model, stats_json))
            sid = cur.lastrowid
        c.commit()
    return sid


def list_summaries(kind=None, limit=100):
    sql = """SELECT id, kind, period_key, path, created_at, updated_at, model, stats
             FROM summaries"""
    args = []
    if kind:
        sql += " WHERE kind=?"
        args.append(kind)
    sql += " ORDER BY period_key DESC, id DESC LIMIT ?"
    args.append(limit)
    with _lock:
        rows = db().execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["stats"] = json.loads(d.get("stats") or "{}")
        except Exception:
            d["stats"] = {}
        out.append(d)
    return out


def list_summary_periods(kind, like_prefix):
    """返回某 kind 下 period_key 以 like_prefix 开头的所有总结（含 content），按 key 排序。"""
    with _lock:
        rows = db().execute(
            "SELECT period_key, content FROM summaries WHERE kind=? AND period_key LIKE ? ORDER BY period_key",
            (kind, like_prefix + "%")).fetchall()
    return [dict(r) for r in rows]


def delete_summary(sid):
    with _lock:
        c = db()
        c.execute("DELETE FROM summaries WHERE id=?", (sid,))
        c.commit()
