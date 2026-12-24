"""每日 / 每月 / 每年总结：无效消息分类 + 大模型总结 + Markdown 落盘。

流程（每日）：
  1. 取当天全部转写段落 → 交大模型逐条分类（useful / lyrics / tv / douyin / reading_pen / other_noise）→ 写入 segments.category
  2. 只把 category='useful' 的段落整理成文字 → 大模型提取要点 → 合并成结构化总结
  3. 写入 summaries 表 + 保存 Markdown 到 summary_dir/{daily|monthly|yearly}/
月总结由当月每日总结归并；年总结由当年月总结（缺失时用每日总结）归并。
"""
import asyncio
import datetime
import json
import os
import threading
import time

import llm
import store

CATEGORY_LABELS = {
    "useful": "有用",
    "lyrics": "歌词",
    "tv": "电视",
    "douyin": "抖音",
    "reading_pen": "点读笔",
    "other_noise": "噪音",
}
VALID_CATS = set(CATEGORY_LABELS.keys())

KIND_TITLES = {"daily": "每日总结", "monthly": "月度总结", "yearly": "年度总结"}
KIND_SECTIONS = {
    "daily": ["当日要点", "待办与约定", "重要信息", "按说话人归纳"],
    "monthly": ["本月要点", "持续待办与约定", "重要信息", "按说话人归纳"],
    "yearly": ["全年要点", "长期待办与约定", "重要信息", "按说话人归纳"],
}
SUBDIR = {"daily": "daily", "monthly": "monthly", "yearly": "yearly"}
# 总结输出到应用共享目录（容器内挂载点 /summary；宿主可见路径通过 AUDIOLOG_SHARE_PATH 传入）
SUMMARY_ROOT = (os.environ.get("AUDIOLOG_SUMMARY_ROOT", "/summary") or "/summary").rstrip("/") or "/summary"
SHARE_PATH = (os.environ.get("AUDIOLOG_SHARE_PATH", "") or "").strip().rstrip("/")

STATUS = {
    "running": False, "kind": "", "period": "", "stage": "", "message": "",
    "error": "", "started_at": "", "finished_at": "",
}
_status_lock = threading.Lock()
_run_lock = asyncio.Lock()


def get_status():
    with _status_lock:
        return dict(STATUS)


def _set_status(**kw):
    with _status_lock:
        STATUS.update(kw)


def _log(msg):
    try:
        d = os.path.join(store.DATA_DIR, "logs")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "summary.log"), "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (datetime.datetime.now().strftime("%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


def get_llm_cfg():
    s = store.get_settings()
    return {
        "base_url": (s.get("llm_base_url") or os.environ.get("AUDIOLOG_LLM_BASE_URL") or "").strip(),
        "api_key": (s.get("llm_api_key") or os.environ.get("AUDIOLOG_LLM_API_KEY") or "").strip(),
        "model": (s.get("llm_model") or os.environ.get("AUDIOLOG_LLM_MODEL") or "").strip(),
    }


# ---------------- 周期工具 ----------------

def default_period(kind, now=None):
    now = now or datetime.datetime.now()
    if kind == "daily":
        return (now.date() - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
    if kind == "monthly":
        return (now.replace(day=1) - datetime.timedelta(days=1)).strftime("%Y-%m")
    if kind == "yearly":
        return str(now.year - 1)
    raise ValueError("kind 非法")


def period_bounds(kind, key):
    """返回 (start_ts, end_ts, label_zh)。start 含，end 不含。"""
    if kind == "daily":
        d = datetime.datetime.strptime(key, "%Y-%m-%d")
        end = d + datetime.timedelta(days=1)
        label = "%d年%d月%d日" % (d.year, d.month, d.day)
    elif kind == "monthly":
        d = datetime.datetime.strptime(key, "%Y-%m")
        end = (d.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
        label = "%d年%d月" % (d.year, d.month)
    elif kind == "yearly":
        y = int(key)
        d = datetime.datetime(y, 1, 1)
        end = datetime.datetime(y + 1, 1, 1)
        label = "%d年" % y
    else:
        raise ValueError("kind 非法")
    return d.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S"), label


# ---------------- 无效消息分类 ----------------

CLASSIFY_SYSTEM = """你是家庭环境录音的文本分类助手。输入是房间麦克风录到的转写片段，里面可能混有家人对话、电视/影视台词、歌曲歌词、短视频外放音频、儿童点读笔/故事机语音和无法辨认的杂音。

请逐条判断每条属于哪一类，只能从下面 6 个里选一个：
- useful：家人之间的真实对话（聊天、商量事情、打电话、叮嘱、讨论、说事等）
- lyrics：歌曲歌词、哼唱、音乐里的人声
- tv：电视节目、影视剧台词、新闻播报、电视广告配音
- douyin：短视频外放（抖音/快手/视频号等的解说、段子、口播、带网络梗的短句、BGM 里人声）
- reading_pen：儿童点读笔、故事机、早教机、玩具或儿童音箱里的内容
- other_noise：无法归类的噪音、单字、听不清的碎片、语气词

判断提示：
- 出现成段的抒情/押韵/重复句式、明显带旋律感，偏 lyrics；
- 对话式但内容像剧情、播音腔、有“观众朋友/下面请看/本台消息”等，偏 tv；
- 语速快、句子短、带“家人们/谁懂啊/绝了/点赞关注/上热门”等，偏 douyin；
- 教孩子认字/读课文/讲故事/“小朋友跟我读”等，偏 reading_pen；
- 一家人聊日常事务、孩子、买菜、工作、钱、出行等，偏 useful。

只输出 JSON，格式：{"items":[{"id":整数,"category":"类别英文名"}]}
必须覆盖输入里的每一个 id，不要输出解释。"""


def _chunk_items(segs, max_chars=3500, max_items=40):
    batches, cur, cur_chars = [], [], 0
    for s in segs:
        line = "[%d] %s %s: %s" % (s["id"], s["ts"][11:19], s["speaker_name"], s["text"])
        n = len(line) + 1
        if cur and (cur_chars + n > max_chars or len(cur) >= max_items):
            batches.append(cur)
            cur, cur_chars = [], 0
        cur.append((s, line))
        cur_chars += n
    if cur:
        batches.append(cur)
    return batches


def _classify_batch(batch, cfg):
    """分类一批；返回 [(category, id)]。输出为空/超长/JSON 失败时自动对半拆批重试。"""
    body = "\n".join(line for _, line in batch)
    msgs = [
        {"role": "system", "content": CLASSIFY_SYSTEM},
        {"role": "user", "content": "以下是待分类的转写片段：\n" + body},
    ]
    try:
        text, _usage = llm.chat(cfg, msgs, temperature=0, max_tokens=16384, json_mode=True)
        if not (text or "").strip():
            raise llm.LLMError("模型返回空内容（可能思考过长或输出额度不足）")
        obj = llm.extract_json(text)
        items = obj.get("items") if isinstance(obj, dict) else obj
        valid_ids = {s["id"] for s, _ in batch}
        pairs = []
        for it in items or []:
            try:
                sid = int(it.get("id"))
                cat = str(it.get("category") or "").strip()
            except Exception:
                continue
            if cat not in VALID_CATS:
                cat = "other_noise"
            if sid in valid_ids:
                pairs.append((cat, sid))
        if not pairs:
            raise llm.LLMError("分类结果没有有效条目")
        return pairs
    except Exception as e:
        if len(batch) > 6:
            _log("classify batch len=%d failed (%s), splitting" % (len(batch), str(e)[:120]))
            mid = len(batch) // 2
            return _classify_batch(batch[:mid], cfg) + _classify_batch(batch[mid:], cfg)
        raise


def classify_segments(segs, cfg, reclassify=False, progress=None):
    """把类别写入 segments.category，返回 (已分类数, 失败数)。"""
    todo = [s for s in segs if reclassify or not s.get("category")]
    if not todo:
        return 0, 0
    batches = _chunk_items(todo)
    done, failed = 0, 0
    for bi, batch in enumerate(batches):
        if progress:
            progress("分类无效消息 %d/%d（%d 段）" % (bi + 1, len(batches), len(batch)))
        pairs = _classify_batch(batch, cfg)
        if pairs:
            store.set_segments_category(pairs)
            done += len(pairs)
        failed += len(batch) - len(pairs)
    _log("classified %d segs, failed %d" % (done, failed))
    return done, failed


# ---------------- 文本组织与总结 ----------------

def _transcript_lines(segs):
    return ["%s %s: %s" % (s["ts"][11:19], s["speaker_name"], s["text"]) for s in segs]


def _split_text_chunks(lines, max_chars=7000):
    chunks, cur, cur_len = [], [], 0
    for ln in lines:
        if cur and cur_len + len(ln) + 1 > max_chars:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _extract_prompt(label, part_idx, part_total):
    return [
        {"role": "system", "content": "你是细心的家庭录音整理助手。只根据给定转写提取信息，不编造。"},
        {"role": "user", "content": (
            "下面是 %s 家庭对话转写的一部分（第 %d/%d 片）。请提取其中有价值的信息，用 Markdown 简要记录：\n"
            "### 要点\n### 待办与约定\n### 重要信息\n### 按说话人\n"
            "要求：只留事件、计划、约定、待办、金额、电话、地址、人名、时间、重要观点；忽略寒暄、语气词、重复；"
            "保留说话人名字和时刻；不确定的标“（不确定）”；没有内容的小节写“无”。不要输出额外解释。\n\n"
            "转写内容：\n%s" % (label, part_idx, part_total, "{BODY}"))
         },
    ]


def _final_prompt(kind, label, source_desc, source_text):
    title = "%s %s" % (label, KIND_TITLES[kind])
    s1, s2, s3, s4 = KIND_SECTIONS[kind]
    return [
        {"role": "system", "content": "你是细心的家庭录音整理助手。只根据给定材料整理总结，不编造。"},
        {"role": "user", "content": (
            "请根据下面%s，写出 %s（简体中文、Markdown）。\n"
            "严格使用以下结构，不要增删章节标题：\n"
            "# %s\n## %s\n- ...\n## %s\n- [ ] ...\n## %s\n- ...\n## %s\n- **说话人名字**：...\n\n"
            "要求：\n"
            "- 只保留有实际信息的内容（事件、计划、约定、待办、金额、电话、地址、人名、时间、重要决定、值得记住的话）；忽略寒暄、口头禅、语气词、重复。\n"
            "- 待办与约定尽量写成“- [ ] 谁 做什么（时间）”。\n"
            "- 按说话人归纳里使用说话人名字（如“说话人1”或已改的名字）。\n"
            "- 没有内容的章节写“无”。不确定的信息标注“（不确定）”，不要编造。\n"
            "- 只输出总结正文，不要额外解释。\n\n"
            "%s：\n%s" % (source_desc, title, title, s1, s2, s3, s4, source_desc, source_text))
         },
    ]


def _merge_prompt(label, notes_text):
    return [
        {"role": "system", "content": "你是细心的家庭录音整理助手，负责合并去重。"},
        {"role": "user", "content": (
            "下面是从 %s 不同时段分别提取的要点笔记。请合并去重、按主题归类、保留时间和说话人名字，"
            "仍按「要点 / 待办与约定 / 重要信息 / 按说话人」四部分输出简洁 Markdown，没有的写“无”，不要编造，不要额外解释。\n\n"
            "%s" % (label, notes_text))
         },
    ]


def _chat_text(cfg, msgs, max_tokens=16384, temperature=0.2):
    out, usage = llm.chat(cfg, msgs, temperature=temperature, max_tokens=max_tokens)
    if not (out or "").strip():
        raise llm.LLMError("模型返回空内容（可能思考过长或输出额度不足）")
    return out.strip(), usage


def _llm_summarize(kind, label, lines_source, source_desc, cfg, progress=None):
    """lines_source: 文本行列表（原始转写或已总结片段）。返回最终 Markdown 正文。"""
    text = "\n".join(lines_source) if isinstance(lines_source, list) else str(lines_source)
    # 小体量直接一次出总结
    if len(text) <= 12000:
        if progress:
            progress("生成总结（整段一次）")
        msgs = _final_prompt(kind, label, source_desc, text)
        out, usage = _chat_text(cfg, msgs, 16384, 0.2)
        return out, usage

    chunks = _split_text_chunks(lines_source if isinstance(lines_source, list) else text.splitlines(), 7000)
    notes = []
    for i, ch in enumerate(chunks):
        if progress:
            progress("分片提炼要点 %d/%d" % (i + 1, len(chunks)))
        msgs = _extract_prompt(label, i + 1, len(chunks))
        msgs[1]["content"] = msgs[1]["content"].replace("{BODY}", ch)
        out, _u = _chat_text(cfg, msgs, 16384, 0.2)
        if out:
            notes.append("【片段%d】\n%s" % (i + 1, out))
    merged = "\n\n".join(notes)
    # 笔记过长时再压一轮
    if len(merged) > 24000:
        if progress:
            progress("压缩中间笔记")
        sub = _split_text_chunks(merged.splitlines(), 18000)
        small = []
        for i, ch in enumerate(sub):
            msgs = _merge_prompt(label, ch)
            out, _u = _chat_text(cfg, msgs, 16384, 0.2)
            if out:
                small.append(out)
        merged = "\n\n".join(small) if small else merged
    if progress:
        progress("合并生成最终总结")
    msgs = _final_prompt(kind, label, "以下是分时段提取的要点笔记", merged)
    out, usage = _chat_text(cfg, msgs, 16384, 0.2)
    return out, usage


def _footer(stats, model):
    cats = stats.get("categories") or {}
    parts = []
    if "total" in stats:
        parts.append("有效 %d / 共 %d 段" % (stats.get("useful", 0), stats.get("total", 0)))
        inval = ["%s %d" % (CATEGORY_LABELS.get(k, k), v) for k, v in cats.items() if k != "useful" and v]
        if inval:
            parts.append("已过滤：" + "、".join(inval))
    if stats.get("children"):
        parts.append("归并 %d 份%s" % (stats["children"], "每日总结" if stats.get("child_kind") == "daily" else "月度总结"))
    return "\n---\n> 生成时间：%s ｜ 模型：%s ｜ %s\n" % (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), model or "-", " ｜ ".join(parts))


def local_path(kind, key):
    """总结 Markdown 在容器内的真实路径。"""
    return os.path.join(SUMMARY_ROOT, SUBDIR.get(kind, kind), key + ".md")


def display_path(kind, key):
    """给用户看的路径（优先使用宿主共享目录路径）。"""
    base = SHARE_PATH or SUMMARY_ROOT
    return os.path.join(base, SUBDIR.get(kind, kind), key + ".md")


def ensure_dirs():
    try:
        for sub in [""] + list(SUBDIR.values()):
            d = os.path.join(SUMMARY_ROOT, sub) if sub else SUMMARY_ROOT
            os.makedirs(d, exist_ok=True)
            try:
                os.chmod(d, 0o755)
            except Exception:
                pass
    except Exception as e:  # noqa: BLE001
        _log("ensure_dirs failed: %s" % e)


def _write_file(kind, key, content):
    fn = key + ".md"
    d = os.path.join(SUMMARY_ROOT, SUBDIR[kind])
    path = os.path.join(d, fn)
    try:
        ensure_dirs()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o644)
        except Exception:
            pass
        return display_path(kind, key)
    except Exception as e:  # noqa: BLE001
        _log("write file failed %s: %s" % (path, e))
        return ""


def _t2s(text):
    try:
        from opencc import OpenCC
        return OpenCC("t2s").convert(text)
    except Exception:
        return text


def _run_daily(key, cfg, force=False, reclassify=False):
    start_ts, end_ts, label = period_bounds("daily", key)
    segs = store.segments_between(start_ts, end_ts)
    if not segs:
        content = "# %s 每日总结\n\n## 当日要点\n- 当日没有录音记录。\n\n## 待办与约定\n- 无\n\n## 重要信息\n- 无\n\n## 按说话人归纳\n- 无\n" % label
        stats = {"total": 0, "useful": 0, "categories": {}}
        content += _footer(stats, cfg.get("model"))
        path = _write_file("daily", key, content)
        sid = store.upsert_summary("daily", key, content, path, cfg.get("model"), stats)
        return sid

    def prog(msg):
        _set_status(stage="classify", message=msg)

    classify_segments(segs, cfg, reclassify=reclassify, progress=prog)
    counts = store.category_counts(start_ts, end_ts)
    # 重新取一次带类别的段落
    segs2 = store.segments_between(start_ts, end_ts)
    useful = [s for s in segs2 if (s.get("category") == "useful")]
    stats = {"total": len(segs2), "useful": len(useful),
             "categories": {k: v for k, v in counts.items() if k}}
    if not useful:
        content = "# %s 每日总结\n\n## 当日要点\n- 当日没有识别到有效对话内容。\n\n## 待办与约定\n- 无\n\n## 重要信息\n- 无\n\n## 按说话人归纳\n- 无\n" % label
        content += _footer(stats, cfg.get("model"))
        path = _write_file("daily", key, content)
        sid = store.upsert_summary("daily", key, content, path, cfg.get("model"), stats)
        return sid

    lines = _transcript_lines(useful)
    _set_status(stage="summarize", message="生成每日总结")
    body, usage = _llm_summarize("daily", label, lines, "当天的家庭对话转写", cfg, progress=prog)
    content = _t2s(body) + "\n" + _footer(stats, cfg.get("model"))
    stats["usage"] = usage
    path = _write_file("daily", key, content)
    sid = store.upsert_summary("daily", key, content, path, cfg.get("model"), stats)
    return sid


def _run_daily_rollup(kind, key, cfg):
    """月/年总结：归并下级总结内容。"""
    start_ts, end_ts, label = period_bounds(kind, key)
    if kind == "monthly":
        child_kind, prefix = "daily", key + "-"
        fallback_kind, fallback_prefix = None, None
        source_desc = "当月每日总结"
    else:  # yearly
        child_kind, prefix = "monthly", key + "-"
        fallback_kind, fallback_prefix = "daily", key + "-"
        source_desc = "当年月度总结"
    rows = store.list_summary_periods(child_kind, prefix)
    used_child = child_kind
    if not rows and fallback_kind:
        rows = store.list_summary_periods(fallback_kind, fallback_prefix)
        used_child = fallback_kind
        source_desc = "当年每日总结"
    if not rows and kind == "monthly":
        # 月总结没有日总结时，退化为直接对当月有效段落生成
        segs = store.segments_between(start_ts, end_ts)
        if segs:
            def prog(msg):
                _set_status(stage="classify", message=msg)
            classify_segments(segs, cfg, reclassify=False, progress=prog)
            segs2 = store.segments_between(start_ts, end_ts)
            useful = [s for s in segs2 if s.get("category") == "useful"]
            counts = store.category_counts(start_ts, end_ts)
            stats = {"total": len(segs2), "useful": len(useful),
                     "categories": {k: v for k, v in counts.items() if k}}
            if useful:
                lines = _transcript_lines(useful)
                _set_status(stage="summarize", message="生成月度总结")
                body, usage = _llm_summarize("monthly", label, lines, "当月的家庭对话转写", cfg,
                                             progress=prog)
                content = _t2s(body) + "\n" + _footer(stats, cfg.get("model"))
                stats["usage"] = usage
                path = _write_file("monthly", key, content)
                return store.upsert_summary("monthly", key, content, path, cfg.get("model"), stats)
    if not rows:
        raise llm.LLMError("没有找到可用于汇总的下级总结（请先生成每日/月度总结）")

    lines = []
    for r in rows:
        # 去掉每个下级总结的页脚元信息
        c = (r.get("content") or "")
        c = c.split("\n---\n> 生成时间")[0].strip()
        lines.append("## %s\n%s" % (r["period_key"], c))
    _set_status(stage="summarize", message="生成%s" % KIND_TITLES[kind])
    src_text = "\n\n".join(lines)

    def prog(msg):
        _set_status(stage="summarize", message=msg)
    # 下级总结本身已是 markdown，直接拼接当文本；过大时同样走分片提炼
    if len(src_text) <= 12000:
        msgs = _final_prompt(kind, label, source_desc, src_text)
        body, usage = _chat_text(cfg, msgs, 16384, 0.2)
    else:
        body, usage = _llm_summarize(kind, label, src_text.splitlines(), source_desc, cfg, progress=prog)
    stats = {"children": len(rows), "child_kind": used_child}
    content = _t2s(body) + "\n" + _footer(stats, cfg.get("model"))
    path = _write_file(kind, key, content)
    return store.upsert_summary(kind, key, content, path, cfg.get("model"), stats)


def _run_sync(kind, key, force=False, reclassify=False):
    t0 = time.time()
    _set_status(running=True, kind=kind, period=key, stage="start", message="准备中…",
                error="", started_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                finished_at="")
    try:
        cfg = get_llm_cfg()
        if not cfg.get("base_url") or not cfg.get("model"):
            raise llm.LLMError("请先在「总结」页配置 API 地址和模型")
        if kind == "daily":
            sid = _run_daily(key, cfg, force=force, reclassify=reclassify)
        else:
            sid = _run_daily_rollup(kind, key, cfg)
        _set_status(stage="done", message="完成，耗时 %.0f 秒" % (time.time() - t0),
                    finished_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        _log("%s %s done in %.0fs sid=%s" % (kind, key, time.time() - t0, sid))
        return sid
    except Exception as e:  # noqa: BLE001
        _log("%s %s failed: %s" % (kind, key, e))
        _set_status(stage="error", message="失败", error=str(e),
                    finished_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        raise
    finally:
        _set_status(running=False)


async def run_summary(kind, key, force=False, reclassify=False):
    """手动/调度触发入口（异步）。同一时间只跑一个。"""
    if _run_lock.locked():
        raise RuntimeError("已有总结任务在运行，请稍候")
    async with _run_lock:
        return await asyncio.to_thread(_run_sync, kind, key, force, reclassify)


async def scheduler_loop():
    """后台定时：每日/每月/每年自动生成。失败后退避 15 分钟再试，避免反复报错。"""
    auto_fail = {}
    while True:
        try:
            st = get_status()
            if not st.get("running"):
                s = store.get_settings()
                cfg = get_llm_cfg()
                base = (cfg.get("base_url") or "")
                local_ok = any(h in base for h in ("127.0.0.1", "localhost", "192.168."))
                configured = bool(base and cfg.get("model") and (cfg.get("api_key") or local_ok))
                if s.get("summary_auto") and configured:
                    now = datetime.datetime.now()
                    hm = now.strftime("%H:%M")
                    daily_time = s.get("summary_daily_time") or "00:10"

                    async def _try(kind, key):
                        if (kind, key) in auto_fail and time.time() - auto_fail[(kind, key)] < 900:
                            return
                        if store.get_summary(kind, key):
                            return
                        try:
                            await run_summary(kind, key)
                            auto_fail.pop((kind, key), None)
                        except Exception as e:  # noqa: BLE001
                            auto_fail[(kind, key)] = time.time()
                            _log("auto %s %s failed: %s" % (kind, key, e))

                    if hm >= daily_time:
                        await _try("daily", (now.date() - datetime.timedelta(days=1)).strftime("%Y-%m-%d"))
                    if now.day == 1 and hm >= "00:20":
                        await _try("monthly", default_period("monthly", now))
                    if now.month == 1 and now.day == 1 and hm >= "00:30":
                        await _try("yearly", default_period("yearly", now))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            _log("scheduler error: %s" % e)
        await asyncio.sleep(30)
