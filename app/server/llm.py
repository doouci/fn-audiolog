"""OpenAI 兼容大模型客户端（纯标准库，无需额外依赖）。

支持任何提供 /chat/completions 的服务（DeepSeek、通义千问、Kimi、智谱、自建等）。
"""
import json
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


def _endpoint(base_url):
    b = (base_url or "").strip().rstrip("/")
    if not b:
        raise LLMError("未配置 API 地址")
    if b.endswith("/chat/completions"):
        return b
    return b + "/chat/completions"


def chat(cfg, messages, temperature=0.2, max_tokens=4096, timeout=240, json_mode=False):
    """调用 chat/completions，返回 (content_text, usage_dict)。"""
    base_url = cfg.get("base_url") or ""
    api_key = cfg.get("api_key") or ""
    model = cfg.get("model") or ""
    if not model:
        raise LLMError("未配置模型名称")
    url = _endpoint(base_url)

    def _call(with_json_mode):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if with_json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body)

    try:
        try:
            d = _call(json_mode)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if json_mode and e.code in (400, 404, 422) and "response_format" in err_body:
                d = _call(False)
            else:
                raise LLMError("HTTP %s: %s" % (e.code, err_body[:300]))
    except urllib.error.URLError as e:
        raise LLMError("网络错误: %s" % e)
    except LLMError:
        raise
    except Exception as e:  # noqa: BLE001
        raise LLMError("%s: %s" % (type(e).__name__, e))

    try:
        choice = d["choices"][0]["message"]
        content = choice.get("content")
        if isinstance(content, list):
            parts = []
            for it in content:
                if isinstance(it, dict):
                    parts.append(it.get("text") or "")
                else:
                    parts.append(str(it))
            content = "".join(parts)
        content = content or ""
        usage = d.get("usage") or {}
        return content, usage
    except Exception as e:  # noqa: BLE001
        raise LLMError("响应格式异常: %s / %s" % (e, str(d)[:200]))


def extract_json(text):
    """从模型输出中提取 JSON（容忍 ```json 代码块和前后说明文字）。"""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.strip()
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "[{":
            try:
                obj, _ = dec.raw_decode(s[i:])
                return obj
            except Exception:
                continue
    raise LLMError("模型返回的不是合法 JSON：%s" % (text or "")[:160])


def test_connection(cfg):
    t0 = time.time()
    text, usage = chat(
        cfg,
        [{"role": "user", "content": "请只回复两个字：正常"}],
        temperature=0, max_tokens=16, timeout=30,
    )
    return {"ok": True, "reply": (text or "").strip()[:60], "latency_ms": int((time.time() - t0) * 1000),
            "model": cfg.get("model"), "usage": usage}
