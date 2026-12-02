import concurrent.futures
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

SNAPSHOT_PATH = Path("models_snapshot.json")
MAX_CONSECUTIVE_MISSES = 3

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ANYMODEL_API_KEY = os.getenv("NEMOTRON_LIGHTNING_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

ENV_MODELS = {
    "cc/claude-opus-5-5",
    "am/nemotron-3-ultra-550b-a55b",
    "am/nemotron-3.5-lightning-30b-a3b",
    "am/laguna-xs-2.1",
    "ds/deepseek-v4-pro",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemma-4-31b-it",
}

SKIP_KEYWORDS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "aqa",
    "bisheng",
    "transcribe",
    "robotics",
    "audio",
    "lyria",
    "whisper",
    "moderation",
)


def http_text(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 25) -> str:
    req_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
    }
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_json(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 25) -> dict:
    return json.loads(http_text(url, headers=headers, payload=payload, timeout=timeout))


def ping_openai_chat(base_url: str, api_key: str, model: str, retries: int = 2) -> tuple[bool, str]:
    """Проверяет, отвечает ли модель реально без оплаты и ошибок."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    for attempt in range(retries + 1):
        try:
            res = http_json(url, headers={"Authorization": f"Bearer {api_key}"}, payload=payload, timeout=25)
            choices = res.get("choices") or []
            if choices:
                return True, "OK"
            return False, "empty_choices"
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            return False, f"HTTP {e.code}"
        except Exception as e:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return False, str(e)[:60]
    return False, "unknown_error"


def get_anymodel_catalog_free_ids() -> set[str]:
    """Резервный поиск ID бесплатных моделей на странице и в JS-бандлах каталога AnyModel."""
    free_ids: set[str] = set()
    try:
        html = http_text("https://anymodel.org/app/model-catalog", timeout=25)
        sources = [html]

        script_urls = re.findall(r'<script[^>]+src=["\']([^"\']+\.js[^"\']*)["\']', html, re.IGNORECASE)
        for s_url in script_urls[:10]:
            if s_url.startswith("/"):
                full_url = f"https://anymodel.org{s_url}"
            elif s_url.startswith("http"):
                full_url = s_url
            else:
                continue
            try:
                sources.append(http_text(full_url, timeout=20))
            except Exception:
                continue

        for blob in sources:
            for match in re.finditer(r'["\']([a-z0-9_-]+/[a-z0-9._-]+)["\']', blob, re.IGNORECASE):
                mid = match.group(1)
                if mid == "am/free":
                    continue
                start = max(0, match.start() - 220)
                end = min(len(blob), match.end() + 350)
                chunk = blob[start:end].lower()
                if (
                    '"input":0' in chunk and '"output":0' in chunk
                    or "input:0" in chunk and "output:0" in chunk
                    or '"isfree":true' in chunk
                    or "isfree:!0" in chunk
                    or '"free":true' in chunk
                    or "free:!0" in chunk
                ):
                    free_ids.add(mid)
    except Exception as e:
        print(f"Warning: could not parse AnyModel catalog HTML/JS: {e}", flush=True)
    return free_ids


def is_zero_val(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return float(val) == 0.0
    except (ValueError, TypeError):
        return False


def is_anymodel_free(model_obj: dict, catalog_free: set[str]) -> bool:
    model_id = (model_obj.get("id") or "").strip()
    if not model_id or model_id == "am/free":
        return False

    billing = model_obj.get("billing")
    if isinstance(billing, dict):
        coeff = billing.get("coefficient")
        if isinstance(coeff, dict) and "input" in coeff and "output" in coeff:
            if is_zero_val(coeff.get("input")) and is_zero_val(coeff.get("output")):
                return True

    pricing = model_obj.get("pricing")
    if isinstance(pricing, dict) and "prompt" in pricing and "completion" in pricing:
        if is_zero_val(pricing.get("prompt")) and is_zero_val(pricing.get("completion")):
            return True

    if model_obj.get("is_free") is True or model_obj.get("isFree") is True or model_obj.get("free") is True:
        return True
    if model_id in catalog_free or "free" in model_id.lower():
        return True

    return False


def fetch_anymodel_models_list() -> list[dict]:
    """Пробует получить расширенный список с billing.coefficient, при неудаче берёт /v1/models."""
    auth_headers = {
        "Authorization": f"Bearer {ANYMODEL_API_KEY}",
        "Referer": "https://anymodel.org/app/model-catalog",
        "Origin": "https://anymodel.org",
    }
    try:
        me_data = http_json("https://anymodel.org/api/me/models?kinds=llm", headers=auth_headers, timeout=25)
        items = me_data.get("data")
        if isinstance(items, list) and items:
            print(f"[AnyModel] Loaded {len(items)} models from /api/me/models?kinds=llm", flush=True)
            return items
    except Exception as e:
        print(f"[AnyModel] /api/me/models unavailable ({e}), falling back to /v1/models", flush=True)

    v1_data = http_json("https://anymodel.org/v1/models", headers={"Authorization": f"Bearer {ANYMODEL_API_KEY}"}, timeout=25)
    items = v1_data.get("data") or []
    print(f"[AnyModel] Loaded {len(items)} models from /v1/models", flush=True)
    return items


def fetch_google_free_models() -> dict[str, dict]:
    """Проверяет список моделей Google AI Studio и отбирает рабочие бесплатные."""
    if not GOOGLE_API_KEY:
        return {}
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GOOGLE_API_KEY}"
    data = http_json(url)
    candidates = {}

    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        model_id = m.get("name", "").replace("models/", "")
        if not model_id:
            continue
        low = model_id.lower()
        if any(skip in low for skip in SKIP_KEYWORDS):
            continue

        candidates[model_id] = {
            "provider": "Google AI Studio",
            "model": model_id,
            "display_name": m.get("displayName", model_id),
            "context": m.get("inputTokenLimit"),
            "in_env": model_id in ENV_MODELS,
            "vision": True,
        }

    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(
                ping_openai_chat,
                "https://generativelanguage.googleapis.com/v1beta/openai",
                GOOGLE_API_KEY,
                mid,
            ): (mid, meta)
            for mid, meta in candidates.items()
        }
        for fut in concurrent.futures.as_completed(future_map):
            mid, meta = future_map[fut]
            ok, status = fut.result()
            print(f"[Google] {mid}: {status}", flush=True)
            if ok:
                found[f"google:{mid}"] = meta
    return found


def fetch_anymodel_free_models() -> dict[str, dict]:
    """Отбирает бесплатные модели AnyModel (input=0, output=0) и проверяет их пингом."""
    if not ANYMODEL_API_KEY:
        return {}

    all_models = fetch_anymodel_models_list()
    has_billing = any(isinstance(m.get("billing"), dict) for m in all_models)
    catalog_free = set() if has_billing else get_anymodel_catalog_free_ids()

    if not has_billing:
        print(f"[AnyModel] Billing fields absent in response, catalog fallback hits: {len(catalog_free)}", flush=True)

    candidates = {}
    for m in all_models:
        model_id = (m.get("id") or "").strip()
        if not model_id or model_id == "am/free":
            continue
        low = model_id.lower()
        if any(skip in low for skip in SKIP_KEYWORDS):
            continue

        caps = m.get("capabilities")
        if isinstance(caps, dict) and (caps.get("imageOutput") is True or caps.get("audioOutput") is True):
            continue

        free_flag = is_anymodel_free(m, catalog_free)
        in_env = model_id in ENV_MODELS
        vision_flag = bool(caps.get("vision")) if isinstance(caps, dict) and "vision" in caps else True

        if not (free_flag or in_env):
            continue

        candidates[model_id] = {
            "provider": "AnyModel",
            "model": model_id,
            "display_name": m.get("display_name") or m.get("name") or model_id,
            "context": m.get("context_length"),
            "in_env": in_env,
            "vision": vision_flag,
            "is_free": free_flag,
        }

    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        future_map = {
            pool.submit(ping_openai_chat, "https://anymodel.org/v1", ANYMODEL_API_KEY, mid): (mid, meta)
            for mid, meta in candidates.items()
        }
        for fut in concurrent.futures.as_completed(future_map):
            mid, meta = future_map[fut]
            ok, status = fut.result()
            print(f"[AnyModel] {mid} (free={meta['is_free']}, env={meta['in_env']}): {status}", flush=True)
            if ok and meta["is_free"]:
                clean_meta = {k: v for k, v in meta.items() if k != "is_free"}
                found[f"anymodel:{mid}"] = clean_meta
    return found


def format_env_snippet(item: dict) -> str:
    provider = item.get("provider", "")
    display_name = item.get("display_name") or item.get("model", "")
    model = item.get("model", "")
    vision_str = "true" if item.get("vision", True) else "false"

    if provider == "AnyModel":
        snippet = (
            f"# Профиль N: AnyModel ({display_name})\n"
            f"CLAUDE_API_KEY=\n"
            f"CLAUDE_BASE_URL=https://anymodel.org/v1\n"
            f"CLAUDE_MODEL={model}\n"
            f"CLAUDE_VISION={vision_str}"
        )
    else:
        snippet = (
            f"# Профиль N: {provider} ({display_name})\n"
            f"GEMINI_API_KEY=\n"
            f"GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai\n"
            f"GEMINI_MODEL={model}\n"
            f"GEMINI_VISION={vision_str}"
        )
    return f"<pre>{html.escape(snippet)}</pre>"


def send_telegram(blocks: list[str]) -> None:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Telegram credentials not set, skipping notification.", flush=True)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    max_len = 3800
    chunks: list[str] = []
    current = ""

    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > max_len and current:
            chunks.append(current)
            current = block
        else:
            current = candidate

    if current:
        chunks.append(current)

    for chunk in chunks:
        http_json(url, payload={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML"})


def main() -> None:
    old_snapshot: dict[str, dict] = {}
    if SNAPSHOT_PATH.exists():
        old_snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    pinged_ok: dict[str, dict] = {}
    pinged_ok.update(fetch_google_free_models())
    pinged_ok.update(fetch_anymodel_free_models())

    next_snapshot: dict[str, dict] = {}
    added_free: list[str] = []
    removed_free: list[str] = []

    for key, meta in pinged_ok.items():
        record = dict(meta)
        record["miss_count"] = 0
        next_snapshot[key] = record
        if key not in old_snapshot:
            added_free.append(key)

    for key, old_meta in old_snapshot.items():
        if key in next_snapshot:
            continue
        misses = int(old_meta.get("miss_count", 0)) + 1
        if misses < MAX_CONSECUTIVE_MISSES:
            kept = dict(old_meta)
            kept["miss_count"] = misses
            next_snapshot[key] = kept
            print(f"[Snapshot] Keeping {key} (miss {misses}/{MAX_CONSECUTIVE_MISSES})", flush=True)
        else:
            removed_free.append(key)
            print(f"[Snapshot] Removing {key} after {misses} consecutive misses", flush=True)

    SNAPSHOT_PATH.write_text(json.dumps(next_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    if not added_free and not removed_free:
        print(f"No confirmed free model changes. Tracked active models: {len(next_snapshot)}", flush=True)
        return

    blocks: list[str] = ["<b>Обновление бесплатных LLM-моделей</b>"]

    if added_free:
        blocks.append("<b>Новые бесплатные модели (готовые блоки для .env):</b>")
        for k in added_free:
            item = next_snapshot[k]
            ctx = f" | {item['context']} ctx" if item.get("context") else ""
            env_mark = " | уже в .env" if item.get("in_env") else ""
            header = f"<i>[{html.escape(item['provider'])}{html.escape(ctx)}{html.escape(env_mark)}]</i>"
            blocks.append(f"{header}\n{format_env_snippet(item)}")

    if removed_free:
        removed_lines = [f"<b>Больше не доступны бесплатно ({MAX_CONSECUTIVE_MISSES} прогона подряд):</b>"]
        for k in removed_free:
            item = old_snapshot[k]
            env_mark = " [была в .env]" if item.get("in_env") else ""
            removed_lines.append(f"- [{html.escape(item['provider'])}] <code>{html.escape(item['model'])}</code>{env_mark}")
        blocks.append("\n".join(removed_lines))

    print("\n\n".join(blocks), flush=True)
    send_telegram(blocks)


if __name__ == "__main__":
    main()
