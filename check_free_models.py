import concurrent.futures
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

SNAPSHOT_PATH = Path("models_snapshot.json")

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ANYMODEL_API_KEY = os.getenv("NEMOTRON_LIGHTNING_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Твои рабочие модели из .env, которые нужно отслеживать всегда
WATCHED_ANYMODEL = {
    "cc/claude-opus-5-5",
    "am/nemotron-3-ultra-550b-a55b",
    "am/nemotron-3.5-lightning-30b-a3b",
    "am/laguna-xs-2.1",
    "ds/deepseek-v4-pro",
}

WATCHED_GOOGLE = {
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemma-4-31b-it",
}


def http_text(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 20) -> str:
    req_headers = {"User-Agent": "Mozilla/5.0 (compatible; ModelWatcher/1.0)"}
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_json(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 20) -> dict:
    return json.loads(http_text(url, headers=headers, payload=payload, timeout=timeout))


def ping_openai_chat(base_url: str, api_key: str, model: str) -> tuple[bool, str]:
    """Проверяет, отвечает ли модель реально без оплаты и 429/404."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    try:
        res = http_json(url, headers={"Authorization": f"Bearer {api_key}"}, payload=payload, timeout=20)
        choices = res.get("choices") or []
        return (True, "OK") if choices else (False, "empty_choices")
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, str(e)[:60]


def get_anymodel_catalog_free_ids() -> set[str]:
    """Извлекает ID бесплатных моделей со страницы каталога AnyModel."""
    free_ids: set[str] = set()
    try:
        html = http_text("https://anymodel.org/app/model-catalog", timeout=20)
        # Ищем JSON-объекты моделей внутри Next.js/HTML страницы каталога
        # В каталоге бесплатные модели имеют цену 0 / isFree / free: true
        for match in re.finditer(r'"id"\s*:\s*"([a-z0-9_-]+/[a-z0-9._-]+)"', html, re.IGNORECASE):
            mid = match.group(1)
            # Берём окно вокруг найденного id и проверяем признаки бесплатности
            start = max(0, match.start() - 120)
            end = min(len(html), match.end() + 260)
            chunk = html[start:end].lower()
            if (
                '"isfree":true' in chunk
                or '"free":true' in chunk
                or '"inputprice":0' in chunk
                or '"prompt":"0"' in chunk
                or '"prompt":0,' in chunk
                or '"prompt":0}' in chunk
            ):
                if mid != "am/free":
                    free_ids.add(mid)
    except Exception as e:
        print(f"Warning: could not parse AnyModel catalog HTML: {e}")
    return free_ids


def fetch_anymodel_models() -> dict[str, dict]:
    if not ANYMODEL_API_KEY:
        return {}
    data = http_json(
        "https://anymodel.org/v1/models",
        headers={"Authorization": f"Bearer {ANYMODEL_API_KEY}"},
    )
    catalog_free = get_anymodel_catalog_free_ids()
    candidates = {}

    for m in data.get("data", []):
        model_id = m.get("id", "")
        if not model_id or model_id == "am/free":
            continue

        pricing = m.get("pricing") or {}
        # Считаем бесплатной только если цена явно задана как 0 (не None и не пусто)
        has_explicit_zero_price = (
            "prompt" in pricing
            and pricing["prompt"] is not None
            and str(pricing["prompt"]).strip() != ""
            and float(pricing["prompt"]) == 0
            and float(pricing.get("completion", 0) or 0) == 0
        )
        is_free = has_explicit_zero_price or ("free" in model_id.lower()) or (model_id in catalog_free)
        is_watched = model_id in WATCHED_ANYMODEL

        if not (is_free or is_watched):
            continue

        candidates[model_id] = {
            "provider": "AnyModel",
            "model": model_id,
            "display_name": m.get("name", model_id),
            "context": m.get("context_length"),
            "tag": "free" if is_free else "env",
        }

    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {
            pool.submit(ping_openai_chat, "https://anymodel.org/v1", ANYMODEL_API_KEY, mid): (mid, meta)
            for mid, meta in candidates.items()
        }
        for fut in concurrent.futures.as_completed(future_map):
            mid, meta = future_map[fut]
            ok, status = fut.result()
            print(f"[AnyModel] {mid} ({meta['tag']}): {status}", flush=True)
            if ok:
                found[f"anymodel:{mid}"] = meta
    return found


def fetch_google_models() -> dict[str, dict]:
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
        low = model_id.lower()

        # Отсекаем спецмодели, аудио, картинки, видео и старые версии
        if any(skip in low for skip in ("embedding", "imagen", "veo", "tts", "aqa", "bisheng", "transcribe", "robotics", "audio")):
            continue

        is_watched = model_id in WATCHED_GOOGLE
        # Из новых проверяем только свежие семейства gemini-3 / gemma-4 без привязки к датам-снапшотам
        is_new_candidate = (
            (low.startswith("gemini-3") or low.startswith("gemma-4"))
            and not re.search(r"-\d{3,4}$", low)
        )

        if not (is_watched or is_new_candidate):
            continue

        candidates[model_id] = {
            "provider": "Google AI Studio",
            "model": model_id,
            "display_name": m.get("displayName", model_id),
            "context": m.get("inputTokenLimit"),
            "tag": "env" if is_watched else "free-tier",
        }

    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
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
            print(f"[Google] {mid} ({meta['tag']}): {status}", flush=True)
            if ok:
                found[f"google:{mid}"] = meta
    return found


def send_telegram(text: str) -> None:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Telegram credentials not set, skipping notification.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    max_len = 3800
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_len = 0

    for line in text.splitlines():
        if current_len + len(line) + 1 > max_len and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = [line]
            current_len = len(line)
        else:
            current_chunk.append(line)
            current_len += len(line) + 1

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    for chunk in chunks:
        http_json(url, payload={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML"})


def main() -> None:
    old_snapshot = {}
    if SNAPSHOT_PATH.exists():
        old_snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    current = {}
    current.update(fetch_google_models())
    current.update(fetch_anymodel_models())

    added = [k for k in current if k not in old_snapshot]
    removed = [k for k in old_snapshot if k not in current]

    SNAPSHOT_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")

    if not added and not removed:
        print(f"No changes. Total active models: {len(current)}")
        return

    lines = ["<b>Обновление LLM-моделей</b>\n"]
    if added:
        lines.append("<b>Доступны / добавлены:</b>")
        for k in added:
            item = current[k]
            ctx = f" ({item['context']} ctx)" if item.get("context") else ""
            tag = f" [{item['tag']}]" if item.get("tag") else ""
            lines.append(f"+ [{item['provider']}]{tag} <code>{item['model']}</code>{ctx}")
        lines.append("")
    if removed:
        lines.append("<b>Больше не доступны:</b>")
        for k in removed:
            item = old_snapshot[k]
            lines.append(f"- [{item['provider']}] <code>{item['model']}</code>")

    message = "\n".join(lines)
    print(message)
    send_telegram(message)


if __name__ == "__main__":
    main()
