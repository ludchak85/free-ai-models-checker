import json
import os
import urllib.error
import urllib.request
from pathlib import Path

SNAPSHOT_PATH = Path("models_snapshot.json")

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ANYMODEL_API_KEY = os.getenv("NEMOTRON_LIGHTNING_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


def http_json(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 20) -> dict:
    req_headers = {"Content-Type": "application/json", "User-Agent": "ModelWatcher/1.0"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
        res = http_json(url, headers={"Authorization": f"Bearer {api_key}"}, payload=payload, timeout=25)
        choices = res.get("choices") or []
        if choices:
            return True, "OK"
        return False, "empty_choices"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, str(e)[:60]


def fetch_google_free_models() -> dict[str, dict]:
    if not GOOGLE_API_KEY:
        return {}
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GOOGLE_API_KEY}"
    data = http_json(url)
    found = {}
    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        raw_name = m.get("name", "")  # models/gemini-3.8-flash
        model_id = raw_name.replace("models/", "")
        # Отсекаем эмбеддинги, картинки, аудио и TTS
        if any(skip in model_id.lower() for skip in ("embedding", "imagen", "veo", "tts", "aqa", "bisheng")):
            continue
        ok, status = ping_openai_chat(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            GOOGLE_API_KEY,
            model_id,
        )
        if ok:
            found[f"google:{model_id}"] = {
                "provider": "Google AI Studio",
                "model": model_id,
                "display_name": m.get("displayName", model_id),
                "context": m.get("inputTokenLimit"),
            }
    return found


def fetch_anymodel_free_models() -> dict[str, dict]:
    if not ANYMODEL_API_KEY:
        return {}
    data = http_json(
        "https://anymodel.org/v1/models",
        headers={"Authorization": f"Bearer {ANYMODEL_API_KEY}"},
    )
    found = {}
    for m in data.get("data", []):
        model_id = m.get("id", "")
        pricing = m.get("pricing") or {}
        prompt_price = float(pricing.get("prompt", 0) or 0)
        completion_price = float(pricing.get("completion", 0) or 0)
        # Берём модели с нулевой ценой или явным free-маркером
        is_free = (prompt_price == 0 and completion_price == 0) or ("free" in model_id.lower())
        if not is_free or model_id == "am/free":
            continue
        ok, status = ping_openai_chat("https://anymodel.org/v1", ANYMODEL_API_KEY, model_id)
        if ok:
            found[f"anymodel:{model_id}"] = {
                "provider": "AnyModel",
                "model": model_id,
                "display_name": m.get("name", model_id),
                "context": m.get("context_length"),
            }
    return found


def send_telegram(text: str) -> None:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Telegram credentials not set, skipping notification.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    http_json(url, payload={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"})


def main() -> None:
    old_snapshot = {}
    if SNAPSHOT_PATH.exists():
        old_snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    current = {}
    current.update(fetch_google_free_models())
    current.update(fetch_anymodel_free_models())

    added = [k for k in current if k not in old_snapshot]
    removed = [k for k in old_snapshot if k not in current]

    SNAPSHOT_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")

    if not added and not removed:
        print(f"No changes. Total active free models: {len(current)}")
        return

    lines = ["<b>Обновление бесплатных LLM-моделей</b>\n"]
    if added:
        lines.append("<b>Новые рабочие модели:</b>")
        for k in added:
            item = current[k]
            ctx = f" ({item['context']} ctx)" if item.get("context") else ""
            lines.append(f"+ [{item['provider']}] <code>{item['model']}</code>{ctx}")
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
