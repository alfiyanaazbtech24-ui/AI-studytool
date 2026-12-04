
"""Ollama local AI adapter used by StudySpace."""

import base64
import json
import os
import re
import urllib.error
import urllib.request


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest").strip()

last_error = None


class LLMError(RuntimeError):
    pass


def setup_hint():
    return (
        "Ollama is not available. Make sure Ollama is running, "
        "then check that the model is installed with: ollama list"
    )


def _request(endpoint, payload=None, timeout=300):
    url = f"{OLLAMA_URL}{endpoint}"

    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET"
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LLMError(f"Ollama returned HTTP {exc.code}: {detail[:400]}")

    except urllib.error.URLError as exc:
        raise LLMError(
            f"Cannot connect to Ollama at {OLLAMA_URL}. "
            "Make sure Ollama is running."
        ) from exc

    except TimeoutError as exc:
        raise LLMError("Ollama took too long to respond. Try again.") from exc


def available():
    try:
        result = _request("/api/tags", timeout=5)
        installed = [
            item.get("name", "")
            for item in result.get("models", [])
        ]
        # Ollama may report either "model:tag" or the configured alias.
        configured = MODEL.strip()
        return any(name == configured or name.split(":")[0] == configured.split(":")[0]
                   or (":" not in configured and name == f"{configured}:latest")
                   for name in installed)
    except Exception:
        return False


def complete(system, messages, max_tokens=2000):
    global last_error

    try:
        ollama_messages = [
            {
                "role": "system",
                "content": str(system)
            }
        ]

        for item in messages:
            role = item.get("role", "user")

            if role == "developer":
                role = "system"

            if role not in ("system", "user", "assistant"):
                continue

            content = str(item.get("content", ""))

            if role == "system":
                ollama_messages[0]["content"] += "\n\n" + content
            else:
                ollama_messages.append({
                    "role": role,
                    "content": content
                })

        result = _request(
            "/api/chat",
            {
                "model": MODEL,
                "messages": ollama_messages,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.2")),
                    "top_p": float(os.getenv("OLLAMA_TOP_P", "0.9"))
                }
            },
            timeout=300
        )

        message = result.get("message") or {}
        output = str(message.get("content") or "").strip()

        if not output:
            raise LLMError(
                f"Ollama returned empty content. "
                f"Model: {MODEL}. Response: {str(result)[:500]}"
            )

        last_error = None
        return output

    except LLMError as exc:
        last_error = str(exc)
        raise

    except Exception as exc:
        last_error = f"Ollama request failed: {str(exc)[:350]}"
        raise LLMError(last_error) from exc



def complete_json(system, prompt, max_tokens=3000):
    global last_error

    try:
        result = _request(
            "/api/chat",
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            system
                            + "\nReturn valid JSON only. "
                            "Do not use Markdown fences or explanations."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.2,
                    "num_predict": max_tokens
                }
            },
            timeout=300
        )

        output = (
            result.get("message", {}).get("content", "")
        ).strip()

        if not output:
            raise LLMError(
                f"Ollama returned empty JSON. Model: {MODEL}"
            )

        parsed = json.loads(output)

        last_error = None
        return parsed

    except json.JSONDecodeError as exc:
        last_error = f"Invalid JSON from Ollama: {exc}"
        raise LLMError(last_error) from exc

    except LLMError as exc:
        last_error = str(exc)
        raise

    except Exception as exc:
        last_error = f"JSON generation failed: {str(exc)[:350]}"
        raise LLMError(last_error) from exc



def check():
    if not available():
        return False, setup_hint() + f" Selected model: {MODEL}"

    try:
        complete(
            "Reply with exactly the word OK.",
            [{"role": "user", "content": "ping"}],
            20
        )
        return True, f"Ollama AI is connected ({MODEL})."

    except LLMError as exc:
        return False, str(exc)


def read_file(data, media_type):
    """Read images using an Ollama vision-capable model."""

    mime = media_type or "image/png"

    if mime == "application/pdf":
        raise LLMError(
            "PDF files should be processed using the local document extractor."
        )

    encoded = base64.b64encode(data).decode("ascii")

    result = _request(
        "/api/chat",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Extract all readable study notes and text from "
                        "this image. Preserve headings, lists and equations."
                    ),
                    "images": [encoded]
                }
            ],
            "stream": False,
            "options": {
                "num_predict": 4000
            }
        }
    )

    return result.get("message", {}).get("content", "").strip()
