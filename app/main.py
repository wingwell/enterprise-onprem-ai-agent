import json
import os
import re
import socket
from urllib import error, request
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://192.168.1.142:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen4:35b-a3b-iq3s")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "0"))  # 0 = 唔強制覆蓋


class ChatRequest(BaseModel):
    prompt: str
    model: str | None = None
    num_ctx: int | None = None


class DiagnoseRequest(BaseModel):
    question: str = "Check inference node readiness and summarize any risks."
    num_ctx: int | None = 8192


def _split_thinking(raw_text: str, thinking_field: str | None = None) -> tuple[str | None, str]:
    if thinking_field:
        return thinking_field.strip(), raw_text.strip()

    match = re.search(r"<think>(.*?)</think>\s*(.*)", raw_text, flags=re.DOTALL)
    if match:
        thinking = match.group(1).strip() or None
        answer = match.group(2).strip()
        return thinking, answer

    return None, raw_text.strip()


def _ollama_json(
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = 10.0,
) -> tuple[bool, dict | str]:
    url = f"{OLLAMA_URL.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    http_req = request.Request(url, data=data, headers=headers, method=method)
    try:
        with request.urlopen(http_req, timeout=timeout) as resp:
            return True, json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return False, str(exc)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    body = {
        "model": req.model or OLLAMA_MODEL,
        "prompt": req.prompt,
        "stream": False,
    }
    ctx = req.num_ctx if req.num_ctx is not None else (OLLAMA_NUM_CTX or None)
    if ctx:
        body["options"] = {"num_ctx": ctx}

    http_req = request.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(http_req, timeout=OLLAMA_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_response = data.get("response", "")
            thinking, answer = _split_thinking(raw_response, data.get("thinking"))
            return {
                "model": data.get("model", req.model or OLLAMA_MODEL),
                "response": raw_response,
                "thinking": thinking,
                "summary": answer,
            }
    except error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc


@app.post("/agent/diagnose")
def agent_diagnose(req: DiagnoseRequest):
    ver_ok, ver_data = _ollama_json("GET", "/api/version", timeout=5.0)
    tags_ok, tags_data = _ollama_json("GET", "/api/tags", timeout=10.0)
    ps_ok, ps_data = _ollama_json("GET", "/api/ps", timeout=10.0)
    show_ok, show_data = _ollama_json(
        "POST",
        "/api/show",
        payload={"name": OLLAMA_MODEL},
        timeout=10.0,
    )

    model_meta = (
        {
            "architecture": show_data.get("model_info", {}).get("general.architecture"),
            "capabilities": show_data.get("capabilities"),
            "parameters": show_data.get("parameters"),
            "details": show_data.get("details"),
        }
        if show_ok and isinstance(show_data, dict)
        else show_data
    )

    evidence = {
        "ollama_url": OLLAMA_URL,
        "default_model": OLLAMA_MODEL,
        "version_reachable": ver_ok,
        "ollama_version": ver_data.get("version") if ver_ok and isinstance(ver_data, dict) else ver_data,
        "tags_reachable": tags_ok,
        "models": [m.get("name") for m in tags_data.get("models", [])] if tags_ok and isinstance(tags_data, dict) else tags_data,
        "ps_reachable": ps_ok,
        "running_models": ps_data.get("models", []) if ps_ok and isinstance(ps_data, dict) else ps_data,
        "show_reachable": show_ok,
        "model_meta": model_meta,
    }

    prompt = (
        "You are an on-prem AI infrastructure diagnostic agent. "
        "Base your answer strictly on the JSON evidence below. Do not invent metrics.\n\n"
        f"Question: {req.question}\n"
        f"Evidence: {json.dumps(evidence, ensure_ascii=False)}"
    )

    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    ctx = req.num_ctx if req.num_ctx is not None else (OLLAMA_NUM_CTX or None)
    if ctx:
        body["options"] = {"num_ctx": ctx}

    http_req = request.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(http_req, timeout=OLLAMA_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_diagnosis = data.get("response", "")
            thinking, summary = _split_thinking(raw_diagnosis, data.get("thinking"))
            return {
                "tools_used": ["ollama_version", "ollama_tags", "ollama_ps", "ollama_show"],
                "evidence": evidence,
                "model": data.get("model", OLLAMA_MODEL),
                "diagnosis": raw_diagnosis,
                "thinking": thinking,
                "summary": summary,
            }
    except error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc