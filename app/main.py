import json
import os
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
            return {
                "model": data.get("model", req.model or OLLAMA_MODEL),
                "response": data.get("response", ""),
            }
    except error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc