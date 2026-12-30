import os
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()

app = FastAPI(title="Enterprise On-Prem AI Agent")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": os.getenv("LLM_MODEL", "unset"),
        "env": os.getenv("APP_ENV", "development"),
    }