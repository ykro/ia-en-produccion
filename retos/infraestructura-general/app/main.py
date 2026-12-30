import asyncio, json, logging, sys, time, uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from psycopg_pool import AsyncConnectionPool


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )
    database_url: SecretStr
    model_api_key: SecretStr

    @field_validator("database_url", "model_api_key")
    @classmethod
    def not_blank(cls, v: SecretStr) -> SecretStr:
        if not v.get_secret_value().strip():
            raise ValueError("valor vacío")
        return v


cfg = Settings()

logger = logging.getLogger("asistente.json")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def emit_json(level: str, **fields) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        **fields,
    }
    logger.info(json.dumps(payload, ensure_ascii=False))


class FakeLLM:
    model_name = "fake-llm-v1"
    docs = {
        "healthcheck": "Verifica Postgres con SELECT 1 y devuelve 503 si cae.",
        "rollback": "Vuelve al tag anterior si 5xx supera 2% durante 5 minutos.",
    }

    async def stream(self, prompt: str, delay_ms: int = 50):
        clean = prompt.strip()
        if "health" in clean.lower():
            base = self.docs["healthcheck"]
        elif "rollback" in clean.lower():
            base = self.docs["rollback"]
        else:
            first_line = clean.splitlines()[0][:40]
            base = f"Guía local para {first_line}"

        chunks = base.split()
        if "\n" in clean:
            chunks.append("fin\nmultilínea")

        for chunk in chunks:
            yield chunk
            await asyncio.sleep(delay_ms / 1000)


llm = FakeLLM()

INIT_SQL = """
CREATE TABLE IF NOT EXISTS llm_runs (
    id UUID PRIMARY KEY,
    request_id TEXT,
    user_id TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    latency_ms INT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE llm_runs ADD COLUMN IF NOT EXISTS request_id TEXT;
CREATE INDEX IF NOT EXISTS idx_llm_runs_user_recent
    ON llm_runs (user_id, created_at DESC);
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = AsyncConnectionPool(
        conninfo=cfg.database_url.get_secret_value(),
        min_size=1,
        max_size=10,
        timeout=3.0,
        kwargs={"connect_timeout": 2, "options": "-c statement_timeout=3000"},
        open=False,
    )
    await pool.open(wait=True, timeout=5.0)
    async with pool.connection() as conn:
        await conn.execute(INIT_SQL)
        await conn.commit()
    app.state.pool = pool
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = req_id
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    resp.headers["X-Request-ID"] = req_id
    emit_json(
        "error" if resp.status_code >= 500 else "info",
        request_id=req_id,
        path=request.url.path,
        status_code=resp.status_code,
        latency_ms=ms,
    )
    return resp


class AskBody(BaseModel):
    user_id: str = "anon"
    prompt: str

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt vacío")
        return v


@app.get("/health")
async def health():
    try:
        async with app.state.pool.connection(timeout=2.0) as conn:
            await conn.execute("SELECT 1")
        return {"status": "ok"}
    except Exception:
        return JSONResponse({"status": "db_unavailable"}, status_code=503)


@app.post("/ask")
async def ask(
    request: Request,
    body: AskBody,
    delay_ms: int = Query(default=50, ge=0, le=2000),
):
    req_id = request.state.request_id
    try:
        async with app.state.pool.connection(timeout=2.0) as conn:
            await conn.execute("SELECT 1")
    except Exception:
        return JSONResponse({"status": "db_unavailable"}, status_code=503)

    t0 = time.perf_counter()

    async def stream():
        count = 0
        try:
            async for tok in llm.stream(body.prompt, delay_ms=delay_ms):
                count += 1
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
            generation_ms = int((time.perf_counter() - t0) * 1000)
        except Exception:
            emit_json("error", event="ask_generation_error", request_id=req_id)
            yield f"event: error\ndata: {json.dumps({'detail': 'generation_failed'})}\n\n"
            return

        t_persist = time.perf_counter()
        try:
            async with app.state.pool.connection(timeout=2.0) as conn:
                await conn.execute(
                    "INSERT INTO llm_runs (id, request_id, user_id, model, prompt_tokens, completion_tokens, latency_ms) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (
                        str(uuid.uuid4()),
                        req_id,
                        body.user_id,
                        llm.model_name,
                        len(body.prompt.split()),
                        count,
                        int((time.perf_counter() - t0) * 1000),
                    ),
                )
                await conn.commit()
            persist_ms = int((time.perf_counter() - t_persist) * 1000)
            total_ms = int((time.perf_counter() - t0) * 1000)
            emit_json(
                "info",
                event="ask_done",
                request_id=req_id,
                generation_ms=generation_ms,
                persist_ms=persist_ms,
                stream_duration_ms=total_ms,
                tokens=count,
            )
            yield f"event: done\ndata: {json.dumps({'request_id': req_id, 'latency_ms': total_ms})}\n\n"
        except Exception:
            emit_json("error", event="ask_stream_error", request_id=req_id)
            yield f"event: error\ndata: {json.dumps({'detail': 'persist_failed'})}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
