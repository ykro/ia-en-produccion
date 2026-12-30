from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import psycopg

from app.prompts import PROMPT_REGISTRY, get_prompt_config
from app.rag_service import answer_question, hybrid_search_pg, init_schema_and_seed
from app.schemas import AgentRequest, AgentResponse, AnswerPayload, AskRequest
from app.tools import run_bounded_agent

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_PATH = ROOT_DIR / "data" / "docs.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    database_url: SecretStr
    prompt_version: str = "v1"
    llm_provider: str = "local"
    auth_tokens_json: SecretStr = SecretStr(
        '{"tok-alpha-local":"tenant-alpha","tok-beta-local":"tenant-beta"}'
    )
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.8-flash"

    @field_validator("database_url")
    @classmethod
    def validate_db_url(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("DATABASE_URL es obligatoria y no puede estar vacía.")
        return value

    @field_validator("prompt_version")
    @classmethod
    def validate_prompt_version(cls, value: str) -> str:
        get_prompt_config(value)
        return value

    def parsed_auth_tokens(self) -> dict[str, str]:
        mapping = json.loads(self.auth_tokens_json.get_secret_value())
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("AUTH_TOKENS_JSON debe ser un diccionario token -> tenant_id.")
        return {str(k): str(v) for k, v in mapping.items()}


settings = Settings()
AUTH_TOKEN_MAP = settings.parsed_auth_tokens()

logger = logging.getLogger("asistente_rag")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
logger.handlers = [handler]


def log_json(level: str, **fields: object) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        **fields,
    }
    logger.info(json.dumps(record, ensure_ascii=False))


def get_db_connection() -> psycopg.Connection:
    return psycopg.connect(
        settings.database_url.get_secret_value(),
        connect_timeout=2,
    )


def resolve_authenticated_tenant(
    authorization: str | None = Header(default=None),
) -> str:
    """Resuelve tenant_id desde un Bearer token en el servidor; nunca confía en el body."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Falta cabecera Authorization: Bearer <token> válida.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    tenant_id = AUTH_TOKEN_MAP.get(token)
    if not tenant_id:
        raise HTTPException(status_code=401, detail="Token inválido o revocado.")
    return tenant_id


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with get_db_connection() as conn:
        seeded = init_schema_and_seed(conn, DOCS_PATH)
    log_json(
        "INFO",
        event="startup_ready",
        request_id="startup",
        docs_seeded=seeded,
        prompt_version=settings.prompt_version,
        provider=settings.llm_provider,
        model_name="local-sim" if settings.llm_provider == "local" else settings.gemini_model,
    )
    yield


app = FastAPI(title="asistente-ia · Apps y Agentes con LLMs", lifespan=lifespan)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.prompt_version = settings.prompt_version
    start = time.perf_counter()
    response: Response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-Id"] = request_id
    log_json(
        "INFO",
        request_id=request_id,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=latency_ms,
        prompt_version=getattr(request.state, "prompt_version", settings.prompt_version),
    )
    return response


def check_health_snapshot() -> dict[str, object]:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            has_vec = cur.fetchone() is not None
            cur.execute("SELECT COUNT(*) FROM rag_docs;")
            docs_count = int(cur.fetchone()[0])
    return {
        "status": "ok",
        "pgvector": has_vec,
        "docs_count": docs_count,
        "prompt_version": settings.prompt_version,
        "model_name": "local-sim" if settings.llm_provider == "local" else settings.gemini_model,
    }


@app.get("/health")
def health():
    try:
        return check_health_snapshot()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Postgres o pgvector no disponibles ({type(exc).__name__}).",
        ) from exc


@app.get("/prompts")
def list_prompts():
    return {
        "active_version": settings.prompt_version,
        "available": {
            ver: {
                "description": cfg.description,
                "max_output_tokens": cfg.max_output_tokens,
            }
            for ver, cfg in PROMPT_REGISTRY.items()
        },
    }


@app.post("/ask", response_model=AnswerPayload)
def ask(
    req: AskRequest,
    request: Request,
    tenant_id: str = Depends(resolve_authenticated_tenant),
):
    version = req.prompt_version or settings.prompt_version
    try:
        prompt_cfg = get_prompt_config(version)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    request.state.prompt_version = prompt_cfg.version
    start = time.perf_counter()
    try:
        with get_db_connection() as conn:
            payload, retrieved_ids = answer_question(
                conn=conn,
                tenant_id=tenant_id,
                question=req.question,
                top_k=req.top_k,
                prompt_cfg=prompt_cfg,
                provider=settings.llm_provider,
                gemini_api_key=settings.gemini_api_key.get_secret_value(),
                gemini_model=settings.gemini_model,
            )
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            cited_ids = [c.doc_id for c in payload.citations]
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO rag_traces (
                        request_id, tenant_id, prompt_version, provider, model_name,
                        retrieved_doc_ids, cited_doc_ids, attempts,
                        abstained, abstention_reason, pii_redacted_count,
                        injection_blocked, latency_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        request.state.request_id,
                        tenant_id,
                        payload.prompt_version,
                        payload.provider,
                        payload.model_name,
                        retrieved_ids,
                        cited_ids,
                        payload.attempts,
                        payload.abstained,
                        payload.abstention_reason,
                        len(payload.pii_redacted),
                        payload.injection_blocked,
                        latency_ms,
                    ),
                )
            conn.commit()
    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Error al consultar Postgres ({type(exc).__name__}).",
        ) from exc

    return payload


@app.post("/agent/run", response_model=AgentResponse)
def agent_run(
    req: AgentRequest,
    tenant_id: str = Depends(resolve_authenticated_tenant),
):
    try:
        with get_db_connection() as conn:
            def _search(t_id: str, query: str, top_k: int):
                return hybrid_search_pg(conn, t_id, query, top_k=top_k)

            return run_bounded_agent(
                tenant_id=tenant_id,
                req=req,
                search_fn=_search,
                health_fn=check_health_snapshot,
            )
    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Error al ejecutar tools sobre Postgres ({type(exc).__name__}).",
        ) from exc
