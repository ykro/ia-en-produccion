import json, os, time
import httpx, pytest

BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def test_health_ok_and_request_id():
    resp = httpx.get(
        f"{BASE}/health", headers={"X-Request-ID": "req-test-1"}, timeout=3.0
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.headers.get("X-Request-ID") == "req-test-1"


def test_ask_rejects_blank_prompt():
    resp = httpx.post(
        f"{BASE}/ask",
        json={"user_id": "test-u1", "prompt": "   "},
        timeout=3.0,
    )
    assert resp.status_code == 422


def test_ask_streams_json_sse_with_newlines():
    tokens = []
    done_payload = None
    saw_error = False
    current_event = "message"

    with httpx.stream(
        "POST",
        f"{BASE}/ask",
        headers={"X-Request-ID": "req-ask-1"},
        json={"user_id": "test-u1", "prompt": "línea 1\nrevisa healthcheck"},
        timeout=5.0,
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert resp.headers.get("x-accel-buffering") == "no"
        assert resp.headers.get("X-Request-ID") == "req-ask-1"
        for line in resp.iter_lines():
            if not line:
                current_event = "message"
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                payload = json.loads(line.removeprefix("data:").strip())
                if current_event == "done":
                    done_payload = payload
                elif current_event == "error":
                    saw_error = True
                elif "token" in payload:
                    tokens.append(payload["token"])

    assert not saw_error
    assert len(tokens) >= 3
    assert any("\n" in t for t in tokens)
    assert done_payload is not None
    assert done_payload["request_id"] == "req-ask-1"


@pytest.mark.skipif(
    os.getenv("TEST_DB_DOWN") != "1", reason="Correr con db detenida"
)
def test_health_returns_503_when_db_down():
    t0 = time.perf_counter()
    resp = httpx.get(f"{BASE}/health", timeout=3.0)
    assert resp.status_code == 503
    assert (time.perf_counter() - t0) < 3.0
