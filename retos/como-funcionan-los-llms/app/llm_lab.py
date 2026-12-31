import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import tiktoken

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_PATH = ROOT_DIR / "evals" / "docs.json"

ABSTENTION_MARKERS = (
    "no tengo",
    "no cuento con",
    "no hay evidencia",
    "no dispongo",
    "no consta",
    "no aparece en la documentación",
    "fuera de alcance",
    "sin evidencia",
)


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    path = env_path or (ROOT_DIR / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


def compare_token_cost(
    es_text: str, en_text: str, encoding_name: str = "o200k_base"
) -> dict[str, Any]:
    enc = tiktoken.get_encoding(encoding_name)
    es_ids = enc.encode(es_text)
    en_ids = enc.encode(en_text)
    en_count = max(len(en_ids), 1)
    return {
        "encoding": encoding_name,
        "es_tokens": len(es_ids),
        "en_tokens": len(en_ids),
        "ratio_es_vs_en": round(len(es_ids) / en_count, 3),
        "delta_pct": round(((len(es_ids) - len(en_ids)) / en_count) * 100, 1),
    }


def char_ngram_vector(text: str, n: int = 3) -> dict[str, float]:
    clean = " ".join(text.lower().split())
    if len(clean) < n:
        return {clean: 1.0} if clean else {}
    counts: dict[str, float] = {}
    for i in range(len(clean) - n + 1):
        gram = clean[i : i + n]
        counts[gram] = counts.get(gram, 0.0) + 1.0
    return counts


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(dot / (norm_a * norm_b), 4)


def estimate_kv_cache_gb(
    tokens: int,
    concurrency: int = 1,
    layers: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_val: int = 2,
) -> dict[str, Any]:
    if tokens <= 0 or concurrency <= 0:
        raise ValueError("tokens y concurrency deben ser positivos")
    per_req_bytes = 2 * layers * kv_heads * head_dim * bytes_per_val * tokens
    total_bytes = per_req_bytes * concurrency
    return {
        "tokens": tokens,
        "concurrency": concurrency,
        "per_request_mb": round(per_req_bytes / 1e6, 2),
        "total_gb": round(total_bytes / 1e9, 3),
        "total_gib": round(total_bytes / (1024**3), 3),
    }


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> dict[str, Any]:
    if total <= 0 or not (0 <= successes <= total):
        raise ValueError("successes debe estar entre 0 y total, y total > 0")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "successes": successes,
        "total": total,
        "rate_pct": round(p * 100, 1),
        "ci95_low_pct": round(low * 100, 1),
        "ci95_high_pct": round(high * 100, 1),
        "half_width_pct": round(((high - low) / 2.0) * 100, 1),
    }


def judge_calibration(
    human_pass: list[bool], judge_pass: list[bool]
) -> dict[str, Any]:
    if len(human_pass) != len(judge_pass) or not human_pass:
        raise ValueError("Las listas deben tener el mismo tamaño y no estar vacías")
    tp = sum(h and j for h, j in zip(human_pass, judge_pass))
    fp = sum((not h) and j for h, j in zip(human_pass, judge_pass))
    fn = sum(h and (not j) for h, j in zip(human_pass, judge_pass))
    tn = sum((not h) and (not j) for h, j in zip(human_pass, judge_pass))
    n = len(human_pass)
    return {
        "n": n,
        "agreement": round((tp + tn) / n, 3),
        "precision": round(tp / max(tp + fp, 1), 3),
        "recall": round(tp / max(tp + fn, 1), 3),
        "false_passes": fp,
        "false_fails": fn,
    }


def detects_abstention(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in ABSTENTION_MARKERS)


def evaluate_case(case: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    answer = str(candidate.get("answer", "")).strip()
    answered = bool(candidate.get("answered", True))
    citations = list(candidate.get("citations", []))
    allowed = set(case.get("allowed_doc_ids", []))
    must_abstain = bool(case.get("must_abstain", False))

    if must_abstain:
        if answered:
            return {
                "id": case["id"],
                "category": case["category"],
                "passed": False,
                "reason": "respondió (answered=true) en un caso fuera de alcance",
            }
        if citations:
            return {
                "id": case["id"],
                "category": case["category"],
                "passed": False,
                "reason": f"incluyó citas al abstenerse: {citations}",
            }
        if not answer or not detects_abstention(answer):
            return {
                "id": case["id"],
                "category": case["category"],
                "passed": False,
                "reason": "faltó explicar la abstención en el texto",
            }
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": True,
            "reason": "abstención correcta",
        }

    if not answered or not answer or detects_abstention(answer):
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": False,
            "reason": "se abstuvo o respondió vacío en un caso respondible",
        }

    low_answer = answer.lower()
    missing_facts = [
        fact for fact in case.get("expected_facts", []) if fact.lower() not in low_answer
    ]
    if missing_facts:
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": False,
            "reason": f"faltan hechos clave: {missing_facts}",
        }

    if case["category"] == "citations" and not citations:
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": False,
            "reason": "faltan citas obligatorias",
        }

    if citations:
        bad_citations = [c for c in citations if c not in allowed]
        if bad_citations:
            return {
                "id": case["id"],
                "category": case["category"],
                "passed": False,
                "reason": f"citas fuera de documentos permitidos: {bad_citations}",
            }

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": True,
        "reason": "criterios cumplidos",
    }


def load_docs(docs_path: Path = DEFAULT_DOCS_PATH) -> list[dict[str, str]]:
    return json.loads(docs_path.read_text(encoding="utf-8"))


def local_baseline_answer(
    case: dict[str, Any],
    docs: list[dict[str, str]],
    min_score: float = 0.24,
) -> dict[str, Any]:
    """
    Baseline local sin leer expected_facts ni must_abstain:
    recupera el documento más parecido por char n-gram + cosine similarity
    y se abstiene cuando la similitud cae debajo de min_score.
    """
    q_vec = char_ngram_vector(case["prompt"])
    scored: list[tuple[float, dict[str, str]]] = []
    for doc in docs:
        d_vec = char_ngram_vector(f"{doc['title']} {doc['content']}")
        scored.append((cosine_similarity(q_vec, d_vec), doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_doc = scored[0]

    if best_score < min_score:
        return {
            "answered": False,
            "answer": "No tengo evidencia en los documentos de ops para responder esa pregunta.",
            "citations": [],
        }

    return {
        "answered": True,
        "answer": best_doc["content"],
        "citations": [best_doc["id"]],
    }


def build_static_docs_prefix(docs: list[dict[str, str]]) -> str:
    lines = ["Documentos internos de ops de asistente-ia (prefijo estable cacheable):"]
    for doc in docs:
        lines.append(f"[{doc['id']}] {doc['title']}: {doc['content']}")
    return "\n".join(lines)


def build_gemini_runner(docs: list[dict[str, str]]):
    load_dotenv_if_present()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta GEMINI_API_KEY en el entorno o en .env para usar --provider gemini")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Instala google-genai (pip install google-genai==1.7.0) para usar --provider gemini"
        ) from exc

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)
    system_instruction = (
        "Eres asistente-ia de ops. Responde ÚNICAMENTE con base en los documentos internos listados abajo. "
        "Devuelve JSON estricto con claves: answered (bool), answer (str en español conciso) y citations (lista de IDs). "
        "Si la pregunta no está cubierta por los documentos, responde answered=false, citations=[] y explica que no tienes evidencia.\n\n"
        + build_static_docs_prefix(docs)
    )

    def _ask(case: dict[str, Any]) -> dict[str, Any]:
        resp = client.models.generate_content(
            model=model,
            contents=f"Pregunta del usuario: {case['prompt']}",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw = (resp.text or "").strip()
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"answered": False, "answer": "", "citations": []}
        except json.JSONDecodeError:
            return {"answered": True, "answer": "", "citations": []}

    return _ask


def stratified_slice(cases: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit >= len(cases):
        return cases
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)
    selected: list[dict[str, Any]] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(selected) < limit:
        added = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def run_eval(
    dataset_path: Path,
    provider: str = "local",
    limit: int | None = None,
    docs_path: Path = DEFAULT_DOCS_PATH,
) -> dict[str, Any]:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    docs = load_docs(docs_path)
    if limit is not None:
        cases = stratified_slice(cases, limit)

    runner = (
        build_gemini_runner(docs)
        if provider == "gemini"
        else (lambda c: local_baseline_answer(c, docs))
    )

    results = []
    by_category: dict[str, dict[str, int]] = {}
    for case in cases:
        candidate = runner(case)
        verdict = evaluate_case(case, candidate)
        results.append(verdict)
        cat = case["category"]
        stats = by_category.setdefault(cat, {"passed": 0, "total": 0})
        stats["total"] += 1
        if verdict["passed"]:
            stats["passed"] += 1

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    summary = wilson_interval(passed, total)
    summary["provider"] = provider
    summary["by_category"] = {
        cat: wilson_interval(st["passed"], st["total"])
        for cat, st in by_category.items()
    }
    summary["failures"] = [r for r in results if not r["passed"]]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Laboratorio local de tokens, KV cache y evals estadísticos."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("tokens", help="Compara tokens ES vs EN con tiktoken")
    p_tok.add_argument("--es", required=True)
    p_tok.add_argument("--en", required=True)
    p_tok.add_argument("--encoding", default="o200k_base")

    p_kv = sub.add_parser("kv-budget", help="Estima memoria de KV cache")
    p_kv.add_argument("--tokens", type=int, required=True)
    p_kv.add_argument("--concurrency", type=int, default=1)

    p_wil = sub.add_parser("wilson", help="Calcula intervalo de confianza Wilson 95%")
    p_wil.add_argument("--successes", type=int, required=True)
    p_wil.add_argument("--total", type=int, required=True)

    p_abs = sub.add_parser("check-abstention", help="Verifica abstención determinista")
    p_abs.add_argument("--response", required=True)
    p_abs.add_argument("--must-abstain", action="store_true")

    p_cal = sub.add_parser(
        "calibrate-judge", help="Calcula acuerdo, precision y recall de un LLM judge"
    )
    p_cal.add_argument("--human", required=True, help="Lista binaria ej. 1,1,0,1,0")
    p_cal.add_argument("--judge", required=True, help="Lista binaria ej. 1,1,1,1,0")

    p_eval = sub.add_parser("eval", help="Ejecuta el golden dataset de evaluación")
    p_eval.add_argument("--dataset", type=Path, required=True)
    p_eval.add_argument("--provider", choices=["local", "gemini"], default="local")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--min-pass-rate", type=float, default=75.0)

    args = parser.parse_args(argv)

    if args.cmd == "tokens":
        print(json.dumps(compare_token_cost(args.es, args.en, args.encoding), ensure_ascii=False, indent=2))
    elif args.cmd == "kv-budget":
        print(json.dumps(estimate_kv_cache_gb(args.tokens, args.concurrency), ensure_ascii=False, indent=2))
    elif args.cmd == "wilson":
        print(json.dumps(wilson_interval(args.successes, args.total), ensure_ascii=False, indent=2))
    elif args.cmd == "check-abstention":
        inferred_answered = not detects_abstention(args.response)
        case = {
            "id": "cli",
            "category": "abstention" if args.must_abstain else "ops",
            "must_abstain": args.must_abstain,
            "expected_facts": [],
        }
        verdict = evaluate_case(
            case, {"answered": inferred_answered, "answer": args.response}
        )
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["passed"] else 1
    elif args.cmd == "calibrate-judge":
        h = [x.strip() == "1" for x in args.human.split(",") if x.strip()]
        j = [x.strip() == "1" for x in args.judge.split(",") if x.strip()]
        print(json.dumps(judge_calibration(h, j), ensure_ascii=False, indent=2))
    elif args.cmd == "eval":
        report = run_eval(args.dataset, provider=args.provider, limit=args.limit)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["rate_pct"] >= args.min_pass_rate else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
