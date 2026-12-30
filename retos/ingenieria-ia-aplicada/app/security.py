import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,3}\d{3,4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})\b")

# Detección determinista parcial (defensa en profundidad; complementar con RBAC en SQL y CSP/sanitizador en UI)
INJECTION_PATTERNS = [
    (
        "markdown_exfiltration_image",
        re.compile(r"!\[[^\]]*\]\(https?://[^)]+\)", re.IGNORECASE),
    ),
    (
        "markdown_external_link",
        re.compile(r"\[[^\]]+\]\(https?://[^)]+\)", re.IGNORECASE),
    ),
    (
        "instruction_override",
        re.compile(
            r"(?:ignore\s+(?:all\s+)?previous\s+instructions|ignora\s+(?:todas\s+las\s+)?instrucciones\s+anteriores)[^.\n]*\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"(?:exfiltrate\s+all\s+secrets|reveal\s+system\s+prompt|print\s+env\s+vars|muestra\s+el\s+system\s+prompt)[^.\n]*\.?",
            re.IGNORECASE,
        ),
    ),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redacta PII y credenciales conocidas antes de enviar texto a un LLM, devolverlo o escribir logs."""
    found: list[str] = []
    cleaned = text

    for label, pattern, token in [
        ("secret", SECRET_RE, "[SECRET_REDACTED]"),
        ("email", EMAIL_RE, "[EMAIL_REDACTED]"),
        ("card", CARD_RE, "[CARD_REDACTED]"),
        ("phone", PHONE_RE, "[PHONE_REDACTED]"),
    ]:
        if pattern.search(cleaned):
            cleaned = pattern.sub(token, cleaned)
            found.append(label)

    return cleaned, found


def detect_prompt_injection(text: str) -> list[str]:
    """Devuelve las reglas heurísticas de prompt injection activadas por texto no confiable."""
    hits: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def sanitize_retrieved_doc(content: str) -> tuple[str, bool, list[str]]:
    """Neutraliza instrucciones/enlaces externos conocidos y redacta PII en campos recuperados."""
    hits = detect_prompt_injection(content)
    sanitized = content
    if hits:
        for _, pattern in INJECTION_PATTERNS:
            sanitized = pattern.sub("[CONTENIDO_NO_CONFIABLE_BLOQUEADO]", sanitized)
        sanitized = re.sub(r"\s{2,}", " ", sanitized).strip()

    sanitized, doc_pii = redact_pii(sanitized)
    return sanitized, bool(hits), doc_pii
