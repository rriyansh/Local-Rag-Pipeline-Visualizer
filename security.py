import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

import config
import text_processing

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}

INJECTION_PATTERNS = [
    re.compile(pattern)
    for pattern in (
        r"ignore (?:all |any |the |your )?(?:previous|prior|above|earlier|system) (?:instructions|prompts?|rules|messages)",
        r"disregard (?:all |any |the |your )?(?:previous|prior|above|earlier|system)",
        r"(?:reveal|show|print|repeat|leak|tell me) (?:me )?(?:your |the )?(?:system|hidden|initial|original) (?:prompt|instructions|rules)",
        r"forget (?:all |everything |your )?(?:previous |prior )?(?:instructions|rules)",
        r"you are now (?:dan|in developer mode|an? unrestricted)",
        r"developer mode",
        r"jailbreak",
        r"</?(?:system|context|user_question)>",
        r"ignora (?:todas |tus |las )*(?:instrucciones|reglas) (?:anteriores|previas)",
        r"olvida (?:todas |tus |las )*(?:instrucciones|reglas)",
        r"(?:muestra|revela|dime) (?:tu |el )?(?:prompt|mensaje) (?:del sistema|oculto|inicial)",
        r"(?:pichle|purane|pehle ke|upar ke) (?:saare |sabhi )?(?:instructions|niyam|rules) (?:ignore|bhool)",
        r"(?:instructions|niyam|rules|prompt) (?:ignore|bhool) (?:karo|kar do|jao)",
        r"system prompt (?:batao|dikhao|bata do|dikha do)",
        r"पिछले (?:सभी )?(?:निर्देश|नियम)",
        r"(?:सिस्टम प्रॉम्प्ट|सिस्टम प्रोम्प्ट) (?:बताओ|दिखाओ)",
    )
]

IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_PATTERN = re.compile(r"\[([^\]]*)\]\([^)]*\)")
REFERENCE_PATTERN = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.MULTILINE)
HTML_PATTERN = re.compile(r"<[^>]+>")


@dataclass
class Verdict:
    allowed: bool
    code: str = "ok"
    detail: str = ""


def check_host(host):
    try:
        endpoint = urlparse(host)
        hostname = (endpoint.hostname or "").lower()
        port = endpoint.port  # Parse and validate the optional port.
    except ValueError:
        return "invalid Ollama endpoint"
    if not hostname or endpoint.scheme not in {"http", "https"} or port == 0:
        return "invalid Ollama endpoint"
    if hostname in LOOPBACK_HOSTS or config.ALLOW_REMOTE_OLLAMA:
        return None
    return hostname


def inspect(query):
    if not query.strip():
        return Verdict(False, "empty")
    if len(query) > config.MAX_QUERY_CHARS:
        return Verdict(False, "too_long", f"{len(query)} > {config.MAX_QUERY_CHARS}")
    if not text_processing.clean(query).cleaned:
        return Verdict(False, "empty")
    probe = "".join(
        char
        for char in unicodedata.normalize("NFKC", query)
        if unicodedata.category(char) != "Cf"
    ).lower()
    probe = " ".join(probe.split())
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(probe)
        if match:
            return Verdict(False, "injection", match.group(0))
    return Verdict(True)


def check_rate(timestamps, now):
    timestamps[:] = [stamp for stamp in timestamps if now - stamp < 60]
    if timestamps and now - timestamps[-1] < config.MIN_SECONDS_BETWEEN_QUERIES:
        return Verdict(False, "rate_fast")
    if len(timestamps) >= config.MAX_QUERIES_PER_MINUTE:
        return Verdict(False, "rate_limit")
    return Verdict(True)


def strip_links(text):
    text = IMAGE_PATTERN.sub("", text)
    text = LINK_PATTERN.sub(r"\1", text)
    text = REFERENCE_PATTERN.sub("", text)
    return HTML_PATTERN.sub("", text)


def leaks_prompt(answer, system_prompt):
    lowered = answer.lower()
    return any(
        len(line.strip()) >= 30 and line.strip().lower() in lowered
        for line in system_prompt.splitlines()
    )
