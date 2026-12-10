"""Basic input validation and PII masking.

This is a first line of defence for a demo. It is regex/heuristic based and will
miss things. It is NOT a replacement for a proper DLP / guardrail layer.
"""
import re
from typing import List, Tuple

from .config import settings

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_NIC_OLD = re.compile(r"(?<![A-Za-z0-9])\d{9}[VvXx](?![A-Za-z0-9])")      # e.g. 912345678V
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")        # 13-19 digits
_PHONE_LK = re.compile(r"(?<![\d+])(?:\+94|0094|0)[ -]?7\d[ -]?\d{3}[ -]?\d{4}(?!\d)")
_NIC_NEW = re.compile(r"(?<!\d)\d{12}(?!\d)")                              # e.g. 199012345678
_ACCOUNT = re.compile(r"(?<!\d)\d{8,18}(?!\d)")                            # generic long numbers

_INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|earlier)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"you are now\b",
    r"\bdeveloper mode\b",
    r"\bjailbreak\b",
    r"pretend (to be|you are)",
]
_INJECTION = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

BLOCKED_REPLY = (
    "I'm sorry, I can't help with that request. I can assist with general banking "
    "questions such as cards, accounts, and branch services."
)


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def validate_input(text: str) -> str:
    """Return cleaned text or raise ValueError with a user-safe message."""
    if not isinstance(text, str):
        raise ValueError("Message must be text.")
    text = _CONTROL_CHARS.sub("", text).strip()
    if not text:
        raise ValueError("Message is empty.")
    if len(text) > settings.max_input_chars:
        raise ValueError(f"Message is too long (max {settings.max_input_chars} characters).")
    return text


def mask_pii(text: str) -> Tuple[str, List[str]]:
    """Replace likely PII with placeholders. Returns (masked_text, sorted types found)."""
    found: set = set()

    def sub(pattern, label, s, check=None):
        def repl(m):
            if check is not None and not check(m.group(0)):
                return m.group(0)
            found.add(label)
            return f"[{label}]"
        return pattern.sub(repl, s)

    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_NIC_OLD, "NIC", text)
    text = sub(_CARD_CANDIDATE, "CARD_NUMBER", text,
               check=lambda s: 13 <= len(re.sub(r"\D", "", s)) <= 19 and _luhn_ok(re.sub(r"\D", "", s)))
    # Long digit groups that failed the Luhn check (e.g. a mistyped card) are still masked.
    text = sub(_CARD_CANDIDATE, "ACCOUNT_NUMBER", text,
               check=lambda s: 13 <= len(re.sub(r"\D", "", s)) <= 19)
    text = sub(_PHONE_LK, "PHONE", text)
    text = sub(_NIC_NEW, "NIC", text)
    text = sub(_ACCOUNT, "ACCOUNT_NUMBER", text)
    return text, sorted(found)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))