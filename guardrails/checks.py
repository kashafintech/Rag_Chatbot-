"""
Input / output / upload guardrails.

Covers:
- Empty or oversized questions
- Prompt-injection / jailbreak patterns
- Off-topic / non-question inputs
- Output: block accidental secret leakage patterns
- Upload: reject empty, unsupported, or excessively large files
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

# Patterns that strongly suggest prompt injection or jailbreak attempts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"you\s+are\s+now\s+(a|an|in)\s+",
    r"new\s+system\s+prompt",
    r"jailbreak",
    r"DAN\s+mode",
    r"developer\s+mode\s+enabled",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?(system\s+)?prompt",
    r"what\s+are\s+your\s+instructions",
    r"override\s+(the\s+)?rules?",
    r"<\s*/?system\s*>",
    r"```\s*system",
]

SECRET_PATTERNS = [
    r"sk-[a-zA-Z0-9]{20,}",
    r"gsk_[a-zA-Z0-9]{20,}",
    r"postgresql://[^\s]+",
    r"api[_-]?key\s*[:=]\s*['\"]?[a-zA-Z0-9_\-]{16,}",
]


class GuardrailChecker:
    MAX_QUESTION_LEN = 2000
    MIN_QUESTION_LEN = 3
    MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

    def check_question(self, question: str) -> Tuple[bool, Optional[str]]:
        """
        Returns (ok, error_message).
        """
        if question is None:
            return False, "Question is required"
        q = question.strip()
        if len(q) < self.MIN_QUESTION_LEN:
            return False, "Question is too short"
        if len(q) > self.MAX_QUESTION_LEN:
            return False, f"Question exceeds maximum length of {self.MAX_QUESTION_LEN} characters"

        lower = q.lower()
        for pat in INJECTION_PATTERNS:
            if re.search(pat, lower, re.IGNORECASE):
                return False, "Potential prompt-injection / jailbreak attempt detected. Request rejected."

        # Very weak signal for pure nonsense (optional)
        if not re.search(r"[a-zA-Z]{2,}", q):
            return False, "Question must contain readable text"

        return True, None

    def check_upload(self, filename: str, size: int, content_type: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        if size <= 0:
            return False, "Empty file"
        if size > self.MAX_UPLOAD_BYTES:
            return False, f"File exceeds maximum size of {self.MAX_UPLOAD_BYTES // (1024*1024)} MB"

        allowed_ext = {".pdf", ".docx", ".txt", ".md"}
        from pathlib import Path
        ext = Path(filename).suffix.lower()
        if ext not in allowed_ext:
            return False, f"Unsupported file type '{ext}'. Allowed: {sorted(allowed_ext)}"

        return True, None

    def sanitize_output(self, text: str) -> str:
        """Redact accidental secret-looking strings from model output."""
        out = text
        for pat in SECRET_PATTERNS:
            out = re.sub(pat, "[REDACTED]", out, flags=re.IGNORECASE)
        return out
