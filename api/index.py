"""
Vercel Python serverless entrypoint.

Vercel's @vercel/python runtime expects an ASGI/WSGI callable named `app`.
Do NOT wrap with Mangum here (that is for AWS Lambda-style handlers).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import app  # noqa: E402  — FastAPI ASGI application

# Optional: ensure components initialize on cold start import
try:
    from main import ensure_components

    ensure_components()
except Exception:
    # Schema / DB may not be reachable at import time; endpoints lazy-init again
    pass
