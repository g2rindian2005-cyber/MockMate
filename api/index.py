"""Vercel serverless entry point.

Vercel rewrites /api/* and / to this function and passes the original
path in the `path` query parameter (see vercel.json), because a plain
rewrite would make FastAPI see /api/index.py for every request.
This wrapper restores the original path before handing off to the app.
Local run (uvicorn backend.main:app) does not use this file.
"""
import os
import sys
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.main import app as _app  # noqa: E402


async def app(scope, receive, send):
    if scope.get("type") == "http":
        qs = parse_qsl(scope.get("query_string", b"").decode("latin-1"))
        original = None
        rest = []
        for key, value in qs:
            if key == "path" and original is None:
                original = value
            else:
                rest.append((key, value))
        if original:
            scope = dict(scope)
            scope["path"] = original
            scope["raw_path"] = original.encode("latin-1")
            scope["query_string"] = urlencode(rest).encode("latin-1")
    await _app(scope, receive, send)
