"""Vercel serverless entry point.

Vercel's Python runtime looks for an ASGI app named `app` in api/index.py.
The real application lives in backend/main.py (same code as local run).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.main import app  # noqa: E402,F401
