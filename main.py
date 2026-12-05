"""Root ASGI entrypoint for Vercel and standard FastAPI runners."""
from backend.main import app

__all__ = ["app"]
