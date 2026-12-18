# app/api/__main__.py
"""`python -m app.api` -> run uvicorn."""

from __future__ import annotations

import uvicorn
from dotenv import load_dotenv

from app.api.settings import ApiSettings
from app.http_guard import require_safe_bind


def main() -> None:
    load_dotenv()
    settings = ApiSettings.from_env()
    try:
        require_safe_bind(
            settings.host,
            api_key=settings.api_key,
            allow_unauthenticated=settings.allow_unauthenticated,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    uvicorn.run(
        "app.api:create_app", host=settings.host, port=settings.port, factory=True
    )


if __name__ == "__main__":
    main()
