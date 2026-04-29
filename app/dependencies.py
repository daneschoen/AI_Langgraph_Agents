from __future__ import annotations

from fastapi import Depends

from app.config import Settings, get_settings
from app.services.run_service import RunStore, get_run_store


def settings_dep() -> Settings:
    """FastAPI dependency that returns the application settings."""
    return get_settings()


def run_store_dep() -> RunStore:
    """FastAPI dependency that returns the RunStore singleton."""
    return get_run_store()
