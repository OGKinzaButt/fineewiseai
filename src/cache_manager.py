"""
cache_manager.py
-----------------
Registers a global LangChain LLM cache so repeated prompts skip the API
call entirely. LangChain checks the active cache before every call to
`.invoke()` / `.stream()`; on a hit it returns the stored response instead
of billing a new request.

    InMemoryCache          SQLiteCache
    ------------------     ------------------
    Stored in RAM           Stored in a .db file on disk
    Fastest                 Fast, slightly slower (disk I/O)
    Cleared on restart      Survives app restarts
    Best for: one session   Best for: reusing across sessions
"""

import os
from langchain_core.globals import set_llm_cache
from langchain_community.cache import InMemoryCache, SQLiteCache

from . import config


def apply_cache(option: str) -> str:
    """
    Registers the chosen cache globally. Returns a short status string for
    display in the sidebar.
    """
    if option == "In-memory cache":
        set_llm_cache(InMemoryCache())
        return "In-memory cache active (cleared when the app restarts)."

    if option == "SQLite cache (persistent)":
        cache_dir = os.path.dirname(config.SQLITE_CACHE_PATH)
        os.makedirs(cache_dir, exist_ok=True)
        set_llm_cache(SQLiteCache(database_path=config.SQLITE_CACHE_PATH))
        return f"SQLite cache active at {config.SQLITE_CACHE_PATH}"

    # "No cache"
    set_llm_cache(None)
    return "Caching disabled — every request calls the API."
