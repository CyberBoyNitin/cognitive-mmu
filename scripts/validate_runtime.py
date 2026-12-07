"""Report actual runtime capabilities (never infer unsupported features)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.memory.page_store import PageStore  # noqa: E402
from app.kv.cache_manager import KVCacheManager  # noqa: E402


def main() -> int:
    settings = Settings.from_env()
    store = PageStore(settings.db_path)
    kv = KVCacheManager(store, settings)
    try:
        print(json.dumps(kv.capabilities(), indent=2))
        print()
        print(kv.adapter.get_capabilities().format_report())
    finally:
        kv.shutdown()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
