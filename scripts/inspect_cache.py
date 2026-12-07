"""Inspect a virtual KV cache address without exposing raw tensors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.kv.cache_manager import KVCacheManager  # noqa: E402
from app.memory.page_store import PageStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a Cognitive MMU KV cache address")
    parser.add_argument("address", nargs="?")
    args = parser.parse_args()
    settings = Settings.from_env()
    store = PageStore(settings.db_path)
    kv = KVCacheManager(store, settings)
    try:
        if args.address:
            metadata = kv.registry.get_cache_metadata(args.address)
            if metadata is None:
                print(f"Unknown cache address: {args.address}")
                return 1
            print(json.dumps(metadata, indent=2))
        else:
            print(kv.format_status())
    finally:
        kv.shutdown()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
