from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.runtime.config import RuntimeConfig
from app.runtime.exceptions import RuntimeConfigurationError, RuntimeNotInitialized
from app.runtime.runtime import CognitiveRuntime
from app.runtime.sync import CognitiveRuntimeSync
from cognitive_mmu import __version__


def _config(tmp_path: Path) -> dict:
    return {
        "db_path": str(tmp_path / "runtime.db"),
        "documents_dir": str(tmp_path / "documents"),
        "media_storage_path": str(tmp_path / "media"),
    }


def test_version_and_config_validation(tmp_path) -> None:
    assert __version__ == "1.0.0"
    config = RuntimeConfig.from_dict(_config(tmp_path))
    assert config.schema_version == 1
    with pytest.raises(RuntimeConfigurationError):
        RuntimeConfig.from_dict({**_config(tmp_path), "version": "0.9"})
    with pytest.raises(RuntimeConfigurationError):
        RuntimeConfig.from_dict({**_config(tmp_path), "trust_retrieval_policy": "bad"})


def test_config_from_json_file(tmp_path) -> None:
    path = tmp_path / "cognitive_mmu.json"
    path.write_text(json.dumps(_config(tmp_path)))
    config = RuntimeConfig.from_file(path)
    assert config.version == "1.0.0"
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text("version: 9.9.9\n")
    with pytest.raises(RuntimeConfigurationError):
        RuntimeConfig.from_file(yaml_path)


def test_async_lifecycle_and_memory_crud(tmp_path) -> None:
    async def scenario() -> None:
        runtime = CognitiveRuntime(_config(tmp_path))
        await runtime.initialize()
        created = await runtime.memory.store(
            "Project uses FastAPI", namespace="alpha", descriptor="backend", confidence=0.9
        )
        assert created["memory_id"].startswith("MEM_")
        results = await runtime.memory.retrieve("backend", namespace="alpha")
        assert results and results[0]["memory_id"] == created["memory_id"]
        updated = await runtime.memory.update(created["memory_id"], confidence=0.5)
        assert updated and updated["version"] == 2
        assert await runtime.memory.forget(created["memory_id"])
        assert await runtime.memory.retrieve("backend", namespace="alpha") == []
        await runtime.shutdown()

    asyncio.run(scenario())


def test_async_context_manager(tmp_path) -> None:
    async def scenario() -> None:
        async with CognitiveRuntime(_config(tmp_path)) as runtime:
            await runtime.memory.store("Persistent fact", namespace="ctx")
            status = await runtime.status()
            assert status["unified_memories"] == 1

    asyncio.run(scenario())


def test_not_initialized_error(tmp_path) -> None:
    runtime = CognitiveRuntime(_config(tmp_path))
    with pytest.raises(RuntimeNotInitialized):
        asyncio.run(runtime.status())


def test_sync_wrapper(tmp_path) -> None:
    runtime = CognitiveRuntimeSync(_config(tmp_path))
    runtime.initialize()
    try:
        runtime.store("SQLite database", namespace="sync")
        results = runtime.retrieve("database", namespace="sync")
        assert results
        assert runtime.status()["version"] == "1.0.0"
    finally:
        runtime.shutdown()


def test_verify_and_trust_retrieval(tmp_path) -> None:
    async def scenario() -> None:
        runtime = CognitiveRuntime(_config(tmp_path))
        await runtime.initialize()
        memory = await runtime.memory.store(
            "JWT expiry required", namespace="secure", source_id="DOC_JWT",
            descriptor="jwt config", confidence=0.9,
        )
        runtime.system.integrity.add_evidence(
            memory["memory_id"], "EV1", "JWT expiry required",
            source_id="DOC_JWT", trust_level="SOURCE_VERIFIED",
        )
        result = await runtime.verify(memory["memory_id"])
        assert result["status"] == "VERIFIED"
        trusted = await runtime.retrieve_trusted("jwt config", "strict")
        assert trusted
        report = await runtime.inspect(memory["memory_id"])
        assert report["unified"]["verification_status"] == "VERIFIED"
        await runtime.shutdown()

    asyncio.run(scenario())


def test_quarantine_excludes_memory(tmp_path) -> None:
    async def scenario() -> None:
        runtime = CognitiveRuntime(_config(tmp_path))
        await runtime.initialize()
        memory = await runtime.memory.store("Claim", namespace="q")
        assert await runtime.quarantine(memory["memory_id"], "suspicious")
        assert await runtime.memory.retrieve("Claim", namespace="q") == []
        await runtime.shutdown()

    asyncio.run(scenario())


def test_migration_from_v09(tmp_path) -> None:
    async def scenario() -> None:
        runtime = CognitiveRuntime(_config(tmp_path))
        await runtime.initialize()
        runtime.store.insert(
            "semantic_facts",
            fact_id="FCT_TEST", subject="X", predicate="uses", object="Y",
            statement="X uses Y", evidence_status="SOURCE_VERIFIED",
            recorded_at="2026-01-01T00:00:00+00:00",
        )
        migrated = await runtime.migrate()
        assert migrated >= 1
        assert runtime.unified.get("UNIFIED_FCT_TEST") is not None
        assert await runtime.migrate() == 0
        await runtime.shutdown()

    asyncio.run(scenario())


def test_subsystem_properties(tmp_path) -> None:
    async def scenario() -> None:
        runtime = CognitiveRuntime(_config(tmp_path))
        await runtime.initialize()
        assert runtime.execution is runtime.system.kv
        assert runtime.distributed is runtime.system.fabric
        assert runtime.adaptive is runtime.system.adaptive
        assert runtime.multimodal is runtime.system.multimodal
        assert runtime.verification is runtime.system.integrity
        assert runtime.governance is runtime.system.cognitive
        await runtime.shutdown()

    asyncio.run(scenario())
