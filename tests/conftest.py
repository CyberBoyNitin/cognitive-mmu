from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterator

import pytest

from app.core.config import Settings
from app.system import CognitiveMMUSystem


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return replace(
        Settings(),
        db_path=tmp_path / "test_mmu.db",
        documents_dir=tmp_path / "documents",
        embedding_enabled=False,
        tokenizer_backend="auto",
    )


@pytest.fixture
def system(settings: Settings) -> Iterator[CognitiveMMUSystem]:
    instance = CognitiveMMUSystem.create(settings)
    yield instance
    instance.close()


@pytest.fixture
def manager(system: CognitiveMMUSystem):
    return system.manager


def long_text(lines: int = 180, prefix: str = "subject") -> str:
    return "\n".join(
        f"{prefix} record {index}: alpha beta gamma delta epsilon zeta eta theta"
        for index in range(lines)
    )
