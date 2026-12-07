from __future__ import annotations

import json

from app.memory.page import PAGE_ID_RE, make_descriptor, normalize_text
from app.system import CognitiveMMUSystem

from conftest import long_text


def test_documents_split_into_correctly_sized_pages(system: CognitiveMMUSystem) -> None:
    text = long_text(220)
    result = system.manager.allocate_page(text, source_name="large.txt")
    assert len(result.pages) > 1
    assert all(page.token_count <= system.settings.page_size for page in result.pages)
    assert [page.page_index for page in result.pages] == list(range(len(result.pages)))
    reconstructed = "".join(page.raw_text for page in result.pages)
    assert normalize_text(text) == reconstructed
    assert result.total_tokens == sum(p.token_count for p in result.pages)


def test_stable_identifiers_and_descriptors(system: CognitiveMMUSystem) -> None:
    result = system.manager.allocate_page(long_text(60), source_name="stable.py")
    for page in result.pages:
        assert PAGE_ID_RE.match(page.page_id)
        assert page.virtual_address == "VA_" + page.page_id.split("_")[1]
        assert page.descriptor
        assert system.tokenizer.count(page.descriptor) <= 12
        # The id/address survive a store and page-table round trip.
        from_store = system.manager.get_page(page.page_id)
        from_table = system.manager.page_table.get_by_virtual_address(page.virtual_address)
        assert from_store is not None and from_store.page_id == page.page_id
        assert from_table is not None and from_table.page_id == page.page_id


def test_ingest_supports_common_text_formats(system: CognitiveMMUSystem, tmp_path) -> None:
    files = {
        "notes.md": "# Title\nmarkdown content here\n",
        "module.py": "def handler(value):\n    return value + 1\n",
        "app.js": "const handler = (value) => value + 1;\n",
        "data.json": json.dumps({"key": "value", "items": [1, 2, 3]}),
    }
    for name, content in files.items():
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        result = system.manager.ingest_file(path)
        assert result.pages and result.pages[0].raw_text


def test_embeddings_are_optional(system: CognitiveMMUSystem) -> None:
    result = system.manager.allocate_page(long_text(30), source_name="plain.txt")
    assert all(p.embedding is None for p in result.pages)
    assert system.manager.retrieval.info()["method"] == "lexical_bm25"


def test_descriptor_is_compact_and_deterministic() -> None:
    text = "JWT authentication middleware validates tokens. JWT tokens expire."
    assert make_descriptor(text) == make_descriptor(text)
    assert len(make_descriptor(text).split()) <= 12
