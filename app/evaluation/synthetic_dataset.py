"""Reproducible synthetic corpora for multi-hop memory experiments."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SyntheticDocument:
    name: str
    content: str
    role: str


@dataclass
class SyntheticDataset:
    name: str
    question: str
    documents: list[SyntheticDocument]
    expected_markers: list[str] = field(default_factory=list)
    query_chain: list[str] = field(default_factory=list)
    expected_page_roles: dict[str, str] = field(default_factory=dict)
    seed: int = 13
    extractors: list[str] = field(
        default_factory=lambda: [
            r"CUST-\d+", r"LEDGER-\d+", r"TXN-\d+", r"POL-\d+",
        ]
    )
    final_marker: str = "manual compliance approval"
    initial_extractor: str = r"CUST-\d+"

    @property
    def total_tokens_estimate(self) -> int:
        return sum(len(d.content.split()) for d in self.documents)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "question": self.question,
            "document_count": len(self.documents),
            "expected_markers": self.expected_markers,
            "query_chain": self.query_chain,
            "seed": self.seed,
        }


_FILLER = (
    "The operational handbook describes standard handling procedures for daily "
    "reconciliation, archival, and audit. Each team records its observations in "
    "the shared log and verifies them against the published schedule. Reference "
    "tables are maintained separately and are reviewed before each quarterly "
    "reporting cycle. Escalations follow the documented routing matrix."
)


def _padded(name: str, core: str, repetitions: int = 9) -> str:
    lines = [f"# {name}", "", core, ""]
    for index in range(repetitions):
        lines.extend(
            [
                f"## Section {index + 1}",
                _FILLER,
                f"Section {index + 1} reviewed by the operations group.",
                "",
            ]
        )
    return "\n".join(lines)


def build_multihop_dataset(seed: int = 13, noise_documents: int = 12) -> SyntheticDataset:
    """Four linked clues plus deterministic noise documents.

    Chain: customer id -> ledger reference -> transaction id -> status/policy
    -> business rule. Clues live in separate documents, and none of the noise
    documents contains a chain identifier.
    """
    rng = random.Random(seed)
    documents = [
        SyntheticDocument(
            "customer_directory.txt",
            _padded(
                "Customer Directory",
                "Customer CUST-8842 is registered in the northern region. "
                "The ledger reference for this customer is LEDGER-17.",
            ),
            "customer",
        ),
        SyntheticDocument(
            "transaction_ledger.md",
            _padded(
                "Transaction Ledger",
                "Ledger LEDGER-17 maps customer CUST-8842 to transaction TXN-5591. "
                "The entry was recorded after the nightly reconciliation.",
            ),
            "ledger",
        ),
        SyntheticDocument(
            "transaction_status.log",
            _padded(
                "Transaction Status Log",
                "Transaction TXN-5591 has status SETTLED_PENDING_REVIEW. "
                "The governing policy reference is POL-7.",
            ),
            "status",
        ),
        SyntheticDocument(
            "business_rules.py",
            _padded(
                "Business Rules",
                "POL-7 (RULE 7): SETTLED_PENDING_REVIEW requires manual compliance "
                "approval within two business days before settlement is final.",
            ),
            "rule",
        ),
    ]
    for index in range(noise_documents):
        body = "\n".join(
            [
                f"# Noise document {index}",
                "",
                "General reference note. " + _FILLER,
                "",
                " ".join(
                    rng.choice(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
                    for _ in range(120)
                ),
                "",
                _FILLER * 2,
            ]
        )
        documents.append(SyntheticDocument(f"noise_{index:02d}.txt", body, "noise"))

    return SyntheticDataset(
        name="multi_hop_chain_v1",
        question=(
            "For customer CUST-8842, identify the transaction, its status, and "
            "the business rule that governs it."
        ),
        documents=documents,
        expected_markers=[
            "TXN-5591", "SETTLED_PENDING_REVIEW", "POL-7", "manual compliance approval",
        ],
        query_chain=["CUST-8842", "LEDGER-17", "TXN-5591", "POL-7"],
        expected_page_roles={
            "customer": "customer_directory.txt",
            "ledger": "transaction_ledger.md",
            "status": "transaction_status.log",
            "rule": "business_rules.py",
        },
        seed=seed,
    )


def build_constraint_dataset(seed: int = 21) -> SyntheticDataset:
    """Corpus used for protected-instruction / pinned-page retention tests."""
    rng = random.Random(seed)
    documents = [
        SyntheticDocument(
            "protected_constraints.md",
            _padded(
                "Protected Constraints",
                "CONSTRAINT-ALPHA: all answers must include the audit code AUD-91. "
                "This constraint is pinned for the session.",
            ),
            "constraint",
        ),
        SyntheticDocument(
            "session_notes.txt",
            _padded(
                "Session Notes",
                "Session SESSION-44 uses constraint CONSTRAINT-ALPHA and records "
                "results in the audit trail.",
            ),
            "session",
        ),
    ]
    for index in range(8):
        documents.append(
            SyntheticDocument(
                f"filler_{index:02d}.txt",
                _padded("Filler", _FILLER * 3, repetitions=5),
                "noise",
            )
        )
    return SyntheticDataset(
        name="constraint_retention_v1",
        question="State the audit code required for this session.",
        documents=documents,
        expected_markers=["AUD-91"],
        seed=seed,
    )


def build_codebase_dataset(seed: int = 31, noise_documents: int = 10) -> SyntheticDataset:
    """Multi-module investigation corpus for v0.2 long-horizon benchmarks."""
    rng = random.Random(seed)
    documents = [
        SyntheticDocument(
            "api_controller.py",
            _padded(
                "API Controller",
                "API_ERR_42 is reported by the endpoint handler. The controller "
                "module responsible for it is CONTROLLER_MOD_7.",
            ),
            "controller",
        ),
        SyntheticDocument(
            "auth_middleware.py",
            _padded(
                "Auth Middleware",
                "CONTROLLER_MOD_7 delegates token validation to MIDDLEWARE_MOD_3 "
                "before the request reaches the handler.",
            ),
            "middleware",
        ),
        SyntheticDocument(
            "db_layer.py",
            _padded(
                "Database Layer",
                "MIDDLEWARE_MOD_3 opens its connection through DB_LAYER_9. "
                "Idle connections are retained by the pool after validation.",
            ),
            "database",
        ),
        SyntheticDocument(
            "test_suite.md",
            _padded(
                "Test Suite",
                "DB_LAYER_9 pool behavior is verified by TEST_SUITE_2, which "
                "checks connection lifecycle and cleanup.",
            ),
            "tests",
        ),
        SyntheticDocument(
            "fix_notes.txt",
            _padded(
                "Fix Notes",
                "TEST_SUITE_2 records the source-supported fix: close idle "
                "connections after validation and refresh the JWT middleware cache.",
            ),
            "fix",
        ),
    ]
    for index in range(noise_documents):
        documents.append(
            SyntheticDocument(
                f"unrelated_{index:02d}.txt",
                _padded("Unrelated module", _FILLER * 2, repetitions=4),
                "noise",
            )
        )
    return SyntheticDataset(
        name="codebase_investigation_v1",
        question=(
            "Investigate API_ERR_42: identify the controller, middleware, database "
            "layer and tests, then state the fix."
        ),
        documents=documents,
        expected_markers=[
            "CONTROLLER_MOD_7", "MIDDLEWARE_MOD_3", "DB_LAYER_9",
            "TEST_SUITE_2", "source-supported fix",
        ],
        query_chain=[
            "API_ERR_42", "CONTROLLER_MOD_7", "MIDDLEWARE_MOD_3",
            "DB_LAYER_9", "TEST_SUITE_2",
        ],
        expected_page_roles={
            "controller": "api_controller.py",
            "middleware": "auth_middleware.py",
            "database": "db_layer.py",
            "tests": "test_suite.md",
            "fix": "fix_notes.txt",
        },
        extractors=[
            r"CONTROLLER_MOD_\d+", r"MIDDLEWARE_MOD_\d+",
            r"DB_LAYER_\d+", r"TEST_SUITE_\d+",
        ],
        final_marker="source-supported fix",
        initial_extractor=r"API_ERR_42",
        seed=seed,
    )
