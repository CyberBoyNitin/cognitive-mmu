# Cognitive MMU v1.0.0

## Unified Cognitive Memory Runtime

**Organization:** Kishwo Labs · **Release:** v1.0.0 (stable major release) · **Tag:** `v1.0.0`

## Cognitive MMU: External Validation Report

An independent validation milestone has been executed against v1.0.0:
`research/external_validation/REPORTS/COGNITIVE_MMU_EXTERNAL_VALIDATION.md`.
It tested semantic retrieval, context efficiency, memory verification,
predictive paging, cache policies and a real local LLM assistant with five
measured trials per condition. Findings are mixed: semantic retrieval and
governance showed measurable benefits; predictive paging and adaptive caching
added overhead without consistent gains. Hosted LLM, Mem0/Letta, GPU KV and
real multimodal understanding were **not tested**. Reproduce with
`python research/external_validation/scripts/run_all.py` and
`python research/external_validation/scripts/generate_report.py`.

Cognitive MMU is an experimental-but-stable memory-management runtime for AI
applications. It sits between an application and its memory systems and manages
how information is created, stored, retrieved, verified, updated, shared,
cached, evicted, recovered and optimized. It began with OS-style semantic virtual
memory and now provides a unified SDK over semantic pages, predictive paging,
execution-cache virtualization, governed long-term memory, multimodal evidence,
adaptive optimization, distributed multi-agent memory and active verification.

The core runtime is CPU-only and uses SQLite. No GPU or external LLM provider is
required.

---

## Installation

Python 3.11+ (tested on 3.14):

```powershell
cd cognitive-mmu
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install -e ".[api]"           # uploads and FastAPI endpoints
pip install -e ".[embeddings]"    # optional dense retrieval
pip install -e ".[runtime]"       # optional transformers/torch adapters
```

Verify: `python -m pytest -q` · `python -m app.main runtime status`

---

## Quick start

```python
import asyncio
from cognitive_mmu import CognitiveRuntime

async def main():
    runtime = CognitiveRuntime({"db_path": "data/demo.db"})
    await runtime.initialize()

    await runtime.memory.store(
        content="Project uses FastAPI and SQLite",
        namespace="project-alpha",
        descriptor="backend stack",
        confidence=0.9,
    )

    results = await runtime.memory.retrieve(
        query="What backend does the project use?",
        namespace="project-alpha",
    )
    print(results[0]["content_reference"])

    await runtime.shutdown()

asyncio.run(main())
```

Async context-manager form:

```python
async with CognitiveRuntime() as runtime:
    await runtime.memory.store("User prefers Python", namespace="user-1")
```

Synchronous applications can use `CognitiveRuntimeSync`.

---

## What is stable in v1.0

| Capability | Status | Entry point |
|---|---|---|
| Semantic pages, virtual addresses, page table, SQLite L3 | Stable | `runtime.memory`, `/memory/*` |
| Predictive paging, prefetch, page graph, hybrid retrieval | Stable (heuristic) | `runtime.memory`, `/memory/search` |
| KV manifests, lifecycle, mock/CPU/NVMe tiers | Stable | `runtime.execution`, `/kv/*` |
| Governed episodes, facts, procedures, conflicts, snapshots | Stable | `runtime.governance`, `/memory/*` |
| Evidence verification, trust states, temporal validity, quarantine | Stable | `runtime.verification`, `/integrity/*` |
| Adaptive telemetry, utility, policies, feedback, rollback | Stable (deterministic) | `runtime.adaptive`, `/adaptive/*` |
| Agent namespaces, sharing, RBAC, sync, distributed retrieval | Stable locally | `runtime.distributed`, `/distributed/*` |
| Multimodal assets/evidence, temporal retrieval | Stable (mock extraction) | `runtime.multimodal`, `/multimodal/*` |
| Unified SDK, schema v1, migration, CI | Stable | `cognitive_mmu` |

Experimental or unsupported on this host: GPU hardware metrics, vLLM/LMCache
native paths, real vision/speech models, LLM-assisted verification (advisory),
contextual bandits, real network transport/CRDTs. See
`benchmarks/design/CAPABILITY_MATRIX.md`.

---

## Architecture

```text
             cognitive_mmu.CognitiveRuntime (SDK)
                          |
   Interface | Semantic Memory | Retrieval & Paging | Execution Cache
   Governance | Verification | Adaptive | Distributed | Multimodal
   Resource Scheduler | Telemetry | Orchestrator
                          |
            UnifiedMemoryStore (SQLite schema v1)
                          |
      v0.1-v0.9 subsystems (reused, not rewritten)
```

The dependency direction is SDK → runtime → subsystem adapters → store. No
subsystem imports the SDK. See the Architecture section above and
`benchmarks/design/CAPABILITY_MATRIX.md`.

---

## CLI and API

```powershell
python -m app.main runtime status
python -m app.main runtime store "Project uses FastAPI"
python -m app.main runtime retrieve "backend"
python -m app.main runtime verify MEMORY_000001
python -m app.main runtime inspect MEMORY_000001
python -m app.main runtime migrate
python -m app.main runtime benchmark

python -m app.main memory predict "Investigate authentication"
python -m app.main integrity benchmark
python -m app.main distributed demo
python -m app.main multimodal status
python -m app.main serve --host 127.0.0.1
```

REST groups: `/runtime/*`, `/memory/*`, `/integrity/*`, `/adaptive/*`,
`/distributed/*`, `/multimodal/*`, `/kv/*`, `/cognitive/*`, plus `/health` and
the local `/inspector` UI. The API binds to localhost by default.

---

## Reference application and examples

`app/runtime/reference_agent.py` implements a memory-aware coding agent that
investigates a repository, stores architectural findings, ends the session,
restarts, retrieves and verifies those memories, and resumes without repeating
discovery.

`app/runtime/examples.py` contains five integration examples: basic chatbot,
persistent assistant, coding agent, multi-agent research and document
intelligence. Run all of them with `python -m app.main runtime examples`.

---

## Benchmarks and evidence

Reproducible commands:

```powershell
python -m app.main runtime benchmark
python -m app.main integrity benchmark
python -m app.main distributed benchmark
python -m app.main benchmark
```

Release benchmark (`data/runtime_benchmark_results.json`): basic, deterministic
and adaptive v1 runtimes all achieved retrieval accuracy **1.0** on identical
synthetic queries, with measured latencies **65.4 ms / 66.3 ms / 52.0 ms**. No
speedup is claimed from token counts alone.

Integrity benchmark (`data/integrity_benchmark_results.json`): standard and
governed retrieval had precision 0.5 and false-acceptance 1.0; trust-aware
retrieval had precision 1.0, false-acceptance 0.0, and detected both outdated
and contradictory memories. See `BENCHMARKS.md`.

**Tests:** 168 passing (`python -m pytest -q`, 673.5 s). CI workflow in
`.github/workflows/ci.yml`.

---

## Configuration

Environment variables use `CMMU_*` (with bare aliases from earlier versions).
The SDK uses `RuntimeConfig` from a dict, JSON or YAML file:

```python
from cognitive_mmu import RuntimeConfig
config = RuntimeConfig.from_file("cognitive_mmu.json")
print(config.version, config.schema_version, config.trust_retrieval_policy)
```

See `.env.example` for every supported environment variable.

---

## Documentation

- This README: installation, SDK quick start, CLI, architecture, capabilities, limits.
- `ALL_BENCHMARKS.md`: **single consolidated file** with every benchmark suite,
  scenario and measured value.
- `BENCHMARKS.md`: reproducible benchmark commands.
  `data/all_benchmark_results.json` merges all eight suites into one JSON file.
- `CHANGELOG.md`: release history.
- `benchmarks/design/`: scientific benchmark design, baselines, metrics and protocol.
- `data/*_benchmark_report.md`: generated reports from actual runs.

---

## Known limitations

- GPU memory statistics are not synthesized; vLLM and LMCache are capability-detected only.
- Media extraction uses deterministic mock adapters; originals are preserved.
- LLM-assisted verification is optional, advisory and never automatically trusted.
- Contextual bandits, CRDTs, real network transport and calibrated probabilities are research directions, not v1.0 features.
- Verification proves evidence consistency and artifact integrity, not factual truth.

---

## Release

Version 1.0.0 is tagged on GitHub:
https://github.com/CyberBoyNitin/cognitive-mmu/releases/tag/v1.0.0
