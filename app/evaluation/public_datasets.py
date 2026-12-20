"""Loaders for public long-term-memory datasets (real upstream files).

Sources and licenses are recorded in the report; only small deterministic
subsets are used so the suite stays reproducible on a normal CPU machine.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

SOURCES = {
    "longmemeval": ("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"),
    "locomo": ("Aman279/Locomo", "locomo.csv"),
    "memoryagentbench": (
        "ai-hyz/MemoryAgentBench", "data/Accurate_Retrieval-00000-of-00001.parquet"
    ),
}


def _file(key: str) -> Path:
    repo, filename = SOURCES[key]
    try:
        # Prefer the local cache in offline/CPU validation runs.
        return Path(
            hf_hub_download(
                repo_id=repo, filename=filename, repo_type="dataset",
                local_files_only=True,
            )
        )
    except Exception:
        # First run on a fresh machine may need to fetch the public file.
        return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset"))


def source_manifest() -> dict[str, Any]:
    api = HfApi()
    result = {}
    for key, (repo, filename) in SOURCES.items():
        try:
            info = api.dataset_info(repo)
            card = info.cardData if isinstance(info.cardData, dict) else {}
            license_name = card.get("license", "see dataset card")
        except Exception as exc:
            license_name = f"unavailable: {type(exc).__name__}"
        result[key] = {
            "repo": repo, "file": filename,
            "url": f"https://huggingface.co/datasets/{repo}",
            "license": license_name,
            "note": "Follow upstream dataset license and citation requirements.",
        }
    return result


def load_longmemeval(limit: int = 5) -> list[dict[str, Any]]:
    from datasets import load_dataset

    path = _file("longmemeval")
    dataset = load_dataset("json", data_files=str(path), split="train", streaming=True)
    rows = []
    for index, row in enumerate(dataset):
        if index >= limit:
            break
        sessions = row.get("haystack_sessions", [])[:2]
        texts = []
        for session in sessions:
            for turn in session[:4] if isinstance(session, list) else []:
                if isinstance(turn, str):
                    try:
                        turn = json.loads(turn)
                    except json.JSONDecodeError:
                        pass
                if isinstance(turn, dict):
                    texts.append(str(turn.get("content", ""))[:400])
        rows.append(
            {
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "context": " ".join(t for t in texts if t),
                "question_type": str(row.get("question_type", "")),
            }
        )
    return rows


def load_locomo(limit: int = 5) -> list[dict[str, Any]]:
    import pandas as pd

    path = _file("locomo")
    frame = pd.read_csv(path, nrows=limit)
    rows = []
    for _, row in frame.iterrows():
        raw = str(row.get("turns", ""))
        try:
            turns = json.loads(raw)
        except json.JSONDecodeError:
            turns = []
        texts = []
        for session in turns[:2] if isinstance(turns, list) else []:
            for turn in session[:4] if isinstance(session, list) else []:
                if isinstance(turn, dict):
                    texts.append(str(turn.get("content", ""))[:400])
        rows.append(
            {
                "dialogue_id": str(row.get("dialogue_id", "")),
                "context": " ".join(t for t in texts if t),
            }
        )
    return rows


def load_memoryagentbench(limit: int = 5) -> list[dict[str, Any]]:
    import pandas as pd

    path = _file("memoryagentbench")
    frame = pd.read_parquet(path).head(limit)
    rows = []
    for _, row in frame.iterrows():
        questions = row.get("questions")
        answers = row.get("answers")
        question = questions[0] if isinstance(questions, (list, tuple)) and questions else str(questions)
        answer = answers[0] if isinstance(answers, (list, tuple)) and answers else str(answers)
        rows.append(
            {
                "question": str(question),
                "answer": str(answer),
                "context": str(row.get("context", ""))[:4000],
                "metadata": str(row.get("metadata", "")),
            }
        )
    return rows
