from __future__ import annotations

from app.memory.predictive_paging import Prediction, PredictivePagingEngine
from app.system import CognitiveMMUSystem


def _corpus(system: CognitiveMMUSystem) -> dict[str, str]:
    first = system.manager.allocate_page(
        "JWT authentication middleware validates bearer tokens and checks expiry.\n" * 12,
        source_name="auth.txt",
    ).pages[0].page_id
    second = system.manager.allocate_page(
        "Database connection pooling reuses open connections across requests.\n" * 12,
        source_name="db.txt",
    ).pages[0].page_id
    return {"auth": first, "db": second}


def test_task_relevance_ranking(system: CognitiveMMUSystem) -> None:
    ids = _corpus(system)
    task = system.manager.planner.plan("Explain JWT authentication middleware")
    predictions = system.manager.predictor.predict_next_pages(task, set())
    assert predictions
    assert predictions[0].page_id == ids["auth"]
    assert all(0.0 <= p.prediction_score <= 1.0 for p in predictions)
    assert all(0.0 <= p.confidence <= 1.0 for p in predictions)
    assert predictions[0].to_dict()["calibrated_probability"] is False


def test_subgoal_candidate_ranking_and_signals(system: CognitiveMMUSystem) -> None:
    ids = _corpus(system)
    task = system.manager.planner.plan(
        "Explain JWT authentication and inspect database connection pooling."
    )
    assert len(task.subgoals) >= 2
    predictions = system.manager.predictor.predict_next_pages(task, set())
    covered = {p.page_id for p in predictions}
    assert ids["auth"] in covered or ids["db"] in covered
    assert any(p.predicted_subgoal for p in predictions)
    for prediction in predictions:
        assert set(prediction.contributing_signals) <= {
            "task", "subgoal", "graph", "coaccess", "recent", "intent"
        }


def test_missing_signals_are_explicit(system: CognitiveMMUSystem) -> None:
    _corpus(system)
    task = system.manager.planner.plan("database pooling")
    prediction = system.manager.predictor.predict_next_pages(task, set())[0]
    assert "graph" in prediction.missing_signals  # no active pages -> no graph signal
    assert "coaccess" in prediction.missing_signals  # <2 observations
    assert "graph" not in prediction.contributing_signals


def test_ranking_is_deterministic(system: CognitiveMMUSystem) -> None:
    _corpus(system)
    task = system.manager.planner.plan("JWT authentication database pooling")
    first = system.manager.predictor.predict_next_pages(task, set())
    second = system.manager.predictor.predict_next_pages(task, set())
    assert [p.page_id for p in first] == [p.page_id for p in second]
    assert [round(p.prediction_score, 6) for p in first] == [
        round(p.prediction_score, 6) for p in second
    ]


def test_stale_prediction_cancellation(system: CognitiveMMUSystem) -> None:
    ids = _corpus(system)
    task = system.manager.planner.plan("JWT authentication")
    system.manager.predictor.predict_next_pages(task, set())
    cancelled = system.manager.predictor.cancel_stale(task.task_id)
    assert cancelled >= 1
    rows = system.manager.predictor.get_predictions(task_id=task.task_id)
    assert rows and all(row["outcome"] == "cancelled" for row in rows)
    assert ids["auth"]
