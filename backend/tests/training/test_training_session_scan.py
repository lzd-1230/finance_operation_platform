import asyncio
import json
from datetime import datetime

from training.trainer import TrainingManager


def test_training_manager_ignores_best_checkpoint_metadata(monkeypatch, tmp_path):
    state_dir = tmp_path / "training_state"
    state_dir.mkdir()

    session_id = "demo_session"
    (state_dir / f"{session_id}.json").write_text(
        json.dumps({
            "session_id": session_id,
            "status": "running",
            "pid": None,
            "current_episode": 12,
            "current_step": 34,
            "total_reward": 56.0,
            "start_time": datetime.now().isoformat(),
            "config": {"stock_code": "601919"},
        }),
        encoding="utf-8",
    )
    (state_dir / f"{session_id}_best.json").write_text(
        json.dumps({
            "session_id": session_id,
            "episode": 10,
            "reward_mean_50": 123.4,
            "checkpoint_path": f"training_state/{session_id}_best.pth",
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr("training.trainer.STATE_DIR", state_dir)

    manager = TrainingManager(base_path=str(tmp_path))

    assert session_id in manager.sessions
    assert f"{session_id}_best" not in manager.sessions
    assert [item["id"] for item in manager.list_sessions(refresh=True, limit=None)] == [session_id]


def test_recent_session_summaries_ignore_best_checkpoint_metadata(monkeypatch, tmp_path):
    from api.routes import training as training_routes
    from training import trainer as training_trainer

    state_dir = tmp_path / "training_state"
    state_dir.mkdir()

    session_id = "demo_session"
    (state_dir / f"{session_id}.json").write_text(
        json.dumps({
            "session_id": session_id,
            "status": "running",
            "pid": None,
            "current_episode": 12,
            "current_step": 34,
            "total_reward": 56.0,
            "start_time": datetime.now().isoformat(),
            "config": {"stock_code": "601919"},
        }),
        encoding="utf-8",
    )
    (state_dir / f"{session_id}_best.json").write_text(
        json.dumps({
            "session_id": session_id,
            "episode": 10,
            "reward_mean_50": 123.4,
            "checkpoint_path": f"training_state/{session_id}_best.pth",
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(training_routes, "TRAINING_STATE_DIR", state_dir)
    monkeypatch.setattr(training_trainer, "STATE_DIR", state_dir)

    summaries = training_routes._list_recent_session_summaries(limit=50)

    assert [item["id"] for item in summaries] == [session_id]


def test_episode_detail_route_uses_training_state_dir(monkeypatch, tmp_path):
    from api.routes import training as training_routes

    state_dir = tmp_path / "backend" / "training_state"
    detail_dir = state_dir / "details" / "demo_session"
    detail_dir.mkdir(parents=True)
    (detail_dir / "ep_15.json").write_text(
        json.dumps({
            "episode": 15,
            "return_pred_target_mode": "direction_value",
            "return_pred_horizons": [20],
            "steps": [{"date": "2026-01-01", "return_pred": [0.3]}],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(training_routes, "TRAINING_STATE_DIR", state_dir)
    monkeypatch.chdir(tmp_path)

    data = asyncio.run(training_routes.get_episode_detail("demo_session", 15))

    assert data["episode"] == 15
    assert data["return_pred_target_mode"] == "direction_value"
