import json
from pathlib import Path

import backtest.llm_data_saver as llm_data_saver_module
from backtest.llm_data_saver import LLMDataSaver, list_all_sessions


def _write_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_get_summary_backfills_agent_type_from_metadata(tmp_path):
    session_id = "session_ppo_from_metadata"
    session_dir = tmp_path / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        session_dir / "backtest_result.json",
        {
            "session_id": session_id,
            "status": "completed",
            "stock_code": "600019",
            "metrics": {"total_return": 1.2},
            "config": {
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        },
    )
    _write_json(
        session_dir / "metadata.json",
        {
            "created_at": "2026-01-01T00:00:00",
            "config": {
                "agent_type": "ppo",
                "stock_code": "600019",
            },
        },
    )

    saver = LLMDataSaver(session_id, base_dir=str(tmp_path), create_dir=False)
    summary = saver.get_summary()

    assert summary is not None
    assert summary["agent_type"] == "ppo"


def test_list_all_sessions_filters_with_backfilled_agent_type(tmp_path, monkeypatch):
    ppo_session = "session_backfilled_ppo"
    ppo_dir = tmp_path / ppo_session
    ppo_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        ppo_dir / "backtest_result.json",
        {
            "session_id": ppo_session,
            "status": "completed",
            "stock_code": "600019",
            "config": {},
            "metrics": {"total_return": 2.1},
        },
    )
    _write_json(
        ppo_dir / "metadata.json",
        {
            "created_at": "2026-01-02T00:00:00",
            "config": {"agent_type": "ppo", "stock_code": "600019"},
        },
    )

    llm_session = "session_llm"
    llm_saver = LLMDataSaver(llm_session, base_dir=str(tmp_path), create_dir=True)
    llm_saver.save_backtest_result(
        {
            "session_id": llm_session,
            "status": "completed",
            "agent_type": "llm",
            "stock_code": "000001",
            "metrics": {"total_return": 0.8},
        }
    )

    monkeypatch.setattr(llm_data_saver_module, "_DEFAULT_BASE_DIR", str(tmp_path))
    llm_data_saver_module._invalidate_session_list_cache()
    try:
        ppo_sessions = list_all_sessions(agent_type="ppo", limit=20)
        llm_sessions = list_all_sessions(agent_type="llm", limit=20)
    finally:
        llm_data_saver_module._invalidate_session_list_cache()

    assert [s["session_id"] for s in ppo_sessions] == [ppo_session]
    assert [s["session_id"] for s in llm_sessions] == [llm_session]
