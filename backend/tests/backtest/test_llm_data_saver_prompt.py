from backtest.llm_data_saver import LLMDataSaver
import json


def test_save_step_prompt_preserves_full_prompt(tmp_path):
    saver = LLMDataSaver("prompt_full", base_dir=tmp_path)
    prompt = "真实prompt-" + ("x" * 1000)

    path = saver.save_step_prompt(3, prompt)

    with open(path, "r", encoding="utf-8") as f:
        saved = f.read()
    assert saved == prompt


def test_save_action_records_parse_metadata(tmp_path):
    saver = LLMDataSaver("parse_meta", base_dir=tmp_path)

    saver.save_action(
        1,
        0.4,
        "buy",
        12.34,
        "reason",
        parse_status="json_full",
        parse_note="strategy_2",
    )

    action_file = tmp_path / "parse_meta" / "actions.jsonl"
    record = json.loads(action_file.read_text(encoding="utf-8").strip())
    assert record["parse_status"] == "json_full"
    assert record["parse_note"] == "strategy_2"
