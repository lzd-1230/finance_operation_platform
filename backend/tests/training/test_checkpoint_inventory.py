import json

from scripts.checkpoint_inventory import classify_checkpoint, build_inventory


def test_classify_checkpoint_keeps_best_and_final_models():
    assert classify_checkpoint(status="completed", suffix="_best.pth", linked=True)["recommendation"] == "keep"
    assert classify_checkpoint(status="completed", suffix="_best.pt", linked=True)["recommendation"] == "keep"
    assert classify_checkpoint(status="completed", suffix="_final.pt", linked=True)["recommendation"] == "keep"


def test_classify_checkpoint_marks_terminal_checkpoints_as_delete_candidates():
    assert classify_checkpoint(status="cancelled", suffix="_checkpoint.pth", linked=True)["recommendation"] == "delete_candidate"
    assert classify_checkpoint(status="failed", suffix="_checkpoint.pth", linked=True)["recommendation"] == "delete_candidate"
    assert classify_checkpoint(status="stale", suffix="_checkpoint.pth", linked=True)["recommendation"] == "delete_candidate"
    assert classify_checkpoint(status="stopped", suffix="_checkpoint.pth", linked=True)["recommendation"] == "delete_candidate"


def test_classify_checkpoint_reviews_completed_checkpoint_and_orphans():
    assert classify_checkpoint(status="completed", suffix="_checkpoint.pth", linked=True)["recommendation"] == "review"
    assert classify_checkpoint(status=None, suffix=".pth", linked=False)["recommendation"] == "orphan_review"


def test_build_inventory_links_state_json(tmp_path):
    state = {
        "session_id": "abc123",
        "status": "cancelled",
        "stock_code": "601919",
    }
    (tmp_path / "abc123.json").write_text(json.dumps(state), encoding="utf-8")
    ckpt = tmp_path / "abc123_checkpoint.pth"
    ckpt.write_bytes(b"checkpoint")

    inventory = build_inventory(tmp_path)

    assert len(inventory) == 1
    item = inventory[0]
    assert item["session_id"] == "abc123"
    assert item["status"] == "cancelled"
    assert item["stock_code"] == "601919"
    assert item["recommendation"] == "delete_candidate"
