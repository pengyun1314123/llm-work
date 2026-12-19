"""后训练数据采集底座（dataset.py）单元测试：临时目录隔离，不依赖真实 API。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dataset


@pytest.fixture()
def tmp_data(tmp_path, monkeypatch):
    """把 dataset 的三个落盘位置全部指到临时目录。"""
    raw = tmp_path / "raw"
    fb = tmp_path / "feedback.jsonl"
    pair = tmp_path / "dpo_pairs.jsonl"
    monkeypatch.setattr(dataset, "_RAW_DIR", raw)
    monkeypatch.setattr(dataset, "_FEEDBACK_FILE", fb)
    monkeypatch.setattr(dataset, "_PAIR_FILE", pair)
    return {"raw": raw, "fb": fb, "pair": pair}


def _capture(run_id="run-abc", status="OK"):
    return dataset.capture_run(
        run_id=run_id, user_id="u1", thread_id="t1", agent_id="general",
        provider="deepseek", model="deepseek-chat", status=status,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        intent={"agent_id": "general"}, duration_ms=123.4,
    )


def test_capture_run_writes_jsonl(tmp_data):
    _capture()
    files = list(tmp_data["raw"].glob("raw-*.jsonl"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8").strip())
    assert rec["run_id"] == "run-abc"
    assert rec["status"] == "OK"
    assert rec["messages"][-1]["role"] == "assistant"
    assert rec["messages"][0]["content"] == "hi"


def test_capture_failure_is_silent(tmp_data, monkeypatch):
    # 落盘位置不可写时不得抛异常（best-effort，不影响聊天链路）
    class BadPath:
        def __truediv__(self, name):
            raise OSError("disk full")
    monkeypatch.setattr(dataset, "_RAW_DIR", BadPath())
    assert _capture(run_id="run-bad") is False


def test_find_run_record(tmp_data):
    _capture()
    rec = dataset.find_run_record("run-abc")
    assert rec is not None and rec["user_id"] == "u1"
    assert dataset.find_run_record("run-not-exist") is None


def test_feedback_enriched_with_messages(tmp_data):
    _capture()
    assert dataset.record_feedback(run_id="run-abc", user_id="u1", thread_id="t1", rating="down") is True
    rec = json.loads(tmp_data["fb"].read_text(encoding="utf-8").strip())
    assert rec["rating"] == "down"
    assert rec["run_found"] is True
    assert rec["messages"][-1]["content"] == "hello"  # 已内嵌完整上下文
    assert rec["model"] == "deepseek-chat"


def test_feedback_without_run_still_recorded(tmp_data):
    assert dataset.record_feedback(run_id="run-none", user_id="u1", thread_id="t1", rating="up") is True
    rec = json.loads(tmp_data["fb"].read_text(encoding="utf-8").strip())
    assert rec["run_found"] is False
    assert rec["messages"] == []


def test_feedback_invalid_rating_rejected(tmp_data):
    assert dataset.record_feedback(run_id="r", user_id="u", thread_id="t", rating="meh") is False


def test_pair_choice_flow(tmp_data):
    dataset.record_compare_run(
        run_id="cmp-1", user_id="u1", thread_id="t1", message="哪个好？", history=[],
        candidates=[{"id": "A", "provider": "deepseek", "model": "deepseek-chat", "error": ""},
                    {"id": "B", "provider": "zhipu", "model": "glm-4-flash", "error": ""}],
    )
    dataset.record_pair_choice(
        run_id="cmp-1", user_id="u1", thread_id="t1", message="哪个好？",
        chosen={"id": "A", "model": "deepseek-chat", "text": "A 的回答"},
        rejected={"id": "B", "model": "glm-4-flash", "text": "B 的回答"},
    )
    pair = json.loads(tmp_data["pair"].read_text(encoding="utf-8").strip())
    assert pair["chosen"]["model"] == "deepseek-chat"
    assert pair["rejected"]["model"] == "glm-4-flash"
    assert pair["source"] == "compare_pick"
    # raw 层有 pending_choice 与 chosen 两条（append-only）
    recs = [json.loads(l) for l in list(tmp_data["raw"].glob("raw-*.jsonl"))[0].read_text(encoding="utf-8").strip().splitlines()]
    statuses = [r["status"] for r in recs if r.get("type") == "compare"]
    assert statuses == ["pending_choice", "chosen"]


def test_stats(tmp_data):
    _capture(status="OK")
    _capture(run_id="run-err", status="ERROR")
    dataset.record_feedback(run_id="run-abc", user_id="u1", thread_id="t1", rating="up")
    dataset.record_pair_choice(
        run_id="cmp-2", user_id="u1", thread_id="t1", message="m",
        chosen={"id": "A", "model": "x", "text": "a"}, rejected={"id": "B", "model": "y", "text": "b"},
    )
    s = dataset.stats()
    assert s["runs"] == 2 and s["runs_ok"] == 1
    assert s["feedback"] == 1 and s["feedback_up"] == 1
    assert s["feedback_enriched"] == 1  # run-abc 的上下文已回查内嵌
    assert s["dpo_pairs"] == 1
