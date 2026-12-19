"""M2 治理层（curate.py）单元测试：临时目录 + mock judge，不依赖真实 API。"""
import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import curate
import dataset


@pytest.fixture()
def tmp_data(tmp_path, monkeypatch):
    """dataset 与 curate 的落盘位置全部指向临时目录。"""
    raw = tmp_path / "raw"
    fb = tmp_path / "feedback.jsonl"
    pair = tmp_path / "dpo_pairs.jsonl"
    optout = tmp_path / "optout.json"
    monkeypatch.setattr(dataset, "_RAW_DIR", raw)
    monkeypatch.setattr(dataset, "_FEEDBACK_FILE", fb)
    monkeypatch.setattr(dataset, "_PAIR_FILE", pair)
    monkeypatch.setattr(curate, "_OPTOUT_FILE", optout)
    monkeypatch.setattr(curate, "SFT_FILE", tmp_path / "curated" / "sft.jsonl")
    monkeypatch.setattr(curate, "DPO_FILE", tmp_path / "curated" / "dpo_pairs.jsonl")
    return {"tmp": tmp_path, "fb": fb, "pair": pair, "optout": optout}


# ================= ② 脱敏 =================

def test_scrub_pii_and_secrets():
    cases = [
        ("联系我 13812345678 谢谢", "[已脱敏:手机号]"),
        ("邮箱是 foo.bar@example.com 收", "[已脱敏:邮箱]"),
        ("身份证 110101199003077758 请查", "[已脱敏:身份证号]"),
        ("key 是 sk-abcdefghij1234567890 保密", "[已脱敏:API密钥]"),
        ("卡号 6222021234567890123 到账", "[已脱敏:卡号]"),
        ("api_key = abcdefgh12345678 别泄露", "[已脱敏:凭证]"),
    ]
    for text, marker in cases:
        out, hits = curate.scrub_text(text)
        assert marker in out, f"{text} -> {out}"
        assert hits >= 1
        assert not any(ch.isdigit() for ch in out if marker == "[已脱敏:手机号]")


def test_scrub_clean_text_untouched():
    out, hits = curate.scrub_text("这是一段普通文本，没有任何敏感信息。")
    assert out == "这是一段普通文本，没有任何敏感信息。"
    assert hits == 0


# ================= judge 分层（mock _judge_once）====================

def _mock_judge(seq):
    """按顺序返回 (winner1, winner2)；异常类抛 GatewayError 模拟失败。"""
    from gateway import GatewayError
    it = iter(seq)

    async def fake(provider, model, message, a, b):
        v = next(it)
        if isinstance(v, Exception):
            raise v
        return {"winner": v, "reason": "mock"}
    return fake


def test_judge_gold_when_human_choice_wins_both_passes(tmp_data, monkeypatch):
    monkeypatch.setattr(curate, "_judge_once", _mock_judge(["A", "B"]))
    res = asyncio.run(curate.judge_pair("deepseek", None, "q", "好答案", "差答案"))
    assert res["tier"] == "gold"


def test_judge_near_tie_discarded(tmp_data, monkeypatch):
    monkeypatch.setattr(curate, "_judge_once", _mock_judge(["tie", "tie"]))
    res = asyncio.run(curate.judge_pair("deepseek", None, "q", "甲", "乙"))
    assert res["tier"] == "near_tie"


def test_judge_conflict_discarded(tmp_data, monkeypatch):
    # 两过结论不一致（第一过选人工 chosen，第二过交换后仍选同一文本 = 人工 rejected 胜）
    monkeypatch.setattr(curate, "_judge_once", _mock_judge(["A", "A"]))
    res = asyncio.run(curate.judge_pair("deepseek", None, "q", "甲", "乙"))
    assert res["tier"] == "conflict"


def test_judge_error_discarded_not_guessed(tmp_data, monkeypatch):
    from gateway import GatewayError
    monkeypatch.setattr(curate, "_judge_once", _mock_judge(["A", GatewayError("boom")]))
    res = asyncio.run(curate.judge_pair("deepseek", None, "q", "甲", "乙"))
    assert res["tier"] == "judge_error"


# ================= 治理主管线 =================

def _seed_feedback(tmp_data, count=1, rating="up", user="alice"):
    recs = []
    for i in range(count):
        rid = f"run-{i}"
        dataset.capture_run(
            run_id=rid, user_id=user, thread_id="t", agent_id="general",
            provider="deepseek", model="deepseek-chat", status="OK",
            messages=[{"role": "user", "content": f"什么是闭包？{i}"},
                      {"role": "assistant", "content": f"闭包是函数与其词法环境的组合 {i}"}],
        )
        assert dataset.record_feedback(run_id=rid, user_id=user, thread_id="t", rating=rating)
        recs.append(rid)
    return recs


def test_curate_sft_from_up_feedback(tmp_data):
    _seed_feedback(tmp_data, count=2)
    s = asyncio.run(curate.run_curate(judge=False))
    assert s["sft_candidates"] == 2
    rows = [json.loads(l) for l in curate.SFT_FILE.read_text(encoding="utf-8").strip().splitlines()]
    assert rows[0]["source"] == "feedback_up"
    assert rows[0]["messages"][0]["role"] == "user"


def test_curate_dedup_same_prompt(tmp_data):
    _seed_feedback(tmp_data, count=2)
    # 两轮反馈首条 user 消息不同（带 i），改成相同触发去重
    rows = [json.loads(l) for l in dataset._FEEDBACK_FILE.read_text(encoding="utf-8").strip().splitlines()]
    rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"]
    dataset._FEEDBACK_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = asyncio.run(curate.run_curate(judge=False))
    assert s["sft_candidates"] == 1


def test_curate_scrubs_content(tmp_data):
    rid = _seed_feedback(tmp_data)[0]
    rows = [json.loads(l) for l in dataset._FEEDBACK_FILE.read_text(encoding="utf-8").strip().splitlines()]
    rows[0]["messages"][1]["content"] = "有问题打 13812345678 找我"
    dataset._FEEDBACK_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = asyncio.run(curate.run_curate(judge=False))
    assert s["scrub_hits"] >= 1
    out = [json.loads(l) for l in curate.SFT_FILE.read_text(encoding="utf-8").strip().splitlines()]
    assert "[已脱敏:手机号]" in out[0]["messages"][1]["content"]


def test_curate_respects_optout(tmp_data):
    _seed_feedback(tmp_data, user="bob")
    curate.set_optout("bob", True)
    s = asyncio.run(curate.run_curate(judge=False))
    assert s["sft_candidates"] == 0
    assert "bob" in s["opted_out_users"]


def test_curate_dpo_with_judge_tiers(tmp_data, monkeypatch):
    dataset.record_pair_choice(
        run_id="cmp-1", user_id="alice", thread_id="t", message="哪个好？",
        chosen={"id": "A", "provider": "deepseek", "model": "deepseek-chat", "text": "更佳回答"},
        rejected={"id": "B", "provider": "zhipu", "model": "glm-4-flash", "text": "较差回答"},
    )
    monkeypatch.setattr(curate, "_judge_once", _mock_judge(["A", "B"]))
    s = asyncio.run(curate.run_curate(judge=True))
    assert s["judge"]["gold"] == 1
    rows = [json.loads(l) for l in curate.DPO_FILE.read_text(encoding="utf-8").strip().splitlines()]
    assert rows[0]["judge"]["tier"] == "gold"
    assert rows[0]["judge"]["verdicts"][1]["pass"] == "chosen=B(swapped)"


# ================= ⑤ 导出格式 =================

def _write_curated_pairs(tmp_data, tiers):
    curate.DPO_FILE.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, tier in enumerate(tiers):
        recs.append({
            "run_id": f"cmp-{i}", "user_id": "alice", "message": f"问题{i}",
            "chosen": {"id": "A", "provider": "deepseek", "model": "deepseek-chat", "text": f"好回答{i}"},
            "rejected": {"id": "B", "provider": "zhipu", "model": "glm-4-flash", "text": f"差回答{i}"},
            "source": "compare_pick",
            "judge": {"tier": tier, "provider": "deepseek"},
        })
    curate.DPO_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")


def test_export_zhipu_dpo_gold_only(tmp_data):
    _write_curated_pairs(tmp_data, ["gold", "near_tie", "conflict", "gold"])
    rows = curate._EXPORTERS["zhipu-dpo"](curate._read_jsonl(curate.DPO_FILE), "gold")
    assert len(rows) == 2  # near_tie / conflict 永不导出
    assert rows[0]["messages"][0]["content"] == "问题0"
    assert rows[0]["chosen"][0]["content"] == "好回答0"
    assert rows[0]["rejected"][0]["content"] == "差回答0"


def test_export_trl_dpo_includes_unjudged_on_tier_all(tmp_data):
    _write_curated_pairs(tmp_data, ["gold", "unjudged"])
    assert len(curate._EXPORTERS["trl-dpo"](curate._read_jsonl(curate.DPO_FILE), "gold")) == 1
    rows = curate._EXPORTERS["trl-dpo"](curate._read_jsonl(curate.DPO_FILE), "all")
    assert len(rows) == 2
    assert rows[1] == {"prompt": "问题1", "chosen": "好回答1", "rejected": "差回答1"}


def test_export_zhipu_sft_and_sharegpt(tmp_data):
    curate.SFT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
           "user_id": "alice", "source": "feedback_up"}
    curate.SFT_FILE.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    sft = curate._EXPORTERS["zhipu-sft"](curate._read_jsonl(curate.SFT_FILE), "gold")
    assert sft == [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}]
    sg = curate._EXPORTERS["sharegpt"](curate._read_jsonl(curate.SFT_FILE), "gold")
    assert sg[0]["conversations"] == [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]


def test_export_sft_skips_tool_samples(tmp_data):
    curate.SFT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"messages": [{"role": "user", "content": "q"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "r"}],
           "user_id": "alice", "source": "feedback_up"}
    curate.SFT_FILE.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    assert curate._EXPORTERS["zhipu-sft"](curate._read_jsonl(curate.SFT_FILE), "gold") == []
