"""M3 训练闭环（training.py）单元测试：临时目录 + mock 百炼请求，不依赖真实 API。"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import curate
import training


@pytest.fixture()
def tmp_train(tmp_path, monkeypatch):
    """training 与 curate 的落盘位置全部指向临时目录。"""
    versions = tmp_path / "training" / "versions"
    jobs = tmp_path / "training" / "jobs.jsonl"
    monkeypatch.setattr(training, "_VERSIONS_DIR", versions)
    monkeypatch.setattr(training, "_JOBS_FILE", jobs)
    monkeypatch.setattr(training, "_TRAIN_DIR", tmp_path / "training")
    monkeypatch.setattr(curate, "SFT_FILE", tmp_path / "curated" / "sft.jsonl")
    monkeypatch.setattr(curate, "DPO_FILE", tmp_path / "curated" / "dpo_pairs.jsonl")
    return {"tmp": tmp_path, "versions": versions, "jobs": jobs}


def _seed_curated(tmp_path, sft_rows=2, dpo_rows=1):
    cdir = tmp_path / "curated"
    cdir.mkdir(parents=True, exist_ok=True)
    # SFT 候选：dataset.record_feedback 的内嵌格式（messages + rating）
    sft = [{"rating": "up", "run_found": True, "user_id": "u1", "model": "m",
            "messages": [{"role": "user", "content": f"问题{i}"}, {"role": "assistant", "content": f"答案{i}"}]}
           for i in range(sft_rows)]
    (cdir / "sft.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft), encoding="utf-8")
    # DPO 对：compare_pick 来源
    pairs = [{"source": "compare_pick", "user_id": "u1",
              "prompt": [{"role": "user", "content": f"偏好问题{i}"}],
              "chosen": {"messages": [{"role": "user", "content": f"偏好问题{i}"}, {"role": "assistant", "content": "好"}], "model": "m1"},
              "rejected": {"messages": [{"role": "user", "content": f"偏好问题{i}"}, {"role": "assistant", "content": "差"}], "model": "m2"}}
             for i in range(dpo_rows)]
    (cdir / "dpo_pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")


# ================= ① 请求体构建 =================

def test_build_job_body_defaults():
    body = training.build_job_body("qwen3-4b-instruct-2507", "efficient_sft", ["file-1"])
    assert body["model"] == "qwen3-4b-instruct-2507"
    assert body["training_type"] == "efficient_sft"
    assert body["training_datasets"] == [{"data_source_type": "file_id", "file_id": "file-1"}]
    hp = body["hyper_parameters"]
    # 影响计费的三个必填超参有安全默认值
    assert hp["n_epochs"] == 3 and hp["batch_size"] == 8 and hp["max_length"] == 8192
    assert "lora_rank" not in hp  # 未显式给出不透传


def test_build_job_body_hyper_passthrough_and_validation():
    body = training.build_job_body(
        "qwen3-14b", "dpo_lora", ["f1"],
        hyper={"n_epochs": 1, "lora_rank": 64, "lora_alpha": 16, "lora_dropout": 0.1, "learning_rate": "1.6e-5"},
        job_name="job-x", suffix="v1")
    hp = body["hyper_parameters"]
    assert hp["n_epochs"] == 1 and hp["lora_rank"] == 64 and hp["lora_alpha"] == 16
    assert body["job_name"] == "job-x" and body["finetuned_output_suffix"] == "v1"
    assert "validation_datasets" not in body


def test_build_job_body_invalid_type_and_suffix():
    with pytest.raises(Exception):
        training.build_job_body("m", "ppo", ["f1"])
    with pytest.raises(Exception):
        training.build_job_body("m", "sft", ["f1"], suffix="too_long_suffix")
    with pytest.raises(Exception):
        training.build_job_body("m", "sft", [])  # 无 file_id


# ================= ② 版本快照 =================

def test_create_version_snapshot(tmp_train):
    _seed_curated(tmp_train["tmp"])
    r = training.create_version("v1", "gold")
    vdir = tmp_train["versions"] / "v1"
    assert vdir.exists()
    sft_lines = [json.loads(l) for l in (vdir / "sft.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(sft_lines) == 2 and sft_lines[0]["messages"][0]["role"] == "user"
    meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["name"] == "v1" and meta["sft_rows"] == 2


def test_create_version_duplicate_and_invalid_name(tmp_train):
    _seed_curated(tmp_train["tmp"])
    training.create_version("v1")
    with pytest.raises(Exception):
        training.create_version("v1")  # 快照锁定
    with pytest.raises(Exception):
        training.create_version("../bad")


def test_list_versions(tmp_train):
    _seed_curated(tmp_train["tmp"])
    training.create_version("a")
    training.create_version("b")
    names = {v["name"] for v in training.list_versions()}
    assert names == {"a", "b"}


# ================= ③ 上传与任务（mock 百炼请求） =================

def test_upload_file(tmp_train, monkeypatch):
    _seed_curated(tmp_train["tmp"])
    training.create_version("v1")
    captured = {}

    def fake_request(method, path, **kw):
        captured.update(method=method, path=path, data=kw.get("data"), files=kw.get("files"))
        return {"data": {"uploaded_files": [{"file_id": "fid-123", "name": "sft.jsonl"}], "failed_uploads": []}}

    monkeypatch.setattr(training, "_request", fake_request)
    r = training.upload_file("v1", "sft")
    assert r["file_id"] == "fid-123" and r["rows"] == 2
    assert captured["method"] == "POST" and captured["path"] == "/api/v1/files"
    assert captured["data"]["purpose"] == "fine-tune"


def test_upload_file_missing_version(tmp_train):
    with pytest.raises(Exception):
        training.upload_file("nope", "sft")


def test_create_and_get_job(tmp_train, monkeypatch):
    _seed_curated(tmp_train["tmp"])
    training.create_version("v1")
    calls = []

    def fake_request(method, path, **kw):
        calls.append((method, path, kw.get("json_body")))
        if method == "POST" and path == "/api/v1/fine-tunes":
            return {"output": {"job_id": "ft-20261219-aaaa", "status": "PENDING"}}
        if method == "GET" and path.startswith("/api/v1/fine-tunes/ft-"):
            return {"output": {"job_id": "ft-20261219-aaaa", "status": "SUCCEEDED",
                               "finetuned_output": "qwen3-4b-ft-20261219-v1", "usage": 12345}}

    monkeypatch.setattr(training, "_request", fake_request)
    r = training.create_job("qwen3-4b-instruct-2507", "efficient_sft", ["fid-1"], job_name="t1")
    assert r["job_id"] == "ft-20261219-aaaa"
    st = training.get_job("ft-20261219-aaaa")
    assert st["status"] == "SUCCEEDED" and st["finetuned_output"] == "qwen3-4b-ft-20261219-v1"
    # 台账记录了提交与状态
    ledger = training._read_ledger()
    actions = {x["action"] for x in ledger}
    assert {"job_submitted", "job_status"} <= actions


# ================= ④ 部署解析 =================

def test_parse_deploy_variants():
    assert training.parse_deploy({"deployed_model": "dm-1"}) == "dm-1"
    assert training.parse_deploy({"output": {"deployed_model": "dm-2"}}) == "dm-2"
    assert training.parse_deploy({"data": {"deployed_model_name": "dm-3"}}) == "dm-3"
    assert training.parse_deploy({"unexpected": 1}) is None


def test_deploy_and_status(tmp_train, monkeypatch):
    bodies = {}

    def fake_request(method, path, **kw):
        bodies[(method, path)] = kw
        if method == "POST" and path == "/api/v1/deployments":
            assert kw["json_body"] == {"model_name": "qwen3-4b-ft-x", "plan": "lora", "capacity": 1}
            return {"output": {"deployed_model": "dm-abc"}}
        if method == "GET" and path == "/api/v1/deployments/dm-abc":
            return {"output": {"status": "RUNNING"}}

    monkeypatch.setattr(training, "_request", fake_request)
    r = training.deploy("qwen3-4b-ft-x")
    assert r["deployed_model"] == "dm-abc"
    with pytest.raises(Exception):
        training.deploy("m", plan="bad")


def test_api_key_guard(monkeypatch):
    monkeypatch.delenv("BAILIAN_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(Exception):
        training._key()
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    assert training._key() == "sk-test"
