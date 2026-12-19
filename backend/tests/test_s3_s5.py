"""S3–S5 新特性单元测试（不依赖真实 API，纯逻辑验证）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---- S3a 断点续传 ----
def test_resume_buffer():
    from resume import RunStore
    store = RunStore()
    buf = store.create("r1", owner="u1")
    for i in range(5):
        buf.append(f"data: event{i}\n\n")
    buf.mark_done()
    later = buf.since(2)
    assert len(later) == 3
    assert later[0].seq == 3
    assert later[0].frame.startswith("id: 3\n")
    assert "r1" in store and "nope" not in store
    assert store.get("r1").owner == "u1"


# ---- S3b 智能选模与成本 ----
def test_model_selection():
    from routing_policy import select_model, analyze_complexity
    assert select_model("你好")["model"] == "glm-4-flash"
    assert select_model("深入分析这段代码为什么有内存泄漏，给出详细推理步骤和重构方案")["model"] == "deepseek-reasoner"
    assert analyze_complexity("x")["tier"] == "low"


def test_cost_estimate():
    from routing_policy import estimate_cost
    c = estimate_cost("zhipu", "glm-4-flash", 1000, 1000)
    assert c["cost_cny"] >= 0 and c["estimated"] is True


# ---- S4b 代码沙箱 ----
def test_sandbox_safe_code():
    from sandbox import run
    assert run("2 + 3").strip().endswith("5")
    assert "55" in run("t=0\nfor i in range(1,11):\n    t+=i\nprint(t)")


def test_sandbox_blocks_danger():
    from sandbox import run, SandboxError
    for bad in ["import os", "open('x')", "eval('1')", "__import__('os')", "while True:\n    pass"]:
        try:
            run(bad)
            assert False, f"未拦截：{bad}"
        except SandboxError:
            pass


# ---- S4a RAG 切分 ----
def test_rag_chunking():
    from rag import chunk_text
    text = "第一句话。第二句话。第三句话。" * 40
    chunks = chunk_text(text, size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


# ---- S5a 多模态 data url ----
def test_vision_data_url():
    from vision import _to_data_url
    assert _to_data_url("abc").startswith("data:image/jpeg;base64,")
    assert _to_data_url("data:image/png;base64,xyz") == "data:image/png;base64,xyz"


# ---- S5b 调度器到期判断 ----
def test_scheduler_due():
    from scheduler import Schedule, _due
    import time
    from datetime import datetime
    s = Schedule(id="s", owner="u", name="n", prompt="p", kind="interval", interval_s=60)
    assert _due(s, datetime.now()) is True  # 从未运行
    s.last_run = time.time()
    assert _due(s, datetime.now()) is False  # 刚运行过


# ---- S5c 插件与工作流 ----
def test_plugins_catalog():
    import plugins
    cat = plugins.catalog("testuser")
    assert any(p["id"] == "translator" for p in cat)
    assert all("enabled" in p for p in cat)


def test_workflow_validate_and_order():
    import workflows
    wf = {
        "nodes": [{"id": "a", "agent_id": "writer"}, {"id": "b", "agent_id": "coder"}],
        "edges": [{"from": "a", "to": "b"}],
    }
    ok, msg = workflows.validate(wf)
    assert ok, msg
    order = workflows.execution_order(wf)
    assert [n["id"] for n in order] == ["a", "b"]
    # 环检测
    bad = {
        "nodes": [{"id": "a", "agent_id": "writer"}, {"id": "b", "agent_id": "coder"}],
        "edges": [{"from": "a", "to": "b"}, {"from": "b", "to": "a"}],
    }
    ok2, _ = workflows.validate(bad)
    assert not ok2
