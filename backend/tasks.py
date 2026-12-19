"""可恢复任务注册表（业内标准：job registry + 状态机 + 启动恢复）。

任务状态机：
  running → done            正常完成
  running → failed          执行异常（含同步任务断连判定，由调用方标记）
  running → interrupted     服务重启时任务还在 running（进程死了，跨重启遗留）
  interrupted → running     用户点"继续"或启动恢复（AUTO_RESUME_TASKS / 用户设置）

写入时机（谁负责记录）：
- chat 交互流：app.py 在新建 run 时 start_task，结束时 finish；
  客户端断开不取消执行（可续传），进程重启才会遗留 interrupted。
- workflow 执行：异步后台任务，完成/失败都发 MQ 事件给前端（/api/events）。

启动恢复（lifespan 调用 recover_tasks）：
- 全局配置 AUTO_RESUME_TASKS=1 → 自动继续全部遗留任务；
- 否则按用户设置 resumeUnfinished（页面选项，存 Redis）逐用户决定；
- 都不满足 → 标记 interrupted 等用户手动点"继续"。
"""
from __future__ import annotations

import logging
import time

from store import store

log = logging.getLogger("tasks")

# 执行器注册表：type -> async fn(rec) -> None（由 app 层注册，避免循环导入）
_EXECUTORS: dict[str, object] = {}


def register_executor(task_type: str, fn) -> None:
    _EXECUTORS[task_type] = fn


def start_task(run_id: str, uid: str, ttype: str, thread_id: str, payload: dict, label: str = "") -> dict:
    rec = {
        "runId": run_id,
        "userId": uid,
        "type": ttype,              # chat | workflow
        "threadId": thread_id,
        "label": label,
        "payload": payload,         # 原始请求（恢复重跑用）
        "status": "running",
        "createdAt": time.time(),
        "updatedAt": time.time(),
        "finishedAt": None,
        "error": "",
    }
    store.save_task(rec)
    log.info("任务登记 type=%s runId=%s user=%s", ttype, run_id, uid)
    return rec


def finish_task(run_id: str, status: str, error: str = "") -> None:
    store.update_task(run_id, status=status, error=error, finishedAt=time.time())
    log.info("任务终态 runId=%s status=%s%s", run_id, status, f" err={error[:120]}" if error else "")


def get_task(run_id: str) -> dict | None:
    return store.get_task(run_id)


def list_tasks(uid: str, status: str | None = None) -> list[dict]:
    out = [t for t in store.all_tasks() if t.get("userId") == uid]
    if status:
        out = [t for t in out if t.get("status") == status]
    # 未完结在前，再按创建时间倒序
    unfinished = {"running", "interrupted"}
    out.sort(key=lambda t: (t.get("status") in unfinished, -(t.get("createdAt") or 0)))
    return out


def notify(uid: str, payload: dict) -> None:
    """MQ 通知：Redis Pub/Sub 优先，降级进程内 PushBus（/api/events 消费）。"""
    store.notify(uid, payload)


def resume_task(run_id: str, uid: str) -> dict:
    """用户手动继续一个中断/失败的任务：重新调度执行（后台异步）。"""
    rec = store.get_task(run_id)
    if not rec:
        return {"ok": False, "error": "task not found"}
    if rec.get("userId") != uid:
        return {"ok": False, "error": "task belongs to another user"}
    if rec.get("status") == "running":
        return {"ok": False, "error": "task is still running"}
    fn = _EXECUTORS.get(rec.get("type", ""))
    if not fn:
        return {"ok": False, "error": f"no executor for type={rec.get('type')}"}
    store.update_task(run_id, status="running", error="", finishedAt=None)
    import asyncio
    from app import _spawn_bg  # 统一走强引用调度，防任务被 GC 中断

    _spawn_bg(fn(rec))
    log.info("任务手动恢复 runId=%s user=%s type=%s", run_id, uid, rec.get("type"))
    return {"ok": True, "runId": run_id, "status": "running"}


def cancel_task(run_id: str, uid: str) -> dict:
    rec = store.get_task(run_id)
    if not rec:
        return {"ok": False, "error": "task not found"}
    if rec.get("userId") != uid:
        return {"ok": False, "error": "task belongs to another user"}
    if rec.get("status") == "running":
        return {"ok": False, "error": "cannot cancel a running task（等待其完成或失败）"}
    store.update_task(run_id, status="cancelled")
    return {"ok": True, "runId": run_id, "status": "cancelled"}


def recover_tasks(auto_resume_env: bool) -> dict:
    """启动恢复：处理跨重启遗留的 running 任务。

    返回 {resumed, interrupted, auto}。resumed 的任务已重新调度（后台执行）。
    必须在事件循环内调用（resume 需要 create_task）。
    """
    stale = [t for t in store.all_tasks() if t.get("status") == "running"]
    resumed = interrupted = 0
    for rec in stale:
        uid = rec.get("userId", "")
        # 决策链：全局配置 > 用户设置（页面选项） > 标记中断等手动处理
        want_resume = auto_resume_env or bool(store.get_setting(uid, "resumeUnfinished", False))
        if want_resume and rec.get("type") in _EXECUTORS:
            fn = _EXECUTORS[rec["type"]]
            store.update_task(rec["runId"], status="running", error="", finishedAt=None)
            import asyncio
            from app import _spawn_bg

            _spawn_bg(fn(rec))
            notify(uid, {
                "type": "task_resumed", "runId": rec["runId"], "kind": rec.get("type"),
                "message": f"检测到上次未完成任务，已自动继续：{rec.get('label') or rec['runId']}",
            })
            resumed += 1
            log.info("启动恢复：自动继续任务 runId=%s user=%s type=%s", rec["runId"], uid, rec.get("type"))
        else:
            store.update_task(rec["runId"], status="interrupted",
                              error="服务重启导致执行中断")
            interrupted += 1
            log.info("启动恢复：任务标记中断（等待用户处理）runId=%s user=%s", rec["runId"], uid)
    auto_note = "全局 AUTO_RESUME_TASKS=1" if auto_resume_env else "按用户设置"
    log.info("启动恢复完成：%s 恢复 %d 个、中断标记 %d 个", auto_note, resumed, interrupted)
    return {"resumed": resumed, "interrupted": interrupted, "auto": auto_resume_env}
