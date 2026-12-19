"""M3 训练闭环：阿里云百炼（DashScope）托管微调对接层（离线侧，仅 admin）。

背景：原智谱 Finetune API 已于 2026-11-16 下线，训练通道切换为阿里云百炼。
托管式微调：权重与训练/推理计算均在百炼平台侧，本地只负责数据治理、任务提交与状态追踪。

完整流程（对应 docs/百炼微调操作指南.md）：
  打版本快照 → 上传文件 → 创建调优任务(SFT/DPO, LoRA/全参) → 轮询状态
  → 发布 checkpoint → 部署(LoRA 按 Token 计费) → 以 deployed_model 调用

百炼 API（北京地域，Bearer 鉴权）：
  POST /api/v1/files                      上传调优文件（multipart, purpose=fine-tune）
  POST /api/v1/fine-tunes                 创建调优任务
  GET  /api/v1/fine-tunes/{job_id}        查询任务状态
  GET  /api/v1/fine-tunes/{job_id}/checkpoints          列举快照
  GET  /api/v1/fine-tunes/{job_id}/export/{checkpoint}  导出（发布）快照（异步）
  POST /api/v1/deployments                创建部署（plan=loar|mu）
  GET  /api/v1/deployments/{deployed_model}             查询部署状态（RUNNING 可调用）

环境变量：
  BAILIAN_API_KEY        百炼 API Key（主名，兼容别名 DASHSCOPE_API_KEY）
  BAILIAN_BASE_URL       可选，默认 https://dashscope.aliyuncs.com
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, HTTPException

from auth import user_from_header, verify_token, User
from fastapi import Header
from fastapi.responses import FileResponse

import curate

log = logging.getLogger("training")

router = APIRouter(prefix="/api/training", tags=["training"])

_DATA_DIR = Path(__file__).parent / ".data"
_TRAIN_DIR = _DATA_DIR / "training"
_VERSIONS_DIR = _TRAIN_DIR / "versions"
_JOBS_FILE = _TRAIN_DIR / "jobs.jsonl"

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com"

# 支持的调优类型（百炼 training_type 可选值）
TRAINING_TYPES = {"sft", "efficient_sft", "dpo_full", "dpo_lora", "cpt"}


def _key() -> str:
    key = os.environ.get("BAILIAN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or ""
    if not key.strip():
        raise HTTPException(
            400,
            "未配置百炼 API Key：请在 ~/.bash_profile 设置 export BAILIAN_API_KEY=\"sk-xxx\" 后重启服务"
            "（获取地址：https://bailian.console.aliyun.com/model/settings/api-key）",
        )
    return key.strip()


def _base() -> str:
    return (os.environ.get("BAILIAN_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def _request(method: str, path: str, *, json_body: dict | None = None,
             data: dict | None = None, files: list | dict | None = None,
             params: dict | None = None, timeout: float = 60.0) -> dict:
    """统一请求封装：Bearer 鉴权 + 错误归一化（百炼 code/message 透传）。"""
    url = f"{_base()}{path}"
    try:
        resp = httpx.request(
            method, url,
            headers={"Authorization": f"Bearer {_key()}"},
            json=json_body, data=data, files=files, params=params, timeout=timeout,
        )
    except httpx.HTTPError as e:
        raise HTTPException(502, f"百炼 API 网络错误：{e}")
    try:
        body = resp.json()
    except ValueError:
        raise HTTPException(502, f"百炼 API 返回非 JSON（HTTP {resp.status_code}）：{resp.text[:300]}")
    if resp.status_code >= 400:
        msg = body.get("message") or body.get("output") or resp.text[:300]
        raise HTTPException(resp.status_code, f"百炼 API 错误（{body.get('code', resp.status_code)}）：{msg}")
    return body


# ================= 任务台账（本地可追溯，append-only） =================

def _ledger(action: str, payload: dict) -> None:
    _TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, **payload}
    with _JOBS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_ledger() -> list[dict]:
    if not _JOBS_FILE.exists():
        return []
    out = []
    for line in _JOBS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


# ================= 数据集版本快照 =================

def create_version(name: str, tier: str = "gold") -> dict:
    """从治理层 curated 数据打训练版本快照（锁定，训练时以版本为单位上传）。

    产物：.data/training/versions/{name}/
      sft.jsonl   —— zhipu-sft 导出格式（OpenAI 兼容 messages，百炼 SFT 直接可用）
      dpo.jsonl   —— zhipu-dpo 导出格式（messages + chosen/rejected，百炼 DPO 直接可用）
      meta.json   —— 版本元信息（行数/来源/时间，可追溯）
    """
    import re
    if not re.fullmatch(r"[\w\u4e00-\u9fff\-]{1,40}", name):
        raise HTTPException(400, "版本名仅允许中英文/数字/下划线/连字符，长度 1-40")
    vdir = _VERSIONS_DIR / name
    if vdir.exists():
        raise HTTPException(409, f"版本 {name} 已存在（快照锁定，请换名）")

    tier = tier if tier in ("gold", "all") else "gold"
    sft_records = curate._read_jsonl(curate.SFT_FILE)
    dpo_records = curate._read_jsonl(curate.DPO_FILE)
    if not sft_records and not dpo_records:
        raise HTTPException(400, "尚无治理数据，请先执行 POST /api/dataset/curate")

    sft_rows = curate._EXPORTERS["zhipu-sft"](sft_records, tier)
    dpo_rows = curate._EXPORTERS["zhipu-dpo"](dpo_records, tier)

    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "sft.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8")
    (vdir / "dpo.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_rows), encoding="utf-8")
    meta = {
        "name": name, "tier": tier, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sft_rows": len(sft_rows), "dpo_rows": len(dpo_rows),
        "source": {"sft_candidates": len(sft_records), "dpo_pairs": len(dpo_records)},
    }
    (vdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    _ledger("version_created", {"name": name, **meta})
    log.info("训练版本快照完成 name=%s tier=%s sft=%d dpo=%d", name, tier, len(sft_rows), len(dpo_rows))
    return {"ok": True, "dir": str(vdir), **meta}


def list_versions() -> list[dict]:
    if not _VERSIONS_DIR.exists():
        return []
    out = []
    for m in sorted(_VERSIONS_DIR.glob("*/meta.json")):
        try:
            out.append(json.loads(m.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return out


def _version_file(version: str, kind: str) -> Path:
    if kind not in ("sft", "dpo"):
        raise HTTPException(400, "kind 仅支持 sft / dpo")
    path = _VERSIONS_DIR / version / f"{kind}.jsonl"
    if not path.exists():
        raise HTTPException(404, f"版本 {version} 不存在或无 {kind}.jsonl（先 POST /api/training/version）")
    return path


# ================= 文件上传 =================

def upload_file(version: str, kind: str) -> dict:
    """上传版本快照文件到百炼（purpose=fine-tune），返回 file_id。"""
    path = _version_file(version, kind)
    rows = sum(1 for _ in path.open(encoding="utf-8"))
    body = _request(
        "POST", "/api/v1/files",
        data={"purpose": "fine-tune", "descriptions": f"llm-work {version}/{kind} ({rows} rows)"},
        files={"files": (path.name, path.read_bytes(), "application/jsonl")},
        timeout=120.0,
    )
    uploaded = (body.get("data") or {}).get("uploaded_files") or []
    if not uploaded:
        failed = (body.get("data") or {}).get("failed_uploads") or []
        raise HTTPException(502, f"百炼文件上传未返回 file_id：failed_uploads={failed}")
    file_id = uploaded[0]["file_id"]
    result = {"ok": True, "file_id": file_id, "name": uploaded[0].get("name", path.name),
              "version": version, "kind": kind, "rows": rows}
    _ledger("file_uploaded", result)
    return result


# ================= 调优任务 =================

def build_job_body(model: str, training_type: str, file_ids: list[str],
                   hyper: dict | None = None, job_name: str | None = None,
                   suffix: str | None = None, validation_file_id: str | None = None) -> dict:
    """组装 POST /api/v1/fine-tunes 请求体（纯函数，便于测试）。

    超参：n_epochs/batch_size/max_length 影响计费、百炼必填——缺省给安全默认值；
    LoRA 参数（lora_rank/lora_alpha/lora_dropout）仅对 efficient_sft / dpo_lora 生效。
    """
    if training_type not in TRAINING_TYPES:
        raise HTTPException(400, f"training_type 须为 {sorted(TRAINING_TYPES)} 之一")
    if not file_ids:
        raise HTTPException(400, "缺少训练数据 file_id（先 POST /api/training/upload）")
    hyper = hyper or {}
    body: dict = {
        "model": model,
        "training_type": training_type,
        "training_datasets": [
            {"data_source_type": "file_id", "file_id": fid} for fid in file_ids
        ],
        "hyper_parameters": {
            "n_epochs": int(hyper.get("n_epochs", 3)),
            "batch_size": int(hyper.get("batch_size", 8)),
            "max_length": int(hyper.get("max_length", 8192)),
        },
    }
    # 可选超参：只透传用户显式给出的
    for k in ("learning_rate", "lr_scheduler_type", "split", "eval_steps", "logging_steps",
              "warmup_ratio", "weight_decay", "lora_rank", "lora_alpha", "lora_dropout",
              "save_strategy", "save_steps", "save_total_limit", "data_augmentation"):
        if k in hyper and hyper[k] not in (None, ""):
            body["hyper_parameters"][k] = hyper[k]
    if job_name:
        body["job_name"] = job_name
    if suffix:
        if len(suffix) > 8:
            raise HTTPException(400, "模型名后缀 finetuned_output_suffix 最多 8 字符")
        body["finetuned_output_suffix"] = suffix
    if validation_file_id:
        body["validation_datasets"] = [{"data_source_type": "file_id", "file_id": validation_file_id}]
    return body


def create_job(model: str, training_type: str, file_ids: list[str],
               hyper: dict | None = None, job_name: str | None = None,
               suffix: str | None = None, validation_file_id: str | None = None) -> dict:
    body = build_job_body(model, training_type, file_ids, hyper, job_name, suffix, validation_file_id)
    out = (_request("POST", "/api/v1/fine-tunes", json_body=body).get("output") or {})
    result = {
        "ok": True, "job_id": out.get("job_id"), "status": out.get("status"),
        "model": model, "training_type": training_type,
        "hyper_parameters": body["hyper_parameters"], "body": body,
    }
    _ledger("job_submitted", result)
    log.info("百炼调优任务已提交 job_id=%s model=%s type=%s", out.get("job_id"), model, training_type)
    return result


def get_job(job_id: str) -> dict:
    out = (_request("GET", f"/api/v1/fine-tunes/{job_id}").get("output") or {})
    result = {
        "job_id": out.get("job_id"), "status": out.get("status"),
        "finetuned_output": out.get("finetuned_output"),
        "model": out.get("model"), "training_type": out.get("training_type"),
        "usage": out.get("usage"), "end_time": out.get("end_time"),
        "raw": out,
    }
    _ledger("job_status", {"job_id": job_id, "status": result["status"],
                           "finetuned_output": result["finetuned_output"], "usage": result["usage"]})
    return result


def cancel_job(job_id: str) -> dict:
    """取消调优任务（状态变为 CANCELING→CANCELED）。"""
    out = _request("POST", f"/api/v1/fine-tunes/{job_id}/cancel")
    _ledger("job_cancel", {"job_id": job_id, "resp": out})
    return {"ok": True, "job_id": job_id, "raw": out}


def list_checkpoints(job_id: str) -> dict:
    return _request("GET", f"/api/v1/fine-tunes/{job_id}/checkpoints")


def export_checkpoint(job_id: str, checkpoint: str, model_name: str) -> dict:
    """导出（发布）指定快照为可部署模型（异步；用 list_checkpoints 轮询状态）。"""
    out = _request("GET", f"/api/v1/fine-tunes/{job_id}/export/{checkpoint}",
                   params={"model_name": model_name}, timeout=120.0)
    _ledger("checkpoint_export", {"job_id": job_id, "checkpoint": checkpoint, "model_name": model_name})
    return {"ok": True, "job_id": job_id, "checkpoint": checkpoint, "model_name": model_name, "raw": out}


# ================= 部署与调用 =================

def parse_deploy(body: dict) -> str | None:
    """从部署响应中提取 deployed_model（响应结构跨版本有差异，防御式解析）。"""
    for container in (body, body.get("output") or {}, body.get("data") or {}):
        if isinstance(container, dict):
            v = container.get("deployed_model") or container.get("deployed_model_name")
            if v:
                return v
    return None


def deploy(model_name: str, plan: str = "lora", capacity: int = 1, name: str | None = None) -> dict:
    """部署已发布模型。plan=lora：按 Token 计费（推荐，最便宜）；plan=mu：模型单元按时计费。"""
    if plan not in ("lora", "mu"):
        raise HTTPException(400, "plan 仅支持 lora / mu")
    body = {"model_name": model_name, "plan": plan, "capacity": capacity}
    if name:
        body["name"] = name
    resp = _request("POST", "/api/v1/deployments", json_body=body, timeout=120.0)
    deployed = parse_deploy(resp)
    result = {"ok": True, "deployed_model": deployed, "plan": plan, "model_name": model_name, "raw": resp}
    _ledger("deploy_created", result)
    log.info("百炼部署已创建 deployed_model=%s plan=%s", deployed, plan)
    return result


def get_deployment(deployed_model: str) -> dict:
    """查询部署状态；status=RUNNING 时即可作为 model 参数调用。"""
    out = _request("GET", f"/api/v1/deployments/{deployed_model}")
    result = {"deployed_model": deployed_model, "raw": out}
    _ledger("deploy_status", {"deployed_model": deployed_model})
    return result


# ================= API 路由（仅 admin） =================

def _admin_user(token: str = "", authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization) or (verify_token(token) if token else None)
    if not u or u.id != "admin":
        raise HTTPException(403, "训练管理仅 admin 账号可用")
    return u


@router.get("/config")
async def training_config(user: User = Depends(_admin_user)):
    key = os.environ.get("BAILIAN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY") or ""
    return {
        "key_configured": bool(key.strip()),
        "base_url": _base(),
        "region": "北京（华北2）",
        "hint": "" if key.strip() else "在 ~/.bash_profile 设置 export BAILIAN_API_KEY=\"sk-xxx\" 后重启服务",
        "training_types": sorted(TRAINING_TYPES),
        "doc": "docs/百炼微调操作指南.md",
    }


@router.post("/version")
async def api_create_version(req: dict, user: User = Depends(_admin_user)):
    return create_version(str(req.get("name", "")).strip(), str(req.get("tier", "gold")))


@router.get("/versions")
async def api_list_versions(user: User = Depends(_admin_user)):
    return {"versions": list_versions()}


@router.post("/upload")
async def api_upload(req: dict, user: User = Depends(_admin_user)):
    return upload_file(str(req.get("version", "")), str(req.get("kind", "sft")))


@router.post("/job")
async def api_create_job(req: dict, user: User = Depends(_admin_user)):
    return create_job(
        model=str(req.get("model", "")),
        training_type=str(req.get("trainingType", "efficient_sft")),
        file_ids=[str(f) for f in (req.get("fileIds") or [])],
        hyper=req.get("hyperParameters") or {},
        job_name=req.get("jobName") or None,
        suffix=req.get("suffix") or None,
        validation_file_id=req.get("validationFileId") or None,
    )


@router.get("/job/{job_id}")
async def api_get_job(job_id: str, user: User = Depends(_admin_user)):
    return get_job(job_id)


@router.post("/job/{job_id}/cancel")
async def api_cancel_job(job_id: str, user: User = Depends(_admin_user)):
    return cancel_job(job_id)


@router.get("/job/{job_id}/checkpoints")
async def api_checkpoints(job_id: str, user: User = Depends(_admin_user)):
    return list_checkpoints(job_id)


@router.post("/job/{job_id}/export-checkpoint")
async def api_export_checkpoint(job_id: str, req: dict, user: User = Depends(_admin_user)):
    return export_checkpoint(job_id, str(req.get("checkpoint", "")), str(req.get("modelName", "")))


@router.post("/deploy")
async def api_deploy(req: dict, user: User = Depends(_admin_user)):
    return deploy(
        model_name=str(req.get("modelName", "")),
        plan=str(req.get("plan", "lora")),
        capacity=int(req.get("capacity", 1)),
        name=req.get("name") or None,
    )


@router.get("/deploy/{deployed_model}")
async def api_deploy_status(deployed_model: str, user: User = Depends(_admin_user)):
    return get_deployment(deployed_model)


@router.get("/ledger")
async def api_ledger(user: User = Depends(_admin_user)):
    rows = _read_ledger()
    return {"count": len(rows), "items": rows[-100:]}
