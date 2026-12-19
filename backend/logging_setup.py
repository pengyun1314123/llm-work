"""分级日志设施 — 参考业内通用做法（nginx / uvicorn / 12-factor / Google SRE）。

设计要点（均为业内标准实践）：
1. 按级别/用途分文件：
   - debug.log  : DEBUG 及以上，全量细节，排查问题用
   - app.log    : INFO 及以上，业务运行主日志（发布/部署默认关注级别）
   - error.log  : ERROR 及以上 + 堆栈，告警/巡检用
   - access.log : HTTP 访问日志，独立记录（参考 nginx access log）
2. 按天滚动：TimedRotatingFileHandler 午夜切割，保留 LOG_KEEP_DAYS 天。
3. 统一格式：时间 | 级别 | 记录器 | 模块:行号 | 消息；error.log 额外带堆栈。
4. request_id 贯穿调用链（correlation id）：中间件生成，contextvars 透传，
   每条日志携带 rid=xxx，一个请求的所有日志可串联。
5. 敏感信息不落盘：密码 / API key / 完整消息体不进日志，只记摘要。

使用方式（各模块统一）：
    from logging_setup import get_logger
    log = get_logger(__name__)          # 记录器名如 gateway / orchestrator.xxx
"""
from __future__ import annotations

import logging
import os
import sys
import uuid
from contextvars import ContextVar
from logging.handlers import TimedRotatingFileHandler

# ---- 日志目录与常量 ----
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_KEEP_DAYS = 14          # 按天滚动，保留 14 天
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()  # 可用环境变量覆盖

# request_id 上下文（每请求/每任务独立，子协程自动继承）
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_FMT = "[%(asctime)s] [%(levelname)-7s] [%(name)s] [%(filename)s:%(lineno)d] [rid=%(request_id)s] %(message)s"
_FMT_ERR = _FMT + "\n%(exc_text)s" if False else _FMT  # 堆栈由 exc_info 自动附加到消息后
_FMT_ACCESS = '[%(asctime)s] %(message)s'

_CONFIGURED = False


class _RequestIdFilter(logging.Filter):
    """把当前上下文的 request_id 注入每条日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def new_request_id(prefix: str = "req") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def set_request_id(rid: str):
    """设置当前上下文的 request_id，返回 token 供 reset 还原。"""
    return request_id_var.set(rid)


def reset_request_id(token) -> None:
    request_id_var.reset(token)


def get_logger(name: str) -> logging.Logger:
    """各业务模块统一从这里拿记录器。setup 之前调用也能先创建，配置随后生效。"""
    return logging.getLogger(name)


def setup_logging(level: str | None = None) -> None:
    """初始化分级日志。幂等：重复调用只生效一次。

    - 所有业务模块用 logging.getLogger(__name__)，挂到 root 上。
    - uvicorn 自带 logger（uvicorn/uvicorn.error/uvicorn.access）保持原样不动，
      访问日志由我们的中间件写 access.log，避免与 uvicorn.access 重复。
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    level = (level or LOG_LEVEL).upper()
    os.makedirs(LOG_DIR, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # 过滤交给各 handler 的 level 控制

    rid_filter = _RequestIdFilter()

    def _file_handler(filename: str, lvl: int) -> TimedRotatingFileHandler:
        h = TimedRotatingFileHandler(
            os.path.join(LOG_DIR, filename),
            when="midnight",          # 每天午夜切割
            backupCount=LOG_KEEP_DAYS,
            encoding="utf-8",
        )
        h.setLevel(lvl)
        h.setFormatter(logging.Formatter(_FMT))
        h.addFilter(rid_filter)
        return h

    # 1) debug.log：全量（DEBUG+）
    root.addHandler(_file_handler("debug.log", logging.DEBUG))
    # 2) app.log：业务主日志（INFO+）
    root.addHandler(_file_handler("app.log", logging.INFO))
    # 3) error.log：仅 ERROR+（堆栈随 exc_info 自动写入）
    root.addHandler(_file_handler("error.log", logging.ERROR))
    # 4) 控制台：INFO+（方便开发时直接看）
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(_FMT))
    console.addFilter(rid_filter)
    root.addHandler(console)

    # 5) access.log：HTTP 访问日志，独立记录器、独立文件（不进 root，避免混入业务日志）
    access = logging.getLogger("access")
    access.setLevel(logging.INFO)
    access.propagate = False
    ah = TimedRotatingFileHandler(
        os.path.join(LOG_DIR, "access.log"),
        when="midnight", backupCount=LOG_KEEP_DAYS, encoding="utf-8",
    )
    ah.setFormatter(logging.Formatter(_FMT_ACCESS))
    ah.addFilter(rid_filter)
    access.addHandler(ah)

    # 6) 第三方库降噪（业内惯例）：SDK/HTTP 客户端的 INFO 细节压到 WARNING，
    #    避免污染业务主日志；LLM 调用已由 gateway 层自己记录，无需 httpx 重复记录。
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "qdrant_client",
                  "posthog", "mem0", "mcp", "a2a", "pydantic_ai", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root.info("日志系统初始化完成 level=%s dir=%s keep=%dd", level, LOG_DIR, LOG_KEEP_DAYS)


def access_logger() -> logging.Logger:
    return logging.getLogger("access")
