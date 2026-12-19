"""鉴权：JWT 登录 + 按用户隔离。

- 演示环境用一个内置密钥（可通过环境变量 JWT_SECRET 覆盖）。
- 生产应换成非对称密钥 + 用户库；此处按调研文档 P1 提供最小可用实现。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import jwt

SECRET = os.environ.get("JWT_SECRET", "llm-work-dev-secret-change-me-please-32b")
ALGO = "HS256"
TTL = 7 * 24 * 3600


@dataclass
class User:
    id: str
    name: str


# 演示用户库（生产换数据库）
_USERS = {
    "alice": User("alice", "Alice"),
    "bob": User("bob", "Bob"),
}


def authenticate(username: str, password: str) -> User | None:
    """演示：任意密码通过，仅校验用户名存在。"""
    return _USERS.get(username)


def issue_token(user: User) -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": user.id, "name": user.name, "iat": now, "exp": now + TTL},
        SECRET,
        algorithm=ALGO,
    )


def verify_token(token: str) -> User | None:
    try:
        payload = jwt.decode(token, SECRET, algorithms=[ALGO])
        return User(payload["sub"], payload.get("name", payload["sub"]))
    except jwt.PyJWTError:
        return None


def user_from_header(auth_header: str | None) -> User | None:
    if not auth_header or not auth_header.startswith("Bearer "):
        return None
    return verify_token(auth_header[7:].strip())
