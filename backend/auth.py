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
    password: str


# 演示用户库（生产换数据库 + 密码哈希存储）
# 测试账号见 docs/S0-S5测试清单.md 与 README
_USERS = {
    "alice": User("alice", "Alice", "123456"),
    "bob": User("bob", "Bob", "123456"),
    "carol": User("carol", "Carol", "123456"),
    "dave": User("dave", "Dave", "123456"),
    "admin": User("admin", "管理员", "admin123"),
}


def authenticate(username: str, password: str) -> User | None:
    """演示账号密码校验（常量时间比较，防止时序侧信道）。"""
    user = _USERS.get(username)
    if not user or not password:
        return None
    import hmac
    if not hmac.compare_digest(user.password.encode(), password.encode()):
        return None
    return user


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
        return User(payload["sub"], payload.get("name", payload["sub"]), "")
    except jwt.PyJWTError:
        return None


def user_from_header(auth_header: str | None) -> User | None:
    if not auth_header or not auth_header.startswith("Bearer "):
        return None
    return verify_token(auth_header[7:].strip())
