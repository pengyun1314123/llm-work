"""代码沙箱：受限 Python 执行（AST 白名单 + 受限 builtins + 输出捕获）。

安全策略（演示级，非内核级隔离）：
- AST 静态校验：禁止 import/from-import、open、eval、exec、compile、__import__、
  globals、locals、vars、getattr/setattr/delattr、breakpoint、exit、quit 等危险调用。
- 禁止访问双下划线属性（__class__ 等沙箱逃逸常见路径）。
- 受限 __builtins__：只放行安全子集。
- 执行结果（stdout + 表达式值）截断到 4000 字符。

生产级应换成真隔离：E2B / gVisor / Docker 容器 + 资源限额。
"""
from __future__ import annotations

import ast
import builtins
import io
import math
import traceback
from contextlib import redirect_stdout

# 禁止调用的函数名
_FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "input",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "breakpoint", "exit", "quit", "help", "memoryview",
}
# 禁止的模块名（即使 import 被禁，也 defence-in-depth）
_FORBIDDEN_MODULES = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "importlib", "builtins"}


class SandboxError(Exception):
    pass


def validate(code: str) -> None:
    """AST 白名单校验，发现问题抛 SandboxError。"""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise SandboxError(f"语法错误：{e.msg}（第 {e.lineno} 行）")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(n.split(".")[0] in _FORBIDDEN_MODULES for n in names):
                raise SandboxError(f"禁止导入模块：{names}")
            raise SandboxError("沙箱内禁止 import（如需工具请用内置工具）")
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _FORBIDDEN_CALLS:
                raise SandboxError(f"禁止调用函数：{fn.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxError(f"禁止访问属性：{node.attr}")
        # 拒绝 while True 这类无界循环（用字符串还原粗略判断）
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
            raise SandboxError("禁止无界循环 while True")


def _safe_builtins() -> dict:
    """放行安全的 builtins 子集。"""
    names = [
        "print", "len", "range", "int", "float", "str", "bool", "list", "dict", "set", "tuple",
        "sum", "min", "max", "abs", "round", "sorted", "reversed", "enumerate", "zip", "map", "filter",
        "any", "all", "isinstance", "type", "chr", "ord", "format", "repr", "pow", "divmod",
        "True", "False", "None",
    ]
    b = {n: getattr(builtins, n) for n in names if hasattr(builtins, n)}
    b["__build_class__"] = builtins.__build_class__
    return b


def run(code: str, max_output: int = 4000) -> str:
    """执行代码，返回 stdout + 末行表达式值。"""
    validate(code)
    buf = io.StringIO()
    safe_globals: dict = {"__builtins__": _safe_builtins(), "math": math}
    result_value = ""
    try:
        with redirect_stdout(buf):
            # 尝试把最后一行当表达式求值（方便算结果），失败则整段 exec
            lines = code.rstrip().splitlines()
            last = lines[-1].strip() if lines else ""
            expr = None
            if last and not last.startswith(("def ", "class ", "for ", "while ", "if ", "import ", "from ")):
                try:
                    expr = ast.parse(last, mode="eval")
                except SyntaxError:
                    expr = None
            if expr is not None:
                exec(compile("\n".join(lines[:-1]), "<sandbox>", "exec"), safe_globals)
                val = eval(compile(expr, "<sandbox>", "eval"), safe_globals)
                if val is not None:
                    result_value = repr(val)
            else:
                exec(compile(code, "<sandbox>", "exec"), safe_globals)
    except SandboxError:
        raise
    except Exception:
        buf.write("\n" + traceback.format_exc(limit=3))
    out = buf.getvalue()
    if result_value:
        out += "\n=> " + result_value
    out = out.strip() or "(无输出)"
    return out[:max_output]
