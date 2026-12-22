import re
from typing import Any

_DEVICE_MODEL_RE = re.compile(r"^[A-Z0-9-]{3,32}$")
_CHANNEL_RE = re.compile(r"^[A-Z0-9-]{2,16}$")
_PRIORITY_RE = re.compile(r"^P[0-3]$")
_DANGEROUS_TEXT_RE = re.compile(
    r"(;\s*(DROP|DELETE|TRUNCATE|ALTER|UPDATE|INSERT)\b|\$\(|`|\.\./)",
    re.IGNORECASE,
)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|EXECUTE)\b",
    re.IGNORECASE,
)

_TEXT_LIMITS: dict[str, int] = {
    "summary": 200,
    "action_plan": 2000,
    "reason": 500,
}


def validate_tool_args(tool_name: str, args: dict[str, Any]) -> None:
    """工具执行前参数白名单 + 注入特征校验，不合规则抛 ValueError。"""
    for key in ("device_model", "plc_model", "target_pump"):
        if key not in args or args[key] is None:
            continue
        val = args[key]
        if not isinstance(val, str) or not _DEVICE_MODEL_RE.fullmatch(val.strip().upper()):
            raise ValueError(f"[{tool_name}] 非法参数 {key}={val!r}，仅允许大写字母、数字与连字符")

    if "channel" in args and args["channel"] is not None:
        ch = args["channel"]
        if not isinstance(ch, str) or not _CHANNEL_RE.fullmatch(ch.strip().upper()):
            raise ValueError(f"[{tool_name}] 非法参数 channel={ch!r}")

    if "priority" in args and args["priority"] is not None:
        pri = args["priority"]
        if not isinstance(pri, str) or not _PRIORITY_RE.fullmatch(pri.strip().upper()):
            raise ValueError(f"[{tool_name}] 非法参数 priority={pri!r}，仅允许 P0/P1/P2/P3")

    for key, max_len in _TEXT_LIMITS.items():
        if key not in args or args[key] is None:
            continue
        text = args[key]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"[{tool_name}] 参数 {key} 不能为空")
        if len(text) > max_len:
            raise ValueError(f"[{tool_name}] 参数 {key} 长度超限（最大 {max_len} 字符）")
        if _DANGEROUS_TEXT_RE.search(text):
            raise ValueError(f"[{tool_name}] 参数 {key} 包含疑似注入字符，已拒绝执行")


def validate_readonly_sql(sql: str) -> None:
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("参数为空")
    cleaned = sql.strip().rstrip(";").strip()
    if ";" in cleaned:
        raise ValueError("多语句堆叠注入")
    if not re.compile(r"^(SELECT|WITH)\b").match(cleaned.upper()):
        raise ValueError("必须以 SELECT 或 WITH 开头")
    if match := _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError(f"只读 SQL 禁止包含写/DDL 关键字: {match.group(0).upper()}")
