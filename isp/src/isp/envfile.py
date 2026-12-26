"""极简 .env 读取：不引入 python-dotenv，只处理 KEY=VALUE 这种最常见格式。

优先级：已有的环境变量 > .env > 代码里的默认值。
这样命令行 export 的值永远压过文件，方便临时覆盖。
"""

from __future__ import annotations

import os
from typing import Optional


def find_env_file(start: Optional[str] = None) -> Optional[str]:
    """从当前目录逐级向上找 .env，找不到返回 None。"""
    cur = os.path.abspath(start or os.getcwd())
    while True:
        cand = os.path.join(cur, ".env")
        if os.path.isfile(cand):
            return cand
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def load_env(path: Optional[str] = None) -> dict[str, str]:
    """读 .env 并写进 os.environ，返回本次真正写入的键值。"""
    path = path or find_env_file()
    if not path or not os.path.isfile(path):
        return {}

    loaded: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key or key in os.environ or value == "":
                continue
            os.environ[key] = value
            loaded[key] = value
    return loaded


def env(name: str, default=None):
    """.env 里的键取出来，没有就用默认值。"""
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def read_env_dict(path: Optional[str] = None) -> dict[str, str]:
    """只读方式解析 .env 为 dict，不修改 os.environ。"""
    path = path or find_env_file()
    if not path or not os.path.isfile(path):
        return {}
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key, value = s.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                out[key] = value
    return out


def update_env_file(path: str, updates: dict[str, str]) -> None:
    """安全原地更新 .env（保留注释与其他键，原子替换并保持 0600 权限）。"""
    clean_updates = {
        str(k).strip(): str(v).replace("\r", "").replace("\n", "").strip()
        for k, v in updates.items()
        if str(k).strip()
    }
    existing_lines: list[str] = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            existing_lines = f.readlines()

    seen: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            key = s.split("=", 1)[0].strip()
            if key in clean_updates:
                new_lines.append(f"{key}={clean_updates[key]}\n")
                seen.add(key)
                continue
        new_lines.append(line if line.endswith("\n") else line + "\n")

    for key, val in clean_updates.items():
        if key not in seen:
            new_lines.append(f"{key}={val}\n")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def mask_secret(value: Optional[str]) -> str:
    """把 API Key 脱敏显示（如 ••••a3f9），绝不回传明文。"""
    s = (value or "").strip()
    if not s:
        return ""
    if len(s) <= 6:
        return "••••"
    return f"••••{s[-4:]}"


def resolve_provider_credentials(
    model: Optional[str],
    harness: Optional[str],
    env_map: dict[str, str],
    fallback_base_url: str = "",
    fallback_api_key: str = "",
) -> tuple[str, str, str]:
    """根据当前模型/Harness 解析对应厂商的 (provider, base_url, api_key)。"""
    m = (model or "").lower()
    h = (harness or "").lower()
    is_ds = ("deepseek" in m) or m.startswith("ds-") or (h == "deepseek" and "hy" not in m and "hunyuan" not in m)
    if is_ds:
        url = (
            env_map.get("ISP_DEEPSEEK_BASE_URL")
            or env_map.get("ISP_LLM_BASE_URL")
            or fallback_base_url
            or "https://api.deepseek.com/v1"
        ).rstrip("/")
        key = env_map.get("ISP_DEEPSEEK_API_KEY") or env_map.get("ISP_LLM_API_KEY") or fallback_api_key or "EMPTY"
        return "deepseek", url, key
    url = (
        env_map.get("ISP_HY_BASE_URL")
        or env_map.get("ISP_LLM_BASE_URL")
        or fallback_base_url
    ).rstrip("/")
    key = env_map.get("ISP_HY_API_KEY") or env_map.get("ISP_LLM_API_KEY") or fallback_api_key or "EMPTY"
    return "hy", url, key
