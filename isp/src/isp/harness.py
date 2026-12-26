"""可热切换的 LLM Harness 注册表（支持 Hunyuan / DeepSeek / Auto）。

每个 Harness 封装特定模型家族的协议差异：
  - parse_tool_call(text): 解析模型输出的工具调用（JSON / Hunyuan XML / DeepSeek DSML）
  - extract_response(message): 从 OpenAI 兼容响应里提取 (content, reasoning_content)

运行期可通过 live/control.json 热切换 llm_model 与 harness，无需重启评测。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

AVAILABLE_HARNESSES = ("auto", "hy", "deepseek")
MODEL_PRESETS = ("hy4-flash", "deepseek-reasoner", "deepseek-chat")


def _iter_json_objects(text: str):
    """扫出文本里所有括号配平的 {...} 片段（跳过字符串里的括号）。"""
    i, n = 0, len(text)
    while i < n:
        if text[i] == "{":
            depth, in_str, esc, j = 0, False, False, i
            while j < n:
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        yield text[i : j + 1]
                        break
                j += 1
            i = j + 1
        else:
            i += 1


_NEXT_OBJECT_KEY = re.compile(r',\s*"[^"\r\n]+"\s*:')
_NEXT_ARRAY_VALUE = re.compile(r',\s*(?:["{\[\-\d]|true\b|false\b|null\b)')
_LOOSE_TOOL_NAME = re.compile(r'\{\s*"(?:tool|name)"\s*:\s*"([^"\r\n]+)"')
_LOOSE_ARGS_BLOCK = re.compile(r'"arguments"\s*:\s*\{(.*)', re.S)
_LOOSE_STRING_ARG = re.compile(r'"(query|q|docid)"\s*:\s*"(.*)"\s*\}?', re.S)


def _repair_json_object_from(text: str, start: int) -> Optional[str]:
    """从 text[start] == '{' 开始修复字符串内部未转义的双引号和控制字符，返回完整 {...}。"""
    n = len(text)
    if start >= n or text[start] != "{":
        return None
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    is_key = False
    expect_key = False
    esc = False
    j = start
    while j < n:
        ch = text[j]
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ch == '"':
                k = j + 1
                while k < n and text[k] in " \t\r\n":
                    k += 1
                nxt = text[k] if k < n else ""
                if is_key:
                    closes = nxt == ":"
                else:
                    top = stack[-1] if stack else ""
                    if top == "{":
                        if nxt == "}":
                            closes = True
                        elif nxt == ",":
                            closes = bool(_NEXT_OBJECT_KEY.match(text, k))
                        else:
                            closes = False
                    elif top == "[":
                        if nxt == "]":
                            closes = True
                        elif nxt == ",":
                            closes = bool(_NEXT_ARRAY_VALUE.match(text, k))
                        else:
                            closes = False
                    else:
                        closes = False
                if closes:
                    out.append('"')
                    in_str = False
                else:
                    out.append('\\"')
            else:
                out.append(ch)
        else:
            if ch == '"':
                out.append(ch)
                in_str = True
                is_key = expect_key
            else:
                out.append(ch)
                if ch == "{":
                    stack.append("{")
                    expect_key = True
                elif ch == "[":
                    stack.append("[")
                    expect_key = False
                elif ch == "}":
                    if not stack or stack[-1] != "{":
                        return None
                    stack.pop()
                    expect_key = False
                    if not stack:
                        return "".join(out)
                elif ch == "]":
                    if not stack or stack[-1] != "[":
                        return None
                    stack.pop()
                    expect_key = False
                elif ch == ":":
                    expect_key = False
                elif ch == ",":
                    expect_key = bool(stack and stack[-1] == "{")
        j += 1
    if not in_str and stack == ["{"]:
        out.append("}")
        return "".join(out)
    return None


def _iter_repaired_json_objects(text: str):
    """尝试对文本中的 {...} 片段做未转义引号修复。"""
    i = 0
    while True:
        idx = text.find("{", i)
        if idx == -1:
            break
        repaired = _repair_json_object_from(text, idx)
        if repaired is not None:
            yield repaired
        i = idx + 1


def _parse_json_dict(text: str) -> Optional[dict[str, Any]]:
    """从任意片段里尽量解析出第一个 dict（严格优先，失败走引号修复）。"""
    s = text.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    for chunk in _iter_json_objects(s):
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    for chunk in _iter_repaired_json_objects(s):
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _extract_tool_payload(payload: Any, *, allow_name_key: bool = False) -> Optional[tuple[str, dict[str, Any]]]:
    if not isinstance(payload, dict):
        return None
    tool = payload.get("tool")
    if not isinstance(tool, str) and allow_name_key:
        tool = payload.get("name")
    if isinstance(tool, str) and tool.strip():
        arguments = payload.get("arguments")
        if arguments is None:
            arguments = payload.get("parameters") or {}
        if isinstance(arguments, str):
            arguments = _parse_json_dict(arguments) or {}
        return tool.strip(), arguments if isinstance(arguments, dict) else {}
    return None


def _parse_tool_call_regex(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """兜底解析：处理末尾少了一个 '}' 等残缺 JSON 工具调用。"""
    m_tool = _LOOSE_TOOL_NAME.search(text)
    if not m_tool:
        return None
    m_args = _LOOSE_ARGS_BLOCK.search(text, m_tool.end())
    if not m_args:
        return None
    args_body = m_args.group(1)
    args: dict[str, Any] = {}
    m_str = _LOOSE_STRING_ARG.search(args_body)
    if m_str:
        args[m_str.group(1)] = m_str.group(2).replace('\\"', '"')
    return m_tool.group(1).strip(), args


def _parse_json_tool_call(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """通用 JSON 工具调用解析（兼容严格 JSON、引号修复与残缺括号兜底）。"""
    s = text.strip()
    if not s:
        return None
    try:
        payload = json.loads(s)
        candidates = [payload]
    except (json.JSONDecodeError, ValueError):
        candidates = []
        for chunk in _iter_json_objects(s):
            try:
                candidates.append(json.loads(chunk))
            except (json.JSONDecodeError, ValueError):
                continue

    for payload in candidates:
        extracted = _extract_tool_payload(payload)
        if extracted is not None:
            return extracted

    if '"tool"' in s:
        for chunk in _iter_repaired_json_objects(s):
            try:
                payload = json.loads(chunk)
            except (json.JSONDecodeError, ValueError):
                continue
            extracted = _extract_tool_payload(payload)
            if extracted is not None:
                return extracted

        loose = _parse_tool_call_regex(s)
        if loose is not None:
            return loose
    return None


# ---------- DeepSeek 原生 DSML ----------
_DSML_INVOKE = re.compile(r'invoke\s+name="([^"]+)"')
_DSML_PARAM = re.compile(r'parameter\s+name="([^"]+)"[^>]*>(.*?)</', re.S)


def _parse_dsml(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """解析 DeepSeek 原生 DSML 工具调用格式。"""
    invoke = _DSML_INVOKE.search(text)
    if not invoke:
        return None
    tool = invoke.group(1).strip()
    args: dict[str, Any] = {}
    for name, raw in _DSML_PARAM.findall(text):
        value = raw.strip().strip('"').strip("'").strip()
        if value:
            args[name] = value
    return tool, args


# ---------- Hunyuan (HY) 原生 XML 工具调用 ----------
_HY_OPEN = re.compile(r"<tool_call(?::[0-9a-fA-F]+)?\s*>", re.I)
_HY_BLOCK_END = re.compile(r"</tool_call(?::[0-9a-fA-F]+)?\s*>|<tool_call(?::[0-9a-fA-F]+)?\s*>|</tool_calls(?::[0-9a-fA-F]+)?\s*>", re.I)
_HY_TOOL_NAME = re.compile(r'^\s*"?([A-Za-z_][A-Za-z0-9_-]*)"?')
_HY_ARG_PAIR = re.compile(
    r"<arg_key(?::[0-9a-fA-F]+)?\s*>(.*?)</arg_key(?::[0-9a-fA-F]+)?\s*>\s*"
    r"<arg_value(?::[0-9a-fA-F]+)?\s*>(.*?)(?:</(?:arg_value|think|tool_call|tool_calls)(?::[0-9a-fA-F]+)?\s*>|$)",
    re.S | re.I,
)
_HY_ARG_KEY_OPEN = re.compile(r"<arg_key(?::[0-9a-fA-F]+)?\s*>", re.I)


def _coerce_arg_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in "{[":
        parsed = _parse_json_dict(s)
        if parsed is not None:
            return parsed
    if s.isdigit():
        return int(s)
    return s.strip('"').strip("'").strip()


def _parse_hunyuan_xml(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """解析 Hunyuan (hy4-flash 等) 原生 <tool_call:xxxxxxxx> XML 及半混合 JSON 变体。

    支持实测出现的全部变体：
      1. <tool_call:id>search<arg_key:id>arguments</arg_key:id><arg_value:id>{"query": "..."}</arg_value:id>
      2. 闭合标签异常（如 </think:id> 或截断）的 <arg_value:id>{"query": "..."}
      3. <tool_call:id>search<arg_key:id>query</arg_key:id><arg_value:id>关键词</arg_value:id>
      4. 半混合 JSON：<tool_call:id>search<arg_key:id>arguments":{"query":"..."}}
      5. 半混合 JSON：<tool_call:id>search", "arguments": {"query": "..."}}
      6. 标准 JSON 包裹：<tool_call>{"name": "search", "arguments": {"query": "..."}}</tool_call>
    """
    m_open = _HY_OPEN.search(text)
    if not m_open:
        return None
    rest = text[m_open.end() :]
    m_end = _HY_BLOCK_END.search(rest)
    block = rest[: m_end.start()] if m_end else rest
    block_s = block.strip()
    if not block_s:
        return None

    # 变体 6：直接包裹 JSON（支持 {"name": ..., "arguments": ...} 或 {"tool": ...}）
    if block_s.startswith("{"):
        obj = _parse_json_dict(block_s)
        extracted = _extract_tool_payload(obj, allow_name_key=True)
        if extracted is not None:
            return extracted

    m_name = _HY_TOOL_NAME.match(block_s)
    if not m_name:
        return None
    tool = m_name.group(1).strip()
    tail = block_s[m_name.end() :]

    # 变体 1 / 2 / 3：标准 <arg_key>...<arg_value>... 对
    pairs = _HY_ARG_PAIR.findall(tail)
    if pairs:
        args: dict[str, Any] = {}
        for k_raw, v_raw in pairs:
            key = k_raw.strip()
            val = _coerce_arg_value(v_raw)
            if key in ("arguments", "parameters") and isinstance(val, dict):
                args.update(val)
            elif key:
                args[key] = val
        if args:
            return tool, args

    # 变体 4 / 5：半混合 JSON（如 <arg_key:id>arguments":{"query":"..."}} 或 ", "arguments": {...}}）
    cleaned_tail = _HY_ARG_KEY_OPEN.sub("", tail)
    obj = _parse_json_dict(cleaned_tail)
    if isinstance(obj, dict) and obj:
        if "arguments" in obj and isinstance(obj["arguments"], dict):
            return tool, obj["arguments"]
        return tool, obj

    # 残缺 JSON 兜底（如截断少了结尾花括号）
    m_str = _LOOSE_STRING_ARG.search(cleaned_tail)
    if m_str:
        return tool, {m_str.group(1): m_str.group(2).replace('\\"', '"')}
    return None


# ---------- 思考链提取 ----------
_THINK_TAG = re.compile(r"<think(?::[0-9a-fA-F]+)?\s*>(.*?)</think(?::[0-9a-fA-F]+)?\s*>", re.S | re.I)


def extract_openai_message(message: dict[str, Any]) -> tuple[str, Optional[str]]:
    """从 OpenAI 兼容 message 里拆出 (content, reasoning_content)，兼容 <think> 内嵌思考。"""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    if not reasoning and "<think" in content:
        m = _THINK_TAG.search(content)
        if m:
            reasoning = m.group(1).strip()
            content = (content[: m.start()] + content[m.end() :]).strip()
    return content, reasoning


# ---------- Harness 抽象与注册表 ----------
@dataclass(frozen=True)
class Harness:
    name: str
    label: str
    parser: Callable[[str], Optional[tuple[str, dict[str, Any]]]]
    extractor: Callable[[dict[str, Any]], tuple[str, Optional[str]]] = extract_openai_message

    def parse_tool_call(self, text: str) -> Optional[tuple[str, dict[str, Any]]]:
        return self.parser(text)

    def extract_response(self, message: dict[str, Any]) -> tuple[str, Optional[str]]:
        return self.extractor(message)


def _parse_hy_harness(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    return _parse_json_tool_call(text) or _parse_hunyuan_xml(text)


def _parse_deepseek_harness(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    return _parse_json_tool_call(text) or _parse_dsml(text)


def _parse_auto_harness(text: str) -> Optional[tuple[str, dict[str, Any]]]:
    return _parse_json_tool_call(text) or _parse_hunyuan_xml(text) or _parse_dsml(text)


HARNESS_REGISTRY: dict[str, Harness] = {
    "auto": Harness(name="auto", label="Auto (HY + DeepSeek)", parser=_parse_auto_harness),
    "hy": Harness(name="hy", label="Hunyuan (HY XML + JSON)", parser=_parse_hy_harness),
    "deepseek": Harness(name="deepseek", label="DeepSeek (DSML + JSON)", parser=_parse_deepseek_harness),
}


def infer_harness_name(model: Optional[str]) -> str:
    m = (model or "").lower()
    if "deepseek" in m or m.startswith("ds-"):
        return "deepseek"
    if "hy" in m or "hunyuan" in m:
        return "hy"
    return "auto"


def resolve_harness(name: Optional[str] = "auto", model: Optional[str] = None) -> Harness:
    """按 harness 名称解析实例；name='auto' 返回同时兼容 HY 与 DeepSeek 的统一解析器。"""
    key = (name or "auto").strip().lower()
    if key in HARNESS_REGISTRY:
        return HARNESS_REGISTRY[key]
    inferred = infer_harness_name(model)
    return HARNESS_REGISTRY.get(inferred, HARNESS_REGISTRY["auto"])


def parse_tool_call(text: str, harness: str = "auto", model: Optional[str] = None) -> Optional[tuple[str, dict[str, Any]]]:
    return resolve_harness(harness, model=model).parse_tool_call(text)
