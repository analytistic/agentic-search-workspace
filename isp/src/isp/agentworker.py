"""最小可运行的 agent 轨迹收集骨架：单样本多轮工具调用 + 批量并发。"""

import asyncio
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from .harness import parse_tool_call

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """LLM 单轮回复：content 为可见输出，reasoning_content 为思考过程（可选）。"""

    content: str
    reasoning_content: Optional[str] = None


# LLM 接口：传入 messages，返回文本或 LLMResponse。厂商 SDK 由外部注入。
LLMClient = Callable[[list[dict[str, Any]]], Awaitable[Union[str, LLMResponse, dict[str, Any]]]]
ToolFn = Callable[..., Any]

SYSTEM_PROMPT = (
    "你可以在需要时调用工具。需要调用时只输出一行 JSON："
    '{"tool": "<工具名>", "arguments": {...}}；'
    "不需要调用时直接输出最终答案。"
)


@dataclass
class ToolCall:
    """一次工具调用。documents 为该次检索命中的文档标识，供后续挖正负样本。"""

    name: str
    arguments: dict[str, Any]
    result: str
    documents: list[str] = field(default_factory=list)
    reasoning_content: Optional[str] = None


@dataclass
class Trajectory:
    """单条样本的完整轨迹。"""

    prompt: str
    final_answer: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    turns: int = 0
    error: Optional[str] = None
    elapsed: float = 0.0
    final_reasoning: Optional[str] = None
    reasoning_contents: list[Optional[str]] = field(default_factory=list)

    @property
    def documents(self) -> list[str]:
        """所有轮命中文档的并集（按首次出现顺序去重）。"""
        seen: set[str] = set()
        merged: list[str] = []
        for call in self.tool_calls:
            for doc in call.documents:
                if doc not in seen:
                    seen.add(doc)
                    merged.append(doc)
        return merged


def _unpack_llm_reply(reply: Any) -> tuple[str, Optional[str]]:
    """兼容 str / LLMResponse / dict 三种返回形态，拆出 (content, reasoning_content)。"""
    if isinstance(reply, LLMResponse):
        return reply.content or "", reply.reasoning_content
    if isinstance(reply, dict):
        reasoning = reply.get("reasoning_content")
        if reasoning is None:
            reasoning = reply.get("reasoning")
        return str(reply.get("content") or ""), reasoning
    return str(reply or ""), None


def _parse_tool_call(text: str, harness: str = "auto") -> Optional[tuple[str, dict[str, Any]]]:
    """向后兼容入口：委托给 isp.harness.parse_tool_call（支持 JSON / Hunyuan XML / DeepSeek DSML）。"""
    return parse_tool_call(text, harness=harness)


class ToolAgentLoop:
    """单个 prompt 的多轮工具调用循环，全程 async。无 per-run 可变状态，可安全共享。"""

    def __init__(
        self,
        llm: LLMClient,
        tools: Optional[dict[str, ToolFn]] = None,
        max_turns: int = 6,
        system_prompt: Optional[str] = None,
        tool_parser: Optional[Callable[[str], Optional[tuple[str, dict[str, Any]]]]] = None,
    ) -> None:
        self.llm = llm
        self.tools: dict[str, ToolFn] = dict(tools or {})
        self.max_turns = max_turns
        self.tool_parser = tool_parser or _parse_tool_call
        names = ", ".join(sorted(self.tools)) or "(none)"
        base = system_prompt or SYSTEM_PROMPT
        self.system_prompt = f"{base}\n\n可用工具: {names}"

    async def run(
        self,
        prompt: str,
        max_turns: Optional[int] = None,
        *,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
        query_id: Optional[str] = None,
        slot_id: Optional[int] = None,
    ) -> Trajectory:
        """跑完一条轨迹：LLM → 解析工具调用 → 执行工具 → 回填上下文，直到给出答案或轮数用尽。"""
        limit = max_turns if max_turns is not None else self.max_turns
        trajectory = Trajectory(prompt=prompt)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        start = time.perf_counter()

        def emit(event: str, **extra: Any) -> None:
            if on_event is None:
                return
            try:
                on_event(
                    {
                        "ts": time.time(),
                        "event": event,
                        "slot_id": slot_id,
                        "query_id": query_id,
                        "prompt": prompt[:140],
                        **extra,
                    }
                )
            except Exception:
                pass

        emit("dispatch", phase="llm_infer", turn=1)
        empty_nudges = 0
        try:
            for turn in range(1, limit + 1):
                trajectory.turns = turn
                emit("llm_start", phase="llm_infer", turn=turn)
                t_llm = time.perf_counter()
                raw_reply = await self.llm(messages)
                llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)
                reply, reasoning = _unpack_llm_reply(raw_reply)
                trajectory.reasoning_contents.append(reasoning)

                parsed = self.tool_parser(reply)
                if parsed is None:  # 没有工具调用
                    if not reply.strip() and empty_nudges < 2 and turn < limit:
                        empty_nudges += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Your previous response had no output text because reasoning hit the token limit. "
                                    "Keep thinking concise and immediately output either a single tool-call JSON "
                                    "or your concise one-line final answer."
                                ),
                            }
                        )
                        emit(
                            "llm_done",
                            phase="llm_infer",
                            turn=turn,
                            llm_ms=llm_ms,
                            action="empty_retry",
                            reasoning_chars=len(reasoning or ""),
                            reasoning_preview=(reasoning or "")[-220:],
                            answer_preview="",
                        )
                        continue
                    messages.append({"role": "assistant", "content": reply})
                    trajectory.final_answer = reply.strip()
                    trajectory.final_reasoning = reasoning
                    emit(
                        "llm_done",
                        phase="done",
                        turn=turn,
                        llm_ms=llm_ms,
                        action="answer",
                        reasoning_chars=len(reasoning or ""),
                        reasoning_preview=(reasoning or "")[-220:],
                        answer_preview=trajectory.final_answer[:120],
                    )
                    break

                messages.append({"role": "assistant", "content": reply})

                name, arguments = parsed
                tool_arg = str(arguments.get("query") or arguments.get("docid") or arguments)[:160]
                emit(
                    "tool_start",
                    phase="retrieve" if name == "search" else ("browse" if name == "browse" else "tool"),
                    turn=turn,
                    llm_ms=llm_ms,
                    action=name,
                    tool_name=name,
                    tool_arg=tool_arg,
                    reasoning_chars=len(reasoning or ""),
                    reasoning_preview=(reasoning or "")[-220:],
                )
                t_tool = time.perf_counter()
                call = await self._call_tool(name, arguments, reasoning_content=reasoning)
                tool_ms = round((time.perf_counter() - t_tool) * 1000, 1)
                trajectory.tool_calls.append(call)
                messages.append({"role": "tool", "name": name, "content": call.result})
                emit(
                    "tool_done",
                    phase="llm_infer",
                    turn=turn,
                    tool_name=name,
                    tool_arg=tool_arg,
                    tool_ms=tool_ms,
                    n_docs=len(call.documents),
                    top_docs=call.documents[:5],
                )
        except Exception as exc:  # 保留已完成的部分轨迹，错误只落在本条上
            trajectory.error = f"{type(exc).__name__}: {exc}"
        finally:
            trajectory.elapsed = time.perf_counter() - start
            emit(
                "done",
                phase="idle",
                turns=trajectory.turns,
                n_search=sum(1 for c in trajectory.tool_calls if c.name == "search"),
                n_browse=sum(1 for c in trajectory.tool_calls if c.name == "browse"),
                elapsed=round(trajectory.elapsed, 2),
                error=trajectory.error,
                final_answer=(trajectory.final_answer or "")[:120],
            )
        return trajectory

    async def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        reasoning_content: Optional[str] = None,
    ) -> ToolCall:
        """同步工具放进线程池执行，异常转成工具结果回给模型。"""
        tool = self.tools.get(name)
        if tool is None:
            return ToolCall(
                name, arguments, f"error: unknown tool '{name}'", reasoning_content=reasoning_content
            )

        # 模型常会多给参数（比如 max_results），按签名过滤掉，别让整次调用白跑
        try:
            sig = inspect.signature(tool)
            accepts_kwargs = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
            if not accepts_kwargs:
                allowed = {
                    p.name
                    for p in sig.parameters.values()
                    if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                }
                arguments = {k: v for k, v in arguments.items() if k in allowed}
        except (TypeError, ValueError):
            pass

        try:
            raw = await asyncio.to_thread(tool, **arguments)
        except Exception as exc:
            return ToolCall(
                name,
                arguments,
                f"error: {type(exc).__name__}: {exc}",
                reasoning_content=reasoning_content,
            )

        if isinstance(raw, dict):  # 约定：{"text": ..., "documents": [...]}
            text = str(raw.get("text", ""))
            documents = [str(doc) for doc in raw.get("documents") or []]
        else:
            text = str(raw)
            documents = []
        return ToolCall(name, arguments, text, documents, reasoning_content=reasoning_content)


class AgentWorker:
    """批量跑 prompt：每个 prompt 一个 task，Semaphore 限流，单条失败不拖垮整批。"""

    def __init__(
        self,
        llm: LLMClient,
        tools: Optional[dict[str, ToolFn]] = None,
        max_concurrency: int = 8,
        max_turns: int = 6,
        system_prompt: Optional[str] = None,
        tool_parser: Optional[Callable[[str], Optional[tuple[str, dict[str, Any]]]]] = None,
    ) -> None:
        self.max_concurrency = max_concurrency
        self.agent = ToolAgentLoop(
            llm=llm,
            tools=tools,
            max_turns=max_turns,
            system_prompt=system_prompt,
            tool_parser=tool_parser,
        )

    async def run_batch(
        self,
        prompts: list[str],
        *,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
        query_ids: Optional[list[str]] = None,
    ) -> list[Trajectory]:
        """并发跑一批 prompt，返回与 prompts 顺序一致的轨迹列表，并为并发槽位分配稳定 slot_id。"""
        slot_queue: asyncio.Queue[int] = asyncio.Queue()
        for sid in range(max(1, self.max_concurrency)):
            slot_queue.put_nowait(sid)

        async def run_one(idx: int, prompt: str) -> Trajectory:
            slot_id = await slot_queue.get()
            qid = query_ids[idx] if query_ids and idx < len(query_ids) else str(idx)
            try:
                return await self.agent.run(
                    prompt, on_event=on_event, query_id=qid, slot_id=slot_id
                )
            except Exception as exc:  # 兜底：run 内部已自己记录错误
                logger.exception("trajectory failed: %s", prompt[:50])
                return Trajectory(prompt=prompt, error=f"{type(exc).__name__}: {exc}")
            finally:
                slot_queue.put_nowait(slot_id)

        tasks = [asyncio.create_task(run_one(i, prompt)) for i, prompt in enumerate(prompts)]
        return await asyncio.gather(*tasks)


class MockLLM:
    """假客户端：按 assistant 轮数依次发出检索调用，检索完给出最终答案。"""

    def __init__(
        self,
        queries: Optional[list[str]] = None,
        answer: str = "mock final answer",
    ) -> None:
        self.queries = list(queries or ["mock query"])
        self.answer = answer

    async def __call__(self, messages: list[dict[str, Any]]) -> str:
        await asyncio.sleep(0)  # 占位，保持真实客户端的 await 语义
        used = sum(1 for message in messages if message["role"] == "assistant")
        if used < len(self.queries):
            return json.dumps(
                {"tool": "search", "arguments": {"query": self.queries[used]}},
                ensure_ascii=False,
            )
        return self.answer


async def _smoke() -> None:
    def fake_search(query: str, top_k: int = 2) -> dict[str, Any]:
        time.sleep(0.01)  # 模拟同步阻塞的检索
        documents = [f"doc{i}:{query}" for i in range(1, top_k + 1)]
        return {"text": " / ".join(documents), "documents": documents}

    mock = MockLLM(queries=["agentic search", "query adapter"], answer="最终答案：query 侧适配")

    async def llm(messages: list[dict[str, Any]]) -> str:
        if "崩溃" in messages[1]["content"]:
            raise RuntimeError("fake llm failure")
        return await mock(messages)

    worker = AgentWorker(llm=llm, tools={"search": fake_search}, max_concurrency=2, max_turns=4)
    prompts = ["agentic search 是什么？", "这条会崩溃", "为什么要冻结文档侧？"]
    trajectories = await worker.run_batch(prompts)

    for trajectory in trajectories:
        print(
            f"prompt={trajectory.prompt!r} turns={trajectory.turns} "
            f"tool_calls={len(trajectory.tool_calls)} docs={len(trajectory.documents)} "
            f"error={trajectory.error} elapsed={trajectory.elapsed:.3f}s"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_smoke())
