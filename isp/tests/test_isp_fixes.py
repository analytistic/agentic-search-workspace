import json
import os
import tempfile
import unittest
from unittest.mock import patch

from isp.agentworker import (
    LLMResponse,
    MockLLM,
    ToolAgentLoop,
    ToolCall,
    Trajectory,
    _parse_tool_call,
)
from isp.eval import build_llm, build_records, load_existing_records
from isp.training import (
    apply_length_weights,
    collect_samples,
    filter_samples_by_reasoning,
    samples_from_eval,
    save_samples,
    trajectory_as_dict,
)


class ParseToolCallTests(unittest.TestCase):
    def test_strict_json_and_dsml(self):
        self.assertEqual(
            _parse_tool_call('{"tool": "search", "arguments": {"query": "bell labs 1947"}}'),
            ("search", {"query": "bell labs 1947"}),
        )
        self.assertEqual(
            _parse_tool_call('{"tool": "browse", "arguments": {"docid": "doc-42"}}'),
            ("browse", {"docid": "doc-42"}),
        )
        dsml = (
            '<｜DSML｜invoke name="search">'
            '<｜DSML｜parameter name="query" string="true">quantum dot</｜DSML｜parameter>'
            "</｜DSML｜invoke>"
        )
        self.assertEqual(_parse_tool_call(dsml), ("search", {"query": "quantum dot"}))

    def test_unescaped_double_quotes_in_query(self):
        cases = [
            (
                '{"tool": "search", "arguments": {"query": "who directed "The Godfather" 1972"}}',
                ("search", {"query": 'who directed "The Godfather" 1972'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "6" pipe diameter"}}',
                ("search", {"query": '6" pipe diameter'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "film "Titanic", 1997 director"}}',
                ("search", {"query": 'film "Titanic", 1997 director'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "book "Title": 1990"}}',
                ("search", {"query": 'book "Title": 1990'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "code "x"} extra"}}',
                ("search", {"query": 'code "x"} extra'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "film "Titanic", 1997", "top_k": 5}}',
                ("search", {"query": 'film "Titanic", 1997', "top_k": 5}),
            ),
            (
                r'{"tool": "search", "arguments": {"query": "he said \"hi\" and "bye""}}',
                ("search", {"query": 'he said "hi" and "bye"'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "say "hi", "bye" now"}}',
                ("search", {"query": 'say "hi", "bye" now'}),
            ),
            (
                '```json\n{"tool": "search", "arguments": {"query": "phrase "exact match""}}\n```',
                ("search", {"query": 'phrase "exact match"'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "line1\n"quoted" line2"}}<|DSML|>',
                ("search", {"query": 'line1\n"quoted" line2'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "missing outer "brace" end"}',
                ("search", {"query": 'missing outer "brace" end'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "missing "brace" with arg", "top_k": 5}',
                ("search", {"query": 'missing "brace" with arg', "top_k": 5}),
            ),
            (
                '{"arguments": {"query": "who directed "The Godfather""}, "tool": "search"}',
                ("search", {"query": 'who directed "The Godfather"'}),
            ),
            (
                '{"tool": "search", "arguments": {"query": "set {"a", "b"} math"}}',
                ("search", {"query": 'set {"a", "b"} math'}),
            ),
            (
                'Note: {"foo": 1}\n{"tool": "search", "arguments": {"query": "after "other" json"}}',
                ("search", {"query": 'after "other" json'}),
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_parse_tool_call(raw), expected)

    def test_final_answers_not_misclassified(self):
        for text in [
            "",
            "The Godfather",
            'The film is "The Godfather" (1972).',
            '{"answer": "The Godfather"}',
            '{"note": "he said "tool" in passing"}',
        ]:
            with self.subTest(text=text):
                self.assertIsNone(_parse_tool_call(text))


class ReasoningContentTests(unittest.IsolatedAsyncioTestCase):
    async def test_loop_records_reasoning_for_tools_and_final_answer(self):
        replies = [
            LLMResponse(
                content='{"tool": "search", "arguments": {"query": "film "Godfather" director"}}',
                reasoning_content="Need to search director.",
            ),
            LLMResponse(
                content='{"tool": "browse", "arguments": {"docid": "d1"}}',
                reasoning_content="Doc d1 looks relevant, opening it.",
            ),
            LLMResponse(
                content="Francis Ford Coppola",
                reasoning_content="Doc d1 confirms Francis Ford Coppola.",
            ),
        ]
        seen_messages: list[list[dict]] = []

        async def fake_llm(messages):
            seen_messages.append([dict(m) for m in messages])
            return replies[len(seen_messages) - 1]

        def fake_search(query: str):
            return {"text": f"[d1] {query}", "documents": ["d1", "d2"]}

        def fake_browse(docid: str):
            return {"text": "Directed by Francis Ford Coppola.", "documents": [docid]}

        loop = ToolAgentLoop(llm=fake_llm, tools={"search": fake_search, "browse": fake_browse})
        traj = await loop.run("Who directed The Godfather?")

        self.assertIsNone(traj.error)
        self.assertEqual(traj.turns, 3)
        self.assertEqual(traj.final_answer, "Francis Ford Coppola")
        self.assertEqual(traj.final_reasoning, "Doc d1 confirms Francis Ford Coppola.")
        self.assertEqual(
            traj.reasoning_contents,
            [
                "Need to search director.",
                "Doc d1 looks relevant, opening it.",
                "Doc d1 confirms Francis Ford Coppola.",
            ],
        )
        self.assertEqual(len(traj.tool_calls), 2)
        self.assertEqual(traj.tool_calls[0].arguments["query"], 'film "Godfather" director')
        self.assertEqual(traj.tool_calls[0].reasoning_content, "Need to search director.")
        self.assertEqual(traj.tool_calls[1].reasoning_content, "Doc d1 looks relevant, opening it.")
        # Assistant messages passed back to the API must only carry visible content.
        self.assertEqual(
            seen_messages[1][2],
            {
                "role": "assistant",
                "content": '{"tool": "search", "arguments": {"query": "film "Godfather" director"}}',
            },
        )

        # Eval record and trajectory_as_dict both preserve reasoning_content.
        recs = build_records(
            [{"query_id": "q1", "query": "Who directed The Godfather?", "answer": "Francis Ford Coppola"}],
            [traj],
        )
        self.assertEqual(recs[0]["final_reasoning"], "Doc d1 confirms Francis Ford Coppola.")
        self.assertEqual(len(recs[0]["reasoning_contents"]), 3)
        self.assertEqual(recs[0]["tool_calls"][0]["reasoning_content"], "Need to search director.")

        as_dict = trajectory_as_dict(traj)
        self.assertEqual(as_dict["final_reasoning"], "Doc d1 confirms Francis Ford Coppola.")
        self.assertEqual(as_dict["tool_calls"][1]["reasoning_content"], "Doc d1 looks relevant, opening it.")

    async def test_plain_str_llm_still_supported(self):
        def fake_search(query: str):
            return {"text": "[d1] snippet", "documents": ["d1"]}

        loop = ToolAgentLoop(llm=MockLLM(queries=["q1"], answer="42"), tools={"search": fake_search})
        traj = await loop.run("prompt")
        self.assertEqual(traj.final_answer, "42")
        self.assertIsNone(traj.final_reasoning)
        self.assertEqual(traj.reasoning_contents, [None, None])
        self.assertIsNone(traj.tool_calls[0].reasoning_content)

    async def test_build_llm_extracts_reasoning_content(self):
        class FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": '{"tool": "search", "arguments": {"query": "abc"}}',
                                "reasoning_content": "thinking tokens here",
                            }
                        }
                    ]
                }

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, *args, **kwargs):
                return FakeResp()

        llm = build_llm(
            {
                "kind": "openai",
                "base_url": "https://example.invalid/v1",
                "model": "hy4",
                "api_key": "dummy",
                "max_tokens": 4096,
            }
        )
        with patch("httpx.AsyncClient", FakeAsyncClient):
            out = await llm([{"role": "user", "content": "hi"}])

        self.assertIsInstance(out, LLMResponse)
        self.assertEqual(out.content, '{"tool": "search", "arguments": {"query": "abc"}}')
        self.assertEqual(out.reasoning_content, "thinking tokens here")


class CollectSamplesTests(unittest.TestCase):
    def test_aggregates_consecutive_browses_per_search_group(self):
        traj = Trajectory(
            prompt="multi-hop question",
            final_answer="ans",
            tool_calls=[
                ToolCall("search", {"query": "q1"}, "", ["d1", "d2", "d3", "d4", "d5"]),
                ToolCall("browse", {"docid": "d2"}, "", ["d2"]),
                ToolCall("browse", {"docid": "d4"}, "", ["d4"]),
                ToolCall("browse", {"docid": "d2"}, "", ["d2"]),  # duplicate browse
                ToolCall("search", {"query": "q_unbrowsed"}, "", ["d10", "d11"]),
                ToolCall("search", {"query": "q2"}, "", ["d6", "d7", "d8"]),
                ToolCall("browse", {"docid": "d999"}, "", ["d999"]),  # not in q2 recalled
                ToolCall("browse", {"docid": "d7"}, "", ["d7"]),
            ],
        )
        samples = collect_samples([traj])
        self.assertEqual(len(samples), 3)

        # Group 1: both d2 and d4 are positives; neither appears in negatives.
        s0, s1, s2 = samples
        self.assertEqual(s0.query, "q1")
        self.assertEqual(s0.turn, 0)
        self.assertEqual(s0.positive, "d2")
        self.assertEqual(s0.positives, ["d2", "d4"])
        self.assertEqual(s0.negatives, ["d1", "d3", "d5"])

        self.assertEqual(s1.query, "q1")
        self.assertEqual(s1.turn, 0)
        self.assertEqual(s1.positive, "d4")
        self.assertEqual(s1.positives, ["d2", "d4"])
        self.assertEqual(s1.negatives, ["d1", "d3", "d5"])

        # Group 2 (q_unbrowsed) skipped; Group 3 ignores out-of-recalled d999 and keeps d7.
        self.assertEqual(s2.query, "q2")
        self.assertEqual(s2.turn, 5)
        self.assertEqual(s2.positive, "d7")
        self.assertEqual(s2.positives, ["d7"])
        self.assertEqual(s2.negatives, ["d6", "d8"])

    def test_samples_from_eval_and_save_samples_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            traj_path = os.path.join(tmp, "trajectories.jsonl")
            rec = {
                "query_id": "1",
                "query": "prompt",
                "pred": "ans",
                "final_reasoning": "final r",
                "reasoning_contents": ["r0", "r1", "r2", "final r"],
                "tool_calls": [
                    {"name": "search", "arguments": {"query": "q1"}, "documents": ["a", "b", "c"], "reasoning_content": "r0"},
                    {"name": "browse", "arguments": {"docid": "a"}, "documents": ["a"], "reasoning_content": "r1"},
                    {"name": "browse", "arguments": {"docid": "c"}, "documents": ["c"], "reasoning_content": "r2"},
                ],
            }
            with open(traj_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            samples = samples_from_eval(traj_path)
            self.assertEqual([s.positive for s in samples], ["a", "c"])
            self.assertEqual(samples[0].negatives, ["b"])
            self.assertEqual(samples[1].negatives, ["b"])
            self.assertEqual(samples[0].positives, ["a", "c"])

            samples_path = os.path.join(tmp, "samples.jsonl")
            save_samples(samples, samples_path)
            with open(samples_path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["positives"], ["a", "c"])
            self.assertEqual(rows[0]["negatives"], ["b"])
            self.assertEqual(rows[0]["post_browse_reasoning"], "r2")
            self.assertEqual(rows[1]["post_browse_reasoning"], "final r")

    def test_post_browse_reasoning_filter_and_length_weights(self):
        traj = Trajectory(
            prompt="q",
            final_answer="ans",
            final_reasoning="very detailed synthesis confirming doc d4 answers every single constraint in the question",
            reasoning_contents=["search thought", "open d2", "short", "very detailed synthesis confirming doc d4 answers every single constraint in the question"],
            tool_calls=[
                ToolCall("search", {"query": "q1"}, "", ["d1", "d2", "d3", "d4"], reasoning_content="search thought"),
                ToolCall("browse", {"docid": "d2"}, "", ["d2"], reasoning_content="open d2"),
                ToolCall("browse", {"docid": "d4"}, "", ["d4"], reasoning_content="short"),
            ],
        )
        samples = collect_samples([traj])
        self.assertEqual(samples[0].post_browse_reasoning, "short")
        self.assertTrue(samples[1].post_browse_reasoning.startswith("very detailed"))

        weighted = apply_length_weights(samples, min_weight=0.5, max_weight=2.0)
        self.assertAlmostEqual(weighted[0].weight, 0.5)
        self.assertAlmostEqual(weighted[1].weight, 2.0)

        filtered = filter_samples_by_reasoning(weighted, min_chars=20)
        self.assertEqual([s.positive for s in filtered], ["d4"])

    def test_resume_loader_skips_errored_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "trajectories.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"query_id": "1", "error": None, "em": True}) + "\n")
                f.write(json.dumps({"query_id": "2", "error": "RuntimeError: timeout", "em": False}) + "\n")
            done = load_existing_records(tmp)
            self.assertEqual(list(done.keys()), ["1"])

    def test_last_token_pool_left_and_right_padding(self):
        import torch
        from isp.retriever import last_token_pool

        hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
        left_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        pooled_left = last_token_pool(hidden, left_mask)
        self.assertTrue(torch.equal(pooled_left[0], hidden[0, 4]))
        self.assertTrue(torch.equal(pooled_left[1], hidden[1, 4]))

        right_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        pooled_right = last_token_pool(hidden, right_mask)
        self.assertTrue(torch.equal(pooled_right[0], hidden[0, 2]))
        self.assertTrue(torch.equal(pooled_right[1], hidden[1, 4]))

    def test_slot_telemetry_and_dashboard_api(self):
        import asyncio
        from fastapi.testclient import TestClient
        from isp.agentworker import AgentWorker
        from isp.dashboard import create_dashboard_app

        async def fake_llm(messages):
            if any(m["role"] == "tool" for m in messages):
                return LLMResponse(content="final ans", reasoning_content="done reasoning")
            return LLMResponse(
                content='{"tool": "search", "arguments": {"query": "test q"}}',
                reasoning_content="need search",
            )

        def fake_search(query: str):
            return ToolResult(text="doc text", documents=["d1", "d2"])

        events = []
        worker = AgentWorker(llm=fake_llm, tools={"search": fake_search}, max_concurrency=2, max_turns=4)
        trajs = asyncio.run(
            worker.run_batch(
                ["q1", "q2", "q3"],
                on_event=events.append,
                query_ids=["101", "102", "103"],
            )
        )
        self.assertEqual(len(trajs), 3)
        self.assertTrue(all(ev["slot_id"] in (0, 1) for ev in events))
        kinds = {ev["event"] for ev in events}
        self.assertTrue({"dispatch", "llm_start", "tool_start", "tool_done", "llm_done", "done"}.issubset(kinds))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "demo_run")
            live_dir = os.path.join(run_dir, "live")
            os.makedirs(live_dir)
            with open(os.path.join(live_dir, "dispatch.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "running", "batch": 1, "n_batches": 2, "total_queries": 10, "workers": 1, "concurrency_per_worker": 2, "total_slots": 2}, f)
            with open(os.path.join(live_dir, "worker_0.json"), "w", encoding="utf-8") as f:
                json.dump({"worker_id": 0, "pid": 12345, "slots": {"0": {"slot_id": 0, "phase": "llm_infer", "query_id": "101"}, "1": {"slot_id": 1, "phase": "retrieve", "query_id": "102"}}}, f)
            with open(os.path.join(run_dir, "trajectories.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"query_id": "101", "query": "q1", "gold": "a", "pred": "a", "em": True, "contains_gold": True, "turns": 2, "n_search": 1, "n_browse": 0, "elapsed": 1.2, "tool_calls": [], "reasoning_contents": ["r1"]}) + "\n")

            app = create_dashboard_app(tmp, os.path.join(tmp, "missing.log"))
            client = TestClient(app)
            self.assertEqual(client.get("/").status_code, 200)
            ov = client.get("/api/overview?run=demo_run").json()
            self.assertEqual(ov["telemetry_mode"], "live_slots")
            self.assertEqual(len(ov["slots"]), 2)
            self.assertEqual(ov["metrics"]["em"], 1.0)
            tr = client.get("/api/trajectory?run=demo_run&qid=101").json()
            self.assertTrue(tr["found"])
            self.assertEqual(tr["record"]["pred"], "a")

    def test_empty_reply_nudge_and_strict_max_turns(self):
        import asyncio
        from isp.agentworker import ToolAgentLoop

        calls = {"n": 0}

        async def flaky_empty_llm(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return LLMResponse(content="", reasoning_content="truncated thinking")
            return LLMResponse(content="recovered answer", reasoning_content="concise")

        loop = ToolAgentLoop(llm=flaky_empty_llm, tools={}, max_turns=5)
        traj = asyncio.run(loop.run("question"))
        self.assertEqual(traj.final_answer, "recovered answer")
        self.assertEqual(traj.turns, 2)

        async def always_search_llm(messages):
            return LLMResponse(content='{"tool": "search", "arguments": {"query": "loop"}}', reasoning_content="searching")

        loop2 = ToolAgentLoop(llm=always_search_llm, tools={"search": lambda query: ToolResult(text="x", documents=["d1"])}, max_turns=3)
        traj2 = asyncio.run(loop2.run("question"))
        self.assertEqual(traj2.turns, 3)
        self.assertIsNone(traj2.final_answer)

    def test_dashboard_create_and_delete_run(self):
        from fastapi.testclient import TestClient
        from isp.dashboard import create_dashboard_app

        with tempfile.TemporaryDirectory() as tmp:
            app = create_dashboard_app(tmp, os.path.join(tmp, "missing.log"))
            client = TestClient(app)

            # 创建实验（不实际拉起子进程）
            r = client.post(
                "/api/runs",
                json={"name": "exp_16k_test", "max_tokens": 16384, "rpm": 120, "launch": False},
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn("exp_16k_test", r.json()["runs"])
            run_dir = os.path.join(tmp, "exp_16k_test")
            self.assertTrue(os.path.isdir(run_dir))

            # 同名重复创建应拒绝 (409)
            r_dup = client.post("/api/runs", json={"name": "exp_16k_test", "launch": False})
            self.assertEqual(r_dup.status_code, 409)

            # 非法名称 / 路径穿越应拒绝 (400)
            self.assertEqual(client.post("/api/runs", json={"name": "../escape", "launch": False}).status_code, 400)
            self.assertEqual(client.delete("/api/runs/..%2Fescape").status_code, 400)

            # 删除应彻底删除整个目录
            r_del = client.delete("/api/runs/exp_16k_test")
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["deleted"], "exp_16k_test")
            self.assertFalse(os.path.exists(run_dir))
            self.assertEqual(r_del.json()["runs"], [])

    def test_rate_monitor_and_live_rpm_control(self):
        import time
        from fastapi.testclient import TestClient
        from isp.dashboard import create_dashboard_app

        with tempfile.TemporaryDirectory() as tmp:
            app = create_dashboard_app(tmp, os.path.join(tmp, "missing.log"))
            client = TestClient(app)

            r = client.post("/api/runs", json={"name": "exp_rpm", "rpm": 120, "launch": False})
            self.assertEqual(r.status_code, 200)

            live_dir = os.path.join(tmp, "exp_rpm", "live")
            now = time.time()
            # 写入 2 条 30 分钟内的 429 和 1 条 40 分钟前的旧 429（应被过滤）
            with open(os.path.join(live_dir, "rate_events.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"ts": now - 2400, "type": "429", "worker_id": 0, "delay": 4.0, "rpm": 120}) + "\n")
                f.write(json.dumps({"ts": now - 600, "type": "429", "worker_id": 1, "delay": 5.2, "rpm": 120}) + "\n")
                f.write(json.dumps({"ts": now - 120, "type": "429", "worker_id": 2, "delay": 6.1, "rpm": 150}) + "\n")

            # 通过前端 RPM 滚轮接口动态修改 RPM
            r_rpm = client.post("/api/runs/exp_rpm/rpm", json={"rpm": 145})
            self.assertEqual(r_rpm.status_code, 200)
            self.assertEqual(r_rpm.json()["rpm"], 145.0)
            with open(os.path.join(live_dir, "control.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["rpm"], 145.0)

            ov = client.get("/api/overview?run=exp_rpm").json()
            rm = ov["rate_monitor"]
            self.assertEqual(rm["target_rpm"], 145.0)
            self.assertEqual(rm["total_429_30m"], 2)
            self.assertEqual(rm["max_429_30m"], 2)
            self.assertEqual(len(rm["points_429"]), 2)
            self.assertEqual(len(rm["rpm_changes"]), 1)

            # 热切换 LLM 与 Harness，且不覆盖已有 rpm
            r_rt = client.post(
                "/api/runs/exp_rpm/runtime",
                json={"llm_model": "deepseek-reasoner", "harness": "deepseek"},
            )
            self.assertEqual(r_rt.status_code, 200)
            self.assertEqual(r_rt.json()["llm_model"], "deepseek-reasoner")
            self.assertEqual(r_rt.json()["harness"], "deepseek")
            with open(os.path.join(live_dir, "control.json"), encoding="utf-8") as f:
                ctrl = json.load(f)
                self.assertEqual(ctrl["rpm"], 145.0)
                self.assertEqual(ctrl["llm_model"], "deepseek-reasoner")
                self.assertEqual(ctrl["harness"], "deepseek")

            ov2 = client.get("/api/overview?run=exp_rpm").json()
            self.assertEqual(ov2["llm_model"], "deepseek-reasoner")
            self.assertEqual(ov2["harness"], "deepseek")

    def test_hunyuan_and_deepseek_harnesses(self):
        from isp.harness import parse_tool_call, extract_openai_message

        # 实测 hy4-flash 的 5 种原生 XML / 半混合变体
        samples = [
            (
                'I will search.<tool_calls:6124c78e><tool_call:6124c78e>search'
                '<arg_key:6124c78e>arguments</arg_key:6124c78e>'
                '<arg_value:6124c78e>{"query": "publishing group 2010"}</arg_value:6124c78e></tool_call:6124c78e>',
                "search",
                "publishing group 2010",
            ),
            (
                'Starting.<tool_calls:6124c78e><tool_call:6124c78e>search'
                '<arg_key:6124c78e>arguments</arg_key:6124c78e>'
                '<arg_value:6124c78e>{"query": "mistaken for a shaman 1915"}</think:6124c78e>',
                "search",
                "mistaken for a shaman 1915",
            ),
            (
                'Start.<tool_calls:6124c78e><tool_call:6124c78e>search'
                '<arg_key:6124c78e>arguments":{"query":"2022 plant sample collection trip"}}',
                "search",
                "2022 plant sample collection trip",
            ),
            (
                'Start.<tool_calls:6124c78e><tool_call:6124c78e>search", '
                '"arguments": {"query": "semi-autobiographical novel"}}',
                "search",
                "semi-autobiographical novel",
            ),
            (
                '<tool_call:a1b2c3d4>browse<arg_key:a1b2c3d4>docid</arg_key:a1b2c3d4>'
                '<arg_value:a1b2c3d4>12345</arg_value:a1b2c3d4></tool_call:a1b2c3d4>',
                "browse",
                12345,
            ),
        ]
        for raw, exp_tool, exp_val in samples:
            for h in ("auto", "hy"):
                parsed = parse_tool_call(raw, harness=h)
                self.assertIsNotNone(parsed, msg=f"failed on harness={h}: {raw[:60]}")
                self.assertEqual(parsed[0], exp_tool)
                val = parsed[1].get("query") if exp_tool == "search" else parsed[1].get("docid")
                self.assertEqual(val, exp_val)

        # DeepSeek harness 认 DSML，但普通最终答案仍返回 None
        dsml = '<｜DSML｜invoke name="search"><｜DSML｜parameter name="query">alpha beta</｜DSML｜parameter></｜DSML｜invoke>'
        self.assertEqual(parse_tool_call(dsml, harness="deepseek"), ("search", {"query": "alpha beta"}))
        self.assertIsNone(parse_tool_call("Queen Arwa University", harness="hy"))
        self.assertIsNone(parse_tool_call("Queen Arwa University", harness="deepseek"))

        # 内嵌 <think> 提取兼容
        content, reasoning = extract_openai_message({"content": "<think>step 1</think>Final Answer"})
        self.assertEqual(content, "Final Answer")
        self.assertEqual(reasoning, "step 1")

    def test_config_api_and_provider_routing(self):
        from fastapi.testclient import TestClient
        from isp.dashboard import create_dashboard_app
        from isp.envfile import read_env_dict, resolve_provider_credentials

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = os.path.join(tmp, "runs")
            os.makedirs(runs_dir)
            env_file = os.path.join(tmp, ".env")
            with open(env_file, "w", encoding="utf-8") as f:
                f.write("ISP_CORPUS_PATH=data/corpus\nISP_LLM_API_KEY=sk-hy-secret-9999\n")

            app = create_dashboard_app(runs_dir, os.path.join(runs_dir, "missing.log"))
            client = TestClient(app)

            # GET 脱敏，不泄露明文 key
            c0 = client.get("/api/config").json()
            self.assertTrue(c0["hy"]["has_api_key"])
            self.assertEqual(c0["hy"]["api_key_masked"], "••••9999")
            self.assertNotIn("sk-hy-secret-9999", json.dumps(c0))

            # POST 保存 DeepSeek 独立配置，且保留原有键
            r = client.post(
                "/api/config",
                json={
                    "hy": {"base_url": "https://hy.example/v1", "model": "hy4-flash"},
                    "deepseek": {
                        "base_url": "https://api.deepseek.com/v1",
                        "model": "deepseek-reasoner",
                        "api_key": "sk-ds-secret-1234",
                    },
                    "max_tokens": 16384,
                    "rpm": 130,
                    "harness": "auto",
                },
            )
            self.assertEqual(r.status_code, 200)
            cfg = r.json()["config"]
            self.assertEqual(cfg["deepseek"]["api_key_masked"], "••••1234")
            self.assertNotIn("sk-ds-secret-1234", json.dumps(cfg))

            emap = read_env_dict(env_file)
            self.assertEqual(emap["ISP_CORPUS_PATH"], "data/corpus")
            self.assertEqual(emap["ISP_LLM_API_KEY"], "sk-hy-secret-9999")
            self.assertEqual(emap["ISP_DEEPSEEK_API_KEY"], "sk-ds-secret-1234")

            # 多厂商凭证自动路由
            self.assertEqual(
                resolve_provider_credentials("hy4-flash", "auto", emap),
                ("hy", "https://hy.example/v1", "sk-hy-secret-9999"),
            )
            self.assertEqual(
                resolve_provider_credentials("deepseek-reasoner", "auto", emap),
                ("deepseek", "https://api.deepseek.com/v1", "sk-ds-secret-1234"),
            )

    def test_dashboard_stale_running_status_falls_back_to_idle(self):
        import time
        from fastapi.testclient import TestClient
        from isp.dashboard import create_dashboard_app

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "killed_run")
            live_dir = os.path.join(run_dir, "live")
            os.makedirs(live_dir)
            with open(os.path.join(live_dir, "dispatch.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "status": "running",
                        "batch": 1,
                        "n_batches": 2,
                        "total_queries": 10,
                        "updated_at": time.time() - 120.0,
                    },
                    f,
                )
            with open(os.path.join(live_dir, "worker_0.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "worker_id": 0,
                        "pid": 999999,
                        "slots": {
                            "0": {"slot_id": 0, "phase": "llm_infer", "query_id": "101"},
                            "1": {"slot_id": 1, "phase": "retrieve", "query_id": "102"},
                        },
                    },
                    f,
                )

            app = create_dashboard_app(tmp, os.path.join(tmp, "missing.log"))
            client = TestClient(app)
            ov = client.get("/api/overview?run=killed_run").json()
            self.assertEqual(ov["status"], "idle")
            self.assertEqual(ov["dispatch"]["status"], "stopped")
            self.assertTrue(all(s["phase"] == "idle" for s in ov["slots"]))

            # When a worker PID is actually alive, status stays running and slot phases stay active
            with open(os.path.join(live_dir, "worker_0.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "worker_id": 0,
                        "pid": os.getpid(),
                        "slots": {
                            "0": {"slot_id": 0, "phase": "llm_infer", "query_id": "101"},
                        },
                    },
                    f,
                )
            ov_live = client.get("/api/overview?run=killed_run").json()
            self.assertEqual(ov_live["status"], "running")
            self.assertEqual(ov_live["slots"][0]["phase"], "llm_infer")


class LratDataAndAdapterTests(unittest.TestCase):
    def test_lrat_satisfaction_groups_and_eq3_weights(self):
        from isp.lrat_data import (
            compute_lrat_reweight_rates,
            extract_lrat_records,
            make_stratified_folds,
            parse_judge_verdict,
        )

        self.assertEqual(parse_judge_verdict("RELEVANT"), "RELEVANT")
        self.assertEqual(parse_judge_verdict("NOT_RELEVANT\nBecause off-topic."), "NOT_RELEVANT")
        self.assertEqual(parse_judge_verdict("`RELEVANT`"), "RELEVANT")

        rec = {
            "query_id": "10",
            "query": "who invented X",
            "pred": "Alice",
            "em": True,
            "contains_gold": True,
            "turns": 6,
            "error": None,
            "reasoning_contents": [
                "s1",
                "b1",
                "d1 is completely irrelevant off-topic",  # post-browse for call 1 (d1)
                "b2",
                "d5 gives the exact answer Alice and details",  # post-browse for call 3 (d5)
                "s3",
            ],
            "tool_calls": [
                {"name": "search", "arguments": {"query": "q1"}, "documents": ["d1", "d2", "d3"]},
                {"name": "browse", "arguments": {"docid": "d1"}, "documents": ["d1"]},
                {"name": "search", "arguments": {"query": "q2"}, "documents": ["d4", "d5", "d6"]},
                {"name": "browse", "arguments": {"docid": "d5"}, "documents": ["d5"]},
                {"name": "search", "arguments": {"query": "q3"}, "documents": ["d7", "d8"]},
            ],
        }

        def fake_judge(rtext, qid, idx, docid):
            return "exact answer" in rtext

        rows = extract_lrat_records([rec], tokenizer=None, judge_fn=fake_judge)
        self.assertEqual(len(rows), 2)
        # First browse (d1) unsatisfied: negatives are unbrowsed d2, d3
        self.assertFalse(rows[0]["satisfied"])
        self.assertEqual(rows[0]["pos_id"], "d1")
        self.assertEqual(rows[0]["neg_id"], ["d2", "d3"])
        # Second browse (d5) satisfied: negatives prioritize prev_unsat (d1) -> newest unbrowsed (d4, d6) -> earlier unbrowsed (d2, d3)
        self.assertTrue(rows[1]["satisfied"])
        self.assertEqual(rows[1]["pos_id"], "d5")
        self.assertEqual(rows[1]["neg_id"], ["d1", "d4", "d6", "d2", "d3"])

        # Eq.(3) reweight_rate: mean over positive-length rows must be ~1.0 and longer reasoning gets higher weight
        weighted, meta = compute_lrat_reweight_rates(rows)
        self.assertAlmostEqual(sum(r["reweight_rate"] for r in weighted) / len(weighted), 1.0, places=4)
        self.assertGreater(weighted[1]["reweight_rate"], weighted[0]["reweight_rate"])
        self.assertGreater(meta["half_life_tokens"], 0)

        # Stratified 5-fold split is disjoint and covers all records
        synth = [
            {"query_id": str(i), "em": (i % 3 == 0), "turns": 10 if i % 2 == 0 else 50, "pred": "x", "error": None}
            for i in range(25)
        ]
        finfo = make_stratified_folds(synth, n_folds=5, seed=2025)
        all_val = [q for fm in finfo["folds"] for q in fm["val_qids"]]
        self.assertEqual(len(all_val), 25)
        self.assertEqual(len(set(all_val)), 25)
        for fm in finfo["folds"]:
            self.assertEqual(set(fm["val_qids"]) & set(fm["train_qids"]), set())

    def test_d1_extraction_and_lora_chord_adapter(self):
        import torch
        from isp.adapter import LoRAQueryAdapter, load_adapter, save_adapter, train_adapter
        from isp.lrat_data import extract_d1_samples

        rec = {
            "query_id": "1",
            "tool_calls": [
                {"name": "search", "arguments": {"query": "q_miss1"}, "documents": ["n1", "n2", "d_other"]},
                {"name": "search", "arguments": {"query": "q_miss2"}, "documents": ["n3", "n4"]},
                {"name": "search", "arguments": {"query": "q_hit"}, "documents": ["d_pos", "n5", "d_other"]},
                {"name": "browse", "arguments": {"docid": "d_pos"}, "documents": ["d_pos"]},
                {"name": "browse", "arguments": {"docid": "d_other"}, "documents": ["d_other"]},
            ],
        }
        v_base = torch.tensor([1.0, 0.0, 0.0, 0.0])
        subq_embs = {"q_miss1": v_base, "q_miss2": v_base, "q_hit": v_base}
        samps, stats = extract_d1_samples([rec], subq_embs, cos_thresh=0.65)
        # 2 base browses (d_pos, d_other) + 2 chain for d_pos + 1 chain for d_other (d_other was in q_miss1 so only q_miss2 missed)
        self.assertEqual(stats["n_base"], 2)
        self.assertEqual(stats["n_chain"], 3)
        # -TrajFN: neither d_pos nor d_other may appear in any negative list
        for s in samps:
            self.assertNotIn("d_pos", s.negatives)
            self.assertNotIn("d_other", s.negatives)
        # d_pos chain has L=2 -> each chain sample has weight 0.5
        dpos_chain_weights = [s.weight for s in samps if s.positive == "d_pos" and s.query != "q_hit"]
        self.assertEqual(dpos_chain_weights, [0.5, 0.5])

        # LoRAQueryAdapter zero-init identity + Chord training + save/load roundtrip
        torch.manual_seed(0)
        adapter = LoRAQueryAdapter(dim=8, rank=4)
        x = torch.nn.functional.normalize(torch.randn(3, 8), p=2, dim=-1)
        self.assertTrue(torch.allclose(adapter(x), x, atol=1e-6))

        doc_bank = {f"d{i}": torch.nn.functional.normalize(torch.randn(8), p=2, dim=-1) for i in range(6)}
        q_bank = {"qa": torch.nn.functional.normalize(torch.randn(8), p=2, dim=-1), "qb": torch.nn.functional.normalize(torch.randn(8), p=2, dim=-1)}
        from isp.training import QuerySample

        train_samps = [
            QuerySample(query="qa", positive="d0", negatives=["d1", "d2"], weight=1.0),
            QuerySample(query="qb", positive="d3", negatives=["d4", "d5"], weight=0.5),
        ]
        res = train_adapter(
            train_samps,
            encode_queries=lambda qs: torch.stack([q_bank[q] for q in qs]),
            doc_vectors=lambda ds: torch.stack([doc_bank[d] for d in ds]),
            adapter=adapter,
            epochs=5,
            lr=1e-2,
            batch_size=2,
            tau=0.05,
            loss_type="chord",
        )
        self.assertEqual(res["epochs"], 5)
        self.assertLess(res["history"][-1]["loss"], res["history"][0]["loss"])

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "lora.pt")
            save_adapter(adapter, p, meta={"fold": 0})
            loaded = load_adapter(p)
            self.assertIsInstance(loaded, LoRAQueryAdapter)
            self.assertEqual(loaded.rank, 4)
            self.assertTrue(torch.allclose(loaded(x), adapter(x), atol=1e-6))

    def test_eval_query_ids_filter(self):
        from isp.eval import load_queries, load_query_ids

        with tempfile.TemporaryDirectory() as tmp:
            qpath = os.path.join(tmp, "q.jsonl")
            with open(qpath, "w", encoding="utf-8") as f:
                for i in range(5):
                    f.write(json.dumps({"query_id": str(i), "query": f"q{i}", "answer": "a"}) + "\n")
            idpath = os.path.join(tmp, "ids.json")
            with open(idpath, "w", encoding="utf-8") as f:
                json.dump(["1", "3"], f)
            qids = load_query_ids(idpath)
            rows = load_queries(qpath, query_ids=qids)
            self.assertEqual([r["query_id"] for r in rows], ["1", "3"])

    def test_finetune_helpers_and_cv5_rank_eval(self):
        import random
        import torch
        from isp.cv5 import evaluate_ranks_on_corpus
        from isp.finetune import (
            _compute_contrastive_logits,
            _lr_factor,
            _mask_duplicate_positives,
            _sample_group_docids,
        )
        from isp.training import QuerySample

        s = QuerySample(query="q", positive="p0", negatives=["n1", "n2"])
        g = _sample_group_docids(s, group_size=10, rng=random.Random(0))
        self.assertEqual(len(g), 10)
        self.assertEqual(g[0], "p0")
        self.assertTrue(set(g[1:]).issubset({"n1", "n2"}))

        qe = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        de = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        lc = _compute_contrastive_logits(qe, de, tau=0.02, loss_type="cos")
        ld = _compute_contrastive_logits(qe, de, tau=0.02, loss_type="chord")
        self.assertAlmostEqual(float(lc[0, 0]), 50.0, places=4)
        self.assertAlmostEqual(float(ld[0, 0]), -1e-6 / 0.02, places=3)
        self.assertAlmostEqual(float(ld[0, 1]), -(2.0 ** 0.5) / 0.02, places=3)
        # Duplicate positive masking masks non-target copy of group_pos cleanly
        s2 = QuerySample(query="q", positive="p0", negatives=["n1"], positives=["p0", "p1"])
        masked = _mask_duplicate_positives(ld, [s2, s2], [0, 1], ["p0", "p1", "p0"])
        self.assertTrue(torch.isfinite(masked[0, 0]))
        self.assertTrue(torch.isneginf(masked[0, 1]))
        self.assertTrue(torch.isneginf(masked[0, 2]))
        masked[0, 0].backward()
        self.assertTrue(torch.isfinite(qe.grad).all())

        self.assertAlmostEqual(_lr_factor(0, 100, 10), 0.1)
        self.assertAlmostEqual(_lr_factor(9, 100, 10), 1.0)
        self.assertAlmostEqual(_lr_factor(10, 100, 10), 1.0)
        self.assertAlmostEqual(_lr_factor(55, 100, 10), 0.5)

        emb = torch.eye(4, dtype=torch.float32)
        docid_to_pos = {"d0": 0, "d1": 1, "d2": 2, "d3": 3}
        q_vecs = {"q0": torch.tensor([1.0, 0.0, 0.0, 0.0]), "q1": torch.tensor([0.2, 0.9, 0.0, 0.0])}
        res = evaluate_ranks_on_corpus(
            [("1", "q0", "d0"), ("2", "q1", "d0")],
            encode_fn=lambda qs: torch.stack([q_vecs[q] for q in qs]),
            corpus_emb=emb,
            docid_to_pos=docid_to_pos,
            device=torch.device("cpu"),
        )
        self.assertEqual(res["n"], 2)
        self.assertAlmostEqual(res["r1"], 0.5)
        self.assertAlmostEqual(res["mrr"], 0.75)

        from isp.eval import _normalize_openai_messages

        norm = _normalize_openai_messages([
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": '{"tool": "search", "arguments": {"query": "q"}}'},
            {"role": "tool", "name": "search", "content": "[1] snippet"},
            {"role": "tool", "tool_call_id": "call_1", "name": "search", "content": "native"},
        ])
        self.assertEqual(norm[2]["role"], "user")
        self.assertIn("[search result]", norm[2]["content"])
        self.assertEqual(norm[3]["role"], "tool")
        self.assertEqual(norm[3]["tool_call_id"], "call_1")


if __name__ == "__main__":
    unittest.main()
