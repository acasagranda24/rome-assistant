"""Offline smoke test: replaces the LLM by a scripted fake to check the whole
pipeline (retrieval -> tool call -> JSON validation -> citation check) without any API key.

Run:  uv run python tests/smoke_test.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.agent import Assistant  # noqa: E402


class FakeLLM:
    """Round 1: asks for a tool. Round 2: answers with JSON (one fake citation 'Z9999')."""
    backend, model = "fake", "scripted"

    def __init__(self):
        self.round = 0

    def chat(self, messages, tracker, tools=None, json_mode=False, temperature=0.0):
        self.round += 1
        tracker.llm_calls += 1
        tracker.tokens_in += sum(len(str(m.get("content", ""))) // 4 for m in messages)
        tracker.tokens_out += 20
        if self.round == 1:
            call = SimpleNamespace(id="call_1", type="function",
                                   function=SimpleNamespace(name="compare_skills",
                                                            arguments='{"code_from": "M1805", "code_to": "M1855"}'))
            call.model_dump = lambda: {"id": "call_1", "type": "function",
                                       "function": {"name": "compare_skills", "arguments": call.function.arguments}}
            return SimpleNamespace(content=None, tool_calls=[call]), "tool_calls"
        answer = {"answer": "Test answer", "sources": ["M1805", "M1855", "Z9999"], "in_corpus": True}
        return SimpleNamespace(content="```json\n" + json.dumps(answer) + "\n```", tool_calls=None), "stop"


assistant = Assistant.__new__(Assistant)
from rag.retriever import Retriever  # noqa: E402
assistant.retriever, assistant.llm, assistant.mode = Retriever(), FakeLLM(), "hybrid_rerank"
out = assistant.ask("Je suis développeur informatique, puis-je devenir développeur web ?")
print(json.dumps({k: v for k, v in out.items() if k != "tool_calls"}, ensure_ascii=False, indent=1))
print("tool result:", out["tool_calls"][0]["result_preview"])
assert out["sources"] == ["M1805", "M1855"] and out["invalid_citations"] == ["Z9999"]
assert out["n_tool_calls"] == 1 and out["stop_reason"] == "stop"
print("SMOKE TEST OK")
