"""One OpenAI-compatible client for both OpenRouter (API) and Ollama (local),
plus a Tracker that records tokens, cost and latency of every call."""
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import requests
from openai import BadRequestError, OpenAI

from rag.config import BACKENDS, DEFAULT_BACKEND


@dataclass
class Tracker:
    """Accumulates usage over all LLM calls made to answer one question."""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    llm_latency_s: float = 0.0
    calls: list = field(default_factory=list)  # per-call details, for the trace


@lru_cache
def openrouter_prices() -> dict[str, tuple[float, float]]:
    """Price per token (input, output) for every OpenRouter model. Used only if the
    response does not already contain the cost. Public endpoint, no key needed."""
    try:
        data = requests.get("https://openrouter.ai/api/v1/models", timeout=20).json()["data"]
        return {m["id"]: (float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])) for m in data}
    except Exception:
        return {}


def check_ollama(base_url: str, model: str) -> None:
    """Fail early with a clear message if Ollama is not running or the model is not pulled."""
    try:
        tags = requests.get(base_url.replace("/v1", "/api/tags"), timeout=5).json()["models"]
    except Exception:
        raise RuntimeError("Ollama is not reachable: start the Ollama app (or `ollama serve`), "
                           "or put an OPENROUTER_API_KEY in .env to use the API model.") from None
    names = {t["name"] for t in tags} | {t["name"].removesuffix(":latest") for t in tags}
    if model not in names:
        raise RuntimeError(f"Ollama model '{model}' is not installed: run `ollama pull {model}`.")


class LLM:
    def __init__(self, backend: str = DEFAULT_BACKEND, model: str | None = None):
        cfg = BACKENDS[backend]
        if backend != "ollama" and not cfg["api_key"]:
            raise RuntimeError(f"{backend.upper()}_API_KEY is missing (in .env or in the terminal): "
                               f"add it, or use --backend ollama.")
        self.backend = backend
        self.model = model or cfg["model"]
        if backend == "ollama":
            check_ollama(cfg["base_url"], self.model)
        self.client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=120)

    def chat(self, messages: list[dict], tracker: Tracker, tools: list | None = None,
             json_mode: bool = False, temperature: float = 0.0):
        """Send one request and record its usage. Returns (message, finish_reason)."""
        kwargs = {"model": self.model, "messages": messages}
        if self.backend != "anthropic":  # recent Claude models reject any temperature below 1
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = tools
        if json_mode and self.backend != "anthropic":  # Anthropic refuses json_object: the prompt asks for JSON
            kwargs["response_format"] = {"type": "json_object"}
        if self.backend == "openrouter":
            kwargs["extra_body"] = {"usage": {"include": True}}  # ask OpenRouter for the real cost

        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except BadRequestError as e:  # e.g. reasoning models that only accept the default temperature
            if "temperature" not in str(e) or "temperature" not in kwargs:
                raise
            kwargs.pop("temperature")
            response = self.client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start

        usage = response.usage
        t_in = usage.prompt_tokens if usage else 0
        t_out = usage.completion_tokens if usage else 0
        cost = self._cost(usage, t_in, t_out)
        tracker.tokens_in += t_in
        tracker.tokens_out += t_out
        tracker.cost_usd += cost
        tracker.llm_calls += 1
        tracker.llm_latency_s += latency
        tracker.calls.append({"tokens_in": t_in, "tokens_out": t_out, "cost_usd": cost, "latency_s": round(latency, 3)})

        choice = response.choices[0]
        return choice.message, choice.finish_reason

    def _cost(self, usage, t_in: int, t_out: int) -> float:
        if self.backend == "ollama":
            return 0.0  # local model: no API cost
        reported = getattr(usage, "cost", None) if usage else None
        if reported is not None:
            return float(reported)
        price_in, price_out = self._price()
        return t_in * price_in + t_out * price_out

    def _price(self) -> tuple[float, float]:
        """Price per token from OpenRouter's public list: 'openai/gpt-4.1-mini', 'anthropic/claude-haiku-5.5'..."""
        prices = openrouter_prices()
        if self.backend == "openrouter":
            candidates = [self.model]
        else:
            dotted = re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", self.model)  # claude-haiku-5-5 -> claude-haiku-5.5
            candidates = [f"{self.backend}/{self.model}", f"{self.backend}/{dotted}"]
        for c in candidates:
            if c in prices:
                return prices[c]
        if self.model not in _UNKNOWN_PRICE:
            _UNKNOWN_PRICE.add(self.model)
            print(f"WARNING: no public price found for {self.backend}:{self.model}, its cost is counted as 0.")
        return 0.0, 0.0


_UNKNOWN_PRICE: set[str] = set()
