"""Tools the agent can call. Each tool is a plain Python function + a JSON schema
that tells the LLM what the tool does and which arguments it takes."""
import json
import re
from functools import lru_cache

from rag.config import FICHES_PATH

CODE_RE = re.compile(r"^[A-N]\d{4}$")  # a ROME code looks like "M1805"


@lru_cache
def fiches() -> dict[str, dict]:
    """All cleaned job sheets, indexed by ROME code."""
    return {f["code"]: f for f in json.loads(FICHES_PATH.read_text(encoding="utf-8"))}


def _get(code: str) -> dict | None:
    return fiches().get(code.strip().upper())


def _not_found(code: str) -> dict:
    return {"error": f"Job {code} is not in the corpus (only domains M and K are covered)."}


# ----------------------------------------------------------------------------
# Tool implementations
# ----------------------------------------------------------------------------
def search_jobs(retriever, query: str, domain: str | None = None) -> dict:
    """Hybrid search over the corpus, returns short snippets."""
    if domain not in ("M", "K"):
        domain = None
    hits = retriever.search(query, k=5, domain=domain)
    return {"note": "Closest matches only. If none of these titles is the job asked about, "
                    "that job is NOT in the corpus: say so and do not use these sheets instead.",
            "results": [{"code": c["code"], "title": c["title"], "section": c["section"],
                         "text": c["text"][:700]} for c in hits]}


def get_job_sheet(retriever, code: str, section: str | None = None) -> dict:
    """Full text of a job sheet, optionally one section only."""
    f = _get(code)
    if not f:
        return _not_found(code)
    parts = [c["text"] for c in retriever.chunks
             if c["code"] == f["code"] and (not section or c["section"].startswith(section))]
    return {"code": f["code"], "title": f["title"], "text": "\n\n".join(parts)[:6000]}


def get_mobilities(retriever, code: str) -> dict:
    """Jobs one can move to from this job, in the order given by France Travail."""
    f = _get(code)
    if not f:
        return _not_found(code)
    return {"code": f["code"], "title": f["title"], "mobilities": f["mobilities"]}


def _skills(f: dict) -> set[str]:
    sf = {s for items in f["savoir_faire"].values() for s in items}
    sv = {s for items in f["savoirs"].values() for s in items}
    return sf | sv


def compare_skills(retriever, code_from: str, code_to: str) -> dict:
    """Structured comparison for a career change: shared skills and skills to acquire."""
    a, b = _get(code_from), _get(code_to)
    if not a or not b:
        return _not_found(code_from if not a else code_to)
    sa, sb = _skills(a), _skills(b)
    shared, to_learn = sorted(sa & sb), sorted(sb - sa)
    return {
        "from": f"{a['title']} ({a['code']})",
        "to": f"{b['title']} ({b['code']})",
        "overlap_ratio": round(len(shared) / max(len(sb), 1), 2),  # share of target skills already owned
        "shared_skills": shared[:20],
        "skills_to_acquire": to_learn[:20],
        "n_shared": len(shared),
        "n_to_acquire": len(to_learn),
        "direct_mobility": any(m["code"] == b["code"] for m in a["mobilities"]),
        "target_access": b["access"],
    }


FUNCTIONS = {"search_jobs": search_jobs, "get_job_sheet": get_job_sheet,
             "get_mobilities": get_mobilities, "compare_skills": compare_skills}

# ----------------------------------------------------------------------------
# JSON schemas sent to the LLM (OpenAI "tools" format)
# ----------------------------------------------------------------------------
def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


CODE = {"type": "string", "description": "ROME code, e.g. M1805"}
TOOLS = [
    _tool("search_jobs", "Search job sheets by free text (job name, skill, diploma...).",
          {"query": {"type": "string"},
           "domain": {"type": "string", "enum": ["M", "K"],
                      "description": "Optional filter. M = business support, K = services to people"}},
          ["query"]),
    _tool("get_job_sheet", "Read a job sheet. Sections: presentation, acces, savoir_faire, savoirs, contextes, mobilites.",
          {"code": CODE, "section": {"type": "string"}}, ["code"]),
    _tool("get_mobilities", "List the jobs one can move to from a given job.", {"code": CODE}, ["code"]),
    _tool("compare_skills", "Compare two jobs for a career change: shared skills and skills to acquire.",
          {"code_from": CODE, "code_to": CODE}, ["code_from", "code_to"]),
]


def execute(retriever, name: str, arguments: str) -> dict:
    """Run a tool requested by the LLM. Errors are returned to the LLM instead of crashing."""
    try:
        args = json.loads(arguments or "{}")
        return FUNCTIONS[name](retriever, **args)
    except KeyError:
        return {"error": f"Unknown tool {name}"}
    except Exception as e:  # bad arguments from the model
        return {"error": f"{type(e).__name__}: {e}"}
