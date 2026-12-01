"""How often do two judges give the same verdict on the same answers?

uv run python eval/judge_agreement.py eval/runs/A/results.jsonl eval/runs/B/results.jsonl
"""
import json
import sys


def verdicts(path: str) -> dict[str, str | None]:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r.get("verdict") for r in map(json.loads, filter(str.strip, fh))}


a, b = verdicts(sys.argv[1]), verdicts(sys.argv[2])
common = [i for i in a if i in b and a[i] and b[i]]
same = [i for i in common if a[i] == b[i]]
print(f"{len(same)}/{len(common)} identical verdicts ({len(same) / max(len(common), 1):.0%})")
for i in common:
    if a[i] != b[i]:
        print(f"  {i}: {a[i]:<9} vs {b[i]}")
