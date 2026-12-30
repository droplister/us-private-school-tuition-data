"""Quickstart: analyze 2026-27 U.S. private school tuition & test the local Ollama Quote Verifier."""
import csv
import json
import statistics
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

# 1. Load 2026-27 verified school tuition CSV
with (DATA / "schools_tuition_2026_27.csv").open(encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["tuition_year"] == "2026-27" and r["tuition_day_usd"]]

day_vals = [int(r["tuition_day_usd"]) for r in rows]
print(f"2026-27 verified day tuition schools: {len(day_vals):,}")
print(f"National median day tuition: ${statistics.median(day_vals):,.0f}")

# 2. Optional: call the local Web-Fact Quote Verifier via Ollama
#    First run: ollama run hf.co/PrivateSchool/web-fact-verifier-qwen3-4b:Q4_K_M
def verify_quote(entity: str, field: str, claim: str, quote: str) -> dict:
    payload = {
        "model": "hf.co/PrivateSchool/web-fact-verifier-qwen3-4b:Q4_K_M",
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict web-fact quote verifier. Return ONLY JSON with keys "
                    '"verdict" ("supported"|"revise"|"unsupported") and "corrected" (string or null).'
                ),
            },
            {
                "role": "user",
                "content": f"Entity: {entity}\nField: {field}\nClaim: {claim}\nQuote: {quote}",
            },
        ],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(json.loads(resp.read())["message"]["content"])

if __name__ == "__main__":
    print("\nExample: call verify_quote('Example High School', 'sports', 'fencing', 'Football stadium fencing and new scoreboard')")
