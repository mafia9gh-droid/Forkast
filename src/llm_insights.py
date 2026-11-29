
from pathlib import Path
import json
import urllib.request
import urllib.error
import time

ROOT = Path(__file__).resolve().parents[1]

ANALYTICS_FILE = ROOT / "outputs/analytics/summary.json"
EVALUATION_FILE = ROOT / "outputs/evaluation/evaluation_summary.json"
OUTPUT_DIR = ROOT / "outputs/llm"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

if not ANALYTICS_FILE.exists():
    raise FileNotFoundError(ANALYTICS_FILE)

analytics = json.loads(
    ANALYTICS_FILE.read_text(encoding="utf-8")
)

evaluation = {}

if EVALUATION_FILE.exists():
    evaluation = json.loads(
        EVALUATION_FILE.read_text(encoding="utf-8")
    )

prompt = f"""
You are Forkast, an AI restaurant analytics assistant.

Analyze the following computer vision data.

RESTAURANT ANALYTICS:
{json.dumps(analytics, indent=2)}

MODEL EVALUATION:
{json.dumps(evaluation, indent=2)}

Generate a professional restaurant management report
with the following sections:

1. Executive Summary
2. Customer Activity Analysis
3. Restaurant Occupancy Analysis
4. Object Detection Analysis
5. Operational Recommendations
6. Model Performance and Limitations
7. Conclusion

Rules:
- Use only the provided data.
- Do not invent statistics.
- Do not assume unique track IDs are unique customers.
- Do not claim detection confidence is accuracy.
- Model evaluation measures agreement with YOLO11m,
  not independently verified accuracy.
- Do not infer peak business hours from short footage.
- Clearly identify missing information.
- Provide practical recommendations.
- Write in professional English.
"""

payload = {
    "model": MODEL,
    "prompt": prompt,
    "stream": False,
    "options": {
        "temperature": 0.2,
        "num_predict": 1500
    }
}

request = urllib.request.Request(
    OLLAMA_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

print("--- Forkast AI Analytics Assistant ---")
print(f"Model: {MODEL}")
print("Generating restaurant insights...")

start = time.perf_counter()

try:
    with urllib.request.urlopen(
        request, timeout=300
    ) as response:
        result = json.loads(response.read())

except urllib.error.URLError as error:
    raise RuntimeError(
        f"Cannot connect to Ollama: {error}"
    ) from error

elapsed = time.perf_counter() - start

insights = result["response"]

report = {
    "project": "Forkast Restaurant Vision AI",
    "model": MODEL,
    "provider": "Ollama",
    "processing_time_seconds": round(elapsed, 2),
    "insights": insights
}

(OUTPUT_DIR / "ai_insights.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

(OUTPUT_DIR / "restaurant_report.txt").write_text(
    insights,
    encoding="utf-8"
)

print("\n--- AI Generated Report ---\n")
print(insights)

print(f"\nProcessing time: {elapsed:.2f} seconds")
print(f"Reports saved to: {OUTPUT_DIR}")
