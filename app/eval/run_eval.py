"""Evaluation harness and CI gate.

Runs the eval set through the live pipeline, computes RAGAS-style metrics plus a trajectory
score, logs to MLflow when available, writes an eval_runs row, and exits non-zero when
faithfulness is below the gate. This is the thing that makes "gated in CI" true.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import get_settings  # noqa: E402
from app.eval.ragas_metrics import (answer_correctness, answer_relevancy, context_recall,  # noqa: E402
                                    faithfulness)
from app.service import NexusService  # noqa: E402

EVAL_SET = Path(__file__).with_name("eval_set.jsonl")


def trajectory_score(trace: dict | None, plan: dict) -> float:
    """Grade the reasoning path: did it use a tool, in a sensible order, without looping?"""
    if not trace or not trace.get("steps"):
        return 1.0 if plan.get("paths") else 0.0
    steps = trace["steps"]
    actions = [s["action"] for s in steps]
    score = 0.5
    if any(a != "finish" for a in actions):
        score += 0.2
    if trace.get("stopped") == "finish":
        score += 0.2
    if trace.get("stopped") == "loop-guard":
        score -= 0.3
    if len(actions) <= 5:
        score += 0.1
    return round(max(0.0, min(1.0, score)), 3)


async def run(label: str, limit: int | None = None) -> dict:
    settings = get_settings()
    service = NexusService(settings)
    await service.start()
    cases = [json.loads(line) for line in EVAL_SET.read_text().splitlines() if line.strip()]
    if limit:
        cases = cases[:limit]
    rows = []
    try:
        for case in cases:
            res = await service.query(case["question"], case.get("doc_ids"), use_agent=case.get("agent"),
                                      no_cache=True)
            contexts = [s.get("snippet", "") for s in res.get("sources", [])]
            row = {
                "question": case["question"],
                "answer": res.get("answer"),
                "route": res.get("route"),
                "faithfulness": await faithfulness(res.get("answer", ""), contexts,
                                                   service.guards.nli, service.llm),
                "answer_relevancy": await answer_relevancy(case["question"], res.get("answer", ""),
                                                           service.embedder),
                "context_recall": context_recall(case.get("reference", ""), contexts),
                "answer_correctness": await answer_correctness(case.get("reference", ""),
                                                               res.get("answer", ""), service.llm),
                "trajectory": trajectory_score(res.get("trace"), res.get("plan") or {}),
                "latency_ms": res.get("latency_ms"),
                "cache": res.get("cache"),
            }
            rows.append(row)
            print(f"  {row['route']:<12} faith={row['faithfulness']} rel={row['answer_relevancy']} "
                  f"recall={row['context_recall']} {row['latency_ms']}ms  {case['question'][:60]}")
    finally:
        await service.stop()

    def mean(key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {
        "label": label, "n_cases": len(rows),
        "faithfulness": mean("faithfulness"), "answer_relevancy": mean("answer_relevancy"),
        "context_recall": mean("context_recall"), "answer_correctness": mean("answer_correctness"),
        "trajectory": mean("trajectory"),
        "p50_latency_ms": sorted([r["latency_ms"] or 0 for r in rows])[len(rows) // 2] if rows else None,
        "gate": settings.faithfulness_gate,
    }
    summary["gate_passed"] = bool(summary["faithfulness"] is not None
                                  and summary["faithfulness"] >= summary["gate"])

    # MLflow is optional: the CI job installs it, the web host never does.
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file:{Path.cwd()}/mlruns"))
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "nexus-eval"))
        with mlflow.start_run(run_name=label):
            mlflow.log_params({"gate": summary["gate"], "n_cases": summary["n_cases"],
                               "llm_model": settings.llm_model,
                               "embed_backend": "onnx-minilm"})
            for k in ("faithfulness", "answer_relevancy", "context_recall",
                      "answer_correctness", "trajectory", "p50_latency_ms"):
                if summary[k] is not None:
                    mlflow.log_metric(k, float(summary[k]))
            Path("/tmp/nexus_eval_rows.json").write_text(json.dumps(rows, indent=2))
            mlflow.log_artifact("/tmp/nexus_eval_rows.json")
        summary["mlflow"] = "logged"
    except Exception as exc:  # noqa: BLE001
        summary["mlflow"] = f"skipped: {type(exc).__name__}"

    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="ci")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gate", type=float, default=None)
    args = ap.parse_args()
    if args.gate is not None:
        os.environ["FAITHFULNESS_GATE"] = str(args.gate)
        get_settings.cache_clear()
    summary = asyncio.run(run(args.label, args.limit))
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
