# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare a graded vLLM run with the recorded llama.cpp release winner."""

import argparse
import json
import runpy
from hashlib import sha256
from pathlib import Path

from benchmark_vllm import MANIFESTS, frozen_tasks

PUBLISHED_METRICS = ("humaneval", "humanevalplus", "gsm8k", "gpqa_diamond")
PUBLISHED_GRADES_SHA256 = (
    "c454474cfe73d82433c2fd190580b1f3421f79771110bf0835745f853dd28bfa"
)


def load(path):
    return json.loads(path.read_bytes())


def run_comparison(replay_dir, responses, grades_path=None):
    protocol = load(responses.with_suffix(".protocol.json"))
    scope = protocol["scope"]
    if protocol["runtime"] != "vllm" or scope not in {"full", "holdout"}:
        raise ValueError("Expected a frozen vLLM full or holdout protocol")
    manifests = frozen_tasks(replay_dir, responses, scope)
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in manifests}
    grades = load(grades_path or responses.with_suffix(".grades.json"))
    if not grades["complete"] or grades["task_manifest_sha256"] != hashes:
        raise ValueError("Candidate grading must cover the exact frozen manifests")
    if grades["responses_sha256"] != sha256(responses.read_bytes()).hexdigest():
        raise ValueError("Candidate grading does not match the saved responses")
    if protocol["input_sha256"] != hashes:
        raise ValueError("The generation and grading protocols used different tasks")

    winner_path = replay_dir / "recovery/runs/reap16-4head-recovery/full/grades.json"
    winner_bytes = winner_path.read_bytes()
    if sha256(winner_bytes).hexdigest() != PUBLISHED_GRADES_SHA256:
        raise ValueError("Reference grades differ from the pinned release archive")
    winner = json.loads(winner_bytes)
    expected_hashes = {filename: digest for filename, _, _, digest in MANIFESTS}
    if not winner["complete"] or winner["task_manifest_sha256"] != expected_hashes:
        raise ValueError("Reference grades do not match the published full benchmark")
    task_ids = {
        json.loads(line)["id"]
        for path in manifests
        for line in path.read_bytes().splitlines()
        if line.strip()
    }
    if task_ids != {row["id"] for row in grades["tasks"]}:
        raise ValueError("Candidate grades contain a different task set")

    paired = runpy.run_path(str(replay_dir / "publicbench/paired.py"))
    metrics = paired["metric_rows"]
    left = {
        metric: {key: value for key, value in rows.items() if key in task_ids}
        for metric, rows in metrics(winner).items()
    }
    right = metrics(grades)
    if left.keys() != right.keys():
        raise ValueError("The candidate and winner use different scoring metrics")
    scores = {
        metric: paired["paired_statistics"](left[metric], right[metric])
        for metric in left
    }
    return {
        "scope": scope,
        "task_count": len(task_ids),
        "metrics": scores,
        "all_published_scores_at_least_reference": all(
            scores[metric]["candidate_passed"] >= scores[metric]["reference_passed"]
            for metric in PUBLISHED_METRICS
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument(
        "--grades", type=Path, help="Override the generator's default grades path"
    )
    args = parser.parse_args()
    report = run_comparison(args.replay_dir, args.responses, args.grades)
    output = args.responses.with_suffix(".paired-vs-winner.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    for metric, score in report["metrics"].items():
        print(
            f"{metric}: {score['candidate_passed']}/{score['n']} "
            f"vs {score['reference_passed']}/{score['n']}"
        )
    if not report["all_published_scores_at_least_reference"]:
        raise SystemExit("One or more benchmark scores fell below the release control")


if __name__ == "__main__":
    main()
