"""Probe a running vLLM server against the published compact release smoke run."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def get(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return response.read()


def completion(base, request):
    started = time.monotonic()
    response = json.loads(get(f"{base}/v1/chat/completions", request))
    choice = response["choices"][0]
    text = choice["message"]["content"]
    usage = response["usage"]
    if not text or not usage["completion_tokens"]:
        raise ValueError(f"Empty completion from {response.get('model')!r}")
    return {
        "text": text,
        "model": response["model"],
        "usage": usage,
        "finish_reason": choice["finish_reason"],
        "wall_seconds": time.monotonic() - started,
    }


def prefix_hits(base):
    name = "vllm:prefix_cache_hits_total"
    metrics = get(f"{base}/metrics").decode().splitlines()
    hits = [
        float(line.rsplit(maxsplit=1)[1])
        for line in metrics
        if line.startswith((f"{name} ", f"{name}{{"))
    ]
    if not hits:
        raise ValueError(f"Server did not expose {name}")
    return sum(hits)


def check_prefix(base, request, case_id):
    text = f"Case {case_id}\n" + "alpha beta gamma delta epsilon.\n" * 240
    messages = [
        {"role": "user", "content": text + "\nReply with the last Greek letter listed."}
    ]
    repeated = dict(request, messages=messages, max_tokens=8)
    before = prefix_hits(base)
    first = completion(base, repeated)
    between = prefix_hits(base)
    second = completion(base, repeated)
    after = prefix_hits(base)
    cold_hits = between - before
    warm_hits = after - between
    return {
        "case_id": case_id,
        "first_hits": cold_hits,
        "second_hits": warm_hits,
        "first": first,
        "second": second,
        "passed": warm_hits > cold_hits >= 0 and first["text"] == second["text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", required=True, type=Path, help="Published one-4090-smoke.json"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", help="Serving alias if it differs from the baseline")
    parser.add_argument(
        "--prefix-case", help="New case ID to test prefix reuse on an idle server"
    )
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    test = baseline["test"]
    request = dict(test["request"])
    request.pop("cache_prompt", None)
    if args.model is not None:
        request["model"] = args.model
    base = args.url.rstrip("/")
    get(f"{base}/health")
    models = json.loads(get(f"{base}/v1/models"))["data"]
    if request["model"] not in {model["id"] for model in models}:
        raise SystemExit(f"Model {request['model']!r} is absent from /v1/models")
    actual = completion(base, request)
    if actual["model"] != request["model"]:
        raise SystemExit(
            f"Completion came from {actual['model']!r}, expected {request['model']!r}"
        )
    result = {
        "checkpoint": baseline["checkpoint"],
        "baseline": {
            "prompt_tokens": test["prompt_tokens"],
            "completion_tokens": test["completion_tokens"],
            "worker_peak_mib": baseline["memory"]["all_phases_worker_peak_mib"],
            "response": test["response"],
        },
        "actual": actual,
        "prompt_token_count_matches": actual["usage"]["prompt_tokens"]
        == test["prompt_tokens"],
        "response_matches": actual["text"] == test["response"],
    }
    if args.prefix_case:
        result["prefix"] = check_prefix(base, request, args.prefix_case)
    print(json.dumps(result, indent=2))
    if not result.get("prefix", {}).get("passed", True):
        raise SystemExit("Cold/warm prefix check failed")


if __name__ == "__main__":
    main()
