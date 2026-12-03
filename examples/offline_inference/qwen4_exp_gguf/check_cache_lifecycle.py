# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check real client cancellation and prefix eviction on an isolated vLLM server."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from smoke import completion, get, prefix_hits


def gauges(base):
    names = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
    values = {name: [] for name in names}
    for line in get(f"{base}/metrics").decode().splitlines():
        for name in names:
            if line.startswith((f"vllm:{name} ", f"vllm:{name}{{")):
                values[name].append(float(line.rsplit(maxsplit=1)[1]))
    if not all(values.values()):
        raise ValueError(f"Missing scheduler gauges: {values}")
    return {name: sum(samples) for name, samples in values.items()}


def await_drain(base):
    deadline = time.monotonic() + 15
    while True:
        current = gauges(base)
        if not any(current.values()):
            return current
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Scheduler did not drain: {current}")
        time.sleep(0.25)


def prompt(model, case, rows=0):
    text = (
        f"Isolated cache fixture {case}\n" + "alpha beta gamma delta epsilon.\n" * rows
    )
    return {
        "model": model,
        "messages": [
            {"role": "user", "content": text + "Reply with the last Greek letter only."}
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "seed": 217,
        "max_tokens": 8,
    }


def long_prompt(base, model, case):
    rows = 500
    for _ in range(3):
        request = prompt(model, case, rows)
        body = {
            "model": model,
            "messages": request["messages"],
            "chat_template_kwargs": request["chat_template_kwargs"],
            "add_generation_prompt": True,
        }
        count = json.loads(get(f"{base}/tokenize", body))["count"]
        if 3420 <= count <= 3580:
            return request
        rows = round(rows * 3500 / count)
    raise ValueError(f"Could not build a 3,500-token cache fixture: {count}")


def cancel(base, model, case):
    body = prompt(model, case)
    body.update(stream=True, max_tokens=256, min_tokens=256, ignore_eos=True)
    request = Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        for line in response:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                choice = json.loads(line[6:])["choices"][0]
                if choice["delta"].get("content") and not choice["finish_reason"]:
                    active = gauges(base)
                    break
        else:
            raise RuntimeError("No live token received from the stream to cancel")
    started = time.monotonic()
    drained = await_drain(base)
    if active["num_requests_running"] != 1:
        raise RuntimeError(f"Stream was not the sole running request: {active}")
    return {
        "before_client_close": active,
        "after_client_close": drained,
        "drain_seconds": time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--model", default="candidate")
    parser.add_argument("--fill-count", type=int, default=12)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    await_drain(base)
    result = {"cancellation": cancel(base, args.model, args.case)}
    target = long_prompt(base, args.model, args.case + " target")
    before = prefix_hits(base)
    cold = completion(base, target)
    after_cold = prefix_hits(base)
    warm = completion(base, target)
    after_warm = prefix_hits(base)
    requests = [
        long_prompt(base, args.model, f"{args.case} filler {n:02d}")
        for n in range(args.fill_count)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        fills = list(pool.map(lambda request: completion(base, request), requests))
    before_replay = prefix_hits(base)
    replay = completion(base, target)
    after_replay = prefix_hits(base)
    drain = await_drain(base)
    reuse = {
        "cold": after_cold - before,
        "warm": after_warm - after_cold,
        "after_fill": after_replay - before_replay,
    }
    result["prefix_eviction"] = {
        "cached_tokens": reuse,
        "fill_prompt_tokens": [sample["usage"]["prompt_tokens"] for sample in fills],
        "cold": cold,
        "warm": warm,
        "replay": replay,
        "after_drain": drain,
        "passed": (
            reuse["warm"] > reuse["cold"] >= 0
            and reuse["warm"] > reuse["after_fill"]
            and cold["text"] == warm["text"] == replay["text"]
        ),
    }
    print(json.dumps(result, indent=2))
    if not result["prefix_eviction"]["passed"]:
        raise SystemExit("Prefix eviction and replay check failed")


if __name__ == "__main__":
    main()
