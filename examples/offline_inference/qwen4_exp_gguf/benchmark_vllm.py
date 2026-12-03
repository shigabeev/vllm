"""Generate matched, resumable vLLM responses from the published Flash-Next tasks.

Adapted from the release reproduction bundle's publicbench/generate.py.
"""

import argparse
import json
import shlex
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

TOKEN_LIMITS = {"humanevalplus": 1024, "gsm8k": 768, "gpqa_diamond": 8}
GPQA_GRAMMAR = 'root ::= "Answer: " [ABCD]'
GPQA_CHOICES = {f"Answer: {letter}" for letter in "ABCD"}
# Frozen release inputs and counts from REPRODUCE.md and recovery/benchmark.py.
MANIFESTS = (
    (
        "tasks-humanevalplus.jsonl",
        164,
        24,
        "da024b5f804b3824ee9e61ee2217860b219a779fbbe9bc2a6bf12b16ccc088c7",
    ),
    (
        "tasks-gsm8k.jsonl",
        256,
        24,
        "81b31f166681bc6c4a65b62ec6f18188fb38a9d34150b28491b5fceda48c3be5",
    ),
    (
        "gpqa_diamond.tasks.jsonl",
        198,
        32,
        "43cfe23349fec75900abf02ae7bcee5d420c1ba09e960f54a2ed9f80cf729327",
    ),
)
SEED = 217
MAX_BYTES = 2 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def sample(record, port, model):
    forced = record["suite"] == "gpqa_diamond"
    limit = (
        TOKEN_LIMITS["gpqa_diamond"]
        if forced
        else record.get("max_tokens", TOKEN_LIMITS[record["suite"]])
    )
    messages = [{"role": "user", "content": record["prompt"]}]
    if record.get("system"):
        messages.insert(0, {"role": "system", "content": record["system"]})
    data = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": SEED,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if forced:
        data["structured_outputs"] = {"grammar": GPQA_GRAMMAR}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    for attempt in range(3):
        started = time.monotonic()
        try:
            with opener.open(request, timeout=240) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("The API response exceeded its byte cap")
            parsed = json.loads(raw)
            choice = parsed["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
            if forced and content not in GPQA_CHOICES:
                raise RuntimeError(
                    f"Invalid constrained GPQA response for {record['id']}"
                )
            return {
                "id": record["id"],
                "suite": record["suite"],
                "response": content,
                "finish_reason": choice.get("finish_reason"),
                "reasoning_tokens_visible": len(message.get("reasoning_content") or ""),
                "usage": parsed.get("usage", {}),
                "timings": parsed.get("timings", {}),
                "wall_seconds": time.monotonic() - started,
            }
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode(errors="replace")
            if attempt == 2 or error.code < 500:
                raise RuntimeError(
                    f"HTTP {error.code}, {record['id']}: {detail}"
                ) from error
        except (OSError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(
                    f"Inference failed for {record['id']}: {error}"
                ) from error
        time.sleep(3 + 2 * attempt)
    raise AssertionError("Non-terminating retry")


def frozen_tasks(replay_dir, output, scope):
    publicbench = replay_dir / "publicbench"
    paths = []
    for filename, count, screen_count, digest in MANIFESTS:
        path = publicbench / filename
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Frozen manifest checksum mismatch: {path}")
        rows = [
            (json.loads(line)["id"], line)
            for line in raw.splitlines(keepends=True)
            if line.strip()
        ]
        if len(rows) != count:
            raise ValueError(f"Frozen manifest count mismatch: {path}")
        if scope == "holdout":
            # Same stable-ID ranking as recovery/benchmark.py:screen_rows.
            ranked = sorted(
                rows,
                key=lambda row: sha256(
                    ("flash-next-kd-screen-v1:" + row[0]).encode()
                ).digest(),
            )
            screen = {name for name, _ in ranked[:screen_count]}
            derived = b"".join(line for name, line in rows if name not in screen)
            path = output.with_suffix(".holdout-tasks") / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != derived:
                raise ValueError(f"Holdout inputs changed: {path}")
            if not path.exists():
                path.write_bytes(derived)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-dir",
        type=Path,
        required=True,
        help="directory containing the extracted publicbench/ folder",
    )
    parser.add_argument("--scope", choices=("full", "holdout"), default="full")
    parser.add_argument(
        "--runtime-id", help="optional container digest or runtime revision"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 1 <= args.port <= 65535:
        parser.error("Invalid worker count or port")
    tasks = []
    hashes = {}
    manifests = frozen_tasks(args.replay_dir, args.output, args.scope)
    if args.output.resolve() in {path.resolve() for path in manifests}:
        raise ValueError("Responses must use a separate path from the frozen manifests")
    for path in manifests:
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        tasks.extend(json.loads(line) for line in raw.splitlines() if line.strip())
    ids = {record["id"] for record in tasks}
    if len(ids) != len(tasks):
        raise ValueError("Duplicate benchmark IDs")
    for task in tasks:
        if task["suite"] not in TOKEN_LIMITS and "max_tokens" not in task:
            raise ValueError(f"No token cap for suite {task['suite']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".protocol.json")
    protocol = {
        "input_sha256": hashes,
        "task_count": len(tasks),
        "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": args.model,
        "temperature": 0.0,
        "seed": SEED,
        "thinking": False,
        "workers": args.workers,
        "token_limits": TOKEN_LIMITS,
        "scope": args.scope,
        "runtime": "vllm",
        "runtime_id": args.runtime_id,
        "gpqa_grammar": GPQA_GRAMMAR,
    }
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Resumed run would change its benchmark protocol")
    else:
        if args.output.exists() and args.output.stat().st_size:
            raise ValueError("Existing response file has no vLLM protocol manifest")
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                name = record["id"]
                if name in done or name not in ids:
                    raise ValueError(f"Unexpected or duplicate saved response {name}")
                done.add(name)
    todo = [record for record in tasks if record["id"] not in done]
    print(
        f"{args.model}: {len(done)}/{len(tasks)} complete, running {len(todo)}",
        flush=True,
    )
    with (
        args.output.open("a", encoding="utf-8", buffering=1) as stream,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        futures = [
            pool.submit(sample, record, args.port, args.model) for record in todo
        ]
        try:
            for future in as_completed(futures):
                result = future.result()
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                done.add(result["id"])
                if len(done) % 20 == 0 or len(done) == len(tasks):
                    print(f"{args.model}: {len(done)}/{len(tasks)}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    grade = [
        "python3",
        str(args.replay_dir / "publicbench" / "grade.py"),
        "--tasks",
        *map(str, manifests),
        "--responses",
        str(args.output),
        "--output",
        str(args.output.with_suffix(".grades.json")),
    ]
    print(shlex.join(grade), flush=True)


if __name__ == "__main__":
    main()
