"""Canonical Gemma decode and context benchmarks through the managed wrapper."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DECODE_PROMPTS = {
    "en": ("Write a detailed numbered checklist of 30 practical steps for organizing a small "
           "software project. Explain each step in one sentence. "
           "Do not stop before all 30 steps."),
    "es": ("Escribe una lista numerada de 30 pasos prácticos para organizar un pequeño proyecto "
           "de software. Explica cada paso en una frase. No termines antes de los 30 pasos."),
}
CONTEXT_PREFIX = "Here is filler for an isolated-slot context capacity test:\n"
CONTEXT_SUFFIX = "\nEnd of filler. What is {left} + 2? Reply with just the number."


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def request(url: str, body: dict | None = None):
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error


def gpu() -> dict:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15)
    used, free = map(int, result.stdout.strip().split(","))
    return {"used_mib": used, "free_mib": free}


def safe_arguments(arguments: list[str]) -> list[str]:
    result = list(arguments)
    sensitive = {"--api-key", "--api-key-file", "--hf-token", "-hft"}
    for index, argument in enumerate(arguments):
        flag, separator, _ = argument.partition("=")
        if flag in sensitive and separator:
            result[index] = flag + "=<redacted>"
        elif flag in sensitive and index + 1 < len(arguments):
            result[index + 1] = "<redacted>"
    return result


def native_state(engine: str, model: str) -> dict:
    catalog = request(engine + "/models")["data"]
    loaded = [entry for entry in catalog if entry["status"]["value"] == "loaded"]
    if len(loaded) != 1 or loaded[0]["id"] != model:
        raise RuntimeError(f"Expected only {model} resident; found {[m['id'] for m in loaded]}")
    entry = loaded[0]
    slots = request(engine + "/slots?" + urllib.parse.urlencode({"model": model}))
    return {"arguments": safe_arguments(entry["status"]["args"]),
            "context_length": entry["context_length"], "slots": slots}


def metrics(response: dict) -> dict:
    timings = response["timings"]
    pp, tg = float(timings["prompt_per_second"]), float(timings["predicted_per_second"])
    if not all(math.isfinite(value) and value >= 0 for value in (pp, tg)):
        raise RuntimeError(f"Invalid throughput measurements: {timings}")
    drafted, accepted = timings.get("draft_n"), timings.get("draft_n_accepted")
    if (drafted is None) != (accepted is None) or (
            drafted is not None and not 0 <= accepted <= drafted):
        raise RuntimeError(f"Invalid draft counters: {timings}")
    return {"pp_tok_s": pp, "tg_tok_s": tg, "draft_generated": drafted,
            "draft_accepted": accepted,
            "draft_acceptance": accepted / drafted if drafted else None,
            "generation_representative": timings["predicted_n"] >= 128}


def generate(args, url: str, index: int, barrier: threading.Barrier) -> dict:
    if args.workload == "decode":
        prompt, expected = DECODE_PROMPTS[args.language], None
        max_tokens = 384
    else:
        prompt = (CONTEXT_PREFIX + " x" * args.filler_repeats
                  + CONTEXT_SUFFIX.format(left=index + 2))
        expected, max_tokens = str(index + 4), 32
    body = {"model": "llamacpp/" + args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 11, "top_p": 0.95, "top_k": 64, "min_p": 0.05,
            "max_tokens": max_tokens, "cache_prompt": False, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    barrier.wait()
    started = time.monotonic()
    response = request(url, body)
    measured = metrics(response)
    row = {"request": index + 1, "elapsed_s": time.monotonic() - started,
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
           "prompt_characters": len(prompt), "expected": expected,
           "response": response, "metrics": measured, "valid": True}
    content = response["choices"][0]["message"].get("content")
    if response["model"] != args.model or not content:
        row.update(valid=False, error="Wrong model or empty final output")
    elif (response["timings"]["cache_n"] != 0
          or response["choices"][0]["message"].get("reasoning_content")):
        row.update(valid=False, error="Cache-off or thinking-off request controls were not honored")
    elif args.workload == "decode" and not measured["generation_representative"]:
        row.update(valid=False, error="Fewer than 128 output tokens: not a sustained decode sample")
    elif args.workload == "context" and (
            content.strip() != expected
            or response["usage"]["prompt_tokens"] < args.filler_repeats
            or response["choices"][0]["finish_reason"] != "stop"):
        row.update(valid=False, error="Context capacity or independent-answer check failed")
    return row


def summarize(rows: list[dict]) -> dict:
    sustained = [row for row in rows if row["metrics"]["generation_representative"]]
    drafted = [row["metrics"] for row in rows
               if row["metrics"]["draft_generated"] is not None]
    generated = sum(row["draft_generated"] for row in drafted)
    accepted = sum(row["draft_accepted"] for row in drafted)
    return {
        "pp_median_tok_s": statistics.median(row["metrics"]["pp_tok_s"] for row in rows),
        "tg_median_tok_s": (statistics.median(row["metrics"]["tg_tok_s"] for row in sustained)
                            if sustained else None),
        "sustained_generation_samples": len(sustained),
        "draft_generated": generated if drafted else None,
        "draft_accepted": accepted if drafted else None,
        "draft_acceptance": accepted / generated if generated else None,
        "draft_acceptance_representative": len(sustained) == len(rows) and generated > 0,
    }


def summarize_file(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else payload["requests"]
    parameters = {} if isinstance(payload, list) else payload.get("parameters", {})
    status = "historical-unclassified" if isinstance(payload, list) else payload.get(
        "status", "historical-unclassified")
    if not rows or any(row.get("valid") is False for row in rows):
        raise RuntimeError("Cannot summarize empty or invalid samples")
    groups: dict[str, list[dict]] = {}
    measured = []
    for row in rows:
        language = row.get("language", parameters.get("language", "unspecified"))
        label = f"{language}/depth-{row['depth']}" if "depth" in row else language
        sample = metrics(row.get("response", row))
        groups.setdefault(label, []).append({"metrics": sample})
        measured.append({"group": label, **sample})
    print(json.dumps({"source": str(path), "source_status": status, "requests": measured,
                      "summary": {label: summarize(group) for label, group in groups.items()}},
                     indent=2))
    if any(not row["generation_representative"] for row in measured):
        print("Short outputs: raw TG/acceptance are not sustained-generation measurements.")
    if status not in {"passed", "historical-unclassified"}:
        print(f"Source benchmark status is {status}; these are not successful-run results.",
              file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=["gemma-4-e2b-it", "gemma-4-e4b-it"])
    action.add_argument("--summarize", type=Path,
                        help="read a canonical or historical saved performance report; no HTTP/GPU")
    parser.add_argument("--workload", choices=["decode", "context"], default="decode")
    parser.add_argument("--language", choices=["en", "es"], default="en",
                        help="decode prompt language; context capacity uses synthetic English")
    parser.add_argument("--concurrency", type=positive, default=1,
                        help="client requests per round; does not change native slot count")
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--filler-repeats", type=positive, default=130900,
                        help="context workload repetitions; actual token count is recorded")
    parser.add_argument("--expect-draft-depth", type=positive)
    parser.add_argument("--wrapper-url", default="http://127.0.0.1:8090")
    parser.add_argument("--engine-url", default="http://127.0.0.1:8082")
    args = parser.parse_args()
    if args.summarize is not None:
        try:
            return summarize_file(args.summarize)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
            return 1
    if args.workload == "context" and args.language != "en":
        parser.error("--language es applies only to the decode workload")
    root = Path(__file__).resolve().parent
    output = root / "output"
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.model}-{args.workload}-", dir=output))
    report = {"schema_version": 1, "status": "incomplete", "parameters": vars(args),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "decode_prompts": DECODE_PROMPTS,
              "context_prefix": CONTEXT_PREFIX, "context_suffix": CONTEXT_SUFFIX,
              "sampling": {"temperature": 0, "seed": 11, "top_p": 0.95,
                           "top_k": 64, "min_p": 0.05, "thinking": False,
                           "cache_prompt": False, "stream": False,
                           "max_tokens": 384 if args.workload == "decode" else 32},
              "requests": [], "rounds": []}
    wrapper, engine = args.wrapper_url.rstrip("/"), args.engine_url.rstrip("/")
    url = wrapper + "/v1/chat/completions"
    try:
        state = request(wrapper + "/wrap/state")
        if any(b["in_flight"] or (b["name"] != "llamacpp" and b["healthy"])
               for b in state["backends"]):
            raise RuntimeError("Run benchmarks exclusively: another backend/request is active")
        warmup = request(url, {
            "model": "llamacpp/" + args.model,
            "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
            "temperature": 0, "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False}})
        if warmup["model"] != args.model or warmup["choices"][0]["message"]["content"].strip() != "4":
            raise RuntimeError("Warmup failed the routing/arithmetic check")
        report["warmup"] = warmup
        report["native_before"] = native_state(engine, args.model)
        native_args = report["native_before"]["arguments"]
        if args.expect_draft_depth is not None and (
                "--spec-type" not in native_args
                or native_args[native_args.index("--spec-type") + 1] != "draft-mtp"
                or "--model-draft" not in native_args
                or "--spec-draft-n-max" not in native_args
                or int(native_args[native_args.index("--spec-draft-n-max") + 1])
                != args.expect_draft_depth):
            raise RuntimeError("Effective MTP configuration does not match --expect-draft-depth")
        slots = report["native_before"]["slots"]
        if args.concurrency > len(slots):
            raise RuntimeError(f"Requested {args.concurrency} requests but only {len(slots)} slots")
        if args.workload == "context" and any(
                args.filler_repeats + 128 > slot["n_ctx"] for slot in slots):
            raise RuntimeError("Context workload exceeds a slot's capacity including output headroom")
        for repeat in range(args.repeats):
            maximum_active = 0
            barrier = threading.Barrier(args.concurrency + 1)
            started = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [pool.submit(generate, args, url, index, barrier)
                           for index in range(args.concurrency)]
                barrier.wait()
                while not all(future.done() for future in futures):
                    observed = request(engine + "/slots?"
                                       + urllib.parse.urlencode({"model": args.model}))
                    maximum_active = max(maximum_active,
                                         sum(bool(slot["is_processing"]) for slot in observed))
                    time.sleep(0.1)
                rows = [future.result() for future in futures]
            for row in rows:
                row["round"] = repeat + 1
                report["requests"].append(row)
                print(json.dumps({"round": repeat + 1, "request": row["request"],
                                  **row["metrics"]}), flush=True)
            report["rounds"].append({"round": repeat + 1, "wall_s": time.monotonic() - started,
                                     "maximum_active_slots": maximum_active, "gpu_after": gpu()})
            if any(not row["valid"] for row in rows):
                raise RuntimeError("Invalid benchmark sample; see recorded request errors")
            if args.workload == "context" and maximum_active != args.concurrency:
                raise RuntimeError("Did not observe the requested simultaneous active slots")
        report["native_after"] = native_state(engine, args.model)
        report["summary"] = summarize(report["requests"])
        report["status"] = "passed"
        print(json.dumps(report["summary"], indent=2))
        if args.workload == "context":
            print("Capacity test only: short completions are not sustained TG/acceptance benchmarks.")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(report["error"], file=sys.stderr)
        return 1
    finally:
        report_path = run_dir / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
