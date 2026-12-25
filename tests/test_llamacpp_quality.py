"""Opt-in, hardware-backed Gemma E4B bilingual drafting comparison."""
import configparser
import io
import json
import os
import re
import statistics
import subprocess
import tempfile
import threading
import unicodedata
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import test_wrap

from local_ai_wrap.app import Wrap, load_config, make_handler, stop_backend

NATIVE_MODEL = "gemma-4-e4b-it"
CASES = [
    ("arithmetic", "Calculate 17 * 6 + 5.", "Calcula 17 * 6 + 5.", "107", "107"),
    ("extraction", "The appointment is at 09:30. Extract its time.",
     "La cita es a las 09:30. Extrae su hora.", "09:30", "09:30"),
    ("missing-fact", "The note says: 'Ana has a book.' What is her age? "
     "If absent, answer UNKNOWN.",
     "La nota dice: 'Ana tiene un libro.' ¿Qué edad tiene? "
     "Si no aparece, responde DESCONOCIDO.", "UNKNOWN", "DESCONOCIDO"),
    ("instruction", "Write the integers from 3 down to 1, separated by commas, without spaces.",
     "Escribe los enteros del 3 al 1, separados por comas, sin espacios.", "3,2,1", "3,2,1"),
    ("translation", "Translate the Spanish word 'casa' into English.",
     "Traduce la palabra inglesa 'house' al español.", "house", "casa"),
    ("spelling", "Correct the spelling of 'recieve'.",
     "Corrige la ortografía de 'arbol'.", "receive", "árbol"),
]


def _score(content, expected):
    try:
        answer = json.loads(content)
    except json.JSONDecodeError:
        return False
    return (isinstance(answer, dict) and set(answer) == {"answer"}
            and unicodedata.normalize("NFC", str(answer["answer"])) == expected)


def _request(url, body=None):
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def _gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15)
    used, free = map(int, result.stdout.strip().split(","))
    return {"used_mib": used, "free_mib": free}


def test_quality_scoring_preserves_accents_and_rejects_invented_answers():
    assert _score('{"answer":"a\\u0301rbol"}', "árbol")
    assert not _score('{"answer":"arbol"}', "árbol")
    assert not _score('{"answer":"23"}', "UNKNOWN")
    assert not _score('{"answer":"UNKNOWN","extra":"23"}', "UNKNOWN")
    assert not _score("not JSON", "UNKNOWN")


@pytest.mark.skipif(os.environ.get("LLAMA_GEMMA_QUALITY") != "1",
                    reason="set LLAMA_GEMMA_QUALITY=1 for real GPU/model loads")
def test_gemma_spanish_vs_english_drafting():
    config_path = Path(os.environ.get(
        "LLAMA_WRAP_CONFIG", str(Path(__file__).resolve().parent.parent / "local-ai-wrap.toml")))
    preset_path = Path(os.environ.get("LLAMA_MODELS_INI", r"C:\Software\llama.cpp\models.ini"))
    cfg = load_config(config_path)
    production_url = f"http://127.0.0.1:{cfg.listen_port}"
    state = _request(production_url + "/wrap/state")
    assert all(not b["healthy"] and not b["in_flight"] for b in state["backends"]), (
        "Stop active production engines before running this isolated battery", state)
    backend = cfg.backend_named("llamacpp")
    assert backend is not None and backend.command, "llamacpp command backend is required"
    executable = backend.command[0]
    source = configparser.ConfigParser(interpolation=None)
    text = preset_path.read_text(encoding="utf-8")
    source.read_string(text[text.index("[*]"):])
    assert NATIVE_MODEL in source
    output_root = Path(__file__).resolve().parent.parent / "testing" / "output"
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="gemma-e4b-quality-", dir=output_root))
    native_port = test_wrap.free_port()
    backend.base_url = f"http://127.0.0.1:{native_port}"
    backend.models = [NATIVE_MODEL]
    backend.discovery = "auto"
    backend.discovery_start_backend = False
    for other in cfg.backends:
        if other.name != backend.name:
            other.discovery = "off"
    cfg.listen_host = "127.0.0.1"
    cfg.listen_port = 0
    cfg.log_path = str(run_dir / "wrapper.jsonl")
    cfg.discovery = replace(cfg.discovery, cache_persist=False)
    wrap = Wrap(cfg)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(wrap))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    rows, profiles = [], {}
    report_path = run_dir / "quality.json"
    report = {"model": NATIVE_MODEL, "cases_per_language": len(CASES),
              "thinking": False, "rows": rows, "profiles": profiles}
    try:
        for profile in ("off", "mtp"):
            state = _request(production_url + "/wrap/state")
            assert all(not b["healthy"] and not b["in_flight"] for b in state["backends"]), state
            stop_backend(backend)
            preset = configparser.ConfigParser(interpolation=None)
            preset["*"] = dict(source["*"])
            preset[NATIVE_MODEL] = dict(source[NATIVE_MODEL])
            section = preset[NATIVE_MODEL]
            native_log = run_dir / f"{profile}.log"
            section["log-file"] = str(native_log)
            section["verbosity"] = "4"
            if profile == "off":
                section["spec-type"] = "none"
                for key in list(section):
                    if key.startswith("spec-draft-") or key in (
                            "model-draft", "device-draft", "n-gpu-layers-draft"):
                        del section[key]
            stream = io.StringIO()
            preset.write(stream)
            run_ini = run_dir / f"{profile}.ini"
            run_ini.write_text("version = 1\n\n" + stream.getvalue(), encoding="utf-8")
            backend.command = [
                executable, "--models-preset", str(run_ini), "--models-max", "1",
                "--host", "127.0.0.1", "--port", str(native_port), "--metrics", "--no-webui"]
            for temperature, seed in ((0, 11), (1, 11), (1, 29), (1, 47)):
                for case, english, spanish, english_answer, spanish_answer in CASES:
                    for language, prompt, expected in (
                            ("en", english, english_answer), ("es", spanish, spanish_answer)):
                        body = {
                            "model": "llamacpp/" + NATIVE_MODEL,
                            "messages": [{"role": "user", "content": prompt + (
                                ' Return only JSON with one key "answer"; use a string value.'
                                if language == "en" else
                                ' Devuelve solo JSON con una clave "answer"; usa un valor de texto.')}],
                            "response_format": {"type": "json_object"},
                            "chat_template_kwargs": {"enable_thinking": False},
                            "temperature": temperature, "seed": seed,
                            "top_p": 0.95, "top_k": 64, "min_p": 0,
                            "max_tokens": 64, "cache_prompt": False, "stream": False,
                        }
                        result = _request(url + "/v1/chat/completions", body)
                        assert result["model"] == NATIVE_MODEL, result
                        message = result["choices"][0]["message"]
                        content = message.get("content") or ""
                        temperatures = re.findall(
                            r"\btemp = ([0-9.]+)", native_log.read_text(encoding="utf-8"))
                        assert temperatures and float(temperatures[-1]) == temperature, (
                            "Effective native temperature does not match request", temperatures)
                        timings = result["timings"]
                        rows.append({
                            "profile": profile, "language": language, "case": case,
                            "temperature": temperature, "seed": seed, "expected": expected,
                            "content": content, "reasoning": message.get("reasoning_content"),
                            "correct": _score(content, expected),
                            "finish_reason": result["choices"][0]["finish_reason"],
                            "usage": result["usage"], "timings": timings,
                            "system_fingerprint": result["system_fingerprint"],
                        })
            catalog = _request(backend.base_url + "/models")["data"]
            resident = [m for m in catalog if m["status"]["value"] == "loaded"]
            assert len(resident) == 1 and resident[0]["id"] == NATIVE_MODEL, resident
            profiles[profile] = {"args": resident[0]["status"]["args"],
                                 "context_length": resident[0]["context_length"], "gpu": _gpu()}
            assert profiles[profile]["context_length"] == 131072
            args = profiles[profile]["args"]
            for key, value in {"--flash-attn": "off", "--cache-type-k": "q8_0",
                               "--cache-type-v": "f16", "--fit": "off"}.items():
                assert args[args.index(key) + 1] == value, args
            assert args[args.index("--spec-type") + 1] == ("none" if profile == "off"
                                                        else "draft-mtp"), args
            print(profile, {lang: statistics.mean(r["correct"] for r in rows
                                                  if r["profile"] == profile
                                                  and r["language"] == lang)
                            for lang in ("en", "es")})
        scores = {(profile, lang): statistics.mean(
            r["correct"] for r in rows if r["profile"] == profile and r["language"] == lang)
            for profile in ("off", "mtp") for lang in ("en", "es")}
        effects = {lang: scores["mtp", lang] - scores["off", lang] for lang in ("en", "es")}
        report["effects"] = effects
        report["additional_spanish_effect"] = effects["es"] - effects["en"]
        report["greedy_output_differences"] = [
            {"language": a["language"], "case": a["case"], "off": a["content"], "mtp": b["content"]}
            for a in rows if a["profile"] == "off" and a["temperature"] == 0
            for b in rows if b["profile"] == "mtp" and b["temperature"] == 0
            and a["language"] == b["language"] and a["case"] == b["case"]
            and a["content"] != b["content"]]
        assert all(r["finish_reason"] == "stop" for r in rows), "Truncated output in quality battery"
        assert all(r["correct"] for r in rows if r["profile"] == "off"), (
            "Non-drafting baseline failed reference tasks", str(report_path))
        assert any(r["timings"].get("draft_n_accepted", 0) > 0
                   for r in rows if r["profile"] == "mtp"), "MTP accepted no draft tokens"
        assert all(effect >= 0 for effect in effects.values()), (
            "Observed drafting quality regression", effects, str(report_path))
    finally:
        try:
            stop_backend(backend)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print("Quality report:", report_path)
