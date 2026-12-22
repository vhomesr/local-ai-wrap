"""CLI: serve | install | uninstall | check-config."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .app import ConfigError, Wrap, load_config

SERVICE_NAME = "local-ai-wrap"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="local-ai-wrap")
    ap.add_argument("command", choices=["serve", "install", "uninstall", "check-config"])
    ap.add_argument("--config", default="local-ai-wrap.toml")
    args = ap.parse_args(argv)
    config_path = str(Path(args.config).resolve())

    if args.command == "check-config":
        cfg = load_config(config_path)
        auth = "enforced" if cfg.admin_required else "off"
        print(f"ok: {len(cfg.backends)} backend(s) "
              f"{[b.name for b in cfg.backends]} listen {cfg.listen_host}:{cfg.listen_port} "
              f"admin auth {auth}")
        for w in cfg.warnings():
            print(f"warning: {w}")
        return 0

    if args.command == "serve":
        Wrap(load_config(config_path)).serve()
        return 0

    if os.name != "nt":
        print("service install is Windows-only; use your init system elsewhere",
              file=sys.stderr)
        return 2

    if args.command == "uninstall":
        subprocess.run(["sc.exe", "stop", SERVICE_NAME], capture_output=True)
        r = subprocess.run(["sc.exe", "delete", SERVICE_NAME],
                           capture_output=True, text=True)
        print(r.stdout or r.stderr)
        return r.returncode

    # install: register as a Windows service running this interpreter.
    # The service body needs pywin32 to speak the SCM protocol; without it,
    # fall back to telling the operator the exact NSSM command.
    try:
        import win32serviceutil  # noqa: F401
        has_pywin32 = True
    except ImportError:
        has_pywin32 = False
    python = Path(sys.executable)
    pythonw = python.with_name("pythonw.exe")
    exe = str(pythonw if pythonw.exists() else python)
    if has_pywin32:
        binpath = (f'"{exe}" -m local_ai_wrap.service --config "{config_path}"')
        r = subprocess.run(
            ["sc.exe", "create", SERVICE_NAME, "binPath=", binpath,
             "start=", "auto", "DisplayName=", "local-ai-wrap"],
            capture_output=True, text=True)
        print(r.stdout or r.stderr)
        if r.returncode == 0:
            subprocess.run(["sc.exe", "description", SERVICE_NAME,
                            "Demand-driven passthrough for local inference services"])
            subprocess.run(["sc.exe", "start", SERVICE_NAME])
        return r.returncode
    print("pywin32 not installed; either `pip install pywin32` and rerun install, "
          "or register with NSSM:\n"
          f'  nssm install {SERVICE_NAME} "{exe}" '
          f'-m local_ai_wrap serve --config "{config_path}"\n'
          f"  nssm set {SERVICE_NAME} AppDirectory \"{Path(config_path).parent}\"\n"
          f"  nssm start {SERVICE_NAME}")
    return 1


def console_main() -> None:
    """Entry point for the console script and `python -m local_ai_wrap`."""
    try:
        raise SystemExit(main())
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    console_main()
