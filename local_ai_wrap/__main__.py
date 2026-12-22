"""CLI: serve | install | uninstall | check-config."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import discovery, lmstudio
from .app import ConfigError, Wrap, load_config

SERVICE_NAME = "local-ai-wrap"


def _validate(cfg, offline: bool) -> tuple[list[str], list[str]]:
    """Validate, live when LM Studio is reachable from here.

    The live rules need `lms`, so on a machine without LM Studio -- or in CI --
    they are skipped with a note instead of failing: check-config must stay
    usable as a pure config check. Discovery rules are static by nature (the live
    half is what /wrap/models reports), so they always run.
    """
    extra = discovery.validate(cfg)
    if cfg.lmstudio is None:
        errors, warnings = lmstudio.validate(cfg)
        return errors, warnings + extra
    rt = cfg.lmstudio
    if offline:
        errors, warnings = lmstudio.validate(cfg)
        return errors, warnings + extra + ["live checks skipped (--offline)"]
    if not Path(rt.bin).exists():
        errors, warnings = lmstudio.validate(cfg)
        return (errors,
                warnings + extra + [f"lmstudio not probed: no lms binary at {rt.bin}"])
    obs = lmstudio.observe(rt, lmstudio.LmsClient(rt))
    errors, warnings = lmstudio.validate(cfg, obs)
    if obs.probed:
        engine = obs.engines.get("want") or {}
        will = (obs.engines.get("vendor_selected")
                or obs.engines.get("selected") or {})
        # Both claims on one line: what the policy wants, and what LM Studio says
        # it will load with. When they differ the word "drift" is the whole
        # warning, so the pair has to be readable at a glance.
        loads_on = (f"{will.get('name')}@{will.get('version')}"
                    + (" per lms runtime ls" if obs.engines.get("vendor_selected")
                       else " per preferences file")) if will else "unknown"
        print("  lmstudio: "
              f"supervisor={_mode(obs)}"
              f"{' ' + str(obs.supervisor.get('version')) if obs.supervisor.get('version') else ''}, "
              f"engine={engine.get('name')}@{engine.get('version')}"
              f"{' (drift)' if obs.engines.get('drift') else ''} loads on {loads_on}, "
              f"catalog={obs.catalog_source or 'unavailable'} "
              f"(policy={rt.catalog_source}), "
              f"server={'up' if obs.server.get('running') else 'down'} on "
              f"{obs.server.get('port', rt.server_port)}"
              f" [server_ownership={rt.server_ownership}], "
              f"jit={'on' if obs.settings.get('justInTimeModelLoading') else 'off'}, "
              f"store={len(obs.store)} loaded={len(obs.loaded)}")
    return errors, warnings + extra


def _mode(obs) -> str:
    if not obs.running:
        return "stopped"
    return "llmster" if obs.supervisor.get("isDaemon") else "desktop-app"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="local-ai-wrap")
    ap.add_argument("command", choices=["serve", "install", "uninstall", "check-config"])
    ap.add_argument("--config", default="local-ai-wrap.toml")
    ap.add_argument("--offline", action="store_true",
                    help="with check-config: never run `lms`, validate the file only")
    args = ap.parse_args(argv)
    config_path = str(Path(args.config).resolve())

    if args.command == "check-config":
        cfg = load_config(config_path)
        auth = "enforced" if cfg.admin_required else "off"
        print(f"ok: {len(cfg.backends)} backend(s) "
              f"{[b.name for b in cfg.backends]} listen {cfg.listen_host}:{cfg.listen_port} "
              f"admin auth {auth}")
        # Consumer GET /v1/models is assembled from these, so the line that says
        # what will be listed is the one worth having in front of an operator
        # before a client starts asking for namespaced IDs that are not there.
        print("  discovery: "
              f"ttl={cfg.discovery.ttl_s}s timeout={cfg.discovery.timeout_s}s "
              + ", ".join(f"{b.name}[{b.namespace}]={b.discovery}"
                          for b in cfg.backends))
        errors, warnings = _validate(cfg, args.offline)
        for warning in cfg.warnings() + warnings:
            print(f"  warning: {warning}")
        for error in errors:
            print(f"  error: {error}", file=sys.stderr)
        if errors:
            print(f"fail: {len(errors)} error(s) in {config_path}", file=sys.stderr)
            return 2
        return 0

    if args.command == "serve":
        cfg = load_config(config_path)
        # Static only: an LM Studio outage must not stop the wrapper from
        # serving the backends it does own. Live problems are reported by the
        # management API and by check-config.
        errors, warnings = lmstudio.validate(cfg)
        warnings = warnings + discovery.validate(cfg)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            print(f"fail: {len(errors)} error(s) in {config_path}", file=sys.stderr)
            return 2
        Wrap(cfg).serve()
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
