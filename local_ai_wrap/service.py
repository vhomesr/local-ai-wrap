"""Windows service entry (requires pywin32)."""
from __future__ import annotations

import argparse
import threading

import servicemanager
import win32event
import win32service
import win32serviceutil

from .app import Wrap, load_config


class LocalAIWrapService(win32serviceutil.ServiceFramework):
    _svc_name_ = "local-ai-wrap"
    _svc_display_name_ = "local-ai-wrap"
    _svc_description_ = "Demand-driven passthrough for local inference services"

    def __init__(self, args):
        super().__init__(args)
        self.stop_event = win32event.CreateEvent(None, 0, 0, None)
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", default="local-ai-wrap.toml")
        # SCM passes no extra args; config path is baked into binPath by
        # install, recovered from the service image path if present.
        self.config = "local-ai-wrap.toml"
        for a in args[1:]:
            if a.startswith("--config="):
                self.config = a.split("=", 1)[1]

    def SvcStop(self):
        self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
        win32event.SetEvent(self.stop_event)

    def SvcDoRun(self):
        servicemanager.LogMsg(servicemanager.EVENTLOG_INFORMATION_TYPE,
                              servicemanager.PYS_SERVICE_STARTED,
                              (self._svc_name_, ""))
        wrap = Wrap(load_config(self.config))
        t = threading.Thread(target=wrap.serve, daemon=True)
        t.start()
        win32event.WaitForSingleObject(self.stop_event, win32event.INFINITE)


if __name__ == "__main__":
    win32serviceutil.HandleCommandLine(LocalAIWrapService)
