"""Mirror a script's printed output into codebase/reports/<name>.txt.

    from report_log import save_output
    save_output("scene_diagnostics_test")
"""

import atexit
import os
import sys

# REPORTS_DIR=<dir> redirects reports, so smoke tests on synthetic data cannot overwrite real ones.
REPORTS_DIR = os.environ.get("REPORTS_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def save_output(name):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, f"{name}.txt")
    console = sys.stdout
    f = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(console, f)

    def _close():
        sys.stdout = console
        f.close()
        print(f"\n[output saved to {os.path.relpath(path)}]")

    atexit.register(_close)
    return path
