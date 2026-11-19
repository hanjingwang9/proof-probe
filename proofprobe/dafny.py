"""Run Dafny on an attempt and turn its output into labels.

Each attempt gets a status (verified / failed / malformed / timeout) and, for
failures, the list of reasons Dafny gave. Dafny's wording changed between
versions (3.x said "might not hold", 4.x says "could not be proved"), so the
patterns below accept both.
"""
import re
import os
import signal
import subprocess
import tempfile
from pathlib import Path

# (category, pattern). Order matters: the first match wins for each error line.
FAILURE_PATTERNS = [
    ("invariant_on_entry", r"invariant (could not be proved|might not hold) on entry"),
    ("invariant_not_maintained", r"invariant (could not be proved to be maintained|might not be maintained)"),
    ("postcondition", r"postcondition (could not be proved|might not hold)"),
    ("precondition", r"precondition (for this call )?(could not be proved|might not hold)"),
    ("assertion", r"assertion (could not be proved|might not hold)"),
    # Array/sequence bounds; Dafny words these several ways (seen in the pilot):
    # "index out of range", "index 0 out of range", "lower bound out of range",
    # "upper bound below lower bound or above length of array".
    ("index_out_of_range", r"index( \d+)? out of range|(lower|upper) bound (out of range|below lower bound)"),
    ("termination", r"(decreases (expression|clause)|cannot prove termination|might not terminate)"),
    ("timeout", r"timed out after"),
]

# Real error lines look like "attempt.dfy(7,14): Error: ...". Requiring "Error:" keeps the
# summary line ("finished with 1 verified, 2 errors") from being counted as a failure.
_ERROR_LINE = re.compile(r"^.*\bError: (.*)$", re.MULTILINE)
_SUMMARY = re.compile(r"finished with (\d+) verified, (\d+) errors?")
# Problems with the program text itself, before verification even starts.
_MALFORMED = re.compile(r"(parse errors? detected|resolution/type errors? detected)")


def classify_error(message):
    for category, pattern in FAILURE_PATTERNS:
        if re.search(pattern, message, re.IGNORECASE):
            return category
    return "other"


class DafnySetupError(RuntimeError):
    """Dafny itself is broken (e.g. Z3 missing). Not a property of the attempt."""


def parse_output(output, returncode=None):
    """Turn raw Dafny output into {status, reasons, n_verified, n_errors}."""
    # Setup problems are reported like ordinary errors ("1 resolution/type errors
    # detected"), so without this check every attempt would be labeled malformed.
    if "CLI: Error" in output or "Z3 is not found" in output:
        raise DafnySetupError(output.strip().splitlines()[0])
    if _MALFORMED.search(output):
        return {"status": "malformed", "reasons": [], "n_verified": 0, "n_errors": None}

    m = _SUMMARY.search(output)
    n_verified = int(m.group(1)) if m else None
    n_errors = int(m.group(2)) if m else None

    if re.search(r"\btime ?outs?\b|timed out", output, re.IGNORECASE):
        status = "timeout"
    elif m and n_errors == 0:
        status = "verified"
    elif m:
        status = "failed"
    else:
        # No summary line: something else went wrong (crash, unexpected format).
        status = "malformed"

    reasons = []
    if status in ("failed", "timeout"):
        for msg in _ERROR_LINE.findall(output):
            reasons.append(classify_error(msg))
    return {"status": status, "reasons": reasons, "n_verified": n_verified, "n_errors": n_errors}


def _kill_tree(pid):
    """Kill a process, its process group, and all its descendants (Dafny's Z3 solvers)."""
    todo, seen = [pid], []
    while todo:
        p = todo.pop()
        seen.append(p)
        kids = subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True).stdout.split()
        todo += [int(k) for k in kids]
    for p in reversed(seen):  # children first
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_dafny(program, dcfg):
    """Write the program to a temp file, run `dafny verify`, and parse the result."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "attempt.dfy"
        path.write_text(program)
        cmd = [
            dcfg["binary"],
            "verify",
            "--verification-time-limit",
            str(dcfg["verification_time_limit"]),
            str(path),
        ]
        # Own process group, so a timeout kills Dafny *and* its Z3 solver children.
        # (subprocess.run's timeout only kills Dafny; orphaned Z3s kept running at 100% CPU.)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=dcfg["timeout_seconds"])
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            proc.communicate()
            return {"status": "timeout", "reasons": [], "n_verified": None, "n_errors": None, "raw": ""}
        raw = out + err
        result = parse_output(raw, proc.returncode)
        result["raw"] = raw
        return result
