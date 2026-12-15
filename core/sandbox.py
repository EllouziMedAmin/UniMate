"""Tier-1 Multi-OS jailed subprocess sandbox for student assignment execution (SPEC-02).

Supports whitelisted execution modes (`detect`, `python`, `ipynb`, `sql`, `r`, `cpp`, `java`,
`octave`) plus `CONFIRM`-gated `custom` commands inside `data/workspaces/<course>/<assign_id>/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

MAX_OUTPUT_BYTES = 16 * 1024
DEFAULT_TIMEOUT_S = 20
LONG_TIMEOUT_S = 60

VALID_MODES = ("detect", "python", "ipynb", "sql", "r", "cpp", "java", "octave", "custom")

_SECRET_ENV_SUBSTRINGS = (
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE_KEY",
)

_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
)


class PathEscapeError(ValueError):
    """Raised when a relative path attempts to escape the assignment workspace."""


@dataclass
class SandboxResult:
    ok: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: int = 0
    runtimes: Optional[dict[str, dict[str, Any]]] = None
    missing_runtime: bool = False
    install_hint: str = ""
    generated_files: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_ms": self.duration_ms,
            "generated_files": list(self.generated_files),
        }
        if self.runtimes is not None:
            out["runtimes"] = self.runtimes
        if self.missing_runtime:
            out["missing_runtime"] = True
        if self.install_hint:
            out["install_hint"] = self.install_hint
        if self.error:
            out["error"] = self.error
        return out


# -- Workspace path jail & hashing -------------------------------------------

def sanitize_segment(raw: str, *, fallback: str = "default") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "").strip()).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:64]


def resolve_workspace_dir(data_dir: Path | str, course_code: str, assign_id: str) -> Path:
    base = Path(data_dir).resolve() / "workspaces"
    c_seg = sanitize_segment(course_code, fallback="GEN")
    a_seg = sanitize_segment(assign_id, fallback="assign")
    return (base / c_seg / a_seg).resolve()


def resolve_jailed_path(workspace_dir: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``workspace_dir``; raise PathEscapeError on escape."""
    raw = (rel_path or "").strip()
    if not raw:
        raise PathEscapeError("Path escapes assignment workspace.")
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise PathEscapeError("Path escapes assignment workspace.")
    parts = [p for p in normalized.split("/") if p]
    if any(p == ".." for p in parts):
        raise PathEscapeError("Path escapes assignment workspace.")

    root = workspace_dir.resolve()
    candidate = (root / Path(*parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PathEscapeError("Path escapes assignment workspace.") from exc
    return candidate


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# -- Environment & runtime detection -----------------------------------------

def build_sanitized_env(workspace_dir: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    # Double-check no secret variables leaked
    for key in list(env.keys()):
        upper = key.upper()
        if any(tok in upper for tok in _SECRET_ENV_SUBSTRINGS):
            env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["MPLBACKEND"] = "Agg"
    env["UNIMATE_WORKSPACE"] = str(workspace_dir.resolve())
    return env


def detect_runtimes() -> dict[str, dict[str, Any]]:
    py = sys.executable or shutil.which("python") or shutil.which("python3") or ""
    rscript = shutil.which("Rscript") or ""
    cpp = shutil.which("g++") or shutil.which("clang++") or ""
    javac = shutil.which("javac") or ""
    java = shutil.which("java") or ""
    octave = shutil.which("octave-cli") or shutil.which("octave") or ""
    return {
        "python": {"available": bool(py), "path": py},
        "ipynb": {"available": bool(py), "path": py, "engine": "inproc-python-runner"},
        "sql": {"available": bool(py), "path": py, "engine": "sqlite3"},
        "r": {"available": bool(rscript), "path": rscript},
        "cpp": {"available": bool(cpp), "path": cpp},
        "java": {"available": bool(javac and java), "path": javac or java},
        "octave": {"available": bool(octave), "path": octave},
    }


def _cap_text(raw: bytes | str, limit_bytes: int = MAX_OUTPUT_BYTES) -> str:
    if isinstance(raw, str):
        data = raw.encode("utf-8", errors="replace")
    else:
        data = raw or b""
    if len(data) <= limit_bytes:
        return data.decode("utf-8", errors="replace")
    truncated = data[:limit_bytes].decode("utf-8", errors="replace")
    return f"{truncated}\n...[output truncated at {limit_bytes // 1024} KB]"


def _snapshot_files(workspace_dir: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    if not workspace_dir.exists():
        return snap
    root = workspace_dir.resolve()
    for p in root.rglob("*"):
        if p.is_file():
            try:
                st = p.stat()
                rel = p.relative_to(root).as_posix()
                snap[rel] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return snap


def _diff_generated_files(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> list[str]:
    changed = [rel for rel, meta in after.items() if before.get(rel) != meta]
    return sorted(changed)


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
) -> tuple[int, str, str, bool]:
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        return -1, "", _cap_text(str(exc)), False
    try:
        out_b, err_b = proc.communicate(timeout=timeout_s)
        return int(proc.returncode or 0), _cap_text(out_b), _cap_text(err_b), False
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        try:
            out_b, err_b = proc.communicate(timeout=3)
        except Exception:
            out_b = exc.output or b""
            err_b = exc.stderr or b""
        return -1, _cap_text(out_b), _cap_text(err_b), True


# -- Embedded lightweight runners for .ipynb and .sql ------------------------

_IPYNB_RUNNER_CODE = r"""
import io, json, sys, traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

nb_path = Path(sys.argv[1])
nb = json.loads(nb_path.read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
exec_count = 0
failed = False

for idx, cell in enumerate(nb.get("cells", [])):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
    exec_count += 1
    cell["execution_count"] = exec_count
    buf_out, buf_err = io.StringIO(), io.StringIO()
    outputs = []
    try:
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            exec(compile(src, f"{nb_path.name}:cell_{idx}", "exec"), ns)
    except Exception as exc:
        failed = True
        tb = traceback.format_exc()
        outputs.append({
            "output_type": "error",
            "ename": type(exc).__name__,
            "evalue": str(exc),
            "traceback": tb.splitlines(),
        })
        sys.stderr.write(f"[Cell {idx}] {tb}\n")
    out_text = buf_out.getvalue()
    err_text = buf_err.getvalue()
    if out_text:
        outputs.append({"output_type": "stream", "name": "stdout", "text": out_text.splitlines(keepends=True)})
        sys.stdout.write(out_text)
    if err_text:
        outputs.append({"output_type": "stream", "name": "stderr", "text": err_text.splitlines(keepends=True)})
        sys.stderr.write(err_text)
    cell["outputs"] = outputs
    if failed:
        break

nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(1 if failed else 0)
"""

_SQL_RUNNER_CODE = r"""
import json, sqlite3, sys
from pathlib import Path

sql_path = Path(sys.argv[1])
db_name = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else "workspace.db"
sql_text = sql_path.read_text(encoding="utf-8")

conn = sqlite3.connect(db_name)
conn.row_factory = sqlite3.Row
try:
    statements = []
    buf = ""
    for line in sql_text.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt:
                statements.append(stmt)
            buf = ""
    if buf.strip():
        statements.append(buf.strip())

    for stmt in statements:
        cur = conn.execute(stmt)
        if cur.description is not None:
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            print(json.dumps({"columns": cols, "row_count": len(rows), "rows": rows[:100]}, ensure_ascii=False))
    conn.commit()
finally:
    conn.close()
"""


# -- Main Tier-1 Sandbox Runner ----------------------------------------------

class Tier1Sandbox:
    """Tier-1 cross-OS jailed subprocess sandbox."""

    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir).resolve()

    def execute(
        self,
        *,
        course_code: str,
        assign_id: str,
        mode: str,
        entry_file: str = "",
        command: str = "",
        args: Optional[list[str]] = None,
        timeout_s: Optional[int] = None,
    ) -> SandboxResult:
        mode_clean = (mode or "").strip().lower()
        if mode_clean not in VALID_MODES:
            return SandboxResult(
                ok=False,
                exit_code=-1,
                error=f"Unsupported sandbox mode '{mode}'. Valid modes: {', '.join(VALID_MODES)}.",
            )

        if mode_clean == "detect":
            runtimes = detect_runtimes()
            return SandboxResult(ok=True, exit_code=0, runtimes=runtimes)

        workspace_dir = resolve_workspace_dir(self.data_dir, course_code, assign_id)
        workspace_dir.mkdir(parents=True, exist_ok=True)
        env = build_sanitized_env(workspace_dir)
        extra_args = [str(a) for a in (args or [])]
        before = _snapshot_files(workspace_dir)
        t0 = time.perf_counter()

        # Resolve entry file for non-custom modes
        target_path: Optional[Path] = None
        if mode_clean != "custom":
            if not entry_file.strip():
                return SandboxResult(ok=False, exit_code=-1, error=f"Mode '{mode_clean}' requires 'entry_file'.")
            try:
                target_path = resolve_jailed_path(workspace_dir, entry_file)
            except PathEscapeError as exc:
                return SandboxResult(ok=False, exit_code=-1, error=str(exc))
            if not target_path.exists() or not target_path.is_file():
                return SandboxResult(ok=False, exit_code=-1, error=f"Entry file not found in workspace: '{entry_file}'.")

        runtimes = detect_runtimes()

        if mode_clean == "python":
            eff_timeout = timeout_s or DEFAULT_TIMEOUT_S
            cmd = [sys.executable, str(target_path), *extra_args]
            code, out, err, timed_out = _run_subprocess(cmd, cwd=workspace_dir, env=env, timeout_s=eff_timeout)

        elif mode_clean == "ipynb":
            eff_timeout = timeout_s or LONG_TIMEOUT_S
            cmd = [sys.executable, "-c", _IPYNB_RUNNER_CODE, str(target_path)]
            code, out, err, timed_out = _run_subprocess(cmd, cwd=workspace_dir, env=env, timeout_s=eff_timeout)

        elif mode_clean == "sql":
            eff_timeout = timeout_s or DEFAULT_TIMEOUT_S
            db_arg = extra_args[0] if extra_args else "workspace.db"
            try:
                db_path = resolve_jailed_path(workspace_dir, db_arg)
            except PathEscapeError as exc:
                return SandboxResult(ok=False, exit_code=-1, error=str(exc))
            cmd = [sys.executable, "-c", _SQL_RUNNER_CODE, str(target_path), str(db_path)]
            code, out, err, timed_out = _run_subprocess(cmd, cwd=workspace_dir, env=env, timeout_s=eff_timeout)

        elif mode_clean == "r":
            r_bin = runtimes["r"]["path"]
            if not r_bin:
                return SandboxResult(
                    ok=False,
                    exit_code=-1,
                    missing_runtime=True,
                    install_hint=f"Install R (https://cran.r-project.org/) so `Rscript` is on PATH, then run: Rscript {entry_file}",
                    error="Rscript runtime is not installed on this machine (needs_local_run).",
                )
            eff_timeout = timeout_s or DEFAULT_TIMEOUT_S
            cmd = [r_bin, str(target_path), *extra_args]
            code, out, err, timed_out = _run_subprocess(cmd, cwd=workspace_dir, env=env, timeout_s=eff_timeout)

        elif mode_clean == "cpp":
            cpp_bin = runtimes["cpp"]["path"]
            if not cpp_bin:
                return SandboxResult(
                    ok=False,
                    exit_code=-1,
                    missing_runtime=True,
                    install_hint=f"Install g++ or clang++ on PATH, then compile and run: g++ -std=c++17 {entry_file} -o app && ./app",
                    error="C++ compiler (g++/clang++) is not installed on this machine (needs_local_run).",
                )
            out_bin = workspace_dir / ("_sandbox_cpp.exe" if sys.platform == "win32" else "_sandbox_cpp")
            c_code, c_out, c_err, c_to = _run_subprocess(
                [cpp_bin, "-std=c++17", str(target_path), "-o", str(out_bin)],
                cwd=workspace_dir,
                env=env,
                timeout_s=timeout_s or LONG_TIMEOUT_S,
            )
            if c_code != 0 or c_to:
                code, out, err, timed_out = c_code, c_out, c_err, c_to
            else:
                code, out, err, timed_out = _run_subprocess(
                    [str(out_bin), *extra_args],
                    cwd=workspace_dir,
                    env=env,
                    timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
                )

        elif mode_clean == "java":
            if not runtimes["java"]["available"]:
                return SandboxResult(
                    ok=False,
                    exit_code=-1,
                    missing_runtime=True,
                    install_hint=f"Install a JDK (javac + java) on PATH, then run: javac {entry_file} && java {Path(entry_file).stem}",
                    error="Java JDK (javac/java) is not installed on this machine (needs_local_run).",
                )
            javac = shutil.which("javac") or "javac"
            java = shutil.which("java") or "java"
            c_code, c_out, c_err, c_to = _run_subprocess(
                [javac, str(target_path)],
                cwd=workspace_dir,
                env=env,
                timeout_s=timeout_s or LONG_TIMEOUT_S,
            )
            if c_code != 0 or c_to:
                code, out, err, timed_out = c_code, c_out, c_err, c_to
            else:
                cls_dir = str(target_path.parent) if target_path else str(workspace_dir)
                cls_name = target_path.stem if target_path else ""
                code, out, err, timed_out = _run_subprocess(
                    [java, "-cp", cls_dir, cls_name, *extra_args],
                    cwd=workspace_dir,
                    env=env,
                    timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
                )

        elif mode_clean == "octave":
            oct_bin = runtimes["octave"]["path"]
            if not oct_bin:
                return SandboxResult(
                    ok=False,
                    exit_code=-1,
                    missing_runtime=True,
                    install_hint=f"Install GNU Octave so `octave-cli` is on PATH, then run: octave-cli --no-gui {entry_file}",
                    error="GNU Octave (octave-cli) is not installed on this machine (needs_local_run).",
                )
            eff_timeout = timeout_s or DEFAULT_TIMEOUT_S
            cmd = [oct_bin, "--no-gui", "--quiet", str(target_path), *extra_args]
            code, out, err, timed_out = _run_subprocess(cmd, cwd=workspace_dir, env=env, timeout_s=eff_timeout)

        else:  # custom (CONFIRM-gated by PolicyEngine)
            if not command.strip():
                return SandboxResult(ok=False, exit_code=-1, error="Mode 'custom' requires 'command'.")
            try:
                cmd_parts = shlex.split(command, posix=(sys.platform != "win32"))
            except ValueError as exc:
                return SandboxResult(ok=False, exit_code=-1, error=f"Invalid custom command syntax: {exc}")
            if sys.platform == "win32":
                cmd_parts = [
                    p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in {'"', "'"} else p
                    for p in cmd_parts
                ]
            if not cmd_parts:
                return SandboxResult(ok=False, exit_code=-1, error="Empty custom command.")
            eff_timeout = timeout_s or DEFAULT_TIMEOUT_S
            code, out, err, timed_out = _run_subprocess(
                [*cmd_parts, *extra_args],
                cwd=workspace_dir,
                env=env,
                timeout_s=eff_timeout,
            )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        after = _snapshot_files(workspace_dir)
        generated = _diff_generated_files(before, after)
        ok = (code == 0) and (not timed_out)
        err_msg = ""
        if timed_out:
            err_msg = f"Execution timed out after {timeout_s or (LONG_TIMEOUT_S if mode_clean == 'ipynb' else DEFAULT_TIMEOUT_S)}s."
        elif code != 0:
            err_msg = f"Process exited with code {code}."

        return SandboxResult(
            ok=ok,
            exit_code=code,
            stdout=out,
            stderr=err,
            timed_out=timed_out,
            duration_ms=elapsed_ms,
            generated_files=generated,
            error=err_msg,
        )


class DockerSandboxDriver:
    """Deferred Tier-2 Docker sandbox stub (UNIMATE_SANDBOX_TIER=1 default in V1)."""

    enabled: bool = os.getenv("UNIMATE_SANDBOX_TIER", "1").strip() == "2"

    def execute(self, *args: Any, **kwargs: Any) -> SandboxResult:
        return SandboxResult(
            ok=False,
            exit_code=-1,
            error="Tier-2 Docker sandbox is deferred in V1 (set UNIMATE_SANDBOX_TIER=1 to use Tier-1 sandbox).",
        )
