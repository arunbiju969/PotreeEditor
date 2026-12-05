"""ForestFormer3D as an in-app segmentation module.

Runs ForestFormer3D's Python API (ff3d_api.ForestFormer3D.predict_points) in a
persistent subprocess of the ff3d torch env — the app's own interpreter has
no torch, and the model (~10 GB VRAM when warm) is built once and reused for
every click. Protocol: one JSON line in {"req_id": tag, "in": npz_path,
"out": npz_path}, one JSON line out {"ok": ..., "n_trees": ...} (the vendored
engine ignores req_id; this module matches it on replies that carry one).

Every request is serialized by a module-level lock (write->read is atomic, so
replies cannot cross caller threads) and every read is bounded by a timeout,
so a wedged child raises instead of hanging callers forever.

The model sources are the vendored git submodule in ./vendor/ForestFormer3D
(pinned revision: forestformer3d.version; bootstrap: setup_ff3d.sh). Both
halves can be pointed elsewhere with environment variables, no code edit:

    FF3D_REPO    ForestFormer3D checkout   (default ./vendor/ForestFormer3D)
    FF3D_VENV    torch env prefix          (default ~/.venvs/ff3d)
    FF3D_PYTHON  interpreter in that env   (default <FF3D_VENV>/bin/python)

The checkpoint itself (work_dirs/clean_forestformer/epoch_3000_fix.pth, 220 MB)
is gitignored inside the submodule — see the setup script for fetching it.
"""
import itertools
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

# Exit codes that explain themselves once you know the cause.
_EXIT_HINTS = {
    -9: "SIGKILL, typically the kernel reclaiming memory — try Tiled Tract mode",
    -11: "segmentation fault in the CUDA path",
    9: "typically out of memory — try Tiled Tract mode",
    137: "SIGKILL (128+9), typically the kernel reclaiming memory — try Tiled Tract mode",
    139: "segmentation fault (128+11) in the CUDA path",
}


class ForestFormer3DError(RuntimeError):
    """Engine failure; `exit_code` is the child's status when it died outright."""

    def __init__(self, message: str, exit_code=None):
        super().__init__(message)
        self.exit_code = exit_code


# Prefix the runner script puts on every reply line it prints.
_TAG_PREFIX = "##FF3D## "

# Serializes every stdin->read cycle against the single engine child (C2).
# The engine has ONE pipe, so without this, thread A's reply can be consumed
# by thread B (crossed tree labels / FileNotFoundError). _ensure() is guarded
# by the same lock so two threads cannot both Popen() and orphan a ~6 GB VRAM
# child; predict()/predict_file() hold it for the whole write->read cycle.
# NOTE: the vendored runner never echoes req_id (verified against
# vendor/ForestFormer3D and the embedded _RUNNER), so THIS LOCK is the
# mechanism that prevents reply crossing; req_id matching in _TaggedReader is
# defense-in-depth for replies that do carry one (stale replies from
# timed-out requests are skipped instead of being consumed by the next call).
_ENGINE_LOCK = threading.Lock()

# Bounded read (C3): a wedged child must not hang callers forever. Generous
# default because tract runs legitimately take minutes; callers may pass
# timeout=... to predict()/predict_file().
_DEFAULT_READ_TIMEOUT = 1800.0

# Monotonic per-process counter mixed into every request tag so same-millisecond
# calls cannot collide on {tag}_in.npz (C2).
_TAG_COUNTER = itertools.count(1)


def _new_tag() -> str:
    """Unique per-request tag: millisecond clock + per-process counter + random
    suffix. The old tag was just ms-since-epoch, so two predict() calls in the
    same millisecond wrote the same {tag}_in.npz and raced."""
    return (f"{int(time.time() * 1000) % 10**9}"
            f"-{next(_TAG_COUNTER)}"
            f"-{uuid.uuid4().hex[:8]}")


def _pdeathsig_preexec() -> None:
    """preexec_fn (Linux): PR_SET_PDEATHSIG so the kernel SIGTERMs the child
    when this app dies — a crash must not orphan a ~6 GB VRAM process (C3).
    Best-effort: if libc/prctl is unavailable, start_new_session still keeps
    the child out of this app's process group. libc is pre-loaded at import
    (_LIBC) so this runs fork-safely — no dlopen/alloc in the child."""
    try:
        if _LIBC is not None:
            _LIBC.prctl(signal.PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


# Pre-load libc once (Linux only) so _pdeathsig_preexec never dlopens in the
# forked child. PR_SET_PDEATHSIG is a Linux-only signal constant.
_LIBC = None
if hasattr(signal, "PR_SET_PDEATHSIG"):
    try:
        import ctypes
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        _LIBC = None


def _child_lifecycle_kwargs() -> dict:
    """Popen kwargs giving the serial child its own session/process group and
    (on Linux) a parent-death signal, mirroring the platform-guard style
    close() already uses for killpg."""
    if os.name == "nt":
        # Windows: no setsid/PDEATHSIG; a new process group lets close()'s
        # terminate()/kill() path reach it (os.killpg is absent there, which
        # close() guards with hasattr — that guard keeps working).
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return {"creationflags": flags} if flags else {}
    kwargs = {"start_new_session": True}          # POSIX: own session/pgroup
    if hasattr(signal, "PR_SET_PDEATHSIG"):       # Linux only
        kwargs["preexec_fn"] = _pdeathsig_preexec
    return kwargs


def _sweep_stale_tmpdirs(max_age_days: float = 7.0) -> None:
    """Best-effort removal of ff3d_* temp dirs leaked by crashed app runs.
    close() now rmtree's its own dir; this catches the ones that never got
    there (kill -9, power loss). Never raises."""
    try:
        base = tempfile.gettempdir()
        cutoff = time.time() - max_age_days * 86400.0
        for name in os.listdir(base):
            if not name.startswith("ff3d_"):
                continue
            path = os.path.join(base, name)
            try:
                if os.path.isdir(path) and os.stat(path).st_mtime < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _candidates(paths):
    """Yield existing, absolute paths in priority order."""
    for p in paths:
        if not p:
            continue
        p = os.path.expanduser(p)
        if os.path.exists(p):
            return p
    return None


def _repo_root():
    return _candidates([
        os.environ.get("FF3D_REPO"),
        os.path.join(_HERE, "vendor", "ForestFormer3D"),
        "/run/media/neo/Omen/Projects/ForestFormer3D",   # legacy external checkout
    ])


def _interpreter():
    env = os.environ.get("FF3D_PYTHON")
    venv = os.environ.get("FF3D_VENV", os.path.expanduser("~/.venvs/ff3d"))
    return _candidates([
        env,
        os.path.join(venv, "bin", "python"),             # Linux / macOS
        os.path.join(venv, "Scripts", "python.exe"),     # Windows
    ])


def repo_root():
    """Absolute path of the resolved ForestFormer3D checkout (None if missing)."""
    return _repo_root()


FF3D_REPO = _repo_root()
FF3D_PYTHON = _interpreter()

_RUNNER = '''
import os, sys, json
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from ff3d_api import ForestFormer3D

_model = None
_model_key = None


def model_for(req):
    """Build the model once and reuse it; rebuild only when a model-level
    parameter (weights, device, voxel radius/step, score threshold) changes."""
    global _model, _model_key
    key = (req.get("config") or "", req.get("checkpoint") or "",
           req.get("device") or "cuda:0", float(req.get("radius", 16.0)),
           float(req.get("step_size", 6.0)), float(req.get("score_th", 0.4)))
    if _model is not None and _model_key == key:
        return _model
    kw = {}
    if req.get("config"):
        kw["config"] = req["config"]
    if req.get("checkpoint"):
        kw["checkpoint"] = req["checkpoint"]
    if req.get("device"):
        kw["device"] = req["device"]
    for name in ("radius", "step_size", "score_th"):
        if req.get(name) is not None:
            kw[name] = float(req[name])
    _model = ForestFormer3D(**kw)
    _model_key = key
    return _model


def _las_to_laz(las_path, chunk_size=2_000_000):
    if not las_path or not os.path.isfile(las_path) or las_path.lower().endswith(".laz"):
        return las_path
    import laspy
    laz_path = os.path.splitext(las_path)[0] + ".laz"
    tmp_laz = laz_path + ".tmp.laz"
    print(f"[LAZ] Compressing {os.path.basename(las_path)} -> {os.path.basename(laz_path)}...", flush=True)
    try:
        with laspy.open(las_path) as reader:
            expected_count = reader.header.point_count
            out_hdr = reader.header.copy()
            out_hdr.point_count = 0
            with laspy.open(tmp_laz, mode="w", header=out_hdr) as writer:
                for chunk in reader.chunk_iterator(chunk_size):
                    writer.write_points(chunk)
        with laspy.open(tmp_laz) as check:
            written_count = check.header.point_count
        if written_count != expected_count:
            raise RuntimeError(
                f"LAZ compression point count mismatch ({written_count} != {expected_count})"
            )
        os.replace(tmp_laz, laz_path)
        os.remove(las_path)
        print(f"[LAZ] Saved compressed output: {laz_path}", flush=True)
        return laz_path
    except Exception:
        try:
            if os.path.exists(tmp_laz):
                os.remove(tmp_laz)
        except OSError:
            pass
        raise


print("##FF3D## " + json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    try:
        mode = req.get("mode", "points")
        if mode == "points":
            ff = model_for(req)
            with np.load(req["in"]) as d:
                xyz = d["xyz"]
            sem, inst, scores = ff.predict_points(xyz)
            np.savez(req["out"], sem=sem.astype(np.int16), inst=inst.astype(np.int32),
                     scores=scores.astype(np.float32))
            out = {"ok": True, "n_trees": int(len(np.unique(inst[inst >= 0])))}
        elif mode == "tract":
            ff = model_for(req)
            las_out = ff.predict_tract(
                req["in"], req["out_dir"],
                tile_size=float(req.get("tile_size", 70.0)),
                overlap=float(req.get("overlap", 10.0)))
            las_out = _las_to_laz(las_out)
            out = {"ok": True, "out_las": las_out}
        else:  # single: one cylinder pass over the whole file
            ff = model_for(req)
            roi = req.get("roi")
            res = ff.predict(req["in"], roi=tuple(roi) if roi else None)
            stem = os.path.splitext(os.path.basename(req["in"]))[0]
            las_out = os.path.join(req["out_dir"], stem + "_ff3d_segmented.laz")
            ForestFormer3D.save_las(req["in"], res, las_out)
            out = {"ok": True, "out_las": las_out, "n_trees": int(res.n_trees)}
    except Exception as e:
        # str(e) alone hides which frame broke; keep the last frames so the
        # console message is actionable.
        import traceback
        tail = " | ".join(traceback.format_exc().strip().splitlines()[-4:])
        out = {"ok": False, "error": tail}
    print("##FF3D## " + json.dumps(out), flush=True)
'''


class _TaggedReader:
    """Pulls tagged replies off one child's stdout without blocking forever.

    `for line in stdout` never returns from a wedged child (C3), so a daemon
    pump thread moves lines into a queue and read_tagged() pulls with a
    timeout; on expiry the caller gets a ForestFormer3DError — the file's
    existing error style, with the _EXIT_HINTS table — instead of hanging.
    A single timeout does NOT kill the child, matching this file's design
    where reads only report and close() reaps; the caller can stop()/close()
    and the next predict() respawns.

    expect_tag: when given and a reply carries a `req_id` field that differs,
    that reply is stale (e.g. from an earlier timed-out request) and is
    skipped instead of consumed. Replies without req_id — the vendored
    runner's — are accepted as-is; _ENGINE_LOCK makes write->read atomic, so
    the first reply after a request is that request's.
    """

    def __init__(self, stdout, proc=None):
        self._stdout = stdout
        self._proc = proc
        self._lines = queue.Queue()
        self._pump_thread = threading.Thread(
            target=self._pump, name="ff3d-stdout-pump", daemon=True)
        self._pump_thread.start()

    def _pump(self):
        try:
            for raw in self._stdout:
                self._lines.put(raw)
        except Exception:
            pass                      # pipe broke / child died: EOF below
        self._lines.put(None)         # EOF sentinel

    def _stop_error(self, tail, prefix, wait=True):
        code = None
        if self._proc is not None:
            if wait:
                try:
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            code = self._proc.poll()
        hint = _EXIT_HINTS.get(code)
        detail = ""
        if code is not None:
            detail = f" (exit {code}" + (f": {hint}" if hint else "") + ")"
        last = tail[-1] if tail else ""
        return ForestFormer3DError(
            prefix + detail + (f" — last line: {last[:150]}" if last else ""),
            exit_code=code)

    def read_tagged(self, on_line=None, expect_tag=None, timeout=None):
        """Return the next reply dict, bounded by `timeout` (default
        _DEFAULT_READ_TIMEOUT). Everything else is the engine's own chatter
        (model build, per-tile lines, merge/stitch notes); `on_line` forwards
        it so a UI can show live progress."""
        budget = _DEFAULT_READ_TIMEOUT if timeout is None else timeout
        deadline = time.monotonic() + budget
        tail = deque(maxlen=2)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._stop_error(
                    tail,
                    f"ForestFormer3D engine did not reply within {budget:g}s "
                    "(wedged child; call stop() or close() to restart it)",
                    wait=False)
            try:
                raw = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise self._stop_error(
                    tail,
                    f"ForestFormer3D engine did not reply within {budget:g}s "
                    "(wedged child; call stop() or close() to restart it)",
                    wait=False)
            if raw is None:                       # EOF: the child died
                raise self._stop_error(
                    tail, "ForestFormer3D engine stopped")
            line = raw.strip()
            if line.startswith(_TAG_PREFIX):
                try:
                    reply = json.loads(line[len(_TAG_PREFIX):])
                except ValueError:
                    tail.append(line[:150])       # unparseable: treat as chatter
                    continue
                if (expect_tag is not None and "req_id" in reply
                        and reply.get("req_id") != expect_tag):
                    continue                      # stale reply: not ours
                return reply
            if line:
                tail.append(line)
                if on_line is not None:
                    on_line(line)


def _read_tagged(stdout, on_line=None, proc=None, expect_tag=None, timeout=None):
    """One-shot compatibility wrapper. The module now owns a long-lived
    _TaggedReader per child (created in _ensure); prefer that so a timed-out
    read doesn't leave a pump thread behind."""
    return _TaggedReader(stdout, proc=proc).read_tagged(
        on_line=on_line, expect_tag=expect_tag, timeout=timeout)


def compress_las_to_laz(las_path: str, *, delete_source: bool = True,
                        chunk_size: int = 2_000_000, on_output=None) -> str:
    """Stream an uncompressed .las file into a verified .laz file."""
    if not las_path or not os.path.isfile(las_path) or las_path.lower().endswith(".laz"):
        return las_path

    import laspy

    laz_path = os.path.splitext(las_path)[0] + ".laz"
    tmp_laz = laz_path + ".tmp.laz"
    if on_output:
        on_output(f"[LAZ] Compressing {os.path.basename(las_path)} -> {os.path.basename(laz_path)}...")

    try:
        with laspy.open(las_path) as reader:
            expected_count = reader.header.point_count
            out_hdr = reader.header.copy()
            out_hdr.point_count = 0
            with laspy.open(tmp_laz, mode="w", header=out_hdr) as writer:
                for chunk in reader.chunk_iterator(chunk_size):
                    writer.write_points(chunk)

        with laspy.open(tmp_laz) as check:
            written_count = check.header.point_count
        if written_count != expected_count:
            raise RuntimeError(
                f"LAZ compression point count mismatch ({written_count} != {expected_count})"
            )

        os.replace(tmp_laz, laz_path)
        if delete_source:
            os.remove(las_path)
        if on_output:
            on_output(f"[LAZ] Compressed {os.path.basename(las_path)} -> {os.path.basename(laz_path)}")
        return laz_path
    except Exception:
        try:
            if os.path.exists(tmp_laz):
                os.remove(tmp_laz)
        except OSError:
            pass
        raise


class ForestFormer3DModule:
    """Persistent ForestFormer3D worker; predict(xyz) blocks ~2-10 s."""

    def __init__(self):
        self._proc = None
        self._parallel_proc = None
        self._reader = None
        _sweep_stale_tmpdirs()          # clean up dirs leaked by crashed runs
        self._make_tmp()

    def _make_tmp(self):
        self._tmp = tempfile.mkdtemp(prefix="ff3d_")
        runner = os.path.join(self._tmp, "_ff3d_runner.py")
        with open(runner, "w", encoding="utf-8") as f:
            f.write(_RUNNER)
        self._runner = runner

    def _ensure(self):
        with _ENGINE_LOCK:
            self._ensure_locked()

    def _ensure_locked(self):
        """Spawn/refresh the engine child. _ENGINE_LOCK must be held: the
        re-check below is what stops two threads from both Popen-ing and
        orphaning a ~6 GB VRAM child (C2)."""
        if self._proc is not None and self._proc.poll() is None:
            return
        if FF3D_REPO is None:
            raise RuntimeError(
                "ForestFormer3D sources not found. Run ./setup_ff3d.sh, or "
                "git submodule update --init vendor/ForestFormer3D, or set FF3D_REPO.")
        if FF3D_PYTHON is None:
            raise RuntimeError(
                "ForestFormer3D torch env not found. Create ~/.venvs/ff3d "
                "(see vendor/ForestFormer3D/setup_linux.sh) or set FF3D_PYTHON.")
        if not os.path.isfile(os.path.join(FF3D_REPO, "ff3d_api.py")):
            raise RuntimeError(
                f"{FF3D_REPO} has no ff3d_api.py — the submodule is at a revision "
                "predating the Python API; run: git submodule update --remote vendor/ForestFormer3D")
        if self._tmp is None or not os.path.isdir(self._tmp):
            self._make_tmp()              # close() removed it
        env = dict(os.environ, PYTHONPATH=FF3D_REPO, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        self._reader = None
        self._proc = subprocess.Popen(
            [FF3D_PYTHON, self._runner],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env=env,
            cwd=FF3D_REPO, **_child_lifecycle_kwargs())
        self._reader = _TaggedReader(self._proc.stdout, proc=self._proc)
        ready = self._reader.read_tagged()   # blocks through model load (~6 s), bounded
        if not ready.get("ready"):
            raise RuntimeError("ForestFormer3D worker died on startup")

    def predict(self, xyz: np.ndarray, on_output=None, timeout: float = None):
        """xyz (N,3) float32 -> (sem int16, inst int32, scores float32).

        Serialized by _ENGINE_LOCK (C2) — one write->read cycle at a time, so
        replies cannot cross callers — and bounded by `timeout` (default
        _DEFAULT_READ_TIMEOUT, C3). The request carries a unique `req_id`
        tag; the vendored engine ignores it, but a reply that DOES echo one
        is matched against this call's tag, so a stale reply from a timed-out
        request can never be consumed as this call's answer.
        """
        with _ENGINE_LOCK:
            self._ensure_locked()
            tag = _new_tag()
            in_path = os.path.join(self._tmp, f"{tag}_in.npz")
            out_path = os.path.join(self._tmp, f"{tag}_out.npz")
            np.savez(in_path, xyz=np.asarray(xyz, dtype=np.float32))
            req = {"req_id": tag, "in": in_path, "out": out_path}
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            res = self._reader.read_tagged(on_output, expect_tag=tag,
                                           timeout=timeout)
            if not res.get("ok"):
                raise RuntimeError(f"ForestFormer3D failed: {res}")
            with np.load(out_path) as d:
                sem, inst, scores = d["sem"], d["inst"], d["scores"]
            os.remove(in_path)
            os.remove(out_path)
            return sem, inst, scores

    def predict_file(self, in_las: str, out_dir: str, mode: str = "tract", *,
                     tile_size: float = 70.0, overlap: float = 10.0,
                     roi=None, model: dict = None, workers: int = 1,
                     on_output=None, timeout: float = None) -> dict:
        """Full-pipeline run over a LAS/LAZ file (blocks for minutes on a tract).

        mode="tract"  tiles the cloud, runs each tile, merges and seam-stitches
                      -> <out_dir>/<stem>_entire_tract_stitched.laz
        mode="single" one cylinder pass over the whole file
                      -> <out_dir>/<stem>_ff3d_segmented.laz

        `model` optionally carries ForestFormer3D constructor overrides
        (config, checkpoint, device, radius, step_size, score_th); changing one
        rebuilds the warm model on the next request. `on_output` receives each
        engine log line — tile progress, merge, stitch — as it is printed.
        The serial path is serialized by _ENGINE_LOCK (C2) and bounded by
        `timeout` (default _DEFAULT_READ_TIMEOUT, C3); the parallel path uses
        its own processes and does not touch the serial pipe.
        Returns the worker's reply: {"ok": True, "out_las": path, "n_trees": int|None}.
        """
        if mode == "tract" and int(workers) > 1:
            return self._predict_tract_parallel(
                in_las, out_dir, tile_size=tile_size, overlap=overlap,
                model=model, workers=int(workers), on_output=on_output)

        with _ENGINE_LOCK:
            self._ensure_locked()
            os.makedirs(out_dir, exist_ok=True)
            payload = {"req_id": _new_tag(),
                       "mode": mode,
                       "in": os.path.abspath(in_las),
                       "out_dir": os.path.abspath(out_dir),
                       "tile_size": float(tile_size),
                       "overlap": float(overlap)}
            if roi:
                payload["roi"] = [float(v) for v in roi]
            for k, v in (model or {}).items():
                if v not in (None, ""):
                    payload[k] = v
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            res = self._reader.read_tagged(on_output,
                                           expect_tag=payload["req_id"],
                                           timeout=timeout)
            if not res.get("ok"):
                raise ForestFormer3DError(f"ForestFormer3D {mode} run failed: {res.get('error') or res}")
            return res

    def _predict_tract_parallel(self, in_las: str, out_dir: str, *,
                                tile_size: float = 70.0, overlap: float = 10.0,
                                model: dict = None, workers: int = 2,
                                on_output=None) -> dict:
        """Run parallel tract inference using run_parallel.py and finalize_parallel.py."""
        if FF3D_REPO is None or FF3D_PYTHON is None:
            raise RuntimeError("ForestFormer3D environment not found.")

        run_par_script = os.path.join(FF3D_REPO, "run_parallel.py")
        fin_par_script = os.path.join(FF3D_REPO, "finalize_parallel.py")
        if not os.path.isfile(run_par_script) or not os.path.isfile(fin_par_script):
            raise RuntimeError("run_parallel.py or finalize_parallel.py not found in ForestFormer3D.")

        os.makedirs(out_dir, exist_ok=True)
        cmd = [
            FF3D_PYTHON, "-u", run_par_script,
            "--input", os.path.abspath(in_las),
            "--output-dir", os.path.abspath(out_dir),
            "--workers", str(int(workers)),
            "--tile-size", str(float(tile_size)),
            "--tile-overlap", str(float(overlap)),
        ]
        if model:
            if model.get("config"):
                cmd.extend(["--config", str(model["config"])])
            if model.get("checkpoint"):
                cmd.extend(["--checkpoint", str(model["checkpoint"])])
            if model.get("radius") is not None:
                cmd.extend(["--radius", str(float(model["radius"]))])
            if model.get("step_size") is not None:
                cmd.extend(["--step-size", str(float(model["step_size"]))])
            if model.get("score_th") is not None:
                cmd.extend(["--score-th", str(float(model["score_th"]))])

        env = dict(
            os.environ,
            PYTHONPATH=FF3D_REPO,
            PYTHONUNBUFFERED="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUTF8="1",
        )
        if on_output:
            on_output(f"Launching ForestFormer3D with {workers} parallel workers...")

        self._parallel_proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=env, cwd=FF3D_REPO, start_new_session=True
        )
        for line in self._parallel_proc.stdout:
            line = line.strip()
            if line and on_output:
                on_output(line)
        self._parallel_proc.wait()
        rc = self._parallel_proc.returncode
        self._parallel_proc = None
        if rc != 0:
            raise ForestFormer3DError(f"Parallel tract workers failed (exit code {rc})", exit_code=rc)

        if on_output:
            on_output("Finalizing parallel tiles and seam stitching...")
        cmd_fin = [
            FF3D_PYTHON, "-u", fin_par_script,
            "--input", os.path.abspath(in_las),
            "--output-dir", os.path.abspath(out_dir),
            "--tile-size", str(float(tile_size)),
        ]
        self._parallel_proc = subprocess.Popen(
            cmd_fin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=env, cwd=FF3D_REPO, start_new_session=True
        )
        for line in self._parallel_proc.stdout:
            line = line.strip()
            if line and on_output:
                on_output(line)
        self._parallel_proc.wait()
        rc = self._parallel_proc.returncode
        self._parallel_proc = None
        if rc != 0:
            raise ForestFormer3DError(f"Finalize parallel tiles failed (exit code {rc})", exit_code=rc)

        base = os.path.splitext(os.path.basename(in_las))[0]
        stitched = os.path.join(out_dir, f"{base}_entire_tract_stitched.las")
        merged = os.path.join(out_dir, f"{base}_entire_tract_segmented.las")
        final_las = stitched if os.path.isfile(stitched) else merged
        final_laz = compress_las_to_laz(final_las, delete_source=True, on_output=on_output)
        return {"ok": True, "out_las": final_laz}

    def stop(self):
        """Cleanly abort any active run (parallel or single-worker)."""
        self.close()

    def close(self):
        """Terminate active processes so GPU VRAM is completely released and
        remove this module's temp dir (it used to leak on every shutdown).

        Waits briefly for an in-flight write->read cycle to finish
        (_ENGINE_LOCK); if one is still running after that, force-kills the
        children anyway — the blocked reader then gets its bounded
        ForestFormer3DError instead of hanging, and the next _ensure()
        respawns (recreating the temp dir)."""
        got_lock = _ENGINE_LOCK.acquire(timeout=5.0)
        try:
            if getattr(self, "_parallel_proc", None) is not None:
                p = self._parallel_proc
                self._parallel_proc = None
                if hasattr(os, "killpg"):
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                        p.wait(timeout=3)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                        except Exception:
                            pass
                else:
                    try:
                        p.terminate()
                        p.wait(timeout=3)
                    except Exception:
                        try:
                            p.kill()
                            p.wait(timeout=3)
                        except Exception:
                            pass

            proc, self._proc = self._proc, None
            self._reader = None
            if proc is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                try:
                    # the pump thread has seen EOF (child reaped above);
                    # release the pipe fd instead of leaving it to the GC
                    proc.stdout.close()
                except OSError:
                    pass

            tmp, self._tmp = self._tmp, None
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
        finally:
            if got_lock:
                _ENGINE_LOCK.release()


# One shared module per app process.
_module = None


def get_module() -> ForestFormer3DModule:
    global _module
    with _ENGINE_LOCK:
        if _module is None:
            _module = ForestFormer3DModule()
        return _module


def shutdown():
    """Stop the shared worker. Called from the app's closeEvent: the model runs
    in its own interpreter, so without this a run started seconds before
    quitting keeps the child (and ~6 GB of VRAM) alive after the window is gone.
    """
    global _module
    if _module is not None:
        _module.close()
        _module = None
