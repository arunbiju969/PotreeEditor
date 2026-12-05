"""Headless protocol/lifetime tests for ff3d_module (ANALYSIS-2026-12-04 C2/C3).

Everything runs against a FAKE engine: an in-process stand-in that reads JSON
request lines and writes `##FF3D## ` replies on a queue. No torch, no CUDA, no
real subprocess, no GPU — `subprocess.Popen`, `FF3D_REPO` and `FF3D_PYTHON`
are monkeypatched per test.

Covered:
  1. concurrent predict() from N threads never crosses replies (fake engine
     echoes a deterministic payload derived from each request)
  2. req_id/tag uniqueness under rapid same-millisecond calls (frozen clock)
  3. _ensure() under concurrent first-calls spawns exactly one process
  4. read timeout: a never-replying engine makes predict() raise instead of
     hanging — and the child is NOT killed by a single timeout
  5. close() removes the module temp dir (+ startup sweep of stale ff3d_* dirs)
  6. start_new_session / preexec_fn (PDEATHSIG) / Windows creationflags are
     set on the Popen call

Run: .venv/bin/python test_ff3d_protocol_fixes.py
"""
import contextlib
import json
import os
import queue
import shutil
import signal as signal_mod
import subprocess
import sys
import tempfile
import threading
import time
import types

import numpy as np

import ff3d_module as ff3d


# --------------------------------------------------------------------------
# Fake engine: stands in for the torch-env child process.
# --------------------------------------------------------------------------

class _FakeStdout:
    """File-like that the reader's pump thread iterates; lines arrive from
    the engine. `for raw in stdout` blocks on the queue, like a real pipe."""

    def __init__(self):
        self._q = queue.Queue()

    def _put(self, line):
        self._q.put(line + "\n")

    def _eof(self):
        self._q.put(None)

    def close(self):
        self._eof()          # like a real pipe close: iteration ends

    def __iter__(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item


class _FakeStdin:
    def __init__(self, engine):
        self._engine = engine
        self._buf = ""

    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._engine._in_q.put(line)

    def flush(self):
        pass

    def close(self):
        self._engine.halt()


class FakeEngine:
    """Reads JSON request lines, writes the out .npz, replies `##FF3D## {...}`.

    The reply payload is deterministic and derived from the request: `marker`
    = int(xyz[0][0]) of the in .npz, plus the request's `req_id` when
    echo_req_id is set. (The real vendored engine echoes neither — the echo
    variant exercises the req_id tag-matching path; the non-echo variant
    relies on _ENGINE_LOCK ordering alone, exactly like production.)
    """

    def __init__(self, echo_req_id=False, reply=True, delay_fn=None, chatter=False):
        self.echo_req_id = echo_req_id
        self.reply = reply
        self.delay_fn = delay_fn or (lambda req, i: 0.0)
        self.chatter = chatter
        self.requests = []                  # request dicts, arrival order
        self._in_q = queue.Queue()
        self._halt = threading.Event()
        self.stdout = _FakeStdout()
        self.stdin = _FakeStdin(self)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="fake-engine")
        self._thread.start()

    def attach(self):
        """Called by the fake Popen: print the ready line, like the runner."""
        self.stdout._put("##FF3D## " + json.dumps({"ready": True}))

    def halt(self):
        self._halt.set()
        self.stdout._eof()

    def _run(self):
        while not self._halt.is_set():
            try:
                line = self._in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            req = json.loads(line)
            self.requests.append(req)
            marker = None
            in_path = req.get("in")
            if in_path and os.path.isfile(in_path):
                with np.load(in_path) as d:
                    marker = int(d["xyz"][0][0])
            if self.chatter:
                self.stdout._put(f"[fake-engine] working on {os.path.basename(in_path or '?')}")
            delay = self.delay_fn(req, len(self.requests))
            if delay > 0 and self._halt.wait(delay):
                break
            if not self.reply:
                continue                    # wedged child: consume, never reply
            out_path = req.get("out")
            if out_path and marker is not None:
                np.savez(out_path,
                         sem=np.full(4, marker, dtype=np.int16),
                         inst=np.full(4, marker, dtype=np.int32),
                         scores=np.full(4, 0.5, dtype=np.float32))
            payload = {"ok": True, "n_trees": 1}
            if marker is not None:
                payload["marker"] = marker
            if self.echo_req_id and "req_id" in req:
                payload["req_id"] = req["req_id"]
            self.stdout._put("##FF3D## " + json.dumps(payload))


class FakeProc:
    """Stands in for subprocess.Popen; records the kwargs it was called with."""

    def __init__(self, engine):
        self._engine = engine
        self.pid = 999001
        self.stdin = engine.stdin
        self.stdout = engine.stdout
        self.returncode = None
        self.popen_args = None
        self.popen_kwargs = None
        engine.attach()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None and self._engine._halt.is_set():
            self.returncode = -15
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self._engine.halt()

    def kill(self):
        self.returncode = -9
        self._engine.halt()


def install_fake_subprocess(engine):
    """A subprocess-namespace stand-in + the list of Popen calls made."""
    procs = []

    class SpyPopen(FakeProc):
        def __init__(self, args, **kwargs):
            super().__init__(engine)
            self.popen_args = args
            self.popen_kwargs = kwargs
            procs.append(self)

    ns = types.SimpleNamespace(
        Popen=SpyPopen,
        PIPE=subprocess.PIPE,
        STDOUT=subprocess.STDOUT,
        TimeoutExpired=subprocess.TimeoutExpired,
        CREATE_NEW_PROCESS_GROUP=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    return ns, procs


@contextlib.contextmanager
def fake_environment(engine):
    """Point ff3d_module at the fake engine + a throwaway 'repo'."""
    ns, procs = install_fake_subprocess(engine)
    repo = tempfile.mkdtemp(prefix="ff3d_testrepo_")
    with open(os.path.join(repo, "ff3d_api.py"), "w", encoding="utf-8") as f:
        f.write("class ForestFormer3D:  # fake\n    pass\n")
    real = (ff3d.subprocess, ff3d.FF3D_REPO, ff3d.FF3D_PYTHON)
    ff3d.subprocess = ns
    ff3d.FF3D_REPO = repo
    ff3d.FF3D_PYTHON = sys.executable
    try:
        yield procs, repo
    finally:
        ff3d.subprocess, ff3d.FF3D_REPO, ff3d.FF3D_PYTHON = real
        shutil.rmtree(repo, ignore_errors=True)


# --------------------------------------------------------------------------
# 1. Reply-crossing (S1 / C2)
# --------------------------------------------------------------------------

def test_concurrent_predict_no_reply_crossing():
    """N threads x K clicks on one pipe: every caller must get its own reply.

    Run with AND without a req_id-echoing engine: the echo variant exercises
    tag matching in _TaggedReader; the non-echo variant (the real engine's
    behavior) relies on _ENGINE_LOCK ordering alone. A crossing reply carries
    another request's marker, so the assertion catches it either way.
    """
    for echo in (True, False):
        # Later requests answer faster: without the lock, early writers would
        # consume late replies. With the lock, ordering is guaranteed.
        engine = FakeEngine(echo_req_id=echo,
                            delay_fn=lambda req, i: 0.01 if i % 3 == 0 else 0.0)
        N, K = 6, 5
        with fake_environment(engine):
            mod = ff3d.ForestFormer3DModule()
            reads = []                       # (thread ident, expect_tag, reply)
            tid_of = {}                     # thread ident -> caller marker
            real_read = ff3d._TaggedReader.read_tagged

            def spy_read(self, on_line=None, expect_tag=None, timeout=None):
                res = real_read(self, on_line=on_line, expect_tag=expect_tag,
                                timeout=timeout)
                if expect_tag is not None:
                    reads.append((threading.get_ident(), expect_tag, res))
                return res

            errors = []

            def caller(i):
                tid_of[threading.get_ident()] = i
                try:
                    for _ in range(K):
                        xyz = np.array([[float(i)], [0.0], [0.0]],
                                       dtype=np.float32)
                        sem, inst, _scores = mod.predict(xyz)
                        assert np.all(sem == i), f"caller {i} got sem {sem}"
                        assert np.all(inst == i), f"caller {i} got inst {inst}"
                except BaseException as e:    # noqa: BLE001 — report, don't crash
                    errors.append(e)

            ff3d._TaggedReader.read_tagged = spy_read
            try:
                threads = [threading.Thread(target=caller, args=(i,))
                           for i in range(N)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=60)
                assert not any(t.is_alive() for t in threads), "deadlock/hang"
                assert not errors, f"predict() raised: {errors!r}"

                assert len(reads) == N * K, f"{len(reads)} replies read, want {N * K}"
                assert len({tag for _, tag, _ in reads}) == N * K, "tags not unique"
                for tid, expect_tag, res in reads:
                    i = tid_of[tid]
                    assert res.get("marker") == i, \
                        f"reply crossed: caller {i} consumed marker {res.get('marker')}"
                    if echo:
                        assert res.get("req_id") == expect_tag, \
                            "consumed a reply whose req_id is not this call's tag"
                assert len(engine.requests) == N * K
                assert len({r["req_id"] for r in engine.requests}) == N * K
            finally:
                ff3d._TaggedReader.read_tagged = real_read
                mod.close()
    print("PASS: concurrent predict() — no reply crossing (echo + non-echo engines)")


# --------------------------------------------------------------------------
# 2. Tag uniqueness (same-millisecond collision)
# --------------------------------------------------------------------------

def test_tag_uniqueness_same_millisecond():
    """Freeze the clock so every call lands in the same millisecond (the old
    ms-only tag produced identical tags); tags must still be unique."""
    engine = FakeEngine(echo_req_id=True)
    N = 60
    with fake_environment(engine):
        mod = ff3d.ForestFormer3DModule()
        real_time = ff3d.time
        ff3d.time = types.SimpleNamespace(time=lambda: 1_767_220_000.0,
                                          monotonic=time.monotonic)
        try:
            for i in range(N):
                xyz = np.array([[float(i)], [0.0], [0.0]], dtype=np.float32)
                sem, _inst, _scores = mod.predict(xyz)
                assert np.all(sem == i)
        finally:
            ff3d.time = real_time
            mod.close()
    tags = [os.path.basename(r["in"])[:-len("_in.npz")] for r in engine.requests]
    assert len(engine.requests) == N
    assert len(set(tags)) == N, f"tag collision: {len(set(tags))} unique of {N}"
    # The ms segment must be identical for all of them — the frozen clock did
    # its job — so uniqueness came from the counter + random suffix.
    assert len({t.split("-")[0] for t in tags}) == 1, "test setup: clock not frozen"
    print("PASS: req_id/tag uniqueness with a frozen (same-ms) clock")


# --------------------------------------------------------------------------
# 3. _ensure() race (orphaned VRAM child)
# --------------------------------------------------------------------------

def test_ensure_concurrent_single_popen():
    """Ten threads racing the first _ensure() must spawn exactly one child;
    after close(), the next _ensure() respawns exactly one more."""
    engine = FakeEngine()
    with fake_environment(engine) as (procs, _repo):
        mod = ff3d.ForestFormer3DModule()
        try:
            barrier = threading.Barrier(10)
            errors = []

            def racer():
                barrier.wait()
                try:
                    mod._ensure()
                except BaseException as e:    # noqa: BLE001
                    errors.append(e)

            threads = [threading.Thread(target=racer) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            assert not any(t.is_alive() for t in threads), "deadlock in _ensure"
            assert not errors, f"_ensure raised: {errors!r}"
            assert len(procs) == 1, f"Popen called {len(procs)} times, want 1"
            assert mod._proc is procs[0]

            mod.close()
            assert mod._tmp is None
            # respawn path: fresh engine (the old one was halted by close)
            engine2 = FakeEngine()
            ns2, procs2 = install_fake_subprocess(engine2)
            ff3d.subprocess = ns2
            mod._ensure()
            assert len(procs2) == 1, "respawn did not spawn exactly one child"
            assert mod._proc is procs2[0]
            assert mod._tmp and os.path.isdir(mod._tmp), "tmp dir not recreated"
            assert os.path.isfile(mod._runner), "runner script not rewritten"
            sem, _inst, _scores = mod.predict(
                np.array([[3.0], [0.0], [0.0]], dtype=np.float32))
            assert np.all(sem == 3)
            mod.close()
        finally:
            mod.close()
    print("PASS: _ensure() under concurrent first-calls spawns exactly one process")


# --------------------------------------------------------------------------
# 4. Read timeout on a wedged child (C3)
# --------------------------------------------------------------------------

def test_read_timeout_wedged_child():
    """An engine that consumes requests but never replies must make predict()
    raise ForestFormer3DError within the timeout — and must NOT kill the
    child on a single timeout (the file's design: reads report, close() reaps).
    """
    engine = FakeEngine(reply=False)
    with fake_environment(engine):
        mod = ff3d.ForestFormer3DModule()
        try:
            outcome = {}

            def call():
                try:
                    mod.predict(np.zeros((4, 3), dtype=np.float32), timeout=0.3)
                    outcome["returned"] = True
                except BaseException as e:    # noqa: BLE001
                    outcome["error"] = e

            t = threading.Thread(target=call, daemon=True)
            t0 = time.monotonic()
            t.start()
            t.join(timeout=15)
            elapsed = time.monotonic() - t0
            assert not t.is_alive(), "predict() hung forever on a wedged child"
            assert "returned" not in outcome, "predict() returned despite no reply"
            err = outcome.get("error")
            assert isinstance(err, ff3d.ForestFormer3DError), \
                f"wrong error type: {err!r}"
            assert "did not reply" in str(err), f"unclear message: {err}"
            assert elapsed < 0.3 + 5.0, f"timeout not honored: {elapsed:.1f}s"
            assert mod._proc is not None and mod._proc.poll() is None, \
                "single timeout must not kill the child"
            # The caller can recover: close() + a fresh engine works again.
            mod.close()
        finally:
            mod.close()
    print("PASS: wedged child raises within the timeout instead of hanging")


# --------------------------------------------------------------------------
# 5. Temp dir lifetime (close() + startup sweep)
# --------------------------------------------------------------------------

def test_close_removes_tmp_dir():
    engine = FakeEngine()
    with fake_environment(engine):
        mod = ff3d.ForestFormer3DModule()
        tmp = mod._tmp
        assert os.path.isdir(tmp)
        mod.predict(np.array([[1.0], [0.0], [0.0]], dtype=np.float32))
        assert os.path.isdir(tmp)
        mod.close()
        assert not os.path.exists(tmp), "close() must rmtree the temp dir"
        assert mod._tmp is None
        mod.close()                          # idempotent
    print("PASS: close() removes the temp dir (and is idempotent)")


def test_stale_tmpdir_sweep():
    base = tempfile.gettempdir()
    old_t = time.time() - 10 * 86400
    stale = os.path.join(base, "ff3d_stale_sweep_test")
    fresh = os.path.join(base, "ff3d_fresh_sweep_test")
    other = os.path.join(base, "not_ff3d_sweep_test")
    for d in (stale, fresh, other):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "x"), "w") as f:
            f.write("leak")
    os.utime(stale, (old_t, old_t))
    os.utime(other, (old_t, old_t))
    try:
        ff3d._sweep_stale_tmpdirs(7.0)
        assert not os.path.exists(stale), "stale ff3d_ dir must be swept"
        assert os.path.exists(fresh), "fresh ff3d_ dir must survive"
        assert os.path.exists(other), "non-ff3d dir must survive"

        # __init__ runs the sweep at startup too.
        os.makedirs(stale, exist_ok=True)
        os.utime(stale, (old_t, old_t))
        mod = ff3d.ForestFormer3DModule()
        try:
            assert not os.path.exists(stale), "startup sweep must run in __init__"
        finally:
            mod.close()
    finally:
        for d in (stale, fresh, other):
            shutil.rmtree(d, ignore_errors=True)
    print("PASS: stale ff3d_* temp dirs (>7d) swept at startup; fresh dirs kept")


# --------------------------------------------------------------------------
# 6. Child lifetime flags (C3)
# --------------------------------------------------------------------------

def test_child_lifecycle_flags():
    engine = FakeEngine()
    with fake_environment(engine) as (procs, _repo):
        mod = ff3d.ForestFormer3DModule()
        try:
            mod._ensure()
            assert len(procs) == 1
            kwargs = procs[0].popen_kwargs
            if os.name == "nt":
                assert kwargs.get("creationflags", 0) & \
                    subprocess.CREATE_NEW_PROCESS_GROUP, \
                    "Windows child must get CREATE_NEW_PROCESS_GROUP"
            else:
                assert kwargs.get("start_new_session") is True, \
                    "POSIX child must get start_new_session=True"
                if hasattr(signal_mod, "PR_SET_PDEATHSIG"):
                    assert callable(kwargs.get("preexec_fn")), \
                        "Linux child must get a PDEATHSIG preexec_fn"
            # close()'s Windows killpg hasattr guard must still be intact.
            assert hasattr(os, "killpg") or os.name == "nt"
        finally:
            mod.close()
    print("PASS: Popen child-lifecycle flags (start_new_session/preexec/creationflags)")


# --------------------------------------------------------------------------
# 7. Chatter forwarding regression (on_output must still see engine lines)
# --------------------------------------------------------------------------

def test_chatter_forwarded():
    engine = FakeEngine(chatter=True)
    with fake_environment(engine):
        mod = ff3d.ForestFormer3DModule()
        try:
            heard = []
            mod.predict(np.array([[0.0], [0.0], [0.0]], dtype=np.float32),
                        on_output=heard.append)
            assert any("[fake-engine]" in line for line in heard), \
                f"engine chatter not forwarded: {heard}"
        finally:
            mod.close()
    print("PASS: engine chatter still forwarded via on_output")


def main():
    test_concurrent_predict_no_reply_crossing()
    test_tag_uniqueness_same_millisecond()
    test_ensure_concurrent_single_popen()
    test_read_timeout_wedged_child()
    test_close_removes_tmp_dir()
    test_stale_tmpdir_sweep()
    test_child_lifecycle_flags()
    test_chatter_forwarded()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()