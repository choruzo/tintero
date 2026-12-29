"""Real pipes, process death, restart and sealed Linux descriptors. The sensors alone are simulated."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import server
from serve.memory import calibration, lease, profile
from serve.memory.launch import Attempt, Cancelled, DrainFailed
from serve.memory.policy import replay
from serve.test_memory_calibration import CARD
from serve.test_memory_mini import EDIT, TEAM
from serve.test_memory_observation import fixture
from serve.test_memory_profile import BW, CATALOG, MACHINE, fake_inventory

SEALING = all(hasattr(os, name) for name in ("memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING"))
requires_catalog = unittest.skipUnless(SEALING, "sealed prefix catalog requires Linux memfd")

SCRIPT = r"""
import json, os, sys, time
from pathlib import Path
env = os.environ
prefix = env.get("IK2_BATCH_PREFIX")
candidate = "IK2_REPORT_PLAN" in env
width = int(env["IK2_BATCH"])
failure = env.get("FAKE", "") if candidate else env.get("BASE", "")
ctx = int(sys.argv[sys.argv.index("--max-context")+1]) // width
address = "0000:03:00.0" if failure != "device" else "0000:05:00.0"
if not prefix:
    assert "IK2_BATCH_PREFIX_FILE" not in env
elif failure != "legacy":
    raw = Path(env["IK2_BATCH_PREFIX_FILE"]).read_bytes()
    assert raw == b"14," * 8191 + b"16\n"
    assert env["IK2_BATCH_PREFIX_TTL"] == "64" and env["IK2_BATCH_PREFIX_POLICY"] == "lru"
files = [str(p.readlink()) for p in Path("/proc/self/fd").glob("*") if int(p.name) > 2 and p.exists()]
with open("calls", "a") as out:
    print(json.dumps([os.getpid(), candidate, sys.argv, dict(env), files]), file=out)
if candidate:
    print("INFO plan_hip=715 plan_pci=%s prefix_step=%s chunk=%s plan_vram_bytes=%d plan_ram_bytes=100" %
          (address, env.get("IK2_PREFIX_STEP", 0), sys.argv[-1], 2**40 if failure=="plan" else 123), flush=True)
if failure == "duplicate": print("INFO plan_hip=715")
if failure == "die": sys.exit(7)
if failure == "stall": time.sleep(20)
if failure == "malformed":
    print("READY ??", flush=True)
    time.sleep(20)
if prefix and failure != "legacy":
    print("INFO batch_prefix=%s prefix_policy=lru prefix_ttl=64 prefix_device_mib=0" % prefix)
park = env.get("IK2_SLOT_PARK_MIB", "0")
experts = 100 if failure=="experts" else 3072
print("INFO engine=ik2 engine_kind=ik2 kv=fp8 ctx=%d gpus=1 cache_slots=%d dflash=0 mtp=0 live_lora=0 "
      "ablate=0 slot_disk_mib=0 lookup=0 slot_park_mib=%s experts_total=%d experts_vram=%d "
      "experts_ram=0 experts_disk=0" % (ctx, width, park, experts, experts))
print("READY %d stop" % (ctx if failure!="ctx" else 888) + (" multi=4" if width==4 else ""), flush=True)
if failure == "early_message":
    print("sample: café", flush=True)
for command in sys.stdin:
    if command.strip()=="QUIT": break
    if command.strip()=="FAIL": sys.exit(8)
"""


@unittest.skipUnless(sys.platform == "linux" and Path("/proc/self/fd").is_dir(), "Linux admission")
class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        worker = self.root / "worker"
        worker.write_text("#!" + sys.executable + "\n" + SCRIPT)
        worker.chmod(0o700)
        self.cfg, self.cmd = fixture(self.root)
        self.release = self.mock(server, "wait_gpu_release")
        self.proof = self.mock(calibration, "verify_process")
        self.mock(calibration, "validate", return_value=calibration.Calibrated(CARD, BW))
        self.samples = self.mock(profile, "inventory", side_effect=fake_inventory)
        self.mock(lease, "runtime_directory", return_value=self.root)
        self.output = io.StringIO()
        redirect = contextlib.redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def mock(self, module, name, **kwargs):
        p = patch.object(module, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def calls(self):
        return [json.loads(row) for row in (self.root / "calls").read_text().splitlines()]

    def controller(self):
        return server.memory_launch_options("apply", self.cfg, self.cmd[4], "fixture")["supervisor"]

    def start(self, mode="apply", ctrl=None, start=True):
        options = ({"supervisor": ctrl} if ctrl else
                   server.memory_launch_options(mode or "off", self.cfg, self.cmd[4], "fixture"))
        self.ctrl = options.get("supervisor", options.get("memory"))
        e = server.StrataEngine(*self.cmd, start=start, **options)

        def stop():
            if e.proc.pid:
                if e.alive():
                    e.close()
                if e.proc.poll() is None:
                    e.proc.kill()
                e.proc.wait(timeout=3)
                for pipe in (e.proc.stdin, e.proc.stdout):
                    if pipe:
                        pipe.close()
        self.addCleanup(stop)
        return e

    def test_off_and_shadow_have_the_same_child(self):
        off = self.start(None)
        off.close()
        self.assertNotIn("memory ", self.output.getvalue())
        with lease.claim():
            shadow = self.start("shadow")
            self.assertTrue(shadow.ready())
            self.assertEqual(self.calls()[0][1:], self.calls()[1][1:])
            self.assertEqual(off.info, shadow.info)
            log = self.ctrl.last
            self.assertEqual(replay(log["trace"])["decision"]["selected"], "share")
            self.assertIsNone(log["applied"])
            self.assertEqual(log["attempts"], 0)
            self.assertFalse(log["claimed"])
            self.proof.assert_not_called()

    def test_apply_requires_bound_worker_and_excludes_manual_grants(self):
        env = self.cmd[4]
        for proposed, key in ((dict(env), "fixture"), (env, "other"), (None, "")):
            with self.assertRaises(ValueError):
                server.memory_launch_options("apply", self.cfg, proposed, key)
        with patch.dict(env, {"IK2_BATCH_PREFIX": "copy"}), self.assertRaises(ValueError):
            self.controller()
        ctrl = self.controller()
        with self.assertRaises(ValueError):
            server.StrataEngine(*self.cmd, memory=object(), supervisor=ctrl, start=False)
        with self.assertRaises(ValueError):
            server.StrataEngine(*self.cmd[:4], dict(env), supervisor=ctrl, start=False)
        self.assertFalse((self.root / "calls").exists())

    def test_constraints_cannot_admit_an_override(self):
        for limit, reason in (({"quality": "original"}, "quality"),
                              ({"latency_ms": 1}, "latency"),
                              ({"limit_mib": {"ram": 1}}, "short:ram"),
                              ({"limit_mib": {"gpu": 1}}, "short:" + CARD.resource)):
            with self.subTest(limit=limit), patch.dict(self.cfg["memory_policy"], limit):
                worker = self.start()
                self.assertEqual(self.ctrl.last["applied"], "original")
                self.assertEqual(self.ctrl.last["attempts"], 1)
                self.assertIn(reason, self.ctrl.last["trace"]["decision"]["rejected"]["share"])
                self.assertNotIn("IK2_BATCH_PREFIX_FILE", self.calls()[-1][3])
                self.assertNotIn("IK2_SLOT_PARK_MIB", self.calls()[-1][3])
                self.assertTrue(server.Service._approved_only(SimpleNamespace(engine=worker)))
                worker.close()
        self.proof.assert_not_called()

    @requires_catalog
    def test_host_copy_without_page_permission(self):
        self.cfg["memory_policy"]["workload"]["share_pages"] = False
        worker = self.start()
        self.assertEqual(worker.info["batch_prefix"], "copy")
        self.assertEqual(self.ctrl.last["applied"], "copy")
        self.assertIn("page_permission", self.ctrl.last["trace"]["decision"]["rejected"]["share"])

    def test_unqualified_dispatch_preserves_the_original_process(self):
        # This is a process-boundary test on Linux. No GPU runtime is
        # required and a backend label must not cause a device probe.
        original = self.start(None)
        original.close()
        baseline = self.calls()[0][1:]
        with lease.claim():
            for backend, model, why in (
                ("hip", "qwen4", "model"), ("hip", "muse-glimmer-1.5", "model"),
                ("cuda", "inkling-2-mini", "backend"), ("metal", "inkling-2-mini", "backend"),
                ("sycl", "qwen4", "backend"),
            ):
                with self.subTest(backend=backend, model=model):
                    self.cfg.update(backend=backend, model_name=model)
                    worker = self.start()
                    self.assertTrue(worker.ready())
                    self.assertEqual(self.calls()[-1][1:], baseline)
                    self.assertEqual(worker.info, original.info)
                    log = self.ctrl.last
                    self.assertEqual((log["applied"], log["reason"], log["attempts"]), ("original", why, 1))
                    self.assertFalse(log["claimed"])
                    self.assertIsNone(log["trace"])
                    worker.close()
        self.assertEqual(len(self.calls()), 6)
        self.samples.assert_not_called()
        self.proof.assert_not_called()

    def test_unavailable_sealed_file_uses_unchanged_original(self):
        baseline = self.start(None)
        baseline.close()
        with patch.object(os, "memfd_create", create=True, side_effect=AttributeError("memfd_create")):
            worker = self.start()
        self.assert_no_catalog_start(worker)

    @requires_catalog
    def test_denied_seal_releases_catalog_but_keeps_host_lease(self):
        import fcntl
        self.start(None).close()
        real = fcntl.fcntl
        denied = []

        def guarded(fd, op, *args):
            if op == getattr(fcntl, "F_ADD_SEALS", 1033):
                denied.append(os.fstat(fd))
                raise PermissionError("test sealing failure")
            return real(fd, op, *args)

        with patch.object(fcntl, "fcntl", side_effect=guarded):
            worker = self.start()
        self.assertEqual(len(denied), 1)
        for entry in Path("/proc/self/fd").iterdir():
            with contextlib.suppress(FileNotFoundError):
                self.assertFalse(os.path.samestat(denied[0], entry.stat()))
        self.assert_no_catalog_start(worker)

    def assert_no_catalog_start(self, worker):
        self.assertTrue(worker.ready())
        before, after = self.calls()
        self.assertEqual(before[1:4], after[1:4])
        self.assertFalse(any("tintero-prefixes" in name for name in after[4]))
        self.assertTrue(any("tintero-memory-v1.lock" in name for name in after[4]))
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertEqual(self.ctrl.last["reason"], "catalog_unsupported")
        self.assertEqual(self.ctrl.last["attempts"], 1)
        self.assertTrue(self.ctrl.last["claimed"])
        self.proof.assert_not_called()
        with self.assertRaises(lease.Busy), lease.claim():
            pass
        worker.close()
        with lease.claim():
            pass

    @requires_catalog
    def test_receipt_lease_and_clean_logs(self):
        e = self.start()
        self.assertEqual(self.ctrl.last["reason"], "confirmed")
        self.assertEqual(self.ctrl.last["applied"], "share")
        self.assertEqual(e.info["slot_park_mib"], 212)
        self.assertEqual(e.info["batch_prefix"], "share")
        self.assertNotIn("IK2_BATCH_PREFIX", e.spawn[4])
        self.assertIsNone(server.engine_info_key(e))
        child = self.calls()[0]
        self.assertTrue(any("tintero-prefixes" in n for n in child[4]))
        self.assertTrue(any("tintero-memory-v1.lock" in n for n in child[4]))
        for marker in (CATALOG[:40].decode(), str(self.root), self.cmd[4][server.SCOPE], "TINTERO_PREFIX_SCOPE"):
            self.assertNotIn(marker, self.output.getvalue())
        with self.assertRaises(lease.Busy), lease.claim():
            pass
        with self.assertRaises(lease.Busy):
            self.start()
        self.assertEqual(len(self.calls()), 1)
        e.close()
        with lease.claim():
            pass

    def test_single_checkpoint_profile(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        e = self.start()
        self.assertTrue(e.ready())
        self.assertEqual(self.ctrl.last["applied"], "points")
        self.assertEqual((e.max_context, e.multi, e.info["prefix_step"]), (32768, 0, 4096))
        self.assertEqual({k: v for k, v in self.calls()[0][3].items() if k not in self.cmd[4]
                          and k != "LC_CTYPE"}, {"IK2_PREFIX_STEP": "4096", "IK2_REPORT_PLAN": "1"})

    def test_deferred_batch_size_is_independent_of_plan_eligibility(self):
        self.cmd[1].extend(["--gpus", "1"])
        e = self.start(start=False)
        server.unloaded_engine_facts(e, None, {"args": self.cmd[1]})
        self.assertEqual((e.max_context, e.multi, e.info.get("cache_slots")), (10240, 4, 4))
        self.assertEqual(e.info["engine_kind"], "ik2")
        self.samples.assert_not_called()
        e.set_context(12288 * e.info["cache_slots"])
        e.restart()
        self.assertEqual((e.max_context, e.multi), (12288, 4))
        self.assertEqual((self.ctrl.last["applied"], self.ctrl.last["reason"]), ("original", "command"))
        self.assertNotIn("batch_prefix", e.info)

    def test_deferred_geometry_follows_native_slot_precedence(self):
        ctrl = self.controller()
        self.cmd[1][:] = ["--ctx", "40960", "--model", "m", "--cache-slots", "1"]
        self.cmd[4]["IK2_BATCH"] = "8"
        self.assertEqual(ctrl.deferred(self.cmd), (5120, 8))
        for flag, value in (("--cache-slots", "8"), ("--max-context", "8192")):
            self.cmd[1].extend([flag, value])
            self.assertIsNone(ctrl.deferred(self.cmd))
            del self.cmd[1][-2:]
        self.cmd[1][-1] = "4"
        self.assertIsNone(ctrl.deferred(self.cmd))
        self.samples.assert_not_called()

    def test_ineligible_mini_apply_cannot_bypass_another_lease(self):
        self.cmd[4]["IK2_PREFIX_STEP"] = "0"
        with lease.claim():
            with self.assertRaises(lease.Busy):
                self.start()
            self.cfg.pop("memory_policy")
            with self.assertRaises(lease.Busy):
                self.start()
            self.assertFalse((self.root / "calls").exists())
        e = self.start()
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertEqual(self.ctrl.last["reason"], "policy_config")
        self.assertTrue(self.ctrl.last["claimed"])
        with self.assertRaises(lease.Busy), lease.claim():
            pass
        e.close()
        self.samples.assert_not_called()

    def test_missing_lease_directory_stops_managed_mini_only(self):
        with patch.object(lease, "runtime_directory", return_value=self.root / "missing"):
            with self.assertRaises(lease.Unusable):
                self.start()
            self.assertEqual(self.ctrl.last["reason"], "lease_unavailable")
            self.assertFalse((self.root / "calls").exists())
            self.start("shadow").close()
            self.cfg["backend"] = "metal"
            self.start().close()
            self.assertEqual(self.ctrl.last["reason"], "backend")
            self.assertFalse(self.ctrl.last["claimed"])
            self.assertEqual([x[1] for x in self.calls()], [False, False])

    def test_rollback_cannot_reuse_a_lease_inherited_by_a_helper(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "die"
        spawn = subprocess.Popen
        helpers = []

        def extra_writer(*args, **kwargs):
            if not helpers:
                # The helper and first worker share the same open file description.
                locked = kwargs["pass_fds"][0]
                helpers.append(spawn([sys.executable, "-c", "input()"], pass_fds=(locked,), stdin=subprocess.PIPE))
            return spawn(*args, **kwargs)

        try:
            with patch.object(subprocess, "Popen", side_effect=extra_writer), self.assertRaises(lease.Busy):
                self.start()
            self.assertEqual(len(self.calls()), 1)
            self.assertEqual(self.ctrl.last["attempts"], 1)
        finally:
            for helper in helpers:
                helper.communicate(b"\n", timeout=5)
        # A later load may use the original after exclusion is reestablished.
        self.start(ctrl=self.ctrl).close()
        self.assertEqual([x[1] for x in self.calls()], [True, False])
        self.assertEqual(self.samples.call_count, 2)

    def test_lost_lease_does_not_skip_reclaim_on_a_later_load(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "die"
        e = self.start(start=False)
        self.ctrl.reclaim_timeout = 0
        self.samples.side_effect = [fake_inventory(), replace(MACHINE, ram_usable=0)]
        with patch.object(lease, "claim", side_effect=[lease.claim(), lease.Busy()]):
            with self.assertRaises(lease.Busy):
                e.restart()
        with self.assertRaises(DrainFailed):
            e.restart()
        self.assertEqual(self.ctrl.last["reason"], "release_failed")
        self.assertEqual(self.samples.call_count, 2)
        self.assertEqual([x[1] for x in self.calls()], [True])
        with lease.claim():
            pass

    @requires_catalog
    def test_fallback_exactly_once_and_after_release(self):
        for fault, reason in (("ctx", "ready_geometry"), ("device", "engine_receipt"), ("experts", "expert_placement"),
                              ("plan", "underestimated"), ("malformed", "start_failed"),
                              ("duplicate", "start_failed"), ("legacy", "engine_receipt"),
                              ("die", "start_failed"), ("stall", "ready_timeout")):
            with self.subTest(fault=fault), contextlib.ExitStack() as cleanup:
                self.cmd[4]["FAKE"] = fault
                controller = self.controller()
                controller.timeout = 0.6 if fault == "stall" else 5
                self.release.reset_mock()
                self.release.side_effect = lambda pid: self.assertEqual(self.calls()[-1][0], pid)
                e = self.start(ctrl=controller)
                cleanup.callback(e.close)
                self.assertTrue(e.ready())
                self.assertEqual((e.max_context, e.multi), (10240, 4))
                self.assertEqual(controller.last["attempts"], 2)
                self.assertEqual(controller.last["applied"], "original")
                self.assertEqual(controller.last["reason"], reason)
                self.assertNotIn("batch_prefix", e.info)
                self.assertNotIn("plan_pci", e.info)
                a, b = self.calls()[-2:]
                self.assertEqual([a[1], b[1]], [True, False])
                self.assertEqual(a[2], b[2])
                self.assertEqual(b[3], self.cmd[4] | ({"LC_CTYPE": b[3]["LC_CTYPE"]} if "LC_CTYPE" in b[3] else {}))
                self.assertFalse(any("tintero-prefixes" in name for name in b[4]))
                self.release.assert_called_once_with(a[0])

    def test_reader_failure_drains_pending_worker(self):
        e = self.start(start=False)
        with patch.object(e, "_publish_ready", side_effect=RuntimeError("cannot start reader")):
            with self.assertRaisesRegex(RuntimeError, "cannot start reader"):
                e.restart()
        self.assertTrue(e.ended)
        self.assertFalse(e.protocol_ready)
        self.assertIsNotNone(e.proc.poll())
        self.assertTrue(e.proc.stdin.closed and e.proc.stdout.closed)
        self.release.assert_called_once_with(e.proc.pid)
        self.assertIsNone(self.ctrl.active)
        self.assertIsNone(self.ctrl.last["applied"])
        self.assertEqual(self.ctrl.last["reason"], "publication_failed")
        with lease.claim():
            pass

    def test_partial_reader_start_does_not_publish_candidate_facts(self):
        e = self.start(start=False)
        e.max_context, e.multi, e.info = 1234, 1, {"deferred": 1}
        start = threading.Thread.start

        def fail_reader(thread):
            if getattr(thread, "_target", None) == e._pump:
                raise RuntimeError("no reader")
            return start(thread)

        with patch.object(threading.Thread, "start", fail_reader):
            with self.assertRaisesRegex(RuntimeError, "no reader"):
                e.restart()
        self.assertEqual((e.max_context, e.multi, e.info), (1234, 1, {"deferred": 1}))
        self.assertFalse(e.can_stop or e.can_wrap or e.protocol_ready)
        self.assertTrue(e.ended)
        self.assertIsNone(self.ctrl.active)
        self.assertEqual(self.ctrl.last["reason"], "publication_failed")
        self.release.assert_called_once_with(e.proc.pid)
        e.restart()
        self.assertTrue(e.ready())
        self.assertEqual((e.max_context, e.multi), (10240, 4))
        self.assertNotIn("deferred", e.info)
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertEqual([x[1] for x in self.calls()], [True, False])

    def test_context_rollback_with_no_child_after_busy(self):
        e = self.start()
        e.shutdown()
        with lease.claim(), self.assertRaises(lease.Busy):
            e.restart()
        self.assertIsNone(e.proc.pid)
        self.release.reset_mock()
        e.shutdown()
        self.release.assert_not_called()
        e.restart()
        self.assertTrue(e.ready())
        self.assertEqual(len(self.calls()), 2)

    def test_release_failure_prevents_relaunch(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "die"
        self.release.side_effect = OSError("driver")
        with self.assertRaises(DrainFailed):
            self.start()
        with self.assertRaises(DrainFailed):
            self.start(ctrl=self.ctrl)
        self.assertEqual(len(self.calls()), 1)

    def test_driver_reclaims_memory_only_after_process_exit(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "die"
        self.samples.side_effect = [fake_inventory(), replace(MACHINE, cards=()), OSError(), fake_inventory()]
        e = self.start()
        self.assertTrue(e.ready())
        self.assertEqual(self.samples.call_count, 4)
        self.assertEqual([x[1] for x in self.calls()], [True, False])

    def test_no_retry_into_unreleased_memory(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "die"
        self.samples.side_effect = [fake_inventory(), replace(MACHINE, ram_usable=0)]
        ctrl = self.controller()
        ctrl.reclaim_timeout = 0
        with self.assertRaises(DrainFailed):
            self.start(ctrl=ctrl)
        with self.assertRaises(DrainFailed):
            self.start(ctrl=ctrl)
        self.assertEqual(len(self.calls()), 1)

    @requires_catalog
    def test_ready_rechecks_permissions_metadata_and_age(self):
        for expected in ("catalog_changed", "calibration_changed", "stale"):
            with self.subTest(expected):
                self.cfg, self.cmd = fixture(self.root, TEAM)
                self.samples.side_effect = fake_inventory
                if expected == "stale":
                    stale = replace(fake_inventory(), sampled_ns=time.monotonic_ns() - 10**9)
                    self.samples.side_effect = [fake_inventory(), stale, fake_inventory()]
                    self.proof.side_effect = None
                elif expected == "catalog_changed":
                    self.proof.side_effect = lambda *_: Path(self.cfg["memory_policy"]["catalog"]).write_bytes(
                        CATALOG.replace(b"14", b"16"))
                else:
                    self.proof.side_effect = lambda *_: (self.root / "test.json").write_text("{}")
                self.start().close()
                self.assertEqual(self.ctrl.last["reason"], expected)
                self.assertEqual([x[1] for x in self.calls()[-2:]], [True, False])

    def test_failure_of_both_arms(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4].update(FAKE="ctx", BASE="die")
        with self.assertRaisesRegex(RuntimeError, "exited before"):
            self.start()
        self.assertEqual(self.ctrl.last["attempts"], 2)
        self.assertIsNone(self.ctrl.last["applied"])
        self.assertEqual(self.ctrl.last["reason"], "original_failed")
        self.assertEqual(self.ctrl.last["prior_reason"], "ready_geometry")
        self.assertEqual(self.release.call_count, 2)
        with lease.claim():
            pass

    def wait_for_calls(self, count, timeout=5):
        # A fake worker opens the file before writing. Cancelling it as soon
        # as the name exists can leave an empty or truncated JSON record.
        path = self.root / "calls"
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if path.exists() and path.read_bytes().count(b"\n") >= count:
                return
            time.sleep(0.01)
        self.fail(f"missing completed worker startup record {count}")

    def test_no_retry_on_shutdown(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "stall"
        e = self.start(start=False)
        errors = []

        def load():
            try:
                e.restart()
            except (RuntimeError, ValueError, OSError) as exc:
                errors.append(exc)
        worker = threading.Thread(target=load)
        worker.start()
        self.wait_for_calls(1)
        self.assertFalse(e.ready())
        e.abort_start()
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertIsInstance(errors[0], Cancelled)
        self.assertFalse(e.alive())
        self.assertEqual(len(self.calls()), 1)

    def test_failed_first_load_can_be_retried(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4].update(FAKE="die", BASE="die")
        e = self.start(start=False)
        with self.assertRaisesRegex(RuntimeError, "exited before"):
            e.restart()
        server.Service._end_failed_load(SimpleNamespace(engine=e, vision=None))
        self.assertFalse(self.ctrl.cancel.is_set())
        self.cmd[4].pop("BASE")
        e.restart()
        self.assertTrue(e.ready())
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertTrue(self.ctrl.last["claimed"])
        self.assertEqual(len(self.calls()), 3)

    def test_cancel_between_confirm_and_publication(self):
        e = self.start(start=False)
        launch = self.ctrl._start

        def shutdown(*args):
            ready = launch(*args)
            e.abort_start()
            return ready
        self.ctrl._start = shutdown
        with patch.object(e, "_publish_ready", wraps=e._publish_ready) as publish, self.assertRaises(Cancelled):
            e.restart()
        publish.assert_not_called()
        self.assertFalse(e.protocol_ready)
        self.assertFalse(e.alive())
        self.assertTrue(e.proc.stdin.closed and e.proc.stdout.closed)
        self.release.assert_called_once_with(e.proc.pid)
        self.assertEqual(self.ctrl.last["reason"], "cancelled")
        self.assertIsNone(self.ctrl.last["applied"])
        self.assertIsNone(self.ctrl.active)
        with lease.claim():
            pass

    def test_inherited_pipe_does_not_block_restart(self):
        e = self.start()
        reader, proc = e._reader, e.proc
        held = os.open(f"/proc/{proc.pid}/fd/1", os.O_WRONLY)
        try:
            proc.kill()
            proc.wait(timeout=5)
            e.restart()
            self.assertTrue(reader.is_alive())
            self.assertEqual(self.ctrl.last["reason"], "worker_lost")
        finally:
            os.close(held)
            reader.join(timeout=3)
        self.assertFalse(reader.is_alive())
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(e.ready())

    def test_timeout_does_not_wait_for_an_unrelated_stdout_writer(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "stall"
        e = self.start(start=False)
        self.ctrl.timeout = 1.0
        errors = []
        writer_ready = threading.Event()
        expire = Attempt.expire

        def expire_after_write(attempt):
            # Keep the stalled worker alive until the test owns a second
            # writer. A slow test runner may otherwise miss /proc/<pid>.
            writer_ready.wait(timeout=10)
            expire(attempt)

        def load():
            try:
                e.restart()
            except (RuntimeError, ValueError, OSError) as exc:
                errors.append(exc)

        with patch.object(Attempt, "expire", expire_after_write):
            worker = threading.Thread(target=load)
            worker.start()
            try:
                self.wait_for_calls(1)
                proc = e.proc
                with os.fdopen(os.open(f"/proc/{proc.pid}/fd/1", os.O_WRONLY), "wb", buffering=0) as writer:
                    writer.write(b"NOTE partial")
                    self.ctrl.timeout = 5
                    writer_ready.set()
                    worker.join(timeout=6)
                    self.assertFalse(worker.is_alive())
            finally:
                writer_ready.set()
                worker.join(timeout=6)
        self.assertEqual(errors, [])
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(e.ready())
        self.assertEqual(self.ctrl.last["reason"], "ready_timeout")
        self.assertEqual([x[1] for x in self.calls()], [True, False])

    def test_handshake_leaves_next_line_for_the_reader(self):
        self.cfg, self.cmd = fixture(self.root, EDIT)
        self.cmd[4]["FAKE"] = "early_message"
        e = self.start()
        self.assertEqual(e.lines.get(timeout=3), "sample: café\n")

    def test_restore_context_after_transient_contention(self):
        e = self.start()
        svc = SimpleNamespace(engine=e, status_lock=threading.Lock(),
                              fifo=server.FairLock(4), unloaded=False, reload={"state": "waiting"})
        svc._restart_with = lambda n, slots: server.Service._restart_with(svc, n, slots)
        claim = self.ctrl._claim
        pending = [True]

        def contend(stack):
            if pending:
                pending.pop()
                raise lease.Busy("first claim busy")
            return claim(stack)

        with patch.object(self.ctrl, "_claim", side_effect=contend):
            server.Service._reload(svc, 10240, 12288)
        self.assertEqual(svc.reload["state"], "failed")
        self.assertIn("first claim busy", svc.reload["error"])
        self.assertNotIn("failed too", svc.reload["error"])
        self.assertEqual((e.max_context, e.multi), (10240, 4))
        self.assertTrue(e.ready())
        self.assertIs(self.ctrl.active, e.proc)
        self.assertEqual(len(self.calls()), 2)

    def test_stop_during_context_reload_blocks_the_rollback_start(self):
        e = self.start()
        e.spawn[4]["BASE"] = "stall"
        svc = SimpleNamespace(engine=e, loading=False, status_lock=threading.Lock(),
                              fifo=server.FairLock(4), unloaded=False, reload={"state": "waiting"})
        svc._restart_with = lambda n, slots: server.Service._restart_with(svc, n, slots)
        worker = threading.Thread(target=server.Service._reload, args=(svc, 10240, 12288))
        worker.start()
        self.wait_for_calls(2)
        server.Service.stop_loading(svc)
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(svc.reload["state"], "failed")
        self.assertFalse(e.alive())
        self.assertEqual(len(self.calls()), 2)

    def test_stop_blocks_future_starts_but_does_not_kill_ready_process(self):
        e = self.start()
        server.Service.stop_loading(SimpleNamespace(engine=e, loading=False))
        self.assertTrue(e.ready())
        e.close()
        with self.assertRaises(Cancelled):
            e.restart()

    def test_loss_of_original_and_competing_start(self):
        self.samples.side_effect = lambda: replace(MACHINE, ram_usable=0)
        e = self.start()
        self.assertEqual(self.ctrl.last["applied"], "original")
        e.proc.kill()
        e.proc.wait(timeout=5)
        self.samples.side_effect = fake_inventory
        with lease.claim(), self.assertRaises(lease.Busy):
            e.restart()
        self.assertEqual(len(self.calls()), 1)
        e.restart()
        self.assertEqual(self.ctrl.last["reason"], "worker_lost")
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertTrue(self.ctrl.last["claimed"])

    @requires_catalog
    def test_unloaded_replans_and_context_override_uses_original(self):
        e = self.start(start=False)
        server.unloaded_engine_facts(e, None, self.cfg)
        self.assertEqual((e.max_context, e.multi), (10240, 4))
        self.assertEqual((e.info["engine_kind"], e.info["cache_slots"]), ("ik2", 4))
        self.assertFalse((self.root / "calls").exists())
        self.samples.assert_not_called()
        e.restart()
        self.assertEqual(e.info["batch_prefix"], "share")
        e.shutdown()
        e.set_context(49152)
        e.restart()
        self.assertEqual(self.ctrl.last["reason"], "command")
        self.assertNotIn("batch_prefix", e.info)
        self.assertEqual(e.max_context, 12288)
        e.shutdown()
        e.set_context(40960)
        e.restart()
        self.assertEqual(e.info["batch_prefix"], "share")

    def test_native_batch_precedence_while_unloaded(self):
        ctrl = self.controller()
        self.cmd[1][3] = "49152"
        for slots in (None, "1", "4", "2"):
            self.cmd[4].pop("IK2_CACHE_SLOTS", None)
            if slots is not None:
                self.cmd[4]["IK2_CACHE_SLOTS"] = slots
            self.assertEqual(ctrl.deferred(self.cmd), (12288, 4) if slots != "2" else None)

    def test_persisted_context_change_before_first_load(self):
        # A previous /api/context changed the aggregate argument. It no
        # longer qualifies, but the native four-way division still applies.
        self.cmd[1][3] = "49152"
        self.cfg["args"] = self.cmd[1]
        e = self.start(start=False)
        server.unloaded_engine_facts(e, None, self.cfg)
        self.assertEqual((e.max_context, e.multi, e.info.get("cache_slots")), (12288, 4, 4))
        e.restart()
        self.assertEqual((e.max_context, e.multi), (12288, 4))
        self.assertEqual(self.ctrl.last["applied"], "original")
        self.assertEqual(self.ctrl.last["reason"], "command")
        self.assertNotIn("batch_prefix", e.info)

    def test_loss_latches_original_until_server_restart(self):
        e = self.start()
        e.proc.stdin.write("FAIL\n")
        e.proc.stdin.flush()
        e.proc.wait(timeout=5)
        self.assertFalse(e.alive())
        e.restart()
        self.assertEqual(self.ctrl.last["reason"], "worker_lost")
        self.assertNotIn("batch_prefix", e.info)
        self.assertEqual(len(self.calls()), 2)
        e.close()
        e.restart()
        self.assertEqual(self.ctrl.last["applied"], "original")

    @requires_catalog
    def test_catalog_change_and_postload_pressure(self):
        e = self.start()
        e.close()
        Path(self.cfg["memory_policy"]["catalog"]).write_bytes(CATALOG.replace(b"14", b"16"))
        e.restart()
        self.assertEqual(self.ctrl.last["reason"], "catalog_changed")
        self.assertEqual(self.ctrl.last["applied"], "original")
        e.close()
        self.cfg, self.cmd = fixture(self.root, TEAM)
        self.samples.side_effect = [fake_inventory(), replace(MACHINE, ram_usable=0), fake_inventory()]
        self.start()
        self.assertEqual(self.ctrl.last["reason"], "ready_pressure")
        self.assertEqual(self.ctrl.last["attempts"], 2)

    @requires_catalog
    def test_domain_recheck_and_permission_revocation(self):
        # The offline cost helper is not the live worker boundary. Verify
        # rejection before opening a foreign file even when its bytes match.
        catalog = Path(self.cfg["memory_policy"]["catalog"])
        foreign = self.root / ("scope-" + "0" * 64)
        foreign.mkdir(mode=0o700)
        other = foreign / catalog.name
        other.write_bytes(CATALOG)
        other.chmod(0o600)
        with patch.dict(self.cfg["memory_policy"], {"catalog": str(other)}), \
                patch.object(profile, "_catalog", side_effect=AssertionError):
            e = self.start()
            self.assertEqual(self.ctrl.last["reason"], "catalog_domain")
            self.assertNotIn("batch_prefix", e.info)
            e.close()

        e = self.start()
        self.assertEqual(e.info["batch_prefix"], "share")
        e.close()
        catalog.chmod(0o700)
        with patch.object(profile, "_catalog", side_effect=AssertionError):
            e.restart()
        self.assertEqual(self.ctrl.last["reason"], "private_permissions")
        self.assertNotIn("batch_prefix", e.info)
        self.assertEqual([x[1] for x in self.calls()], [False, True, False])
        self.assertIsNone(self.ctrl.last["trace"])
        self.assertNotIn("IK2_SLOT_PARK_MIB", self.calls()[-1][3])

    def test_reentry_requires_the_same_authenticated_environment(self):
        e = self.start()
        e.close()
        previous = len(self.calls())
        original = e.spawn
        for changes in ({server.SCOPE: "f"*64}, {"IK2_SLOT_PARK_MIB": "256"}, {"IK2_BATCH": "1"}):
            with self.subTest(field=next(iter(changes))), patch.dict(original[4], changes):
                with self.assertRaises(ValueError):
                    e.restart()
                self.assertFalse(e.alive())
        self.assertEqual(len(self.calls()), previous)
        self.assertIs(self.cmd[4], original[4])

    @requires_catalog
    def test_sealed_input_must_match_the_authorized_catalog(self):
        # Simulate a bad handoff at readiness, independently of the
        # operator's still-valid private file.
        real = os.pread

        def changed(fd, count, offset):
            raw = real(fd, count, offset)
            return raw.replace(b"14", b"16") if raw == CATALOG else raw

        def released(pid):
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
            self.assertEqual(len(self.calls()), 1)

        self.release.side_effect = released
        with patch.object(os, "pread", side_effect=changed):
            e = self.start()
        self.assertEqual(self.ctrl.last["reason"], "sealed_catalog")
        first, fallback = self.calls()
        self.assertEqual([first[1], fallback[1]], [True, False])
        self.assertNotIn("batch_prefix", e.info)
        self.release.assert_called_once_with(first[0])
        self.assertNotIn("IK2_BATCH_PREFIX_FILE", fallback[3])
        self.assertTrue(any("tintero-prefixes" in name for name in first[4]))
        self.assertFalse(any("tintero-prefixes" in name for name in fallback[4]))
        for fd in Path("/proc/self/fd").iterdir():
            with contextlib.suppress(FileNotFoundError):
                self.assertNotIn("tintero-prefixes", os.readlink(fd))

    def test_domain_check_and_descriptor_check_are_both_required(self):
        path = Path(self.cfg["memory_policy"]["catalog"])
        path.unlink()
        for kind in ("fifo", "hardlink"):
            with self.subTest(kind=kind):
                if kind == "fifo":
                    os.mkfifo(path, 0o600)
                else:
                    other = self.root / "other"
                    other.write_bytes(CATALOG)
                    os.link(other, path)
                path.chmod(0o600)
                with patch.object(profile, "cuts", side_effect=AssertionError):
                    e = self.start()
                self.assertEqual(self.ctrl.last["applied"], "original")
                self.assertEqual(self.ctrl.last["reason"], "not_regular" if kind == "fifo" else "private_permissions")
                self.assertFalse(self.calls()[-1][1])
                e.close()
                path.unlink()
