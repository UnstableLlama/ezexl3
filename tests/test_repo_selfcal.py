import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Keep the module import GPU-free (same convention as the other CLI tests).
if "torch" not in sys.modules:
    _mock_torch = MagicMock()
    _mock_torch.cuda.is_available.return_value = False
    _mock_torch.cuda.device_count.return_value = 0
    sys.modules["torch"] = _mock_torch
if "exllamav3" not in sys.modules:
    sys.modules["exllamav3"] = MagicMock()

import tempfile

from ezexl3 import cli, repo_plan, repo_selfcal


def _make_quant_dir(model_dir: str, name: str) -> str:
    path = os.path.join(model_dir, name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        f.write("{}")
    return path


class SelfcalPlanTests(unittest.TestCase):
    def test_sc_bpws_leave_plain_quant_queue(self):
        plan = repo_plan._plan_repo_bpws(["2", "3", "3.14"], sc_bpws={"3.14", "2"})
        self.assertEqual(plan["requested_selfcal"], ["2", "3.14"])
        self.assertEqual(plan["quant_integer_queue"], ["3"])
        self.assertEqual(plan["measure_queue"], ["2", "3", "3.14"])

    def test_sc_and_opt_on_same_bpw_conflict(self):
        with self.assertRaises(ValueError):
            repo_plan._plan_repo_bpws(
                ["4.5"], opt_bpws={"4.5"}, sc_bpws={"4.5"}
            )

    def test_sc_on_opt_donor_neighbor_conflict(self):
        # 4.5 with -opt needs plain 4 and 5; painting 5 with -sc would build a
        # different quant at the same output path.
        with self.assertRaises(ValueError):
            repo_plan._plan_repo_bpws(
                ["4.5", "5"], opt_bpws={"4.5"}, sc_bpws={"5"}
            )

    def test_plan_without_sc_keeps_existing_shape(self):
        plan = repo_plan._plan_repo_bpws(["4", "4.07"], opt_bpws={"4.07"})
        self.assertEqual(plan["requested_selfcal"], [])
        self.assertEqual(plan["quant_integer_queue"], ["4", "5"])


class SelfcalDiscoveryTests(unittest.TestCase):
    def test_trace_donor_prefers_highest_quant_at_or_above_min(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "2")
            _make_quant_dir(model_dir, "5")  # below the 6 bpw floor
            six = _make_quant_dir(model_dir, "6")
            eight = _make_quant_dir(model_dir, "8")
            os.makedirs(os.path.join(model_dir, "w-4"))  # ignored: no config
            self.assertEqual(repo_selfcal._find_trace_donor(model_dir), eight)
            os.remove(os.path.join(eight, "config.json"))
            self.assertEqual(repo_selfcal._find_trace_donor(model_dir), six)
            os.remove(os.path.join(six, "config.json"))
            self.assertIsNone(repo_selfcal._find_trace_donor(model_dir))

    def test_trace_donor_none_when_only_low_bpw_quants(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "2")
            _make_quant_dir(model_dir, "4.5")
            _make_quant_dir(model_dir, "5.5")
            self.assertIsNone(repo_selfcal._find_trace_donor(model_dir))

    def test_probe_anchor_is_lowest_integer_quant(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "2.5")  # fractional: not an anchor
            _make_quant_dir(model_dir, "4")
            three = _make_quant_dir(model_dir, "3")
            self.assertEqual(repo_selfcal._find_probe_anchor(model_dir), ("3", three))

    def test_probe_anchor_none_without_integer_quants(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "2.5")
            self.assertIsNone(repo_selfcal._find_probe_anchor(model_dir))

    def test_probe_anchor_skips_fine_quants(self):
        # A 6/8 bpw anchor injects noise below the fp16 KLD floor; better none
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "6")
            _make_quant_dir(model_dir, "8")
            self.assertIsNone(repo_selfcal._find_probe_anchor(model_dir))
            two = _make_quant_dir(model_dir, "2")
            self.assertEqual(repo_selfcal._find_probe_anchor(model_dir), ("2", two))


class SelfcalStageTests(unittest.TestCase):
    def _run(self, model_dir, sc_bpws, head_bits=None, run_script_fn=None, devices=None,
             frac_bpws=None, has_mtp=False, trace=None):
        script_calls = []
        quant_calls = []

        def fake_run_script(cmd, env_extra=None, log_path=None):
            script_calls.append({"cmd": cmd, "env": env_extra, "log": log_path})
            if run_script_fn:
                run_script_fn(cmd)

        def fake_quant_one(mdir, bpw, forwarded, out_tmpl, w_tmpl):
            quant_calls.append({"bpw": bpw, "forwarded": forwarded})
            return True

        repo_selfcal.run_selfcal_stage(
            model_dir=model_dir,
            sc_bpws=sc_bpws,
            devices=[0, 1] if devices is None else devices,
            forwarded_for_bpw=lambda b: ["-d", "0,1"],
            head_bits=head_bits,
            write_logs=False,
            run_script_fn=fake_run_script,
            quant_one_fn=fake_quant_one,
            check_support_fn=lambda: None,
            mtp_available_fn=lambda donor: has_mtp,
            frac_bpws=frac_bpws,
            trace=trace,
        )
        return script_calls, quant_calls

    def test_supplied_trace_skips_generation_and_feeds_measure_and_convert(self):
        with tempfile.TemporaryDirectory() as model_dir, tempfile.TemporaryDirectory() as other:
            supplied = os.path.join(other, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            # A directory holding cal_trace.safetensors resolves to the file
            script_calls, quant_calls = self._run(model_dir, ["3"], trace=other)

        names = [os.path.basename(c["cmd"][1]) for c in script_calls]
        self.assertNotIn("sc_trace.py", names)
        measure = next(c["cmd"] for c in script_calls if "sc_measure" in c["cmd"][1])
        self.assertEqual(measure[measure.index("-tr") + 1], supplied)
        forwarded = quant_calls[0]["forwarded"]
        self.assertEqual(forwarded[forwarded.index("-cd") + 1], supplied)

    def test_trace_already_in_forwarded_args_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as model_dir, tempfile.TemporaryDirectory() as other:
            supplied = os.path.join(other, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            quant_calls = []
            repo_selfcal.run_selfcal_stage(
                model_dir=model_dir, sc_bpws=["3"], devices=[0],
                forwarded_for_bpw=lambda b: ["-cd", supplied, "-d", "0"],
                write_logs=False, trace=supplied,
                run_script_fn=lambda cmd, env_extra=None, log_path=None: None,
                quant_one_fn=lambda m, b, fwd, out_tmpl, w_tmpl: quant_calls.append(fwd) or True,
                check_support_fn=lambda: None, mtp_available_fn=lambda donor: False,
            )
        self.assertEqual(quant_calls[0].count("-cd"), 1)

    def test_resolve_trace_rejects_missing_or_unpacked_trace(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                repo_selfcal.resolve_trace(d)  # no cal_trace.safetensors inside
            unpacked = os.path.join(d, "cal_trace.json")
            with open(unpacked, "w") as f:
                f.write("{}")
            with self.assertRaises(ValueError):
                repo_selfcal.resolve_trace(unpacked)

    def test_full_pipeline_from_scratch(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "2")
            _make_quant_dir(model_dir, "6")
            script_calls, quant_calls = self._run(model_dir, ["3.14"], head_bits=4)

        scripts = [os.path.basename(c["cmd"][1]) for c in script_calls]
        self.assertEqual(
            scripts,
            ["sc_trace.py", "sc_rfn_probe.py", "sc_measure_parallel.py", "sc_optimize.py"],
        )

        trace = script_calls[0]
        self.assertIn(os.path.join(model_dir, "6"), trace["cmd"])  # donor quant
        self.assertEqual(trace["env"], {"CUDA_VISIBLE_DEVICES": "0,1"})

        probe = script_calls[1]
        self.assertIn(os.path.join(model_dir, "2"), probe["cmd"])  # lowest anchor

        measure = script_calls[2]
        self.assertIn("--shaped", measure["cmd"])
        self.assertIn("-rr", measure["cmd"])
        self.assertEqual(measure["cmd"][measure["cmd"].index("--devices") + 1], "0,1")

        optimize = script_calls[3]
        self.assertIn("-b", optimize["cmd"])
        self.assertIn("3.14", optimize["cmd"])
        self.assertIn("-hb", optimize["cmd"])
        self.assertIn("4", optimize["cmd"])

        self.assertEqual(len(quant_calls), 1)
        fwd = quant_calls[0]["forwarded"]
        self.assertIn("-rcp", fwd)
        self.assertIn("-cd", fwd)
        self.assertEqual(fwd[:2], ["-d", "0,1"])

    def test_frac_passes_half_step_to_optimizer_up_to_4bpw(self):
        with tempfile.TemporaryDirectory() as model_dir:
            calls, quant_calls = self._run(model_dir, ["2.5", "4", "5"],
                                           frac_bpws={"2.5", "4", "5"})
            recipes = {q["bpw"]: q["forwarded"][q["forwarded"].index("-rcp") + 1]
                       for q in quant_calls}
            self.assertEqual(recipes["2.5"], repo_selfcal._recipe_path(model_dir, "2.5", True))
            self.assertEqual(recipes["5"], repo_selfcal._recipe_path(model_dir, "5"))
        optimize = {c["cmd"][c["cmd"].index("-b") + 1]: c["cmd"]
                    for c in calls if "sc_optimize" in c["cmd"][1]}
        self.assertEqual(optimize["2.5"][optimize["2.5"].index("-ks") + 1], "0.5")
        self.assertIn("-ks", optimize["4"])
        self.assertNotIn("-ks", optimize["5"])  # no half-integer kernels above 4

    def test_frac_does_not_reuse_whole_bit_recipe(self):
        with tempfile.TemporaryDirectory() as model_dir:
            paths = repo_selfcal._selfcal_paths(model_dir)
            os.makedirs(paths["dir"])
            for key in ("trace_json", "trace_st", "rfn", "attrib", "attrib_done"):
                with open(paths[key], "w") as f:
                    f.write("stub")
            with open(repo_selfcal._recipe_path(model_dir, "3"), "w") as f:
                f.write("stub")
            calls, _ = self._run(model_dir, ["3"], frac_bpws={"3"})
        self.assertEqual(len(calls), 1)
        self.assertIn("-ks", calls[0]["cmd"])

    def test_trace_falls_back_to_unquantized_model(self):
        with tempfile.TemporaryDirectory() as model_dir:
            script_calls, _ = self._run(model_dir, ["3"])
        trace = script_calls[0]
        self.assertIn(os.path.abspath(model_dir), trace["cmd"])

    def test_trace_uses_mtp_only_when_donor_has_it(self):
        with tempfile.TemporaryDirectory() as model_dir:
            without, _ = self._run(model_dir, ["3"])
        with tempfile.TemporaryDirectory() as model_dir:
            with_mtp, _ = self._run(model_dir, ["3"], has_mtp=True)
        self.assertNotIn("-mtp", without[0]["cmd"])
        self.assertIn("-mtp", with_mtp[0]["cmd"])
        self.assertTrue(all("-mtp" not in c["cmd"] for c in with_mtp[1:]))

    def test_trace_retries_without_mtp_on_oom(self):
        def oom_with_mtp(cmd):
            if "-mtp" in cmd:
                raise repo_selfcal.ScriptFailed(
                    "exit 1", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")

        with tempfile.TemporaryDirectory() as model_dir:
            calls, _ = self._run(model_dir, ["3"], run_script_fn=oom_with_mtp, has_mtp=True)
        traces = [c["cmd"] for c in calls if "sc_trace" in c["cmd"][1]]
        self.assertEqual(len(traces), 2)
        self.assertIn("-mtp", traces[0])
        self.assertEqual(traces[1], traces[0][:-1])

    def test_trace_mtp_failure_other_than_oom_propagates(self):
        def crash(cmd):
            if "sc_trace" in cmd[1]:
                raise repo_selfcal.ScriptFailed("exit 1", "KeyError: 'mtp.fc.weight'")

        with tempfile.TemporaryDirectory() as model_dir:
            with self.assertRaises(repo_selfcal.ScriptFailed):
                self._run(model_dir, ["3"], run_script_fn=crash, has_mtp=True)

    def test_run_script_failure_carries_output_tail(self):
        cmd = [sys.executable, "-c", "print('Insufficient VRAM in split'); raise SystemExit(3)"]
        with self.assertRaises(repo_selfcal.ScriptFailed) as ctx:
            with patch("sys.stdout"):
                repo_selfcal._run_script(cmd)
        self.assertTrue(repo_selfcal._is_oom(ctx.exception))

    def test_probe_skipped_without_integer_quants(self):
        with tempfile.TemporaryDirectory() as model_dir:
            script_calls, _ = self._run(model_dir, ["3"])
        scripts = [os.path.basename(c["cmd"][1]) for c in script_calls]
        self.assertNotIn("sc_rfn_probe.py", scripts)
        measure = next(c for c in script_calls if "sc_measure" in c["cmd"][1])
        self.assertNotIn("-rr", measure["cmd"])
        self.assertEqual(measure["cmd"][measure["cmd"].index("--load-mode") + 1], "auto")

    def test_completed_stages_are_skipped_on_resume(self):
        with tempfile.TemporaryDirectory() as model_dir:
            paths = repo_selfcal._selfcal_paths(model_dir)
            os.makedirs(paths["dir"])
            for key in ("trace_json", "trace_st", "rfn", "attrib", "attrib_done"):
                with open(paths[key], "w") as f:
                    f.write("stub")
            with open(repo_selfcal._recipe_path(model_dir, "3"), "w") as f:
                f.write("stub")
            _make_quant_dir(model_dir, "3")  # conversion output already exists

            script_calls, quant_calls = self._run(model_dir, ["3"])

        self.assertEqual(script_calls, [])
        self.assertEqual(quant_calls, [])

    def test_arbitrary_device_list_uses_logical_indices(self):
        with tempfile.TemporaryDirectory() as model_dir:
            calls, _ = self._run(model_dir, ["3"], devices=[2, 4, 6, 7])
        measure = next(c for c in calls if "sc_measure" in c["cmd"][1])
        self.assertEqual(measure["env"]["CUDA_VISIBLE_DEVICES"], "2,4,6,7")
        self.assertEqual(measure["cmd"][measure["cmd"].index("--devices") + 1], "0,1,2,3")

    def test_single_gpu_uses_original_worker_unless_recovering_shards(self):
        with tempfile.TemporaryDirectory() as model_dir:
            calls, _ = self._run(model_dir, ["3"], devices=[4])
            measure = next(c for c in calls if "sc_measure" in c["cmd"][1])
            self.assertEqual(os.path.basename(measure["cmd"][1]), "sc_measure.py")
            paths = repo_selfcal._selfcal_paths(model_dir)
            os.remove(paths["attrib_done"])
            os.makedirs(paths["attrib"] + ".workers")
            calls, _ = self._run(model_dir, ["3"], devices=[4])
            measure = next(c for c in calls if "sc_measure" in c["cmd"][1])
            self.assertEqual(os.path.basename(measure["cmd"][1]), "sc_measure_parallel.py")
            self.assertEqual(measure["cmd"][measure["cmd"].index("--devices") + 1], "0")

    def test_worker_failure_does_not_mark_stage_complete(self):
        def fail(cmd):
            if "sc_measure" in cmd[1]:
                raise RuntimeError("worker failed")

        with tempfile.TemporaryDirectory() as model_dir:
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                self._run(model_dir, ["3"], run_script_fn=fail)
            paths = repo_selfcal._selfcal_paths(model_dir)
            self.assertFalse(os.path.exists(paths["attrib_done"]))

    def test_cancelled_script_interrupts_coordinator_before_terminating(self):
        import signal
        import subprocess
        proc = MagicMock()
        proc.stdout.read1.side_effect = KeyboardInterrupt
        proc.poll.return_value = None
        with patch.object(repo_selfcal.subprocess, "Popen", return_value=proc):
            with self.assertRaises(KeyboardInterrupt):
                repo_selfcal._run_script(["python", "sc_measure_parallel.py"])
        # SIGINT lets the worker's finally blocks release torch's build lock.
        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.wait.assert_called_once_with(timeout=15)
        proc.terminate.assert_not_called()

        proc.reset_mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 15), subprocess.TimeoutExpired("cmd", 5), 0]
        with patch.object(repo_selfcal.subprocess, "Popen", return_value=proc):
            with self.assertRaises(KeyboardInterrupt):
                repo_selfcal._run_script(["python", "sc_measure_parallel.py"])
        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_unsupported_exllamav3_raises(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with self.assertRaises(RuntimeError):
                repo_selfcal.run_selfcal_stage(
                    model_dir=model_dir,
                    sc_bpws=["3"],
                    devices=[0],
                    forwarded_for_bpw=lambda b: [],
                    check_support_fn=lambda: "too old",
                )


class SelfcalCliWiringTests(unittest.TestCase):
    def test_repo_passes_sc_and_head_bits(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            rc = cli.main([
                "repo", "-m", "/tmp/model", "-b", "3,4.5",
                "-sc", "4.5", "-hb", "5", "-vb", "16", "-np",
            ])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sc_bpws"], {"4.5"})
        self.assertEqual(kwargs["head_bits"], 5)
        self.assertEqual(kwargs["quant_args"], ["-hb", "5", "-vb", "16"])

    def test_head_bits_accepts_16_and_rejects_out_of_range(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            rc = cli.main(["repo", "-m", "/tmp/model", "-b", "4", "-hb", "16", "-np"])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["head_bits"], 16)
        self.assertEqual(kwargs["quant_args"], ["-hb", "16"])
        for bad in ("0", "9", "12"):
            with patch("ezexl3.repo.run_repo", return_value=0):
                with self.assertRaises(SystemExit):
                    cli.main(["repo", "-m", "/tmp/model", "-b", "4", "-hb", bad, "-np"])

    def test_sc_trace_is_resolved_and_passed(self):
        with tempfile.TemporaryDirectory() as d:
            supplied = os.path.join(d, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
                cli.main(["repo", "-m", "/tmp/model", "-b", "3", "-sc", "-sct", d, "-np"])
            self.assertEqual(mock_run.call_args.kwargs["sc_trace"], supplied)

    def test_sc_trace_without_sc_calibrates_plain_quants_on_it(self):
        with tempfile.TemporaryDirectory() as d:
            supplied = os.path.join(d, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
                cli.main(["repo", "-m", "/tmp/model", "-b", "3,4", "-sct", supplied, "-np"])
            kwargs = mock_run.call_args.kwargs
            self.assertEqual(kwargs["sc_bpws"], set())
            self.assertEqual(kwargs["quant_args"], ["-cd", supplied])

    def test_explicit_cal_data_wins_over_sc_trace(self):
        with tempfile.TemporaryDirectory() as d:
            supplied = os.path.join(d, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
                cli.main(["repo", "-m", "/tmp/model", "-b", "3", "-sct", supplied, "-np",
                          "--quant-args", "--", "-cd", "/other.safetensors"])
            self.assertEqual(mock_run.call_args.kwargs["quant_args"], ["-cd", "/other.safetensors"])

    def test_bad_sc_trace_fails_before_running(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            with self.assertRaises(SystemExit):
                cli.main(["repo", "-m", "/tmp/model", "-b", "3", "-sc",
                          "-sct", "/nonexistent/trace", "-np"])
        mock_run.assert_not_called()

    def test_bare_sc_applies_to_all_bpws(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            cli.main(["repo", "-m", "/tmp/model", "-b", "2,3", "-sc", "-np"])
        self.assertEqual(mock_run.call_args.kwargs["sc_bpws"], {"2", "3"})

    def test_sc_opt_conflict_rejected(self):
        with self.assertRaises(SystemExit):
            cli.main([
                "repo", "-m", "/tmp/model", "-b", "4.5",
                "-sc", "4.5", "-opt", "4.5", "-np",
            ])

    def test_bare_frac_limited_to_sc_bpws_up_to_4(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            cli.main(["repo", "-m", "/tmp/model", "-b", "2,2.5,3,6",
                      "-sc", "2.5,3,6", "-frac", "-np"])
        self.assertEqual(mock_run.call_args.kwargs["frac_bpws"], {"2.5", "3"})

    def test_frac_without_sc_rejected(self):
        with self.assertRaises(SystemExit):
            cli.main(["repo", "-m", "/tmp/model", "-b", "2.5", "-frac", "-np"])

    def test_head_bits_out_of_range_rejected(self):
        with self.assertRaises(SystemExit):
            cli.main(["repo", "-m", "/tmp/model", "-b", "4", "-hb", "9", "-np"])

    def test_vision_bits_allows_16(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            cli.main(["repo", "-m", "/tmp/model", "-b", "4", "-vb", "16", "-np"])
        self.assertEqual(mock_run.call_args.kwargs["quant_args"], ["-vb", "16"])

    def test_vision_bits_out_of_range_rejected(self):
        with self.assertRaises(SystemExit):
            cli.main(["repo", "-m", "/tmp/model", "-b", "4", "-vb", "12", "-np"])

    def test_scp_expands_to_sc_frac_and_yaqa(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            rc = cli.main(["repo", "-m", "/tmp/model", "-b", "2,3,4,5,6", "-scp", "-np"])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sc_bpws"], {"2", "3", "4", "5", "6"})
        self.assertEqual(kwargs["frac_bpws"], {"2", "3", "4"})
        self.assertEqual(kwargs["yaqa_bpws"], {"2", "3", "4", "5", "6"})

    def test_scp_subset_expands_only_listed_bpws(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            rc = cli.main(["repo", "-m", "/tmp/model", "-b", "2,3,5,6", "-scp", "2,5", "-np"])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sc_bpws"], {"2", "5"})
        self.assertEqual(kwargs["frac_bpws"], {"2"})
        self.assertEqual(kwargs["yaqa_bpws"], {"2", "5"})

    def test_yaqa_without_sc_or_trace_rejected(self):
        with self.assertRaises(SystemExit):
            cli.main(["repo", "-m", "/tmp/model", "-b", "3", "-yaqa", "-np"])

    def test_yaqa_with_sc_passes_yaqa_bpws(self):
        with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
            rc = cli.main(["repo", "-m", "/tmp/model", "-b", "2,3,4", "-sc", "2,3", "-yaqa", "-np"])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sc_bpws"], {"2", "3"})
        self.assertEqual(kwargs["yaqa_bpws"], {"2", "3"})

    def test_yaqa_with_sct_works_without_sc(self):
        with tempfile.TemporaryDirectory() as d:
            supplied = os.path.join(d, "cal_trace.safetensors")
            with open(supplied, "w") as f:
                f.write("stub")
            with patch("ezexl3.repo.run_repo", return_value=0) as mock_run:
                rc = cli.main(["repo", "-m", "/tmp/model", "-b", "3,4", "-yaqa", "-sct", supplied, "-np"])
        self.assertEqual(rc, 0)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sc_bpws"], set())
        self.assertEqual(kwargs["yaqa_bpws"], {"3", "4"})
        self.assertEqual(kwargs["sc_trace"], supplied)


class YaqaStageTests(unittest.TestCase):
    def test_ensure_yaqa_hessians_runs_once_and_caches(self):
        with tempfile.TemporaryDirectory() as model_dir:
            trace_st = os.path.join(model_dir, "cal_trace.safetensors")
            with open(trace_st, "w") as f:
                f.write("stub")
            calls = []

            def fake_run(cmd, env_extra=None, log_path=None):
                calls.append({"cmd": cmd, "env": env_extra, "log": log_path})

            out_dir = repo_selfcal.ensure_yaqa_hessians(
                model_dir=model_dir,
                trace_st=trace_st,
                devices=[1, 2],
                write_logs=False,
                run_script_fn=fake_run,
                check_support_fn=lambda: None,
            )
            self.assertEqual(out_dir, os.path.join(os.path.abspath(model_dir), "selfcal", "yaqa_hessians"))
            self.assertEqual(len(calls), 1)
            cmd = calls[0]["cmd"]
            self.assertEqual(os.path.basename(cmd[1]), "yaqa_hessians.py")
            self.assertEqual(cmd[cmd.index("-m") + 1], os.path.abspath(model_dir))
            self.assertEqual(cmd[cmd.index("-c") + 1], trace_st)
            self.assertEqual(cmd[cmd.index("-o") + 1], out_dir)
            self.assertEqual(cmd[cmd.index("-d") + 1], "0,1")
            self.assertIn("--tf32", cmd)
            self.assertEqual(calls[0]["env"], {"CUDA_VISIBLE_DEVICES": "1,2"})

            # Second call hits .done marker and skips running the script
            out_dir2 = repo_selfcal.ensure_yaqa_hessians(
                model_dir=model_dir,
                trace_st=trace_st,
                devices=[1, 2],
                write_logs=False,
                run_script_fn=fake_run,
                check_support_fn=lambda: None,
            )
            self.assertEqual(out_dir2, out_dir)
            self.assertEqual(len(calls), 1)

    def test_selfcal_stage_with_yaqa_passes_hess_and_keeps_auto_out_scales(self):
        with tempfile.TemporaryDirectory() as model_dir:
            script_calls = []
            quant_calls = []

            def fake_run_script(cmd, env_extra=None, log_path=None):
                script_calls.append({"cmd": cmd, "env": env_extra})

            def fake_quant_one(mdir, bpw, forwarded, out_tmpl, w_tmpl):
                quant_calls.append({"bpw": bpw, "forwarded": forwarded})
                return True

            repo_selfcal.run_selfcal_stage(
                model_dir=model_dir,
                sc_bpws=["2.5", "4"],
                devices=[0],
                forwarded_for_bpw=lambda b: ["-d", "0"],
                write_logs=False,
                frac_bpws={"2.5", "4"},
                yaqa_bpws={"2.5"},
                run_script_fn=fake_run_script,
                quant_one_fn=fake_quant_one,
                check_support_fn=lambda: None,
                check_yaqa_support_fn=lambda: None,
                mtp_available_fn=lambda donor: False,
            )

            yaqa_calls = [c for c in script_calls if os.path.basename(c["cmd"][1]) == "yaqa_hessians.py"]
            self.assertEqual(len(yaqa_calls), 1)
            expected_hess = os.path.join(os.path.abspath(model_dir), "selfcal", "yaqa_hessians")

            by_bpw = {c["bpw"]: c["forwarded"] for c in quant_calls}
            self.assertIn("-hess", by_bpw["2.5"])
            self.assertEqual(by_bpw["2.5"][by_bpw["2.5"].index("-hess") + 1], expected_hess)
            self.assertNotIn("--out_scales", by_bpw["2.5"])
            self.assertNotIn("-hess", by_bpw["4"])

    def test_selfcal_stage_skips_yaqa_when_yaqa_bpws_already_exist(self):
        with tempfile.TemporaryDirectory() as model_dir:
            _make_quant_dir(model_dir, "3")
            script_calls = []
            repo_selfcal.run_selfcal_stage(
                model_dir=model_dir,
                sc_bpws=["3"],
                devices=[0],
                forwarded_for_bpw=lambda b: ["-d", "0"],
                write_logs=False,
                yaqa_bpws={"3"},
                run_script_fn=lambda cmd, env_extra=None, log_path=None: script_calls.append(cmd),
                quant_one_fn=lambda *a, **kw: True,
                check_support_fn=lambda: None,
                check_yaqa_support_fn=lambda: None,
                mtp_available_fn=lambda donor: False,
            )
            self.assertFalse(any(os.path.basename(c[1]) == "yaqa_hessians.py" for c in script_calls))


if __name__ == "__main__":
    unittest.main()
