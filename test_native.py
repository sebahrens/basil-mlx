"""Native engine routing and archived speed/quality checks without model downloads."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from basil_mlx import main, make_engine
from benchmark_native import TASKS, TRIALS, validate
from benchmark_speed_tasks import summarize
from test_sampler_continuation import TestEngine

ROOT = Path(__file__).parent / "benchmarks"


class NativeCLI(unittest.TestCase):
    def test_opt_in_factories(self):
        for name, target in (("scheduled", "scheduled_mlx.ScheduledEngine"),
                             ("scheduled-deep", "scheduled_mlx.ScheduledDeepEngine"),
                             ("deep", "deep_fused_mlx.DeepFusedEngine"),
                             ("fused8", "fused_int8_mlx.FusedInt8Engine")):
            with self.subTest(name=name), patch(target) as factory:
                self.assertIs(make_engine(name, checkpoint="tsd"), factory.return_value)
                factory.assert_called_once_with(checkpoint="tsd")

    def test_lookup_keeps_individual_projections(self):
        with patch("deep_fused_mlx.DeepFusedEngine") as factory:
            self.assertIs(make_engine("lookup"), factory.return_value)
            factory.assert_called_once_with(checkpoint="base", grouped_modulation=False)

    def test_thresholds_reach_swift(self):
        engine = TestEngine()
        engine.inf.build_prompt = lambda p, n, think: [1, 2]
        engine.inf.decode = lambda ids, **kw: "4"
        with patch("basil_mlx.make_engine", return_value=engine), redirect_stdout(StringIO()), \
                patch("swift_mlx.generate_swift", autospec=True) as sampler:
            sampler.return_value = ([4], SimpleNamespace(tokens=1, elapsed_s=.1))
            main(["--engine", "fused-adaln", "--swift-sampler", "--early-stop", "--draft-cap", "1",
                  "--free-threshold", ".75", "--max-free", "16", "question"])
            self.assertEqual(engine.buckets, (2,))
            args = sampler.call_args.kwargs
            self.assertEqual((args["tau_free"], args["gamma_free"], args["max_free"]), (.75, .75, 16))
            self.assertTrue(args["early_stop"])

    def test_invalid_options_rejected_before_load(self):
        for flags in (["--engine", "fast", "--swift-sampler"],
                      ["--engine", "deep", "--swift-sampler", "--draft-cap", "3"],
                      ["--engine", "coreml", "--early-stop"],
                      ["--engine", "fast", "--early-stop", "--device-sampler"],
                      ["--engine", "fused8", "--early-stop", "--mode", "lossless"]):
            with self.subTest(flags=flags), patch("basil_mlx.make_engine") as factory, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    main(["question", *flags])
                factory.assert_not_called()


class NativeRecords(unittest.TestCase):
    def test_trials(self):
        with redirect_stdout(StringIO()):
            for trial in TRIALS:
                rows = list(map(json.loads, (ROOT / f"native_{trial}.jsonl").read_text().splitlines()))
                validate(trial, rows)
                with self.assertRaises(ValueError):
                    validate(trial, rows[:-1] + [rows[0]])
            summarize([ROOT / "native_tasks.jsonl"], "control", TASKS)
            summarize([ROOT / "native_tasks.jsonl", ROOT / "native_selected_tasks.jsonl"],
                      "control", (*TASKS, "swift_lookup125"))
            summarize([ROOT / "native_combined_tasks.jsonl"], "stack", TRIALS["combined"])

    def test_runtime_only_changes_retain_archived_outputs(self):
        def signature(trial, name):
            rows = map(json.loads, (ROOT / f"native_{trial}.jsonl").read_text().splitlines())
            return {(r.get("case_id", r.get("case")), r["seed"]):
                    (r["prompt_sha256"], r.get("answer_sha256", r.get("answer")),
                     r["tokens"], r["finish_reason"], r.get("status"))
                    for r in rows if r["variant"] == name}

        for arm in TRIALS["engines"][1:]:
            self.assertEqual(signature("engines", "control"), signature("engines", arm))
        self.assertEqual(signature("precision", "packed8"), signature("precision", "fused8"))
        self.assertEqual(signature("policy", "control"), signature("policy", "stop"))
        self.assertEqual(signature("selected", "125"), signature("selected", "swift_lookup125"))
        self.assertEqual(signature("tasks", "125"), signature("selected_tasks", "swift_lookup125"))
        for ref, variant in (("control", "stack"), ("125", "stack125")):
            self.assertEqual(signature("policy", ref), signature("combined", variant))
            self.assertEqual(signature("tasks", ref), signature("combined_tasks", variant))
