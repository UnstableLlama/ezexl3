"""sc_optimize --k_step 0.5 must only emit rates convert.py accepts.

Half-integer trellis kernels exist for 1.5 / 2.5 / 3.5 bpw only; the ezexl3
patch keeps whole-bit steps from 4 up so sensitive tensors can still climb.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import yaml

_SC_OPTIMIZE = os.path.join(os.path.dirname(__file__), "..", "ezexl3", "vendor", "sc_optimize.py")
_HALF_RATES = (1.5, 2.5, 3.5)


def _convert_accepts(v):
    # Same predicate as exllamav3 convert_model.py's recipe check
    return (float(v).is_integer() and (1 <= v <= 8 or v == 16)) or float(v) in _HALF_RATES


def _measurement(path):
    # Sensitivities spread over four decades so the optimizer uses the whole range
    results = []
    for i in range(40):
        s = 10 ** (-4 + 4 * i / 39)
        levels = [{"rfn_actual": r, "kld": s * r ** 2} for r in (0.05, 0.1, 0.2)]
        results.append({"key": f"model.layers.{i}.mlp.down_proj", "qbits_key": "bits",
                        "numel": 1 << 20, "levels": levels})
    with open(path, "w") as f:
        json.dump({"model": "synthetic", "results": results}, f)


class ScOptimizeFracTests(unittest.TestCase):
    def _run(self, tmp, bpw, ks):
        meas = os.path.join(tmp, "meas.json")
        out = os.path.join(tmp, f"recipe_{bpw}_{ks}.yaml")
        _measurement(meas)
        subprocess.run([sys.executable, _SC_OPTIMIZE, "-m", meas, "-b", str(bpw),
                        "-ks", str(ks), "-o", out], check=True, capture_output=True)
        with open(out) as f:
            return yaml.safe_load(f)

    def test_half_steps_below_4_whole_bits_above(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bpw in (2.5, 3.5, 4.0):
                recipe = self._run(tmp, bpw, 0.5)
                rates = set(recipe["tensors"].values())
                self.assertTrue(all(_convert_accepts(v) for v in rates), (bpw, sorted(rates)))
                self.assertTrue(rates & set(_HALF_RATES), (bpw, sorted(rates)))
                self.assertGreater(max(rates), 4, (bpw, sorted(rates)))
                self.assertLessEqual(recipe["achieved_bpw"], bpw + 1e-4)

    def test_half_steps_do_not_raise_predicted_kld(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole = self._run(tmp, 3.0, 1)
            frac = self._run(tmp, 3.0, 0.5)
        self.assertTrue(all(float(v).is_integer() for v in whole["tensors"].values()))
        self.assertLessEqual(frac["predicted_kld"], whole["predicted_kld"] * (1 + 1e-6))


if __name__ == "__main__":
    unittest.main()
