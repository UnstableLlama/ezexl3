"""The -ambs default of sc_trace.py depends on the model and the machine: on recurrent/hybrid/
SWA models, as many recurrent state slots as fit in free VRAM next to the weights and the KV
cache (capped at 32); exllamav3's default of 1 otherwise; and an explicit -ambs wins.

AST loading avoids importing exllamav3's CUDA extension on CPU-only test hosts.
"""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).parents[1] / "ezexl3/vendor/sc_trace.py"
GiB = 1024 ** 3
FUNCTIONS = {"probe_cache", "device_budgets", "resident_bytes", "fit_batch_slots",
             "default_batch_slots"}
CONSTANTS = {"RECURRENT_BATCH_SLOTS", "AUTOSPLIT_RESERVE_GIB", "SLOT_FIT_HEADROOM_GIB"}


def _load(namespace, *, entry=False):
    tree = ast.parse(SOURCE.read_text())
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in CONSTANTS for t in node.targets):
            body.append(node)
        elif (isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
              and node.name not in namespace):   # a stub supplied by the test wins
            body.append(node)
    if entry:
        last = tree.body[-1]
        assert isinstance(last, ast.If)  # if __name__ == "__main__"
        body.extend(last.body)
    namespace.setdefault("print", lambda *a, **k: None)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def _sized(nbytes, overhead=0):
    return SimpleNamespace(storage_size=lambda: nbytes, overhead_size=lambda: overhead)


def _fake_cache(kv_layers, slot_states):
    return SimpleNamespace(layers=dict(enumerate(kv_layers)),
                           recurrent_layers=dict(enumerate(slot_states)))


class _FakeModel(list):
    def __init__(self, weight_bytes, head_bpw=6.0, modules=()):
        super().__init__(modules)
        self._info = (6.0, head_bpw, weight_bytes * 8)

    def get_storage_info(self):
        return self._info


def _args(**overrides):
    base = dict(model_dir="toy", layer_map=None, swa_full=False, cache_size=131072,
                cache_quant=None, cache_compand_a=0.0, gpu_split=None)
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("budgets,expected", [
    ([12 * GiB, 12 * GiB], 1),    # 24 usable - 20 weights - 4 kv = 0 -> floor of 1
    ([20 * GiB, 20 * GiB], 16),   # 16 GiB left / 1 GiB per slot
    ([40 * GiB, 40 * GiB], 32),   # 56 GiB left, capped
    ([-5 * GiB, 30 * GiB], 6),    # a device below its reserve contributes nothing
])
def test_fit_batch_slots_fills_free_vram(budgets, expected):
    ns = _load({})
    cache = _fake_cache([_sized(2 * GiB), _sized(GiB, overhead=GiB)],
                        [_sized(GiB // 2), _sized(GiB // 2)])
    assert ns["fit_batch_slots"](_FakeModel(20 * GiB), cache, budgets) == expected
    assert ns["fit_batch_slots"](_FakeModel(20 * GiB), cache, [40 * GiB, 40 * GiB], cap=8) == 8


def test_fit_batch_slots_counts_tied_head_as_fp16():
    ns = _load({})
    cache = _fake_cache([_sized(GiB)], [_sized(GiB)])
    head = SimpleNamespace(key="lm_head", weights_numel=lambda: 2 * GiB)   # 4 GiB in fp16
    other = SimpleNamespace(key="model.layers.0", weights_numel=lambda: 10 ** 12)
    untied = _FakeModel(10 * GiB, head_bpw=6.0, modules=[other, head])
    tied = _FakeModel(10 * GiB, head_bpw=0, modules=[other, head])
    assert ns["fit_batch_slots"](untied, cache, [20 * GiB]) == 9
    assert ns["fit_batch_slots"](tied, cache, [20 * GiB]) == 5


def test_device_budgets_subtract_reserve_and_honor_gpu_split():
    cuda = SimpleNamespace(device_count=lambda: 2,
                           mem_get_info=lambda i: ([22 * GiB, 8 * GiB][i], 24 * GiB))
    ns = _load({"torch": SimpleNamespace(cuda=cuda)})
    slack = (ns["AUTOSPLIT_RESERVE_GIB"] + ns["SLOT_FIT_HEADROOM_GIB"]) * GiB
    assert ns["device_budgets"](_args()) == [22 * GiB - slack, 8 * GiB - slack]
    assert ns["device_budgets"](_args(gpu_split="auto")) == [22 * GiB - slack, 8 * GiB - slack]
    assert ns["device_budgets"](_args(gpu_split="10,10")) == [10 * GiB - slack, 8 * GiB - slack]


@pytest.mark.parametrize("cache_quant,expected", [
    (None, dict(layer_type="fp16")),
    ("4", dict(layer_type="quant", k_bits=4, v_bits=4, compand_a=0.25)),
    ("4,8", dict(layer_type="quant", k_bits=4, v_bits=8, compand_a=0.25)),
])
def test_probe_cache_mirrors_model_init(cache_quant, expected):
    calls = []

    def Cache(model, **kwargs):
        calls.append((model, kwargs))
        return "cache"

    ns = _load({"Cache": Cache, "CacheLayer_fp16": "fp16", "CacheLayer_quant": "quant"})
    args = _args(cache_size=4096, cache_quant=cache_quant, cache_compand_a=0.25)
    assert ns["probe_cache"]("model", args) == "cache"
    (model, kwargs), = calls
    assert model == "model"
    assert kwargs == dict(max_num_tokens=4096, max_batch_size=1, **expected)


@pytest.mark.parametrize("recurrent,expected", [([], 1), ([object()], 7)])
def test_default_batch_slots_probes_recurrent_models_only(recurrent, expected):
    calls = {}

    class Config:
        @staticmethod
        def from_directory(directory, **kwargs):
            calls["config"] = (directory, kwargs)
            return "config"

    class Model:
        @staticmethod
        def from_config(config, **kwargs):
            calls["model"] = (config, kwargs)
            return SimpleNamespace(get_recurrent_layers=lambda: recurrent)

    ns = _load({"Config": Config, "Model": Model})
    ns["probe_cache"] = lambda model, args: calls.setdefault("cache", "cache")
    ns["device_budgets"] = lambda args: calls.setdefault("budgets", [1])
    ns["fit_batch_slots"] = lambda model, cache, budgets, draft=None: 7
    args = _args(model_dir="toy", layer_map="0..3", swa_full=True)
    assert ns["default_batch_slots"](args) == expected
    # Mirror model_init.init so the probe sees the module tree the load will build.
    assert calls["config"] == ("toy", {"layer_map": "0..3"})
    assert calls["model"] == ("config", {"swa_full": True})
    assert ("cache" in calls) is bool(recurrent)


def test_fit_batch_slots_reserves_mtp_draft():
    ns = _load({})
    cache = _fake_cache([_sized(GiB)], [_sized(GiB)])
    mtp = (_FakeModel(GiB, head_bpw=0), _fake_cache([_sized(GiB)], []))
    assert ns["fit_batch_slots"](_FakeModel(10 * GiB), cache, [20 * GiB]) == 9
    assert ns["fit_batch_slots"](_FakeModel(10 * GiB), cache, [20 * GiB], draft=mtp) == 7


@pytest.mark.parametrize("mtp", [False, True])
def test_default_batch_slots_probes_mtp_head_when_enabled(mtp):
    built, fits = [], []

    class Config:
        @staticmethod
        def from_directory(directory, **kwargs):
            return "config"

    class Model:
        @staticmethod
        def from_config(config, **kwargs):
            built.append(kwargs)
            return SimpleNamespace(get_recurrent_layers=lambda: [object()],
                                   component=kwargs.get("component", "text"))

    ns = _load({"Config": Config, "Model": Model})
    ns["probe_cache"] = lambda model, args: f"cache:{model.component}"
    ns["device_budgets"] = lambda args: [1]
    ns["fit_batch_slots"] = lambda model, cache, budgets, draft=None: fits.append(draft) or 5
    assert ns["default_batch_slots"](_args(mtp=mtp)) == 5
    if mtp:
        assert built[1] == {"swa_full": False, "component": "mtp"}
        assert fits[0][1] == "cache:mtp"
    else:
        assert len(built) == 1 and fits == [None]


@pytest.mark.parametrize("flags,expected,probed", [([], 9, True), (["-ambs", "4"], 4, False)])
def test_cli_resolves_ambs_after_parsing(monkeypatch, flags, expected, probed):
    def add_args(parser, **kwargs):
        parser.add_argument("-m", "--model_dir", required=True)
        parser.add_argument("-swa_full", "--swa_full", action="store_true")
        parser.add_argument("-layer_map", "--layer_map", default=None)
        parser.add_argument("-ambs", "--autosplit_max_batch_size", type=int, default=1,
                            help="Max batch size (default: 1)")

    captured, probes = [], []

    def default_batch_slots(args):
        probes.append(args.model_dir)
        return 9

    ns = {"argparse": argparse, "json": json, "main": captured.append,
          "model_init": SimpleNamespace(add_args=add_args),
          "default_batch_slots": default_batch_slots}
    monkeypatch.setattr("sys.argv", ["sc_trace.py", "-m", "toy", "-o", "trace.json"] + flags)
    _load(ns, entry=True)
    assert captured[0].autosplit_max_batch_size == expected
    assert probes == (["toy"] if probed else [])
    # The help text no longer claims the library default.
    ambs = next(a for a in ns["parser"]._actions if "-ambs" in a.option_strings)
    assert "recurrent" in ambs.help and "default: 1)" not in ambs.help
