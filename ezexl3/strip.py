"""Strip the vision tower and/or MTP head from a finished EXL3 quant.

exllamav3 always writes these components into the output: a vision tower left
at -vb 16 is still copied through unquantized, and MTP layers are quantized
whenever the architecture has them. This removes their tensors from the
output shards after conversion, for text-only quants.

Which tensors belong to which component is read from exllamav3's own model
classes for the architecture (built from config.json alone, no weights
loaded), so any architecture exllamav3 supports works the same way.

MTP is removed cleanly: its layer count is zeroed in config.json, which is how
exllamav3 (and HF) decide an MTP head exists. Vision is not: most vision
architectures register their tower by architecture name, so the stripped
quant still advertises a vision component and loading it (e.g. tabby's
vision: true) fails on missing tensors. Text inference is unaffected.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Set

# ezexl3-only flags that ride along in the forwarded quant args and are
# removed before they reach exllamav3's convert parser.
STRIP_FLAGS = {"--strip-vision": "vision", "--strip-mtp": "mtp"}

# Config keys that gate the MTP head across architectures, at the top level
# or under text_config.
_MTP_COUNT_KEYS = ("mtp_num_hidden_layers", "num_nextn_predict_layers")


def pop_strip_flags(forwarded: List[str]) -> tuple[List[str], Set[str]]:
    """Split ezexl3 strip flags out of *forwarded*.

    Returns (remaining args, set of components to strip)."""
    rest, components = [], set()
    for a in forwarded:
        if a in STRIP_FLAGS:
            components.add(STRIP_FLAGS[a])
        else:
            rest.append(a)
    return rest, components


def _ancestors(key: str) -> Iterable[str]:
    parts = key.split(".")
    for i in range(len(parts) - 1, 0, -1):
        yield ".".join(parts[:i])


def _is_under(key: str, prefix: str) -> bool:
    return key == prefix or key.startswith(prefix + ".")


def widen_prefixes(comp_keys: Iterable[str], text_keys: List[str]) -> List[str]:
    """Widen each component module key to its highest ancestor that holds no
    text module, so tensors the converter copied through as extras (not owned
    by a walked module) are caught too: model.visual.blocks.0 -> model.visual.
    Keys that overlap a text module (e.g. an MTP head sharing the embedding)
    are skipped, so nothing the text model needs is ever removed."""
    def touches_text(prefix: str) -> bool:
        return any(_is_under(t, prefix) or _is_under(prefix, t) for t in text_keys)

    prefixes: Set[str] = set()
    for key in comp_keys:
        if touches_text(key):
            continue
        best = key
        for anc in _ancestors(key):
            if touches_text(anc):
                break
            best = anc
        prefixes.add(best)
    return sorted(prefixes)


def component_prefixes(model_dir: str, components: Set[str]) -> Dict[str, List[str]]:
    """Map each requested component present in the model to the key prefixes
    its tensors live under (see widen_prefixes)."""
    try:
        from exllamav3 import Config, Model
    except ImportError:
        from exllamav3.model.config import Config
        from exllamav3.model.model import Model

    config = Config.from_directory(model_dir)
    text_keys = [m.key for m in Model.from_config(config).modules]

    out: Dict[str, List[str]] = {}
    for comp in sorted(components):
        if comp not in config.model_classes:
            continue
        comp_keys = [m.key for m in Model.from_config(config, component=comp).modules]
        prefixes = widen_prefixes(comp_keys, text_keys)
        if prefixes:
            out[comp] = prefixes
    return out


def _shard_map(model_dir: str) -> Dict[str, List[str]]:
    """shard filename -> tensor keys, from the index or a single-file model."""
    from safetensors import safe_open

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        shards: Dict[str, List[str]] = {}
        for k, fn in weight_map.items():
            shards.setdefault(fn, []).append(k)
        return shards
    shards = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                shards[fn] = list(f.keys())
    return shards


def _rewrite_shards(model_dir: str, drop: Set[str]) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    for fn, keys in _shard_map(model_dir).items():
        if not any(k in drop for k in keys):
            continue
        path = os.path.join(model_dir, fn)
        keep = [k for k in keys if k not in drop]
        if not keep:
            os.remove(path)
            continue
        with safe_open(path, framework="pt") as f:
            metadata = f.metadata()
            tensors = {k: f.get_tensor(k) for k in keep}
        tmp = path + ".strip-tmp"
        save_file(tensors, tmp, metadata=metadata)
        del tensors
        os.replace(tmp, path)

    if os.path.isfile(index_path):
        with open(index_path) as f:
            index = json.load(f)
        index["weight_map"] = {
            k: v for k, v in index["weight_map"].items() if k not in drop
        }
        total = 0
        for fn in set(index["weight_map"].values()):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                for k in f.keys():
                    t = f.get_slice(k)
                    n = 1
                    for d in t.get_shape():
                        n *= d
                    total += n * _dtype_size(t.get_dtype())
        index.setdefault("metadata", {})["total_size"] = total
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)


_DTYPE_SIZES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
                "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def _dtype_size(dtype: str) -> int:
    return _DTYPE_SIZES.get(dtype, 1)


def _patch_configs(model_dir: str, stripped: Set[str]) -> None:
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if "mtp" in stripped:
        for d in (cfg, cfg.get("text_config")):
            if not isinstance(d, dict):
                continue
            for k in _MTP_COUNT_KEYS:
                if k in d:
                    d[k] = 0
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        for comp in stripped:
            qcfg.pop(f"{comp}_bits", None)
        qcfg.setdefault("stripped", [])
        qcfg["stripped"] = sorted(set(qcfg["stripped"]) | stripped)
    with open(cfg_path, "w") as f:
        f.write(json.dumps(cfg, indent=4))

    qc_path = os.path.join(model_dir, "quantization_config.json")
    if os.path.isfile(qc_path) and isinstance(qcfg, dict):
        with open(qc_path) as f:
            qc = json.load(f)
        for comp in stripped:
            qc.pop(f"{comp}_bits", None)
        qc["stripped"] = qcfg["stripped"]
        with open(qc_path, "w") as f:
            f.write(json.dumps(qc, indent=4))


def strip_components(model_dir: str, components: Set[str]) -> Set[str]:
    """Remove *components* ("vision", "mtp") from the quant in *model_dir*.

    Returns the set actually stripped (components the model doesn't have are
    skipped with a note)."""
    prefixes = component_prefixes(model_dir, components)
    for comp in sorted(components - set(prefixes)):
        print(f"ℹ️ strip {comp}: model has no {comp} component, nothing to do")
    if not prefixes:
        return set()

    all_keys = [k for keys in _shard_map(model_dir).values() for k in keys]
    drop: Set[str] = set()
    stripped: Set[str] = set()
    for comp, pfx in prefixes.items():
        hit = {k for k in all_keys if any(_is_under(k, p) for p in pfx)}
        print(f"✂️  strip {comp}: {len(hit)} tensors under {', '.join(pfx)}")
        if hit:
            drop |= hit
            stripped.add(comp)

    if drop:
        _rewrite_shards(model_dir, drop)
    if stripped:
        _patch_configs(model_dir, stripped)
    return stripped
