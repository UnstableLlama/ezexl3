"""--strip-vision / --strip-mtp: flag plumbing, prefix selection, and the
shard/config rewrite. Component discovery (exllamav3 model classes) is stubbed
so this runs without exllamav3 installed."""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ezexl3 import strip
from ezexl3.quantize import run_one


def test_pop_strip_flags():
    rest, comps = strip.pop_strip_flags(["-d", "0", "--strip-vision", "-vb", "6", "--strip-mtp"])
    assert rest == ["-d", "0", "-vb", "6"]
    assert comps == {"vision", "mtp"}


def test_widen_prefixes_stops_at_text_ancestors():
    text = ["model.language_model.embed_tokens", "model.language_model.layers.0", "lm_head"]
    vision = ["model.visual.patch_embed.proj", "model.visual.blocks.0", "model.visual.merger"]
    assert strip.widen_prefixes(vision, text) == ["model.visual"]
    # Gemma-style tower + projector under the same root as the text model
    text = ["model.language_model.layers.0", "lm_head"]
    vision = ["model.vision_tower.vision_model.encoder.layers.0", "model.multi_modal_projector"]
    assert strip.widen_prefixes(vision, text) == ["model.multi_modal_projector", "model.vision_tower"]


def test_widen_prefixes_skips_shared_and_inline_mtp():
    # DeepSeek-style MTP living inside model.layers, sharing the embedding
    text = ["model.embed_tokens", "model.layers.0", "model.layers.45", "model.norm", "lm_head"]
    mtp = ["model.embed_tokens", "model.layers.46", "lm_head"]
    assert strip.widen_prefixes(mtp, text) == ["model.layers.46"]


def test_dry_run_forces_vb16_and_hides_strip_flags(capsys, tmp_path):
    run_one(str(tmp_path / "m"), "4", ["-vb", "6", "--strip-vision", "--strip-mtp"],
            str(tmp_path / "{bpw}"), str(tmp_path / "w-{bpw}"), dry_run=True)
    out = capsys.readouterr().out
    args_line = next(l for l in out.splitlines() if l.startswith("Args"))
    assert "--strip" not in args_line
    assert args_line.endswith("-vb 16")


@pytest.fixture
def quant_dir(tmp_path):
    t = lambda: torch.zeros(4, dtype=torch.float16)
    shard1 = {
        "model.language_model.layers.0.mlp.down_proj.trellis": t(),
        "model.visual.blocks.0.attn.qkv.weight": t(),
        "model.visual.rotary_pos_emb.inv_freq": t(),  # extra, not a module key
    }
    shard2 = {
        "lm_head.trellis": t(),
        "mtp.layers.0.mlp.down_proj.trellis": t(),
        "mtp.fc.weight": t(),
    }
    save_file(shard1, str(tmp_path / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(shard2, str(tmp_path / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map |= {k: "model-00002-of-00002.safetensors" for k in shard2}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 48}, "weight_map": weight_map}))
    qcfg = {"quant_method": "exl3", "bits": 4, "vision_bits": 6, "mtp_bits": 4}
    (tmp_path / "config.json").write_text(json.dumps({
        "text_config": {"mtp_num_hidden_layers": 1},
        "quantization_config": qcfg,
    }))
    (tmp_path / "quantization_config.json").write_text(json.dumps(qcfg))
    return tmp_path


def _stub_prefixes(monkeypatch, table):
    monkeypatch.setattr(strip, "component_prefixes",
                        lambda d, comps: {c: p for c, p in table.items() if c in comps})


def test_strip_both(quant_dir, monkeypatch):
    _stub_prefixes(monkeypatch, {"vision": ["model.visual"], "mtp": ["mtp"]})
    assert strip.strip_components(str(quant_dir), {"vision", "mtp"}) == {"vision", "mtp"}

    index = json.loads((quant_dir / "model.safetensors.index.json").read_text())
    assert sorted(index["weight_map"]) == [
        "lm_head.trellis", "model.language_model.layers.0.mlp.down_proj.trellis"]
    assert index["metadata"]["total_size"] == 16
    for fn in set(index["weight_map"].values()):
        with safe_open(str(quant_dir / fn), framework="pt") as f:
            assert set(f.keys()) == {k for k, v in index["weight_map"].items() if v == fn}
            assert f.metadata() == {"format": "pt"}

    cfg = json.loads((quant_dir / "config.json").read_text())
    assert cfg["text_config"]["mtp_num_hidden_layers"] == 0
    assert "vision_bits" not in cfg["quantization_config"]
    assert "mtp_bits" not in cfg["quantization_config"]
    assert cfg["quantization_config"]["stripped"] == ["mtp", "vision"]
    qc = json.loads((quant_dir / "quantization_config.json").read_text())
    assert "vision_bits" not in qc and qc["stripped"] == ["mtp", "vision"]


def test_strip_mtp_only_leaves_vision(quant_dir, monkeypatch):
    _stub_prefixes(monkeypatch, {"vision": ["model.visual"], "mtp": ["mtp"]})
    strip.strip_components(str(quant_dir), {"mtp"})
    index = json.loads((quant_dir / "model.safetensors.index.json").read_text())
    assert "model.visual.blocks.0.attn.qkv.weight" in index["weight_map"]
    assert not any(k.startswith("mtp.") for k in index["weight_map"])
    cfg = json.loads((quant_dir / "config.json").read_text())
    assert cfg["quantization_config"]["vision_bits"] == 6


def test_emptied_shard_is_removed(tmp_path, monkeypatch):
    save_file({"a.w": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"mtp.w": torch.zeros(2)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "a.w": "model-00001-of-00002.safetensors", "mtp.w": "model-00002-of-00002.safetensors"}}))
    (tmp_path / "config.json").write_text(json.dumps({"num_nextn_predict_layers": 1}))
    _stub_prefixes(monkeypatch, {"mtp": ["mtp"]})
    strip.strip_components(str(tmp_path), {"mtp"})
    assert not (tmp_path / "model-00002-of-00002.safetensors").exists()
    assert json.loads((tmp_path / "config.json").read_text())["num_nextn_predict_layers"] == 0


def test_missing_component_is_noop(quant_dir, monkeypatch):
    _stub_prefixes(monkeypatch, {})
    before = (quant_dir / "config.json").read_text()
    assert strip.strip_components(str(quant_dir), {"vision"}) == set()
    assert (quant_dir / "config.json").read_text() == before
