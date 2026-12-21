import hashlib
import pytest
import torch
import json
from instruction_expert import load_expert
from colab_run_lesson import assemble
from kain_gpu_lesson import run, digest
from kain_lesson_pack import split_bundle
from network import BrainConfig, BrainNetwork


def test_expert_isolation(tmp_path):
    cfg = BrainConfig(d_model=16,n_heads=2,n_layers=2,block_size=16,vocab_size=300)
    model = BrainNetwork(cfg).eval()
    original = tmp_path / "kain_100m_checkpoint.pt"
    torch.save(model.state_dict(), original)
    candidate = BrainNetwork(cfg)
    folder = tmp_path / "data/local_instruction"
    folder.mkdir(parents=True)
    path = folder / "candidate.pt"
    torch.save(dict(base=digest(original),block=candidate.blocks[-1].state_dict(),
                    baseline={"loss":2},metrics={"loss":1}),path)
    (folder / "comparison.json").write_text(json.dumps({"candidate_hash":digest(path)}))
    x=torch.tensor([[4,9,2]])
    before=model(x)[0].detach()
    expert=load_expert(model,tmp_path)
    assert not torch.equal(expert(x)[0],before)
    assert torch.equal(model(x)[0],before)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):
        load_expert(model,tmp_path)


def test_transfer(tmp_path):
    bundle = tmp_path / "source.zip"
    bundle.write_bytes(b"xy" * 600000)
    parts = split_bundle(bundle)
    dest = tmp_path / "target.zip"
    assemble(parts, dest, parts.name)
    assert digest(dest) == digest(bundle)
    (parts / "0000.part").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        assemble(parts, dest, parts.name)
    assert digest(dest) == digest(bundle)


def test_resume(tmp_path):
    torch.set_num_threads(1)
    cfg = BrainConfig(d_model=16,n_heads=2,n_layers=1,block_size=16,vocab_size=300)
    model = BrainNetwork(cfg)
    rows = [([1,3,4,i,2],3) for i in range(8,16)]
    torch.save(dict(config=cfg.to_dict(),model=model.state_dict(),base="test",
                    train=rows,val=[([1,3,4,20,2],3)]),tmp_path/"input.pt")
    run(tmp_path,"cpu",batch=2,limit=4)
    partial = torch.load(tmp_path/"resume.pt",weights_only=True)
    assert partial["pos"] == 2
    run(tmp_path,"cpu",batch=2)
    finished = torch.load(tmp_path/"resume.pt",weights_only=True)
    assert finished["pos"]==8 and finished["tokens"]==16
    uninterrupted = tmp_path / "uninterrupted"
    uninterrupted.mkdir()
    (uninterrupted/"input.pt").write_bytes((tmp_path/"input.pt").read_bytes())
    run(uninterrupted,"cpu",batch=2)
    reference = torch.load(uninterrupted/"resume.pt",weights_only=True)
    for key, value in reference["block"].items():
        assert torch.equal(finished["block"][key],value)
    assert reference["log"][-1]==finished["log"][-1]
