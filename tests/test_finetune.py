import json

import pytest

from duet.config import Config
from duet.finetune import SequenceDataset, mix_sequences
from duet.preprocess import build_sequences, write_sequences

from .conftest import random_notes


def _data(tmp_path):
    seqs, _ = build_sequences([random_notes(400, seed=s, step=0.15) for s in range(3)])
    d = tmp_path / "processed" / "PX"
    write_sequences(seqs[:4], d / "train.txt")
    write_sequences(seqs[4:6] or seqs[:1], d / "valid.txt")
    return d


def test_dataset_and_mix():
    ds = SequenceDataset([[1, 2, 3], [4, 5, 6]])
    item = ds[1]
    assert item["input_ids"].tolist() == [4, 5, 6] and item["labels"].tolist() == [4, 5, 6]
    short = SequenceDataset([[1, 2], [1, 2, 3]])[0]
    assert short["input_ids"].tolist() == [1, 2, 0] and short["labels"].tolist() == [1, 2, -100]
    assert short["attention_mask"].tolist() == [1, 1, 0]
    with pytest.raises(ValueError):
        SequenceDataset([])
    mixed = mix_sequences([[1]] * 10, [[2]] * 3, ratio=0.5)
    assert len(mixed) == 15 and mixed.count([2]) == 5


@pytest.mark.slow
@pytest.mark.parametrize("lora", [False, True])
def test_finetune_smoke(tmp_path, tiny_model_dir, lora):
    from duet.finetune import finetune

    cfg = Config()
    cfg.finetune.batch_size = 2
    cfg.finetune.grad_accum = 1
    cfg.finetune.epochs = 2
    data = _data(tmp_path)
    out = tmp_path / "model"
    metrics = finetune(cfg, "PX", lora=lora, base_model=str(tiny_model_dir), data_dir=data, out_dir=out, device="cpu")
    assert metrics["train"] and metrics["valid"]
    assert (out / "metrics.json").exists() and (out / "loss.png").exists()
    meta = json.loads((out / "duet_meta.json").read_text())
    assert meta["lora"] is lora
    assert (out / ("adapter_config.json" if lora else "config.json")).exists()
