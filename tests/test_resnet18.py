"""Offline architecture and checkpoint round-trip tests."""
import torch
from src.models.resnet18 import build_resnet18
from src.training.experiment_io import save_checkpoint, calculate_sha256


def test_architecture():
    model = build_resnet18(pretrained=False).eval()
    assert model.fc.in_features == 512
    assert model.fc.out_features == 10
    assert sum(p.numel() for p in model.parameters()) == 11_181_642
    assert all(p.requires_grad for p in model.parameters())
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 64, 64))
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_checkpoint_round_trip(tmp_path):
    model = build_resnet18(pretrained=False).eval()
    path = tmp_path / 'resnet18.pt'
    digest = save_checkpoint(model, path)
    assert digest == calculate_sha256(path)
    restored = build_resnet18(pretrained=False).eval()
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    sample = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(model(sample), restored(sample))
