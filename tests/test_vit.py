"""Offline tests of the small vision transformer (Milestone 2, step 1)."""
import torch

from src.models.vit import VisionTransformer, count_parameters
from src.training.experiment_io import save_checkpoint, calculate_sha256


def test_shapes_and_parameters():
    model = VisionTransformer().eval()
    assert model.patch_embed.num_patches == 64              # 8x8 patches of a 64x64 image
    assert model.pos_embed.shape == (1, 65, 192)            # 64 patches + class token
    assert count_parameters(model) == 2_721_226
    with torch.inference_mode():
        logits = model(torch.rand(2, 3, 64, 64))
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_patch_size_4():
    model = VisionTransformer(patch_size=4).eval()
    assert model.patch_embed.num_patches == 256
    with torch.inference_mode():
        assert model(torch.rand(1, 3, 64, 64)).shape == (1, 10)


def test_only_class_token_reaches_head():
    """Changing the head input must change the output; the class token is token 0."""
    model = VisionTransformer(dropout=0.0).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        a = model(x)
        b = model(x.flip(-1))
    assert not torch.allclose(a, b)


def test_one_step_learns():
    torch.manual_seed(0)
    model = VisionTransformer(dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.rand(16, 3, 64, 64), torch.randint(0, 10, (16,))
    loss_fn = torch.nn.CrossEntropyLoss()
    first = loss_fn(model(x), y).item()
    for _ in range(20):
        opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
    assert loss.item() < first


def test_checkpoint_round_trip(tmp_path):
    model = VisionTransformer().eval()
    path = tmp_path / "vit.pt"
    digest = save_checkpoint(model, path)
    assert digest == calculate_sha256(path)
    restored = VisionTransformer().eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x))
