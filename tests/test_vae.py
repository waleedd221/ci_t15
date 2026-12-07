import torch

from src.models.autoencoder import Autoencoder, Encoder
from src.models.vae import VAE, active_units, kl_per_image, vae_loss


def test_shapes_and_range():
    vae = VAE(128)
    x = torch.rand(4, 3, 64, 64)
    vae.train()
    out, mu, logvar = vae(x)
    assert out.shape == x.shape and mu.shape == (4, 128) and logvar.shape == (4, 128)
    assert out.min() >= 0 and out.max() <= 1
    assert vae.sample(5).shape == (5, 3, 64, 64)


def test_encoder_keys_match_plain_autoencoder():
    """So probe / fine-tuning code can load `encoder.*` from a VAE checkpoint unchanged."""
    vae_keys = {k: v.shape for k, v in VAE(128).state_dict().items() if k.startswith("encoder.")}
    ae_keys = {k: v.shape for k, v in Autoencoder(128).state_dict().items() if k.startswith("encoder.")}
    assert vae_keys == ae_keys
    enc = Encoder(128)
    enc.load_state_dict({k[8:]: v for k, v in VAE(128).state_dict().items() if k.startswith("encoder.")},
                        strict=True)


def test_kl_is_zero_at_the_prior_and_positive_elsewhere():
    mu, logvar = torch.zeros(3, 128), torch.zeros(3, 128)
    assert torch.allclose(kl_per_image(mu, logvar), torch.zeros(3))
    assert (kl_per_image(torch.ones(3, 128), torch.zeros(3, 128)) > 0).all()


def test_eval_mode_is_deterministic():
    vae = VAE(64).eval()
    x = torch.rand(2, 3, 64, 64)
    assert torch.equal(vae(x)[0], vae(x)[0])


def test_loss_decreases_and_active_units():
    torch.manual_seed(0)
    vae = VAE(32)
    x = torch.rand(16, 3, 64, 64)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    vae.train()
    losses = []
    for _ in range(30):
        out, mu, logvar = vae(x)
        loss, _, _ = vae_loss(out, x, mu, logvar, beta=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert 0 <= active_units(mu.detach()) <= 32
