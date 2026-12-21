"""Fast local smoke tests for FIRECOMMANDER V5 preprocessing.

Run from the project root after copying both files into src/:
    .\\.venv\\Scripts\\python.exe .\\src\\27_test_unet_v5_preprocessing.py
"""

import importlib

import numpy as np
import torch


v5 = importlib.import_module("26_train_unet_v5_ablations")


def run_tests():
    previous = torch.zeros((64, 64), dtype=torch.float32)
    previous[32, 32] = 1.0
    previous[0, 0] = -1.0
    fire, known, distance = v5.encode_previous_fire(previous)
    assert fire[32, 32].item() == 1.0
    assert distance[32, 32].item() == 0.0
    assert distance[32, 33].item() > 0.0
    assert known[0, 0].item() == 0.0
    assert fire[0, 0].item() == 0.0

    u, north = v5.wind_degrees_to_uv(
        np.array([[0.0, 90.0, 180.0, 270.0]], dtype=np.float32)
    )
    np.testing.assert_allclose(u.numpy(), [[0, 1, 0, -1]], atol=1e-6)
    np.testing.assert_allclose(north.numpy(), [[1, 0, -1, 0]], atol=1e-6)

    sample = torch.zeros((15, 64, 64), dtype=torch.float32)
    sample[v5.WIND_U_INDEX].fill_(0.0)
    sample[v5.WIND_V_INDEX].fill_(1.0)  # Wind from North
    label = torch.zeros((1, 64, 64))
    valid = torch.ones((1, 64, 64))
    prior = torch.zeros((64, 64))
    label[0, 10, 12] = 1.0
    prior[10, 12] = 1.0
    transformed = v5.augment_with_wind(
        sample, label, valid, prior, 1, False, False
    )
    xt, yt, vt, pt = transformed
    # CCW spatial rotation: a north-facing vector becomes west-facing.
    assert torch.allclose(xt[v5.WIND_U_INDEX], -torch.ones((64, 64)))
    assert torch.allclose(xt[v5.WIND_V_INDEX], torch.zeros((64, 64)))
    assert yt.sum() == 1 and pt.sum() == 1
    assert torch.equal(yt[0], pt)
    assert vt.sum() == 4096

    # Eastward wind origin flips to west under a horizontal reflection.
    sample[v5.WIND_U_INDEX].fill_(1.0)
    sample[v5.WIND_V_INDEX].fill_(0.0)
    flip = v5.augment_with_wind(sample, label, valid, prior, 0, True, False)
    assert torch.allclose(flip[0][v5.WIND_U_INDEX], -torch.ones((64, 64)))

    counts = v5.metric_counts(
        np.array([True, True, False, False]),
        np.array([True, False, True, False]),
    )
    assert counts.tolist() == [1, 1, 1, 1]
    assert abs(v5.metrics_from_counts(counts)["Dice"] - 0.5) < 1e-8

    torch.manual_seed(0)
    logits = torch.randn(2, 1, 4, 4, requires_grad=True)
    targets = (torch.rand(2, 1, 4, 4) > 0.7).float()
    mask = torch.ones_like(targets)
    loss = v5.masked_bce_dice(logits, targets, mask, 3.0)
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    print("V5 preprocessing and loss smoke tests: PASSED")
    print("Verified: unknown masks, distance channel, wind azimuth encoding,")
    print("CCW rotation, horizontal reflection, segmentation metrics, gradients.")


if __name__ == "__main__":
    run_tests()
