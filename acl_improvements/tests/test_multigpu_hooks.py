"""Regression checks for multi-GPU hook indexing and padding alignment."""
import pytest
import torch

from src.extraction.hooks import ResidualStreamHook


def _example_activations(device="cpu"):
    # Every position has a recognizable value for easy indexing assertions.
    return torch.arange(2 * 5 * 3, dtype=torch.float32, device=device).reshape(2, 5, 3)


def test_last_token_right_padding():
    activations = _example_activations()
    hook = ResidualStreamHook(activations={18: activations}, token_position="last")
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    got = hook.get_activation_at_position(18, attention_mask=mask)
    expected = torch.stack([activations[0, 2], activations[1, 3]])
    torch.testing.assert_close(got, expected)


def test_last_token_left_padding():
    activations = _example_activations()
    hook = ResidualStreamHook(activations={30: activations}, token_position="last")
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]])
    got = hook.get_activation_at_position(30, attention_mask=mask)
    torch.testing.assert_close(got, activations[:, 4])


def test_mean_excludes_padding():
    activations = _example_activations()
    hook = ResidualStreamHook(activations={5: activations}, token_position="mean")
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 0, 0, 0]])
    got = hook.get_activation_at_position(5, attention_mask=mask)
    expected = torch.stack([activations[0, 2:5].mean(0), activations[1, :2].mean(0)])
    torch.testing.assert_close(got, expected)


def test_reject_all_padding():
    hook = ResidualStreamHook(activations={1: _example_activations()}, token_position="last")
    with pytest.raises(ValueError, match="fully padded"):
        hook.get_activation_at_position(1, attention_mask=torch.zeros((2, 5)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_mask_cpu_activation_gpu():
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    activations = _example_activations(device=device)
    hook = ResidualStreamHook(activations={18: activations}, token_position="last")
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], device="cpu")
    got = hook.get_activation_at_position(18, attention_mask=mask)
    assert got.device == activations.device
    expected = torch.stack([activations[0, 2], activations[1, 1]])
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_mask_cuda0_activation_cuda1():
    activations = _example_activations(device="cuda:1")
    hook = ResidualStreamHook(activations={18: activations}, token_position="last")
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]], device="cuda:0")
    got = hook.get_activation_at_position(18, attention_mask=mask)
    assert got.device == torch.device("cuda:1")
    torch.testing.assert_close(got, torch.stack([activations[0, 2], activations[1, 4]]))
