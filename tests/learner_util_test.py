import torch

from pipeforward.pipelining.util import dict_to_vector, vector_to_dict


def make_sample_dict():
    return {
        "a": torch.randn(2, 2),
        "b": torch.randn(3),
        "c": torch.randn(1, 4, 5),
    }


def test_dict_to_vector_is_1d():
    d = make_sample_dict()
    vec = dict_to_vector(d)
    assert vec.dim() == 1, "Output of dict_to_vector must always be 1D"


def test_roundtrip_preserves_values():
    d = make_sample_dict()
    d_copy = {k: v.clone() for k, v in d.items()}  # deep copy for comparison

    vec = dict_to_vector(d)
    vector_to_dict(vec, d)

    for k in d:
        assert torch.allclose(d[k], d_copy[k]), f"Mismatch after roundtrip in key {k}"


def test_roundtrip_overwrites_changes():
    d = make_sample_dict()
    d_original = {k: v.clone() for k, v in d.items()}

    vec = dict_to_vector(d)

    # Mutate the dict before writing back
    for t in d.values():
        t.add_(1000.0)

    vector_to_dict(vec, d)

    # Should still match the original values (overwritten by vector)
    for k in d:
        assert torch.allclose(d[k], d_original[k]), f"Key {k} did not get restored"
