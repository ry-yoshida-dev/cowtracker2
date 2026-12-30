from pathlib import Path

import pytest
import torch

# safetensors annotates a path without type arguments.
from safetensors.torch import load_file, save_file  # pyright: ignore[reportUnknownVariableType]

from cowtracker2.graphs import CowTracker2Graphs, CowTracker2Weights, MatrixPrecision
from tests.upstream import SMALL_CONFIG, SmallUpstream, small_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return small_checkpoint(SmallUpstream(), tmp_path_factory.mktemp("weights"))


def test_only_matrix_products_change_type(checkpoint: Path) -> None:
    graphs = CowTracker2Graphs.from_checkpoint(checkpoint, MatrixPrecision.BFLOAT16, SMALL_CONFIG)
    dtypes = {name: tensor.dtype for module in graphs.modules for name, tensor in module.state_dict().items()}
    assert set(dtypes.values()) == {torch.float32, torch.bfloat16}
    assert all(dtype == torch.float32 for name, dtype in dtypes.items() if "norm" in name or name.endswith("gamma"))


def test_modules_are_ready_for_inference(checkpoint: Path) -> None:
    graphs = CowTracker2Graphs.from_checkpoint(checkpoint, config=SMALL_CONFIG)
    for module in graphs.modules:
        assert not module.training
        assert not any(parameter.requires_grad or parameter.is_meta for parameter in module.parameters())
        assert not any(buffer.is_meta for buffer in module.buffers())


def test_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent"):
        CowTracker2Weights.read(tmp_path / "absent")


def test_reports_unreadable_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.write_bytes(b"not a model at all")
    with pytest.raises(ValueError, match="broken"):
        CowTracker2Weights.read(broken)


def test_reports_weights_of_another_network(checkpoint: Path, tmp_path: Path) -> None:
    tensors = load_file(checkpoint)
    del tensors["tracking_head.dyn_out.weight"]
    tensors["tracking_head.extra"] = torch.zeros(1)
    tensors["tracking_head.dyn_out.bias"] = torch.zeros(3)
    other = tmp_path / "other.safetensors"
    save_file(tensors, other)
    with pytest.raises(ValueError, match=r"3 problems.*missing .*dyn_out\.weight.*unknown .*extra"):
        CowTracker2Graphs.from_checkpoint(other, config=SMALL_CONFIG)
