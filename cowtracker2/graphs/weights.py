from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from safetensors import SafetensorError

# safetensors annotates a path without type arguments.
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]
from torch import nn


@dataclass(frozen=True, eq=False)
class CowTracker2Weights:
    """
    Weights of an upstream checkpoint.

    Parameters
    ----------
    tensors : Mapping[str, torch.Tensor]
        Tensors by upstream parameter name.
    """

    # The mask token of DINOv3, which only training uses.
    UNUSED: ClassVar[frozenset[str]] = frozenset({"aggregator.patch_embed.mask_token"})
    BIAS_MASK_SUFFIX: ClassVar[str] = "_mask"

    tensors: Mapping[str, torch.Tensor]

    @classmethod
    def read(cls, path: Path) -> "CowTracker2Weights":
        """
        Map a checkpoint into memory, so that a weight is read from the disk when it is first used.

        Parameters
        ----------
        path : Path
            ``cowtracker2.safetensors`` or a file like it.

        Returns
        -------
        CowTracker2Weights
            Its weights, on the CPU.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file is not a safetensors file.
        """
        if not path.is_file():
            raise FileNotFoundError(f"No CoWTracker2 checkpoint at {path}.")
        try:
            tensors: dict[str, torch.Tensor] = load_file(path)
        except SafetensorError as error:
            raise ValueError(f"{path} is not a safetensors file.") from error
        return cls(tensors)

    def load_into(self, modules: Mapping[nn.Module, Mapping[str, str]]) -> None:
        """
        Make the weights the parameters of the modules that together form the network, without copying them.

        Parameters
        ----------
        modules : Mapping[nn.Module, Mapping[str, str]]
            For each module, the upstream prefix of the parameters below each of its own prefixes. The modules may be on
            the meta device.

        Raises
        ------
        ValueError
            If a weight is missing, left over or of another shape.
        """
        expected: dict[nn.Module, dict[str, str]] = {
            module: {name: self._upstream_name(name, prefixes) for name in module.state_dict()}
            for module, prefixes in modules.items()
        }
        shapes: dict[str, torch.Size] = {
            names[name]: tensor.shape
            for module, names in expected.items()
            for name, tensor in module.state_dict().items()
        }
        available: dict[str, torch.Tensor] = {
            name: self._without_masked_bias(name, self._as_linear(tensor, shapes.get(name)))
            for name, tensor in self.tensors.items()
            if name not in self.UNUSED and not self._is_bias_mask(name)
        }
        problems: list[str] = [
            *(f"missing {name}" for name in shapes.keys() - available.keys()),
            *(f"unknown {name}" for name in available.keys() - shapes.keys()),
            *(
                f"{name} has shape {tuple(available[name].shape)} instead of {tuple(shapes[name])}"
                for name in shapes.keys() & available.keys()
                if available[name].shape != shapes[name]
            ),
        ]
        if problems:
            shown: str = "; ".join(sorted(problems)[:5])
            raise ValueError(f"The weights do not fit the network ({len(problems)} problems): {shown}.")
        for module, names in expected.items():
            module.load_state_dict({name: available[upstream] for name, upstream in names.items()}, assign=True)

    def _is_bias_mask(self, name: str) -> bool:
        return name.endswith(f".bias{self.BIAS_MASK_SUFFIX}")

    def _without_masked_bias(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        # Upstream multiplies the bias of the queries, keys and values by a mask that removes that of the keys.
        mask: torch.Tensor | None = self.tensors.get(f"{name}{self.BIAS_MASK_SUFFIX}")
        return tensor if mask is None else tensor * mask

    @staticmethod
    def _as_linear(tensor: torch.Tensor, shape: torch.Size | None) -> torch.Tensor:
        # Upstream stores linear layers applied to points as 1x1 convolutions.
        is_pointwise: bool = shape is not None and len(shape) == 2 and tuple(tensor.shape) == (*shape, 1, 1)
        return tensor.flatten(1) if is_pointwise else tensor

    @staticmethod
    def _upstream_name(name: str, prefixes: Mapping[str, str]) -> str:
        own, upstream = next((own, upstream) for own, upstream in prefixes.items() if name.startswith(own))
        return f"{upstream}{name.removeprefix(own)}"
