from __future__ import annotations
from typing import Any, Iterable, Optional

import numpy as np


class Tensor:
    def __init__(self, name: str, array: np.ndarray):
        self._name = name
        self._arr = array
    def name(self) -> str: return self._name
    def as_numpy(self) -> np.ndarray: return self._arr
    # 필요 시:
    def to_dlpack(self) -> Any:
        raise NotImplementedError("stub")


class InferenceResponse:
    def __init__(
        self,
        output_tensors: Optional[Iterable[Tensor]] = None,
        error: Optional["TritonModelException"] = None
    ):
        self._tensors = list(output_tensors or [])
        self._error = error
    def output_tensors(self) -> list[Tensor]: return self._tensors
    def has_error(self) -> bool: return self._error is not None
    def error(self) -> "TritonModelExceptionErrorMessage":
        return TritonModelExceptionErrorMessage(
            str(self._error)
        ) if self._error else TritonModelExceptionErrorMessage("")


class InferenceRequest:
    def __init__(self, model_name: str, inputs: list[Tensor], requested_output_names: list[str]):
        self.model_name = model_name
        self._inputs = {t.name(): t for t in inputs}
        self.requested_output_names = requested_output_names
    def exec(self) -> InferenceResponse:
        raise NotImplementedError("stub")
    def get_response_sender(self) -> DecoupledSender:
        raise NotImplementedError("stub")


class DecoupledSender:
    def __init__(self): ...
    def send(self) -> Any:
        raise NotImplementedError("stub")


class TritonModelExceptionErrorMessage:
    def __init__(self, msg: str): self._msg = msg
    def message(self) -> str: return self._msg


class TritonModelException(Exception): ...


def get_input_tensor_by_name(request: InferenceRequest, name: str) -> Tensor:
    return request._inputs[name]


def get_output_tensor_by_name(response: InferenceResponse, name: str) -> Tensor:
    for t in response.output_tensors():
        if t.name() == name:
            return t
    raise KeyError(name)


class Logger:
    def log_info():
        raise NotImplementedError("stub")
    def log_warn():
        raise NotImplementedError("stub")
    def log_error():
        raise NotImplementedError("stub")
    def log_verbose():
        raise NotImplementedError("stub")
