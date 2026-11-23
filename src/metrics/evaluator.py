from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Evaluator(ABC):
    """Abstract base class for metric evaluators."""

    @abstractmethod
    def compute(self, *args: Any, **kwargs: Any):
        """Compute a metric using the inputs required by its implementation."""
        raise NotImplementedError
