"""Dummy adapter package (reference implementation of the Adapter contract)."""

__all__ = ["DummyAdapter", "run_from_config"]


def __getattr__(name: str):
	if name in __all__:
		from adapters.dummy import executor

		return getattr(executor, name)
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
