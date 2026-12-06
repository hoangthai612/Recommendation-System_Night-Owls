from cinerec.data.splitter import DataSplitter, GlobalTemporalSplitter, RatioSplitter, StratifiedSplitter
from cinerec.exceptions import InvalidRequestError

class SplitterFactory:
    """Registry-based factory tạo DataSplitter theo tên policy."""
    def __init__(self) -> None:
        self._registry = {
            "legacy-random": StratifiedSplitter,
            "global-ratio": RatioSplitter,
            "global-time": GlobalTemporalSplitter,
        }

    def create(self, policy_name: str, **kwargs: object) -> DataSplitter:
        if type(policy_name) is not str or not policy_name.strip():
            raise InvalidRequestError(f"policy_name must be a non-empty string, got {policy_name}")
        if policy_name not in self._registry:
            available_policies = tuple(sorted(self._registry.keys()))
            supported = ", ".join(available_policies)
            raise InvalidRequestError(f"Unknown split policy {policy_name}. Available policies: {supported}")

        builder = self._registry[policy_name]
        try:
            splitter = builder(**kwargs)
        except TypeError as exc:
            raise InvalidRequestError(f"Invalid arguments for split policy {policy_name}: {exc}") from exc

        if not isinstance(splitter, DataSplitter):
            raise InvalidRequestError(f"Builder for policy {policy_name} must return a DataSplitter", f"got {type(splitter).__name__}")
            
        return splitter