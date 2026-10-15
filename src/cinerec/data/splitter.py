from cinerec.data.dataset import DatasetSplits, InteractionDataset


def split_interactions(
    dataset: InteractionDataset,
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    random_seed: int = 42,
) -> DatasetSplits:
    """Member A implements the agreed per-user split with 80/10/10 defaults."""
    raise NotImplementedError("A: implement deterministic train/validation/test split")

