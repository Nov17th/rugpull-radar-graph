from src.config import CHECKPOINTS, SPLITS


def test_splits_are_ordered_and_disjoint():
    train, val, test = SPLITS["train"], SPLITS["val"], SPLITS["test"]
    assert train[0] < train[1] <= val[0] < val[1] <= test[0] < test[1]


def test_checkpoints():
    assert CHECKPOINTS == sorted(CHECKPOINTS)
