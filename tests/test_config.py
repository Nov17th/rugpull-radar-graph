from src.config import CHECKPOINTS, DATA_START, FINAL, SPLITS


def test_splits_are_ordered_and_disjoint():
    train, val, test = SPLITS["train"], SPLITS["val"], SPLITS["test"]
    assert DATA_START < train[0] < train[1] <= val[0] < val[1] <= test[0] < test[1]


def test_purge_day_between_train_and_val():
    # labels need 24 h to settle, so the last train day must end at least one day before validation starts
    assert SPLITS["train"][1] < SPLITS["val"][0]


def test_final_test_after_development_and_inside_data():
    assert SPLITS["test"][1] < FINAL["data_start"] < FINAL["score_start"] == FINAL["test"][0]
    assert FINAL["test"][1] <= "2026-10-07"   # the trade data stops at 03:30 on 8 Oct


def test_checkpoints():
    assert CHECKPOINTS == sorted(CHECKPOINTS)
