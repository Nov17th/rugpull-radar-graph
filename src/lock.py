"""Lock on the final test set (docs/CONVENTIONS.md, "Test sets").

Any script that would score or evaluate a token created in the final test range (config.FINAL["test"]) must
pass --unlock-test, and only from config.TEST_UNLOCK (UTC date) onward. The development test set (24-27 Aug)
is not locked.
"""
import sys
from datetime import datetime, timezone

from src.config import FINAL, TEST_UNLOCK
from src.data.hf_files import parse_day

FINAL_LO = parse_day(FINAL["test"][0]).timestamp()
FINAL_HI = parse_day(FINAL["test"][1]).timestamp()


def touches_final(lo_ts: float, hi_ts: float) -> bool:
    """True when [lo_ts, hi_ts) overlaps the final test range."""
    return lo_ts < FINAL_HI and hi_ts > FINAL_LO


def require_unlock(lo_ts: float, hi_ts: float, unlock: bool, what: str, today=None) -> None:
    """Stop the script when [lo_ts, hi_ts) touches the final test set and it is not unlocked."""
    if not touches_final(lo_ts, hi_ts):
        return
    today = today or datetime.now(timezone.utc).date()
    if not unlock:
        sys.exit(f"{what} touches the final test set {FINAL['test'][0]} - {FINAL['test'][1]}. "
                 f"It is locked until {TEST_UNLOCK}: pass --unlock-test from that day on.")
    if today < parse_day(TEST_UNLOCK).date():
        sys.exit(f"The final test set is locked until {TEST_UNLOCK} (today is {today}).")
