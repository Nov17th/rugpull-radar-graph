"""Packages for the blind review: what each reviewer may see, and nothing else.

  python -m src.golden.handout --name dev

writes data/golden/<name>/handout/:
  reviewer_1.zip, reviewer_2.zip  cards/ (no label, no dataset field), the reviewer's own sheet, REVIEWER_GUIDE.md
  adjudicator.zip                 cards/, adjudication.csv (both verdicts and reasons), REVIEWER_GUIDE.md;
                                  only once `score --adjudication` has written adjudication.csv
key.csv, chain.csv, evidence/, strata.csv and protocol.json are never packed. Filled sheets come back to
data/golden/<name>/ under the same names, then `python -m src.golden.score --name <name>` reads them.
"""
import argparse
import zipfile
from pathlib import Path

from src.golden.sample import GOLDEN

DOC = Path(__file__).resolve().parents[2] / "docs" / "GOLDEN_SET.md"
NEVER = {"key.csv", "chain.csv", "strata.csv", "protocol.json"}


def guide() -> str:
    """The Layer 2 section of docs/GOLDEN_SET.md."""
    text = DOC.read_text(encoding="utf-8")
    start = text.index("## Layer 2")
    end = text.index("\n## ", start + 1)
    return "# Golden set: reviewer guide\n\n" + text[start:end].split("\n", 1)[1].strip() + "\n"


def pack(dest: Path, out: Path, sheet: str) -> list[str]:
    cards = sorted((out / "cards").glob("*.md"))
    if not cards:
        raise SystemExit(f"no cards in {out / 'cards'}: run python -m src.golden.evidence first")
    names = [f"cards/{c.name}" for c in cards] + [sheet, "REVIEWER_GUIDE.md"]
    assert not NEVER & set(names)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for c in cards:
            z.write(c, f"cards/{c.name}")
        z.write(out / sheet, sheet)
        z.writestr("REVIEWER_GUIDE.md", guide())
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="dev")
    a = ap.parse_args()
    out = GOLDEN / a.name
    hand = out / "handout"
    hand.mkdir(exist_ok=True)
    sheets = [f"reviewer_{k}.csv" for k in (1, 2)]
    if (out / "adjudication.csv").exists():
        sheets.append("adjudication.csv")
    for sheet in sheets:
        if not (out / sheet).exists():
            raise SystemExit(f"{out / sheet} not found: run python -m src.golden.sample first")
        dest = hand / ("adjudicator.zip" if sheet == "adjudication.csv" else sheet.replace(".csv", ".zip"))
        n = len(pack(dest, out, sheet))
        print(f"{dest} ({n} files)")


if __name__ == "__main__":
    main()
