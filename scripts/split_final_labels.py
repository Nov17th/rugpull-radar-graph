"""Move the final-test labels to labels_final.parquet and drop label/outcome columns from the feature tables.

- labels_final.parquet = mint + every label, outcome and after-checkpoint column of tokens.parquet.
- tokens.parquet keeps: identifiers, creation-time fields, histgap_h (create gaps BEFORE creation) and exclude.
- features_*.parquet drop label and outcome_ts; they keep open_t, exclude, created_ts, mayhem.
- Other tables (e.g. graph features) are only checked for label columns.
No metric or correlation with the labels is computed; only the remaining column names are printed.

Run it after every table that needs past outcomes (history features, graph seeds) has been built.
To score on 22 Dec: features.merge(labels_final[["mint", "label", ...]], on="mint").

    python scripts/split_final_labels.py [folder in data/processed, default final]
"""
import sys
from pathlib import Path

import pyarrow.parquet as pq

D = Path(__file__).resolve().parents[1] / "data" / "processed" / (sys.argv[1] if len(sys.argv) > 1 else "final")
KEEP_TOK = ["mint", "creator", "tx_signer", "token_name", "symbol", "uri", "is_mayhem_mode", "created_ts", "slot",
            "tx_index", "histgap_h", "exclude"]
DROP_FEAT = ["label", "outcome_ts"]


def main() -> None:
    tok_f, lab_f = D / "tokens.parquet", D / "labels_final.parquet"
    tok = pq.read_table(tok_f)
    label_cols = [c for c in tok.column_names if c not in KEEP_TOK]
    assert set(KEEP_TOK) <= set(tok.column_names), set(KEEP_TOK) - set(tok.column_names)
    if not label_cols:
        sys.exit(f"{tok_f} has no label columns left (already split?)")
    pq.write_table(tok.select(["mint"] + label_cols), lab_f)
    pq.write_table(tok.select(KEEP_TOK), tok_f)
    print(f"labels_final.parquet: {tok.num_rows:,} rows, columns: {['mint'] + label_cols}")
    print(f"tokens.parquet keeps: {KEEP_TOK}")

    for f in sorted(D.glob("features_*.parquet")):
        t = pq.read_table(f)
        keep = [c for c in t.column_names if c not in DROP_FEAT]
        pq.write_table(t.select(keep), f)
        print(f"{f.name} ({t.num_rows:,} rows) keeps {len(keep)} columns: {keep}")
    leak = {f.name: sorted(set(pq.read_schema(f).names) & (set(label_cols) | set(DROP_FEAT)))
            for f in D.glob("*.parquet") if f.name != lab_f.name}
    assert not any(leak.values()), leak
    print("No file other than labels_final.parquet has a label or outcome column.")


if __name__ == "__main__":
    main()
