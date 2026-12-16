"""Separate label columns after every feature table has been built."""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

D = Path(__file__).resolve().parents[1] / "data" / "processed" / (sys.argv[1] if len(sys.argv) > 1 else "final")
KEEP_TOK = ["mint", "creator", "tx_signer", "token_name", "symbol", "uri", "is_mayhem_mode", "created_ts", "slot",
            "tx_index", "histgap_h", "exclude"]
DROP_FEAT = {"label", "outcome_ts"}


def publish(stage, manifest):
    # All files were written before the manifest. Missing staged files have
    # already been atomically moved into place by an interrupted publication.
    for name in json.loads(manifest.read_text(encoding="utf-8")):
        source = stage / name
        if source.exists():
            source.replace(D / name)
        elif not (D / name).is_file():
            raise RuntimeError(f"Cannot resume split: missing {name}")
    manifest.unlink()
    stage.rmdir()


def main() -> None:
    tok_f, lab_f = D / "tokens.parquet", D / "labels_final.parquet"
    stage = D / ".split-staging"
    manifest = stage / "pending.json"
    if manifest.is_file():
        publish(stage, manifest)
        return

    token_schema = pq.read_schema(tok_f).names
    missing = set(KEEP_TOK) - set(token_schema)
    if missing:
        raise ValueError(f"Missing token columns: {sorted(missing)}")
    label_cols = [col for col in token_schema if col not in KEEP_TOK]
    if not label_cols:
        sys.exit(f"{tok_f} has no label columns left (already split?)")
    if lab_f.exists():
        raise ValueError(f"Refusing to overwrite existing {lab_f.name}")

    projections = {tok_f: KEEP_TOK}
    forbidden = set(label_cols) | DROP_FEAT
    for path in sorted(D.glob("*.parquet")):
        if path == tok_f:
            continue
        columns = pq.read_schema(path).names
        keep = [col for col in columns if col not in DROP_FEAT] if path.match("features_*.parquet") else columns
        leaked = set(keep) & forbidden
        if leaked:
            raise ValueError(f"{path.name} has label or outcome columns: {sorted(leaked)}")
        if columns != keep:
            projections[path] = keep

    stage.mkdir(exist_ok=True)
    pq.write_table(pq.read_table(tok_f, columns=["mint", *label_cols]), stage / lab_f.name)
    for path, columns in projections.items():
        pq.write_table(pq.read_table(path, columns=columns), stage / path.name)
    names = [lab_f.name, *(path.name for path in projections)]
    draft = manifest.with_suffix(".tmp")
    draft.write_text(json.dumps(names), encoding="utf-8")
    draft.replace(manifest)
    publish(stage, manifest)
    print("Label columns separated from the feature tables.")


if __name__ == "__main__":
    main()
