"""Offline enrichment for a bounded TV3 label interval."""
import duckdb


def sql_path(path):
    return "'" + path.as_posix().replace("'", "''") + "'"


def enrich_creates(con, creates, quotes, out, start_ts, end_ts):
    """Publish only after both sides of the dev join are validated."""
    if out.exists():
        raise FileExistsError(out)
    source = f"read_parquet({sql_path(creates)})"
    reserve = f"read_parquet({sql_path(quotes)})"
    columns = {r[0] for r in con.execute(f"describe select * from {reserve}").fetchall()}
    if not {"mint", "c_vsol"} <= columns:
        raise ValueError("quote source needs mint and c_vsol")
    if "virtual_sol_reserves" in {r[0] for r in con.execute(f"describe select * from {source}").fetchall()}:
        raise ValueError("creates input already carries virtual_sol_reserves")
    for name, relation in (("creates", source), ("quotes", reserve)):
        if con.execute(f"select count(*) <> count(distinct mint) from {relation}").fetchone()[0]:
            raise ValueError(f"{name}: null or duplicate mint")
    required = f"c.created_ts >= {int(start_ts)} AND c.created_ts < {int(end_ts)}"
    missing, nulls = con.execute(f"""select count_if(r.mint is null),
        count_if(r.mint is not null and r.c_vsol is null)
        from {source} c left join {reserve} r using(mint) where {required}""").fetchone()
    if missing or nulls:
        raise ValueError(f"label window reserve evidence missing: {missing} missing mint, {nulls} null reserve")
    stage = out.with_suffix(".pending")
    con.execute(f"""copy (select c.*,r.c_vsol as virtual_sol_reserves
        from {source} c left join {reserve} r using(mint))
        to {sql_path(stage)} (format parquet)""")
    stage.replace(out)
