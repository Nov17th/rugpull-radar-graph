import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import duckdb
import pytest
original = duckdb.connect
def connect(*args, **kwargs):
    kwargs.setdefault("config", {"memory_limit":"4GB", "threads":int(os.environ["DUCKDB_THREADS"])})
    return original(*args, **kwargs)
duckdb.connect = connect
raise SystemExit(pytest.main(sys.argv[1:]))
