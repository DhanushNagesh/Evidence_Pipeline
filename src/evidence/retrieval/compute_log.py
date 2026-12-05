"""Runtime and hardware of model work, logged per batch to `retrieval_compute_log`."""

import platform
import subprocess
from functools import lru_cache

import psycopg
from psycopg.types.json import Jsonb


@lru_cache(maxsize=1)
def hardware() -> dict:
    import torch

    info = {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    if platform.system() == "Darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("ram_bytes", "hw.memsize")):
            try:
                out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
                info[key] = out.stdout.strip()
            except OSError:
                pass
    return info


def log_compute(
    conn: psycopg.Connection,
    kind: str,
    model_id: str,
    label: str,
    device: str,
    n_items: int,
    seconds: float,
) -> None:
    if n_items <= 0:
        return
    conn.execute(
        "INSERT INTO retrieval_compute_log"
        " (kind, model_id, label, device, n_items, seconds, hardware)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (kind, model_id, label, device, n_items, seconds, Jsonb(hardware())),
    )
    conn.commit()


def summarize(conn: psycopg.Connection, label: str) -> list[dict]:
    """Totals per (kind, model, device) of everything logged for `label`."""
    rows = conn.execute(
        "SELECT kind, model_id, device, sum(n_items), sum(seconds), min(logged_at),"
        " max(logged_at), (array_agg(hardware ORDER BY logged_at DESC))[1]"
        " FROM retrieval_compute_log WHERE label = %s GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
        (label,),
    ).fetchall()
    return [
        {
            "kind": k,
            "model_id": m,
            "device": d,
            "items": int(n),
            "seconds": round(float(s), 1),
            "items_per_second": round(n / s, 1) if s else None,
            "first_logged": first.date().isoformat(),
            "last_logged": last.date().isoformat(),
            "hardware": hw,
        }
        for k, m, d, n, s, first, last, hw in rows
    ]
