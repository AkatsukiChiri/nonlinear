"""Extract eager host submission and kernel duration per tagged invocation."""

import csv
from pathlib import Path
import sqlite3
import sys


def main() -> None:
    database, output = map(Path, sys.argv[1:3])
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        rows = connection.execute("""
            SELECT text, start, end FROM NVTX_EVENTS
            WHERE text IN ('dense', 'schedule') AND end IS NOT NULL
            ORDER BY start
        """).fetchall()
        with output.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow((
                "path", "start_record_to_launch_us", "launch_api_us",
                "launch_to_stop_record_us", "kernel_us",
            ))
            for path, start, end in rows:
                launch, = connection.execute("""
                    SELECT r.start, r.end, r.correlationId, r.globalTid
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                    WHERE r.start>=? AND r.end<=? AND s.value LIKE 'cudaLaunchKernel%'
                """, (start, end)).fetchall()
                launch_start, launch_end, correlation, thread = launch
                records = connection.execute("""
                    SELECT r.start, r.end
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                    WHERE r.globalTid=? AND s.value LIKE 'cudaEventRecord%'
                    ORDER BY r.start
                """, (thread,)).fetchall()
                before = max(record_end for _, record_end in records if record_end <= start)
                after = min(record_start for record_start, _ in records if record_start >= end)
                kernel, = connection.execute("""
                    SELECT end - start FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=?
                """, (correlation,)).fetchall()
                writer.writerow((
                    path, (launch_start - before) / 1000, (launch_end - launch_start) / 1000,
                    (after - launch_end) / 1000, kernel[0] / 1000,
                ))


if __name__ == "__main__":
    main()
