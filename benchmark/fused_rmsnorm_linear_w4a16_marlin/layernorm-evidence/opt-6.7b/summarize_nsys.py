"""Extract one launch and two event-record APIs for each named probe range."""
import csv
import sqlite3
from pathlib import Path
import sys


def main() -> None:
    database, output = map(Path, sys.argv[1:3])
    with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT start, end, text FROM NVTX_EVENTS
            WHERE text IN ('vllm_opt_layernorm', 'prepared_cuda')
            ORDER BY start
        """).fetchall()
        with output.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "record_to_launch_us", "launch_api_us",
                             "launch_to_end_record_us", "kernel_us"))
            for start, end, name in ranges:
                events = db.execute("""
                    SELECT r.start, r.end, r.correlationId, s.value
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
                    WHERE r.start >= ? AND r.end <= ? AND
                      (s.value LIKE 'cudaEventRecord%' OR s.value LIKE 'cudaLaunchKernel%')
                    ORDER BY r.start
                """, (start, end)).fetchall()
                begin, launch, stop = events
                assert "EventRecord" in begin[3] and "LaunchKernel" in launch[3]
                assert "EventRecord" in stop[3]
                kernel, = db.execute("""
                    SELECT end - start FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId=?
                """, (launch[2],)).fetchall()
                writer.writerow((name, (launch[0] - begin[1]) / 1000,
                                 (launch[1] - launch[0]) / 1000,
                                 (stop[0] - launch[1]) / 1000, kernel[0] / 1000))


if __name__ == "__main__":
    main()
