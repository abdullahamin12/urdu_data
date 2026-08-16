"""
merge_queues.py — Merge all per-PC partition CSVs into one master queue.

Single-PC setup : only m3_queue_pc0.csv exists → trivially merged.
Two-PC setup    : merges m3_queue_pc0.csv + m3_queue_pc1.csv.

Run automatically by run.py — you do NOT need to run this manually.
"""

import csv
import glob
import os

from config import OUTPUT_DIR, QUEUE_CSV

QUEUE_FIELDS = [
    "Identifier", "Title", "Author", "Year", "Status",
    "Pages_Downloaded", "Pages_Failed", "Book_Dir", "Download_Status",
]


def merge():
    # Find all partition files in the local output directory
    pattern = os.path.join(OUTPUT_DIR, "m3_queue_pc*.csv")
    parts   = sorted(glob.glob(pattern))

    if not parts:
        print(f"❌ No partition files found in {OUTPUT_DIR}")
        print("   Make sure Module 3 has finished before merging.")
        return

    print(f"Found {len(parts)} partition file(s): {[os.path.basename(p) for p in parts]}")

    total = 0
    with open(QUEUE_CSV, "w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=QUEUE_FIELDS)
        writer.writeheader()

        for part_path in parts:
            try:
                with open(part_path, encoding="utf-8") as in_f:
                    rows = list(csv.DictReader(in_f))
                writer.writerows(rows)
                total += len(rows)
                print(f"  {os.path.basename(part_path)}: {len(rows):,} books")
            except Exception as e:
                print(f"  WARNING: Could not read {part_path}: {e}")

    print(f"\n✅ Merged {total:,} books → {QUEUE_CSV}")
    print("Module 4 (OCR) is ready to run.")


if __name__ == "__main__":
    merge()