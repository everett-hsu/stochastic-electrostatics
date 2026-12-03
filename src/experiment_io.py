"""Small helper for saving numerical results alongside the figures."""
import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_csv(filename, header, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
