import csv
import json
from pathlib import Path

ROOT = Path("he_experiment")

FILES = [
    "three_he_config_benchmark.json",
    "multi_sample_he_validation.json",
    "random_200_sample_validation.json",
    "full_test_config1_validation.json",
    "client_server_ckks_test.json",
    "logistic_regression_metrics.json",
]

def load_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        return [data]
    return []

def show(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)

all_rows = []
sections = []

for filename in FILES:
    path = ROOT / filename
    if not path.exists():
        print("Missing, skipped:", filename)
        continue

    records = load_records(path)
    sections.append((filename, records))

    for index, record in enumerate(records, start=1):
        row = {
            "source_file": filename,
            "record_number": index,
        }
        row.update(record)
        all_rows.append(row)

# Long-format CSV: each source record remains a separate row.
fieldnames = []
for row in all_rows:
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

csv_path = ROOT / "he_results_separate_experiments.csv"
with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in all_rows:
        writer.writerow({key: show(value) for key, value in row.items()})

# Human-readable report, with each experiment kept separate.
md_path = ROOT / "he_results_separate_experiments.md"

with md_path.open("w", encoding="utf-8") as f:
    f.write("# HE Experiment Results — Separate Evaluations\n\n")
    f.write(
        "Each section below comes from its own original JSON file. "
        "Metrics from different experiments are not merged or substituted.\n\n"
    )

    for filename, records in sections:
        f.write(f"## {filename}\n\n")

        if not records:
            f.write("No records found.\n\n")
            continue

        keys = []
        for record in records:
            for key in record:
                if key not in keys:
                    keys.append(key)

        f.write("| Record | " + " | ".join(keys) + " |\n")
        f.write("| --- | " + " | ".join(["---"] * len(keys)) + " |\n")

        for index, record in enumerate(records, start=1):
            values = [str(index)]
            for key in keys:
                value = show(record.get(key, ""))
                values.append(value.replace("|", "\\|").replace("\n", " "))
            f.write("| " + " | ".join(values) + " |\n")

        f.write("\n")

print("Created:")
print(csv_path.resolve())
print(md_path.resolve())
print("Separate source records:", len(all_rows))
for filename, records in sections:
    print(f"  {filename}: {len(records)} record(s)")
