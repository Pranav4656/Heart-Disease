import csv
import json
import re
from pathlib import Path

ROOT = Path("he_experiment")
INPUTS = [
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
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        return [data]
    return []

def config_name(record):
    for key in ("configuration", "config", "config_name", "name"):
        value = record.get(key)
        if isinstance(value, str) and re.search(r"config[\s_-]*\d+", value, re.I):
            match = re.search(r"config[\s_-]*\d+", value, re.I)
            return re.sub(r"[\s_-]+", "_", match.group(0)).title()
    degree = record.get("poly_modulus_degree")
    if degree:
        return f"Degree_{degree}"
    return None

merged = {}
standalone = []

for filename in INPUTS:
    path = ROOT / filename
    if not path.exists():
        print("Skipping missing file:", filename)
        continue

    for record in load_records(path):
        row = dict(record)
        row["source_file"] = filename
        config = config_name(record)

        if config:
            merged.setdefault(config, {"configuration": config})
            for key, value in row.items():
                if key == "source_file":
                    existing = merged[config].get("source_files", [])
                    if filename not in existing:
                        existing.append(filename)
                    merged[config]["source_files"] = existing
                else:
                    merged[config][key] = value
        else:
            standalone.append(row)

rows = list(merged.values())

# Convert nested values into readable text for CSV and Markdown.
def printable(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value

csv_path = ROOT / "he_three_config_comparison.csv"
all_keys = []
for row in rows:
    for key in row:
        if key not in all_keys:
            all_keys.append(key)

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: printable(v) for k, v in row.items()})

md_path = ROOT / "he_three_config_comparison.md"
preferred = [
    "configuration",
    "poly_modulus_degree",
    "coeff_mod_bit_sizes",
    "test_samples",
    "prediction_agreement",
    "mean_absolute_score_error",
    "max_absolute_score_error",
    "total_seconds",
    "mean_seconds_per_sample",
    "encrypted_score_seconds",
    "serialized_result_bytes",
]
columns = [key for key in preferred if any(key in row for row in rows)]

with md_path.open("w", encoding="utf-8") as f:
    f.write("# Three-Configuration CKKS Experiment Comparison\n\n")
    f.write("Values below are extracted from existing experiment JSON files. ")
    f.write("Blank cells mean the source did not report that metric.\n\n")
    if rows and columns:
        f.write("| " + " | ".join(columns) + " |\n")
        f.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in rows:
            values = []
            for key in columns:
                value = printable(row.get(key, ""))
                value = "" if value is None else str(value)
                values.append(value.replace("|", "\\|").replace("\n", " "))
            f.write("| " + " | ".join(values) + " |\n")
    else:
        f.write("No configuration rows were identified. Check the source JSON files.\n")

    f.write("\n## Additional experiments\n\n")
    for item in standalone:
        f.write(f"### {item.get('source_file', 'Experiment')}\n\n")
        for key, value in item.items():
            if key != "source_file":
                f.write(f"- **{key}:** {printable(value)}\n")
        f.write("\n")

summary_path = ROOT / "he_experiment_consolidated_summary.json"
summary_path.write_text(
    json.dumps(
        {"configurations": rows, "additional_experiments": standalone},
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("Created:")
print(csv_path.resolve())
print(md_path.resolve())
print(summary_path.resolve())
print("\nConfigurations consolidated:", len(rows))
print("Additional experiment records:", len(standalone))
print("\nConfiguration names:", [r.get("configuration") for r in rows])
