"""Config loading and small JSONL helpers shared by every pipeline stage."""
import json
from pathlib import Path


def load_config(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def run_dir(cfg):
    d = Path(cfg["output_dir"]) / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
