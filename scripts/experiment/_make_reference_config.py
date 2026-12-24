"""Write the config that trains CRSecPO on the g2 pairs with another reference level."""
import json
import os
from pathlib import Path
import sys

from _model_settings import write_generated_config
from secpo.crsecpo.json_io import logical_jsonl_sha256

variant = sys.argv[1]
directory = Path(os.environ["CFG_DIR"])
config = json.loads((directory / "train_experiment.json").read_text())
config["reference_control"] = {"variant": variant, "pair_variant": "g2",
                               "train_sha256": logical_jsonl_sha256(Path(os.environ["FROZEN_DIR"]) / "train_pairs.jsonl"),
                               "validation_sha256": logical_jsonl_sha256(config["eval_data_file"])}
write_generated_config(directory / f"{variant}.json", config)
