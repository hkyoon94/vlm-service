import json

from transformers import AutoProcessor

with open("/config.json") as f:
    cfg = json.load(f)

processor = AutoProcessor.from_pretrained(cfg["model"]["path"])
