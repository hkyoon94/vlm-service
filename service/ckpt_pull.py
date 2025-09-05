import json

import torch
from transformers import AutoModelForImageTextToText

with open("/config.json") as f:
    cfg = json.load(f)

AutoModelForImageTextToText.from_pretrained(
    cfg["model"]["path"],
    torch_dtype=torch.float16,
)
