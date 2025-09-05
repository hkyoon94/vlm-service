try:
    import triton_python_backend_utils as pb_utils
except Exception:
    import service.pb_utils_helper as pb_utils
import threading

import json

import torch
from transformers import AutoModelForImageTextToText
from transformers.generation.streamers import BaseStreamer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open("config.json") as f:
    cfg = json.load(f)


def convert(request) -> dict[str, torch.Tensor]:
    pixel_values = torch.from_numpy(
        pb_utils.get_input_tensor_by_name(request, "pixel_values").as_numpy()
    ).to(DEVICE)
    pixel_attn_mask = torch.from_numpy(
        pb_utils.get_input_tensor_by_name(request, "pixel_attention_mask").as_numpy()
    ).to(DEVICE)
    input_ids = torch.from_numpy(
        pb_utils.get_input_tensor_by_name(request, "input_ids").as_numpy()
    ).to(DEVICE).long()
    attn_mask = torch.from_numpy(
        pb_utils.get_input_tensor_by_name(request, "attention_mask").as_numpy()
    ).to(DEVICE)
    return {
        "pixel_values": pixel_values,
        "pixel_attention_mask": pixel_attn_mask,
        "input_ids": input_ids,
        "attention_mask": attn_mask,
    }


class SenderStreamer(BaseStreamer):
    def __init__(self, sender, logger):
        self.sender = sender
        self.logger = logger
        self._ct = -1

    def put(self, new_tokens: torch.Tensor) -> None:
        self._ct += 1
        if self._ct > 0:  # for removing prompt stream
            new_tokens = new_tokens.cpu().numpy()
            self.logger.log_verbose(
                f"Generated ids: {new_tokens} | Token counts: {self._ct}"
            )
            if new_tokens:
                output_tensor = pb_utils.Tensor("out_tokens", new_tokens)
                resp = pb_utils.InferenceResponse(output_tensors=[output_tensor])
                self.sender.send(resp)

    def end(self) -> None:
        self.sender.send(pb_utils.InferenceResponse(output_tensors=[]))


class TritonPythonModel:
    def initialize(self, *args):
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg["model"]["path"],
            torch_dtype=torch.bfloat16,
            _attn_implementation="flash_attention_2" if DEVICE == "cuda" else "eager",
        ).to(DEVICE)
        
        self.model.eval()

    def execute(self, requests) -> None:
        logger = pb_utils.Logger
        for req in requests:
            inputs = convert(req)
            sender = req.get_response_sender()
            gen_thread = threading.Thread(
                target=self.model.generate, 
                kwargs=dict(
                    **inputs,
                    max_new_tokens=2048,
                    use_cache=True,
                    do_sample=True,
                    streamer=SenderStreamer(sender, logger),
                )
            )
            gen_thread.start()
            gen_thread.join()
        return
