import numpy as np
from PIL import Image
from torch import Tensor
from transformers import AutoProcessor
from tritonclient.grpc import InferInput, InferRequestedOutput


class SmolVLMProcessor:
    def __init__(self, model_path: str):
        self._processor = AutoProcessor.from_pretrained(model_path)

    @staticmethod
    def _convert(inputs: dict[str, Tensor]) -> list[InferInput]:
        pixel_values = InferInput(
            name="pixel_values",
            shape=inputs["pixel_values"].shape,
            datatype="FP16",
        )
        pixel_values.set_data_from_numpy(
            inputs["pixel_values"].cpu().numpy().astype(np.float16)
        )
        pixel_attn_mask = InferInput(
            name="pixel_attention_mask",
            shape=inputs["pixel_attention_mask"].shape,
            datatype="UINT8",
        )
        pixel_attn_mask.set_data_from_numpy(
            inputs["pixel_attention_mask"].cpu().numpy().astype(np.uint8)
        )
        input_ids = InferInput(
            name="input_ids",
            shape=inputs["input_ids"].shape,
            datatype="UINT32",
        )
        input_ids.set_data_from_numpy(
            inputs["input_ids"].cpu().numpy().astype(np.uint32)
        )
        attn_mask = InferInput(
            name="attention_mask",
            shape=inputs["attention_mask"].shape,
            datatype="UINT8",
        )
        attn_mask.set_data_from_numpy(
            inputs["attention_mask"].cpu().numpy().astype(np.uint8)
        )
        return pixel_values, pixel_attn_mask, input_ids, attn_mask


    def _preprocess(self, img: Image, prompt: str) -> dict[str, Tensor]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            },
        ]
        chat_prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        hf_inputs = self._processor(
            text=chat_prompt, images=[img], return_tensors="pt"
        )
        return hf_inputs

    def process(
        self, img: Image, prompt: str
    ) -> tuple[list[InferInput], list[InferRequestedOutput]]:
        return (
            self._convert(self._preprocess(img, prompt)),
            [InferRequestedOutput("out_tokens")],
        )

    def decode(self, token_id: int) -> str:
        return self._processor.tokenizer.decode(token_id, skip_special_tokens=True)
