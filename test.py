import asyncio
import io
import secrets

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel

URL = "http://localhost:5000/generate"


class Answer(BaseModel):
    prompt: str
    image: str
    ans: str


class AsyncLoadGenerator:
    PATH_PREFIX = "/home/honggyu/workspace/ops-prac/cifar10-cnn/test-data/"

    def __init__(self):
        prompts = [
            "What's in this image?",
            "Describe this image.",
            "Is there any describable properties in this image?",
            "Is there any readable contents in this image?",
            "Explain what's in this image, step-by-step."
        ]
        image_paths = [
            self.PATH_PREFIX + "airplane.png",
            self.PATH_PREFIX + "bird.png",
            self.PATH_PREFIX + "dog.png",
            self.PATH_PREFIX + "truck.png",
            self.PATH_PREFIX + "video_game.jpg",
        ]
        self.prompts = np.array(prompts, dtype=object)
        self.images = [self._img2buffer(p) for p in image_paths]

    @staticmethod
    def _img2buffer(img_path: str, quality=100) -> tuple[io.BytesIO, str]:
        img = Image.open(img_path).convert("RGB")
        buffer = io.BytesIO()
        p, format = img_path.split(".")
        name = p.split("/")[-1]
        format = "jpeg" if format == "jpg" else format
        img.save(buffer, format=format, quality=quality)
        return buffer, name, format
    
    @staticmethod
    def _crop(text: str, crop_len: int = 100) -> str:
        if len(text) < crop_len:
            return text
        return f"{text[:crop_len]} ..."

    async def _send_one(self, req_ct: int) -> None:
        prompt = np.random.choice(self.prompts)
        img_idx: int = np.random.choice(range(5))
        img, img_name, format = self.images[img_idx]
        img.seek(0)
        job_id = secrets.token_hex(16)
        print(
            f"Sending request: COUNT {req_ct} | [JOB ID] {job_id} "
            f"| prompt: {prompt} | img: {img_name}"
        )
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url=URL,
                files={"image": (f"image.{format}", img, f"image/{format}")},
                data={"job_id": job_id, "prompt": prompt}
            )
        print(
            f"COUNT {req_ct} | Response: [JOB ID] {job_id} "
            f"| prompt: {prompt} | img: {img_name}, | {self._crop(resp.text)}"
        )

    async def generate_load(self, total_req_ct: int = 10, mean_req_interval = 1):
        req_ct = 0
        while req_ct < total_req_ct:
            asyncio.create_task(self._send_one(req_ct))
            req_ct += 1
            await asyncio.sleep(max(0, mean_req_interval + 0.5 * np.random.randn()))

        print("Finished load test")


if __name__ == "__main__":
    load_gen = AsyncLoadGenerator()
    load_gen.images
    asyncio.run(load_gen.generate_load(total_req_ct=100, mean_req_interval=1))
