import asyncio
import io
import json
from time import time
from typing import AsyncGenerator, Callable

import numpy as np
import tritonclient.grpc as grpc
from PIL import Image
from fastapi import FastAPI, HTTPException, Request, UploadFile, Depends, File
from fastapi.templating import Jinja2Templates
from fastapi.responses import StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from src.models import CancelRequest, CancelResponse, GenerateForm
from src.process import SmolVLMProcessor

with open("/config.json") as f:
    cfg = json.load(f)

MODEL_PATH = cfg["model"]["path"]
MODEL_NAME = cfg["model"]["name"]
TRITON_URL = cfg["triton_url"]

app = FastAPI()
instrumentator = Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
).instrument(app).expose(app, endpoint="/metrics")
templates = Jinja2Templates(directory="/app/src/templates")

processor = SmolVLMProcessor(model_path=MODEL_PATH)


class AsyncStreamingJob:
    def __init__(self, job_id: str):
        self.job_id = job_id

        self.client = grpc.InferenceServerClient(TRITON_URL, verbose=False)
        self.loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=2048)
        self.done = asyncio.Event()

    def _get_callback_fn(self) -> Callable:
        # uses asyncio.loop.call_soon_threadsafe 
        # to guarantee safe callback among multiple-threads

        def callback(result, error) -> None:
            if error is not None:
                msg = str(error)
                self.loop.call_soon_threadsafe(self.queue.put_nowait, f"[ERROR] | {msg}")
                self.loop.call_soon_threadsafe(self.done.set)
                return

            arr: np.ndarray | None = result.as_numpy("out_tokens")
            if arr is None:  # termination
                self.loop.call_soon_threadsafe(self.done.set)
                return
            self.loop.call_soon_threadsafe(self.queue.put_nowait, arr.item())

        return callback

    def start_async_stream_infer(
        self,
        inputs: list[grpc.InferInput],
        outputs: list[grpc.InferRequestedOutput],
        start_time: float | None = None,
    ) -> AsyncGenerator[int, None]:
        self.client.start_stream(callback=self._get_callback_fn())
        self.client.async_stream_infer(
            model_name=MODEL_NAME,
            inputs=inputs,
            outputs=outputs,
        )
        async def async_gen():
            try:
                while True:
                    if self.done.is_set() and self.queue.empty():  # termination
                        break
                    try:
                        # if the context switcher detect's timeout, then except block runs
                        # -> thus checks q.empty() again.
                        content = await asyncio.wait_for(self.queue.get(), timeout=0.5)
                        if isinstance(content, int):
                            yield processor.decode(content)
                        else:
                            yield content
                    except asyncio.TimeoutError:
                        continue
            except asyncio.CancelledError:
                try:
                    # handling closed connections, etc.
                    self.close()
                except Exception:
                    pass
                raise
            finally:
                # closing routine
                try:
                    self.close()
                except Exception:
                    pass
                async with coroutine_lock:
                    jobs.pop(self.job_id, None)
            if start_time is not None:
                print(f"Job {self.job_id} elapsed {time() - start_time:.6f} seconds.")

        return async_gen()

    def close(self) -> None:
        self.done.set()
        self.client.stop_stream(cancel_requests=True)  # check cancel_requests=False
        self.client.close()


app.state.jobs = {}
app.state.coroutine_lock = asyncio.Lock()
jobs: dict[str, AsyncStreamingJob] = app.state.jobs
coroutine_lock: asyncio.Lock = app.state.coroutine_lock


async def lifespan(app: FastAPI):
    instrumentator.instrument(app)
    instrumentator.expose(app, endpoint="/metrics")
    yield


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse(
        name="index.html", context={"request": request}
    )


@app.post("/generate", response_class=StreamingResponse)
async def generate(
    form : GenerateForm = Depends(GenerateForm.from_form),
    image: UploadFile = File(...)
) -> StreamingResponse:
    """Immediately registered and runs in asyncio's event loop when called """

    st = time()
    job_id, prompt = form.job_id, form.prompt
    if not job_id:
        raise HTTPException(400, "job_id required")
    if image is None:
        raise HTTPException(status_code=400, detail="No file uploaded")

    print(f"[JOB_ID] {job_id} | Prompt: {prompt}")

    job = AsyncStreamingJob(job_id)
    async with coroutine_lock:
        jobs[job_id] = job

    img_bytes = io.BytesIO(await image.read())
    img = Image.open(img_bytes).convert("RGB")

    inputs, outputs = processor.process(img, prompt)
    output_stream = job.start_async_stream_infer(inputs, outputs, start_time=st)

    return StreamingResponse(output_stream, media_type="text/plain")


@app.post("/cancel")
async def cancel(request: CancelRequest) -> CancelResponse:
    async with coroutine_lock:
        job: AsyncStreamingJob = jobs.pop(request.job_id)
    if not job:
        return CancelResponse(status="gone")
    try:
        job.close()
    except Exception:
        pass
    return CancelResponse(status="cancelled")


if __name__ == "__main__":
    import uvicorn

    print("========== ROUTERS ==========")
    for r in app.router.routes:
        try:
            print("ROUTE:", r.path)
        except Exception:
            pass

    uvicorn.run("main:app", host="0.0.0.0", port=5000, workers=1, reload=False)
