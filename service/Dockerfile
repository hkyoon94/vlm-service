FROM nvcr.io/nvidia/tritonserver:25.03-pyt-python-py3

ARG TORCH_VER=2.8.0
ARG TRANSFORMERS_VER=4.55.4
ARG FLASH_ATTN_VER=2.8.3

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir torch==${TORCH_VER}
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir transformers==${TRANSFORMERS_VER}
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir flash-attn==${FLASH_ATTN_VER} --no-build-isolation

COPY ./config.json /config.json
COPY ./service/ckpt_pull.py /ckpt_pull.py

WORKDIR /
RUN python3 /ckpt_pull.py
