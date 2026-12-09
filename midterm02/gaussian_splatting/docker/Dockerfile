# Gaussian splatting environment for scene reconstruction from our final poses (separate from the SLAM containers).
# Build (in midterm02/gaussian_splatting/): docker build -t midterm02_gsplat:cu128 docker
# gsplat: https://github.com/nerfstudio-project/gsplat (Apache-2.0), pinned tag v1.5.3, CUDA kernels built for Blackwell sm_120.
# The first three layers match midterm02/docker/droid so the torch layer is reused from the build cache.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git ninja-build libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
ENV TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16
RUN pip3 install --no-cache-dir wheel numpy==1.26.4 opencv-python-headless==4.10.0.84 scipy tqdm plyfile==1.1 \
        imageio==2.36.1 imageio-ffmpeg==0.5.1 matplotlib==3.9.2 lpips==0.1.4
ARG GSPLAT_VERSION=v1.5.3
RUN pip3 install --no-cache-dir --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@${GSPLAT_VERSION}" \
    && python3 -c "import gsplat, sys; print('gsplat', gsplat.__version__)" \
    && pip3 freeze > /opt/pip_freeze.txt
# interactive web viewer (viser, Apache-2.0) for scripts/gsplat_viewer.py
RUN pip3 install --no-cache-dir viser==1.1.1 && pip3 freeze > /opt/pip_freeze.txt
# sky segmentation (SegFormer, Cityscapes) for the sky mask; weights from the Hugging Face hub into outputs/cache/hf
RUN pip3 install --no-cache-dir transformers==4.46.3 && pip3 freeze > /opt/pip_freeze.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp/gsplat-home
WORKDIR /workspace/midterm02
CMD ["sleep", "infinity"]
