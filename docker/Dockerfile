FROM rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.13.0

ARG GSPLAT_REV
ENV PYTORCH_ROCM_ARCH=gfx1201 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1

COPY --from=uvbin uv /usr/local/bin/uv
RUN ln -s /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel /opt/rocm \
 && uv pip install --no-cache jaxtyping rich pytest scipy opencv-python-headless pillow

COPY . /src/gsplat
WORKDIR /src/gsplat
RUN mkdir -p /root/.local/include \
 && cp -r gsplat/cuda/csrc/third_party/glm/glm /root/.local/include/glm \
 && sed -i 's/gpu_arch = get_rocm_arch()/gpu_arch = os.environ["PYTORCH_ROCM_ARCH"]/' setup.py \
 && sed -i "s/git_rev = get_git_rev(os.getcwd())/git_rev = \"${GSPLAT_REV}\"/" setup.py \
 && grep -q 'gpu_arch = os.environ' setup.py \
 && MAX_JOBS=16 uv pip install --no-cache --no-build-isolation --no-deps -v . \
 && python3 -c "import torch; assert torch.__version__ == '2.13.0+rocm10.2.0', torch.__version__"

RUN uv pip install --no-cache "pytest<9" && uv pip install --no-cache --no-deps nerfacc

WORKDIR /work
