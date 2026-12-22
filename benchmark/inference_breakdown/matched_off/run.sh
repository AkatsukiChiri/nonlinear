#!/bin/bash
set -eu
export CUDA_HOME="$HOME/local_envs/cuda-12.4" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export CC="$HOME/local_envs/gcc-11/bin/gcc" CXX="$HOME/local_envs/gcc-11/bin/g++"
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
export NONL_MATCHED_LIBRARY="$(mktemp -d)/nonl_matched.so"
"$CUDA_HOME/bin/nvcc" -ccbin "$CXX" -arch=sm_86 -O3 --shared -Xcompiler -fPIC kernels/matched_lowbit/kernel.cu -o "$NONL_MATCHED_LIBRARY"
conda run -n nonl --no-capture-output pytest -q test/test_matched_projection.py
dir=benchmark/inference_breakdown/matched_off
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -u "$dir/run.py" llama 4 8 16 &
a=$!
CUDA_VISIBLE_DEVICES=1 conda run -n nonl --no-capture-output python -u "$dir/run.py" opt 16 8 4 &
b=$!
CUDA_VISIBLE_DEVICES=2 conda run -n nonl --no-capture-output python -u "$dir/serial.py" llama &
c=$!
CUDA_VISIBLE_DEVICES=3 conda run -n nonl --no-capture-output python -u "$dir/serial.py" opt &
d=$!
for pid in "$a" "$b" "$c" "$d"; do wait "$pid"; done
conda run -n nonl --no-capture-output python "$dir/report.py"
