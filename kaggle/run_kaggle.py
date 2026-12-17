# Kaggle script kernel for cy-villages. Pushed with `kaggle kernels push -p kaggle/`.
# It builds the Python 3.11 + TF 2.14 + CUDA 11 env (same recipe as notebooks/cy_v4_colab.ipynb),
# clones the repo at BRANCH, runs JOB on the GPU, and leaves logs in /kaggle/working (kernel output).
# Edit JOB/BRANCH, push, then `kaggle kernels output <user>/cy-villages-gpu -p out/` to fetch results.
import subprocess, os, sys, time
BRANCH = 'claude/project-thread-jsgni6'
JOB = 'cd work && python ../repo/scripts/repro_cpu.py --arms=warm,scratch'   # GPU check of the eps=0.2 headline
W = '/kaggle/working'

def sh(cmd):
    print(f'\n$ {cmd}', flush=True); t = time.time()
    r = subprocess.run(['bash', '-lc', cmd], cwd=W)
    print(f'[exit {r.returncode}, {time.time()-t:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)

sh('nvidia-smi -L || true')
# Kaggle's image sets UV_* variables that point uv at the system Python 3.13, so clear them and name the venv's python explicitly.
sh('unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; pip install -q uv && uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && '
   '/kaggle/cy311/bin/python -V && uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" pandas '
   '"nvidia-cudnn-cu11==8.7.0.84" "nvidia-cublas-cu11==11.11.3.6" "nvidia-cuda-runtime-cu11==11.8.89" '
   '"nvidia-cuda-nvrtc-cu11==11.8.89" "nvidia-cufft-cu11==10.9.0.58" "nvidia-curand-cu11==10.3.0.86" '
   '"nvidia-cusolver-cu11==11.4.1.48" "nvidia-cusparse-cu11==11.7.5.86" "nvidia-cuda-cupti-cu11==11.8.87" "nvidia-nccl-cu11==2.16.5"')
ENV = ('. /kaggle/cy311/bin/activate && export TF_CPP_MIN_LOG_LEVEL=2 && '
       'export LD_LIBRARY_PATH=$(ls -d /kaggle/cy311/lib/python3.11/site-packages/nvidia/*/lib | paste -sd:):$LD_LIBRARY_PATH && ')
sh(ENV + 'python -c "import tensorflow as tf; g=tf.config.list_physical_devices(\'GPU\'); print(\'GPUs:\', g); assert g, \'no GPU visible to TF\'"')
sh(f'rm -rf repo && git clone -q --depth 1 -b {BRANCH} https://github.com/Justusveijk/cy-villages.git repo && '
   'mkdir -p work && cp repo/weights/specialist_A.weights.h5 work/')
sh(ENV + JOB + ' 2>&1 | tee job.log')
