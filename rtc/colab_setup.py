# 安装在独立临时环境，下载固定权重。不需要云盘挂载或用户密钥。
import os, shutil, subprocess, sys, concurrent.futures
os.chdir('/content')
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HUB_DOWNLOAD_TIMEOUT='120', HF_HUB_ETAG_TIMEOUT='30', TOKENIZERS_PARALLELISM='false')
def cmd(*args):
    r=subprocess.run(list(args),capture_output=True,text=True)
    if r.returncode: print((r.stdout+r.stderr)[-1200:]);r.check_returncode()
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'],text=True))
py='/content/dive-env/bin/python'
def dependencies():
    if not shutil.which('uv'): cmd(sys.executable,'-m','pip','install','-q','uv')
    if not os.path.exists(py): cmd('uv','venv','--python','3.11','/content/dive-env')
    cmd('uv','pip','install','--python',py,'--index-url','https://download.pytorch.org/whl/cu128','torch==2.8.0','torchvision==0.23.0','torchaudio==2.8.0')
    cmd('uv','pip','install','--python',py,'transformers==4.51.0','huggingface_hub>=0.31,<1','minicpmo-utils[all]==1.0.6','accelerate','soundfile','librosa','einops','pillow>=10.1','scipy','numpy<2.3','torch==2.8.0')
    print('Python 3.11 与 PyTorch 2.8 已就绪',flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    pending=pool.submit(dependencies)
    cmd(sys.executable,'-c',"from huggingface_hub import snapshot_download; snapshot_download('openbmb/MiniCPM-o-4_5',revision='fb09628e98b1f55d8d5b863e0eccfcdd11bff499',token=False,ignore_patterns=['assets/*','examples/*','*.mp4','*.gguf'],local_dir='/content/minicpm45',max_workers=4)")
    print('模型权重就绪',flush=True)
    pending.result()
