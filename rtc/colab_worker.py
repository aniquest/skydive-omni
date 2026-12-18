# Colab 浏览器输出仅在此交互页面存活。配对码不写入 notebook。
from google.colab import output
from IPython.display import Javascript, display, JSON
import json, threading, os, time
lock=threading.Lock()
write_lock=threading.Lock()
def read_reply():
    while True:
        line=worker.stdout.readline()
        if not line:
            raise RuntimeError('Worker stopped. Check installation cell and /content/dive-engine.log.')
        if line.startswith('DIVE_REPLY '): return json.loads(line.split(' ',1)[1])
def write_packet(packet):
    # An ask owns stdout through the final reply. Frame staging only needs stdin.
    line=json.dumps(packet)+'\n'
    with write_lock:
        worker.stdin.write(line)
        worker.stdin.flush()

def stage_frame(sid,jpeg):
    if 'worker' not in globals() or worker.poll() is not None:
        raise RuntimeError('GPU 工作进程未运行')
    write_packet(dict(kind='stage',sid=sid,jpeg=jpeg))

def turn(packet,on_event=None):
    with lock:
        if 'worker' not in globals() or worker.poll()!=None:
            return JSON(dict(sid=packet['sid'],seq=packet['seq'],ready=False))
        write_packet(packet)
        while True:
            row=read_reply()
            if (not isinstance(row,dict) or row.get('sid')!=packet['sid']
                    or type(row.get('seq')) is not int or row['seq']!=packet['seq']):
                raise ValueError('Mismatched worker reply')
            if 'event' not in row:
                return JSON(row)
            if row['event']!='action':
                raise ValueError('Unknown worker event')
            if on_event is not None:
                on_event(row)

# 单一常驻模型，按连接隔离 KV。只听和输出动作，不合成语音。
from pathlib import Path
if 'worker' in globals() and worker.poll() is None: worker.terminate();worker.wait()
Path('/content/dive_engine.py').write_text(r'''__WORKER__''')
worker=subprocess.Popen([py,'-u','/content/dive_engine.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open('/content/dive-engine.log','w'),text=True,bufsize=1)
try: print('模型已就绪',read_reply())
except Exception: print(Path('/content/dive-engine.log').read_text()[-1600:]);raise
