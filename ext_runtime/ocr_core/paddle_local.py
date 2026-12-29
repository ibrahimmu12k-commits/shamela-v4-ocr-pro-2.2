"""Local CTC recognition, isolated from the library's semantic ONNX runtime."""
from pathlib import Path
import os,sys,json,threading,subprocess,atexit
ROOT=Path(__file__).resolve().parent
MODELS=ROOT/'models'
_lock=threading.Lock()
_proc=None
_proc_gpu=None

def model(gpu):
    import onnxruntime as ort,yaml
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.log_severity_level=3
    opt.enable_mem_pattern=False
    providers=['CPUExecutionProvider']
    if gpu:
        providers.insert(0,'DmlExecutionProvider')
    session=ort.InferenceSession(str(MODELS/'inference.onnx'),opt,providers=providers)
    chars=['']+yaml.safe_load((MODELS/'inference.yml').read_text('utf8'))['PostProcess']['character_dict']+[' ']
    assert len(chars)==session.get_outputs()[0].shape[-1]
    return session,chars

def predict(network,line):
    import cv2,numpy as np
    s,chars=network
    width=min(3200,max(16,round(48*line.shape[1]/line.shape[0])))
    x=np.zeros((1,3,48,max(320,width)),np.float32)
    x[:,:,:,:width]=cv2.resize(line,(width,48)).astype(np.float32)/127.5-1
    y=s.run(None,{s.get_inputs()[0].name:x})[0][0]
    ids=y.argmax(1)
    keep=(ids!=0)&np.r_[True,ids[1:]!=ids[:-1]]
    return ''.join(chars[i] for i in ids[keep]),float(y.max(1)[keep].mean()) if keep.any() else 0

def close():
    global _proc
    proc, _proc = _proc, None
    if proc is not None:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()


atexit.register(close)


def read(lines):
    global _proc, _proc_gpu
    import ocr_tuning
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("PYTHON") and k.upper() not in ("TCL_LIBRARY", "TK_LIBRARY")}
    env["PYTHONUTF8"] = "1"
    cpu = ocr_tuning.cpu_only() or env.get("SHAMELA_DISABLE_DML") == "1" or not (MODELS / "dml").is_dir()
    with _lock:
        for gpu in ([False] if cpu else [True, False]):
            timer = None
            try:
                if _proc is not None and (_proc_gpu != gpu or _proc.poll() is not None):
                    close()
                if _proc is None:
                    _proc = subprocess.Popen(
                        [sys.executable, "-B", "-X", "utf8", "-u", __file__, str(int(gpu))],
                        env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    _proc_gpu = gpu
                timer = threading.Timer(60, _proc.kill)
                timer.start()
                fp = _proc.stdin
                fp.write((str(len(lines)) + "\n").encode())
                for line in lines:
                    fp.write(("%d %d\n" % line.shape).encode())
                    fp.write(line.tobytes())
                fp.flush()
                return json.loads(_proc.stdout.readline())
            except (OSError, ValueError) as exc:
                close()
                if not gpu:
                    raise RuntimeError("Paddle CPU unavailable: " + str(exc)) from exc
            finally:
                if timer:
                    timer.cancel()


if __name__=='__main__':
    gpu=sys.argv[1]=='1' and (MODELS/'dml').exists() and os.getenv('OCR_CPU')!='1'
    if gpu:
        # Check only at worker startup. Avoid loading the GPU runtime
        # when the local NVIDIA adapter is already near capacity.
        try:
            exe=Path(os.environ['SystemRoot'])/'System32'/'nvidia-smi.exe'
            free=subprocess.check_output([str(exe),'--query-gpu=memory.free','--format=csv,noheader,nounits'],
                timeout=2,creationflags=subprocess.CREATE_NO_WINDOW)
            gpu=int(free.splitlines()[0])>=768
        except (OSError,ValueError,IndexError,subprocess.SubprocessError):pass
    if gpu:sys.path.insert(0,str(MODELS/'dml'))
    import numpy as np
    net=model(gpu)
    while header:=sys.stdin.buffer.readline():
        rows=[]
        for _ in range(int(header)):
            h,w=map(int,sys.stdin.buffer.readline().split())
            rows.append(predict(net,np.frombuffer(sys.stdin.buffer.read(w*h),np.uint8).reshape(h,w)))
        print(json.dumps([net[0].get_providers()[0],rows]),flush=True)
