"""End-to-end CPU check using a generated two-class JPEG corpus."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
from bench.data import prepare, Source
from analysis.trace import records


def smoke(output):
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for i in range(12):
            path = root/"images"/str(i%2)/f"{i}.jpg"
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new("RGB",(70,66),(17*i,32,255-15*i)).save(path)
        for fmt in ("folder","tar","hdf5"):
            directory = root/fmt
            prepare(root/"images",directory,fmt,4)
            manifest = directory/"manifest.json"
            source = Source(manifest)
            payloads = [source.read(k) for k in range(12)]
            if fmt == "folder":
                original = payloads
            else:
                assert payloads == original
            run = output/fmt
            trace = output/(fmt+"-trace")
            trace.mkdir()
            env = dict(os.environ,OMP_NUM_THREADS="2",LD_PRELOAD="./tracer/libdatastall.so",
                       DATASTALL_TRACE=str(trace.resolve()),DATASTALL_PREFIX=str(root)+"/")
            options = ["--workers","2"] if fmt=="folder" else ["--policy","belady","--prefetch","2"]
            subprocess.run([sys.executable,"-m","bench.train",str(manifest),str(run),"--device","cpu",
                            "--epochs","2","--image-size","64","--batch-size","4",*options],env=env,check=True)
            if fmt == "folder":
                assert len({e[5] for e in records(trace) if e[7]=="read"})>=2
            subprocess.run([sys.executable,"-m","analysis.report","trace",str(run),str(trace)],check=True)
        subprocess.run([sys.executable,"-m","analysis.report","summary",str(output)],check=True)


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
