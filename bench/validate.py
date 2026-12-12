"""Compare known counts with strace and measure repeated paired shim overhead."""
import argparse
import csv
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from analysis.trace import records


def validate(output, strace):
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        program = root/"probe"
        path = root/"input"
        path.write_bytes(bytes(128))
        subprocess.run(["cc","-O2","-pthread","tracer/probe.c","-o",program],check=True)
        calls = [program,str(path),"1000"]
        library = "./tracer/libdatastall.so"
        scope = {"DATASTALL_PREFIX":str(path),"LD_PRELOAD":library}
        rows = []
        for rep in range(3):
            pair = {}
            for traced in ([False,True] if rep%2==0 else [True,False]):
                directory = root/str(rep)
                env = os.environ.copy()
                if traced:
                    directory.mkdir()
                    env.update(scope,DATASTALL_TRACE=str(directory))
                t = time.perf_counter()
                subprocess.run(calls,check=True,env=env)
                pair[traced] = time.perf_counter()-t
            events = list(records(directory))
            counts = Counter(row[7] for row in events)
            assert counts == {"open":1500,"openat":1500,"read":3000,"pread64":3000,"lseek":3000,"close":3000}, counts
            assert len({r[5] for r in events})==2 and len({r[6] for r in events})==3
            assert all(row[2]==0 and row[3]==64 for row in events if row[7]=="read")
            assert all(row[-1] == str(path) for row in events)
            print("Trace bytes:", sum(p.stat().st_size for p in directory.glob("*.bin")))
            rows.append((rep,pair[False],pair[True],100*(pair[True]/pair[False]-1)))
        with (output/"probe-overhead.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["rep","baseline_s","traced_s","overhead_pct"])
            w.writerows(rows)
        if strace:
            report = root/"strace.txt"
            subprocess.run([strace,"-f","-c","-P",str(path),"-e","trace=openat,read,pread64,lseek,close",
                            "-o",report,*calls],check=True)
            actual = {}
            for line in report.read_text().splitlines():
                match = re.match(r"\s*[\d.]+\s+[\d.]+\s+\d+\s+(\d+)\s+(openat|read|pread64|lseek|close)$",line)
                if match:
                    actual[match[2]]=int(match[1])
            assert actual == dict.fromkeys(["openat","read","pread64","lseek","close"],3000), actual
            (output/"strace.txt").write_text(report.read_text())
        print("Probe overhead mean ± sample SD (%)",statistics.mean(r[-1] for r in rows),
              statistics.stdev(r[-1] for r in rows))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--strace",default=shutil.which("strace"))
    a=p.parse_args()
    validate(a.output,a.strace)
