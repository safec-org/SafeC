#!/usr/bin/env python3
"""Mutation fuzzer for safec: damages the programs in compiler/tests and
checks that safec either compiles the result or rejects it with an error.

A failure is a crash (a signal, or an abort), a sanitizer report, LLVM's
verifier rejecting the IR, or a compile over the time limit. One input per
distinct failure is kept.

  usage: fuzz.py <safec> [--seconds 60] [--seed N] [--jobs N] [--keep DIR]
Exits 1 if anything failed; the same seed and --jobs try the same inputs.
"""
import argparse
import glob
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("safec")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--timeout", type=float, default=60, help="seconds one compile may take")
ap.add_argument("--keep", default="fuzz-failures", help="where failing inputs are written")
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAFEC = os.path.abspath(args.safec)
SOURCES = sorted(f for f in glob.glob(HERE + "/**/*.sc", recursive=True) if os.path.getsize(f) < 6000)
TOKENS = """( ) { } [ ] < > & * :: . -> ; , = ? int struct fn null return 0 -1
99999999999999999999 " ' ... const T generic<T> match defer [] sizeof # ## % /""".split()

failures = {}   # signature -> [count, path]
runs = 0
lock = threading.Lock()


def mutate(rng, text):
    toks = re.findall(r"\w+|\s+|[^\w\s]", text)
    for _ in range(rng.randint(1, 4)):
        if len(toks) < 5:
            break
        i = rng.randrange(len(toks))
        k = rng.random()
        if k < .35:
            del toks[i:i + rng.randint(1, 6)]
        elif k < .7:
            toks[i] = rng.choice(TOKENS)
        elif k < .85:
            toks.insert(i, toks[rng.randrange(len(toks))])
        elif k < .9:
            toks = toks[:i]
        else:
            toks = toks[:i] + toks[i:i + 20] + toks[i:]
    return "".join(toks)


def failure(path):
    """A short signature of what went wrong compiling 'path', or None."""
    try:
        r = subprocess.run([SAFEC, "-I", ROOT, path, "--emit-llvm", "--no-incremental", "-o", os.devnull],
                           capture_output=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    err = r.stderr.decode(errors="replace")
    sanitizer = re.search(r"(AddressSanitizer: [\w-]+|runtime error: [^\n]*)", err)
    if r.returncode in (0, 1) and not sanitizer and "error: LLVM module verification failed" not in err:
        return None
    frames = re.findall(r"(safec::\w+::\w+)", err)[:2]
    what = sanitizer.group(1) if sanitizer else f"exit {r.returncode}"
    return f"{what} {' '.join(frames) or err.strip()[-150:]}"


def worker(n, deadline, tmp):
    global runs
    rng = random.Random(args.seed * 1000 + n)
    path = os.path.join(tmp, f"{n}.sc")
    while time.time() < deadline:
        src = rng.choice(SOURCES)
        with open(src, encoding="utf-8") as f:
            text = mutate(rng, f.read())
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        sig = failure(path)
        with lock:
            runs += 1
            if sig is None:
                continue
            if sig not in failures:
                os.makedirs(args.keep, exist_ok=True)
                kept = os.path.join(args.keep, f"{args.seed}_{len(failures)}.sc")
                with open(kept, "w", encoding="utf-8") as f:
                    f.write(text)
                failures[sig] = [0, kept, os.path.relpath(src, HERE)]
            failures[sig][0] += 1


with tempfile.TemporaryDirectory() as tmp:
    end = time.time() + args.seconds
    threads = [threading.Thread(target=worker, args=(n, end, tmp)) for n in range(args.jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

print(f"fuzz: seed {args.seed}, {runs} programs, {len(failures)} distinct failure(s)")
for sig, (count, kept, src) in failures.items():
    print(f"  {count}x {sig}\n     {kept} (from {src})")
sys.exit(1 if failures else 0)
