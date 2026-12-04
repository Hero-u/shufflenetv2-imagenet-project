"""Run a command, mirroring its output to both the console and a log file.

Why: the E4a run died at epoch 19 without leaving any trace in Windows Event Log,
and the console output was lost. This wrapper makes sure the next failure is captured.

Usage:
    python run_with_log.py <log_path> <command> [args...]

Design notes:
- stderr is merged into stdout, so Python tracebacks are captured.
- Reading byte-by-byte keeps tqdm's carriage-return progress bar alive on screen
  while still writing every character to the log.
- Exit code of the child is propagated.
"""
import codecs
import datetime
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_with_log.py <log_path> <command> [args...]", file=sys.stderr)
        return 2

    log_path = Path(sys.argv[1])
    cmd = sys.argv[2:]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 子进程强制 UTF-8 输出，否则 Windows 管道下会用 GBK
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8", errors="replace") as f:
        f.write("\n" + "=" * 72 + "\n")
        f.write(f"[{stamp}] START\n")
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.write("=" * 72 + "\n")
        f.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
        )
        assert proc.stdout is not None

        # 增量解码器：正确处理被切断的多字节 UTF-8 字符
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def emit(text: str) -> None:
            if not text:
                return
            f.write(text)
            f.flush()
            enc = sys.stdout.encoding or "utf-8"
            try:
                sys.stdout.write(text)
            except UnicodeEncodeError:
                sys.stdout.write(text.encode(enc, errors="replace").decode(enc, errors="replace"))
            sys.stdout.flush()

        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            emit(decoder.decode(chunk))
        emit(decoder.decode(b"", final=True))
        proc.wait()

        end = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n[{end}] EXIT CODE: {proc.returncode}\n")
        f.flush()

    print(f"\n[run_with_log] exit code {proc.returncode}, log: {log_path}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
