import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
commands = [
    ([sys.executable, "-m", "uvicorn", "app.main:app", "--reload", "--port", "8000"], ROOT / "task1-knowledge-brain"),
    ([sys.executable, "-m", "uvicorn", "app.main:app", "--reload", "--port", "8002"], ROOT / "task3-meeting-to-scope"),
    (["npm", "run", "dev"], ROOT / "task2-inbox-agent"),
]
processes = []
try:
    for command, cwd in commands:
        processes.append(subprocess.Popen(command, cwd=str(cwd)))
    print("Services starting: Knowledge Brain :8000, Inbox Agent :8001, Meeting Scope :8002")
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    for process in processes:
        process.terminate()