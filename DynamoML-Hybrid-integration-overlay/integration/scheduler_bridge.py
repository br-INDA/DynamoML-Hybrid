import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEDULER_DIR = PROJECT_ROOT / "scheduler"
if str(SCHEDULER_DIR) not in sys.path:
    sys.path.insert(0, str(SCHEDULER_DIR))

# Import the supplied Member 2 module directly. Its algorithms are not copied or rewritten.
from live_scheduler import schedule_live_jobs

def plan(jobs):
    return schedule_live_jobs(jobs)
