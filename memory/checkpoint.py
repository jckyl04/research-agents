import os
import sqlite3

from config import RUNS_DIR


def get_checkpointer(session_id: str):
    """Return a SqliteSaver for the given session, creating the DB if needed."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    os.makedirs(RUNS_DIR, exist_ok=True)
    path = os.path.join(RUNS_DIR, f"{session_id}.db")
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn)


def checkpoint_exists(session_id: str) -> bool:
    path = os.path.join(RUNS_DIR, f"{session_id}.db")
    return os.path.exists(path)
