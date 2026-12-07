"""Cross-node episode exclusion using an atomic, nonempty directory on the shared volume."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time
from uuid import uuid4


def process_start(pid):
    try:
        # /proc/PID/stat field 22, process start time since boot; comm may contain spaces.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def local_namespace():
    return [socket.gethostname(), Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            os.readlink("/proc/self/ns/pid")]


def release(directory, marker):
    # Only the named generation can be removed. A replacement claimant creates
    # another UUID, so a stale cleaner cannot unlink a newer worker's marker.
    try:
        (directory / marker).unlink()
    except FileNotFoundError:
        return
    try:
        directory.rmdir()
    except FileNotFoundError:
        pass


@contextmanager
def claim(directory, final, *, fail_after=120):
    directory.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex + ".owner.json"
    owner = {"namespace":local_namespace(), "pid":os.getpid(), "start":process_start(os.getpid())}
    acquired = False
    deadline = time.monotonic() + fail_after
    try:
        while not final.is_dir():
            try:
                directory.mkdir()
            except FileExistsError:
                pass
            else:
                acquired = True
                # Publish the complete owner record in one rename. Another host
                # can never take an empty or unreadable claim based on elapsed time.
                tmp = directory / (token + ".partial")
                with tmp.open("x", encoding="utf-8") as stream:
                    json.dump(owner, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                tmp.rename(directory / token)
                break
            try:
                existing = list(directory.glob("*.owner.json"))
                if len(existing) == 1:
                    holder = json.loads(existing[0].read_bytes())
                    if holder["namespace"] == owner["namespace"] and process_start(holder["pid"]) != holder["start"]:
                        release(directory, existing[0].name)
                        continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise BlockingIOError(f"Another owner holds {directory.name}; verify that node before reclaiming")
            time.sleep(0.2)
        yield acquired
    finally:
        if acquired:
            release(directory, token)
