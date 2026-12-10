"""Keep an exclusive job lock for the lifetime of a worker's file handle."""

from contextlib import contextmanager
import fcntl
from os import fchmod, link
from tempfile import NamedTemporaryFile


def open_lock(path):
    try:
        return path.open("r+")
    except FileNotFoundError:
        # A shared filesystem can require a writable descriptor for LOCK_EX.
        # Set permissions before publishing the empty lock for other workers.
        with NamedTemporaryFile(dir=path.parent) as temporary:
            fchmod(temporary.fileno(), 0o666)
            try:
                link(temporary.name, path)
            except FileExistsError:
                pass
        return path.open("r+")


@contextmanager
def job_lock(path):
    # Workers must always open the same inode, even after a process is killed.
    with open_lock(path) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
