"""Process-local filesystem adaptation for a shared, non-sudo server."""
import logging
import os
from pathlib import Path


def local_simulator_log(output):
    """Robosuite 1.4 hard-codes /tmp/robosuite.log, which another user can own."""
    target=Path(output)/'robosuite.log'
    target.parent.mkdir(parents=True,exist_ok=True)
    original=logging.FileHandler
    class LocalFileHandler(original):
        def __init__(self,filename,*args,**kwargs):
            if os.fspath(filename)=='/tmp/robosuite.log':filename=target
            super().__init__(filename,*args,**kwargs)
    logging.FileHandler=LocalFileHandler
