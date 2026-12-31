from body_inputs import selected as req
from pathlib import Path


def get(w):
    return Path(req(w)["body"])
