import yaml
from pathlib import Path
import lightning.pytorch as pl

import random
import numpy as np
import torch


def parse_yaml(path_to_yaml: Path) -> dict:
    with open(path_to_yaml, "r") as file:
        return yaml.safe_load(file)


def seed_everything(seed: int) -> None:
    pl.seed_everything(seed) 
    

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



