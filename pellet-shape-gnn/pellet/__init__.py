"""pellet-shape-gnn: reaction-diffusion in shaped catalyst extrudates, and a
PhysicsNeMo MeshGraphNet surrogate for it."""
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def load_config(argv=None):
    """Read conf/config.yaml and apply `key=value` overrides from the command line."""
    cfg = OmegaConf.load(ROOT / "conf" / "config.yaml")
    if argv:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(argv)))
    return cfg
