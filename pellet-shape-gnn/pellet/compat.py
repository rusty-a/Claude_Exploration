"""Import this module before torch_geometric or physicsnemo GNN models.

torch_geometric 2.8.1 calls torch.jit.script at import time. torch 2.16
removed torch.jit.script, so the import fails. Eager mode does not need
scripting, so a no-op is enough. With torch < 2.16 this module changes nothing.
"""
import os

import torch

os.environ.setdefault("PHYSICSNEMO_FORCE_TE", "False")   # no Transformer Engine on CPU

if not hasattr(torch.jit, "script"):
    def _no_script(obj=None, *args, **kwargs):
        return obj
    torch.jit.script = _no_script
