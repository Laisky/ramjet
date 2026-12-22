import os as _os
import sys as _sys

from .base import *

_mode = _os.environ.get("RAMJET_CONFIG_MODE", "file")
if _mode == "env":
    from .environment import load_environment as _load_environment

    prd = _load_environment(_os.environ)
    _sys.modules[prd.__name__] = prd
    globals().update(
        {name: value for name, value in vars(prd).items() if not name.startswith("_")}
    )
elif _mode == "file":
    try:
        from .prd import *
    except Exception:
        pass
else:
    raise ValueError("RAMJET_CONFIG_MODE must be file or env")
