"""One trial: its settings, its run and its measures.

Public path:
    - `trial.Settings`, `trial.baseline`, `trial.OPTIONS` and `trial.run_trial`, re-exported here (the `as` form is how mypy sees a re-export).
"""

from .run import run_trial as run_trial
from .settings import OPTIONS as OPTIONS
from .settings import Settings as Settings
from .settings import baseline as baseline
