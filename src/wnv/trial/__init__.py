"""One trial: its settings, its run and its measures.

Public path:
    - `trial.Settings`, `trial.baseline`, `trial.OPTIONS`, `trial.run_trial` and `trial.run_trial_with_course`, re-exported here.
"""

from .run import run_trial as run_trial
from .run import run_trial_with_course as run_trial_with_course
from .settings import OPTIONS as OPTIONS
from .settings import Settings as Settings
from .settings import baseline as baseline
