"""drsframe — Defensive Response frame-by-frame.

Pipeline: tracking SkillCorner -> geometria difensiva (time-to-intercept, marcatura) ->
esposizione X(t) -> esposizione attesa Xhat(t) dal solo attacco (GroupKFold) ->
risposta R(t) = Xhat - X -> attacchi subiti con pericolosita' in z-score ->
ranking interno alle partite (episodi, squadre) -> video 2D.
"""
from .config import Config
from .pipeline import Result, run_pipeline

__all__ = ["Config", "Result", "run_pipeline"]
__version__ = "0.3.0"
