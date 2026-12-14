"""fcverif: deterministic, categorical and probabilistic forecast verification."""

from .categorical import ContingencyTable
from .continuous import bias, mae, mse, nmae, pearson_r, rmse, skill_score

__all__ = [
    "ContingencyTable",
    "bias",
    "mae",
    "mse",
    "nmae",
    "pearson_r",
    "rmse",
    "skill_score",
]
__version__ = "1.0.0"
