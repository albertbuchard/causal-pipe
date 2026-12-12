import json
import random
from enum import Enum
from pathlib import Path

from causallearn.graph.GeneralGraph import GeneralGraph
import warnings
from typing import Optional, List

import numpy as np
import pandas as pd


def _json_value(value):
    if isinstance(value, GeneralGraph):
        return {"nodes": value.get_node_names(), "edges": [
            {"nodes": [e.node1.get_name(), e.node2.get_name()],
             "endpoints": [e.endpoint1.name, e.endpoint2.name]}
            for e in value.get_graph_edges()
        ]}
    if isinstance(value, dict):
        return {k.value if isinstance(k, Enum) else str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.DataFrame):
        return _json_value(value.to_dict("records"))
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Symbolic equations and other backend-specific display objects.
    return str(value)


def dump_json_to(data, path: str):
    """
    Dump data to a JSON file.

    Parameters:
    - data: Data to be dumped.
    - path (str): File path where the JSON will be saved.
    """
    with open(path, "w") as f:
        json.dump(_json_value(data), f, indent=4, ensure_ascii=False, allow_nan=False)


def set_seed_python_and_r(seed: Optional[int] = None):
    """
    Set the random seed for reproducibility.

    Parameters:
    - seed (Optional[int]): Random seed value.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
        try:
            import rpy2.robjects as robjects

            # Set the seed in R
            robjects.r(f"set.seed({seed})")
        except ImportError:
            warnings.warn("rpy2 not installed. R seed not set.")
        except Exception as e:
            warnings.warn(f"Error setting R seed: {str(e)}")

        print(f"Random seed set to {seed}.")
    else:
        print("Random seed is None - using default random initialization.")


def nodes_names_from_data(data: pd.DataFrame) -> List[str]:
    """
    Extracts node names from the dataset.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        The dataset from which to extract node names.

    Returns
    -------
    List[str]
        A list of variable names.

    Raises
    ------
    ValueError
        If the data type is unsupported.
    """
    if isinstance(data, pd.DataFrame):
        return list(data.columns)
    elif isinstance(data, np.ndarray):
        return [f"Var{i}" for i in range(data.shape[1])]
    else:
        raise ValueError(
            "Unsupported data type. Please provide a pandas DataFrame or numpy array."
        )
