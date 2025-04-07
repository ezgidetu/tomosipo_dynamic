""" This module provides functions to interoperate with torch

"""
import tomosipo as ts
import warnings
from tomosipo_dynamic.DynamicOperator import DynamicBackprojectionOperator

try:
    import torch
except ModuleNotFoundError:
    warnings.warn(
        "\n------------------------------------------------------------\n\n"
        "Cannot import torch package. \n"
        "Please make sure to install torch. \n"
        "You can install torch using: \n\n"
        " > conda install pytorch -c pytorch \n"
        "\n------------------------------------------------------------\n\n"
    )
    raise
from torch.autograd import Function
import itertools

# TODO!