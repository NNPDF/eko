"""Combine parts into operators."""

from functools import reduce
from typing import List

import numpy as np
import numpy.typing as npt

from ..io.inventory import Inventory
from ..io.items import Evolution, Operator, Recipe
from ..io.struct import EKO
from ..io.types import EvolutionPoint
from . import commons, recipes


def _retrieve(
    headers: List[Recipe], parts: Inventory, parts_matching: Inventory
) -> List[Operator]:
    """Retrieve parts to be joined."""
    elements = []
    for head in headers:
        inv = parts if isinstance(head, Evolution) else parts_matching
        op = inv[head]
        assert op is not None
        elements.append(op)

    return elements


def _parts(ep: EvolutionPoint, eko: EKO) -> List[Recipe]:
    """Determine parts required for the given evolution point operator."""
    atlas = commons.atlas(eko.theory_card, eko.operator_card)
    return recipes._elements(ep, atlas)


def retrieve(ep: EvolutionPoint, eko: EKO) -> List[Operator]:
    """Retrieve parts required for the given evolution point operator."""
    return _retrieve(_parts(ep, eko), eko.parts, eko.parts_matching)


def _dot4(op1: npt.NDArray, op2: npt.NDArray) -> npt.NDArray:
    """Dot product between rank 4 objects.

    The product is performed considering them as matrices indexed by
    pairs, so linearizing the indices in pairs.

    Doing this explicitly allows for BLAS to be used, which is an order of
    magnitude faster than the equivalent ``einsum("aibj,bjck->aick")``.
    """
    if op1.shape[2:] != op2.shape[:2]:
        raise ValueError(f"incompatible operators: {op1.shape} and {op2.shape}")
    a, i, b, j = op1.shape
    _, _, c, k = op2.shape
    return (op1.reshape(a * i, b * j) @ op2.reshape(b * j, c * k)).reshape(a, i, c, k)


def _dotop(op1: Operator, op2: Operator) -> Operator:
    r"""Dot product between two operators.

    Essentially a wrapper of :func:`_dot4`, applying linear error propagation,
    if applicable.

    Note
    ----
    Linear error propagation requires matrices to be positive before taking the product.

    Indeed, for a simple product of two variables :math:`a \cdot b`, the error is
    propagated in the following way:

    .. math::

        \max_{\sgn_{da}, \sgn{db}} (a + da)(b + db) - ab =
        \max_{\sgn_{da}, \sgn{db}} da \cdot b + a \cdot db + \mathcal{O}(d^2) =
        |da \cdot b| + |a \cdot db| + \mathcal{O}(d^2) =
        |da | \cdot |b| + |a| \cdot |db| + \mathcal{O}(d^2)

    Where the second step is a consequence of being able to vary the two
    variations independently, and last just a trivial property of the product.

    But in a matrix multiplication, each element of the two matrices has an
    independent variation associated. Thus:

    .. math::

        \max_{\sgn_{da_i}, \sgn{db_i}} (a_i + da_i)(b_i + db_i) - a_i b_i =
        \max_{\sgn_{da_i}, \sgn{db_i}} da_i \cdot b_i + a_i \cdot db_i + \mathcal{O}(d^2) =
        |da_i| \cdot |b_i| + |a_i| \cdot |db_i| + \mathcal{O}(d^2)
    """
    val = _dot4(op1.operator, op2.operator)

    if op1.error is not None and op2.error is not None:
        err = _dot4(np.abs(op1.operator), np.abs(op2.error)) + _dot4(
            np.abs(op1.error), np.abs(op2.operator)
        )
    else:
        err = None

    return Operator(val, err)


def join(elements: List[Operator]) -> Operator:
    """Join the elements into the final operator.

    Note
    ----
    Since the matrices composing the path have to be multiplied from the
    destination to the origin, the input order, coming from path (which is
    instead ``origin -> target``), is being reversed.

    .. todo::

        consider if reversing the path...
    """
    return reduce(_dotop, reversed(elements))
