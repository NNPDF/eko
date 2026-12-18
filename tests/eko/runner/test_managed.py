import copy

import numpy as np
import pytest

from eko import EKO
from eko.io.runcards import TheoryCard
from eko.runner.managed import solve

from . import check_shapes


def test_raw(theory_card, operator_card, tmp_path):
    """We don't check the content here, but only the shape."""
    path = tmp_path / "eko.tar"
    tc = theory_card
    oc = operator_card
    solve(tc, oc, path=path)
    with EKO.read(path) as eko_:
        check_shapes(eko_, eko_.xgrid, eko_.xgrid, tc, oc)
    # EKO.read(path) should also accept a string path
    with EKO.read(str(path)) as eko_str:
        assert isinstance(eko_str, EKO)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_numpy_scalars(theory_card, operator_card, tmp_path, dtype):
    """NumPy scalars in the cards should be equivalent to the built-in ones."""
    path = tmp_path / "eko.tar"
    theory_card.couplings.ref = (dtype(91.2), np.int64(5))
    operator_card.init = (dtype(1.65), np.int64(4))
    operator_card.mugrid = [(dtype(10.1), np.int64(5))]
    solve(theory_card, operator_card, path=path)
    with EKO.read(path) as eko_:
        assert eko_.evolgrid == [(float(dtype(10.1)) ** 2, 5)]


def test_vfns(theory_ffns, operator_card, tmp_path):
    path = tmp_path / "eko.tar"
    tc: TheoryCard = theory_ffns(3)
    oc = copy.deepcopy(operator_card)
    tc.heavy.matching_ratios.c = 1.0
    tc.heavy.matching_ratios.b = 1.0
    tc.order = (2, 0)
    solve(tc, oc, path=path)
    with EKO.read(path) as eko_:
        check_shapes(eko_, eko_.xgrid, eko_.xgrid, tc, oc)
