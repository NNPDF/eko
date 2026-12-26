from io import StringIO

import pytest
import yaml

from eko.io import runcards as rc


def test_flavored_mu2grid():
    mugrid = list(range(5, 40, 5))
    masses = [10, 20, 30]
    ratios = [1, 1, 1]

    flavored = rc.flavored_mugrid(mugrid, masses, ratios)
    assert pytest.approx([flav for _, flav in flavored]) == [3, 4, 4, 5, 5, 6, 6]

    # check we can dump
    stream = StringIO()
    _ = yaml.safe_dump(flavored, stream)
    stream.seek(0)
    deser = yaml.safe_load(stream)
    assert len(flavored) == len(deser)
    # after deserialization one is now list instead of tuple
    for tu, li in zip(flavored, deser):
        assert len(tu) == len(li)
        assert tu == tuple(li)


def check_dumpable(no):
    """Check we can write and read to yaml."""
    so = StringIO()
    yaml.dump(no.raw, so)
    so.seek(0)
    _noo = yaml.safe_load(so)


def test_legacy_fallback():
    assert rc.Legacy.fallback(1, 2, 3) == 1
    assert rc.Legacy.fallback(None, 2, 3) == 2
    assert rc.Legacy.fallback(None, 2, 3, default=7) == 2
    assert rc.Legacy.fallback(None, None, 3) == 3
    assert rc.Legacy.fallback(None, None, None) is None
    assert rc.Legacy.fallback(None, None, None, default=7) == 7


LEGACY_THEORY = dict(
    PTO=2,
    QED=0,
    FNS="FFNS",
    NfFF=4,
    ModEv="EXA",
    XIF=1.0,
    HQ="POLE",
    mc=1.51,
    mb=4.92,
    mt=172.5,
    kcThr=1.0,
    kbThr=1.0,
    ktThr=1.0,
    alphas=0.118,
    alphaqed=0.007496,
    Qref=91.2,
    nfref=5,
    Qedref=91.2,
    MaxNfPdf=5,
    MaxNfAs=5,
)


def test_legacy_qedref():
    def em_running(card):
        return rc.Legacy(card, {}).new_theory.couplings.em_running

    assert em_running(LEGACY_THEORY)
    assert not em_running({**LEGACY_THEORY, "Qedref": 1.777})
    # deprecated: either missing or empty
    assert not em_running({**LEGACY_THEORY, "Qedref": None})
    assert not em_running({k: v for k, v in LEGACY_THEORY.items() if k != "Qedref"})


def test_legacy_smallx_res():
    # the switch defaults to off ...
    assert rc.Legacy(LEGACY_THEORY, {}).new_theory.smallx_res == 0
    # ... and it must not get lost in the conversion
    for value in (0, 1):
        legacy = rc.Legacy({**LEGACY_THEORY, "smallx_res": value}, {})
        assert legacy.new_theory.smallx_res == value
    assert rc.Legacy({**LEGACY_THEORY, "smallx_res": None}, {}).new_theory.smallx_res == 0
