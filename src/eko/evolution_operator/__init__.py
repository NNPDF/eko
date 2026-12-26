r"""Contains the central operator classes.

See :doc:`Operator overview </code/Operators>`.
"""

import functools
import logging
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Dict, Tuple

import numpy as np
from scipy import integrate

from .. import basis_rotation as br
from .. import scale_variations as sv
from ..couplings import Couplings
from ..interpolation import InterpolatorDispatcher
from ..io.types import EvolutionMethod, OperatorLabel
from ..kernels import ev_method
from ..matchings import Atlas, Segment
from ..member import OpMember
from .. import hell
from .quad_ker import quad_ker_ad as quad_ker
from .quad_ker import kernel_ad
from .shared import basis_arrays, integrate_labels

logger = logging.getLogger(__name__)


OpMembers = Dict[OperatorLabel, OpMember]
"""Map of all operators."""

# sectors computed together, see `quad_ker`
SINGLET_PIDS = (21, 22, 100, 101, br.matching_hplus_pid)
VALENCE_PIDS = (10200, 10204)


def shared_kernel_enabled():
    """Whether the kernels are shared among integrals.

    This is the default, see :mod:`.shared`. Setting the environment variable
    ``EKO_SHARED_KERNEL=0`` selects one :func:`scipy.integrate.quad` call per
    integral instead. The integrals are the same, but it is much slower.
    """
    return os.environ.get("EKO_SHARED_KERNEL", "1") != "0"


@dataclass(frozen=True)
class Managers:
    """Set of steering objects."""

    atlas: Atlas
    couplings: Couplings
    interpolator: InterpolatorDispatcher


class Operator(sv.ScaleVariationModeMixin):
    """Internal representation of a single EKO.

    The actual matrices are computed upon calling :meth:`compute`.

    Parameters
    ----------
    config : dict
        configuration
    managers : dict
        managers
    nf : int
        number of active flavors
    q2_from : float
        evolution source
    q2_to : float
        evolution target
    mellin_cut : float
        cut to the upper limit in the mellin inversion
    is_threshold : bool
        is this an itermediate threshold operator?
    """

    log_label = "Evolution"
    # complete list of possible evolution operators labels
    full_labels: Tuple[OperatorLabel, ...] = br.full_labels
    full_labels_qed: Tuple[OperatorLabel, ...] = br.full_unified_labels

    def __init__(
        self,
        config,
        managers: Managers,
        segment: Segment,
        mellin_cut=5e-2,
        is_threshold=False,
    ):
        self.config = config
        self.managers = managers
        self.nf = segment.nf
        self.q2_from = segment.origin
        self.q2_to = segment.target
        # TODO make 'cut' external parameter?
        self._mellin_cut = mellin_cut
        self.is_threshold = is_threshold
        self.op_members: OpMembers = {}
        self.order = tuple(config["order"])
        self.alphaem_running = self.managers.couplings.alphaem_running
        if self.log_label == "Evolution":
            self.a = self.compute_a()
            self.as_list, self.a_half_list = self.compute_aem_list()

    @property
    def use_hell(self):
        """Whether small-x (|NLL|) resummation via |HELL| is requested.

        Driven by the theory card (``theory.smallx_res``); raises when the
        card requests a configuration which is not available or when the
        :mod:`eko.hell` bridge has not been configured in this process.
        """
        if not hell.check_settings(
            self.config.get("smallx_res", 0),
            self.config["order"],
            self.config["polarized"],
            self.config["time_like"],
        ):
            return False
        if not hell.is_active():
            raise RuntimeError(
                "theory.smallx_res > 0 requires eko.hell.configure(...) before running"
            )
        return True

    @property
    def hell_switch(self):
        """Resummation switch for the kernels, see :mod:`eko.hell`.

        Either None or the highest :math:`a_s` at which to resum.
        """
        if not self.use_hell:
            return None
        return np.inf if self.hell_fallback is None else hell.a_s_max()

    @property
    def hell_fallback(self):
        r"""Lowest :math:`a_s` at which fixed order can replace |HELL|, if any."""
        points = self.config.get("smallx_fixed_order_below")
        mu2 = hell.check_fallback(points).get(self.nf)
        if mu2 is None:
            return None
        # scale of the couplings in the kernels; if they are not simply
        # shifted, take the choice that allows less
        shifted = self.sv_mode == sv.Modes.exponentiated and self.order[1] == 0
        ratio = self.xif2 if shifted else min(1.0, self.xif2)
        return self.managers.couplings.a_s(mu2 * ratio, nf_to=self.nf)

    @property
    def hell_couplings(self):
        r"""Values of :math:`a_s` at which |HELL| is going to be evaluated."""
        if self.order[1] > 0:
            return self.a_half_list[:, 0]
        a_steps = np.geomspace(*self.a_s, 1 + self.config["ev_op_iterations"])
        return (a_steps[1:] + a_steps[:-1]) / 2.0

    @property
    def n_pools(self):
        """Return number of parallel cores."""
        n_pools = self.config["n_integration_cores"]
        if n_pools > 0:
            return n_pools
        # so we subtract from the maximum number
        return max(os.cpu_count() + n_pools, 1)

    @property
    def xif2(self):
        r"""Return scale variation factor :math:`(\mu_F/\mu_R)^2`."""
        return self.config["xif2"]

    @property
    def int_disp(self) -> InterpolatorDispatcher:
        """Return the interpolation dispatcher."""
        return self.managers.interpolator

    @property
    def grid_size(self):
        """Return the grid size."""
        return self.int_disp.xgrid.size

    @property
    def mu2(self):
        """Return the arguments to the :math:`a_s` function."""
        mu0 = self.q2_from * (
            self.xif2 if self.sv_mode == sv.Modes.exponentiated else 1.0
        )
        mu1 = self.q2_to * (
            self.xif2
            if (not self.is_threshold and self.sv_mode == sv.Modes.expanded)
            or self.sv_mode == sv.Modes.exponentiated
            else 1.0
        )
        return (mu0, mu1)

    def compute_a(self):
        """Return the computed values for :math:`a_s` and :math:`a_{em}`."""
        coupling = self.managers.couplings
        a0 = coupling.a(
            self.mu2[0],
            nf_to=self.nf,
        )
        a1 = coupling.a(
            self.mu2[1],
            nf_to=self.nf,
        )
        return (a0, a1)

    @property
    def a_s(self):
        """Return the computed values for :math:`a_s`."""
        return (self.a[0][0], self.a[1][0])

    @property
    def a_em(self):
        """Return the computed values for :math:`a_{em}`."""
        return (self.a[0][1], self.a[1][1])

    def compute_aem_list(self):
        """Return the list of the couplings for the different values of
        :math:`a_s`.

        This functions is needed in order to compute the values of :math:`a_s`
        and :math:`a_em` in the middle point of the :math:`mu^2` interval, and
        the values of :math:`a_s` at the borders of every intervals.
        This is needed in the running_alphaem solution.
        """
        ev_op_iterations = self.config["ev_op_iterations"]
        if self.order[1] == 0:
            as_list = np.array([self.a_s[0], self.a_s[1]])
            a_half = np.zeros((ev_op_iterations, 2))
        else:
            couplings = self.managers.couplings
            mu2_steps = np.geomspace(self.q2_from, self.q2_to, 1 + ev_op_iterations)
            mu2_l = mu2_steps[0]
            as_list = np.array(
                [couplings.a_s(scale_to=mu2, nf_to=self.nf) for mu2 in mu2_steps]
            )
            a_half = np.zeros((ev_op_iterations, 2))
            for step, mu2_h in enumerate(mu2_steps[1:]):
                mu2_half = (mu2_h + mu2_l) / 2.0
                a_s, aem = couplings.a(scale_to=mu2_half, nf_to=self.nf)
                a_half[step] = [a_s, aem]
                mu2_l = mu2_h
        return as_list, a_half

    @property
    def labels(self):
        """Compute necessary sector labels to compute.

        Returns
        -------
        list(str)
            sector labels
        """
        labels = []
        # the NS sector is dynamic
        if self.order[1] == 0:
            if self.config["debug_skip_non_singlet"]:
                logger.warning("%s: skipping non-singlet sector", self.log_label)
            else:
                # add + as default
                labels.append(br.non_singlet_labels[1])
                if self.order[0] >= 2:  # - becomes different starting from NLO
                    labels.append(br.non_singlet_labels[0])
                if self.order[0] >= 3:  # v also becomes different starting from NNLO
                    labels.append(br.non_singlet_labels[2])
            # singlet sector is fixed
            if self.config["debug_skip_singlet"]:
                logger.warning("%s: skipping singlet sector", self.log_label)
            else:
                labels.extend(br.singlet_labels)
        else:
            if self.config["debug_skip_non_singlet"]:
                logger.warning("%s: skipping non-singlet sector", self.log_label)
            else:
                # add +u and +d as default
                labels.append(br.non_singlet_unified_labels[0])
                labels.append(br.non_singlet_unified_labels[2])
                # -u and -d become different starting from O(as1aem1) or O(aem2)
                # but at this point order is at least (1, 1)
                labels.append(br.non_singlet_unified_labels[1])
                labels.append(br.non_singlet_unified_labels[3])
                labels.extend(br.valence_unified_labels)
            if self.config["debug_skip_singlet"]:
                logger.warning("%s: skipping singlet sector", self.log_label)
            else:
                labels.extend(br.singlet_unified_labels)
        return labels

    @property
    def ev_method(self):
        """Return the evolution method."""
        return ev_method(EvolutionMethod(self.config["method"]))

    def quad_ker(self, label, logx, areas):
        """Return partially initialized integrand function.

        Parameters
        ----------
        label: tuple
            operator element pids
        logx: float
            Mellin inversion point
        areas : tuple
            basis function configuration

        Returns
        -------
        functools.partial
            partially initialized integration kernel
        """
        return functools.partial(
            quad_ker,
            order=self.order,
            mode0=label[0],
            mode1=label[1],
            ev_method=int(self.ev_method),
            is_log=self.int_disp.log,
            logx=logx,
            areas=areas,
            as_list=self.as_list,
            mu2_from=self.q2_from,
            mu2_to=self.q2_to,
            a_half=self.a_half_list,
            alphaem_running=self.alphaem_running,
            nf=self.nf,
            Lsv=np.log(self.xif2),
            ev_op_iterations=self.config["ev_op_iterations"],
            ev_op_max_order=tuple(self.config["ev_op_max_order"]),
            sv_mode=int(self.sv_mode),
            is_threshold=self.is_threshold,
            n3lo_ad_variation=self.config["n3lo_ad_variation"],
            is_polarized=self.config["polarized"],
            is_time_like=self.config["time_like"],
            use_fhmruvv=self.config["use_fhmruvv"],
            # NOTE (HELL): small-x resummation switch, driven by the
            # theory card (theory.smallx_res); the use_hell property also
            # verifies that the eko.hell bridge has been configured.
            use_hell=self.hell_switch,
        )

    def initialize_op_members(self):
        """Init all operators with the identity or zeros."""
        eye = OpMember(
            np.eye(self.grid_size), np.zeros((self.grid_size, self.grid_size))
        )
        zero = OpMember(*[np.zeros((self.grid_size, self.grid_size))] * 2)
        if self.order[1] == 0:
            full_labels = self.full_labels
            non_singlet_labels = br.non_singlet_labels
        else:
            full_labels = self.full_labels_qed
            non_singlet_labels = br.non_singlet_unified_labels
        for n in full_labels:
            if n in self.labels:
                # non-singlet evolution and diagonal op are identities
                if n in non_singlet_labels or n[0] == n[1]:
                    self.op_members[n] = eye.copy()
                else:
                    self.op_members[n] = zero.copy()
            else:
                self.op_members[n] = zero.copy()

    def run_op_integration(
        self,
        log_grid,
    ):
        """Run the integration for each grid point.

        Parameters
        ----------
        log_grid : tuple(k, logx)
            log grid point with relative index

        Returns
        -------
        list
            computed operators at the give grid point
        """
        column = []
        k, logx = log_grid
        start_time = time.perf_counter()
        if shared_kernel_enabled():
            column = self.run_op_integration_shared(k, logx)
            logger.info(
                "%s: computing operators - %u/%u took: %6f s (shared kernel)",
                self.log_label,
                k + 1,
                self.grid_size,
                (time.perf_counter() - start_time),
            )
            return column
        # iterate basis functions
        for j, bf in enumerate(self.int_disp):
            if k == j and j == self.grid_size - 1:
                continue
            temp_dict = {}
            # iterate sectors
            for label in self.labels:
                res = integrate.quad(
                    self.quad_ker(
                        label=label, logx=logx, areas=bf.areas_representation
                    ),
                    0.5,
                    1.0 - self._mellin_cut,
                    epsabs=1e-12,
                    epsrel=1e-5,
                    limit=100,
                    full_output=1,
                )
                temp_dict[label] = res[:2]
            column.append(temp_dict)
        logger.info(
            "%s: computing operators - %u/%u took: %6f s",
            self.log_label,
            k + 1,
            self.grid_size,
            (time.perf_counter() - start_time),
        )
        return column

    def kernel_group(self, labels, logx):
        """Return the kernel elements of `labels` as function of the quad arguments.

        Parameters
        ----------
        labels : list(tuple)
            operator elements belonging to the same sector
        logx : float
            Mellin inversion point

        Returns
        -------
        functools.partial
            partially initialized :func:`.quad_ker.kernel_ad`
        """
        # the arguments are the same as in the plain integrand
        kwargs = dict(self.quad_ker(label=labels[0], logx=logx, areas=None).keywords)
        for key in ("mode0", "mode1", "areas"):
            del kwargs[key]
        modes = np.array(labels, dtype=np.int64)
        return functools.partial(
            self.shared_kernel, modes0=modes[:, 0], modes1=modes[:, 1], **kwargs
        )

    @staticmethod
    def shared_kernel(*args, **kwargs):
        """Evaluate the kernel elements of a sector."""
        return kernel_ad(*args, **kwargs)

    def label_groups(self):
        """Group the labels computed by a single kernel evaluation.

        Returns
        -------
        dict
            list of groups for each Mellin path (singlet or not)
        """
        groups = {}
        for label in self.labels:
            if label[0] in SINGLET_PIDS:
                key = (True, "singlet")
            elif label[0] in VALENCE_PIDS:
                key = (False, "valence")
            else:
                key = (False, label)
            groups.setdefault(key, []).append(label)
        paths = {}
        for (is_singlet, _), labels in groups.items():
            paths.setdefault(is_singlet, []).append(labels)
        return paths

    def run_op_integration_shared(self, k, logx):
        """Compute the same integrals as :meth:`run_op_integration` sharing the kernels.

        See :mod:`.shared` and :func:`shared_kernel_enabled`.

        Returns
        -------
        list
            computed operators at the given grid point
        """
        basis = basis_arrays(self.int_disp)
        column = [{} for _ in range(self.grid_size)]
        n_kernels = 0
        for is_singlet, groups in self.label_groups().items():
            res, n_ker = integrate_labels(
                [(self.kernel_group(labels, logx), len(labels)) for labels in groups],
                basis,
                logx,
                self.int_disp.log,
                is_singlet,
                (0.5, 1.0 - self._mellin_cut),
                (1e-12, 1e-5, 100),
            )
            n_kernels += n_ker
            for entry, vals in zip(column, res):
                entry.update(zip(sum(groups, []), map(tuple, vals)))
        logger.debug("%s: %d kernel evaluations", self.log_label, n_kernels)
        # as in the plain integration
        return column[:-1] if k == self.grid_size - 1 else column

    def compute(self):
        """Compute the actual operators (i.e. run the integrations)."""
        self.initialize_op_members()

        # skip computation?
        if np.isclose(self.q2_from, self.q2_to):
            # unless we have to do some scale variation
            # TODO remove if K is factored out of here
            if not (
                self.sv_mode == sv.Modes.expanded
                and not np.isclose(self.xif2, 1.0)
                and not self.is_threshold
            ):
                logger.info(
                    "%s: skipping unity operator at %e", self.log_label, self.q2_from
                )
                self.copy_ns_ops()
                return

        logger.info(
            "%s: computing operators %e -> %e, nf=%d",
            self.log_label,
            self.q2_from,
            self.q2_to,
            self.nf,
        )
        logger.info(
            "%s: µ_R^2 distance: %e -> %e",
            self.log_label,
            self.mu2[0],
            self.mu2[1],
        )
        if self.sv_mode != sv.Modes.unvaried:
            logger.info(
                "Scale Variation: (µ_F/µ_R)^2 = %e, mode: %s",
                self.xif2,
                self.sv_mode.name,
            )
        logger.info(
            "%s: a_s distance: %e -> %e", self.log_label, self.a_s[0], self.a_s[1]
        )
        if self.order[1] > 0:
            logger.info(
                "%s: a_em distance: %e -> %e",
                self.log_label,
                self.a_em[0],
                self.a_em[1],
            )
        logger.info(
            "%s: order: (%d, %d), solution strategy: %s, use fhmruvv: %s",
            self.log_label,
            self.order[0],
            self.order[1],
            self.config["method"],
            self.config["use_fhmruvv"],
        )

        self.integrate()
        # copy non-singlet kernels, if necessary
        self.copy_ns_ops()

    def integrate(
        self,
    ):
        """Run the integration."""
        tot_start_time = time.perf_counter()

        # NOTE (HELL): make sure the HELLN tables for this segment's nf
        # are loaded BEFORE the worker pool below forks, so every worker
        # inherits them (the shim caches one table set per nf).  For a
        # matching operator self.nf is the number of flavours below the
        # threshold, which is the correct table both for the last
        # evolution segment and for the resummed matching functions.
        use_hell = self.use_hell
        if use_hell:
            hell.init_nf(self.nf)
            couplings = self.hell_couplings
            above = hell.check_couplings(self.nf, couplings, self.hell_fallback)
            if above:
                logger.warning(
                    "%s: alpha_s is above the HELL tables: fixed order is used in "
                    "%d of %d steps, mu^2 = %g -> %g GeV^2, nf = %d",
                    self.log_label,
                    above,
                    len(couplings),
                    self.q2_from,
                    self.q2_to,
                    self.nf,
                )

        # compile (or load) the kernels only once, before the pool forks; the
        # second last point is cheap and has all sectors
        if shared_kernel_enabled() and self.n_pools > 1:
            self.run_op_integration_shared(0, np.log(self.int_disp.xgrid.raw[-2]))

        # run integration in parallel for each grid point
        # or avoid opening a single pool
        args = (self.run_op_integration, enumerate(np.log(self.int_disp.xgrid.raw)))
        if self.n_pools == 1:
            res = map(*args)
        else:
            # workers which are not forked do not inherit the bridge
            init = (hell.init_worker, hell.worker_args(self.nf)) if use_hell else ()
            with Pool(self.n_pools, *init) as pool:
                res = pool.map(*args)

        # collect results
        for j, row in enumerate(res):
            for k, entry in enumerate(row):
                for label, (val, err) in entry.items():
                    self.op_members[label].value[j][k] = val
                    self.op_members[label].error[j][k] = err

        # closing comment
        logger.info(
            "%s: Total time %f s",
            self.log_label,
            time.perf_counter() - tot_start_time,
        )

    def copy_ns_ops(self):
        """Copy non-singlet kernels, if necessary."""
        if self.order[1] == 0:
            if self.order[0] == 1:  # in LO +=-=v
                for label in ["nsV", "ns-"]:
                    self.op_members[
                        (br.non_singlet_pids_map[label], 0)
                    ].value = self.op_members[
                        (br.non_singlet_pids_map["ns+"], 0)
                    ].value.copy()
                    self.op_members[
                        (br.non_singlet_pids_map[label], 0)
                    ].error = self.op_members[
                        (br.non_singlet_pids_map["ns+"], 0)
                    ].error.copy()
            elif self.order[0] == 2:  # in NLO -=v
                self.op_members[
                    (br.non_singlet_pids_map["nsV"], 0)
                ].value = self.op_members[
                    (br.non_singlet_pids_map["ns-"], 0)
                ].value.copy()
                self.op_members[
                    (br.non_singlet_pids_map["nsV"], 0)
                ].error = self.op_members[
                    (br.non_singlet_pids_map["ns-"], 0)
                ].error.copy()
        # at O(as0aem1) u-=u+, d-=d+
        # starting from O(as1aem1) P+ != P-
        # However the solution with pure QED is not implemented in EKO
        # so the ns anomalous dimensions are always different
        # elif self.order[1] == 1 and self.order[0] == 0:
        #     self.op_members[
        #         (br.non_singlet_pids_map["ns-u"], 0)
        #     ].value = self.op_members[(br.non_singlet_pids_map["ns+u"], 0)].value.copy()
        #     self.op_members[
        #         (br.non_singlet_pids_map["ns-u"], 0)
        #     ].error = self.op_members[(br.non_singlet_pids_map["ns+u"], 0)].error.copy()
        #     self.op_members[
        #         (br.non_singlet_pids_map["ns-d"], 0)
        #     ].value = self.op_members[(br.non_singlet_pids_map["ns+d"], 0)].value.copy()
        #     self.op_members[
        #         (br.non_singlet_pids_map["ns-d"], 0)
        #     ].error = self.op_members[(br.non_singlet_pids_map["ns+d"], 0)].error.copy()
