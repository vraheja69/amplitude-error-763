# %% {Imports}
"""
        REPEATED-PULSE ERROR AMPLIFICATION VS INJECTED AMPLITUDE ERROR  (Phys 763 final project node)

Every pulse is played with amplitude_scale = 1 + eta. For each eta and each repetition number m
(a multiple of 4), three sequences are played from |0>:

  seq 0  "x90 train"   : x90 followed by m more x90          (1 + m pulses, ideal end on the equator)
  seq 1  "x180 train"  : x90 followed by m x180              (consistency check, sensitive to the pi pulse)
  seq 2  "null pairs"  : x90 followed by m/2 pairs (x90, -x90)  (an amplitude error cancels in each pair)

With eps90 = pi*eta/2 and eps180 = pi*eta the small-angle predictions are
  P1_0 = [1 + sin((1 + m) eps90)] / 2,   P1_1 = [1 + sin(eps90 + m eps180)] / 2,   P1_2 = [1 + sin(eps90)] / 2,
so the slope dP1/dm gives the over-rotation per pulse directly, amplified by the number of pulses.

State update: none (characterisation only).
"""
from typing import List, Literal

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from qm.qua import *
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate import NodeParameters, QualibrationNode
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters, get_qubits
from quam_config import Quam

SEQUENCES = ["x90_train", "x180_train", "null_pairs"]
DEFAULT_ETAS = [0.0, 5e-4, -5e-4, 1e-3, -1e-3, 2e-3, -2e-3, 5e-3, -5e-3, 1e-2, -1e-2, 2e-2, -2e-2, 4e-2, -4e-2]


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 400
    """Shots per point."""
    eta_values: List[float] = DEFAULT_ETAS
    """Injected fractional amplitude errors (amplitude_scale = 1 + eta)."""
    max_repetitions: int = 100
    """Largest m. m runs over 0, 4, 8, ..., max_repetitions."""
    use_state_discrimination: bool = True
    reset_type: Literal["thermal", "active"] = "thermal"


class Parameters(NodeParameters, CommonNodeParameters, NodeSpecificParameters, QubitsExperimentNodeParameters):
    pass


node = QualibrationNode[Parameters, Quam](
    name="12b_error_amplification_vs_eta",
    description=__doc__,
    parameters=Parameters(),
    machine=Quam.load(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    node.parameters.qubits = ["q1"]


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    n_avg = node.parameters.num_shots
    etas = np.array(node.parameters.eta_values, dtype=float)
    scales = (1.0 + etas).tolist()
    reps = np.arange(0, node.parameters.max_repetitions + 1, 4).astype(int)
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "eta": xr.DataArray(etas, attrs={"long_name": "injected amplitude error"}),
        "sequence": xr.DataArray(np.arange(len(SEQUENCES)), attrs={"long_name": "sequence index (" + ", ".join(SEQUENCES) + ")"}),
        "repetitions": xr.DataArray(reps, attrs={"long_name": "number of repeated pulses m"}),
    }

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        state = [declare(int) for _ in range(len(qubits))]
        state_st = [declare_stream() for _ in range(len(qubits))]
        a = declare(fixed)
        m = declare(int)
        k = declare(int)
        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()
            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                with for_each_(a, scales):
                    for s in range(len(SEQUENCES)):
                        with for_each_(m, reps.tolist()):
                            for i, qubit in multiplexed_qubits.items():
                                qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                            align()
                            for i, qubit in multiplexed_qubits.items():
                                qubit.xy.play("x90", amplitude_scale=a)
                                if s == 0:
                                    with for_(k, 0, k < m, k + 1):
                                        qubit.xy.play("x90", amplitude_scale=a)
                                elif s == 1:
                                    with for_(k, 0, k < m, k + 1):
                                        qubit.xy.play("x180", amplitude_scale=a)
                                else:
                                    with for_(k, 0, k < m, k + 2):
                                        qubit.xy.play("x90", amplitude_scale=a)
                                        qubit.xy.play("-x90", amplitude_scale=a)
                            align()
                            for i, qubit in multiplexed_qubits.items():
                                if node.parameters.use_state_discrimination:
                                    qubit.readout_state(state[i])
                                    save(state[i], state_st[i])
                                else:
                                    qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                                    save(I[i], I_st[i])
                                    save(Q[i], Q_st[i])
                            align()
        with stream_processing():
            n_st.save("n")
            for i in range(len(qubits)):
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(len(reps)).buffer(len(SEQUENCES)).buffer(len(scales)).average().save(f"state{i + 1}")
                else:
                    I_st[i].buffer(len(reps)).buffer(len(SEQUENCES)).buffer(len(scales)).average().save(f"I{i + 1}")
                    Q_st[i].buffer(len(reps)).buffer(len(SEQUENCES)).buffer(len(scales)).average().save(f"Q{i + 1}")


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(data_fetcher.get("n", 0), node.parameters.num_shots, start_time=data_fetcher.t_start)
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Linear fit of P1 vs m for each eta and sequence; slope -> over-rotation per repeated pulse."""
    ds = node.results["ds_raw"]
    fits = {}
    for qname in ds.qubit.values:
        fits[qname] = {}
        for s, sname in enumerate(SEQUENCES):
            rows = []
            for e in ds.eta.values:
                y = ds.state.sel(qubit=qname, eta=e, sequence=s).values
                mm = ds.repetitions.values.astype(float)
                (b, c) = np.polyfit(mm, y, 1)
                rows.append({"eta": float(e), "slope": float(b), "intercept": float(c)})
            fits[qname][sname] = rows
    node.results["fit_results"] = fits


# %% {Plot}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    ds = node.results["ds_raw"]
    figs = {}
    for qname in ds.qubit.values:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        etas = ds.eta.values
        cmap = plt.get_cmap("coolwarm")
        for s, ax in enumerate(axs):
            for e in np.sort(etas):
                ax.plot(ds.repetitions, ds.state.sel(qubit=qname, eta=e, sequence=s), ".-", lw=0.7,
                        color=cmap(0.5 + e / (2 * max(abs(etas).max(), 1e-9))), label=f"{100 * e:+.2f}%")
            ax.set_title(SEQUENCES[s])
            ax.set_xlabel("repetitions m")
        axs[0].set_ylabel("P(|1⟩)")
        axs[-1].legend(fontsize=6, ncol=2, title="η")
        fig.suptitle(f"Error amplification vs injected amplitude error, {qname}")
        fig.tight_layout()
        figs[qname] = fig
    node.results["figures"] = figs


@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
