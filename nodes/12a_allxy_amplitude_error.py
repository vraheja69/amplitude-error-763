# %% {Imports}
"""
        ALLXY WITH AN INJECTED AMPLITUDE ERROR  (Phys 763 final project node)

Plays the 21 two-pulse AllXY combinations (Reed, PhD thesis, Sec. 5.2.3) while every pulse
amplitude is scaled by (1 + eta), for a list of deliberately injected amplitude errors eta.
The scaling is done in real time with `amplitude_scale`, so the calibrated state is never edited
and all values of eta are measured inside one QUA program (interleaved, so drift is shared).

Ideal outcome (P1): pairs 0-4 -> 0, pairs 5-16 -> 1/2, pairs 17-20 -> 1.
An amplitude error moves the middle group up/down in a pattern that differs from a detuning error.

State update: none (characterisation only).
"""
from dataclasses import dataclass
from typing import List, Literal, Optional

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

# Standard AllXY order. Upper case = pi pulse, lower case = pi/2 pulse, I = identity.
ALLXY_PAIRS = [
    ("I", "I"), ("X", "X"), ("Y", "Y"), ("X", "Y"), ("Y", "X"),
    ("x", "I"), ("y", "I"), ("x", "y"), ("y", "x"), ("x", "Y"), ("y", "X"),
    ("X", "y"), ("Y", "x"), ("x", "X"), ("X", "x"), ("y", "Y"), ("Y", "y"),
    ("X", "I"), ("Y", "I"), ("x", "x"), ("y", "y"),
]
OP = {"X": "x180", "Y": "y180", "x": "x90", "y": "y90"}
IDEAL_P1 = np.array([0] * 5 + [0.5] * 12 + [1] * 4, dtype=float)

DEFAULT_ETAS = [0.0, 5e-4, -5e-4, 1e-3, -1e-3, 2e-3, -2e-3, 5e-3, -5e-3, 1e-2, -1e-2, 2e-2, -2e-2, 4e-2, -4e-2]


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 400
    """Shots per (eta, pair) point."""
    eta_values: List[float] = DEFAULT_ETAS
    """Injected fractional amplitude errors; every pulse is played with amplitude_scale = 1 + eta."""
    use_state_discrimination: bool = True
    reset_type: Literal["thermal", "active"] = "thermal"


class Parameters(NodeParameters, CommonNodeParameters, NodeSpecificParameters, QubitsExperimentNodeParameters):
    pass


node = QualibrationNode[Parameters, Quam](
    name="12a_allxy_amplitude_error",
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
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "eta": xr.DataArray(etas, attrs={"long_name": "injected amplitude error"}),
        "pair": xr.DataArray(np.arange(len(ALLXY_PAIRS)), attrs={"long_name": "AllXY pair index"}),
    }

    def play_gate(qubit, g, a):
        if g == "I":
            qubit.xy.wait(qubit.xy.operations["x180"].length // 4)
        else:
            qubit.xy.play(OP[g], amplitude_scale=a)

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        state = [declare(int) for _ in range(len(qubits))]
        state_st = [declare_stream() for _ in range(len(qubits))]
        a = declare(fixed)
        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()
            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                with for_each_(a, scales):
                    for g1, g2 in ALLXY_PAIRS:
                        for i, qubit in multiplexed_qubits.items():
                            qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                        align()
                        for i, qubit in multiplexed_qubits.items():
                            play_gate(qubit, g1, a)
                            play_gate(qubit, g2, a)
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
                    state_st[i].buffer(len(ALLXY_PAIRS)).buffer(len(scales)).average().save(f"state{i + 1}")
                else:
                    I_st[i].buffer(len(ALLXY_PAIRS)).buffer(len(scales)).average().save(f"I{i + 1}")
                    Q_st[i].buffer(len(ALLXY_PAIRS)).buffer(len(scales)).average().save(f"Q{i + 1}")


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


# %% {Plot}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    ds = node.results["ds_raw"]
    figs = {}
    for qname in ds.qubit.values:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [g1 + g2 for g1, g2 in ALLXY_PAIRS]
        ax.step(np.arange(21), IDEAL_P1, where="mid", color="k", lw=1, label="ideal")
        cmap = plt.get_cmap("coolwarm")
        etas = ds.eta.values
        for k, e in enumerate(etas):
            y = ds.state.sel(qubit=qname, eta=e).values if "state" in ds else None
            ax.plot(np.arange(21), y, "o-", ms=3, lw=0.8,
                    color=cmap(0.5 + e / (2 * max(abs(etas).max(), 1e-9))), label=f"η={100 * e:+.2f}%")
        ax.set_xticks(np.arange(21), labels, rotation=60)
        ax.set_ylabel("P(|1⟩)")
        ax.set_title(f"AllXY vs injected amplitude error, {qname}")
        ax.legend(fontsize=6, ncol=3)
        fig.tight_layout()
        figs[qname] = fig
    node.results["figures"] = figs


@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
