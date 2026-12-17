# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualang_tools.units import unit
from qualang_tools.bakery.randomized_benchmark_c1 import c1_table
from qualang_tools.loops import from_array

from qualibrate import QualibrationNode
from quam_config import Quam
from typing import List, Literal
from scipy.optimize import curve_fit
from calibration_utils.single_qubit_randomized_benchmarking import Parameters as _RBParameters

DEFAULT_ETAS = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, -0.04]


class Parameters(_RBParameters):
    eta_values: List[float] = DEFAULT_ETAS
    """Injected fractional amplitude errors; every Clifford pulse is played with amplitude_scale = 1 + eta."""
    reset_type: Literal["thermal", "active", "active_gef"] = "thermal"

from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher

# %% {Node initialisation}
description = """
        SINGLE QUBIT RANDOMIZED BENCHMARKING WITH AN INJECTED AMPLITUDE ERROR  (Phys 763 final project node)
Same as 11a, but every x/y pulse in every Clifford is played with amplitude_scale = 1 + eta for a list of
injected amplitude errors eta. The eta loop sits inside the sequence and depth loops, so every eta sees the
same random sequences and the same drift. The calibrated state is never edited.

The program consists in playing random sequences of Clifford gates and measuring the
state of the resonator afterward. Each random sequence is derived on the FPGA for the
maximum depth (specified as an input) and played for each depth asked by the user
(the sequence is truncated to the desired depth). Each truncated sequence ends with the
recovery gate, found at each step thanks to a preloaded lookup table (Cayley table),
that will bring the qubit back to its ground state.

If the readout has been calibrated and is good enough, then state discrimination can be
applied to only return the state of the qubit. Otherwise, the 'I' and 'Q' quadratures
are returned. Each sequence is played n_avg times for averaging. A second averaging is
performed by playing different random sequences.

The data is then post-processed to extract the single-qubit gate fidelity and error per
gate.

Prerequisites:
    - Having calibrated the mixer or the Octave (nodes 01a or 01b).
    - Having calibrated the qubit parameters precisely (nodes 04b_power_rabi.py and 06a_ramsey.py).
    - (optional) Having optimized the readout parameters (nodes 08a, 08b and 08c).
    - (optional) Having calibrated the DRAG parameters (nodes 10a and 10b or 10c).
    - Having specified the desired flux point if relevant (qubit.z.flux_point).

State update:
    - None. The fitted error per Clifford for each eta is saved with the run results only;
      the QuAM state (including qubit.gate_fidelity) is not changed.
"""


node = QualibrationNode[Parameters, Quam](
    name="12c_rb_amplitude_error",
    description=description,
    parameters=Parameters(),
    machine=Quam.load(),
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program from the pulse sequence and the node parameters."""
    # Class containing tools to help handle units and conversions.
    u = unit(coerce_to_integer=True)
    # Get the active qubits from the node and organize them by batches
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)
    num_of_sequences = node.parameters.num_random_sequences  # Number of random sequences
    # Number of averaging loops for each random sequence
    n_avg = node.parameters.num_shots
    max_circuit_depth = node.parameters.max_circuit_depth
    delta_clifford = node.parameters.delta_clifford
    depths = node.parameters.get_depths()
    num_depths = len(depths)
    seed = node.parameters.seed  # Pseudo-random number generator seed
    strict_timing = node.parameters.use_strict_timing
    # List of recovery gates from the lookup table
    inv_gates = [int(np.where(c1_table[i, :] == 0)[0][0]) for i in range(24)]

    def generate_sequence():
        cayley = declare(int, value=c1_table.flatten().tolist())
        inv_list = declare(int, value=inv_gates)
        current_state = declare(int)
        step = declare(int)
        sequence = declare(int, size=max_circuit_depth + 1)
        inv_gate = declare(int, size=max_circuit_depth + 1)
        i = declare(int)
        rand = Random(seed=seed)

        assign(current_state, 0)
        with for_(i, 0, i < max_circuit_depth, i + 1):
            assign(step, rand.rand_int(24))
            assign(current_state, cayley[current_state * 24 + step])
            assign(sequence[i], step)
            assign(inv_gate[i], inv_list[current_state])

        return sequence, inv_gate

    def play_sequence(sequence_list, depth, qubit, a):
        i = declare(int)
        with for_(i, 0, i <= depth, i + 1):
            with switch_(sequence_list[i], unsafe=True):
                with case_(0):
                    qubit.xy.wait(qubit.xy.operations["x180"].length // 4)
                with case_(1):  # x180
                    qubit.xy.play("x180", amplitude_scale=a)
                with case_(2):  # y180
                    qubit.xy.play("y180", amplitude_scale=a)
                with case_(3):  # Z180
                    qubit.xy.play("y180", amplitude_scale=a)
                    qubit.xy.play("x180", amplitude_scale=a)
                with case_(4):  # Z90 X180 Z-180
                    qubit.xy.play("x90", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                with case_(5):  # Z-90 Y-90 Z-90
                    qubit.xy.play("x90", amplitude_scale=a)
                    qubit.xy.play("-y90", amplitude_scale=a)
                with case_(6):  # Z-90 X180 Z-180
                    qubit.xy.play("-x90", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                with case_(7):  # Z-90 Y90 Z-90
                    qubit.xy.play("-x90", amplitude_scale=a)
                    qubit.xy.play("-y90", amplitude_scale=a)
                with case_(8):  # X90 Z90
                    qubit.xy.play("y90", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(9):  # X-90 Z-90
                    qubit.xy.play("y90", amplitude_scale=a)
                    qubit.xy.play("-x90", amplitude_scale=a)
                with case_(10):  # z90 X90 Z90
                    qubit.xy.play("-y90", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(11):  # z90 X-90 Z90
                    qubit.xy.play("-y90", amplitude_scale=a)
                    qubit.xy.play("-x90", amplitude_scale=a)
                with case_(12):  # x90
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(13):  # -x90
                    qubit.xy.play("-x90", amplitude_scale=a)
                with case_(14):  # y90
                    qubit.xy.play("y90", amplitude_scale=a)
                with case_(15):  # -y90
                    qubit.xy.play("-y90", amplitude_scale=a)
                with case_(16):  # Z90
                    qubit.xy.play("-x90", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(17):  # -Z90
                    qubit.xy.play("-x90", amplitude_scale=a)
                    qubit.xy.play("-y90", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(18):  # Y-90 Z-90
                    qubit.xy.play("x180", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                with case_(19):  # Y90 Z90
                    qubit.xy.play("x180", amplitude_scale=a)
                    qubit.xy.play("-y90", amplitude_scale=a)
                with case_(20):  # Y90 Z-90
                    qubit.xy.play("y180", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(21):  # Y-90 Z90
                    qubit.xy.play("y180", amplitude_scale=a)
                    qubit.xy.play("-x90", amplitude_scale=a)
                with case_(22):  # x90 Z-90
                    qubit.xy.play("x90", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                    qubit.xy.play("x90", amplitude_scale=a)
                with case_(23):  # -x90 Z90
                    qubit.xy.play("-x90", amplitude_scale=a)
                    qubit.xy.play("y90", amplitude_scale=a)
                    qubit.xy.play("-x90", amplitude_scale=a)

    # Register the sweep axes to be added to the dataset when fetching data
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "nb_of_sequences": xr.DataArray(np.arange(num_of_sequences), attrs={"long_name": "Number of sequences"}),
        "depths": xr.DataArray(depths, attrs={"long_name": "Number of Clifford gates"}),
        "eta": xr.DataArray(np.array(node.parameters.eta_values), attrs={"long_name": "injected amplitude error"}),
    }
    scales = (1.0 + np.array(node.parameters.eta_values, dtype=float)).tolist()
    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        state = [declare(int) for _ in range(num_qubits)]
        state_st = [declare_stream() for _ in range(num_qubits)]
        depth = declare(int)  # QUA variable for the varying depth
        # QUA variable to store the last Clifford gate of the current sequence which is replaced by the recovery gate
        saved_gate = declare(int)
        # QUA variable for the loop over random sequences
        m = declare(int)
        m_st = declare_stream()
        a = declare(fixed)  # amplitude scale 1 + eta

        for multiplexed_qubits in qubits.batch():
            # Initialize the QPU in terms of flux points (flux tunable transmons and/or tunable couplers)
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            # QUA for_ loop over the random sequences
            with for_(m, 0, m < num_of_sequences, m + 1):
                # Save the counter for the progress bar
                save(m, m_st)
                # Generate the random sequence of length max_circuit_depth
                sequence_list, inv_gate_list = generate_sequence()

                with for_(*from_array(depth, depths)):
                    # Replacing the last gate in the sequence with the sequence's inverse gate
                    # The original gate is saved in 'saved_gate' and is being restored at the end
                    assign(saved_gate, sequence_list[depth])
                    assign(sequence_list[depth], inv_gate_list[depth - 1])

                    with for_each_(a, scales):
                        with for_(n, 0, n < n_avg, n + 1):
                            # Initialize the qubits
                            for i, qubit in multiplexed_qubits.items():
                                qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                            # Align the two elements to play the sequence after qubit initialization
                            align()

                            # Manipulate the qubits
                            for i, qubit in multiplexed_qubits.items():
                                # The strict_timing ensures that the sequence will be played without gaps
                                if strict_timing:
                                    with strict_timing_():
                                        # Play the random sequence of desired depth
                                        play_sequence(sequence_list, depth, qubit, a)
                                else:
                                    play_sequence(sequence_list, depth, qubit, a)
                            align()

                            # Readout the qubits
                            for i, qubit in multiplexed_qubits.items():
                                if node.parameters.use_state_discrimination:
                                    qubit.readout_state(state[i])
                                    save(state[i], state_st[i])
                                else:
                                    qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                                    save(I[i], I_st[i])
                                    save(Q[i], Q_st[i])
                            align()
                    # Reset the last gate of the sequence back to the original Clifford gate
                    # (that was replaced by the recovery gate at the beginning)
                    assign(sequence_list[depth], saved_gate)

        with stream_processing():
            m_st.save("n")
            for i in range(num_qubits):
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(len(scales)).buffer(num_depths).buffer(num_of_sequences).save(
                        f"state{i + 1}"
                    )
                else:
                    I_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(len(scales)).buffer(num_depths).buffer(num_of_sequences).save(
                        f"I{i + 1}"
                    )
                    Q_st[i].buffer(n_avg).map(FUNCTIONS.average()).buffer(len(scales)).buffer(num_depths).buffer(num_of_sequences).save(
                        f"Q{i + 1}"
                    )


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Simulate the QUA program, generate the waveform report and plot the simulated samples
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    # Store the figure, waveform report and simulated samples
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP, execute the QUA program and fetch the raw data and store it in a xarray dataset called "ds_raw"."""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Execute the QUA program only if the quantum machine is available (this is to avoid interrupting running jobs).
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # The job is stored in the node namespace to be reused in the fetching_data run_action
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        # Display the progress bar
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_random_sequences,
                start_time=data_fetcher.t_start,
            )
        # Display the execution report to expose possible runtime errors
        node.log(job.execution_report())
    # Register the raw dataset
    node.results["ds_raw"] = dataset


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    # Load the specified dataset
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    # Get the active qubits from the loaded node parameters
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
def _rb_model(m, A, p, B):
    return A * p**m + B


@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Fit the sequence-averaged survival A p^m + B for every eta. r_C = (1 - p) / 2."""
    ds = node.results["ds_raw"]
    fits = {}
    for qname in ds.qubit.values:
        fits[qname] = []
        for e in ds.eta.values:
            s = 1 - ds.state.sel(qubit=qname, eta=e).transpose("nb_of_sequences", "depths").values
            m = ds.depths.values.astype(float)  # random Cliffords (the recovery Clifford is extra)
            y = s.mean(0)
            try:
                popt, pcov = curve_fit(_rb_model, m, y, p0=[0.5, 0.999, 0.5], bounds=([0, 0, 0], [1, 1, 1]), maxfev=20000)
                p, dp = popt[1], float(np.sqrt(pcov[1, 1]))
                fits[qname].append({"eta": float(e), "A": float(popt[0]), "p": float(p), "B": float(popt[2]),
                                    "r_C": float((1 - p) / 2), "dr_C": dp / 2, "success": True})
            except Exception as err:  # noqa: BLE001
                fits[qname].append({"eta": float(e), "success": False, "error": str(err)})
            node.log(f"{qname} eta={100 * e:+.2f}%  " + str(fits[qname][-1]))
    node.results["fit_results"] = fits


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    ds = node.results["ds_raw"]
    figs = {}
    for qname in ds.qubit.values:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        m = ds.depths.values.astype(float)
        for fr in node.results["fit_results"][qname]:
            e = fr["eta"]
            y = 1 - ds.state.sel(qubit=qname, eta=e).mean("nb_of_sequences").values
            line, = ax.semilogx(m, y, "o", ms=4, label=f"η={100 * e:+.1f}%" + (f", r_C={fr['r_C']:.2e}" if fr["success"] else ""))
            if fr["success"]:
                mm = np.logspace(0, np.log10(m.max()), 200)
                ax.semilogx(mm, _rb_model(mm, fr["A"], fr["p"], fr["B"]), "-", color=line.get_color(), lw=0.8)
        ax.set_xlabel("number of Cliffords m")
        ax.set_ylabel("survival P(|0⟩)")
        ax.set_title(f"RB vs injected amplitude error, {qname}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        figs[qname] = fig
    node.results["figures"] = figs


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
