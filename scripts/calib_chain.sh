#!/bin/zsh
# Recalibration chain for q1 on the qolab-dr1 testbed (run from the qolab-start root, see README)
export IQCC_DEFAULT_TIMEOUT=600 MPLBACKEND=Agg
R="${PYTHON:-.venv/bin/python} ${RUN_NODE:-final_project_763/scripts/run_node.py}"
eval $R 06a_ramsey "\"qubits=['q1']\"" num_shots=300 frequency_detuning_in_mhz=0.5 max_wait_time_in_ns=12000 wait_time_num_points=150 use_state_discrimination=True
eval $R 05_T1 "\"qubits=['q1']\"" num_shots=200
eval $R 04b_power_rabi "\"qubits=['q1']\"" num_shots=100 min_amp_factor=0.9 max_amp_factor=1.1 amp_factor_step=0.004 operation=x180 max_number_pulses_per_sweep=40 use_state_discrimination=True
eval $R 04b_power_rabi "\"qubits=['q1']\"" num_shots=100 min_amp_factor=0.9 max_amp_factor=1.1 amp_factor_step=0.004 operation=x90 max_number_pulses_per_sweep=40 use_state_discrimination=True
eval $R 07_iq_blobs "\"qubits=['q1']\"" num_shots=4000
