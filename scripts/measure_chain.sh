#!/bin/zsh
# Main measurement chain for the final project, q1 on qolab-dr1 (run from the qolab-start root, see README)
export IQCC_DEFAULT_TIMEOUT=900 MPLBACKEND=Agg
R="${PYTHON:-.venv/bin/python} ${RUN_NODE:-final_project_763/scripts/run_node.py}"
ETAS_RB="[0.0, 0.005, 0.01, 0.02, 0.04, 0.08, -0.02, -0.04, -0.08]"
eval $R 12b_error_amplification_vs_eta "\"qubits=['q1']\"" num_shots=400 max_repetitions=100
eval $R 12c_rb_amplitude_error "\"qubits=['q1']\"" "\"eta_values=$ETAS_RB\"" num_random_sequences=100 num_shots=10 max_circuit_depth=1024 seed=763
eval $R 12c_rb_amplitude_error "\"qubits=['q1']\"" "\"eta_values=$ETAS_RB\"" num_random_sequences=100 num_shots=10 max_circuit_depth=1024 seed=764
eval $R 12b_error_amplification_vs_eta "\"qubits=['q1']\"" num_shots=400 max_repetitions=100
