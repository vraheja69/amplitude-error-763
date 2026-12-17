"""Run a QUAlibrate node from the 1Q_calibrations library with parameters given on the command line.

Usage:  python run_node.py <node_name> key=value [key=value ...]
Values are parsed as Python literals when possible (e.g. qubits="['q1']", num_shots=200).
"""
import ast
import sys
import time

from qualibrate import QualibrationLibrary


def parse(v):
    try:
        return ast.literal_eval(v)
    except Exception:
        return v


def main():
    name = sys.argv[1]
    params = dict(a.split("=", 1) for a in sys.argv[2:])
    params = {k: parse(v) for k, v in params.items()}
    lib = QualibrationLibrary.get_active_library()
    for _ in range(600):
        nodes = lib.get_nodes()
        if name in nodes and type(nodes[name]).__name__ != "PlaceholderNode":
            break
        time.sleep(0.5)
    node = lib.get_nodes()[name]
    print(f"Running {name} with {params}", flush=True)
    t0 = time.time()
    summary = node.run(**params)
    print(f"Finished in {time.time() - t0:.1f} s", flush=True)
    print("summary:", summary)


if __name__ == "__main__":
    main()
