"""Theory curves for the amplitude-error project.

Every x/y pulse in the RB node is played with amplitude scale (1 + eta). Each of the 24 Cliffords is
built from the same pulse list as the 12c / 11a node (qualang_tools c1 table decomposition).
"""
import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)


def rot(P, th):
    return np.cos(th / 2) * I2 - 1j * np.sin(th / 2) * P


def pulses(scale=1.0):
    s = scale
    return {
        "x180": rot(X, np.pi * s), "y180": rot(Y, np.pi * s),
        "x90": rot(X, np.pi / 2 * s), "-x90": rot(X, -np.pi / 2 * s),
        "y90": rot(Y, np.pi / 2 * s), "-y90": rot(Y, -np.pi / 2 * s),
    }


# Pulse lists exactly as in play_sequence() of 11a / 12c (case index -> pulses in time order)
CLIFFORDS = [
    [], ["x180"], ["y180"], ["y180", "x180"],
    ["x90", "y90"], ["x90", "-y90"], ["-x90", "y90"], ["-x90", "-y90"],
    ["y90", "x90"], ["y90", "-x90"], ["-y90", "x90"], ["-y90", "-x90"],
    ["x90"], ["-x90"], ["y90"], ["-y90"],
    ["-x90", "y90", "x90"], ["-x90", "-y90", "x90"],
    ["x180", "y90"], ["x180", "-y90"], ["y180", "x90"], ["y180", "-x90"],
    ["x90", "y90", "x90"], ["-x90", "y90", "-x90"],
]
PULSES_PER_CLIFFORD = sum(map(len, CLIFFORDS)) / 24


def compose(seq, g):
    U = I2.astype(complex)
    for k in seq:
        U = g[k] @ U
    return U


def avg_infidelity(U, V):
    """1 - F_avg between unitaries U (ideal) and V (actual), d = 2."""
    return 1 - (abs(np.trace(U.conj().T @ V)) ** 2 + 2) / 6


def r_clifford_coherent(eta):
    """Average-over-Cliffords infidelity added by an amplitude error eta (first-order RB prediction)."""
    g0, g1 = pulses(1.0), pulses(1.0 + eta)
    return float(np.mean([avg_infidelity(compose(c, g0), compose(c, g1)) for c in CLIFFORDS]))


def c_coefficient():
    return r_clifford_coherent(1e-3) / 1e-6


def single_pulse_errors(eta, phi):
    """Average error r and worst-case error eps_wc = sin(eps/2) for one pulse of nominal angle phi."""
    eps = eta * phi
    return (2 / 3) * np.sin(eps / 2) ** 2, np.abs(np.sin(eps / 2))


def clifford_worst_case(eta):
    """Largest worst-case error (sqrt of worst-case infidelity) over the 24 Cliffords and the mean over them."""
    g0, g1 = pulses(1.0), pulses(1.0 + eta)
    vals = []
    for c in CLIFFORDS:
        E = compose(c, g0).conj().T @ compose(c, g1)  # error unitary
        # rotation angle theta of E: |tr E| = 2 cos(theta/2); worst-case infidelity = sin^2(theta/2)
        cth = min(1.0, abs(np.trace(E)) / 2)
        vals.append(np.sqrt(1 - cth**2))
    return float(np.max(vals)), float(np.mean(vals))


# Error-amplification predictions (P1 from |0>)
def p1_x90_train(m, eta):
    return 0.5 * (1 + np.sin((1 + m) * np.pi * eta / 2))


def p1_x180_train(m, eta):
    return 0.5 * (1 + np.sin(np.pi * eta / 2 + m * np.pi * eta))


def p1_null(m, eta):
    return 0.5 * (1 + np.sin(np.pi * eta / 2)) * np.ones_like(np.asarray(m, float))


if __name__ == "__main__":
    print(f"pulses per Clifford = {PULSES_PER_CLIFFORD:.3f}")
    print(f"c = r_C / eta^2 = {c_coefficient():.3f}")
    for e in [5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2]:
        r180, wc180 = single_pulse_errors(e, np.pi)
        wcmax, wcmean = clifford_worst_case(e)
        print(f"eta={e:7.4f}  r_C(coh)={r_clifford_coherent(e):.2e}  r(pi)={r180:.2e}  eps_wc(pi)={wc180:.2e}  "
              f"eps_wc(Clifford max)={wcmax:.2e}")
