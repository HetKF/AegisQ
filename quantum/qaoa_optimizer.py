"""
qaoa_optimizer.py
─────────────────
Quantum portfolio optimizer for AegisQ.

Uses QAOA (Quantum Approximate Optimization Algorithm) via Qiskit
to find the optimal combination of stocks to hold.

How it works:
  1. Load risk-adjusted scores from portfolio_model.py
  2. Convert to a QUBO cost matrix
  3. Build a quantum circuit using QAOA
  4. Run on a local quantum simulator (Qiskit Aer)
  5. Read the best "bit string" result → which stocks to include
  6. Convert to portfolio weights (equal weight among selected stocks)
  7. Save results to data/cleaned/portfolio_weights.json
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import json
import numpy as np
from pathlib import Path

# ── Qiskit imports ─────────────────────────────────────────────────────────
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms.optimizers import COBYLA
from qiskit.quantum_info import SparsePauliOp

# ── Our classical helper ────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quantum.portfolio_model import compute_risk_adjusted_scores, build_cost_matrix

# ── Output path ─────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent.parent
OUTPUT_PATH  = ROOT / "data" / "cleaned" / "portfolio_weights.json"


# ═══════════════════════════════════════════════════════════════════════════
# 1. CONVERT QUBO MATRIX → QUANTUM OPERATOR (ISING HAMILTONIAN)
# ═══════════════════════════════════════════════════════════════════════════

def qubo_to_ising(Q: np.ndarray) -> SparsePauliOp:
    """
    Converts a QUBO (classical optimization matrix) into an Ising Hamiltonian
    (the quantum version QAOA can process).

    Background:
        Classical optimization works with 0/1 binary variables.
        Quantum circuits work with +1/-1 spin variables (Pauli Z operators).
        This function translates between the two worlds.

    Args:
        Q: Square numpy matrix of size (n × n)

    Returns:
        SparsePauliOp: The quantum cost operator QAOA will minimize
    """
    n = Q.shape[0]
    pauli_list = []    # Will hold (Pauli string, coefficient) pairs

    # ── Diagonal terms (single qubit) ─────────────────────────────────────
    # QUBO variable x_i ∈ {0,1} maps to (1 - Z_i) / 2 in quantum terms
    for i in range(n):
        if Q[i][i] != 0:
            # Contribution to the identity part (constant offset — ignored)
            coeff_z = -Q[i][i] / 2.0

            # Build the Pauli string: all I except position i which is Z
            pauli_str = ["I"] * n
            pauli_str[i] = "Z"
            pauli_list.append(("".join(reversed(pauli_str)), coeff_z))

    # ── Off-diagonal terms (two qubit interactions) ────────────────────────
    for i in range(n):
        for j in range(i + 1, n):
            if Q[i][j] != 0:
                coeff_zz = Q[i][j] / 4.0

                # Build Pauli string: Z at position i and j, I elsewhere
                pauli_str = ["I"] * n
                pauli_str[i] = "Z"
                pauli_str[j] = "Z"
                pauli_list.append(("".join(reversed(pauli_str)), coeff_zz))

    if not pauli_list:
        # Safety fallback: identity operator if no terms
        pauli_list = [("I" * n, 0.0)]

    return SparsePauliOp.from_list(pauli_list)


# ═══════════════════════════════════════════════════════════════════════════
# 2. RUN QAOA ON THE SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════

def run_qaoa(cost_operator: SparsePauliOp, n_qubits: int, reps: int = 2) -> str:
    """
    Runs the QAOA algorithm on a local quantum simulator.

    Args:
        cost_operator: The Ising Hamiltonian (quantum cost function)
        n_qubits:      Number of qubits = number of stocks
        reps:          QAOA depth (more reps = better result, slower run)
                       reps=2 is a good balance for ≤8 stocks

    Returns:
        best_bitstring: e.g. "1101011" — 1 means include that stock
    """
    print(f"  ⚛  Building QAOA circuit ({n_qubits} qubits, depth p={reps})...")

    # ── Build the QAOA ansatz circuit ──────────────────────────────────────
    # The ansatz is a parameterized quantum circuit that QAOA will optimize
    qaoa_circuit = QAOAAnsatz(cost_operator, reps=reps)
    qaoa_circuit.measure_all()   # add measurement at the end

    # ── Set up the classical optimizer ────────────────────────────────────
    # COBYLA adjusts the quantum circuit's angles to minimize cost
    optimizer = COBYLA(maxiter=150)

    # ── Random starting angles ─────────────────────────────────────────────
    # gamma (γ) and beta (β) are the two sets of angles QAOA needs
    # 2 parameters per rep (one gamma, one beta)
    n_params  = 2 * reps
    init_params = np.random.uniform(0, np.pi, n_params)

    # ── Quantum sampler (simulator) ────────────────────────────────────────
    sampler = StatevectorSampler()

    # ── Track the best result across optimization iterations ───────────────
    best_cost      = float("inf")
    best_bitstring = "1" * n_qubits   # fallback: include everything

    def objective(params):
        """
        Called by COBYLA at each iteration.
        Runs the quantum circuit with given params and returns the cost.
        """
        nonlocal best_cost, best_bitstring

        # Bind parameters to the circuit
        bound_circuit = qaoa_circuit.assign_parameters(params)

        # Run on the simulator
        job    = sampler.run([bound_circuit], shots=512)
        result = job.result()

        # Extract measurement counts
        pub_result = result[0]
        counts     = pub_result.data.meas.get_counts()

        # Evaluate cost for each measured bitstring
        for bitstring, count in counts.items():
            cost = evaluate_cost(bitstring, cost_operator, n_qubits)
            if cost < best_cost:
                best_cost      = cost
                best_bitstring = bitstring

        # Return average cost (what COBYLA minimizes)
        total_shots = sum(counts.values())
        avg_cost = sum(
            evaluate_cost(bs, cost_operator, n_qubits) * cnt / total_shots
            for bs, cnt in counts.items()
        )
        return avg_cost

    print("  🔄 Running classical optimizer (COBYLA)...")
    optimizer.minimize(objective, x0=init_params)

    print(f"  ✅ Best bitstring found: {best_bitstring}  (cost={best_cost:.4f})")
    return best_bitstring


def evaluate_cost(bitstring: str, operator: SparsePauliOp, n_qubits: int) -> float:
    """
    Computes the cost of a given portfolio selection (bitstring).

    Args:
        bitstring: e.g. "1101011" — each character is a stock (1=include, 0=skip)
        operator:  The Ising Hamiltonian
        n_qubits:  Number of stocks

    Returns:
        cost: float — lower is better
    """
    # Convert bitstring to +1/-1 spin values (quantum convention)
    spins = np.array([1 - 2 * int(b) for b in bitstring], dtype=float)

    cost = 0.0
    for pauli, coeff in zip(operator.paulis, operator.coeffs):
        pauli_str = pauli.to_label()   # e.g. "IZIZI"
        term = float(np.real(coeff))
        for i, char in enumerate(reversed(pauli_str)):
            if char == "Z":
                term *= spins[i]
        cost += term

    return cost


# ═══════════════════════════════════════════════════════════════════════════
# 3. CONVERT BITSTRING → PORTFOLIO WEIGHTS
# ═══════════════════════════════════════════════════════════════════════════

def bitstring_to_weights(bitstring: str, tickers: list, scores: "pd.Series") -> dict:
    """
    Converts a QAOA result bitstring into actual portfolio allocation percentages.

    Strategy: score-weighted allocation among selected stocks.
    If QAOA picks AAPL (score 0.9) and MSFT (score 0.6):
        AAPL gets 0.9 / (0.9 + 0.6) = 60%
        MSFT gets 0.6 / (0.9 + 0.6) = 40%

    Args:
        bitstring: QAOA output, e.g. "1101011"
        tickers:   List of stock symbols in the same order as qubits
        scores:    Risk-adjusted scores (pandas Series)

    Returns:
        dict: { "AAPL": 0.284, "MSFT": 0.241, ... }
    """
    selected = []
    for i, bit in enumerate(bitstring):
        if bit == "1":
            selected.append((tickers[i], scores.iloc[i]))

    if not selected:
        # Edge case: QAOA excluded everything → equal weights
        print("  ⚠  Warning: No stocks selected. Using equal weights.")
        n = len(tickers)
        return {t: round(1.0 / n, 4) for t in tickers}

    # Score-weighted allocation
    total_score = sum(s for _, s in selected)
    weights = {}
    for ticker in tickers:
        # Find if this ticker was selected
        match = next((s for t, s in selected if t == ticker), None)
        if match is not None and total_score > 0:
            weights[ticker] = round(match / total_score, 4)
        else:
            weights[ticker] = 0.0

    return weights


# ═══════════════════════════════════════════════════════════════════════════
# 4. MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def optimize_portfolio() -> dict:
    """
    Full pipeline:
      1. Load and score stocks
      2. Build QUBO matrix
      3. Convert to quantum operator
      4. Run QAOA
      5. Convert result to weights
      6. Save and return

    Returns:
        dict: portfolio weights + metadata
    """
    print("\n" + "═" * 55)
    print("   AegisQ — Quantum Portfolio Optimizer (QAOA)")
    print("═" * 55)

    # ── Step 1: Load risk-adjusted scores ─────────────────────────────────
    print("\n📊 Loading stock + news data...")
    scores_df = compute_risk_adjusted_scores()
    tickers   = scores_df["ticker"].tolist()
    scores    = scores_df["score"]
    n         = len(tickers)

    print(f"\n   Stocks: {', '.join(tickers)}")
    print(f"   Count:  {n} stocks → {n} qubits\n")

    # Show pre-quantum scores
    print("   Risk-Adjusted Scores (pre-quantum):")
    for _, row in scores_df.iterrows():
        bar = "█" * int(row["score"] * 20)
        print(f"   {row['ticker']:<6} {row['score']:.3f}  {bar}")

    # ── Step 2: Build QUBO cost matrix ────────────────────────────────────
    print("\n⚙  Building QUBO cost matrix...")
    Q = build_cost_matrix(scores)

    # ── Step 3: Convert QUBO → Ising Hamiltonian ──────────────────────────
    print("⚙  Converting to Ising Hamiltonian (quantum cost operator)...")
    cost_op = qubo_to_ising(Q)

    # ── Step 4: Run QAOA ──────────────────────────────────────────────────
    print("\n⚛  Starting QAOA optimization...")
    best_bits = run_qaoa(cost_op, n_qubits=n, reps=2)

    # ── Step 5: Convert to weights ────────────────────────────────────────
    print("\n📐 Computing portfolio weights...")
    weights = bitstring_to_weights(best_bits, tickers, scores)

    # ── Step 6: Display results ───────────────────────────────────────────
    print("\n" + "═" * 55)
    print("   QAOA Result — Optimal Portfolio Allocation")
    print("═" * 55)

    for ticker, weight in sorted(weights.items(), key=lambda x: -x[1]):
        pct = weight * 100
        bar = "█" * int(pct / 2)
        status = "✓ INCLUDED" if weight > 0 else "✗ excluded"
        print(f"   {ticker:<6} {pct:5.1f}%  {bar:<25} {status}")

    selected_count = sum(1 for w in weights.values() if w > 0)
    print(f"\n   Stocks selected: {selected_count} / {n}")
    print(f"   Best bitstring:  {best_bits}")

    # ── Step 7: Save to JSON ──────────────────────────────────────────────
    output = {
        "tickers":     tickers,
        "weights":     weights,
        "best_bits":   best_bits,
        "scores":      scores_df["score"].round(4).tolist(),
        "news_risk":   scores_df["news_risk"].round(4).tolist(),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Saved to: {OUTPUT_PATH}")
    print("\n✅ Quantum optimization complete!\n")

    return output


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    optimize_portfolio()