"""Find representative connected 4-qubit chains on an IBM backend.

Just run this, no arguments, to get five qubit subsets from IBM Kingston.
Change line 105 for a different backend. Output is saved under layout_rankings/.
"""

from itertools import combinations
from qiskit_ibm_runtime import QiskitRuntimeService
from datetime import datetime
from pathlib import Path


def get_readout_error(backend, qubit):
    try:
        prop = backend.target["measure"][(qubit,)]
        return prop.error if prop and prop.error is not None else float("nan")
    except (KeyError, TypeError):
        return float("nan")


def get_two_qubit_error(backend, a, b):
    """Return the calibrated error for the native 2-qubit gate on this edge."""
    target = backend.target

    # Heron r2 uses CZ. Fall back to other 2-qubit operations if necessary.
    names = ["cz"] if "cz" in target.operation_names else [
        name for name in target.operation_names
        if any(len(qargs) == 2 for qargs in target[name].keys())
    ]

    errors = []
    for name in names:
        try:
            for pair in ((a, b), (b, a)):
                prop = target[name].get(pair)
                if prop and prop.error is not None:
                    errors.append(prop.error)
        except (KeyError, TypeError, AttributeError):
            continue

    return min(errors) if errors else float("nan")


def find_chains(backend):
    """Find unique connected paths of exactly four physical qubits."""
    graph = {q: set() for q in range(backend.num_qubits)}

    for a, b in backend.coupling_map.get_edges():
        graph[a].add(b)
        graph[b].add(a)

    chains = set()

    def extend(path):
        if len(path) == 4:
            # A path and its reverse represent the same physical subset.
            forward = tuple(path)
            reverse = tuple(reversed(path))
            chains.add(min(forward, reverse))
            return

        for neighbor in graph[path[-1]]:
            if neighbor not in path:
                extend(path + [neighbor])

    for start in graph:
        extend([start])

    return sorted(chains)


def rank_chains(backend):
    ranked = []

    for chain in find_chains(backend):
        gate_errors = [
            get_two_qubit_error(backend, a, b)
            for a, b in zip(chain, chain[1:])
        ]
        readout_errors = [
            get_readout_error(backend, q) for q in chain
        ]

        # Skip layouts with missing calibration data.
        if any(e != e for e in gate_errors + readout_errors):
            continue

        # Approximate total error contribution for 3 entangling
        # operations and 4 measurements.
        score = sum(gate_errors) + sum(readout_errors)

        ranked.append({
            "chain": chain,
            "score": score,
            "gate_avg": sum(gate_errors) / len(gate_errors),
            "gate_max": max(gate_errors),
            "readout_avg": sum(readout_errors) / len(readout_errors),
            "readout_max": max(readout_errors),
        })

    return sorted(ranked, key=lambda item: item["score"])


def main():
    backend_name = "ibm_kingston"  # since this is probably what we're using, might as well
    backend = QiskitRuntimeService().backend(backend_name)

    ranked = rank_chains(backend)
    if not ranked:
        raise RuntimeError("No four-qubit chains with complete calibration data.")

    # Select three best, one median, and one worst layout.
    indices = [0, 1, 2, len(ranked) // 2, len(ranked) - 1]
    selected = []
    for index in indices:
        item = ranked[index]
        if item["chain"] not in [x["chain"] for x in selected]:
            selected.append(item)

    timestamp = datetime.now().astimezone()
    output_dir = Path("layout_rankings")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"layout_ranking_{timestamp.strftime('%Y%m%d_%H%M%S')}.txt"

    lines = [
        f"Four-Qubit Layout Ranking: {backend.name}",
        f"Generated: {timestamp.isoformat()}",
        f"Calibrated four-qubit chains found: {len(ranked)}",
        "",
        "SELECTED LAYOUTS",
        "=" * 60,
        "",
    ]

    for i, item in enumerate(selected, 1):
        chain = list(item["chain"])

        if i <= 3:
            reason = "Best-calibrated candidate"
        elif i == len(selected):
            reason = "Poor-calibration comparison"
        else:
            reason = "Middle-of-the-pack comparison"

        lines.extend([
            f"{i}. Layout: {chain}",
            f"   Reason: {reason}",
            f"   Combined error score: {item['score']:.4%}",
            f"   Mean 2Q gate error: {item['gate_avg']:.4%}",
            f"   Worst 2Q gate error: {item['gate_max']:.4%}",
            f"   Mean readout error: {item['readout_avg']:.4%}",
            f"   Worst readout error: {item['readout_max']:.4%}",
            "",
        ])

    lines.extend([
        "COMMAND-LINE ARGUMENTS",
        "=" * 60,
        "",
        f"--hardware --backend {backend.name} " +
        " ".join(f"--layout {','.join(map(str, item['chain']))}"
                 for item in selected),
        "",
        "NOTES",
        "=" * 60,
        "Layouts are linear chains, listed in logical-qubit order.",
        "Error score is the sum of three 2Q gate errors and four readout errors.",
        "Calibration data reflects the backend properties available when this",
        "script was executed. It may change before hardware submission.",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(selected)} layouts to {output_path}")


if __name__ == "__main__":
    main()
