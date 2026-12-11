"""Find representative connected 4-qubit chains on an IBM backend.

Just run this, no arguments, to get five qubit subsets from IBM Kingston.
Use --additional with repeated --exclude Q0,Q1,Q2,Q3 options to find new layouts.
Output is saved under layout_rankings/.
"""

import argparse
from itertools import combinations
from qiskit_ibm_runtime import QiskitRuntimeService
from datetime import datetime
from pathlib import Path


def parse_chain(text):
    try:
        chain = tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("chain must contain four comma-separated qubit IDs") from exc
    if len(chain) != 4 or len(set(chain)) != 4 or any(qubit < 0 for qubit in chain):
        raise argparse.ArgumentTypeError("chain must contain four distinct, nonnegative qubit IDs")
    return min(chain, tuple(reversed(chain)))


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


def select_additional_chains(ranked, exclusions):
    rankable_chains = {item["chain"] for item in ranked}
    unknown_exclusions = set(exclusions) - rankable_chains
    if unknown_exclusions:
        formatted = ", ".join(str(list(chain)) for chain in sorted(unknown_exclusions))
        raise ValueError(f"excluded chains are not rankable on this backend: {formatted}")

    remaining = [item for item in ranked if item["chain"] not in exclusions]
    if len(remaining) < 5:
        raise ValueError(
            f"need at least 5 rankable, non-excluded chains; found {len(remaining)}"
        )

    best = remaining[:2]
    middle_pool = remaining[2:]
    middle_start = max(0, min(len(middle_pool) // 2 - 1, len(middle_pool) - 3))
    return best + middle_pool[middle_start:middle_start + 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional", action="store_true",
                        help="find 2 best and 3 median-ranked chains after exclusions")
    parser.add_argument("--exclude", type=parse_chain, action="append", default=[],
                        metavar="Q0,Q1,Q2,Q3",
                        help="previously tested chain to skip; repeat for each chain")
    args = parser.parse_args()
    if args.additional and not args.exclude:
        parser.error("--additional requires at least one --exclude chain")
    if args.exclude and not args.additional:
        parser.error("--exclude can only be used with --additional")

    backend_name = "ibm_kingston"  # since this is probably what we're using, might as well
    backend = QiskitRuntimeService().backend(backend_name)

    ranked = rank_chains(backend)
    if not ranked:
        raise RuntimeError("No four-qubit chains with complete calibration data.")

    if args.additional:
        try:
            selected = select_additional_chains(ranked, set(args.exclude))
        except ValueError as exc:
            parser.error(str(exc))
        selection_reasons = (
            ["Best remaining candidate"] * 2
            + ["Middle-tier candidate (centered around median)"] * 3
        )
    else:
        # Select three best, one median, and one worst layout.
        indices = [0, 1, 2, len(ranked) // 2, len(ranked) - 1]
        selected = []
        for index in indices:
            item = ranked[index]
            if item["chain"] not in [x["chain"] for x in selected]:
                selected.append(item)
        selection_reasons = [
            "Best-calibrated candidate" if i < 3
            else "Poor-calibration comparison" if i == len(selected) - 1
            else "Middle-of-the-pack comparison"
            for i in range(len(selected))
        ]

    timestamp = datetime.now().astimezone()
    output_dir = Path("layout_rankings")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"layout_ranking_{timestamp.strftime('%Y%m%d_%H%M%S')}.txt"

    lines = [
        f"Four-Qubit Layout Ranking: {backend.name}",
        f"Generated: {timestamp.isoformat()}",
        f"Calibrated four-qubit chains found: {len(ranked)}",
        f"Selection mode: {'additional' if args.additional else 'default'}",
        "",
    ]
    if args.additional:
        lines.extend([
            f"Excluded chains: {len(set(args.exclude))}",
            "Excluded: " + "; ".join(str(list(chain)) for chain in sorted(set(args.exclude))),
            "",
        ])
    lines.extend(["SELECTED LAYOUTS", "=" * 60, ""])

    for i, item in enumerate(selected, 1):
        chain = list(item["chain"])
        reason = selection_reasons[i - 1]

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
