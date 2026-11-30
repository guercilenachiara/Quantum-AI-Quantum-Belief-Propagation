"""Run the equality-node experiment on a real IBM processor (uses QPU time of the saved account).

    python experiments/ibm/run_real.py                      # dry run: compile and print, submit nothing
    python experiments/ibm/run_real.py --submit             # submit ONE job and save the results
    python experiments/ibm/run_real.py --backend ibm_fez --submit

The account must have been saved first with experiments/ibm/save_account.py. The results (counts, job id,
calibration of the device at run time, layouts) go to results/<backend>_<date>.json and are analysed
in notebooks/07_ibm_hardware.ipynb, which never submits jobs itself.
"""

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from qiskit_ibm_runtime import QiskitRuntimeService  # noqa: E402

from qbp.hardware import EXPERIMENT, build_experiment, run_sampler, two_qubit_error  # noqa: E402

SHOTS = CAL_SHOTS = 20_000           # the Runtime Sampler needs the same number of shots in every circuit

# Second run on ibm_kingston: the plain circuits of the first run used qubit 107, whose read-out failed
# during the job. Here plain and amplified circuits start on the SAME qubits (those of the amplified
# circuits in the first run), and the plain circuits are repeated on the old qubits to check qubit 107.
GOOD = [136, 124, 144, 123, 122, 143]
OLD = [109, 105, 107, 108, 117, 106]


def same_qubits_plan(backend):
    """The second run's plan. Its work qubit was the neighbour of GOOD with the LOWEST INDEX (121), which
    turned out to be a bad qubit (T1 about 26 us, CZ errors 2-11%): kept as it was run, for the record."""
    edges = backend.coupling_map.get_edges()
    work = min(b for a, b in edges if a in GOOD and b not in GOOD)
    return [("normal", 0, False, GOOD), ("normal", 1, True, GOOD + [work]),
            ("outlier", 0, False, GOOD), ("outlier", 1, True, GOOD + [work]),
            ("normal", 0, False, OLD), ("outlier", 0, False, OLD)]


def best_work_qubit(backend, region):
    """Neighbour of `region` with the smallest CZ error to it (the read-out of the work qubit is not used)."""
    best = {}
    for (a, b), props in backend.target["cz"].items():
        if props is None or props.error is None:
            continue
        for inside, outside in ((a, b), (b, a)):
            if inside in region and outside not in region:
                best[outside] = min(best.get(outside, 1.0), props.error)
    return min(best, key=best.get)


def paired_plan(backend):
    """Third run: plain and amplified circuits on the same data qubits (GOOD), in the same job, with the
    work qubit chosen by its CZ error."""
    work = best_work_qubit(backend, GOOD)
    return [("normal", 0, False, GOOD), ("normal", 1, True, GOOD + [work]),
            ("outlier", 0, False, GOOD), ("outlier", 1, True, GOOD + [work])]


PLANS = {"main": lambda backend: EXPERIMENT, "same_qubits": same_qubits_plan, "paired": paired_plan}

parser = argparse.ArgumentParser()
parser.add_argument("--backend", default="ibm_kingston")
parser.add_argument("--plan", default="main", choices=sorted(PLANS))
parser.add_argument("--submit", action="store_true", help="really submit the job (uses QPU time)")
args = parser.parse_args()

service = QiskitRuntimeService()
backend = service.backend(args.backend)
e2, ro = two_qubit_error(backend)
status = backend.status()
print(f"{backend.name}: {backend.num_qubits} qubits, median CZ error {e2:.2e}, median read-out error {ro:.2e}, "
      f"jobs in queue {status.pending_jobs}")

runs, cal, phys = build_experiment(backend, plan=PLANS[args.plan](backend))
shots = [SHOTS] * len(runs) + [CAL_SHOTS] * len(cal)
print(f"{'case':8s} {'k':>2s} {'work':>5s} {'CZ':>5s} {'depth':>6s}  measured qubits")
for r in runs:
    print(f"{r['case']:8s} {r['k']:2d} {str(r['work']):>5s} {r['two_qubit']:5d} {r['depth']:6d}  {r['measured']}")
print(f"+ 2 read-out calibration circuits on {len(phys)} qubits")
print(f"total: {len(shots)} circuits, {sum(shots):,} shots")

if not args.submit:
    print("\nDry run: nothing submitted. Add --submit to run on the processor.")
    sys.exit(0)

print("\nSubmitting...")
counts, job = run_sampler([r["circuit"] for r in runs] + cal, backend, shots)
usage = job.usage() if hasattr(job, "usage") else None
out = {
    "backend": backend.name, "plan": args.plan, "job_id": job.job_id(), "date": dt.datetime.now().isoformat(timespec="seconds"),
    "median_cz_error": e2, "median_readout_error": ro, "qpu_seconds": usage,
    "runs": [{k: v for k, v in r.items() if k != "circuit"} | {"shots": SHOTS, "counts": c}
             for r, c in zip(runs, counts)],
    "calibration": {"qubits": phys, "shots": CAL_SHOTS, "counts0": counts[-2], "counts1": counts[-1]},
}
root = os.path.join(os.path.dirname(__file__), "..", "..", "results")
suffix = "" if args.plan == "main" else f"_{args.plan}"
path = os.path.join(root, f"{backend.name}_{dt.date.today().isoformat()}{suffix}.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print(f"job {job.job_id()} done, QPU time {usage} s; saved {os.path.normpath(path)}")
