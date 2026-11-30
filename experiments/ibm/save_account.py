"""Save your IBM Quantum Platform credentials on this computer (run once, by each person who uses IBM).

    python experiments/ibm/save_account.py

The API key is typed at a hidden prompt, so it does not end up in the shell history or in this
repository. Qiskit stores it in your user folder (~/.qiskit/qiskit-ibm.json), outside the project.
Never commit the key or paste it in a notebook.

At the end the script lists the processors your account can use. Listing them uses no QPU time.
"""

import sys
from getpass import getpass

from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime.accounts.exceptions import InvalidAccountError
from qiskit_ibm_runtime.exceptions import IBMInputValueError

# On Windows, Ctrl+V does not paste into a hidden prompt (it types an invisible control character):
# paste with a right click instead. Control characters and spaces are removed here anyway.
raw = getpass("IBM Quantum API key (hidden; paste with a RIGHT CLICK, then Enter): ")
token = "".join(ch for ch in raw if ch.isprintable() and not ch.isspace())
print(f"Key received: {len(token)} characters"
      + (f" ({len(raw) - len(token)} invisible characters removed)" if len(raw) != len(token) else ""))
if len(token) < 20:
    sys.exit("This does not look like a full API key: paste it again with a right click.")
instance = input("Instance CRN (press Enter to let Qiskit choose your instance): ").strip() or None

try:
    service = QiskitRuntimeService(token=token, instance=instance, channel="ibm_quantum_platform")
except InvalidAccountError:
    sys.exit("IBM rejected this key, nothing was saved. Check that it is an API key created on "
             "quantum.cloud.ibm.com (not a deleted or old one) and paste it again.")
except IBMInputValueError:
    sys.exit("The key is valid, but no instance was found, nothing was saved. Create an instance with the "
             "free Open Plan on quantum.cloud.ibm.com (Instances), copy its CRN and paste it at the "
             "'Instance CRN' prompt.")

QiskitRuntimeService.save_account(token=token, instance=instance, channel="ibm_quantum_platform",
                                  set_as_default=True, overwrite=True)
print("Key accepted by IBM and saved.")

for b in service.backends(operational=True, simulator=False):
    status = b.status()
    print(f"  {b.name:20s} {b.num_qubits:4d} qubits   jobs in queue: {status.pending_jobs}")
