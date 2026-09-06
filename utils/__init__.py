# Re-export the helpers so `from utils import <name>` keeps working.
# Python 2 resolved that via implicit relative imports; Python 3 does not,
# so the package has to expose the names explicitly.

from .utils import (enablePrint, disablePrint, init_worker, flatten,
                    bitwise_or, bitwise_xor, bitwise_and, select, drop,
                    bits_to_int, int_to_bits, powerset)

from .stab_utils import (binary_to_pauli, pauli_to_binary, binary_to_phase,
                         hadamard, phase_gate, bitflip, qubit_gate, cz,
                         pauli_multiply_phase, to_pauli, multiply_all_stabs,
                         stab_multiply, is_trivial_partition,
                         is_non_trivial_stab_pair, commute, anticommute,
                         weight, trace, compatible)

# combo_merge is deliberately NOT imported here: it pulls in numba/CUDA,
# which would make `import utils` slow and fail on machines without a GPU.
