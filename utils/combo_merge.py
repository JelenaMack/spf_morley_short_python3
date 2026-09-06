# Import Python packages
import sys
import itertools as it

import numpy as np
from numba import njit, cuda

# Import local modules
sys.path.append('..')
from utils import int_to_bits


def _merge_combos(c_s, s_s, r_s, c_t, s_t, r_t):
    """Plain Python version, kept undecorated so it can be compiled for
    both the CPU (njit) and the GPU (cuda.jit device function)."""
    if c_s & c_t == 0 and s_s & s_t > 0 and r_s & r_t == 0:
        return c_s | c_t
    else:
        return 0


# `autojit` was removed from numba; `njit` is the direct replacement.
merge_combos = njit(cache=True)(_merge_combos)
merge_combos_gpu = cuda.jit(device=True)(_merge_combos)


@cuda.jit
def find_all_merge_combos_kernel(sources, targets, new_combos):
    startX, startY = cuda.grid(2)
    gridX, gridY = cuda.gridsize(2)

    for x in range(startX, sources.shape[0], gridX):
        for y in range(startY, targets.shape[0], gridY):
            new_combos[x, y] = merge_combos_gpu(
                sources[x, 0], sources[x, 1], sources[x, 2],
                targets[y, 0], targets[y, 1], targets[y, 2])


def _pad_combos(combos, no_gens):
    combos = [int_to_bits(int(c)) for c in combos]
    return [[0] * (no_gens - len(c)) + c for c in combos]


def cpu_find_combo_matches(sources, targets, no_gens):
    if len(sources) == 0 or len(targets) == 0:
        return []
    new_combos = {merge_combos(c_s, s_s, r_s, c_t, s_t, r_t)
                  for (c_s, s_s, r_s), (c_t, s_t, r_t)
                  in it.product(sources, targets)}
    new_combos.discard(0)
    return _pad_combos(new_combos, no_gens)


def problem_chunks(sources, targets, dtype, max_bytes=10000000):
    x, y = sources.shape[0], targets.shape[0]
    total_bytes = (x * y * np.dtype(dtype).itemsize
                   + sources.nbytes + targets.nbytes)
    # Python 3: `/` is float division and np.array_split needs an int.
    chunks = int(total_bytes // max_bytes) + 1
    if chunks > 1:
        print("Splitting problem into %d chunks" % chunks)
    return zip(it.repeat(sources), np.array_split(targets, chunks))


def gpu_find_combo_matches(sources, targets, no_gens):
    if len(sources) == 0 or len(targets) == 0:
        return []
    dtype = np.uint32
    sources = np.ascontiguousarray(sources, dtype=dtype)
    targets = np.ascontiguousarray(targets, dtype=dtype)
    new_combos = set()
    for i_sources, i_targets in problem_chunks(sources, targets, dtype):
        x, y = i_sources.shape[0], i_targets.shape[0]
        s_global_mem = cuda.to_device(i_sources)
        t_global_mem = cuda.to_device(i_targets)
        o_global_mem = cuda.device_array((x, y), dtype=dtype)
        blockdim = (16, 16)
        griddim = (min(-(-x // blockdim[0]), 65535),
                   min(-(-y // blockdim[1]), 65535))
        find_all_merge_combos_kernel[griddim, blockdim](s_global_mem,
                                                       t_global_mem,
                                                       o_global_mem)
        i_combos = o_global_mem.copy_to_host()
        new_combos |= set(np.unique(i_combos).tolist())
    new_combos.discard(0)
    return _pad_combos(new_combos, no_gens)
