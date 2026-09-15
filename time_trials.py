# Import Python packages
import sys
import csv
import json
import types
import random
import signal
import threading
import numpy as np
import itertools as it
import multiprocessing as mp
from tqdm import tqdm, trange
from time import time, sleep
from contextlib import contextmanager
# Import local modules
sys.path.append('..')
from utils.utils import enablePrint, disablePrint, init_worker

# Cross-platform timeout: thread interrupt fallback where SIGALRM is absent.
try:
    import _thread as _thr          # py3
except ImportError:
    import thread as _thr            # py2

# Lazy range for sampling over potentially huge integer ranges (2**L loss
# patterns): Python 3's range() is already lazy; Python 2's range() is not
# and would eagerly build the whole list before random.sample even runs, so
# use xrange there instead. Only used where the bound can get large -- see
# sample_unique_loss_patterns.
try:
    _lazy_range = xrange            # py2
except NameError:
    _lazy_range = range             # py3

# --- Let this import cleanly even without numba installed (only the CPU path is
#     used). utils/combo_merge.py does `from numba import cuda, autojit` at
#     import time; stub it if numba is absent. Harmless if numba IS present.
try:
    import numba  # noqa
except Exception:
    _nb = types.ModuleType('numba')

    def _autojit(func=None, *a, **k):
        if func is None:
            return lambda g: g
        return func

    class _Cuda(object):
        def jit(self, *a, **k):
            if a and callable(a[0]):
                return a[0]
            return lambda f: f

        def __getattr__(self, name):
            return lambda *a, **k: None

    _nb.autojit = _autojit
    _nb.cuda = _Cuda()
    sys.modules['numba'] = _nb

# All the readymade channels (was: only RandomGNMGraphChannel)
from channels.random_graphs import (RandomGNMGraphChannel,
                                     RandomGNPGraphChannel)
from channels.crazy_graph import CrazyGraphChannel
from channels.square_lattice import SquareLatticeChannel
from channels.hex_lattice import HexagonalLatticeChannel
from channels.tri_lattice import TriangularLatticeChannel
from channels.tree_to_tree import TreeToTreeChannel

# Name -> class lookup, so a params dict can reference a channel by a plain
# (JSON-serialisable) string instead of the class object itself.
CHANNEL_REGISTRY = {
    'CrazyGraphChannel': CrazyGraphChannel,
    'SquareLatticeChannel': SquareLatticeChannel,
    'HexagonalLatticeChannel': HexagonalLatticeChannel,
    'TriangularLatticeChannel': TriangularLatticeChannel,
    'TreeToTreeChannel': TreeToTreeChannel,
    'RandomGNPGraphChannel': RandomGNPGraphChannel,
    'RandomGNMGraphChannel': RandomGNMGraphChannel,
}

# Seconds allowed for a single channel CONSTRUCTION; None disables the cap.
# Use workers=1 (the default in the over_n drivers) when this is set.
BUILD_TIMEOUT = 600

# Seconds allowed for a single get_mnt_patterns call -- i.e. the search that
# builds the list of valid (X,Z) measurement-pattern pairs, referred to
# throughout this file as "XZ list creation" (get_mnt_patterns is the
# actual Channel class method name in the library -- that call itself is
# unchanged, only this file's own naming around timing it). None disables
# the cap. Checked per call, so with xz_reps > 1 a slow instance can time
# out on any one of the repeats.
XZ_LIST_CREATION_TIMEOUT = None


def _fmt_t(t):
    """ Formats a duration in seconds for print labels ('nan' if NaN). """
    return 'nan' if t != t else '%.4gs' % t


class Timeout(Exception):
    pass


@contextmanager
def time_limit(seconds):
    """Abort the enclosed block after `seconds`. SIGALRM on Unix; on Windows
    (no SIGALRM) a timer that interrupts the main thread. Raises Timeout on
    expiry. Falsy seconds -> no limit."""
    if not seconds or seconds <= 0:
        yield
        return

    if hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer'):
        def _handler(signum, frame):
            raise Timeout()
        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    else:
        state = {'fired': False, 'done': False}

        def _fire():
            if not state['done']:
                state['fired'] = True
                _thr.interrupt_main()
        timer = threading.Timer(seconds, _fire)
        timer.start()
        try:
            try:
                yield
            finally:
                state['done'] = True
                timer.cancel()
        except KeyboardInterrupt:
            if state['fired']:
                raise Timeout()
            raise


def export_dataset(data, filename, header):
    """ Exports dataset to CSV file with given header. Was 'wb' only, which
        is Python-2-only for the csv module and raises under Python 3
        (bytes vs str); opens in the mode each interpreter needs. """
    # filename = "time_data/"+filename
    mode = 'wb' if sys.version_info[0] < 3 else 'w'
    kwargs = {} if sys.version_info[0] < 3 else {'newline': ''}
    with open(filename, mode, **kwargs) as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows([header])
        writer.writerows(data)


def export_params(params, filename):
    """ Saves a params dict (see run_from_params) to a JSON file, so a run's
        full configuration is recorded alongside its output CSVs. Every
        value in params is expected to already be a plain, JSON-serialisable
        type (str, int, float, bool, None, or nested list/dict of those) --
        see run_from_params / CHANNEL_REGISTRY for how channel classes and
        per-n kwargs are kept in that form rather than as live objects. """
    with open(filename, 'w') as f:
        json.dump(params, f, indent=2, sort_keys=True)


# ============================================================================
# Low-level building blocks: build a channel ONCE, and time get_mnt_patterns
# on an already-built instance any number of times. Kept separate so a psi
# can be built once and reused across several timing passes (all-pairs,
# minimal-pair-under-loss, etc.) instead of rebuilt for each.
# ============================================================================
def build_channel_with_timeout(channel, kwargs):
    """ Constructs channel(**kwargs), capped by BUILD_TIMEOUT.
        Returns (psi, build_t) on success, or (None, nan) on timeout. """
    disablePrint()
    try:
        start_t = time()
        try:
            with time_limit(BUILD_TIMEOUT):
                psi = channel(**kwargs)
        except Timeout:
            return None, float('nan')
        build_t = time() - start_t
    finally:
        enablePrint()
    return psi, build_t


def time_xz_list_creation(psi, max_weight=0, reps=1):
    """ Times psi.get_mnt_patterns(max_weight) `reps` times on the SAME
        already-built psi -- no reconstruction between calls. get_mnt_patterns
        is the Channel class's own method name (library API, unchanged here);
        this file calls what it times "XZ list creation" throughout, since
        that's what the search actually builds: the list of valid (X,Z)
        measurement-pattern pairs. Use `reps` > 1 to average out
        call-to-call timing noise on a single instance; this is independent
        of mc_reps, which resamples the RANDOMNESS of the channel
        construction itself by rebuilding.

        Each individual call is capped by XZ_LIST_CREATION_TIMEOUT (the
        module-level global, same pattern as BUILD_TIMEOUT for construction;
        None disables the cap). If a call overruns, the rep loop stops
        there -- further reps are not attempted -- and 'timed_out' is set;
        'reps' and 'times' then reflect only the completed calls, mean/std
        are over those (nan if none completed), and 'patterns'/'key' come
        from the last completed call (None if the very first call timed out).

        Returns a dict: times (list of completed call durations), mean,
        std, reps (completed count), attempts (completed + the timed-out
        one, if any), timed_out (bool), n_patterns (from the last completed
        call), patterns and key (from the last completed call, for reuse
        e.g. finding the minimal-support pair without another call). """
    disablePrint()
    try:
        ts = []
        pats, key = None, None
        timed_out = False
        attempts = 0
        for _ in range(reps):
            attempts += 1
            start_t = time()
            try:
                with time_limit(XZ_LIST_CREATION_TIMEOUT):
                    pats, key = psi.get_mnt_patterns(max_weight=max_weight)
            except Timeout:
                timed_out = True
                break
            ts.append(time() - start_t)
    finally:
        enablePrint()
    return {
        'times': ts,
        'mean': float(np.mean(ts)) if ts else float('nan'),
        'std': float(np.std(ts)) if ts else float('nan'),
        'reps': len(ts),
        'attempts': attempts,
        'timed_out': timed_out,
        'n_patterns': len(pats) if pats else 0,
        'patterns': pats,
        'key': key,
    }


def build_and_xz_time_trials_over_n(channel, n_values, kwargs_from_n,
                                    xz_reps=1, max_weight=0, filename=None):
    """ For each n: builds ONE channel instance (capped by BUILD_TIMEOUT),
        then times XZ list creation on that same instance (capped by
        XZ_LIST_CREATION_TIMEOUT, repeated xz_reps times -- see
        time_xz_list_creation). Prints one labeled line per n and writes
        BOTH the build time and the XZ-list-creation time into ONE row of
        ONE CSV (previously these were split across a build-time file and
        a separate all-pairs-time-plus-metadata file).

        Returns (psis, data): psis is {n: psi} (None for any n whose build
        timed out), meant to be handed to minimal_pair_time_trials_over_n
        afterwards via its `psis=` argument so the same instances are
        reused rather than rebuilt.

        CSV columns: n, build_t, build_timed_out, XZ_list_creation_time_av,
        XZ_list_creation_time_std, xz_reps_requested, xz_reps_done,
        n_xz_timeouts. build_timed_out True means construction hit
        BUILD_TIMEOUT, in which case the XZ_list_creation columns are NaN
        (there's no instance to time). n_xz_timeouts counts individual XZ
        list creation reps that hit XZ_LIST_CREATION_TIMEOUT (see
        time_xz_list_creation for how that differs from a genuinely empty
        result). """
    psis = {}
    data = []
    for n in n_values:
        psi, build_t = build_channel_with_timeout(channel, kwargs_from_n(n))
        psis[n] = psi
        build_timed_out = psi is None

        if psi is None:
            xz_t_av, xz_t_std = float('nan'), float('nan')
            xz_reps_done, n_xz_timeouts = 0, 0
        else:
            xz_info = time_xz_list_creation(psi, max_weight=max_weight,
                                            reps=xz_reps)
            xz_t_av, xz_t_std = xz_info['mean'], xz_info['std']
            xz_reps_done = xz_info['reps']
            n_xz_timeouts = int(xz_info['timed_out'])

        datum = [n, build_t, build_timed_out, xz_t_av, xz_t_std, xz_reps,
                xz_reps_done, n_xz_timeouts]
        data.append(datum)
        print('n=%d: build_t=%s%s, XZ_list_creation_time=%s (+/- %s)%s'
             % (n, _fmt_t(build_t), ' [BUILD TIMED OUT]' if build_timed_out
                else '', _fmt_t(xz_t_av), _fmt_t(xz_t_std),
                ' [%d/%d XZ reps timed out]' % (n_xz_timeouts, xz_reps)
                if n_xz_timeouts else ''))
    if filename:
        export_dataset(data, filename,
                       ['n', 'stabiliser_build_t', 'stabiliser_build_timed_out',
                        'XZ_list_creation_time_av',
                        'XZ_list_creation_time_std', 'xz_reps_requested',
                        'xz_reps_done', 'n_xz_timeouts'])
    return psis, data


def time_channel_simulation(params):
    """
        Times the generation of a channel with kwargs and the finding of
        measurement patterns. Construction is capped by BUILD_TIMEOUT; on
        overrun returns (nan, nan, 0, False).
        params = (channel, kwargs, max_weight, xz_reps). xz_reps times
        get_mnt_patterns `xz_reps` times on the one built instance (see
        time_xz_list_creation, which also enforces XZ_LIST_CREATION_TIMEOUT
        per call) and returns their mean.
    """
    channel, kwargs, max_weight, xz_reps = params
    psi, build_t = build_channel_with_timeout(channel, kwargs)
    if psi is None:
        return float('nan'), float('nan'), 0, False
    xz_info = time_xz_list_creation(psi, max_weight=max_weight, reps=xz_reps)
    return build_t, xz_info['mean'], xz_info['reps'], xz_info['timed_out']


def channel_build_time_trial_mc(channel, kwargs, mc_reps, max_weight=0,
                                workers=1, xz_reps=1):
    """ Gets average build time and average XZ-list-creation time for
        channel with given args. mc_reps: number of independently REBUILT
        instances (needed to average over randomness in construction, e.g.
        random graphs). xz_reps: number of times XZ list creation is timed
        on EACH of those built instances, with no rebuild in between (each
        call capped by XZ_LIST_CREATION_TIMEOUT). Total XZ-list-creation
        calls performed = mc_reps * xz_reps (fewer if a build times out, or
        a call itself does). Returns (stats, meta). """
    params = channel, kwargs, max_weight, xz_reps
    if workers > 1:
        pool = mp.Pool(processes=workers, initializer=init_worker)
        results = pool.map(time_channel_simulation, [params] * mc_reps)
        pool.close()
    else:
        results = [time_channel_simulation(params) for _ in range(mc_reps)]
    build_ts, xz_ts, xz_reps_done, xz_timed_out = zip(*results)
    stats = [np.mean(build_ts), np.std(build_ts),
             np.mean(xz_ts), np.std(xz_ts)]
    meta = {
        'mc_reps': mc_reps,
        'xz_reps': xz_reps,
        'total_xz_calls': int(sum(xz_reps_done)),
        'n_build_timeouts': int(np.sum(np.isnan(build_ts))),
        'n_xz_timeouts': int(sum(xz_timed_out)),
    }
    return stats, meta


# ============================================================================
# Generic drivers that work for ANY channel family via a kwargs_from_n map
# ============================================================================
def qubit_index_map(psi):
    """ Maps every one of psi's qubits to a canonical 0-based integer index,
        in the order psi.qubits enumerates them: {native_label: index}.
        This file does not have visibility into the channel classes'
        internals, so whether psi.qubits elements are already plain
        integers 0..N-1, or something else (graph-node objects, tuples,
        etc.), is not verified here. Loss patterns are stored using these
        canonical indices (see sample_unique_loss_patterns /
        save_loss_patterns) rather than the native labels, which is a
        no-op if the native labels already were 0..N-1 integers in order,
        and a normalisation to that form otherwise. If psi.qubits is
        something whose iteration order is not stable from run to run
        (e.g. a plain set on an interpreter with hash randomisation), the
        index<->native mapping can differ between runs; the saved
        '<file>_qubit_index_map.csv' records the mapping actually used for
        a given file, so results stay traceable either way. """
    return {q: i for i, q in enumerate(psi.qubits)}


    """ Maps every one of psi's qubits to a canonical 0-based integer index,
        in the order psi.qubits enumerates them: {native_label: index}.
        This file does not have visibility into the channel classes'
        internals, so whether psi.qubits elements are already plain
        integers 0..N-1, or something else (graph-node objects, tuples,
        etc.), is not verified here. Loss patterns are stored using these
        canonical indices (see sample_unique_loss_patterns /
        save_loss_patterns) rather than the native labels, which is a
        no-op if the native labels already were 0..N-1 integers in order,
        and a normalisation to that form otherwise. If psi.qubits is
        something whose iteration order is not stable from run to run
        (e.g. a plain set on an interpreter with hash randomisation), the
        index<->native mapping can differ between runs; the saved
        '<file>_qubit_index_map.csv' records the mapping actually used for
        a given file, so results stay traceable either way. """
    return {q: i for i, q in enumerate(psi.qubits)}


def sample_unique_loss_patterns(psi, input_qubit, n_patterns, seed=0):
    """ Draws up to n_patterns UNIQUE loss patterns -- subsets of the
        losable qubits -- uniformly at random, with no per-qubit
        probability weighting (replaces the earlier independent-Bernoulli
        sampling). The input qubit and every qubit in psi.outputs are
        excluded from `losable` and so can never appear in a returned
        pattern.

        Uniqueness is exact: with L = number of losable qubits, each
        possible loss pattern corresponds to one integer bitmask in
        range(2**L), and n_patterns DISTINCT bitmasks are drawn via
        random.sample -- so no pattern can repeat by construction, no
        rejection-sampling loop needed. If 2**L <= n_patterns, every
        possible loss pattern exists in the output (capped there, since no
        more unique ones exist).

        Returns (patterns, index_map): patterns is a list of sorted lists
        of canonical 0-based integer qubit indices (see qubit_index_map) --
        NOT psi's native qubit labels; index_map is the {native: index}
        mapping used, for translating back and for saving. """
    index_map = qubit_index_map(psi)
    losable = [q for q in psi.qubits
               if q not in psi.outputs and q != input_qubit]
    losable_idx = [index_map[q] for q in losable]
    L = len(losable_idx)
    n_possible = 2 ** L
    k = min(n_patterns, n_possible)
    rng = random.Random(seed)
    bitmasks = rng.sample(_lazy_range(n_possible), k)
    patterns = [sorted(losable_idx[i] for i in range(L) if (mask >> i) & 1)
               for mask in bitmasks]
    return patterns, index_map


def save_loss_patterns(patterns, index_map, filename):
    """ Saves loss patterns to a CSV, one row per pattern: pattern_id
        followed by that pattern's canonical 0-based qubit indices (see
        qubit_index_map), padded with blanks to the longest pattern.
        Also writes a companion '<file>_qubit_index_map.csv' (same
        basename, suffix inserted before the extension) recording which
        native psi.qubits label each canonical index corresponds to, so
        the saved indices can be traced back if needed. """
    lens = [len(p) for p in patterns]
    max_len = max(lens) if lens else 0
    header = ['pattern_id'] + ['qubit_%d' % i for i in range(max_len)]
    rows = [[pid] + list(p) + [''] * (max_len - len(p))
            for pid, p in enumerate(patterns)]
    export_dataset(rows, filename, header)

    base, ext = (filename.rsplit('.', 1) + ['csv'])[:2]
    map_filename = '%s_qubit_index_map.%s' % (base, ext)
    map_rows = [[q, i] for q, i in index_map.items()]
    export_dataset(map_rows, map_filename,
                   ['native_qubit_label', 'canonical_index'])


def minimal_pair_time_trials_over_n(channel, n_values, kwargs_from_n=None,
                                    psis=None, input_qubit=0,
                                    n_patterns=1000, seed=0, max_weight=0,
                                    xz_reps=1, filename=None,
                                    metadata_filename=None,
                                    pattern_filename_from_n=None):
    """ Times, per n, finding the MINIMAL-support valid (X,Z) pair over
        n_patterns UNIQUE loss patterns (see sample_unique_loss_patterns) --
        this replaces the earlier per-qubit-independent-probability
        sampling entirely; there is no loss_prob any more. The input qubit
        and every psi.outputs qubit are excluded from ever appearing in a
        loss pattern (never lost), same as before.

        psis: optional {n: psi} of ALREADY-BUILT instances (e.g. from
        build_and_xz_time_trials_over_n). When psis[n] is available it is
        reused directly -- channel and kwargs_from_n are then not needed
        for that n. When psis is None, or has no entry for a given n, the
        channel is built here instead (old behaviour), capped by
        BUILD_TIMEOUT; on overrun that n is recorded as NaN.

        The n_patterns sampled loss patterns for each n are ALWAYS saved to
        a file via save_loss_patterns, named by pattern_filename_from_n(n)
        (default: 'loss_patterns_n<n>.csv'), as canonical 0-based integer
        qubit indices with a companion qubit-index-map file -- see
        qubit_index_map's docstring for why the conversion happens and
        what it does when the native labels already are plain integers.

        For each of those patterns: psi's heralded_loss is set (loss only
        filters -- it does not alter the stabilizers), then XZ list
        creation is timed via time_xz_list_creation, called xz_reps times
        on that SAME pattern and averaged (set xz_reps > 1 to reduce
        per-call timing noise). Each individual call is capped by
        XZ_LIST_CREATION_TIMEOUT (module-level global, None disables it);
        a pattern whose call(s) hit that cap contributes to n_xz_timeouts
        rather than to n_empty -- n_empty means the call completed and
        genuinely returned no valid pattern, which is a different thing
        from not finishing in time. If every rep for a pattern times out
        (zero completed), that pattern is excluded from the timing average
        entirely rather than injecting a NaN into it.

        Writes a metadata_filename CSV recording, per n: how many patterns
        were requested vs. actually available/used (capped when 2**L is
        smaller than n_patterns), how many XZ-list-creation calls that took
        in total, how many patterns genuinely had no valid measurement
        pattern (n_empty), how many hit XZ_LIST_CREATION_TIMEOUT on at
        least one rep (n_xz_timeouts), and whether the psi for that n was
        reused or built here.
    """
    if pattern_filename_from_n is None:
        pattern_filename_from_n = lambda n: 'loss_patterns_n%d.csv' % n

    data = []
    metadata = []
    for n in n_values:
        provided_psi = psis.get(n) if psis is not None else None
        reused = provided_psi is not None
        if reused:
            psi = provided_psi
        elif psis is not None and n in psis and psis[n] is None:
            # upstream build already timed out -- nothing to do for this n
            datum = [n, float('nan'), float('nan')]
            data.append(datum)
            metadata.append([n, n_patterns, 0, 0, 0, xz_reps, 0, False])
            print('n=%d: min_pair_XZ_list_creation_time=nan '
                 '[upstream build timed out]' % n)
            continue
        else:
            kwargs = kwargs_from_n(n)
            psi, build_t = build_channel_with_timeout(channel, kwargs)
            if psi is None:
                datum = [n, float('nan'), float('nan')]
                data.append(datum)
                metadata.append([n, n_patterns, 0, 0, 0, xz_reps, 0, False])
                print('n=%d: min_pair_XZ_list_creation_time=nan '
                     '[build timed out]' % n)
                continue

        patterns, index_map = sample_unique_loss_patterns(
            psi, input_qubit, n_patterns, seed=seed)
        save_loss_patterns(patterns, index_map, pattern_filename_from_n(n))
        native_from_idx = {i: q for q, i in index_map.items()}

        ts = []
        n_empty = 0
        n_xz_timeouts = 0
        total_xz_calls = 0
        for pattern in patterns:
            psi.heralded_loss = [native_from_idx[i] for i in pattern]
            xz_info = time_xz_list_creation(psi, max_weight=max_weight,
                                            reps=xz_reps)
            total_xz_calls += xz_info['reps']
            if xz_info['timed_out']:
                n_xz_timeouts += 1
            if xz_info['reps'] > 0:
                pats = xz_info['patterns']
                _min = min(pats) if pats else None   # minimal-support pair
                if _min is None:
                    n_empty += 1
                ts.append(xz_info['mean'])
            # else: every rep for this pattern timed out -- excluded below
            # rather than injecting a NaN into the average.
            psi.heralded_loss = []
            # t_av = float((ts)) if ts else float('nan')
            # t_std = float((ts)) if ts else float('nan')
            # datum = [n, t_av, t_std]
            datum = [n, ts]
            data.append(datum)
            metadata.append([n, n_patterns, len(patterns), n_empty,
                            n_xz_timeouts, xz_reps, total_xz_calls, reused])
            # print('n=%d: min_pair_XZ_list_creation_time=%s (+/- %s)%s'
            #     % (n, _fmt_t(t_av), _fmt_t(t_std),
            #         ' [%d/%d patterns had a timed-out rep]'
            #         % (n_xz_timeouts, len(patterns)) if n_xz_timeouts else ''))
            if filename:
                export_dataset(data, filename,
                            ['n', 'min_pair_XZ_list_creation_time_av',
                                'min_pair_XZ_list_creation_time_std'])
            if metadata_filename:
                export_dataset(metadata, metadata_filename,
                            ['n', 'n_patterns_requested', 'n_patterns_used',
                                'n_empty', 'n_xz_timeouts', 'xz_reps',
                                'total_xz_calls', 'reused_psi'])
    return data, metadata


# ---- kept from the original (GNM-specific driver) --------------------------
def channel_build_time_trial_scan(channel, variables, consts, mc_reps,
                                  filename=None, workers=1):
    """ Gets the average build time for channel over vars mesh. """
    data = []
    print(consts)
    print(variables)
    var_names = list(variables.keys())
    var_mesh = list(it.product(*variables.values()))
    for var_set in var_mesh:
        kwargs = dict(zip(var_names, var_set))
        kwargs.update(consts)
        build_t_av, build_t_std, xz_t_av, xz_t_std = \
            channel_build_time_trial_mc(channel, kwargs, mc_reps)
        datum = list(var_set) + [build_t_av, build_t_std, xz_t_av, xz_t_std]
        data.append(datum)
        # tqdm.write(str(datum))
    if filename:
        header = var_names + \
            ['stabiliser_build_t_av', 'stabiliser_build_t_std', 'XZ_list_creation_time_av',
             'XZ_list_creation_time_std']
        export_dataset(data, filename, header)
    return data


def run_from_params(params):
    """ Runs the full build-and-XZ-time / minimal-pair-timing sweep
        entirely from a single `params` dict -- nothing else in this
        function is a literal specific to one run. `params` must have:

        'build_timeout', 'xz_list_creation_timeout': seconds (or None) --
            set as the module-level BUILD_TIMEOUT / XZ_LIST_CREATION_TIMEOUT
            globals for the run.
        'n_values': list of n to sweep.
        'mc_reps', 'xz_reps', 'max_weight', 'seed', 'workers', 'n_patterns':
            passed straight through to the timing functions (see their
            docstrings). mc_reps/workers are only exercised as a fallback
            (see build_and_xz_time_trials_over_n) and unused in the normal
            path below.
        'families': list of dicts, each with:
            'tag': short name used in filenames.
            'channel_name': key into CHANNEL_REGISTRY.
            'input_qubit': the family's input qubit label.
            'kwargs_by_n': {n: constructor kwargs dict} for every n in
                'n_values' -- i.e. kwargs_from_n already evaluated at every
                n and stored as data, rather than kept as a function.
        'filename_templates': dict of str.format templates (placeholders
            {tag} and, for 'loss_patterns', also {n}) for every file this
            run writes: 'build_and_xz_time', 'min_pair_time',
            'min_pair_meta', 'loss_patterns'.
        'params_filename': where this params dict itself is written (as
            JSON) once the run completes -- see export_params.

        Returns nothing; every result is a side-effect file, including
        params_filename itself, which records the exact configuration that
        produced the rest (so results and configuration stay next to each
        other on disk).
    """
    time_str = ts.strftime("%H%M%S")
    global BUILD_TIMEOUT, XZ_LIST_CREATION_TIMEOUT
    BUILD_TIMEOUT = params['build_timeout']
    XZ_LIST_CREATION_TIMEOUT = params['xz_list_creation_timeout']

    for family in params['families']:
        tag = family['tag']
        channel = CHANNEL_REGISTRY[family['channel_name']]
        kwargs_by_n = family['kwargs_by_n']
        kwargs_from_n = lambda n, _kbn=kwargs_by_n: _kbn[str(n)] \
            if str(n) in _kbn else _kbn[n]

        # Builds ONE instance per n, times its construction AND its XZ list
        # creation, prints a labeled line per n, and saves both into ONE
        # file. psis is then reused below for the minimal-pair-under-loss
        # timing, so the channel is never constructed twice for the same n.
        print('=== %s: building + timing XZ list creation ===' % tag)
        psis, _ = build_and_xz_time_trials_over_n(
            channel, params['n_values'], kwargs_from_n,
            xz_reps=params['xz_reps'], max_weight=params['max_weight'],
            filename=params['filename_templates']['build_and_xz_time']
                .format(tag=tag, time_str = time_str))

        print('=== %s: minimal (X,Z) pair over %d unique loss patterns '
             '(reusing built instances) ===' % (tag, params['n_patterns']))
        minimal_pair_time_trials_over_n(
            channel, params['n_values'], kwargs_from_n, psis=psis,
            input_qubit=family['input_qubit'],
            n_patterns=params['n_patterns'], max_weight=params['max_weight'],
            seed=params['seed'], xz_reps=params['xz_reps'],
            filename=params['filename_templates']['min_pair_time']
                .format(tag=tag, time_str = time_str),
            metadata_filename=params['filename_templates']['min_pair_meta']
                .format(tag=tag, time_str = time_str),
            pattern_filename_from_n=lambda n, _t=tag:
                params['filename_templates']['loss_patterns']
                .format(tag=_t, n=n, time_str = time_str))

    export_params(params, params['params_filename'].format(time_str = time_str))


if __name__ == '__main__':
    import pandas as pd
    from pathlib import Path

    ts = pd.Timestamp.now(tz="Europe/Stockholm")
    date_str = ts.strftime("%Y-%m-%d")
    base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    data_directory = base_dir / "time_data" / f"{date_str}"
    data_directory.mkdir(parents=True, exist_ok=True)

    n_values = [2,]

    # (tag, channel_name, kwargs_from_n formula, input_qubit) -- the formula
    # is evaluated once, right here, into a plain {n: kwargs} dict per
    # family; nothing below this block refers to it as a function again.
    family_specs = [
        ('crazy', 'CrazyGraphChannel',
         lambda n: {'width': n, 'length': n}, 0),
        # ('square', 'SquareLatticeChannel',
        #  lambda n: {'width': n, 'length': n}, 0),
        # ('hex', 'HexagonalLatticeChannel',
        #  lambda n: {'width': n, 'length': n}, 0),
        ('tri', 'TriangularLatticeChannel',
         lambda n: {'width': n, 'length': n}, 0),
        # ('tree', 'TreeToTreeChannel',
        #  lambda n: {'branches': 2, 'depth': n}, 0),
    ]

    params = {
        'build_timeout': 6000,    # seconds; None disables the cap
        'xz_list_creation_timeout': None,  # seconds; None disables the cap
        'mc_reps': 1,            # only exercised as a fallback in
                                 # build_and_xz_time_trials_over_n; unused
                                 # in the normal path this script takes
        'workers': 1,            # only used together with mc_reps > 1 above
        'xz_reps': 1,            # repeat each XZ-list-creation timing this
                                 # many times on the SAME built instance /
                                 # loss pattern
        'max_weight': 0,         # 0 -> full search; e.g. 3 caps for larger n
        'seed': 0,               # seed for unique-loss-pattern sampling
        'n_patterns': 10,      # unique loss patterns sampled per n (capped
                                 # if fewer than 1000 exist for a given n)
        'n_values': n_values,
        'families': [
            {
                'tag': tag,
                'channel_name': channel_name,
                'input_qubit': input_qubit,
                'kwargs_by_n': {n: kwargs_from_n(n) for n in n_values},
            }
            for tag, channel_name, kwargs_from_n, input_qubit in family_specs
        ],
        'filename_templates': {
            'build_and_xz_time': str(data_directory)+'/{time_str}_{tag}_build_and_xz_time.csv',
            'min_pair_time': str(data_directory)+'/{time_str}_{tag}_min_pair_time.csv',
            'min_pair_meta': str(data_directory)+'/{time_str}_{tag}_min_pair_meta.csv',
            'loss_patterns': str(data_directory)+'/{time_str}_{tag}_loss_patterns_n{n}.csv',
        },
        'params_filename': str(data_directory)+'/{time_str}_run_params.json',
    }

    run_from_params(params)
