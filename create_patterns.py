import csv
import sys
import csv
import random

sys.path.append('..')
_lazy_range = range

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



def sample_unique_loss_patterns(n_qubits, not_lost, n_patterns, seed=0):

    all_qubits = [i for i in range(n_qubits)]

    losable = [q for q in all_qubits if q not in not_lost]

    L = len(losable)
    n_possible = 2 ** L
    k = min(n_patterns, n_possible)
    rng = random.Random(seed)
    bitmasks = rng.sample(_lazy_range(n_possible), k)

    loss_patterns = []

    for mask in bitmasks:
        pattern = [
            q for i, q in enumerate(losable)
            if mask & (1 << i)
        ]
        loss_patterns.append(pattern)

    return loss_patterns



def save_loss_patterns(patterns, filename):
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


def save_lp(data_dir, n_values,
                                    n_loss_patterns=1000,):

    for i, n in enumerate(n_values):
        pattern_filename_from_n = data_dir / f"_{n_loss_patterns}_{n}"

        num_qubits = n**2+2
        loss_patterns=sample_unique_loss_patterns(num_qubits, [0,num_qubits-1], n_loss_patterns, seed=0)
        save_loss_patterns(loss_patterns, pattern_filename_from_n)


if __name__ == '__main__':
    import pandas as pd
    from pathlib import Path

    ts = pd.Timestamp.now(tz="Europe/Stockholm")
    date_str = ts.strftime("%Y-%m-%d")
    base_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    data_directory = base_dir / "loss_patterns" / f"{date_str}"
    data_directory.mkdir(parents=True, exist_ok=True)

    n_values = [2,3,4,5]
    save_lp(data_directory, n_values, 5000)

    # # (tag, channel_name, kwargs_from_n formula, input_qubit) -- the formula
    # # is evaluated once, right here, into a plain {n: kwargs} dict per
    # # family; nothing below this block refers to it as a function again.
    # family_specs = [
    #     ('crazy', 'CrazyGraphChannel',
    #      lambda n: {'width': n, 'length': n}, 0),
    #     # ('square', 'SquareLatticeChannel',
    #     #  lambda n: {'width': n, 'length': n}, 0),
    #     # ('hex', 'HexagonalLatticeChannel',
    #     #  lambda n: {'width': n, 'length': n}, 0),
    #     ('tri', 'TriangularLatticeChannel',
    #      lambda n: {'width': n, 'length': n}, 0),
    #     # ('tree', 'TreeToTreeChannel',
    #     #  lambda n: {'branches': 2, 'depth': n}, 0),
    # ]

    # params = {
    #     'build_timeout': 60000,    # seconds; None disables the cap
    #     'xz_reps':1,
    #     'xz_list_creation_timeout': None,  # seconds; None disables the cap
    #     'mc_reps': 1,            # only exercised as a fallback in
    #                              # build_and_xz_time_trials_over_n; unused
    #                              # in the normal path this script takes
    #     'workers': 1,            # only used together with mc_reps > 1 above
    #     'max_weight': None,         # None -> full search; e.g. 3 caps for larger n
    #     'seed': 0,               # seed for unique-loss-pattern sampling
    #     'n_loss_patterns': 100,      # unique loss patterns sampled per n (capped
    #                              # if fewer than 1000 exist for a given n)
    #     'n_values': n_values,
    #     'families': [
    #         {
    #             'tag': tag,
    #             'channel_name': channel_name,
    #             'input_qubit': input_qubit,
    #             'kwargs_by_n': {n: kwargs_from_n(n) for n in n_values},
    #         }
    #         for tag, channel_name, kwargs_from_n, input_qubit in family_specs
    #     ],
    #     'filename_templates': {
    #         'build_and_xz_time': str(data_directory)+'/{time_str}_{tag}_build_and_xz_time.csv',
    #         'min_pair_time': str(data_directory)+'/{time_str}_{tag}_min_pair_time.csv',
    #         'min_pair_meta': str(data_directory)+'/{time_str}_{tag}_min_pair_meta.csv',
    #         'loss_patterns': str(data_directory)+'/{time_str}_{tag}_loss_patterns_n{n}.csv',
    #     },
    #     'params_filename': str(data_directory)+'/{time_str}_run_params.json',
    # }

