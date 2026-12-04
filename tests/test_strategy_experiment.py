"""Multi-seed Random vs Optimize comparison."""
from fireguard.experiments.strategy import run, summarize


def test_summary_pairs_runs_by_seed_and_counts_wins():
    rows = [{'conditions': 'C', 'strategy': k, 'seed': seed, 'value_lost_musd': v,
             'buildings_lost': b, 'burned_pct': 10.0}
            for k, seed, v, b in [('random', 0, 10.0, 2), ('ga', 0, 4.0, 1),
                                  ('random', 1, 3.0, 1), ('ga', 1, 3.0, 1),
                                  ('random', 2, 0.0, 0), ('ga', 2, 5.0, 1)]]
    (row,) = summarize(rows)
    assert row['seeds'] == 3
    assert (row['optimize_better'], row['tied'], row['random_better']) == (1, 1, 1)
    assert row['Random_value_lost_musd_mean'] == 4.3 and row['Optimize_value_lost_musd_mean'] == 4.0


def test_each_seed_is_a_different_fire():
    a, b = run('Wind toward homes', 'random', 0, steps=6), run('Wind toward homes', 'random', 1, steps=6)
    assert a['seed'] == 0 and b['seed'] == 1
    assert (a['burned_pct'], a['value_lost_musd']) != (b['burned_pct'], b['value_lost_musd'])
