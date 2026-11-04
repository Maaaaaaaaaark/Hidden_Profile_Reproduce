import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_gemma_partial.py'
spec = importlib.util.spec_from_file_location('gemma_partial', SCRIPT)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def record(task, dup, trajectory, correct=True):
    votes = [{'agent': 'one', 'vote': 'yes' if correct else 'no', 'rationale': 'reason'}]
    keys = [key for kind, key in a.CONDITIONS.values() if kind == trajectory]
    if trajectory == 'free':
        keys += [f'ckpt_{n}' for n in a.ROUNDS]
    return dict(model=a.MODEL, task_id=task, dup=dup, trajectory=trajectory,
                correct_answer='yes', possible_answers=['yes', 'no'], num_agents=1,
                initial_votes=votes, votes={key: votes for key in keys})


def write_inputs(root, records, model=a.MODEL):
    manifest = dict(model=model, task_ids=['1', '2'], duplications=2)
    (root / f'{a.PREFIX}.manifest.json').write_text(json.dumps(manifest))
    (root / f'{a.PREFIX}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


def test_exact_duplication_pairing_and_zero_pair_case():
    left = {('1', 0): {'post': 1}, ('1', 1): {'post': 0}, ('2', 0): {'post': 1}}
    right = {('1', 0): {'post': 0}, ('2', 1): {'post': 0}}
    result = a.compare(left, right, np.random.default_rng(1), 100)
    assert result['n_runs'] == result['n_tasks'] == 1
    assert result['run_mean'] == result['task_mean'] == 1
    assert result['unmatched_left'] == 2 and result['unmatched_right'] == 1
    assert np.isnan(result['wilcoxon_p'])
    empty = a.compare(left, {('3', 0): {'post': 0}}, np.random.default_rng(1), 100)
    assert empty['n_runs'] == 0 and np.isnan(empty['task_mean'])


def test_task_equal_estimate_and_cluster_bootstrap_reproducible():
    values = {('1', 0): 1, ('1', 1): 1, ('1', 2): 1, ('2', 0): 0}
    result, tasks = a.stats(values, np.random.default_rng(4), 1000)
    repeat, _ = a.stats(values, np.random.default_rng(4), 1000)
    assert result == repeat
    assert result['run_mean'] == .75 and result['task_mean'] == .5
    assert len(tasks) == 2
    assert result['task_bootstrap_95_low'] == 0 and result['task_bootstrap_95_high'] == 1


def test_partial_report_keeps_unmatched_scores_and_does_not_touch_inputs(tmp_path):
    # A1 has one success with no corresponding Full pre or A0; keep its summary.
    records = [record('1', 0, 'free'), record('1', 0, 'full', False),
               record('2', 1, 'share'), record('1', 0, 'both')]
    write_inputs(tmp_path, records)
    # Must not read history attempts as successful or missing unique trajectories.
    (tmp_path / 'failures.jsonl').write_text('old failure history, not result JSON\n')
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert a.main(['--output-dir', str(tmp_path), '--bootstrap-samples', '100']) == 0
    assert all(p.read_bytes() == data for p, data in originals.items())
    manifest, expected, saved = a.load_inputs(tmp_path)
    tables = a.build_tables(manifest, expected, saved, n_boot=100)
    share = next(r for r in tables['ablation_summary'] if r['condition']=='A1' and r['rule']=='average')
    assert share['n_runs'] == 1 and share['missing'] == 3 and share['run_mean'] == 1
    paired = next(r for r in tables['paired_vs_A0'] if r['left']=='A1' and r['rule']=='average')
    assert paired['n_runs'] == 0
    assert len(tables['missing_trajectories']) == 16
    decide = next(r for r in tables['paired_decide'] if r['left']=='A4' and r['rule']=='average')
    assert decide['n_runs'] == 1 and decide['run_mean'] == 0
    report = (tmp_path/'gemma_partial_analysis'/'ablation_analysis.md').read_text()
    assert 'selection bias' in report and 'paired_vs_full' in report
    assert not (tmp_path/'ablation_analysis.md').exists()


@pytest.mark.parametrize('case', ['duplicate', 'foreign', 'unexpected', 'invalid_vote', 'missing_checkpoint'])
def test_corrupt_or_foreign_data_rejected(tmp_path, case):
    r = record('1', 0, 'free')
    records = [r]
    if case == 'duplicate':
        records.append(r)
    elif case == 'foreign':
        r['model'] = 'Qwen/model'
    elif case == 'unexpected':
        r['dup'] = 99
    elif case == 'invalid_vote':
        r['initial_votes'][0]['vote'] = 'unknown'
    else:
        del r['votes']['ckpt_20']
    write_inputs(tmp_path, records)
    with pytest.raises((ValueError, KeyError)):
        a.load_inputs(tmp_path)


def test_holm_family_and_all_zero_differences():
    rows = [{'rule': 'average', 'wilcoxon_p': p} for p in [.01, .04, .03]]
    adjusted = a.holm(rows)
    assert [r['holm_p'] for r in adjusted] == pytest.approx([.03, .06, .06])
    entries = {('1', 0): {'post': 1}, ('2', 0): {'post': 0}}
    result = a.compare(entries, entries, np.random.default_rng(1), 100)
    assert result['wilcoxon_p'] == 1 and result['task_mean'] == 0
