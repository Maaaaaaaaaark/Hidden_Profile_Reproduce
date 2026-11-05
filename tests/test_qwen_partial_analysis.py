import csv
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_qwen_partial.py'
spec = importlib.util.spec_from_file_location('qwen_partial', SCRIPT)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def record(task, dup, trajectory):
    votes = [{'agent': 'one', 'vote': 'yes', 'rationale': 'reason'}]
    required = [key for kind, key in a.CONDITIONS.values() if kind == trajectory]
    if trajectory == 'free':
        required += [f'ckpt_{n}' for n in a.ROUNDS]
    return dict(model=a.MODEL, task_id=task, dup=dup, trajectory=trajectory,
                correct_answer='yes', possible_answers=['yes', 'no'], num_agents=1,
                initial_votes=votes, votes={key: votes for key in required})


def write_inputs(root, records, model=a.MODEL):
    manifest = dict(model=model, task_ids=[str(i) for i in range(1, 66)], duplications=10)
    (root / f'{a.PREFIX}.manifest.json').write_text(json.dumps(manifest))
    (root / f'{a.PREFIX}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


def test_full_size_fixture_two_missing_trajectories(tmp_path):
    # Mirrors the reported missing keys, but uses synthetic votes, not real scores.
    missing = {('59', 5, 'free'), ('59', 5, 'share')}
    records = [record(str(t), d, k) for t in range(1, 66) for d in range(10)
               for k in a.TRAJECTORIES if (str(t), d, k) not in missing]
    write_inputs(tmp_path, records)
    (tmp_path/'failures.jsonl').write_text('historical attempts must not enter scoring\n')
    (tmp_path/'ablation_analysis.md').write_text('original report\n')
    originals = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert a.main(['--output-dir', str(tmp_path), '--bootstrap-samples', '100']) == 0
    assert all(p.read_bytes() == value for p, value in originals.items())
    out = tmp_path/'qwen_partial_analysis'
    metadata = json.loads((out/'metadata.json').read_text())
    assert metadata['saved_trajectories'] == 3248
    assert metadata['missing_trajectories'] == 2
    assert metadata['model'] == 'Qwen/Qwen3.5-27B-FP8'
    def rows(name):
        with (out/f'{name}.csv').open() as f:
            return list(csv.DictReader(f))
    summary = [r for r in rows('ablation_summary') if r['rule']=='average']
    counts = {r['condition']: int(r['n_runs']) for r in summary}
    assert counts == {'A0': 649, 'A1': 649, 'A2': 650, 'A3': 650,
                      'A4': 649, 'A5': 649, 'A6': 650, 'A7': 650, 'Full pre': 650}
    assert all(int(r['n_runs']) == 649 for r in rows('paired_vs_A0'))
    assert all(int(r['n_runs']) == counts[r['left']] for r in rows('paired_vs_full'))
    assert {(r['task_id'], int(r['dup']), r['trajectory'])
            for r in rows('missing_trajectories')} == missing
    report = (out/'ablation_analysis.md').read_text()
    assert 'Qwen partial-result' in report and 'selection bias' in report
    assert not (tmp_path/'gemma_partial_analysis').exists()


@pytest.mark.parametrize('case', ['foreign_manifest', 'duplicate', 'foreign_record'])
def test_reject_invalid_identity_or_duplicates(tmp_path, case):
    records = [record('1', 0, 'full')]
    model = a.MODEL
    if case == 'foreign_manifest':
        model = 'google/gemma-4-E4B-it'
    elif case == 'foreign_record':
        records[0]['model'] = 'google/gemma-4-E4B-it'
    else:
        records.append(records[0])
    write_inputs(tmp_path, records, model)
    with pytest.raises(ValueError):
        a.load_inputs(tmp_path)
