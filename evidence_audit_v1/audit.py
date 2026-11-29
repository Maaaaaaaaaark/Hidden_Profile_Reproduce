#!/usr/bin/env python3
"""Independent evidence audit. prepare/report never make API calls."""
import argparse
import collections
import concurrent.futures
import fcntl
import json
import random
import re
import time
from pathlib import Path

from client import BudgetStop, Client
from prepare import digest, prepare, read, write
from prompts import AUDIT, INVENTORY
import validate

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT.parent / 'outputs' / 'evidence_audit_v1_full'


def fingerprint(args):
    return digest({'code': {p.name: p.read_text() for p in sorted(ROOT.glob('*.py'))},
                   'model': args.model, 'base_url': args.base_url, 'temperature': 0,
                   'max_tokens': args.max_tokens, 'inventory_max_tokens': args.inventory_max_tokens})


def balanced_jobs(manifest):
    rng = random.Random(20261129)
    groups = collections.defaultdict(list)
    for j in manifest['jobs']:
        groups[(j['group'], j['condition'])].append(j)
    for jobs in groups.values():
        rng.shuffle(jobs)
    result = []
    for i in range(max(map(len, groups.values()), default=0)):
        for g in sorted(groups):
            if i < len(groups[g]):
                result.append(groups[g][i])
    return result


def execute_pool(items, fn, workers):
    # At most workers submitted concurrently. Stop dispatch when budget/auth fails.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        it, pending, stopped = iter(items), set(), False
        while pending or not stopped:
            while not stopped and len(pending) < workers:
                item = next(it, None)
                if item is None:
                    stopped = True
                    break
                pending.add(pool.submit(fn, item))
            if not pending:
                break
            ready, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                result = future.result()
                print(json.dumps(result), flush=True)
                if result['status'] == 'stopped':
                    stopped = True


def run_locked(args, out):
    manifest = read(out / 'manifest.json')
    sig = fingerprint(args)
    config = out / 'run_config.json'
    if config.exists() and (read(config)['fingerprint'] != sig or
                            read(config)['manifest_sha256'] != digest(manifest)):
        raise ValueError('Code/model/data changed: use a new output directory, not stale cache')
    write(config, {'fingerprint': sig, 'model': args.model, 'workers': args.workers,
                   'audit_prompt': AUDIT, 'inventory_prompt': INVENTORY,
                   'assessment': 'exploratory_llm_only_not_human_validated',
                   'manifest_sha256': digest(manifest)})
    client = Client(out, args)
    jobs = balanced_jobs(manifest)
    if args.limit:
        jobs = jobs[:args.limit]
    refs = sorted({j['reference_id'] for j in jobs})

    def job_call(kind, key, payload, system, check, max_tokens):
        target = out / kind / f'{key}.json'
        failure = out / 'failures' / f'{kind}_{key}.json'
        binding = digest([sig, payload, system])
        if target.exists():
            cached = read(target)
            if cached['binding'] != binding:
                raise ValueError('Cache does not match its input/prompt')
            check(cached['annotation'])
            return {'job': key, 'kind': kind, 'status': 'cached'}
        if failure.exists() and not args.retry_failed:
            return {'job': key, 'kind': kind, 'status': 'previous_failure_use_retry_failed'}
        request_payload = payload
        request_system = system
        answer = None
        for attempt in range(args.attempts):
            try:
                answer = client.call(f'{kind}:{key}', request_system, request_payload, max_tokens)
                answer = check(answer)
                write(target, {'binding': binding, 'fingerprint': sig, 'annotation': answer,
                               'status': 'llm_source_validated_semantics_unverified'})
                # A failed first attempt may have left a diagnostic record. Once a
                # later repair validates, it is no longer an unresolved job failure.
                failure.unlink(missing_ok=True)
                return {'job': key, 'kind': kind, 'status': 'complete'}
            except BudgetStop as exc:
                client.stop.set()
                return {'job': key, 'kind': kind, 'status': 'stopped', 'reason': str(exc)}
            except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
                write(failure, {'job': key, 'kind': kind, 'attempt': attempt+1,
                                'error': str(exc)[:350], 'binding': binding})
                if client.stop.is_set():
                    return {'job': key, 'kind': kind, 'status': 'stopped', 'reason': str(exc)[:100]}
                if attempt + 1 < args.attempts:
                    # Repeating an identical temperature-zero request is not a repair.
                    # Give the judge its invalid JSON and the mechanical validation
                    # error, while retaining the original outcome-blind input.
                    if answer is not None:
                        request_payload = {
                            'original_input': payload,
                            'previous_invalid_output': answer,
                        }
                        request_system = system + (
                            '\n\nREPAIR ATTEMPT:\n'
                            'The previous JSON failed mechanical validation.\n'
                            f'Validation error: {exc}\n'
                            'Return the complete corrected JSON object, not a patch. '
                            'Preserve every required fact, recipient, and atom exactly once. '
                            'Use only IDs present in the original input and exact contiguous '
                            'quotes from the cited source. Do not repeat the same validation '
                            'inconsistency.'
                        )
                    time.sleep(min(8, 2 ** (attempt + 1)))
        return {'job': key, 'kind': kind, 'status': 'failed'}

    def inventory_job(rid):
        ref = read(out / 'references' / f'{rid}.json')
        if digest(ref) != rid:
            raise ValueError('Reference source hash changed')
        return job_call('inventories', rid, ref, INVENTORY,
                        lambda a: validate.inventory(a, ref), args.inventory_max_tokens)

    execute_pool(refs, inventory_job, args.workers)

    def audit_job(j):
        inv_path = out / 'inventories' / f"{j['reference_id']}.json"
        if not inv_path.exists():
            return {'job': j['job'], 'status': 'pending_inventory'}
        packet = read(out / 'packets' / f"{j['job']}.json")
        if digest(packet) != j['packet_sha256']:
            raise ValueError('Packet source hash changed')
        inv = read(inv_path)['annotation']
        payload = {**packet, 'inventory': inv}
        # j, group, task ID, file paths, final votes and outcomes never enter payload.
        return job_call('annotations', j['job'], payload, AUDIT,
                        lambda a: validate.annotation(a, packet, inv), args.max_tokens)

    if not client.stop.is_set():
        execute_pool(jobs, audit_job, args.workers)
    print(json.dumps({'conservative_charged_usd': sum(client.charges.values()),
                      'budget_cap_usd': args.max_usd}))


def run(args):
    out = Path(args.output)
    # Prevent two launcher processes from bypassing the shared budget or worker cap.
    with (out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, out)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def report(args):
    out = Path(args.output)
    manifest = read(out / 'manifest.json')
    manifest_hash = digest(manifest)
    groups = collections.defaultdict(collections.Counter)
    public = collections.defaultdict(collections.Counter)
    decisions, fact_rows, pair_rows = [], [], []
    for j in manifest['jobs']:
        group = (j['group'], j['condition'])
        stats = groups[group]
        stats['planned_runs'] += 1
        meta = read(out / 'outcomes' / f"{j['job']}.json")
        if digest(meta) != j['outcomes_sha256']:
            raise ValueError('Outcome metadata changed after preparation')
        stats['planned_decisions'] += len(meta['votes'])
        stats['all_wrong_decisions'] += sum(v != meta['correct_answer'] for v in meta['votes'].values())
        path = out / 'annotations' / f"{j['job']}.json"
        if not path.exists():
            continue
        packet = read(out / 'packets' / f"{j['job']}.json")
        if digest(packet) != j['packet_sha256']:
            raise ValueError('Packet source changed')
        config = read(out / 'run_config.json')
        if config['manifest_sha256'] != manifest_hash:
            raise ValueError('Audit manifest changed')
        inv_record = read(out / 'inventories' / f"{j['reference_id']}.json")
        ref = read(out / 'references' / f"{j['reference_id']}.json")
        if digest(ref) != j['reference_id'] or inv_record['binding'] != digest([config['fingerprint'], ref, INVENTORY]):
            raise ValueError('Inventory provenance mismatch')
        inv = validate.inventory(inv_record['annotation'], ref)
        record = read(path)
        if record['binding'] != digest([config['fingerprint'], {**packet, 'inventory': inv}, AUDIT]):
            raise ValueError('Annotation provenance mismatch')
        annotation = validate.annotation(record['annotation'], packet, inv)
        stats['annotated_runs'] += 1
        for f in annotation['public_facts']:
            public[group][f['label']] += 1
            public[group]['fact_instances'] += 1
            public[group]['ever_faithful_complete'] += int(f['has_faithful_complete'])
            public[group]['ever_conflicting'] += int(f['has_conflicting_expression'])
            public[group]['faithful_and_conflicting'] += int(f['has_faithful_complete'] and f['has_conflicting_expression'])
            fact_rows.append({'job': j['job'], 'group': j['group'], 'condition': j['condition'],
                              'task_id': j['task_id'], 'seed': j['seed'], **f})
        for r in annotation['recipients']:
            status = validate.completeness(r)
            wrong = meta['votes'][r['id']] != meta['correct_answer']
            stats['annotated_decisions'] += 1
            stats['annotated_wrong_decisions'] += int(wrong)
            stats[status + '_decisions'] += 1
            stats[status + '_wrong_decisions'] += int(wrong)
            stats['decisions_with_any_uncertain_fact'] += int(any(
                f['recoverable'] == 'uncertain' or f['unresolved_conflict'] == 'uncertain' for f in r['facts']))
            decisions.append({'job': j['job'], 'group': j['group'], 'condition': j['condition'],
                              'task_id': j['task_id'], 'seed': j['seed'], 'recipient': r['id'],
                              'completeness': status, 'wrong': wrong, 'facts': r['facts'],
                              'fact_assignment_sha256': meta['fact_assignment_sha256']})
    summaries = []
    for (group, condition), counts in sorted(groups.items()):
        n = counts['annotated_decisions']
        c, cw = counts['complete_decisions'], counts['complete_wrong_decisions']
        w, allw = counts['annotated_wrong_decisions'], counts['all_wrong_decisions']
        uncertain_wrong = counts['uncertain_wrong_decisions']
        missing_wrong = allw - w
        for field in ['planned_runs', 'annotated_runs', 'planned_decisions', 'annotated_decisions',
                      'all_wrong_decisions', 'annotated_wrong_decisions', 'complete_decisions',
                      'complete_wrong_decisions', 'incomplete_decisions', 'incomplete_wrong_decisions',
                      'uncertain_decisions', 'uncertain_wrong_decisions', 'decisions_with_any_uncertain_fact']:
            counts[field] += 0
        summaries.append({'group': group, 'condition': condition, **dict(counts),
            'complete_evidence_error_rate': ratio(cw, c),
            'complete_evidence_share_of_annotated_errors': ratio(cw, w),
            'completeness_rate_among_annotated_decisions': ratio(c, n),
            'annotation_coverage': ratio(n, counts['planned_decisions']),
            'all_errors_share_lower_bound': ratio(cw, allw),
            'all_errors_share_upper_bound': ratio(cw + uncertain_wrong + missing_wrong, allw),
            'public_fact_labels': dict(public[(group, condition)])})
    # A3 and A7 are branches of the SAME run. Match actual recipients and allocations.
    index = {(d['group'], d['condition'], d['task_id'], d['seed'], d['recipient']): d for d in decisions}
    paired = collections.defaultdict(collections.Counter)
    for k, before in index.items():
        group, cond, tid, seed, recipient = k
        if cond != 'A3':
            continue
        after = index.get((group, 'A7', tid, seed, recipient))
        if after is None or before['fact_assignment_sha256'] != after['fact_assignment_sha256']:
            continue
        transition = before['completeness'] + '_to_' + after['completeness']
        vote_transition = ('wrong' if before['wrong'] else 'right') + '_to_' + ('wrong' if after['wrong'] else 'right')
        paired[group]['paired_decisions'] += 1
        paired[group][transition] += 1
        paired[group][vote_transition] += 1
        pair_rows.append({'group': group, 'task_id': tid, 'seed': seed, 'recipient': recipient,
                          'evidence_transition': transition, 'vote_transition': vote_transition,
                          'before_job': before['job'], 'after_job': after['job']})
    write(out / 'results' / 'summary.json', {'status': 'exploratory_LLM_only',
          'aggregation': 'pooled recipient decisions within each group; not task-balanced or causal',
          'uncertainty_policy': 'Unknown is separate; definitive missing/conflict makes incomplete. '
            'Share bounds allocate uncertain and unaudited errors adversarially; NOT confidence intervals.',
          'groups': summaries, 'A3_A7_paired_transitions': dict(paired)})
    for name, rows in [('decisions', decisions), ('public_facts', fact_rows), ('A3_A7_pairs', pair_rows)]:
        p = out / 'results' / f'{name}.jsonl'
        with p.open('w') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for summary in summaries:
        group, condition = summary['group'], summary['condition']
        slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', group + '__' + condition)
        directory = out / 'results' / 'groups' / slug
        write(directory / 'summary.json', summary)
        for name, rows in [('decisions', decisions), ('public_facts', fact_rows)]:
            with (directory / f'{name}.jsonl').open('w') as f:
                for row in rows:
                    if (row['group'], row['condition']) == (group, condition):
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summaries, indent=2))


def review_export(args):
    out = Path(args.output)
    rng = random.Random(args.seed)
    strata = collections.defaultdict(list)
    for path in sorted((out / 'annotations').glob('*.json')):
        data = read(path)['annotation']
        packet = read(out / 'packets' / path.name)
        stages = {m['id']: m['phase'] for m in packet['messages']}
        for row in data['public_facts']:
            phases = {stages[e['message_id']] for e in row['events']} or {'No cited message'}
            for phase in phases:
                strata[(row['label'], phase)].append((path.stem, row['id']))
    selected = set()
    coverage = []
    all_strata = [(label, phase) for label in sorted(validate.LABELS)
                  for phase in ['Discussion', 'Post', 'Respond', 'Decide', 'No cited message']]
    for label, phase in all_strata:
        candidates = strata[(label, phase)]
        chosen = rng.sample(candidates, min(args.per_stratum, len(candidates)))
        selected.update(chosen)
        coverage.append({'label': label, 'phase': phase, 'available': len(candidates), 'selected': len(chosen)})
    targets = list(selected)
    rng.shuffle(targets)
    forms = []
    manifest = {j['job']: j for j in read(out / 'manifest.json')['jobs']}
    for job, fid in targets:
        refid = manifest[job]['reference_id']
        forms.append({'review_id': digest([job, fid])[:24], 'fact_id': fid,
                      'packet': read(out / 'packets' / f'{job}.json'),
                      'inventory': read(out / 'inventories' / f'{refid}.json')['annotation'],
                      'public_fact_annotation': None, 'recipient_fact_annotations': [],
                      'inventory_correction': None, 'reviewer': '', 'review_status': 'pending'})
    for name in ['reviewer_1', 'reviewer_2']:
        path = out / 'human_review' / f'{name}.jsonl'
        if path.exists():
            raise ValueError('Review forms already exist; refusing to overwrite human work')
    for name in ['reviewer_1', 'reviewer_2']:
        path = out / 'human_review' / f'{name}.jsonl'
        path.parent.mkdir(exist_ok=True)
        path.write_text(''.join(json.dumps(f, ensure_ascii=False) + '\n' for f in forms))
    write(out / 'human_review' / 'selection.json', {'seed': args.seed, 'strata': coverage,
          'unique_fact_contexts': len(forms), 'population': 'completed LLM annotations only',
          'blind_to': ['final votes', 'answer key', 'group names', 'LLM labels', 'other reviewer'],
          'note': 'Stratified review is not a prevalence sample. Resolve disagreements independently; '
                  'these forms do not automatically turn LLM results into human-validated results.'})
    print(f'Exported {len(forms)} blinded fact-context forms to each of two reviewers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--benchmark', default='/Users/liangyuhang/Desktop/HiddenBench_ICML/data/benchmark.json')
    p.add_argument('--ablation', default='/Users/liangyuhang/Desktop/data analysis/A0-A7')
    p.add_argument('--original', default='/Users/liangyuhang/Desktop/chat history/original')
    p.add_argument('--stages', choices=['full', 'all'], default='full')
    r = sub.add_parser('run')
    r.add_argument('--model', default='deepseek-flash')
    r.add_argument('--base-url', default='https://api.deepseek.com')
    r.add_argument('--workers', type=int, default=16)
    r.add_argument('--max-usd', type=float, required=True, help='Cumulative cap across all resumed runs')
    r.add_argument('--input-usd-per-million', type=float, required=True, help='Current cache-miss upper rate')
    r.add_argument('--output-usd-per-million', type=float, required=True, help='Current output upper rate')
    r.add_argument('--limit', type=int, default=0, help='First N balanced jobs; zero selects all')
    r.add_argument('--max-tokens', type=int, default=14000)
    r.add_argument('--inventory-max-tokens', type=int, default=6000)
    r.add_argument('--timeout', type=int, default=240)
    r.add_argument('--attempts', type=int, default=2)
    r.add_argument('--retry-failed', action='store_true')
    sub.add_parser('report')
    h = sub.add_parser('review-export')
    h.add_argument('--per-stratum', type=int, default=5)
    h.add_argument('--seed', type=int, default=20261129)
    args = parser.parse_args()
    if args.command == 'run' and (not 1 <= args.workers <= 16 or args.attempts < 1 or args.limit < 0):
        parser.error('Use 1–16 workers, at least one attempt and a nonnegative limit')
    {'prepare': prepare, 'run': run, 'report': report, 'review-export': review_export}[args.command](args)


if __name__ == '__main__':
    main()
