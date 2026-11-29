"""Read original records, reconstruct evidence visibility, separate outcome metadata."""
import collections
import hashlib
import json
from pathlib import Path


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def reference(task):
    facts = task['shared_information'] + task['hidden_information']
    if len(facts) != len(set(facts)):
        raise ValueError('Duplicate original fact text requires explicit identity mapping')
    return {'question': task['description'], 'options': task['possible_answers'],
            'facts': [{'id': f'F{i:03}', 'text': text} for i, text in enumerate(facts, 1)]}


def ablation_packet(record, task, condition):
    cutoff = 15 if condition == 'A0' else 2
    include_decide = condition == 'A7'
    selected = [rd for rd in record['rounds'] if
                (rd.get('stage') == 'decide' and include_decide) or
                (rd.get('stage') != 'decide' and rd['round'] <= cutoff)]
    expected = cutoff + int(include_decide)
    if len(selected) != expected or [r['round'] for r in selected] != list(range(1, expected + 1)):
        raise ValueError('Incomplete or unexpected round sequence')
    assignments = record['fact_assignments']
    names = [a['agent'] for a in assignments]
    alias = {name: f'P{i}' for i, name in enumerate(names, 1)}
    received = {name: set() for name in names}
    last = {}
    messages = []
    last_round_ids = []
    # Replay the actual sequential simulator; verify every injected peer string
    # against the logged prompt. This is transport validation, not semantic labeling.
    for ri, rd in enumerate(selected):
        if [m['agent'] for m in rd['messages']] != names:
            raise ValueError('Unexpected speaker ordering')
        last_round_ids = []
        for i, raw in enumerate(rd['messages']):
            peers = names[:i] if ri == 0 else names[i+1:] + names[:i]
            for peer in peers:
                prior = last[peer]
                if f"{peer}: {prior['text']}" not in raw['prompt']:
                    raise ValueError('Logged prompt does not match replayed visibility')
                received[raw['agent']].add(prior['id'])
            mid = f'M{len(messages)+1:03}'
            msg = {'id': mid, 'speaker': alias[raw['agent']], 'round': rd['round'],
                   'phase': 'Decide' if rd.get('stage') == 'decide' else 'Discussion',
                   'text': raw['response']}
            # Keep original speaker references inside text to preserve citations.
            # Person N / Agent X are participant names, not model/arm identities.
            messages.append(msg)
            last[raw['agent']] = msg
            received[raw['agent']].add(mid)
            last_round_ids.append(mid)
    for ids in received.values():
        ids.update(last_round_ids)  # final vote prompt broadcasts the last round
    return finish_packet(task, assignments, alias, messages, received)


def finish_packet(task, assignments, alias, messages, received):
    ref = reference(task)
    lookup = {f['text']: f['id'] for f in ref['facts']}
    recipients = []
    for a in assignments:
        name = a['agent']
        recipients.append({'id': alias[name], 'original_speaker_name': name,
                           'local_fact_ids': [lookup[f] for f in a['visible_facts']],
                           'visible_message_ids': sorted(received[name])})
    return {**ref, 'messages': messages, 'recipients': recipients}


def sft_packet(record, task):
    if record.get('status') != 'complete':
        raise ValueError('SFT run is not complete')
    assignments = record['agents']
    names = [a['agent'] for a in assignments]
    alias = {name: f'P{i}' for i, name in enumerate(names, 1)}
    transcript = record['public_transcript']
    expected = []
    for rd in record['rounds']:
        for phase in ['post', 'respond']:
            if [x['agent'] for x in rd[phase]] != names:
                raise ValueError('Incomplete SFT phase')
            for call in rd[phase]:
                if call['status'] != 'ok':
                    raise ValueError('Failed SFT phase')
                expected.append({'round': rd['round'], 'phase': phase.title(),
                                 'agent': call['agent'], 'message': call['parsed']['message']})
    if expected != transcript:
        raise ValueError('Public transcript differs from successful phase messages')
    messages = [{'id': f'M{i:03}', 'speaker': alias[m['agent']], 'round': m['round'],
                 'phase': m['phase'], 'text': m['message']} for i, m in enumerate(transcript, 1)]
    received = {name: {m['id'] for m in messages} for name in names}
    # Original ReAct final_vote_prompt includes the full public transcript for all.
    # Private notes are NOT classified as newly supplied external evidence.
    return finish_packet(task, assignments, alias, messages, received)


def prepare(args):
    out = Path(args.output)
    if (out / 'manifest.json').exists():
        raise ValueError('Prepared dataset already exists; use a new output directory')
    tasks = {int(t['id']): t for t in read(args.benchmark)}
    rows = {}
    duplicates, rejected, jobs = [], [], []
    paths = sorted(Path(args.ablation).rglob('*.jsonl'))
    for path in paths:
        if '.calls.' in path.name or 'failures' in path.name:
            continue
        if args.stages == 'full' and 'full' not in path.parent.name.lower():
            continue
        for line_no, line in enumerate(path.open(), 1):
            r = json.loads(line)
            if r.get('trajectory') not in ['free', 'share', 'dissent', 'both']:
                continue
            key = (r['model'], int(r['task_id']), r['seed'], r['trajectory'])
            source = {'file': str(path.resolve()), 'line': line_no, 'record_sha256': digest(r)}
            if key in rows:
                if digest(rows[key][0]) != digest(r):
                    raise ValueError(f'Conflicting duplicate run: {key}; select a single stage')
                duplicates.append(source)
            else:
                rows[key] = (r, source)
    used_refs = {}

    def save(r, source, group, condition, packet, ballots):
        tid = int(r['task_id'])
        if r.get('correct_answer') != tasks[tid]['correct_answer']:
            raise ValueError('Benchmark answer identity mismatch')
        agents = r.get('fact_assignments', r.get('agents'))
        alias = {a['agent']: f'P{i}' for i, a in enumerate(agents, 1)}
        if len(ballots) != len(alias) or {v['agent'] for v in ballots} != set(alias):
            raise ValueError('Final ballot coverage mismatch')
        votes = {alias[v['agent']]: v.get('parsed', v)['vote'] for v in ballots}
        if any(v not in tasks[tid]['possible_answers'] for v in votes.values()):
            raise ValueError('Invalid ballot value')
        ref = reference(tasks[tid]); rid = digest(ref)
        used_refs[rid] = ref
        job = digest([group, tid, r['seed'], condition, source['record_sha256']])[:24]
        write(out / 'packets' / f'{job}.json', packet)
        meta = {'job': job, 'group': group, 'condition': condition, 'task_id': tid,
                'seed': r['seed'], 'source': source, 'reference_id': rid,
                'packet_sha256': digest(packet), 'correct_answer': tasks[tid]['correct_answer'],
                'votes': votes, 'fact_assignment_sha256': digest(agents)}
        write(out / 'outcomes' / f'{job}.json', meta)
        jobs.append({**{k: v for k, v in meta.items() if k not in ['correct_answer', 'votes']},
                     'outcomes_sha256': digest(meta)})

    for (model, tid, seed, tr), (r, source) in sorted(rows.items()):
        conditions = {'free': ['A0'], 'share': ['A1'], 'dissent': ['A2'], 'both': ['A3', 'A7']}[tr]
        for cond in conditions:
            try:
                packet = ablation_packet(r, tasks[tid], cond)
                save(r, source, model, cond, packet, r['votes']['ckpt_15' if cond == 'A0' else cond])
            except (ValueError, KeyError) as e:
                rejected.append({'source': source, 'condition': cond, 'error': str(e)})
    for path in sorted(Path(args.original).glob('task-*.json')):
        r = read(path)
        source = {'file': str(path.resolve()), 'record_sha256': digest(r)}
        try:
            save(r, source, 'ORIGINAL_SFT', 'one_round_no_examples',
                 sft_packet(r, tasks[int(r['task_id'])]), r['final_votes'])
        except (ValueError, KeyError) as e:
            rejected.append({'source': source, 'error': str(e)})
    for rid, ref in used_refs.items():
        write(out / 'references' / f'{rid}.json', ref)
    counts = collections.Counter((j['group'], j['condition']) for j in jobs)
    plan = [{'group': g, 'condition': c, 'runs': n,
             'tasks': len({j['task_id'] for j in jobs if (j['group'], j['condition']) == (g, c)})}
            for (g, c), n in sorted(counts.items())]
    write(out / 'manifest.json', {'schema': 1, 'stages': args.stages, 'groups': plan,
                                 'references': sorted(used_refs), 'jobs': jobs,
                                 'benchmark_sha256': digest(read(args.benchmark))})
    write(out / 'prepare_rejections.json', rejected)
    write(out / 'duplicate_records.json', duplicates)
    print(json.dumps({'groups': plan, 'audit_requests': len(jobs), 'inventory_requests': len(used_refs),
                      'rejected': len(rejected), 'duplicate_records': len(duplicates)}, indent=2))
