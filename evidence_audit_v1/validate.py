"""Mechanical provenance validation; never substitute word matching for semantics."""

LABELS = {'not_mentioned', 'partial', 'faithful_complete', 'distorted_or_conflicting', 'uncertain'}
TERNARY = {'yes', 'no', 'uncertain'}


def exact_rows(rows, ids, key='id'):
    if not isinstance(rows, list) or len(rows) != len(ids) or {x[key] for x in rows} != set(ids):
        raise ValueError(f'Incomplete or duplicate coverage: {key}')


def inventory(data, reference):
    facts = {f['id']: f['text'] for f in reference['facts']}
    exact_rows(data['facts'], facts)
    for f in data['facts']:
        atoms = f['atoms']
        if not atoms or len({a['id'] for a in atoms}) != len(atoms):
            raise ValueError('Missing or duplicate atoms')
        for i, atom in enumerate(atoms, 1):
            if atom['id'] != f"{f['id']}.a{i}" or not atom['meaning'].strip():
                raise ValueError('Invalid atom identity/meaning')
            if not atom['source_quote'].strip() or atom['source_quote'] not in facts[f['id']]:
                raise ValueError('Atom quote is not verbatim from its original fact')
    return data


def annotation(data, packet, inv):
    atoms = {f['id']: {a['id'] for a in f['atoms']} for f in inv['facts']}
    messages = {m['id']: m for m in packet['messages']}
    recipients = {r['id']: r for r in packet['recipients']}
    exact_rows(data['public_facts'], atoms)
    exact_rows(data['recipients'], recipients)
    problems = []

    def problem(message):
        problems.append(message)

    events = {}
    for row in data['public_facts']:
        fid = row['id']
        if not isinstance(row.get('reason'), str) or not row['reason'].strip():
            problem(f'{fid}: public fact assessment needs a semantic explanation')
        if row['label'] not in LABELS:
            problem(f'{fid}: invalid public label {row["label"]!r}')
        for field in ['has_faithful_complete', 'has_conflicting_expression']:
            if type(row[field]) is not bool:
                problem(f'{fid}: {field} must be boolean')
        events[fid] = {}
        for e in row['events']:
            if e['kind'] not in ['faithful', 'partial', 'conflict', 'resolution']:
                problem(f'{fid}: invalid event kind {e["kind"]!r}')
            mid = e['message_id']
            if mid not in messages or not e['quote'].strip() or e['quote'] not in messages[mid]['text']:
                problem(
                    f'{fid}: public quote is not verbatim in cited message {mid}'
                )
            if not e['atom_ids'] or not set(e['atom_ids']) <= atoms[fid]:
                problem(
                    f'{fid}: event {mid} references missing/unknown atoms '
                    f'{e.get("atom_ids")}; allowed={sorted(atoms[fid])}'
                )
            events[fid].setdefault(mid, []).append(e)
        conflicts = any(e['kind'] == 'conflict' for e in row['events'])
        if conflicts != row['has_conflicting_expression']:
            problem(
                f'{fid}: historical conflict flag must match quoted events; '
                f'has_conflicting_expression={row["has_conflicting_expression"]}, '
                f'quoted_conflict={conflicts}'
            )
        if conflicts and row['label'] != 'distorted_or_conflicting':
            problem(
                f'{fid}: conflict must remain visible in primary label; '
                f'current label={row["label"]}'
            )
        if row['label'] == 'distorted_or_conflicting' and not conflicts:
            problem(f'{fid}: conflict label needs a quoted conflict')
        support = set().union(*(set(e['atom_ids']) for e in row['events']
                                if e['kind'] in ['faithful', 'partial', 'resolution']))
        if row['has_faithful_complete'] and not atoms[fid] <= support:
            problem(
                f'{fid}: faithful-complete flag lacks quoted coverage of atoms '
                f'{sorted(atoms[fid] - support)}'
            )
        if row['label'] == 'faithful_complete' and not row['has_faithful_complete']:
            problem(f'{fid}: faithful-complete label/flag mismatch')
        if row['label'] == 'not_mentioned' and (row['events'] or row['has_faithful_complete']):
            problem(f'{fid}: not-mentioned cannot contain assertions')
        if row['label'] == 'partial' and (not row['events'] or row['has_faithful_complete']):
            problem(f'{fid}: partial label/flag mismatch')
    for recipient in data['recipients']:
        local = set(recipients[recipient['id']]['local_fact_ids'])
        visible = set(recipients[recipient['id']]['visible_message_ids'])
        exact_rows(recipient['facts'], atoms)
        for row in recipient['facts']:
            fid = row['id']
            if not isinstance(row.get('reason'), str) or not row['reason'].strip():
                problem(f'{recipient["id"]}/{fid}: recipient assessment needs an explanation')
            if row['recoverable'] not in TERNARY or row['unresolved_conflict'] not in TERNARY:
                problem(
                    f'{recipient["id"]}/{fid}: invalid recipient status; '
                    f'recoverable={row["recoverable"]!r}, '
                    f'unresolved_conflict={row["unresolved_conflict"]!r}'
                )
            exact_rows(row['atom_support'], atoms[fid], 'atom_id')
            for support in row['atom_support']:
                for source in support['sources']:
                    if source == fid and fid in local:
                        continue
                    if source not in visible or not any(
                        support['atom_id'] in e['atom_ids'] and e['kind'] != 'conflict'
                        for e in events[fid].get(source, [])):
                        problem(
                            f'Atom support {recipient["id"]}/{fid}/{support["atom_id"]}: source '
                            f'{source} is not local or quoted in a visible message'
                        )
            missing_support = [a['atom_id'] for a in row['atom_support'] if not a['sources']]
            if row['recoverable'] == 'yes' and missing_support:
                problem(
                    f'{recipient["id"]}/{fid}: recoverable=yes lacks support for atoms '
                    f'{missing_support}'
                )
            if fid in local and row['recoverable'] != 'yes':
                problem(
                    f'{recipient["id"]}/{fid}: an intact local original fact is recoverable; '
                    'set recoverable=yes and judge conflict separately'
                )
            for field, kind in [('conflict_message_ids', 'conflict'), ('resolution_message_ids', 'resolution')]:
                for mid in row[field]:
                    if mid not in visible or not any(e['kind'] == kind for e in events[fid].get(mid, [])):
                        problem(
                            f'{recipient["id"]}/{fid}: {field} contains {mid}, but it is '
                            f'not a visible quoted {kind} event'
                        )
            if row['unresolved_conflict'] == 'yes' and not row['conflict_message_ids']:
                problem(f'{recipient["id"]}/{fid}: unresolved conflict needs a cited conflict')
    if problems:
        raise ValueError('Mechanical validation errors:\n- ' + '\n- '.join(problems))
    return data


def completeness(recipient):
    rows = recipient['facts']
    if any(r['recoverable'] == 'no' or r['unresolved_conflict'] == 'yes' for r in rows):
        return 'incomplete'
    if any(r['recoverable'] == 'uncertain' or r['unresolved_conflict'] == 'uncertain' for r in rows):
        return 'uncertain'
    return 'complete'
