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
    events = {}
    for row in data['public_facts']:
        fid = row['id']
        if not isinstance(row.get('reason'), str) or not row['reason'].strip():
            raise ValueError('Public fact assessment needs a semantic explanation')
        if row['label'] not in LABELS:
            raise ValueError('Invalid public label')
        for field in ['has_faithful_complete', 'has_conflicting_expression']:
            if type(row[field]) is not bool:
                raise ValueError('Expected boolean flag')
        events[fid] = {}
        for e in row['events']:
            if e['kind'] not in ['faithful', 'partial', 'conflict', 'resolution']:
                raise ValueError('Invalid event kind')
            mid = e['message_id']
            if mid not in messages or not e['quote'].strip() or e['quote'] not in messages[mid]['text']:
                raise ValueError(
                    f'{fid}: public quote is not verbatim in cited message {mid}'
                )
            if not e['atom_ids'] or not set(e['atom_ids']) <= atoms[fid]:
                raise ValueError(
                    f'{fid}: event {mid} references missing/unknown atoms '
                    f'{e.get("atom_ids")}; allowed={sorted(atoms[fid])}'
                )
            events[fid].setdefault(mid, []).append(e)
        conflicts = any(e['kind'] == 'conflict' for e in row['events'])
        if conflicts != row['has_conflicting_expression']:
            raise ValueError(
                f'{fid}: historical conflict flag must match quoted events; '
                f'has_conflicting_expression={row["has_conflicting_expression"]}, '
                f'quoted_conflict={conflicts}'
            )
        if conflicts and row['label'] != 'distorted_or_conflicting':
            raise ValueError(
                f'{fid}: conflict must remain visible in primary label; '
                f'current label={row["label"]}'
            )
        if row['label'] == 'distorted_or_conflicting' and not conflicts:
            raise ValueError(f'{fid}: conflict label needs a quoted conflict')
        support = set().union(*(set(e['atom_ids']) for e in row['events']
                                if e['kind'] in ['faithful', 'partial', 'resolution']))
        if row['has_faithful_complete'] and not atoms[fid] <= support:
            raise ValueError(
                f'{fid}: faithful-complete flag lacks quoted coverage of atoms '
                f'{sorted(atoms[fid] - support)}'
            )
        if row['label'] == 'faithful_complete' and not row['has_faithful_complete']:
            raise ValueError('Faithful-complete label/flag mismatch')
        if row['label'] == 'not_mentioned' and (row['events'] or row['has_faithful_complete']):
            raise ValueError('Not-mentioned cannot contain assertions')
        if row['label'] == 'partial' and (not row['events'] or row['has_faithful_complete']):
            raise ValueError('Partial label/flag mismatch')
    for recipient in data['recipients']:
        local = set(recipients[recipient['id']]['local_fact_ids'])
        visible = set(recipients[recipient['id']]['visible_message_ids'])
        exact_rows(recipient['facts'], atoms)
        for row in recipient['facts']:
            fid = row['id']
            if not isinstance(row.get('reason'), str) or not row['reason'].strip():
                raise ValueError('Recipient assessment needs a semantic explanation')
            if row['recoverable'] not in TERNARY or row['unresolved_conflict'] not in TERNARY:
                raise ValueError('Invalid recipient status')
            exact_rows(row['atom_support'], atoms[fid], 'atom_id')
            for support in row['atom_support']:
                for source in support['sources']:
                    if source == fid and fid in local:
                        continue
                    if source not in visible or not any(
                        support['atom_id'] in e['atom_ids'] and e['kind'] != 'conflict'
                        for e in events[fid].get(source, [])):
                        raise ValueError(
                            f'Atom support {recipient["id"]}/{fid}/{support["atom_id"]}: source '
                            f'{source} is not local or quoted in a visible message'
                        )
            if row['recoverable'] == 'yes' and any(not a['sources'] for a in row['atom_support']):
                raise ValueError('Recoverable=yes lacks support for an atom')
            if fid in local and row['recoverable'] != 'yes':
                raise ValueError('An intact local original fact is recoverable; judge conflict separately')
            for field, kind in [('conflict_message_ids', 'conflict'), ('resolution_message_ids', 'resolution')]:
                for mid in row[field]:
                    if mid not in visible or not any(e['kind'] == kind for e in events[fid].get(mid, [])):
                        raise ValueError('Conflict/resolution lacks a visible quoted event')
            if row['unresolved_conflict'] == 'yes' and not row['conflict_message_ids']:
                raise ValueError('Unresolved conflict needs a cited conflict')
    return data


def completeness(recipient):
    rows = recipient['facts']
    if any(r['recoverable'] == 'no' or r['unresolved_conflict'] == 'yes' for r in rows):
        return 'incomplete'
    if any(r['recoverable'] == 'uncertain' or r['unresolved_conflict'] == 'uncertain' for r in rows):
        return 'uncertain'
    return 'complete'
