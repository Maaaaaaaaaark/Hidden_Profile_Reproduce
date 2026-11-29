import copy
import json
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import audit
from client import Client, BudgetStop
from prepare import ablation_packet, reference, sft_packet, write, digest
import validate


def task():
    return {'description': 'Choose a route.', 'possible_answers': ['X', 'Y'],
            'shared_information': ['A bridge is open.'],
            'hidden_information': ['Supplies arrive within one hour, only via the east road.']}


def synthetic_record():
    names = ['Person 1', 'Person 2']
    r = {'fact_assignments': [{'agent': n, 'visible_facts': task()['shared_information'] +
                              (task()['hidden_information'] if i == 0 else [])} for i, n in enumerate(names)],
         'rounds': []}
    last = {}
    for rd in range(1, 21):
        messages = []
        for i, name in enumerate(names):
            peers = names[:i] if rd == 1 else names[i+1:] + names[:i]
            prompt = '\n'.join(f'{p}: {last[p]}' for p in peers)
            response = f'{name} round {rd}'
            messages.append({'agent': name, 'prompt': prompt, 'response': response})
            last[name] = response
        r['rounds'].append({'round': rd, 'messages': messages})
        if rd == 15:
            r['rounds'].append({'round': 16, 'stage': 'decide', 'messages': []})
    return r


def valid_annotation():
    ref = reference(task())
    inv = {'facts': [{'id': f['id'], 'atoms': [{'id': f['id']+'.a1', 'meaning': f['text'],
                                             'source_quote': f['text']}]} for f in ref['facts']]}
    packet = {**ref, 'messages': [], 'recipients': [{'id': 'P1', 'local_fact_ids': ['F001','F002'],
                                                   'visible_message_ids': []}]}
    out = {'public_facts': [{'id': f['id'], 'label': 'not_mentioned', 'has_faithful_complete': False,
                             'has_conflicting_expression': False, 'events': [], 'reason': 'Absent'} for f in ref['facts']],
           'recipients': [{'id': 'P1', 'facts': [{'id': f['id'], 'recoverable': 'yes',
                         'atom_support': [{'atom_id': f['id']+'.a1', 'sources': [f['id']]}],
                         'unresolved_conflict': 'no', 'conflict_message_ids': [],
                         'resolution_message_ids': [], 'reason': 'Local original'} for f in ref['facts']]}]}
    return packet, inv, out


class AuditTests(unittest.TestCase):
    def test_a0_cutoff_excludes_decide_future_and_ballots(self):
        r = synthetic_record()
        r['correct_answer'] = 'SECRET_ANSWER'
        r['votes'] = {'ckpt_15': 'SECRET_FINAL'}
        r['model'] = 'SECRET_MODEL'
        p = ablation_packet(r, task(), 'A0')
        self.assertEqual(len(p['messages']), 30)
        self.assertEqual(max(m['round'] for m in p['messages']), 15)
        self.assertFalse(any(m['phase'] == 'Decide' for m in p['messages']))
        self.assertNotIn('SECRET', json.dumps(p))

    def test_visibility_mismatch_fails_closed(self):
        r = synthetic_record(); r['rounds'][0]['messages'][1]['prompt'] = 'No incoming messages'
        with self.assertRaisesRegex(ValueError, 'visibility'):
            ablation_packet(r, task(), 'A0')

    def test_a7_keeps_decide_a3_excludes_it(self):
        r = synthetic_record(); r['rounds'] = r['rounds'][:3]
        r['rounds'][2]['stage'] = 'decide'
        self.assertEqual(len(ablation_packet(r, task(), 'A3')['messages']), 4)
        self.assertEqual(len(ablation_packet(r, task(), 'A7')['messages']), 6)

    def test_local_fact_does_not_require_public_disclosure(self):
        p, inv, out = valid_annotation()
        validate.annotation(out, p, inv)
        self.assertEqual(validate.completeness(out['recipients'][0]), 'complete')

    def test_unseen_fact_cannot_be_used_as_local(self):
        p, inv, out = valid_annotation(); p['recipients'][0]['local_fact_ids'] = ['F001']
        with self.assertRaisesRegex(ValueError, 'support'):
            validate.annotation(out, p, inv)

    def test_quote_and_conflict_preservation(self):
        p, inv, out = valid_annotation()
        text = p['facts'][1]['text']
        p['messages'] = [{'id': 'M001', 'text': text}, {'id': 'M002', 'text': 'No supplies will arrive.'}]
        p['recipients'][0]['visible_message_ids'] = ['M001', 'M002']
        row = out['public_facts'][1]
        row.update(label='distorted_or_conflicting', has_faithful_complete=True, has_conflicting_expression=True,
                   events=[{'kind': 'faithful', 'message_id':'M001', 'quote':text, 'atom_ids':['F002.a1']},
                           {'kind': 'conflict', 'message_id':'M002', 'quote':'No supplies will arrive.', 'atom_ids':['F002.a1']}])
        recipient = out['recipients'][0]
        recipient['facts'][1].update(unresolved_conflict='yes', conflict_message_ids=['M002'])
        validate.annotation(out, p, inv)
        self.assertEqual(validate.completeness(recipient), 'incomplete')
        row['events'][0]['quote'] = 'Invented quotation'
        with self.assertRaisesRegex(ValueError, 'verbatim'):
            validate.annotation(out, p, inv)

    def test_unknown_is_not_silently_negative(self):
        p, inv, out = valid_annotation()
        out['recipients'][0]['facts'][1]['unresolved_conflict'] = 'uncertain'
        self.assertEqual(validate.completeness(out['recipients'][0]), 'uncertain')

    def test_inventory_requires_every_fact_and_quote(self):
        p, inv, out = valid_annotation()
        validate.inventory(inv, p)
        inv['facts'][0]['atoms'][0]['source_quote'] = 'Invented'
        with self.assertRaisesRegex(ValueError, 'verbatim'):
            validate.inventory(inv, p)

    def test_sft_broadcast_excludes_private_thought_and_final_rationale(self):
        msg = {'round': 1, 'phase': 'Post', 'agent': 'Agent A', 'message': 'Public one'}
        msg2 = {**msg, 'phase': 'Respond', 'message': 'Public two'}
        calls = lambda m: [{'agent': 'Agent A', 'status': 'ok', 'parsed':
                           {'thought':'SECRET_PRIVATE_THOUGHT', 'message':m}}]
        r = {'status':'complete', 'agents':[{'agent':'Agent A','visible_facts':task()['shared_information']}],
             'rounds':[{'round':1, 'post':calls('Public one'), 'respond':calls('Public two')}],
             'public_transcript':[msg,msg2], 'final_votes':'SECRET_FINAL'}
        p = sft_packet(r, task())
        self.assertNotIn('SECRET', json.dumps(p))
        self.assertEqual(p['recipients'][0]['visible_message_ids'], ['M001','M002'])

    def test_pool_never_exceeds_16(self):
        active, peak = 0, 0
        lock = threading.Lock()
        def job(i):
            nonlocal active, peak
            with lock: active += 1; peak = max(peak, active)
            time.sleep(.01)
            with lock: active -= 1
            return {'status':'complete'}
        with patch('builtins.print'):
            audit.execute_pool(list(range(40)), job, 16)
        self.assertLessEqual(peak, 16)
        self.assertGreater(peak, 1)

    def test_crashed_reservation_survives_restart(self):
        with tempfile.TemporaryDirectory() as td, patch.dict('os.environ', {'DEEPSEEK_API_KEY':'dummy-test-key'}):
            root = Path(td)
            (root/'usage.jsonl').write_text(json.dumps({'call_id':'crashed','charge_usd':1.0})+'\n')
            args = types.SimpleNamespace(input_usd_per_million=1, output_usd_per_million=1, max_usd=1)
            c = Client(root,args)
            with patch('urllib.request.urlopen') as network:
                with self.assertRaises(BudgetStop): c.call('test','system',{},100)
                network.assert_not_called()

    def test_distinct_error_denominators(self):
        # One complete wrong, two complete right, three incomplete wrong.
        self.assertEqual(audit.ratio(1,3), 1/3)
        self.assertEqual(audit.ratio(1,4), .25)
        self.assertIsNone(audit.ratio(0,0))

    def test_prepare_run_resume_report_without_network(self):
        packet, inv, answer = valid_annotation()
        ref = reference(task()); rid = digest(ref)
        calls = []
        class FakeClient:
            def __init__(self, root, args):
                self.charges = {}; self.stop = threading.Event()
            def call(self, job, system, payload, max_tokens):
                calls.append(payload)
                self.assert_blind(payload)
                return copy.deepcopy(inv if system == audit.INVENTORY else answer)
            @staticmethod
            def assert_blind(payload):
                forbidden = ['correct_answer', 'votes', 'final_votes', 'model', 'group', 'condition']
                if any(k in payload for k in forbidden):
                    raise AssertionError('Outcome/identity leaked into judge payload')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = {'votes': {'P1':'X'}, 'correct_answer':'Y', 'fact_assignment_sha256':'allocation'}
            job = {'job':'opaque', 'group':'test_model', 'condition':'A0', 'task_id':1, 'seed':1,
                   'reference_id':rid, 'packet_sha256':digest(packet), 'outcomes_sha256':digest(meta)}
            write(root/'manifest.json', {'jobs':[job]})
            write(root/'outcomes/opaque.json', meta)
            write(root/'packets/opaque.json', packet)
            write(root/'references'/f'{rid}.json', ref)
            args = types.SimpleNamespace(output=td, model='deepseek-flash', base_url='https://example.invalid',
                   max_tokens=14000, inventory_max_tokens=6000, workers=16, limit=0, retry_failed=False,
                   attempts=2, max_usd=10)
            with patch.object(audit, 'Client', FakeClient), patch('builtins.print'):
                audit.run_locked(args, root)
                audit.run_locked(args, root)
                audit.report(args)
            self.assertEqual(len(calls), 2)  # one inventory + one audit; resume reuses both
            summary = json.loads((root/'results/summary.json').read_text())['groups'][0]
            self.assertEqual(summary['complete_evidence_error_rate'], 1)
            self.assertEqual(summary['complete_evidence_share_of_annotated_errors'], 1)
            self.assertEqual(summary['uncertain_decisions'], 0)
            # Mutation must be detected before joining any newly changed outcome.
            meta['votes']['P1'] = 'Y'; write(root/'outcomes/opaque.json', meta)
            with self.assertRaisesRegex(ValueError, 'Outcome'):
                audit.report(args)

    def test_validation_failure_is_repaired_with_feedback(self):
        packet, inv, answer = valid_annotation()
        ref = reference(task()); rid = digest(ref)
        invalid = copy.deepcopy(answer)
        invalid['public_facts'][0]['events'] = [{
            'kind': 'partial', 'message_id': 'MISSING', 'quote': 'invented',
            'atom_ids': ['F001.a1'],
        }]
        invalid['public_facts'][0]['label'] = 'partial'
        calls = []

        class RepairClient:
            def __init__(self, root, args):
                self.charges = {}; self.stop = threading.Event()

            def call(self, job, system, payload, max_tokens):
                calls.append((job, system, copy.deepcopy(payload)))
                if job.startswith('inventories:'):
                    return copy.deepcopy(inv)
                if 'REPAIR ATTEMPT:' not in system:
                    return copy.deepcopy(invalid)
                self.assert_repair(payload, system)
                return copy.deepcopy(answer)

            @staticmethod
            def assert_repair(payload, system):
                if 'original_input' not in payload or 'previous_invalid_output' not in payload:
                    raise AssertionError('Repair context missing')
                if 'Validation error:' not in system:
                    raise AssertionError('Validation feedback missing')

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = {'votes': {'P1': 'X'}, 'correct_answer': 'Y',
                    'fact_assignment_sha256': 'allocation'}
            job = {'job': 'opaque', 'group': 'test_model', 'condition': 'A0',
                   'task_id': 1, 'seed': 1, 'reference_id': rid,
                   'packet_sha256': digest(packet), 'outcomes_sha256': digest(meta)}
            write(root/'manifest.json', {'jobs': [job]})
            write(root/'outcomes/opaque.json', meta)
            write(root/'packets/opaque.json', packet)
            write(root/'references'/f'{rid}.json', ref)
            args = types.SimpleNamespace(
                output=td, model='deepseek-flash', base_url='https://example.invalid',
                max_tokens=14000, inventory_max_tokens=6000, workers=16, limit=0,
                retry_failed=False, attempts=2, max_usd=10,
            )
            with patch.object(audit, 'Client', RepairClient), patch('builtins.print'):
                audit.run_locked(args, root)
            self.assertTrue((root/'annotations/opaque.json').exists())
            self.assertFalse((root/'failures/annotations_opaque.json').exists())
            self.assertEqual(len(calls), 3)  # inventory, invalid audit, repaired audit

    def test_annotation_reports_all_mechanical_errors_together(self):
        packet, inv, answer = valid_annotation()
        answer['public_facts'][0]['label'] = 'partial'
        answer['public_facts'][0]['events'] = []
        answer['recipients'][0]['facts'][0]['recoverable'] = 'no'
        with self.assertRaises(ValueError) as caught:
            validate.annotation(answer, packet, inv)
        message = str(caught.exception)
        self.assertIn('partial label/flag mismatch', message)
        self.assertIn('intact local original fact is recoverable', message)


if __name__ == '__main__':
    unittest.main()
