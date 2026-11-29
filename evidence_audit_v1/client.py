"""Standard-library HTTPS client with persistent, concurrency-safe budget reservations."""
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid

from prepare import digest, write


class BudgetStop(Exception):
    pass


class Client:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.key = os.environ.get('DEEPSEEK_API_KEY', '')
        if not self.key:
            raise ValueError('Set DEEPSEEK_API_KEY in the environment; no keys are stored')
        if min(args.input_usd_per_million, args.output_usd_per_million, args.max_usd) <= 0:
            raise ValueError('Positive pricing and budget limits are required')
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.ledger = root / 'usage.jsonl'
        self.charges = {}
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                e = json.loads(line)
                self.charges[e['call_id']] = e['charge_usd']
        self.input_rate = args.input_usd_per_million / 1e6
        self.output_rate = args.output_usd_per_million / 1e6

    def log(self, event):
        with self.ledger.open('a') as f:
            f.write(json.dumps(event) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def call(self, job, system, payload, max_tokens):
        user = json.dumps(payload, ensure_ascii=False)
        # UTF-8 byte count + generous framing allowance. Cache discounts are ignored.
        # This is conservative accounting under the explicitly supplied price rates,
        # not a contractual guarantee about provider-side billing/tokenization.
        cap = (len((system + user).encode()) + 4096) * self.input_rate + max_tokens * self.output_rate
        call_id = uuid.uuid4().hex
        with self.lock:
            if self.stop.is_set() or sum(self.charges.values()) + cap > self.args.max_usd:
                raise BudgetStop('Budget does not allow the next reserved request')
            self.charges[call_id] = cap
            self.log({'call_id': call_id, 'event': 'reserved', 'job': job, 'charge_usd': cap})
        body = {'model': self.args.model, 'messages': [{'role': 'system', 'content': system},
                {'role': 'user', 'content': user}], 'response_format': {'type': 'json_object'},
                'temperature': 0, 'max_tokens': max_tokens, 'thinking': {'type': 'disabled'}}
        request = urllib.request.Request(self.args.base_url.rstrip('/') + '/chat/completions',
                  data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + self.key,
                                                          'Content-Type': 'application/json'})
        response, error = None, None
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.args.timeout) as f:
                response = json.load(f)
        except urllib.error.HTTPError as e:
            # Do not echo provider response bodies, which may contain sensitive input.
            error = f'HTTP {e.code}'
            if e.code in [400, 401, 402, 403, 404, 422]:
                self.stop.set()
        except Exception as e:
            error = type(e).__name__
        usage = (response or {}).get('usage', {})
        known = all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in ['prompt_tokens', 'completion_tokens'])
        charge = usage['prompt_tokens'] * self.input_rate + usage['completion_tokens'] * self.output_rate if known else cap
        with self.lock:
            self.charges[call_id] = charge
            self.log({'call_id': call_id, 'event': 'settled', 'job': job, 'charge_usd': charge,
                      'usage': usage, 'error': error, 'seconds': time.time() - started,
                      'request_sha256': digest(body), 'requested_model': self.args.model,
                      'returned_model': (response or {}).get('model'),
                      'input_usd_per_million': self.args.input_usd_per_million,
                      'output_usd_per_million': self.args.output_usd_per_million})
            if charge > cap:
                self.stop.set()
                raise BudgetStop('Provider usage exceeded conservative reservation; stopped')
        write(self.root / 'raw' / f'{call_id}.json', {'job': job, 'request': body,
              'response': response, 'error': error, 'request_sha256': digest(body)})
        if error:
            raise RuntimeError(error)
        if response['choices'][0]['finish_reason'] != 'stop':
            raise ValueError('Truncated/non-stop response; not accepted')
        return json.loads(response['choices'][0]['message']['content'])
