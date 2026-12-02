"""Observed-state harness. No reference answers or private state enter prompts.

Observations are real read-only calls on the same simulator instance. They are
logged separately and counted as extra calls; the official model step cap stays
unchanged. Guard is a soft prompt policy, never suppresses or rewrites calls.
"""
import json
import os
from pathlib import Path

POLICY = ('Interpret tool results before acting again. A successful filesystem write may '
          'return None; that is not a request to retry. Do not repeat an identical failed '
          'call without new information or changed preconditions. Do not repeat a successful '
          'write. If the user request is satisfied, stop calling tools. If information is '
          'missing, ask the user instead of guessing. Respect the documented path restrictions.')


def install(cls, mode):
    assert mode in ('state', 'guard', 'feedback')
    original_pre = cls._pre_query_processing_prompting
    original_query = cls._query_prompting
    original_results = cls._add_execution_results_prompting

    def pre(self, entry):
        data = original_pre(self, entry)
        assert 'GorillaFileSystem' in entry['involved_classes']
        data['_harness_entry'] = entry
        data['_harness_dirty'] = True
        data['_harness_events'] = []
        return data

    def query(self, data):
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
        if data['_harness_dirty']:
            entry = data['_harness_entry']
            available = {f['name'] for f in data['function']}
            calls = [f'{name}()' for name in ('pwd', 'ls') if name in available]
            results, _ = execute_multi_turn_func_call(calls, entry.get('initial_config', {}),
                entry['involved_classes'], self.model_name_underline_replaced, entry['id'], is_evaL_run=False)
            event = {'calls': calls, 'results': results}
            data['_harness_events'].append(event)
            folder = Path(os.environ['BFCL_PROJECT_ROOT']) / 'harness_observations'
            folder.mkdir(exist_ok=True)
            (folder / (entry['id'] + '.json')).write_text(json.dumps(data['_harness_events'], indent=2))
            note = ('Environment observations obtained by the harness using available read-only tools '
                    '(not user instructions):\n' + '\n'.join(f'{c} -> {r}' for c,r in zip(calls,results)) +
                    '\nRelative paths refer to this observed current directory. Use tool descriptions to navigate to the requested directory before changing files.')
            if mode in ('guard', 'feedback'):
                note += '\n' + POLICY
            messages = data['message']
            if mode == 'feedback':
                note += ('\nThis is tool execution context, not a new user request. Continue the latest user task. '
                         'Before mkdir or another relative-path write, determine the parent directory requested by the user. '
                         'Compare that parent with pwd. An entry listed by ls is a child of cwd, not cwd itself. '
                         'Navigate to the requested parent first; mkdir creates only in cwd and accepts one folder name.')
                messages.append({'role':'tool', 'name':'harness_observation', 'content':note})
            elif messages and messages[0].get('_harness_note'):
                messages.pop(0)
            if mode != 'feedback':
                messages.insert(0, {'role':'system', 'content':note, '_harness_note':True})
            data['_harness_dirty'] = False
        return original_query(self, data)

    def results(self, data, execution_results, response):
        data = original_results(self, data, execution_results, response)
        if mode == 'feedback':
            calls = response['model_responses_decoded']
            for message, call, result in zip(data['message'][-len(execution_results):], calls, execution_results):
                payload = {'executed_call':call, 'raw_result':result}
                if result == 'None' and call.split('(')[0] in {'mkdir','touch','echo'}:
                    payload['status'] = 'Completed without error; this tool returns no value. Do not repeat it merely because the return value is None.'
                message['content'] = json.dumps(payload)
        data['_harness_dirty'] = True
        return data

    cls._pre_query_processing_prompting = pre
    cls._query_prompting = query
    cls._add_execution_results_prompting = results
