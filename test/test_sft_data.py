"""Regression checks for Glaive's consecutive-assistant and clarification cases."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from prepare_sft import parse_example


class FirstDecisionTests(unittest.TestCase):
    def row(self, chat):
        tool = {'name': 'calculate', 'parameters': {'type': 'object',
                'properties': {'x': {'type': 'integer'}}, 'required': ['x']}}
        return {'system': 'Tools:\n' + json.dumps(tool), 'chat': chat}

    def call(self):
        return '<functioncall> ' + json.dumps({'name': 'calculate', 'arguments': '{"x": 2}'}) + ' <|endoftext|>'

    def test_preamble_followed_by_call_is_call(self):
        row = self.row('USER: Calculate 2\n\nASSISTANT: Let me calculate that. <|endoftext|>\n\nASSISTANT: ' + self.call())
        query, _, target, kind = parse_example(row)
        self.assertEqual(kind, 'call')
        self.assertIn('"x": 2', target)
        self.assertNotIn('Let me', target)

    def test_new_user_turn_must_not_leak_into_target(self):
        row = self.row('USER: Calculate a number\n\nASSISTANT: Which number? <|endoftext|>\n\nUSER: 2\n\nASSISTANT: ' + self.call())
        self.assertEqual(parse_example(row)[2:], ('Which number?', 'no_call'))

    def test_refusal_retained(self):
        row = self.row("USER: Book a ticket\n\nASSISTANT: Sorry, I cannot book tickets. <|endoftext|>")
        self.assertEqual(parse_example(row)[3], 'no_call')

    def test_unfulfilled_promise_excluded(self):
        row = self.row('USER: Calculate 2\n\nASSISTANT: Let me calculate that. <|endoftext|>')
        with self.assertRaisesRegex(ValueError, 'ambiguous_no_call_preamble'):
            parse_example(row)


if __name__ == '__main__':
    unittest.main()
