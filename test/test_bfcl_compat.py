"""Regression checks for the BFCL JSON regex performance compatibility fix."""
import itertools
import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from bfcl_cli import BFCL_JSON_PATTERN, BOUNDED_JSON_PATTERN, configure_json_parser


class ParserCompatibility(unittest.TestCase):
    def test_equivalent_spans(self):
        old = re.compile(BFCL_JSON_PATTERN, re.DOTALL)
        new = re.compile(BOUNDED_JSON_PATTERN, re.DOTALL)

        def check(text):
            a, b = old.search(text), new.search(text)
            self.assertEqual(a.span() if a else None, b.span() if b else None, repr(text))

        for length in range(7):
            for chars in itertools.product('[]{}, ', repeat=length):
                check(''.join(chars))
        rng = random.Random(42)
        for _ in range(10000):
            check(''.join(rng.choices(['{}', '{', '}', ',', '[', ']', ' ', '\n', '"abc":', '42'], k=rng.randrange(1,35))))

    def test_valid_and_truncated_arrays(self):
        from bfcl_eval.model_handler.parser.json_parser import parse_json_function_call
        configure_json_parser()
        self.assertEqual(parse_json_function_call('prefix [{"function":"f","parameters":{"x":[1,2]}}] suffix'), [{'f': {'x': [1,2]}}])
        self.assertEqual(parse_json_function_call('[' + ','.join('{"function":"f","parameters":{}}' for _ in range(300))), [])


if __name__ == '__main__':
    unittest.main()
