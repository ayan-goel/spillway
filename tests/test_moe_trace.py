from unittest import TestCase
from bench.check_moe import expected_tokens


class MoETraceTests(TestCase):
    def test_prompt_is_teacher_forced_but_generated_ids_are_predictions(self):
        rows = [{"prompt": True, "token": 71}, {"prompt": True, "token": 50},
                {"prompt": False, "token": 123}, {"prompt": False, "token": 87}]
        self.assertEqual(expected_tokens(rows), {1: 123, 2: 87})

    def test_explicit_predictions_take_precedence_for_random_ids(self):
        rows = [{"prompt": False, "token": 10, "next": 6}, {"prompt": False, "token": 7, "next": 8}]
        self.assertEqual(expected_tokens(rows), {0: 6, 1: 8})
