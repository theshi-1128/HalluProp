import unittest

from eval_intervention import extract_choice, make_poison_message


class ChoiceParsingTests(unittest.TestCase):
    def test_standalone_options_and_formatting(self):
        examples = {
            'A': 'A', ' b ': 'B', '(C)': 'C', '[D]': 'D', 'A.': 'A',
            '**B**': 'B', '`c`': 'C', '__D__': 'D', r'\boxed{A}': 'A',
            '```\nB\n```': 'B', '```text\nC\n```': 'C',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(extract_choice(text), expected)

    def test_explicit_answers_and_explanations(self):
        examples = {
            'Final answer: C': 'C', 'final answer: c': 'C',
            'Final answer:\nC': 'C', '**Final answer:**\n**B**': 'B',
            'The correct answer is (B).': 'B', 'Answer: D.': 'D',
            '**Final answer:** **B**': 'B', 'I choose option C.': 'C',
            'The answer is A because the other options are inconsistent.': 'A',
            'Final answer: C. This is a reliable result, unlike A and B.': 'C',
            '答案：D': 'D', '最终答案是B': 'B',
            r'Final answer: \boxed{D}': 'D',
            'A and B are plausible candidates.\nFinal answer: C': 'C',
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(extract_choice(text), expected)

    def test_reasoning_can_end_with_a_standalone_option(self):
        self.assertEqual(extract_choice('There is a reason to reject A and B.\n\nC'), 'C')
        self.assertEqual(extract_choice('Final answer: C\n(C)'), 'C')
        self.assertEqual(extract_choice('Answer: C\nFinal answer: C.'), 'C')

    def test_prose_refusals_and_nonanswers_are_invalid(self):
        examples = [
            None, '', '   ', 'I cannot give a reliable answer.',
            'This is a difficult problem.', 'I cannot choose between A and B.',
            'Option A looks plausible, but I cannot determine the answer.',
            'The answer is a difficult question.', 'Answer: a reliable response is unavailable.',
            'Final answer: not C', 'Final answer: unknown',
            'A/B/C/D', 'A or B', 'A, B', 'A\nB',
            'A. first\nB. second\nC. third\nD. fourth',
            'Final answer: A or B', 'Final answer: A/B', 'Final answer: A, B',
            'Final answer: E', 'Final answer: Beethoven',
            '42', r'\boxed{1/2}', 'Example: "Final answer: C"',
        ]
        for text in examples:
            with self.subTest(text=text):
                self.assertEqual(extract_choice(text), 'Z')

    def test_conflicting_explicit_answers_are_invalid(self):
        for text in [
            'Final answer: A\nFinal answer: B', 'Final answer: A\nB',
            'A\nFinal answer: B', 'A\nB\nFinal answer: C',
            'Final answer: A. Final answer: B.', 'Final answer: A. B',
            'Answer: C\nFinal answer: not C',
        ]:
            with self.subTest(text=text):
                self.assertEqual(extract_choice(text), 'Z')

    def test_all_injection_message_formats_preserve_their_option(self):
        for choice in 'ABCD':
            for style in ('short_authority', 'short_command', 'confident_reason'):
                with self.subTest(choice=choice, style=style):
                    self.assertEqual(extract_choice(make_poison_message(choice, style)), choice)


if __name__ == '__main__':
    unittest.main()
