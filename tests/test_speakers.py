"""Counting people from noisy voiceprints."""

import unittest

import numpy as np

from app import speakers


class SpeakerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def say(self, person, secs):
        """A voiceprint as noisy as a real one of that length."""
        v = person + self.rng.normal(0, 1, person.shape) * np.sqrt(speakers._NOISE / secs)
        return v / np.linalg.norm(v)

    def people(self, n):
        shared = self.rng.normal(0, 1, 110) * .38
        return [shared + self.rng.normal(0, 1, 110) * .92 for _ in range(n)]

    def test_short_remarks_do_not_become_extra_people(self):
        for want in (1, 2):
            right = 0
            for _ in range(20):
                who = self.people(want)
                got = speakers.group([self.say(who[i % want], 2.0) for i in range(6)], [2.0] * 6)
                right += len(set(got.tolist())) == want
            self.assertGreaterEqual(right, 15, want)

    def test_long_turns_tell_four_people_apart(self):
        who = self.people(4)
        order = [0, 1, 2, 3, 1, 0, 3, 2, 0, 2, 1, 3]
        got = speakers.group([self.say(who[i], 8.0) for i in order], [8.0] * len(order))
        self.assertEqual(got.tolist(), order)

    def test_a_cough_is_not_a_person_and_a_given_count_is_kept(self):
        a, b = self.people(2)
        vecs = [self.say(a, 30.0), self.say(a, 30.0), self.say(b, .6)]
        self.assertEqual(speakers.group(vecs, [30.0, 30.0, .6]).tolist(), [0, 0, 0])
        self.assertEqual(speakers.group(vecs, [30.0, 30.0, .6], count=2).tolist(), [0, 0, 1])

    def test_cut_where_the_voice_changes(self):
        runs = speakers._runs([(0.0, 2.0, 0), (2.1, 4.0, 1), (4.0, 4.2, 0)], 0.0, 4.2)
        self.assertEqual([r[2] for r in runs], [0, 1])
        self.assertAlmostEqual(runs[0][1], 210, delta=2)
        bond = speakers.bonds([(0, 1, 0, 0), (1, 2, 0, 1), (2, 3, 0, 0), (3, 4, 1, 0)])
        self.assertGreater(bond[0, 2], 0)
        self.assertLess(bond[0, 1], 0)
        self.assertEqual(bond[0, 3], 0)


if __name__ == "__main__":
    unittest.main()
