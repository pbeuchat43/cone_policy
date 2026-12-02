# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import unittest
from unittest.mock import patch

import numpy as np

from cone_policy.policy import Policy


class ContinuedGeometry(unittest.TestCase):
    landmarks = np.array([[0., .6], [.02, -.6], [.56, .6], [.60, -.6]])

    def acquired(self, adaptive=False):
        car = Policy(1., adaptive, continuation_enabled=True)
        for x in (0., .01, .02):
            result = car.step([.01, 0., 0.], self.landmarks - [x, 0.], .05)
        self.assertEqual(result['path_mode'], 'bilateral_delaunay')
        return car, result

    def unavailable(self):
        self.enterContext(patch('cone_policy.policy._search_gate_paths', return_value=(None, {})))
        self.enterContext(patch('cone_policy.policy.single_boundary', return_value=None))

    def test_reuses_only_a_moving_verified_endpoint(self):
        car, last = self.acquired()
        self.unavailable()
        for i in (1, 2):
            observations = self.landmarks - [.02 + i*.01, 0.]
            got = car.step([.01, 0., 0.], observations, .05)
            self.assertEqual(got['path_mode'], 'path_continuation')
            self.assertEqual(got['cone_contact']['selected_sweep'], 'clear')
            np.testing.assert_allclose(got['path'][-1], np.array(last['path'][-1]) - [i*.01, 0.])
            self.assertAlmostEqual(got['continuation_age_s'], i*.05)
            self.assertGreater(got['speed_m_per_s'], 0.)
            self.assertLessEqual(got['speed_m_per_s'], .4)
        self.assertEqual(car.step([0., 0., 0.], observations, .05)['state'], 'stopped')
        self.assertEqual(car.step([.01, 0., 0.], observations, .05)['state'], 'stopped')

    def test_one_visible_side_cannot_corroborate_a_bilateral_path(self):
        car, _ = self.acquired()
        self.unavailable()
        self.assertEqual(car.step([.01, 0., 0.], self.landmarks[[0, 2]] - [.03, 0.], .05)['state'], 'stopped')

    def test_expires_even_with_perfect_observations(self):
        car, _ = self.acquired(adaptive=True)
        self.unavailable()
        for i in range(1, 42):
            got = car.step([.004, 0., 0.], self.landmarks - [.02+i*.004, 0.], .05)
            self.assertEqual(got['state'], 'driving' if i <= 40 else 'stopped')

    def test_residual_is_against_original_coordinates(self):
        car, _ = self.acquired()
        self.unavailable()
        for i in range(1, 7):
            got = car.step([.01, 0., 0.], self.landmarks - [.02+i*.01, 0.] + [0., i*.02], .05)
        self.assertEqual(got['state'], 'stopped')

    def test_new_obstacle_braking_distance_and_pose_loss_each_veto(self):
        cars = [self.acquired()[0] for _ in range(3)]
        self.unavailable()
        points = self.landmarks - [.03, 0.]
        obstructed = np.vstack((points, [.25, 0.]))
        blocked = cars[0].step([.01, 0., 0.], obstructed, .05)
        self.assertEqual(blocked['state'], 'stopped')
        self.assertEqual(blocked['cone_contact']['rejected_sweeps']['cone_center_in_footprint'], 1)
        self.assertIsNone(blocked['cone_contact']['selected_sweep'])
        # At 2 m/s the car cannot brake inside this short path even at zero command delay.
        self.assertEqual(cars[1].step([.10, 0., 0.], self.landmarks - [.12, 0.], .05)['state'], 'stopped')
        self.assertEqual(cars[2].step(None, points, .05)['state'], 'stopped')
        self.assertEqual(cars[2].step([.01, 0., 0.], points, .05)['state'], 'stopped')

    def test_normal_acquisition_takes_precedence(self):
        car, _ = self.acquired()
        with patch('cone_policy.policy._search_gate_paths', return_value=(None, {})), patch('cone_policy.policy.single_boundary', return_value=None):
            self.assertEqual(car.step([.01, 0., 0.], self.landmarks - [.03, 0.], .05)['path_mode'], 'path_continuation')
        self.assertEqual(car.step([.01, 0., 0.], self.landmarks - [.04, 0.], .05)['path_mode'], 'bilateral_delaunay')


if __name__ == '__main__':
    unittest.main()
