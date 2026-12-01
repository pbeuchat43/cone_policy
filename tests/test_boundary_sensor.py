# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Planar regressions from a rendered D455 capture on the variable-width course."""
import unittest

from cone_policy.policy import Policy


# Rounded base_link positions of six row returns in captured frame 160. The
# original depth image also contained a flat floor patch near the bumper.
ROW = ((.464,.582),(1.132,.584),(1.856,.567),(2.545,.540),(3.910,.476),(4.567,.447))
DT = 1/30


class RenderedBoundary(unittest.TestCase):
    def test_stationary_row_and_close_unclassified_obstacle(self):
        policy = Policy()
        for _ in range(4):
            decision = policy.step((0,0,0),ROW,DT)
        self.assertEqual(decision['path_mode'], 'single_boundary')
        self.assertLess(abs(decision['target'][1]), .05)
        # If the front end reports an obstacle here, the same XY coordinates
        # could belong to an actual knocked cone. Preserve its clearance.
        for _ in range(4):
            decision = policy.step((0,0,0),(*ROW,(.33,-.10)),DT)
            self.assertEqual(decision['state'], 'stopped')
        decision = policy.step((0,0,0),ROW,DT)
        self.assertEqual(decision['state'], 'stopped')

    def test_open_row_ends_before_pursuit_would_require_extrapolation(self):
        policy = Policy()
        for _ in range(4):
            policy.step((0,0,0),ROW,DT)
        last_driving_station = None
        for frame in range(1,161):
            station = frame*DT
            visible = [(x-station,y) for x,y in ROW if x-station >= .3]
            decision = policy.step((DT,0,0),visible,DT)
            if decision['state'] == 'driving':
                last_driving_station = station
        self.assertIsNotNone(last_driving_station)
        self.assertLess(last_driving_station, ROW[-1][0]-1.)
        self.assertEqual(decision['state'], 'stopped')
