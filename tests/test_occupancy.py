"""
Unit tests for occupancy.py using fake detections (no video, no GPU needed).

Run from the project root:
    python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from shapely.geometry import box as shapely_box  # noqa: E402
from occupancy import OCCUPIED, VACANT, OccupancyManager, Table, load_zones, save_zones  # noqa: E402

FPS = 25
# Tabletop 100 x 60 px  ->  shorter side 60  ->  default seating band = 0.5 * 60 = 30 px
TABLE = {"id": "T1", "polygon": [[100, 100], [200, 100], [200, 160], [100, 160]]}


def person(track_id, x1, y1, w=40, h=80):
    return {"track_id": track_id, "box": (x1, y1, x1 + w, y1 + h), "conf": 0.9}


def run(manager, start, end, make_dets):
    """Feed frames from video time start..end; make_dets(t) returns that frame's detections.
    Returns a list of (t, state) per frame and all events."""
    states, events = [], []
    for f in range(round(start * FPS), round(end * FPS)):
        t = f / FPS
        _, ev = manager.update(make_dets(t), t)
        events += ev
        states.append((t, manager.tables[0].state))
    return states, events


def state_at(states, t):
    return min(states, key=lambda s: abs(s[0] - t))[1]


class SeatedBesideTable(unittest.TestCase):
    """Problem 1: a guest sitting NEXT to the tabletop must occupy the table."""

    def test_box_outside_tabletop_but_inside_seating_area(self):
        table = Table(TABLE["id"], TABLE["polygon"])
        seated = person(1, 205, 90)["box"]                      # right of the tabletop
        self.assertEqual(table.poly.intersection(shapely_box(*seated)).area, 0)   # no tabletop overlap at all
        self.assertGreaterEqual(table.match_score(seated), config.MATCH_MIN_SCORE)

    def test_occupied_after_2_seconds(self):
        mgr = OccupancyManager([TABLE])
        # seated person with +-1 px detection jitter
        states, events = run(mgr, 0, 4, lambda t: [person(1, 205 + (int(t * FPS) % 2), 90)])
        self.assertEqual(state_at(states, 1.9), VACANT)
        self.assertEqual(state_at(states, 2.1), OCCUPIED)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["new_state"], OCCUPIED)
        self.assertAlmostEqual(events[0]["video_time"], 0.0)     # arrival back-dated to first sighting


class WalkingPast(unittest.TestCase):
    """Problem 2: people walking past (through the seating area) must not occupy the table."""

    def check_walker(self, speed_px_s):
        mgr = OccupancyManager([TABLE])
        # walker 40x100 px crosses the table area from left to right
        states, events = run(mgr, 0, 8, lambda t: [person(5, -20 + speed_px_s * t, 70, h=100)])
        self.assertTrue(all(s == VACANT for _, s in states), f"walker at {speed_px_s}px/s occupied the table")
        self.assertEqual(events, [])

    def test_normal_walk(self):
        self.check_walker(60)          # ~0.6 box heights per second

    def test_slow_stroll(self):
        self.check_walker(15)          # 0.3 box heights in 2 s (> 0.15 limit)

    def test_person_standing_still_far_away_is_ignored(self):
        mgr = OccupancyManager([TABLE])
        states, _ = run(mgr, 0, 5, lambda t: [person(9, 400, 300)])
        self.assertTrue(all(s == VACANT for _, s in states))


class ShiftingInSeat(unittest.TestCase):
    """Small movements and short detection drop-outs must not free an occupied table."""

    def test_stays_occupied(self):
        mgr = OccupancyManager([TABLE])

        def dets(t):
            if t < 10:
                return [person(1, 205, 90)]                      # sits still -> occupied
            if 15 <= t < 16.5:
                return []                                        # occluded for 1.5 s
            if t < 30:
                # leans / shifts by up to 0.5 box heights every few seconds (moving!)
                shift = 40 * ((int(t) % 4) / 3)
                return [person(1, 205 + shift * 0.5, 90 - shift * 0.25)]
            return []                                            # leaves at t = 30

        states, events = run(mgr, 0, 40, dets)
        self.assertTrue(all(s == OCCUPIED for t, s in states if 2.1 <= t < 34.9),
                        "table flickered to VACANT while the guest was still there")
        self.assertEqual(state_at(states, 35.2), VACANT)         # 5 s after the guest left
        self.assertEqual([e["new_state"] for e in events], [OCCUPIED, VACANT])
        self.assertAlmostEqual(events[1]["duration"], 30 - 1 / FPS, places=2)   # dwell time


class Assignment(unittest.TestCase):
    def test_person_goes_to_best_table_only(self):
        left = {"id": "L", "polygon": [[100, 100], [200, 100], [200, 160], [100, 160]]}
        right = {"id": "R", "polygon": [[260, 100], [360, 100], [360, 160], [260, 160]]}
        mgr = OccupancyManager([left, right])
        matches = mgr.assign([person(3, 200, 90)], 0)            # x 200-240: 30 px in L band, 10 px in R band
        self.assertEqual(matches[3]["table"], "L")
        self.assertEqual(mgr.tables[1].track_ids, set())

    def test_score_below_minimum_is_not_matched(self):
        mgr = OccupancyManager([TABLE])
        matches = mgr.assign([person(4, 226, 90)], 0)            # only 4 px of 40 inside the band
        self.assertLess(matches[4]["score"], config.MATCH_MIN_SCORE)
        self.assertIsNone(matches[4]["table"])

    def test_buffer_zero_means_tabletop_only(self):
        mgr = OccupancyManager([dict(TABLE, buffer=0.0)])
        self.assertIsNone(mgr.assign([person(1, 205, 90)], 0)[1]["table"])


class ZoneFiles(unittest.TestCase):
    def setUp(self):
        self.old_dir = config.ZONES_DIR
        config.ZONES_DIR = Path(tempfile.mkdtemp())

    def tearDown(self):
        config.ZONES_DIR = self.old_dir

    def test_old_file_without_buffer_uses_default(self):
        (config.ZONES_DIR / "cafe video.json").write_text(json.dumps(
            {"frame_size": [854, 480], "tables": [TABLE]}))
        zones = load_zones("cafe video.mp4", (854, 480))
        self.assertEqual(zones["tables"][0]["buffer"], config.SEAT_BUFFER_RATIO)
        self.assertEqual(zones["settings"], {})

    def test_buffer_and_overrides_round_trip(self):
        save_zones("cafe video.mp4", [854, 480], [dict(TABLE, buffer=1.2)],
                   {"match_min_score": 0.3, "enter_seconds": 3, "exit_seconds": None})
        zones = load_zones("cafe video.mp4", (854, 480))
        self.assertEqual(zones["tables"][0]["buffer"], 1.2)
        self.assertEqual(zones["settings"], {"match_min_score": 0.3, "enter_seconds": 3.0})
        mgr = OccupancyManager(zones)
        self.assertEqual((mgr.match_min_score, mgr.enter_s, mgr.exit_s), (0.3, 3.0, config.VACATE_AFTER_S))

    def test_scaling_to_other_resolution(self):
        save_zones("v.mp4", [100, 100], [{"id": "T1", "polygon": [[10, 10], [50, 10], [50, 50]]}])
        zones = load_zones("v.mp4", (200, 300))
        self.assertEqual(zones["tables"][0]["polygon"][1], [100.0, 30.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
