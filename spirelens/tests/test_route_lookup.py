"""Map history lookup contract, using a real public A10 MAP observation and isolated tables."""
import base64
import copy
import gzip
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import route_history as history
from frame_extractor import extract_public_state
from spire.proto import parse_frame
from spire.schema import ActionCol, G, Kind, MapNodeCol, SeatCol, Table, Verb
from spire.vocab import Vocab


def row(**overrides):
    r = dict(n=100, reach=80, clear=60, hp_n=78, hp_lo=23, hp_med=48, hp_hi=75,
             reach_ci=[.71, .87], clear_ci=[.50, .70], after_ci=[.64, .84])
    return {**r, **overrides}


class RouteLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = Vocab.load(ROOT / "vocab/vocab.json")
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as stream:
            sample = json.load(stream)["MAP"]
        cls.raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])

    def setUp(self):
        f = parse_frame(self.raw)
        self.state, _ = extract_public_state(f, self.vocab, None)
        self.tables = {t: f.table(t).copy() for t in (Table.ACTIONS, Table.MAP_NODES, Table.SEATS)}
        self.frame = SimpleNamespace(kind=f.kind, gvals=list(f.gvals), vocab_hash=f.vocab_hash,
                                     table=self.tables.__getitem__)
        self.routes = dict(is_map_decision=True, recommended_branch_key="map_r1_c3",
                           branches=[dict(action_idx=i, node_row=1, node_col=c, point_type="MONSTER",
                                          branch_score=i / 4, key=f"map_r1_c{c}")
                                     for i, c in enumerate([1, 3, 4, 6])])
        self.key = "IRONCLAD|1|0|Monster|0|3|0"
        self.table = dict(schema=1, game="v0.114.0", ascension=10, vocab_hash=2195210197, source="observed_next_node",
                          min_n=60, min_door=40, rows={self.key: row()})
        self.path = io.BytesIO()
        self.path.stat = lambda: SimpleNamespace(st_mtime_ns=1, st_size=len(self.path.getvalue()))
        replacement = patch.object(history, "TABLE", self.path)
        replacement.start()
        self.addCleanup(replacement.stop)
        self.addCleanup(history._read.cache_clear)

    def save(self):
        self.path.seek(0)
        self.path.truncate()
        with gzip.open(self.path, "wt", encoding="utf-8") as stream:
            json.dump(self.table, stream)
        self.path.seek(0)
        history._read.cache_clear()

    def lookup(self, lang="zh"):
        return history.with_route_history(self.frame, self.state, self.routes, lang, self.vocab)

    def first(self, lang="zh"):
        return self.lookup(lang)["branches"][0]["history"]

    def test_joint_counts_not_a_product_and_duplicate_nodes_share_one_cohort(self):
        self.save()
        before = copy.deepcopy(self.routes)
        result = self.lookup()
        self.assertEqual(before, self.routes)
        self.assertEqual(result["recommended_branch_key"], "map_r1_c3")
        self.assertEqual(result["history"]["groups"], 1)
        self.assertIn("因果", result["history"]["scope"])
        self.assertEqual([b["branch_score"] for b in result["branches"]], [0, .25, .5, .75])
        for branch in result["branches"]:
            h = branch["history"]
            self.assertEqual((h["key"], h["match_level"]), (self.key, 0))
            self.assertEqual((h["reach_rate"], h["after_rate"], h["clear_rate"]), (.8, .75, .6))
            self.assertIn("60/80", h["detail"])
            self.assertIn("60/100", h["line"])
            self.assertIn("23/48/75", h["detail"])
            self.assertIn("78", h["detail"])
        self.assertIn("no potions", self.first("en")["match"])
        self.assertIn("95% Wilson", self.first("en")["detail"])
        # Caller-owned JSON cannot modify either another branch or the cached cohort.
        result["branches"][0]["history"]["clear_ci"][0] = 0
        self.assertEqual(result["branches"][1]["history"]["clear_ci"][0], .5)
        self.assertEqual(self.first()["clear_ci"][0], .5)
        json.dumps(result, allow_nan=False)

    def test_ordered_relaxation_never_crosses_class_act_or_node(self):
        prefix = "IRONCLAD|1|0|Monster|0|"
        self.table["rows"] = {prefix + k: row() for k in ("3|*", "H|*", "*|*")}
        for level, suffix in enumerate(("3|*", "H|*", "*|*"), 1):
            self.save()
            h = self.first()
            self.assertEqual((h["key"], h["match_level"]), (prefix + suffix, level))
            self.assertIn("药", h["match"])
            del self.table["rows"][prefix + suffix]
        self.table["rows"] = {k: row() for k in ("SILENT|1|0|Monster|0|*|*", "IRONCLAD|2|0|Monster|0|*|*",
                                                  "IRONCLAD|1|0|Unknown|0|*|*", "IRONCLAD|1|0|Monster|1|*|*")}
        self.save()
        self.assertEqual(self.first()["status"], "sparse")

    def test_band_potion_hp_and_double_boss_boundaries(self):
        self.state.update(act_index=2, bosses_won=3, act_floor=16, potions=["FIRE_POTION"])
        g = self.frame.gvals
        g[G.ACT_INDEX], g[G.BOSSES_WON], g[G.ACT_FLOOR] = 2, 3, 16
        action = self.tables[Table.ACTIONS][0]
        node = self.tables[Table.MAP_NODES][action[ActionCol.SRC_ROW]]
        node[MapNodeCol.POINT_TYPE] = self.vocab.id("enum:MapPointType", "Boss")
        self.routes["branches"][0]["point_type"] = "BOSS"
        for hp, band in ((1, 0), (20, 1), (39, 1), (40, 2), (60, 3), (80, 3)):
            self.state["hp"] = hp
            self.tables[Table.SEATS][0, SeatCol.HP] = hp
            key = f"IRONCLAD|3|1|Boss|4|{band}|1"
            self.table["rows"] = {key: row()}
            self.save()
            self.assertEqual(self.first()["key"], key)
            self.assertIn("第二个 Boss", self.first()["detail"])
            self.assertIn("both bosses", self.lookup("en")["history"]["scope"])
        self.state["bosses_won"] = g[G.BOSSES_WON] = 2
        self.assertEqual(self.first()["status"], "sparse")

    def test_guardrails_no_zero_fill_or_synthetic_dp_actions(self):
        self.save()
        for bad in (dict(action_idx=-1), dict(action_idx=99), dict(node_col=7), dict(point_type="SHOP")):
            with patch.dict(self.routes["branches"][0], bad):
                self.assertNotIn("clear_rate", self.first())
        for field, bad in ((G.N_SEATS, 2), (G.ASCENSION, 9), (G.IN_COMBAT, 1),
                           (G.GAME_MODE, self.vocab.id("enum:GameMode", "Daily"))):
            old = self.frame.gvals[field]
            self.frame.gvals[field] = bad
            self.assertNotIn("clear_rate", self.first())
            self.frame.gvals[field] = old
        self.tables[Table.ACTIONS][0, ActionCol.VERB] = Verb.END_TURN
        self.assertNotIn("clear_rate", self.first())
        self.frame.kind = Kind.REST
        self.assertEqual(self.lookup()["history"]["groups"], 0)

    def test_missing_invalid_sparse_and_mismatched_assets(self):
        with patch.object(self.path, "stat", side_effect=FileNotFoundError):
            self.assertEqual(self.first()["status"], "unavailable")
        self.path.write(b"broken")
        self.path.seek(0)
        self.assertEqual(self.first()["status"], "unavailable")
        for key, value in (("schema", 2), ("game", "v0.111.1"), ("vocab_hash", -2099757099), ("ascension", 0),
                           ("source", "synthetic")):
            with patch.dict(self.table, {key: value}):
                self.save()
                self.assertNotIn("clear_rate", self.first())
        for bad in (dict(n=59), dict(clear=81), dict(hp_n=39), dict(hp_n=81), dict(hp_hi=20),
                    dict(clear_ci=[.7, .9]), dict(after_ci=[0, float("nan")]), dict(hp_med=None)):
            self.table["rows"] = {self.key: row(**bad)}
            self.save()
            self.assertNotIn("clear_rate", self.first())
        self.table["rows"] = {self.key: row(clear=0, after_ci=[0, .05], clear_ci=[0, .04])}
        self.save()
        self.assertEqual(self.first()["clear_rate"], 0)

    def test_noop_outside_map(self):
        for obj in (None, {}, {"is_map_decision": False, "branches": [{}]}):
            self.assertIs(history.with_route_history(self.frame, self.state, obj, "en", self.vocab), obj)


if __name__ == "__main__":
    unittest.main()
