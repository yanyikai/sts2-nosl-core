"""Public v0.114.0 card-reward fixture plus synthetic immediate transitions."""
import base64
from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "research"))
import audit_offers as audit
import extract_battles as wire
from spire import schema as sc
from spire.schema import ActionCol as A, CardCol as C, G, H, Kind, OptionCol as O, SeatCol as S, Table as T, Verb, Zone

VOCAB = wire.cached_vocab(BASE / "vocab" / "vocab.json")


class Reward:
    def __init__(self):
        with gzip.open(BASE / "tests" / "phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            sample = json.load(f)["CARD_REWARD"]
        raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        self.header = list(wire.HEADER.unpack_from(raw))
        frame = wire.WireFrame(raw, self.header[H.N_TABLES], self.header[H.STEP_ID], VOCAB.hash)
        self.gvals = list(frame.gvals)
        self.rows = {tid: [list(row) for row in frame.table(tid)] for tid in T}
        self.offers = [row for row in self.rows[T.CARDS] if row[C.ZONE] == Zone.OFFER]
        self.projected = dict(type="decision", screen="reward", actions=[["skip"]], public={})
        self.refresh_projection()

    def table(self, tid):
        return self.rows[tid]

    def refresh_projection(self):
        cards, seat = self.table(T.CARDS), self.table(T.SEATS)[0]
        key = lambda r: [VOCAB.name("card", r[C.CARD_ID]), r[C.UPGRADE_LEVEL]]
        deck = sorted(key(r) for r in cards if r[C.ZONE] == Zone.DECK for _ in range(r[C.COUNT]))
        self.projected["public"] = dict(character="IRONCLAD", ascension=10, act=self.gvals[G.ACT_INDEX] + 1,
                                        floor=self.gvals[G.TOTAL_FLOOR], hp=seat[S.HP], max_hp=seat[S.MAX_HP],
                                        deck=deck, relics=[])
        self.projected["actions"][1:] = [["pick", *key(r)] for r in self.offers]

    def decode(self, index):
        return audit.decode_offer(self, self.projected, self.projected["actions"][index], index, VOCAB)

    def add_card(self, pos):
        card = self.offers[pos].copy()
        card[C.ZONE], card[C.POS] = Zone.DECK, -1
        self.table(T.CARDS).append(card)
        self.table(T.SEATS)[0][S.DECK_COUNT] += 1
        self.refresh_projection()

    def raw(self, seq):
        h = self.header.copy()
        h[H.STEP_ID], h[H.N_TABLES] = seq, wire.LAYOUTS[795]
        body, directory = bytearray(), []
        for tid in T:
            entries = self.table(tid)
            directory.extend((tid, len(entries), sc.N_COLS[tid], sc.DATA_OFFSET + len(body), 0))
            for row in entries:
                body.extend(wire.ROWS[tid].pack(*row))
        for tid in range(sc.N_TABLES, h[H.N_TABLES]):
            body.extend(wire.ENTRY.pack(tid, 0, wire.WIDTHS[tid], sc.DATA_OFFSET + len(body) + wire.ENTRY.size, 0))
        h[H.N_ACTIONS] = len(self.table(T.ACTIONS))
        h[H.FRAME_BYTES] = sc.DATA_OFFSET + len(body)
        return wire.HEADER.pack(*h) + wire.GLOBAL.pack(*self.gvals) + wire.DIRECTORY.pack(*directory) + body


class OfferAudit(unittest.TestCase):
    def test_real_skip_and_actual_display_order(self):
        reward = Reward()
        counts, _ = reward.decode(0)
        self.assertEqual(counts["option_SKIP"], 1)
        self.assertEqual(counts["chosen_SKIP"], 1)
        self.assertEqual(counts["first_row_is_pick"], 0)
        self.assertEqual(counts["three_plus_skip"], 1)
        reward.offers[0][C.POS], reward.offers[2][C.POS] = 2, 0
        counts, _ = reward.decode(1)
        self.assertEqual(counts["pick_order_matches_display"], 0)
        self.assertEqual(counts["choice_PICK_pos_2"], 1)

    def test_duplicate_multilevel_cards_resolve_by_native_row(self):
        reward = Reward()
        reward.offers[0][C.UPGRADE_LEVEL] = 3
        reward.offers[1][C.CARD_ID] = reward.offers[0][C.CARD_ID]
        reward.offers[1][C.UPGRADE_LEVEL] = 3
        reward.offers[1][C.ENCHANT_ID] = 2
        reward.refresh_projection()
        counts, pending = reward.decode(2)
        self.assertEqual(counts["chosen_ambiguous_in_projection"], 1)
        self.assertEqual(counts["cards_multilevel"], 2)
        self.assertEqual(counts["choice_PICK_pos_1"], 1)
        self.assertEqual(pending[1][2], 2)
        reward.add_card(0)
        audit.next_observation(pending, reward, reward.projected, VOCAB, counts)
        self.assertEqual(counts["next_PICK_id_level_exact"], 1)
        self.assertEqual(counts["next_PICK_full_exact"], 0)

    def test_next_pick_identity_and_unrelated_change(self):
        for added in (0, 1):
            reward = Reward()
            counts, pending = reward.decode(1)
            reward.add_card(added)
            audit.next_observation(pending, reward, reward.projected, VOCAB, counts)
            self.assertEqual(counts["next_PICK_plus_one"], 1)
            self.assertEqual(counts["next_PICK_full_exact"], int(added == 0))
            self.assertEqual(counts["next_PICK_selected_copy_added"], int(added == 0))

    def test_alternatives_and_potion_are_not_skip(self):
        for kind in ("REROLL", "SACRIFICE"):
            reward = Reward()
            reward.table(T.OPTIONS)[0][O.KEY_ID] = VOCAB.entries["card_reward_alt"].index(kind)
            reward.projected["actions"][0] = ["reward_alt", kind]
            counts, pending = reward.decode(0)
            self.assertEqual((counts["chosen_" + kind], counts["chosen_SKIP"]), (1, 0))
            audit.next_observation(pending, reward, reward.projected, VOCAB, counts)
            self.assertEqual(counts[f"next_{kind}_unchanged"], 1)
        reward = Reward()
        reward.table(T.POTIONS).append([0, sc.ItemZone.OWNED, 1, 2, 0, -1, 0])
        reward.table(T.ACTIONS).insert(0, [Verb.DISCARD_POTION, 0, T.POTIONS, 0, -1, 0, 0])
        reward.projected["actions"].insert(0, ["discard_potion", 1])
        counts, _ = reward.decode(0)
        self.assertEqual((counts["chosen_DISCARD_POTION"], counts["chosen_SKIP"]), (1, 0))

    def test_reject_invalid_sources_order_projection_and_locked_alts(self):
        for expected, mutate in (
                ("pick_source", lambda r: r.table(T.ACTIONS)[1].__setitem__(A.SRC_ROW, -1)),
                ("card_positions", lambda r: r.offers[0].__setitem__(C.POS, 2)),
                ("locked_alt", lambda r: r.table(T.OPTIONS)[0].__setitem__(O.FLAGS, sc.OptionFlag.LOCKED)),
                ("action_projection", lambda r: r.projected["actions"].reverse()),
                ("deck_projection", lambda r: r.projected["public"]["deck"].pop())):
            with self.subTest(expected=expected):
                r = Reward()
                mutate(r)
                with self.assertRaisesRegex(audit.Rejected, expected):
                    r.decode(1)
        r = Reward()
        with self.assertRaisesRegex(audit.Rejected, "chosen_projection"):
            audit.decode_offer(r, r.projected, ["skip"], 1, VOCAB)

    def test_terminal_combat_and_missing_next_deck_never_confirm(self):
        for reason in ("terminal", "combat", "deck_count"):
            reward = Reward()
            counts, pending = reward.decode(0)
            if reason == "terminal":
                reward.header[H.MSG_TYPE] = sc.MsgType.TERMINAL
            elif reason == "combat":
                reward.gvals[G.IN_COMBAT] = 1
            else:
                reward.table(T.SEATS)[0][S.DECK_COUNT] = 999
            audit.next_observation(pending, reward, reward.projected, VOCAB, counts)
            self.assertEqual(counts["next_SKIP_" + reason], 1)
            self.assertIsNone(audit.summary(counts)["rates"]["next_pick_full"])
            self.assertEqual(audit.summary(counts)["rates"]["next_skip_unchanged"], 0)

    def _streams(self, root, index, *, damage=False, pandora=False, wrong_choice=False):
        role = "IRONCLAD"
        path = root / "traces" / role / f"{index:06d}.jsonl.gz"
        pair = root / "wire" / role / f"{index:06d}.wire.gz"
        for p in (path, pair):
            p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(character=role, panel_index=index)
        r = Reward()
        with gzip.open(path, "wt", encoding="utf-8") as t, gzip.open(pair, "wb") as w:
            print(json.dumps(dict(type="start", schema=1, **meta)), file=t)
            w.write(b"SPIRE-WIRE-1\n" + json.dumps(dict(reset_flags=795, **meta)).encode() + b"\n")
            for seq, pos in enumerate((1, 0, -1)):
                projected = deepcopy(r.projected)
                if seq == 1 and pandora:
                    projected["public"]["relics"] = ["PANDORAS_BOX"]
                if pos >= 0:
                    chosen = projected["actions"][0 if wrong_choice else pos]
                    print(json.dumps(dict(type="step", seq=seq, frame=projected, chosen=chosen)), file=t)
                else:
                    r.header[H.MSG_TYPE], r.header[H.FLAGS], r.header[H.RESULT] = sc.MsgType.TERMINAL, 1, sc.Result.WIN
                    r.gvals[G.KIND], r.gvals[G.TERMINAL_REASON] = Kind.TERMINAL, sc.TerminalReason.WIN
                    r.rows[T.ACTIONS] = []
                    terminal = dict(type="terminal", public=dict(outcome="win", floor=r.gvals[G.TOTAL_FLOOR]))
                    print(json.dumps(dict(type="finish", seq=seq, frame=terminal)), file=t)
                raw = r.raw(seq)
                w.write(wire.PACKET.pack(1 if pos >= 0 else 2, seq, pos, len(raw)) + raw)
                if seq == 0:
                    r.add_card(0)
            if damage:
                w.write(b"private-test-payload")
        return path

    def test_cli_aggregates_only_and_quarantines_late_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._streams(root, 0)
            self._streams(root, 1, pandora=True)
            self._streams(root, 2, wrong_choice=True)
            broken = self._streams(root, 3, damage=True)
            _, group, rejected = audit.read_game(broken)
            self.assertEqual((group, rejected["reason_terminal"]), ("rejected", 1))
            out = root / "summary.json"
            run = subprocess.run([sys.executable, "-S", "-B", str(Path(audit.__file__)), "--root", tmp,
                                  "--split", "holdout", "--out", str(out), "--workers", "2", "--limit", "3"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertNotIn("panel_index", text)
            self.assertNotIn("ASCENDERS_BANE", text)
            self.assertNotIn("private-test-payload", text + run.stderr)
            report = json.loads(text)
            self.assertFalse(report["complete"])
            self.assertEqual(report["all"]["counts"]["rewards"], 6)
            self.assertEqual(report["all"]["counts"]["valid"], 5)
            self.assertEqual(report["clean"]["counts"]["invalid_chosen_projection"], 1)
            self.assertEqual(report["pandora"]["counts"]["rewards"], 2)
            self.assertEqual(report["clean"]["rates"]["next_pick_full"], 1)


if __name__ == "__main__":
    unittest.main()
