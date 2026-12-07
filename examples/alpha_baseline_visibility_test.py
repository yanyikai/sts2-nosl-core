"""Check AlphaDefect draw-order invariance. Pass the AlphaDefect source root."""

import argparse
import os
from pathlib import Path
import sys

from alpha_baseline import public_draw_view


def check(source):
    sys.path.insert(0, str(source / "python"))
    import numpy as np
    from sts2env.protocol import ActionKind, CAND_FEATS, DecisionKind, HEADER_INTS, Obs, TokenKind, TOK_FEATS, Zone

    def make_frame(hidden_order):
        ti, tf, ci = [], [], []

        def token(kind, vocab, zone, owner=-1, aux=0):
            ti.append([kind, vocab, zone, owner, aux])
            tf.append(np.zeros(TOK_FEATS, np.float32))
            return len(ti) - 1

        token(TokenKind.GLOBAL, 1, Zone.NONE)
        known = token(TokenKind.CARD, 50, Zone.DRAW_TOP1)
        refs = {}
        for name in hidden_order:
            # All three are the same card at the same upgrade level. One has
            # an enchantment plus an attached modifier. Two are identical.
            enchanted = name == "enchanted"
            card = token(TokenKind.CARD, 51, Zone.DRAW, aux=80 if enchanted else 0)
            refs[name] = card
            if enchanted:
                child = token(TokenKind.POWER, 81, Zone.DRAW, owner=card)
                tf[child][0] = 2
        for name in hidden_order:
            preview = token(TokenKind.CARD, 51, Zone.UPGRADE_PREVIEW, aux=80 if name == "enchanted" else 0)
            tf[preview][3] = 1
            ci.append([ActionKind.SELECT_CARD, refs[name], preview, 0, 0])
        ci.append([ActionKind.SELECT_CARD, known, -1, 0, 0])
        ci.append([ActionKind.CONFIRM_SELECTION, -1, -1, 0, 0])
        header = np.zeros(HEADER_INTS, np.int32)
        header[:4] = [28, DecisionKind.CARD_SELECT, len(ti), len(ci)]
        return Obs(header, np.array(ti, np.int32), np.array(tf), np.zeros((len(ti), 2), np.float32),
                   np.array(ci, np.int32), np.zeros((len(ci), CAND_FEATS), np.float32))

    import itertools
    names = ["enchanted", "plain-a", "plain-b"]
    for panel_index, step in ((0, 0), (17, 80), (999, 1234)):
        reference, _ = public_draw_view(make_frame(names), panel_index, step)
        for permutation in itertools.permutations(names):
            raw = make_frame(permutation)
            public, actions = public_draw_view(raw, panel_index, step)
            for field in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
                np.testing.assert_array_equal(getattr(public, field), getattr(reference, field))
            assert sorted(actions) == list(range(len(raw.cand_ints)))
            for shown, original in enumerate(actions):
                kind, a, b = public.cand_ints[shown, :3]
                old_kind, old_a, old_b = raw.cand_ints[original, :3]
                assert kind == old_kind
                for new, old in ((a, old_a), (b, old_b)):
                    if new < 0:
                        assert old == new
                        continue
                    np.testing.assert_array_equal(public.tok_ints[new], raw.tok_ints[old])
                    np.testing.assert_array_equal(public.tok_feats[new], raw.tok_feats[old])
    print("PASS: 18 permutations/decision contexts, all public tensors and every legal action mapping")


def check_engine(source, host, dotnet, legacy=False):
    """Compare two real combat openings with the same hand and opposite hidden pile orders."""
    import numpy as np
    import sts2env.env as transport
    from sts2env.protocol import ActionKind, TokenKind, Zone, parse

    transport.DOTNET = dotnet
    os.environ["STS2_NO_MOVES"] = "1"
    vocab = (source / "engine/catalog/vocab.txt").read_text(encoding="utf-8-sig").splitlines()
    env = transport.Sts2Env(dll=host)

    def reset(character, fmt, seed, cards, encounter):
        spec = dict(character=character, ascension=10, seed=seed, encounter=encounter, relics=[],
                    deck=[{"id": name} for name in cards])
        env._proc.send(dict(op="reset", mode="combat", spec=spec, obs_format=fmt, snapshots=False,
                            oracle=False, privileged=False, future_content=False))
        frame = parse(env._proc.recv())
        assert not frame.tok_priv.any()
        return frame

    def play_card(obs, action_kind, name):
        action = next(j for j, row in enumerate(obs.cand_ints) if row[0] == action_kind and
                      row[1] >= 0 and vocab[obs.tok_ints[row[1], 1]] == name)
        env._proc.send(dict(op="step", action=action))
        return parse(env._proc.recv())

    try:
        for character, fmt in (("IRONCLAD", 28), ("REGENT", 20)):
            cards = ["APOTHEOSIS"] * 7 + ["DRAMATIC_ENTRANCE"] * 5
            frames = [public_draw_view(reset(character, fmt, seed, cards, "CULTISTS_NORMAL"), 0, 0)[0]
                      for seed in ("QA-INNATE-30", "QA-INNATE-174")]
            diffs = {name: int(np.count_nonzero(getattr(frames[0], name) != getattr(frames[1], name)))
                     for name in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats")}
            assert {k: v for k, v in diffs.items() if v} == ({"tok_ints": 2, "tok_feats": 6} if legacy else {})
        if not legacy:
            cards = ["THINKING_AHEAD"] * 6 + ["STRIKE_IRONCLAD"] * 3 + ["DEFEND_IRONCLAD"] * 3
            obs = reset("IRONCLAD", 28, "EXPLICITT0P01", cards, "weak")
            choice = play_card(obs, ActionKind.PLAY_CARD, "CARD.THINKING_AHEAD")
            after = play_card(choice, ActionKind.SELECT_CARD, "CARD.DEFEND_IRONCLAD")
            tops = [vocab[row[1]] for row in after.tok_ints if row[0] == TokenKind.CARD and row[2] == Zone.DRAW_TOP1]
            assert tops == ["CARD.DEFEND_IRONCLAD"]
            assert np.count_nonzero((after.tok_ints[:, 0] == TokenKind.CARD) & (after.tok_ints[:, 2] == Zone.DRAW)) == 5
        print("PASS:", "legacy innate-order counterexample" if legacy else "hidden innate cards and public selected top")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--host", type=Path, help="New v0.114.0 multi-character host for end-to-end checks")
    parser.add_argument("--legacy-host", type=Path, help="Earlier v0.114.0 host to reproduce the counterexample")
    parser.add_argument("--dotnet", type=Path, help=".NET executable used by either host")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    check(source)
    if (args.host or args.legacy_host) and not args.dotnet:
        parser.error("Real-engine checks require --dotnet")
    for host, legacy in ((args.host, False), (args.legacy_host, True)):
        if host:
            check_engine(source, host.resolve(strict=True), args.dotnet.resolve(strict=True), legacy)
