"""One SpireNet v2.1 single-environment actor shared by both timing hosts."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np


@dataclass
class TimingPolicy:
    actor: object
    tokenizer: object
    history: object
    cycle: object
    extra: dict
    cards: dict

    @property
    def vocab(self):
        return self.tokenizer.vocab

    def reset(self):
        if self.history is not None:
            self.history.clear()
        self.cycle.clear()

    def choose(self, frame) -> int:
        encoded = self.tokenizer.encode_batch([frame], sort=True)
        sample = encoded.sample(0)
        if self.history is not None:
            encoded.history[0] = self.history.observe(frame)
        self.cycle.observe(frame, sample)
        handle = self.actor.launch_encoded(encoded, 0, 1, np.array([frame.n_actions], dtype=np.int64))
        result = self.actor.finish(handle)
        row = int(result.actions[0])
        if not 0 <= row < frame.n_actions or row in self.cycle.active_bans or not np.isfinite(result.logits[0, row]):
            raise ValueError(f"Invalid greedy action at decision {frame.step_id}")
        if self.history is not None:
            self.history.record(frame, sample, row)
        self.cycle.record(frame, row)
        return row


def make_policy(base: Path) -> TimingPolicy:
    source = base / "original/spirenet-2.1"
    sys.path.insert(0, str(source / "py"))
    from spire_baseline import RELEASE_MANIFEST_SHA256, verify_hash
    import torch
    from spire.actor import TorchPolicy
    from spire.cycle import CycleBan
    from spire.evalpanel import load_policy_net
    from spire.history import PublicHistory
    from spire.removal import load_rule

    manifest = source / "models/manifest.json"
    verify_hash(manifest, RELEASE_MANIFEST_SHA256)
    model = next(row for row in json.loads(manifest.read_bytes())["models"] if row["character"] == "IRONCLAD")
    weights = base / "weights" / model["file"]
    verify_hash(weights, model["sha256"])
    catalog = source / "host/vocab/catalog.json"
    torch.set_num_threads(1)
    net, tok, version, extra = load_policy_net(weights, device="cpu", weights="ema",
                                             vocab_path=source / "host/vocab/vocab.json", catalog_path=catalog)
    if version != 41954 or not tok.config.cycle_ban or tok.config.rules_mode not in ("teach", "free"):
        raise ValueError("Expected the released v41954 Ironclad checkpoint with cycle and removal-rule support")
    ratings = source / "py/configs/removal-ratings.json"
    tok.config = replace(tok.config, commit_select=True, removal_rule=True, removal_ratings=str(ratings),
                         rules_mode="free")
    net.rules_mode = "free"
    cycle = CycleBan(tok.vocab, commit_select=True, removal=load_rule(tok.vocab, ratings), mode="free",
                     mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
                     mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card)
    history = PublicHistory(tok.width) if tok.config.public_history else None
    actor = TorchPolicy(net, tok, mode="greedy", version=version, use_graphs=False)
    return TimingPolicy(actor, tok, history, cycle, extra, json.loads(catalog.read_bytes())["categories"]["card"])
