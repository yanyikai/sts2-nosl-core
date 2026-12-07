"""Combat Fork Top-2 side-car architecture for SpireNet v2.2 IRONCLAD (Arm A).

Pure PyTorch, zero external dependencies beyond ``spire`` inference modules.

Architecture contract:
- Forks in-place after ``blocks[n_layers - n_top - 1]`` (for 8-layer v2.2 with ``n_top=2``,
  right after ``blocks[5]``).
- Non-combat frames (``GLOBAL[KIND] != Kind.COMBAT``) strictly execute the frozen original
  upper stack (``blocks[6:] -> out_norm -> act_refs/act_ctx -> act_score``), guaranteeing
  ``macro_max_diff == 0.0`` (bit-exact equality with the unmodified base checkpoint).
- Combat frames (``GLOBAL[KIND] == Kind.COMBAT``) execute:
  ``combat_blocks[0..n_top-1] -> combat_out_norm -> combat_act_refs/combat_act_ctx
  -> 4-head residual CombatCandSelfAttn -> act_score_combat``.
- Value / auxiliary heads (``value``, ``pwin_logit``, ``floors_pred``, ``hp_pred``) continue
  to read the frozen original global representation so calibration is preserved.
- Adapter checkpoint format (``combat_fork_adapter_v1``) contains only the 6 prefixes:
  ``combat_blocks.*``, ``combat_out_norm.*``, ``combat_act_refs.*``,
  ``combat_act_ctx.*``, ``combat_cand_attn.*``, ``act_score_combat.*``.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spire.model import BatchFastFlags, FULL_FAST_FLAGS, SpireNet, _take
from spire.rules import removal_terms
from spire.schema import G, Kind
from spire.tokenize import Batch, CYCLE_BAN_SLOTS, Ent, TokenLayout

ADAPTER_FORMAT_V1 = "combat_fork_adapter_v1"

ADAPTER_PREFIXES: tuple[str, ...] = (
    "combat_blocks.",
    "combat_out_norm.",
    "combat_act_refs.",
    "combat_act_ctx.",
    "combat_cand_attn.",
    "act_score_combat.",
)


def is_adapter_key(key: str) -> bool:
    """Return True iff ``key`` belongs to one of the 6 Arm A combat-fork prefixes."""
    return any(key.startswith(p) for p in ADAPTER_PREFIXES)


def detect_combat_mask(batch: Batch, g_kind_slot: int) -> Tensor:
    """Extract per-sample boolean mask ``(B,)`` indicating ``GLOBAL[KIND] == Kind.COMBAT``."""
    tok_mask = batch["tok_mask"]
    B, T = tok_mask.shape
    BT = B * T
    types = batch["types"]
    dest = batch["dest"]
    raw = batch["raw"]

    is_glob = (types == int(Ent.GLOBAL)) & (dest >= 0) & (dest < BT)
    kind_per_sample = torch.zeros(B, dtype=raw.dtype, device=types.device)
    if bool(is_glob.any()):
        sample_idx = torch.div(dest[is_glob], T, rounding_mode="floor").clamp(0, B - 1)
        kind_per_sample.scatter_(0, sample_idx, raw[is_glob, g_kind_slot])
    return kind_per_sample == int(Kind.COMBAT)


class CombatCandSelfAttn(nn.Module):
    """4-head residual Multi-Head Self-Attention over legal candidate action embeddings.

    Operates on ``x: (B, A, d)`` with legal action mask ``act_mask: (B, A)``.
    Initialized with scalar residual ``gate = 0.0`` and zero output projection so that
    a freshly forked network starts at exact identity with the base combat policy.
    """

    def __init__(self, d: int, n_heads: int = 4) -> None:
        super().__init__()
        if n_heads <= 0 or d % n_heads != 0:
            raise ValueError(f"d_model {d} must be divisible by positive n_attn_heads {n_heads}")
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.head_dim = self.d // self.n_heads
        self.norm = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.proj = nn.Linear(self.d, self.d)
        self.gate = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, act_mask: Tensor) -> Tensor:
        B, A, d = x.shape
        if A <= 0:
            return x
        h = self.norm(x)
        qkv = self.qkv(h).view(B, A, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Guard against any degenerate all-False mask row so softmax never produces NaN.
        has_any = act_mask.any(dim=1, keepdim=True)
        safe_mask = act_mask | (~has_any)
        attn_mask = safe_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.proj(out.transpose(1, 2).reshape(B, A, d))
        out = out * act_mask.unsqueeze(-1).to(out.dtype)
        return x + self.gate.to(x.dtype) * out.to(x.dtype)


class CombatForkSpireNet(SpireNet):
    """In-place upgraded SpireNet with a top-K combat-only policy fork and candidate attention.

    Installed via :func:`install_combat_fork_top2`. Keeps all original SpireNet layers frozen
    and intact so non-combat frames have ``macro_max_diff == 0.0`` and unloading an adapter
    instantly restores vanilla v2.2 behavior without reloading the base checkpoint from disk.
    """

    combat_blocks: nn.ModuleList
    combat_out_norm: nn.LayerNorm
    combat_act_refs: nn.Linear
    combat_act_ctx: nn.Linear
    combat_cand_attn: CombatCandSelfAttn | None
    act_score_combat: nn.Sequential
    _combat_fork_n_top: int
    _combat_fork_split: int
    _combat_fork_g_kind_slot: int
    _combat_fork_use_cand_attn: bool
    _combat_fork_n_attn_heads: int
    _combat_fork_enabled: bool
    _raw_score_box: list[Tensor | None] | None
    _raw_score_hooks: list[Callable[[Tensor], None]]
    _last_raw_scores: Tensor | None

    @property
    def combat_fork_enabled(self) -> bool:
        return bool(getattr(self, "_combat_fork_enabled", False))

    def set_combat_fork_enabled(self, enabled: bool) -> None:
        """Toggle combat fork path at runtime (False = instant bitwise vanilla fallback)."""
        self._combat_fork_enabled = bool(enabled)

    def combat_fork_config(self) -> dict[str, Any]:
        return {
            "n_top": int(self._combat_fork_n_top),
            "use_cand_attn": bool(self._combat_fork_use_cand_attn),
            "n_attn_heads": int(self._combat_fork_n_attn_heads),
        }

    def adapter_state_dict(self, *, dtype: torch.dtype | None = None) -> dict[str, Tensor]:
        """Extract only the 6 Arm A adapter parameter prefixes (optionally cast to ``dtype``)."""
        out: dict[str, Tensor] = {}
        for k, v in self.state_dict().items():
            if is_adapter_key(k):
                t = v.detach().cpu()
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype=dtype)
                out[k] = t.clone()
        return out

    def _emit_raw_scores(self, raw_scores: Tensor) -> None:
        self._last_raw_scores = raw_scores
        box = getattr(self, "_raw_score_box", None)
        if box is not None:
            box[0] = raw_scores
        for cb in getattr(self, "_raw_score_hooks", ()):
            cb(raw_scores)

    def _forward(
        self,
        batch: Batch,
        *,
        _pre: dict[str, Any] | None = None,
        flags: BatchFastFlags = FULL_FAST_FLAGS,
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        if not self._combat_fork_enabled:
            out, h, c = super()._forward(batch, _pre=_pre, flags=flags)
            return out, h, c

        is_combat = detect_combat_mask(batch, self._combat_fork_g_kind_slot)
        if not bool(is_combat.any()):
            # Pure non-combat frame/batch: execute unmodified frozen SpireNet path verbatim -> macro_max_diff == 0.0.
            return super()._forward(batch, _pre=_pre, flags=flags)

        tok_mask = batch["tok_mask"]
        act_mask = batch["act_mask"]
        B, T = tok_mask.shape
        A = act_mask.shape[1]
        Nk = batch["kid_mask"].shape[0]
        Nv = batch["var_mask"].shape[0]
        BT = B * T
        a0 = BT + Nk + Nv
        N = a0 + B * A
        d = self.config.d_model
        dev = tok_mask.device

        # Capture shared intermediate tensors from the frozen base forward pass with zero duplicated
        # 1207-control/mech code and zero bf16 subtraction error:
        # - On combat samples we zero act_refs and act_ctx outputs inside the base pass so the tensor
        #   entering act_score on combat rows is bit-exact P_act (+ optional cm_act_delta).
        # - On non-combat samples in a mixed batch, act_refs and act_ctx remain untouched -> 0.0 diff.
        captured: dict[str, Any] = {}
        combat_act_mask = is_combat.repeat_interleave(A).unsqueeze(-1)  # (B*A, 1)
        combat_b_mask = is_combat.unsqueeze(-1)  # (B, 1)

        def _hook_split_block(_mod: nn.Module, inp: tuple[Any, ...], out: Tensor) -> None:
            captured["h_mid"] = out
            captured["attn_mask"] = inp[1]
            captured["c"] = inp[2]
            captured["char_id"] = inp[3] if len(inp) > 3 else None

        def _hook_out_norm(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> None:
            captured["h_normed"] = out

        def _hook_act_refs(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
            return torch.where(combat_act_mask, out.new_zeros(()), out)

        def _hook_act_ctx(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
            return torch.where(combat_b_mask, out.new_zeros(()), out)

        def _hook_act_score_pre(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            captured["a_in"] = inp[0]

        def _hook_act_score_post(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> None:
            captured["raw_base"] = out

        handles = [
            self.blocks[self._combat_fork_split - 1].register_forward_hook(_hook_split_block),
            self.out_norm.register_forward_hook(_hook_out_norm),
            self.act_refs.register_forward_hook(_hook_act_refs),
            self.act_ctx.register_forward_hook(_hook_act_ctx),
            self.act_score.register_forward_pre_hook(_hook_act_score_pre),
            self.act_score.register_forward_hook(_hook_act_score_post),
        ]
        try:
            out_base, h_base, c_base = super()._forward(batch, _pre=_pre, flags=flags)
        finally:
            for handle in handles:
                handle.remove()

        h_mid: Tensor = captured["h_mid"]
        attn_mask: Tensor = captured["attn_mask"]
        c_vec: Tensor = captured["c"]
        char_id: Tensor | None = captured["char_id"]
        h_normed: Tensor = captured["h_normed"]
        p_act_exact: Tensor = captured["a_in"]  # bit-exact P_act on combat rows
        raw_base: Tensor = captured["raw_base"].view(B, A).float()

        # Combat branch: combat_blocks[0..n_top-1] -> combat_out_norm (+ post_deltas)
        h_c = h_mid
        for blk in self.combat_blocks:
            h_c = blk(h_c, attn_mask, c_vec, char_id) if char_id is not None else blk(h_c, attn_mask, c_vec)
        h_c = self.combat_out_norm(h_c)
        post_delta = h_base - h_normed
        if bool((post_delta != 0).any()):
            h_c = h_c + post_delta.to(h_c.dtype)

        # Action relation gather R[a0:N] identical to SpireNet._forward step 5.
        dest = batch["dest"]
        R_all = torch.full((N + 2, 3), N, dtype=torch.long, device=dev).index_copy(0, dest, batch["rel"])[: N + 1]
        ra = R_all[a0:N].reshape(-1)
        refs_c = _take(h_c.reshape(BT, d), ra, ra < BT).view(B * A, 3 * d)
        if self.mend_target_gate is not None:
            cond = batch["cond"]
            target = R_all[a0:N, 1]
            local = target % T
            is_mend = (target < BT) & (local >= 2) & (local < 2 + cond[:, 1].repeat_interleave(A))
            source_ref, target_ref, seat_ref = refs_c.chunk(3, dim=1)
            scale = torch.where(is_mend, self.mend_target_gate, 1).unsqueeze(1)
            refs_c = torch.cat([source_ref, target_ref * scale, seat_ref], dim=1)

        a_c = (
            p_act_exact.to(h_c.dtype)
            + self.combat_act_refs(refs_c)
            + self.combat_act_ctx(h_c[:, 0]).repeat_interleave(A, 0)
        ).view(B, A, d)
        if self.combat_cand_attn is not None:
            a_c = self.combat_cand_attn(a_c, act_mask)

        raw_combat = self.act_score_combat(a_c.reshape(B * A, d)).view(B, A).float()
        raw_all = torch.where(is_combat[:, None], raw_combat, raw_base)
        self._emit_raw_scores(raw_all)

        # Re-apply exact CycleBan / rules_mode masking while keeping base value & aux heads intact.
        out = dict(out_base)
        if self.cycle_ban:
            bans = batch["history"][:, -CYCLE_BAN_SLOTS:]
            action_ids = torch.arange(1, A + 1, device=dev)
            only = bans[:, :1]
            keep = act_mask & ~(action_ids[None, :, None] == bans[:, None, :]).any(2)
            if self.rules_mode != "mask":
                rule = (only < 0) & (action_ids[None, :] == -only)
                legal = keep if self.rules_mode == "free" else keep & ((only >= 0) | rule)
                out["logits"] = raw_all.masked_fill(~legal, float("-inf"))
                out.update(removal_terms(raw_all, keep, rule))
                return out, h_base, c_base
            legal_mask = keep & ((only >= 0) | (action_ids[None, :] == -only))
            out["logits"] = raw_all.masked_fill(~legal_mask, float("-inf"))
            return out, h_base, c_base

        out["logits"] = raw_all.masked_fill(~act_mask, float("-inf"))
        return out, h_base, c_base


def install_combat_fork_top2(
    net: SpireNet,
    *,
    layout: TokenLayout,
    n_top: int = 2,
    use_cand_attn: bool = True,
    n_attn_heads: int = 4,
) -> CombatForkSpireNet:
    """In-place upgrade a loaded ``SpireNet`` into ``CombatForkSpireNet``.

    Forks after ``blocks[n_layers - n_top - 1]`` (``blocks[5]`` for 8-layer v2.2 with ``n_top=2``).
    Calling again with identical config on an already-upgraded network re-enables and returns it;
    calling with a different config rebuilds only the 6 adapter submodules cleanly.
    """
    if not isinstance(net, SpireNet):
        raise TypeError(f"expected SpireNet instance, got {type(net).__name__}")
    n_layers = len(net.blocks)
    if not (1 <= n_top < n_layers):
        raise ValueError(f"n_top={n_top} invalid for SpireNet with n_layers={n_layers}")
    d = net.config.d_model
    if use_cand_attn and (n_attn_heads <= 0 or d % n_attn_heads != 0):
        raise ValueError(f"d_model={d} not divisible by n_attn_heads={n_attn_heads}")

    split = n_layers - n_top
    ref_param = next(net.parameters())
    dev, dtype = ref_param.device, ref_param.dtype

    already = isinstance(net, CombatForkSpireNet)
    same_cfg = (
        already
        and net._combat_fork_n_top == n_top
        and net._combat_fork_use_cand_attn == bool(use_cand_attn)
        and net._combat_fork_n_attn_heads == int(n_attn_heads)
    )

    if not already:
        net.__class__ = CombatForkSpireNet
        net._raw_score_hooks = []  # type: ignore[attr-defined]
        net._last_raw_scores = None  # type: ignore[attr-defined]

    forked: CombatForkSpireNet = net  # type: ignore[assignment]
    forked._combat_fork_g_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
    if not same_cfg:
        forked._combat_fork_n_top = int(n_top)
        forked._combat_fork_split = int(split)
        forked._combat_fork_use_cand_attn = bool(use_cand_attn)
        forked._combat_fork_n_attn_heads = int(n_attn_heads)
        forked.combat_blocks = nn.ModuleList(
            [copy.deepcopy(net.blocks[i]).to(device=dev, dtype=dtype) for i in range(split, n_layers)]
        )
        forked.combat_out_norm = copy.deepcopy(net.out_norm).to(device=dev, dtype=dtype)
        forked.combat_act_refs = copy.deepcopy(net.act_refs).to(device=dev, dtype=dtype)
        forked.combat_act_ctx = copy.deepcopy(net.act_ctx).to(device=dev, dtype=dtype)
        forked.combat_cand_attn = (
            CombatCandSelfAttn(d, n_heads=n_attn_heads).to(device=dev, dtype=dtype)
            if use_cand_attn
            else None
        )
        forked.act_score_combat = copy.deepcopy(net.act_score).to(device=dev, dtype=dtype)

    forked._combat_fork_enabled = True
    return forked


def load_combat_adapter_state(
    net: CombatForkSpireNet,
    adapter_state: Mapping[str, Tensor],
    *,
    strict_adapter: bool = True,
) -> tuple[list[str], list[str]]:
    """Load an Arm A adapter ``state_dict`` into ``CombatForkSpireNet`` safely across devices/dtypes.

    Returns ``(missing_adapter_keys, unexpected_keys)``. When ``strict_adapter=True``,
    raises ``ValueError`` if any non-adapter key is present, any unexpected key is given,
    any required adapter key is missing, or any tensor shape mismatches.
    """
    if not isinstance(net, CombatForkSpireNet):
        raise TypeError(f"expected CombatForkSpireNet, got {type(net).__name__}")
    if not isinstance(adapter_state, Mapping) or len(adapter_state) == 0:
        raise ValueError("adapter_state must be a non-empty mapping of parameter tensors")

    non_adapter = sorted(k for k in adapter_state if not is_adapter_key(k))
    if non_adapter:
        raise ValueError(
            f"adapter_state contains forbidden non-adapter keys (must only touch the 6 combat prefixes): "
            f"{non_adapter[:8]}"
        )

    full_sd = net.state_dict()
    expected_keys = {k for k in full_sd if is_adapter_key(k)}
    provided_keys = set(adapter_state.keys())
    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)

    if strict_adapter and (missing or unexpected):
        raise ValueError(
            f"strict adapter key mismatch: missing={missing[:8]} (total {len(missing)}), "
            f"unexpected={unexpected[:8]} (total {len(unexpected)})"
        )

    # Validate shapes before mutating any weights (atomic all-or-nothing copy).
    to_copy: list[tuple[str, Tensor, Tensor]] = []
    for k in sorted(expected_keys & provided_keys):
        dst = full_sd[k]
        src = adapter_state[k]
        if not isinstance(src, Tensor):
            raise TypeError(f"adapter key {k!r}: expected Tensor, got {type(src).__name__}")
        if tuple(src.shape) != tuple(dst.shape):
            raise ValueError(
                f"adapter key {k!r}: shape mismatch expected {tuple(dst.shape)}, got {tuple(src.shape)}"
            )
        if not torch.isfinite(src.float()).all():
            raise ValueError(f"adapter key {k!r} contains NaN or Inf weights")
        to_copy.append((k, dst, src))

    with torch.no_grad():
        for _k, dst, src in to_copy:
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    net.eval()
    net.requires_grad_(False)
    net.set_combat_fork_enabled(True)
    return missing, unexpected


def validate_adapter_checkpoint(
    ck: Mapping[str, Any],
    *,
    expected_base_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate structure, format tag, config, and optional base SHA-256 of an Arm A checkpoint."""
    if not isinstance(ck, Mapping):
        raise ValueError(f"adapter checkpoint must be a mapping, got {type(ck).__name__}")
    fmt = ck.get("format")
    if fmt != ADAPTER_FORMAT_V1:
        raise ValueError(f"unsupported adapter format {fmt!r}; expected {ADAPTER_FORMAT_V1!r}")
    base_sha = ck.get("base_weights_sha256")
    if not isinstance(base_sha, str) or len(base_sha.strip()) != 64:
        raise ValueError(f"invalid adapter base_weights_sha256: {base_sha!r}")
    base_sha = base_sha.strip().lower()
    if expected_base_sha256 is not None and base_sha != expected_base_sha256.strip().lower():
        raise ValueError(
            f"adapter base_weights_sha256 mismatch: adapter requires {base_sha}, "
            f"loaded base checkpoint is {expected_base_sha256.strip().lower()}"
        )
    cfg = ck.get("combat_fork_cfg")
    if not isinstance(cfg, Mapping):
        raise ValueError("adapter checkpoint missing 'combat_fork_cfg' mapping")
    adapter = ck.get("adapter")
    if not isinstance(adapter, Mapping) or len(adapter) == 0:
        raise ValueError("adapter checkpoint missing non-empty 'adapter' state dict")
    return {
        "format": fmt,
        "base_weights_sha256": base_sha,
        "combat_fork_cfg": {
            "n_top": int(cfg.get("n_top", 2)),
            "use_cand_attn": bool(cfg.get("use_cand_attn", True)),
            "n_attn_heads": int(cfg.get("n_attn_heads", 4)),
        },
        "updates": int(ck.get("updates", 0)),
        "samples_seen": int(ck.get("samples_seen", 0)),
        "adapter": adapter,
    }


def save_combat_adapter_checkpoint(
    path: str | Any,
    net: CombatForkSpireNet,
    *,
    base_weights_sha256: str,
    updates: int = 0,
    samples_seen: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Serialize an Arm A ``combat_fork_adapter_v1`` checkpoint (helper for tests and export)."""
    payload = {
        "format": ADAPTER_FORMAT_V1,
        "base_weights_sha256": base_weights_sha256.strip().lower(),
        "combat_fork_cfg": net.combat_fork_config(),
        "updates": int(updates),
        "samples_seen": int(samples_seen),
        "adapter": net.adapter_state_dict(dtype=dtype),
    }
    torch.save(payload, path)
    return payload
