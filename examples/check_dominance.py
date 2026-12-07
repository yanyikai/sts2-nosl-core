"""Check two combat plans in a small deterministic model, using only public state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AfterCombat:
    hp: int
    potions: int

    def dominates(self, other: "AfterCombat") -> bool:
        preserves_resources = self.hp >= other.hp and self.potions >= other.potions
        return preserves_resources and self != other


def play_plan(hp: int, heal_on_potion: int, use_potion: bool) -> AfterCombat:
    # One enemy at 6 HP. Our attack deals 6. The optional potion grants block
    # that expires when the attack ends combat, plus the specified on-use heal.
    # All other state, including rewards, is identical after the two plans.
    max_hp = 10
    if not 1 <= hp <= max_hp or heal_on_potion < 0:
        raise ValueError("HP must be 1 through 10 and healing must be nonnegative")
    if use_potion:
        return AfterCombat(min(hp + heal_on_potion, max_hp), 0)
    return AfterCombat(hp, 1)


def main() -> None:
    # Vary just the missing HP and the public on-use trigger. Every initial
    # state has one potion. Neither a saved position nor a game RNG is used.
    dominated = 0
    tradeoffs = 0
    for heal_on_potion in (0, 2):
        for hp in range(1, 11):
            save = play_plan(hp, heal_on_potion, use_potion=False)
            spend = play_plan(hp, heal_on_potion, use_potion=True)
            expected_dominance = heal_on_potion == 0 or hp == 10
            if save.dominates(spend) != expected_dominance or spend.dominates(save):
                raise AssertionError((hp, heal_on_potion, save, spend))
            if save.dominates(spend):
                dominated += 1
            else:
                tradeoffs += 1

    for hp, healing in ((7, 0), (7, 2), (10, 2)):
        save = play_plan(hp, healing, use_potion=False)
        spend = play_plan(hp, healing, use_potion=True)
        verdict = "save dominates" if save.dominates(spend) else "trade-off"
        print(f"hp={hp}, heal_on_use={healing}: save={save}, spend={spend} -> {verdict}")
    print(f"20 states checked: {dominated} dominated spends, {tradeoffs} trade-offs")


if __name__ == "__main__":
    main()
