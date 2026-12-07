"""用 Instinct 的 Python 和 Rust 适配器复算一例愚者药水槽位错位。"""
import argparse
import json
import os
from pathlib import Path
import sys


# 以下为面板外原游戏该决策中可见的药水、全部合法用药动作，以及实际被拒的模型指令。
PUBLIC_BELT = [
    {'index': 0, 'slot': 0, 'entry': 'PRECISION_POTION', 'name': 'Precision Potion', 'target_type': 'AnyPlayer'},
    {'index': 1, 'slot': 1, 'entry': 'WEAK_POTION', 'name': 'Weak Potion', 'target_type': 'AnyEnemy'},
]
LEGAL_POTION_ARGS = [{'potion_index': 0}, {'potion_index': 1, 'target_index': 0}]
OBSERVED_POTION_ARGS = {'potion_index': 0, 'target_index': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Spire Mentor 源码根目录')
    parser.add_argument('--native', type=Path, required=True, help='包含 sts2_rs.pyd 的目录')
    args = parser.parse_args()
    os.environ['STS2_GAME_VERSION'] = 'v0.114.0'
    sys.path[:0] = [str(args.native.resolve()), str(args.source.resolve() / 'sts2-pycli/python')]
    import sts2_rs
    from sts2_hint.adapter import _translate_potion

    translated = [_translate_potion(potion, f'$.player.potions[{i}]') for i, potion in enumerate(PUBLIC_BELT)]
    # 使用上游测试的独立战斗夹具，只替换药水栏；不会重开原局或重新推理一次模型动作。
    test_board = sts2_rs.state_to_dict(sts2_rs.CombatState(seed=7, encounter='Nibbit'))
    test_board['player'].update(potion_slots=2, potions=translated)
    reconstructed = sts2_rs.state_to_dict(sts2_rs.state_from_dict(test_board))['player']
    assert translated == [None, 'WEAK_POTION']
    assert reconstructed['potion_slots'] == 2 and reconstructed['potions'] == ['WEAK_POTION']
    assert OBSERVED_POTION_ARGS not in LEGAL_POTION_ARGS
    assert {'potion_index': 1, 'target_index': 0} in LEGAL_POTION_ARGS
    print(json.dumps(dict(public_belt=PUBLIC_BELT, translated=translated,
                          reconstructed=reconstructed['potions'], capacity=reconstructed['potion_slots'],
                          legal_use_potion_args=LEGAL_POTION_ARGS, model_use_potion_args=OBSERVED_POTION_ARGS,
                          game_response='illegal_action'), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
