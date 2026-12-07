"""Run one character on the original DLL, keeping every formal launch and outcome."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import logging
import os
from pathlib import Path
import random
import sys
import time

import instinct_baseline as iron


STARTERS = {
    'Silent': {'NEUTRALIZE', 'SURVIVOR'}, 'Defect': {'ZAP', 'DUALCAST'},
    'Regent': {'FALLING_STAR', 'VENERATE'}, 'Necrobinder': {'BODYGUARD', 'UNLEASH'},
    'Fool': {'FOOLISH_SHOT'},
}
POLICY = None
CONFIG = {}


class Transport(iron.RefereeTransport):
    def __init__(self, seed):
        self.hero = CONFIG['character']
        self.starter_plays = Counter()
        self.hand = {}
        self.opener = None
        self.last_public_options = []
        super().__init__(seed)

    def start(self, character, ascension):
        if self.started or character != self.hero or ascension != 10:
            raise RuntimeError('invalid or repeated character start')
        self.started = True
        reply = self.send(dict(cmd='start_run', character=character.upper(), ascension=10,
                               seed=self.private_seed, interactive_potion_swap=True))
        player = reply[0]['observation']['player']
        deck = [c['id'].removeprefix('CARD.') for c in player['deck']]
        self.opener = dict(name=player['name'], hp=player['hp'], max_hp=player['max_hp'], deck=deck)
        if (player['name'] != 'The ' + self.hero or 'ASCENDERS_BANE' not in deck
                or not STARTERS[self.hero].issubset(deck)):
            raise RuntimeError('original DLL did not create the selected A10 character')
        return reply

    def send(self, command):
        card = None
        if command.get('action') == 'play_card':
            card = self.hand.get(command.get('args', {}).get('card_index'))
        reply = super().send(command)
        if card in STARTERS[self.hero]:
            self.starter_plays[card] += 1
        obs = reply[0]['observation']
        self.hand = {c.get('index', i): str(c.get('id', '')).removeprefix('CARD.')
                     for i, c in enumerate(obs.get('hand') or ())}
        self.last_public_options = [str(o.get('option_id') or o.get('id') or o.get('action') or '')
                                    for o in (obs.get('options') or ()) if isinstance(o, dict)]
        return reply


def initialize(config):
    global CONFIG, POLICY
    CONFIG = iron.SETTINGS = config
    os.environ.update(STS2_GAME_VERSION=iron.VERSION, STS2_MIRROR_OBSERVE='1',
                      STS2_CRYSTAL_SPHERE_INTERACTIVE='1')
    sys.path.insert(0, str(config['native']))
    sys.path.insert(0, str(config['source'] / 'sts2-pycli/python'))
    from sts2_hint import errors
    # Each process owns its own diagnostic log. Windows cannot rename another
    # process's open log when the author's 5 MB rotating handler fills up.
    errors._LOG_DIR = config['out'] / 'logs'
    errors._LOG_FILE = errors._LOG_DIR / f'adapter-{os.getpid()}.log'
    import headless_eval
    import realgame_instinct
    from bench_agents.instinct_policy import InstinctPolicy
    realgame_instinct.WEIGHTS_RELPATH = config['weights']
    if config.get('fool_weights'):
        realgame_instinct.FOOL_WEIGHTS_RELPATH = config['fool_weights']
    POLICY = InstinctPolicy(config['character'], 10, iron.VERSION)
    eligible = {'character': config['character'], 'game_version': iron.VERSION}
    if eligible not in POLICY.adv.capabilities():
        raise RuntimeError(f'Missing character weights for {eligible}')
    headless_eval.pick_combat_action_headless = iron.refuse_search
    headless_eval.pick_noncombat_action_ppo = iron.refuse_search
    headless_eval.CombatMirror.search_choice_picks = iron.refuse_search
    logging.basicConfig(level=logging.ERROR)


def play(job):
    from bench_agents.referee_game import RefereeGame
    import headless_eval
    from sts2_hint.recommender import RecommendConfig
    index, seed = job
    hero = CONFIG['character']
    out = CONFIG['out']
    start = dict(panel_index=index, seed=seed, character=hero.upper(), ascension=10)
    iron.write_json(out / 'started' / f'{index:04d}.json', start)
    row = dict(start, result='error')
    before = time.monotonic()
    transport = None
    try:
        transport = Transport(seed)
        game = RefereeGame(transport)
        POLICY.new_run()
        outcome = headless_eval.play_one_headless_session(
            random.Random(0), run_index=index, character=hero, seed=0, ascension=10,
            instinct=POLICY, game=game, shadow=False, ppo_policies=None,
            mcts_cfg=RecommendConfig(character=hero, hidden_info='beliefdraw', seed=0),
            sims_regular=0, sims_boss=0, max_steps=20000, max_run_seconds=1800)
        row.update(act=outcome.act, floor=outcome.floor, decisions=outcome.decisions,
                   driver_result=outcome.result, fallbacks=outcome.fallback_count,
                   unsupported=dict(POLICY.unavailable))
        if (outcome.result in ('victory', 'defeat') and isinstance(transport.terminal, bool)
                and outcome.won == transport.terminal and not outcome.fallback_count):
            row['result'] = 'win' if transport.terminal else 'loss'
        else:
            row['error'] = outcome.error or outcome.result
    except Exception as exc:
        row['error'] = str(exc)
    finally:
        if transport is not None:
            try:
                transport.close()
            except Exception as cleanup_error:
                row.update(result='host_error', error='host cleanup: ' + str(cleanup_error))
            row.update(opener=transport.opener, starter_plays=dict(transport.starter_plays),
                       last_decision=transport.last_decision, wire_decisions=dict(transport.counts),
                       host_seconds=round(transport.host_seconds, 3),
                       actions_sha256=transport.action_hash.hexdigest())
            if row['result'] == 'error':
                row['public_options'] = transport.last_public_options
            if transport.world_errors:
                row.update(result='host_error', host_errors=transport.world_errors[:3])
    row['seconds'] = round(time.monotonic() - before, 3)
    iron.write_json(out / 'episodes' / f'{index:04d}.json', row)
    return row


def schedule(config, jobs, workers):
    recent = deque(maxlen=5)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(config,)) as pool:
        pending = set()
        paused = False
        while True:
            while len(pending) < workers and not paused:
                job = next(jobs, None)
                if job is None:
                    break
                pending.add(pool.submit(play, job))
            if not pending:
                return paused
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                print(row['panel_index'], row['result'], row.get('error', ''), flush=True)
                signature = None
                if row['result'] not in ('win', 'loss'):
                    signature = (row.get('last_decision'), tuple(row.get('unsupported', {})), row.get('error'))
                recent.append(signature)
                if len(recent) == recent.maxlen and signature and len(set(recent)) == 1:
                    paused = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'native', 'host', 'dotnet', 'weights', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--character', choices=STARTERS, required=True)
    parser.add_argument('--fool-weights', type=Path)
    parser.add_argument('--fool-sha256')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume-unstarted', action='store_true')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--debug-seeds', nargs='+')
    group.add_argument('--panel', type=Path)
    args = parser.parse_args()
    if args.workers < 1 or iron.sha256(args.weights) != iron.WEIGHT_HASH:
        parser.error('invalid worker count or all-character weights')
    if args.character == 'Fool' and (not args.fool_weights or iron.sha256(args.fool_weights) != args.fool_sha256):
        parser.error('Fool requires the pinned specialist weights')
    if args.panel and iron.sha256(args.panel) != iron.PANEL_HASH:
        parser.error('incorrect RNG panel')
    seeds = args.panel.read_text(encoding='utf-8').splitlines() if args.panel else args.debug_seeds
    if len(set(seeds)) != len(seeds) or (args.panel and len(seeds) != 1000):
        parser.error('invalid panel')
    config = {k: getattr(args, k).resolve() for k in ('source', 'native', 'host', 'dotnet', 'weights', 'out')}
    config.update(character=args.character, fool_weights=args.fool_weights.resolve() if args.fool_weights else None)
    out = config['out']
    manifest = dict(model='Spire Mentor Instinct', character=args.character.upper(), ascension=10,
                    game_version=iron.VERSION, panel_sha256=iron.PANEL_HASH if args.panel else None,
                    source_commit='7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb',
                    weight_sha256=iron.WEIGHT_HASH, fool_weight_sha256=args.fool_sha256,
                    native_sha256=iron.sha256(config['native'] / 'sts2_rs.pyd'),
                    host_sha256=iron.sha256(config['host']), dotnet_sha256=iron.sha256(config['dotnet']),
                    profile_sha256=iron.sha256(config['host'].parent / 'veteran-profile.json'),
                    runner_sha256=iron.sha256(Path(__file__)), base_runner_sha256=iron.sha256(Path(iron.__file__)))
    if args.resume_unstarted:
        if manifest != json.loads((out / 'config.json').read_bytes()):
            parser.error('cannot resume a changed configuration')
    else:
        out.mkdir(parents=True, exist_ok=False)
        for name in ('started', 'episodes', 'logs'):
            (out / name).mkdir()
        iron.write_json(out / 'config.json', manifest)
    jobs = ((i, seed) for i, seed in enumerate(seeds) if not (out / 'started' / f'{i:04d}.json').exists())
    if schedule(config, jobs, args.workers):
        raise SystemExit('five consecutive technical interruptions with the same signature')
    assembled = out / f'episodes-{os.getpid()}.tmp'
    with assembled.open('x', encoding='utf-8') as results:
        for i, seed in enumerate(seeds):
            started = json.loads((out / 'started' / f'{i:04d}.json').read_bytes())
            result = json.loads((out / 'episodes' / f'{i:04d}.json').read_bytes())
            if any(started[k] != result[k] for k in started) or result['seed'] != seed or result['panel_index'] != i:
                raise ValueError('inconsistent start or result')
            results.write(json.dumps(result, ensure_ascii=False) + '\n')
    assembled.replace(out / 'episodes.jsonl')


if __name__ == '__main__':
    main()
