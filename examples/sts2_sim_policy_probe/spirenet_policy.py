"""Project public sts2-sim decisions into the matching SpireNet v2.1 character network."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import sys
import numpy as np


MANIFEST_SHA = 'd9cf422fbe83d9ba0c4fb5eb88ba74dc43cec5da2631919802b2f7436ff02254'


def make_policy(args):
    source = Path(args.source).resolve(strict=True)
    weights = Path(args.weights).resolve(strict=True)
    character = getattr(args, 'character', 'IRONCLAD').upper()
    manifest = (source / 'models/manifest.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError('Expected the SpireNet v2.1 release manifest')
    checkpoint = next(entry for entry in json.loads(manifest)['models'] if entry['character'] == character)
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != checkpoint['sha256']:
            raise ValueError(f"Expected the official {checkpoint['file']} weights")
    sys.path.insert(0, str(source / 'py'))
    import torch
    from spire.evalpanel import load_policy_net
    from spire.proto import parse_frame
    from spire import schema
    from spire.synth import FrameBuilder
    from spire.tokenize import batch_to
    from spire.vocab import Vocab
    vocab_path = source / 'host/vocab/vocab.json'
    catalog_path = source / 'host/vocab/catalog.json'
    vocabulary = Vocab.load(vocab_path)
    cards = json.loads(catalog_path.read_bytes())['categories']['card']
    torch.set_num_threads(1)
    net, tok, version, extra = load_policy_net(weights, device=args.device, weights='ema',
        vocab_path=vocab_path, catalog_path=catalog_path)
    net.eval()
    training_sample = []

    def select(frame):
        if frame['detail']['character'] != character or frame['obs']['ascensionLevel'] != 10:
            raise ValueError('The checkpoint and the live A10 character do not match')
        projection = PublicFrame(schema, FrameBuilder(), vocabulary, extra, cards)
        packed, slots = projection.encode(frame)
        sample = tok.encode(parse_frame(packed))
        batch = batch_to(tok.collate([sample]), args.device)
        with torch.inference_mode():
            logits = net(batch)['logits'][0, :len(slots)].float().cpu()
        if len(logits) != len(slots) or not torch.isfinite(logits).all():
            raise ValueError('SpireNet returned an invalid candidate score')
        index = int(logits.argmax())
        if (getattr(args, 'train_smoke', False) and not training_sample
                and frame['screen'] == 'Combat' and len(slots) > 1):
            training_sample.append((batch, index, len(slots), frame['seq']))
        return (slots[index], dict(policy=f'SpireNet-v2.1-{character.title()}-EMA', version=version,
            projection='partial-public-v1', model_row=index, action_count=len(slots),
            logit=float(logits[index]), logit_range=float(logits.max() - logits.min()),
            unmapped_public_ids=dict(projection.unknown), candidate_slots=slots,
            character_features=projection.character_features))

    def train_smoke(terminal):
        """One outcome-weighted gradient step in memory, after the measured trajectory."""
        if not training_sample:
            raise ValueError('No nontrivial combat decision was observed')
        outcome = terminal['outcome']
        if outcome not in ('Victory', 'PlayerDefeated'):
            raise ValueError(f'Unsupported training outcome {outcome}')
        reward = 1 if outcome == 'Victory' else -1
        batch, index, count, seq = training_sample.pop()
        optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
        optimizer.zero_grad(set_to_none=True)
        logits = net(batch)['logits'][0, :count]
        loss = -reward * torch.log_softmax(logits, dim=0)[index]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0, error_if_nonfinite=True)
        if float(norm) <= 0:
            raise ValueError('Zero gradient from the real observation and selected action')
        name, param = max(((n, p) for n, p in net.named_parameters() if p.grad is not None),
            key=lambda pair: float(pair[1].grad.detach().abs().max()))
        position = int(param.grad.detach().abs().reshape(-1).argmax())
        before = float(param.detach().reshape(-1)[position])
        optimizer.step()
        after = float(param.detach().reshape(-1)[position])
        if before == after:
            raise ValueError('The optimizer did not change the measured parameter')
        return dict(method='one outcome-weighted log-probability, greedy action; in-memory SGD', steps=1,
            decision_seq=seq, candidate_count=count, reward=reward, learning_rate=0.001,
            loss=float(loss.detach()), gradient_norm=float(norm), tracked_parameter=name,
            tracked_offset=position, delta=after - before)
    select.train_smoke = train_smoke
    return select

class PublicFrame:

    def __init__(self, schema, builder, vocabulary, extra, cards):
        self.s = schema
        self.b = builder
        self.v = vocabulary
        self.b.vocab_hash = vocabulary.hash
        self.b.catalog_hash = extra['catalog_hash']
        self.unknown = Counter()
        self.cards = cards
        self.hand = []
        self.potions = {}
        self.nodes = {}

    def vid(self, category, key):
        if key is None or key == '':
            return 0
        out = self.v.id(category, key)
        if out == 1:
            self.unknown[category] += 1
        return out

    def card(self, info, zone, pos, count=1, playable=False):
        s = self.s
        card_id = self.vid('card', info['id'])
        level = info.get('upgrades', 0)
        levels = self.cards.get(str(card_id), [])
        printed = next((entry for entry in levels if entry['level'] == level), {})
        energy = info.get('cost', printed.get('energy_cost', -1))
        star_cost = info.get('starCost', printed.get('star_cost', -1))
        cost_flags = int(s.CostFlag.COSTS_X) if info.get('xCost', printed.get('costs_x', False)) else 0
        if star_cost >= 0:
            cost_flags |= int(s.CostFlag.STAR_VISIBLE)
        keywords = 0
        for keyword in info.get('keywords', printed.get('keywords', [])):
            bit = self.vid('enum:CardKeyword', keyword) - 3
            if 0 <= bit < s.N_KEYWORD_BITS:
                keywords |= 1 << bit
        enchantments = info.get('enchantments', [])
        row = self.b.add(s.Table.CARDS, zone=zone, seat=0, pos=pos, count=count, card_id=card_id,
            upgrade_level=level, energy_cost=0 if cost_flags & s.CostFlag.COSTS_X else energy,
            star_cost=star_cost, cost_flags=cost_flags, keyword_bits=keywords,
            enchant_id=self.vid('enchantment', enchantments[0]) if enchantments else 0,
            hand_flags=int(s.HandFlag.CAN_PLAY) if playable else 0, enchant_amount=-1,
            affliction_amount=-1)
        return row

    def creature(self, info, pos, player=False, pet=False):
        s = self.s
        kind = s.CreatureKind.PLAYER if player else s.CreatureKind.PET if pet else s.CreatureKind.ENEMY
        hp, max_hp = info['hp'], info['maxHp']
        if self.character != 'IRONCLAD' and not player and max_hp >= 9999:
            hp = max_hp = -1
        owner = self.b.add(s.Table.CREATURES,
            kind=kind, seat=0 if player or pet else -1,
            pos=pos, model_id=self.vid('character' if player else 'monster', info['id']), hp=hp,
            max_hp=max_hp, hp_display=info['hp'] if self.character == 'IRONCLAD' else 0,
            block=info['block'], alive=int(info.get('isAlive', info['hp'] > 0)),
            hittable=int(info.get('isHittable', info.get('hittable', True))))
        powers = self.b.new_rows(s.Table.POWERS, len(info['powers']))
        for j, power in enumerate(info['powers']):
            col = s.PowerCol
            powers[j,
                [col.POWER_ID, col.AMOUNT, col.VISIBLE_MASK, col.ORDER]] = (self.vid('power', power['id']),
                power['amount'], 1, j)
        self.b.attach(s.Table.POWERS, owner, powers)
        intents = info.get('intents') or []
        rows = self.b.new_rows(s.Table.INTENTS, len(intents))
        col = s.IntentCol
        for j, intent in enumerate(intents):
            hits = intent.get('hits') or 0
            per_hit = intent.get('singleDamage')
            if per_hit is None and hits and (intent.get('damage') is not None):
                per_hit = intent['damage'] // hits
            rows[j, [col.IDX, col.INTENT_TYPE, col.HITS, col.CARD_COUNT, col.DMG_SEAT0]] = (j,
                self.vid('enum:IntentType', intent['type']), hits, intent.get('statusCount') or 0,
                per_hit if per_hit is not None else -1)
            rows[j, col.DMG_SEAT1:col.DMG_SEAT3 + 1] = -1
        self.b.attach(s.Table.INTENTS, owner, rows)
        return owner

    def encode(self, frame):
        s, b = (self.s, self.b)
        d, o = (frame['detail'], frame['obs'])
        self.character = d['character']
        choices = o['candidates']
        screen = frame['screen']
        player = o['player']
        candidates = [v['label'] for v in choices]
        kind = {'Combat': s.Kind.COMBAT, 'MapPoint': s.Kind.MAP, 'Event': s.Kind.EVENT,
            'CardSelection': s.Kind.CARD_SELECT, 'Reward': s.Kind.CARD_REWARD, 'Shop': s.Kind.SHOP,
            'RestSite': s.Kind.REST, 'Treasure': s.Kind.TREASURE, 'CustomEvent': s.Kind.EVENT}[screen]
        b.step_id = frame['seq']
        b.glob[s.G.KIND] = kind
        b.glob[s.G.N_SEATS] = 1
        b.glob[s.G.ASCENSION] = o['ascensionLevel']
        b.glob[s.G.VIEW_MODE] = s.ViewMode.SEAT
        b.glob[s.G.PLAYERS_ALIVE] = 1
        b.glob[s.G.GAME_MODE] = self.vid('enum:GameMode', 'Standard')
        b.glob[s.G.ROOM_TYPE] = self.vid('enum:RoomType', d.get('room'))
        b.glob[s.G.ACT_INDEX] = o['actIndex']
        b.glob[s.G.TOTAL_FLOOR] = d['floor']
        b.glob[s.G.COMBAT_ROUND] = d.get('turn') or 0
        b.glob[s.G.IN_COMBAT] = int(d.get('turn') is not None)
        b.glob[s.G.EVENT_ID] = self.vid('event', d.get('eventId'))
        b.glob[s.G.ACT_ID] = self.vid('act', str(d['actName']).upper()) if d.get('actName') else 0
        for global_col, key in ((s.G.BOSS_ENCOUNTER, 'boss'), (s.G.SECOND_BOSS_ENCOUNTER, 'secondBoss')):
            if d.get(key):
                boss_id = re.sub('(?<=[a-z0-9])(?=[A-Z])', '_', d[key]).upper()
                if not boss_id.endswith('_BOSS') and self.v.id('encounter', boss_id + '_BOSS') != 1:
                    boss_id += '_BOSS'
                b.glob[global_col] = self.vid('encounter', boss_id)
        if screen == 'Combat':
            b.glob[s.G.COMBAT_SIDE] = self.vid('enum:CombatSide', 'Player')
            b.glob[s.G.PLAYER_PHASE] = self.vid('enum:PlayerTurnPhase', 'Play')
        b.glob[s.G.SEL_MIN] = o.get('selectionMinCount') or 0
        b.glob[s.G.SEL_MAX] = o.get('selectionMaxCount') or 0
        b.glob[s.G.SEL_COUNT] = o.get('selectionSelectedCount') or 0
        if d.get('eventId') == 'NEOW':
            b.glob[s.G.EVENT_FLAGS] = s.EventFlag.ANCIENT
        if screen == 'Treasure':
            b.glob[s.G.TREASURE_PHASE] = s.TreasurePhase.RELIC
        if screen == 'CardSelection':
            b.glob[s.G.KIND_SUB] = s.CardSelectSub.SIMPLE_GRID
        pos = o['map']
        b.glob[s.G.CUR_ROW] = pos['currentRow'] if pos['currentRow'] is not None else -1
        b.glob[s.G.CUR_COL] = pos['currentCol'] if pos['currentCol'] is not None else -1
        b.glob[s.G.MAP_ROWS] = max((n['row'] for n in d['map']), default=-1) + 1
        available = {(int(x.split(',')[0]),
            int(x.split(',')[1].split(':')[0])) for x in candidates} if screen == 'MapPoint' else set()
        visited = {(n['col'], n['row']) for n in pos['nodes'] if n['visited']}
        for n in d['map']:
            xy = (n['col'], n['row'])
            state = s.MapNodeState.NORMAL
            if xy == (pos['currentCol'], pos['currentRow']):
                state = s.MapNodeState.CURRENT
            elif xy in available:
                state = s.MapNodeState.REACHABLE
            elif xy in visited:
                state = s.MapNodeState.VISITED
            self.nodes[xy] = b.add(s.Table.MAP_NODES, row=n['row'], col=n['col'],
                point_type=self.vid('enum:MapPointType', n['type']), state=state)
        for n in d['map']:
            for to in n['children']:
                xy = (to['col'], to['row'])
                if xy in self.nodes:
                    b.add(s.Table.MAP_EDGES, from_node_row=self.nodes[n['col'], n['row']],
                        to_node_row=self.nodes[xy])
        hero = self.creature(dict(id=d['character'], hp=player['currentHp'], maxHp=player['maxHp'],
            block=player['block'], powers=d['playerPowers']), 0, True)
        self.allies = {0: hero}
        extra_seat = {}
        self.character_features = {}
        if self.character != 'IRONCLAD':
            for ally in d['allies'] or ():
                if ally['isPlayer']:
                    self.allies[ally['index']] = hero
                elif ally['isPet']:
                    self.allies[ally['index']] = self.creature(ally, ally['index'], pet=True)
            orbs = d['orbs'] or []
            arrows = d['arrows'] or []
            available_arrows = sum(status == 'Retrieved' for status in arrows)
            extra_seat.update(orb_capacity=d['orbCapacity'] or 0, arrow_slots=len(arrows),
                              arrows_available=available_arrows, stars_gained_turn=d['starsGainedThisTurn'] or 0)
            for index, orb in enumerate(orbs):
                b.add(s.Table.ORBS, seat=0, pos=index, orb_id=self.vid('orb', orb['id']),
                      passive=orb['passive'], evoke=orb['evoke'])
            for index, status in enumerate(arrows):
                b.add(s.Table.ARROWS, seat=0, slot=index, status=self.vid('enum:ArrowStatus', status))
            self.character_features = dict(orbs=[orb['id'] for orb in orbs], orb_capacity=extra_seat['orb_capacity'],
                                           stars=d['stars'], arrows=arrows,
                                           pets=[a['id'] for a in d['allies'] or [] if a['isPet']])
        self.enemies = [self.creature(f, i) for i, f in enumerate(d['enemies'] or [])]
        b.add(s.Table.SEATS, seat=0, character_id=self.vid('character', d['character']), creature_row=hero,
            private_visible=1, alive=1, hp=player['currentHp'], max_hp=player['maxHp'],
            block=player['block'], gold=player['gold'], potion_slots=player['potionSlots'],
            energy=player['energy'], max_energy=d.get('maxEnergy', 0), stars=d.get('stars', 0), **extra_seat,
            turn_number=d.get('turn') or 0, hand_count=len(d['hand'] or []),
            draw_count=len(d['draw'] or []), discard_count=len(d['discard'] or []),
            exhaust_count=len(d['exhaust'] or []), deck_count=len(d['deck']))
        playable = {i['handIndex'] for i in d['context'] if i['kind'] == 'PlayCard'} if screen == 'Combat' else set()
        self.hand = [self.card(c, s.Zone.HAND, i, playable=i in playable) for i,
            c in enumerate(d['hand'] or [])]
        for key, zone in [('draw', s.Zone.DRAW), ('discard', s.Zone.DISCARD), ('exhaust', s.Zone.EXHAUST),
            ('deck', s.Zone.DECK)]:
            if zone == s.Zone.DECK and b.glob[s.G.IN_COMBAT]:
                continue
            counts = Counter((json.dumps(c, sort_keys=True) for c in d[key] or []))
            for serialized, count in sorted(counts.items(),
                key=lambda pair: (json.loads(pair[0])['id'], pair[0])):
                self.card(json.loads(serialized), zone, -1, count)
        for i, item in enumerate(o['relics']):
            b.add(s.Table.RELICS, seat=0, zone=s.ItemZone.OWNED, pos=i,
                relic_id=self.vid('relic', item['modelId'].split('.')[-1]), counter=item['counter'])
        for i, item in enumerate(d['potionSlots']):
            if item:
                self.potions[i] = b.add(s.Table.POTIONS, seat=0, zone=s.ItemZone.OWNED, slot=i,
                    potion_id=self.vid('potion', item.split('.')[-1]))
        ordered = []
        for i, candidate in enumerate(choices):
            verb, source, row, target, aux = self.action(screen, candidate, i, d)
            signature = (int(verb), 0, int(source), row, target, aux)
            b.add(s.Table.ACTIONS, verb=verb, seat=0, src_table=source, src_row=row, tgt_row=target, aux=aux)
            ordered.append((signature, candidate['slotIndex']))
        if len({a for a, _ in ordered}) != len(ordered):
            raise ValueError(f'Duplicate action representation in {screen}')
        col = s.ForecastCol
        forecast = np.zeros((2 * len(self.enemies), s.FORECAST_N_COLS), dtype=np.int32)
        for i, owner in enumerate(self.enemies):
            for horizon in (1, 2):
                row = forecast[2 * i + horizon - 1]
                row[[col.OWNER_ROW, col.FLAGS, col.AHEAD, col.CLASS, col.MOVE_ORD, col.SHOWN_ORD]] = (owner,
                    s.ForecastFlag.NO_INTENTS, horizon, s.ForecastClass.UNKNOWN, -1, -1)
                row[col.DMG_SEAT0:col.DMG_SEAT3 + 1] = -1
        b.forecast = forecast
        # Unimplemented public calculations carry no rows. Hidden-draw data is never emitted.
        b.calc = tuple((np.empty((0, width), dtype=np.int32) for width in s.CALC_N_COLS))
        return (b.build(), [slot for _, slot in sorted(ordered)])

    def action(self, screen, candidate, i, d):
        s, b = (self.s, self.b)
        v, t = (s.Verb, s.Table)
        name = candidate['label']
        slot = candidate['slotIndex']
        if screen == 'Combat':
            move = next((c for c in d['context'] if c['slot'] == slot))
            target = self.enemies[move['enemyIndex']] if move['enemyIndex'] >= 0 else -1
            if move.get('allyIndex', -1) >= 0:
                target = self.allies[move['allyIndex']]
            elif '->player0' in name:
                target = self.allies[0]
            if move['kind'] == 'PlayCard':
                return (v.PLAY_CARD, t.CARDS, self.hand[move['handIndex']], target, 0)
            if move['kind'] == 'UsePotion':
                return (v.USE_POTION, t.POTIONS, self.potions[move['potionIndex']], target, 0)
            if move['kind'] == 'EndTurn':
                return (v.END_TURN, -1, -1, -1, 0)
            raise ValueError(f'Unsupported combat action {move}')
        if screen == 'MapPoint':
            xy = tuple(map(int, name.split(':')[0].split(',')))
            return (v.TRAVEL, t.MAP_NODES, self.nodes[xy], -1, 0)
        if name in ('confirm_selection', 'cancel_selection'):
            return (v.CONFIRM_SELECTION if name == 'confirm_selection' else v.CANCEL, -1, -1, -1, 0)
        if screen == 'CardSelection':
            return (v.SELECT_CARD, t.CARDS, self.card(d['context']['choices'][i], s.Zone.CHOICE, i), -1, 0)
        if name in ('skip_card', 'skip_extra_card', 'skip_extra_potion', 'skip_relic'):
            return (v.SKIP, -1, -1, -1, 0)
        if name in ('leave', 'proceed'):
            return (v.PROCEED, -1, -1, -1, 0)
        if name.startswith(('take_card:', 'resolve_extra_card:')):
            c = {'id': name.split('.')[-1]}
            return (v.PICK_OFFER_CARD, t.CARDS, self.card(c, s.Zone.OFFER, i), -1, 0)
        key = 0
        ref_table = -1
        ref_row = -1
        price = 0
        flags = 0
        if screen in ('Event', 'CustomEvent'):
            kind = s.OptionKind.EVENT_OPTION
            ctx = d.get('context')
            if isinstance(ctx, list) and i < len(ctx):
                text_key = ctx[i]['textKey']
                if self.v.id('event_option_key', text_key) == 1 and ctx[i].get('relic'):
                    text_key = 'RELIC_OPTION'
                key = self.vid('event_option_key', text_key)
                if ctx[i].get('isProceed'):
                    flags |= int(s.OptionFlag.IS_PROCEED)
                if ctx[i].get('relic'):
                    ref_table = t.RELICS
                    ref_row = b.add(t.RELICS, seat=0, zone=s.ItemZone.OFFER, pos=i,
                        relic_id=self.vid('relic', ctx[i]['relic']), counter=-1)
        elif screen == 'RestSite':
            kind = s.OptionKind.REST_OPTION
            key = self.vid('rest_option', name.split(':')[0].upper())
            if name.startswith('smith:'):
                deck_index = int(name.split(':')[1])
                ref_table = t.CARDS
                ref_row = self.card(d['deck'][deck_index], s.Zone.CHOICE, i)
        elif screen == 'Reward':
            kind = s.OptionKind.CARD_REWARD_ALT
            if name.startswith('card_reward_alternative:'):
                key = self.vid('card_reward_alt', name.split(':')[-1].upper())
            else:
                kind = s.OptionKind.REWARD_ITEM
        elif screen == 'Treasure':
            kind = s.OptionKind.TREASURE_RELIC
            ref_table = t.RELICS
            ref_row = b.add(t.RELICS, seat=0, zone=s.ItemZone.OFFER, pos=i,
                relic_id=self.vid('relic', name.split(':')[-1]), counter=-1)
        elif screen == 'Shop':
            kind = s.OptionKind.SHOP_ENTRY
            parts = name.split(':')
            price = int(parts[-1].removeprefix('price=')) if parts[-1].startswith('price=') else 0
            flags = int(s.OptionFlag.STOCKED | s.OptionFlag.AFFORDABLE)
            if len(parts) > 2 and '.' in parts[2]:
                category, entry = parts[2].split('.', 1)
                section = category
                if category == 'CARD':
                    ref_table = t.CARDS
                    if parts[0] == 'remove_card':
                        section = 'CARD_REMOVAL'
                        ref_row = self.card(d['deck'][int(parts[1])], s.Zone.CHOICE, i)
                    else:
                        levels = self.cards.get(str(self.v.id('card', entry)), [])
                        section = 'COLORLESS_CARD' if levels and levels[0].get('pool') == 'COLORLESS_CARD_POOL' else 'CHARACTER_CARD'
                        ref_row = self.card({'id': entry}, s.Zone.OFFER, i)
                if category == 'RELIC':
                    ref_table = t.RELICS
                    ref_row = b.add(t.RELICS, seat=0, zone=s.ItemZone.OFFER, pos=i,
                        relic_id=self.vid('relic', entry), counter=-1)
                if category == 'POTION':
                    ref_table = t.POTIONS
                    ref_row = b.add(t.POTIONS, seat=0, zone=s.ItemZone.OFFER, slot=i,
                        potion_id=self.vid('potion', entry))
                key = self.vid('shop_section', section)
        else:
            raise ValueError(f'Unsupported screen {screen}')
        row = b.add(t.OPTIONS, kind=kind, seat=0, pos=i, key_id=key, price=price, flags=flags,
            ref_table=ref_table, ref_row=ref_row)
        return (v.CHOOSE_OPTION, t.OPTIONS, row, -1, 0)
