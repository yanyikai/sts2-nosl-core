"""Project public iRyougi decisions into the released AlphaDefect checkpoints' inputs.

The policy receives the real legal actions. Unported forecast and history features keep
their format defaults. Numerical equivalence with the original encoder is not claimed.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


def make_policy(args):
    source = args.source.resolve()
    sys.path[:0] = [str(source/"tools"), str(source/"python"), str(Path(__file__).resolve().parents[1])]
    from ability_test import load_net
    from alpha_baseline import POLICIES
    import torch
    from sts2env import protocol as p
    from sts2rl.actor import MODE_RUN
    from sts2rl.features import Ragged, collate_ragged

    character = args.character.upper()
    released = POLICIES[character]
    with args.weights.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest() != released.sha256:
            raise ValueError(f"Expected the released {character} v{released.version} checkpoint")
    vocab = {k:i for i,k in enumerate((source/"engine/catalog/vocab.txt").read_text(encoding="utf-8-sig").splitlines())}
    entities = json.loads((source/"engine/catalog/v0.114.0/catalog.json").read_bytes())["entities"]
    catalog = {e["key"]:e for e in entities}
    torch.set_num_threads(1)
    net, checkpoint = load_net(str(args.weights))
    if ((checkpoint["version"], checkpoint["obs_format"], checkpoint.get("character", "DEFECT"))
            != (released.version, released.obs_format, character)):
        raise ValueError("Incorrect policy version, observation version, or character")
    net = net.to(args.device).eval()
    training_example = []

    def score(frame):
        obs = project(frame, vocab, catalog, p, released.obs_format)
        ragged = Ragged.from_obs([obs], np.array([MODE_RUN]))
        batch = collate_ragged(ragged).to(args.device)
        logits, _ = net(batch)
        return obs, logits[batch["cand_step"],batch["cand_slot"]]

    @torch.inference_mode()
    def policy(frame):
        obs, values = score(frame)
        scores = values.cpu().numpy()
        if len(scores) != obs.num_actions or not np.isfinite(scores).all():
            raise ValueError("Policy did not return finite scores for all legal actions")
        pick = int(scores.argmax())
        if args.train_smoke and not training_example and frame["screen"]=="Combat" and len(scores)>1:
            training_example.append((frame,pick))
        return frame["obs"]["candidates"][pick]["slotIndex"], {
            "options_scored":len(scores),"tokens":len(obs.tok_ints),"logit_range":float(np.ptp(scores))}

    def train_smoke(terminal):
        if terminal["outcome"] not in {"PlayerDefeated","Victory"} or not training_example:
            raise ValueError("An actual terminal outcome and a nontrivial combat choice are required")
        frame,pick=training_example[0]
        reward=1. if terminal["outcome"]=="Victory" else -1.
        optimizer=torch.optim.SGD(net.parameters(),lr=0.0001)
        _,before=score(frame)
        loss=-reward*before.log_softmax(0)[pick]
        optimizer.zero_grad()
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True))
        changed_param=next(p for p in net.parameters() if p.grad is not None and p.grad.abs().max().item()>0)
        original=changed_param.detach().clone()
        optimizer.step()
        if norm<=0 or torch.equal(original,changed_param):
            raise ValueError("SGD produced no parameter change")
        with torch.no_grad():
            _,after=score(frame)
        return dict(example_seq=frame["seq"], example_screen=frame["screen"], action_index=pick,
                    outcome=terminal["outcome"], reward=reward, gradient_norm=norm,
                    logit_before=float(before[pick].detach()),logit_after=float(after[pick]),
                    parameter_max_change=float((changed_param.detach()-original).abs().max()))
    policy.train_smoke=train_smoke
    return policy


def project(frame, vocab, catalog, protocol, version):
    token_kind,zones,action_kind = protocol.TokenKind,protocol.Zone,protocol.ActionKind
    native,detail,screen = frame["obs"],frame["detail"],frame["screen"]
    choices=native["candidates"]
    character=detail["character"]
    character_key="CHARACTER."+character
    player=native["player"]
    in_combat = screen == "Combat" or (screen=="CardSelection" and detail["context"]["isLiveCombatSelection"])
    kinds = {"Event":"EVENT","MapPoint":"MAP","Combat":"COMBAT","Reward":"CARD_REWARD",
             "RestSite":"REST_SITE","Shop":"SHOP","CardSelection":"CARD_SELECT","Treasure":"TREASURE"}
    if screen not in kinds:
        raise ValueError(f"Unported AlphaDefect decision surface: {screen}")
    token_rows,token_features,action_rows,action_features=[],[],[],[]
    def vid(key):
        return vocab.get(key,1) if key else 0
    def token(kind, key=None, zone=zones.NONE, owner=-1, extra=0, values=()):
        token_rows.append([kind,vid(key),zone,owner,extra])
        row=np.zeros(protocol.TOK_FEATS,np.float32)
        for i,value in dict(values).items():
            row[i]=value
        token_features.append(row)
        return len(token_rows)-1
    def snake(name):
        return re.sub(r"(?<=[a-z0-9])(?=[A-Z])","_",name).upper()
    def card(c,zone,can_play=False):
        key="CARD."+c["id"]
        item=catalog.get(key,{})
        variables=(item.get("upgrade",{}) if c["upgrades"] else item).get("vars",{})
        kws=c.get("keywords",[])
        damage=variables.get("Damage",variables.get("CalculatedDamage",0))
        if c.get("forgedBaseDamage") is not None:
            damage=c["forgedBaseDamage"]
        block=variables.get("Block",variables.get("CalculatedBlock",0))
        vals={0:0 if c.get("xCost") else c["cost"],1:bool(c.get("xCost")),2:c.get("starCost",-1),
              3:c["upgrades"],4:can_play,5:damage,6:block,9:"Ethereal" in kws,10:"Retain" in kws,
              11:"Exhaust" in kws,12:"Unplayable" in kws,15:"Innate" in kws}
        if zone!=zones.HAND:
            vals.update({16:damage,17:block})
        return token(token_kind.CARD,key,zone,values=vals)

    coord=lambda n:(n["col"],n["row"])
    room_types=["Unassigned","Monster","Elite","Boss","Treasure","Shop","Event","RestSite","Map"]
    energy=player["energy"] if in_combat else 0
    token(token_kind.GLOBAL,character_key,extra=vid("ACT."+snake(detail["actName"]).removesuffix("_ACT")),
          values={0:native["actIndex"],1:detail["floor"],2:native["ascensionLevel"],3:player["gold"],4:player["currentHp"],
                  5:player["maxHp"],6:energy,7:detail["maxEnergy"] if in_combat else 0,8:detail.get("stars",0),
                  9:detail.get("turn") or 0,10:detail.get("orbCapacity") or 0,11:player["potionSlots"],12:len(detail["deck"]),13:in_combat,
                  14:room_types.index(detail["room"]) if detail["room"] in room_types else 0,15:native["selectionSelectedCount"]})
    enemies,hand,pots,nodes=[],[],{},{}
    if in_combat:
        ally=token(token_kind.CREATURE,character_key,zones.ALLY,values={0:player["currentHp"],1:player["maxHp"],
            2:player["block"],3:1,4:1,5:1})
        def powers(rows, owner, zone):
            for i,pw in enumerate(rows):
                token(token_kind.POWER,"POWER."+pw["id"],zone,owner,values={0:pw["amount"],7:i})
        powers(detail["playerPowers"],ally,zones.ALLY)
        allies={}
        for member in detail["allies"]:
            if member["isPlayer"]:
                allies[member["index"]]=ally
            else:
                pet=token(token_kind.CREATURE,"MONSTER."+member["id"],zones.ALLY,extra=member["index"],
                          values={0:member["hp"],1:member["maxHp"],2:member["block"],3:member["isAlive"],4:member["isHittable"]})
                allies[member["index"]]=pet
                powers(member["powers"],pet,zones.ALLY)
        for position,orb in enumerate(detail["orbs"]):
            token(token_kind.ORB,"ORB."+orb["id"],zones.ALLY,owner=ally,
                  values={0:position,1:orb["passive"],2:orb["evoke"]})
        if character=="SILENT":
            token(token_kind.COMBAT_STAT,zone=zones.ALLY,owner=ally,values={
                0:2,1:detail["cardsDiscardedThisTurn"],2:detail["cardsDrawnThisCombat"]})
        if character=="REGENT":
            token(token_kind.POWER,"STAT:STARS",zones.ALLY,owner=ally,values={0:detail["starsGainedThisTurn"]})
        if character=="FOOL":
            arrows=detail["arrows"]
            token(token_kind.COMBAT_STAT,zone=zones.ALLY,owner=ally,values={
                0:4,1:len(arrows),2:arrows.count("Retrieved"),3:arrows.count("Away")})
        intent_bits={"Attack":0,"DeathBlow":0,"Buff":1,"Debuff":2,"DebuffStrong":2,"CardDebuff":2,
                     "StatusCard":2,"Defend":3,"Heal":4,"Summon":4,"Stun":5,"Sleep":5,"Escape":5}
        for i,e in enumerate(detail["enemies"]):
            vals={0:e["hp"],1:e["maxHp"],2:e["block"],3:e["hp"]>0,4:e["hittable"]}
            for intent in e["intents"] or []:
                vals[9+intent_bits.get(intent["type"],6)]=1
                if intent.get("hits"):
                    vals.update({6:intent["singleDamage"],7:intent["hits"],8:vals.get(8,0)+intent["damage"]})
            enemy=token(token_kind.CREATURE,"MONSTER."+e["id"],zones.ENEMY,extra=i,values=vals)
            enemies.append(enemy)
            powers(e["powers"],enemy,zones.ENEMY)
        for i,c in enumerate(detail["hand"]):
            hand.append(card(c,zones.HAND,native["hand"][i]["canPlay"]))
        for field,zone in (("draw",zones.DRAW),("discard",zones.DISCARD),("exhaust",zones.EXHAUST)):
            for c in detail[field] or []: card(c,zone)
    else:
        for c in detail["deck"]: card(c,zones.DECK)
    for relic in native["relics"]:
        token(token_kind.RELIC,relic["modelId"],zones.ALLY)
    for i,key in enumerate(detail["potionSlots"]):
        if key: pots[i]=token(token_kind.POTION,"POTION."+key,zones.ALLY,values={0:i})
    if screen=="MapPoint":
        offered={tuple(map(int,x["label"].split(":")[0].split(","))) for x in choices}
        map_snapshot=native["map"]
        visited={coord(n) for n in map_snapshot["nodes"] if n["visited"]}
        descendants={}
        for n in sorted(detail["map"],key=lambda n:-n["row"]):
            descendants[coord(n)]={coord(n)}.union(*(descendants.get(coord(child),set()) for child in n["children"]))
        routes=[descendants.get(c,{c}) for c in sorted(offered)]
        for n in detail["map"]:
            c=coord(n)
            values={0:c[1],1:c[0],2:c in visited,3:c in offered,4:c==(map_snapshot["currentCol"],map_snapshot["currentRow"]),
                    5:any(c in route for route in routes)}
            values.update({6+i:child["col"]+1 for i,child in enumerate(n["children"][:3])})
            values.update({9+i:c in route for i,route in enumerate(routes[:7])})
            nodes[c]=token(token_kind.MAP_NODE,"MAPNODE:"+n["type"],values=values)
    combats={x["slot"]:x for x in detail["context"]} if screen=="Combat" else {}
    event={x["key"]:x for x in detail["context"] or []} if screen=="Event" else {}
    for i,choice in enumerate(choices):
        label=choice["label"]; prefix=label.split(":")[0]
        left=right=-1; key=None; price=0
        if screen=="Combat":
            action=combats[choice["slotIndex"]]
            kind={"PlayCard":action_kind.PLAY_CARD,"EndTurn":action_kind.END_TURN,"UsePotion":action_kind.USE_POTION}[action["kind"]]
            if kind==action_kind.PLAY_CARD: left=hand[action["handIndex"]]
            if kind==action_kind.USE_POTION: left=pots[action["potionIndex"]]
            if action["enemyIndex"]>=0: right=enemies[action["enemyIndex"]]
            elif action["allyIndex"]>=0: right=allies[action["allyIndex"]]
        elif screen=="MapPoint":
            kind=action_kind.MAP_MOVE; left=nodes[tuple(map(int,prefix.split(",")))]
        elif screen=="Event":
            e=event[label]; kind=action_kind.EVENT_OPTION
            left=token(token_kind.OPTION,"EVENTOPT:"+e["textKey"],zones.OFFER,extra=vid("RELIC."+e["relic"]) if e["relic"] else 0,
                       values={0:not e["enabled"],1:e["isProceed"]})
        elif screen=="Reward" and prefix in ("take_card", "resolve_extra_card"):
            kind=action_kind.PICK_CARD_REWARD; left=card(detail["context"][i]["card"],zones.OFFER)
        elif screen=="Reward" and (prefix in ("skip_card","card_reward_alternative")
                                   or (prefix=="skip_extra_card" and any(c["label"].startswith("resolve_extra_card:") for c in choices))):
            kind=action_kind.CARD_REWARD_ALT; key="ALT:"+(label.split(":")[-1].upper() if ":" in label else "SKIP")
        elif screen=="CardSelection":
            if label=="confirm_selection": kind=action_kind.CONFIRM_SELECTION
            elif label=="cancel_selection": kind=action_kind.LEAVE
            elif label.startswith("CARD."): kind=action_kind.SELECT_CARD; left=card(detail["context"]["choices"][i],zones.OFFER)
            else: raise ValueError(f"Unported selection {label}")
        elif screen=="Treasure":
            kind=action_kind.PICK_RELIC if prefix=="relic" else action_kind.SKIP_RELIC
            if kind==action_kind.PICK_RELIC: left=token(token_kind.RELIC,"RELIC."+label.split(":")[1],zones.OFFER)
        elif screen=="Shop":
            if prefix=="leave": kind=action_kind.LEAVE
            elif prefix in ("buy_card","buy_relic","buy_potion","remove_card"):
                kind=action_kind.BUY; item=label.split(":")[2]; price=int(label.rsplit("=",1)[1])
                ent={"buy_card":token_kind.CARD,"buy_relic":token_kind.RELIC,"buy_potion":token_kind.POTION,"remove_card":token_kind.OPTION}[prefix]
                left=token(ent,"SHOP:CARD_REMOVAL" if prefix=="remove_card" else item,zones.OFFER)
            else: raise ValueError(f"Unported shop action {label}")
        elif screen=="RestSite":
            kind=action_kind.REST_OPTION
            left=token(token_kind.OPTION,"REST:"+prefix.upper(),zones.OFFER)
            if label.startswith("smith:") and "CARD." in label:
                right=token(token_kind.CARD,"CARD."+label.split("CARD.",1)[1].split(":")[0],zones.OFFER)
        else:
            raise ValueError(f"Unported AlphaDefect action {screen}/{label}")
        action_rows.append([kind,left,right,vid(key),0]); row=np.zeros(protocol.CAND_FEATS,np.float32); row[0]=price; action_features.append(row)
    header=np.zeros(protocol.HEADER_INTS,np.int32)
    header[:12]=[version,getattr(protocol.DecisionKind,kinds[screen]),len(token_rows),len(action_rows),0,0,native["actIndex"],detail["floor"],
            player["currentHp"],player["maxHp"],player["gold"],in_combat]
    header[13]=frame["seq"]
    for i,k in ((16,"boss"),(17,"secondBoss")):
        if detail.get(k):
            boss_key="ENCOUNTER."+snake(detail[k])
            if boss_key not in vocab and boss_key+"_BOSS" in vocab:
                boss_key+="_BOSS"
            header[i]=vid(boss_key)
    header[25]=1+bool(detail.get("secondBoss")); header[27]=max(0,10-len(hand)) if in_combat else 0
    return protocol.Obs(header,np.array(token_rows,np.int32),np.array(token_features),np.zeros((len(token_rows),protocol.TOK_PRIV),np.float32),
                 np.array(action_rows,np.int32),np.array(action_features))
