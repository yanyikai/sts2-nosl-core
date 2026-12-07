"""Run the published Spire Zero general NoSL champion on the v0.114.0 Ironclad panel."""

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from prepare_spire_zero import DEFAULT_GAME, DEFAULT_WORK, GAME_SHA, PROFILE_SHA, PROJECT, REVISION, WEIGHTS, digest, verify


PANEL_SHA = '31f1f3ffd315bedd9c0ca08090bd6bb997d755fd377216bba40a14ca9a0fc988'
SEARCH_SOURCE_SHA = {1: '15acf9167ca6d848563a3911a0584c70c5cad24661dd3f0d8f8afc87cd48334a',
                     2: '083c273ef106e5a6c797108309e39ed6bd98a09f21268d652273604702227976'}
CHAMPION = ('combat pimc c0-nosl-2 + f0-nosl-2 8x300, combat prompts first, '
            'macro l0 v0-nosl-2, macro prompts l0 v0-nosl-2')


def parse_record(file, index, seed):
    raw = json.loads(file.read_bytes())
    if (raw['seed'],raw['character'],raw['ascension']) != (seed,'IRONCLAD',10):
        raise ValueError('Game identity does not match reservation')
    config = raw['config']
    if (config['env'],config['game'],config['champion']) != ('NoSL','v0.114.0',CHAMPION) or config.get('mode') or config.get('auto_win'):
        raise ValueError('Unexpected game or policy configuration')
    tag = {'won':'win','lost':'loss','failed':'host_error','truncated':'step_cap'}[raw['outcome']]
    # Upstream Reports.cs counts the macro "random" and combat "play" brains as placeholders.
    return dict(panel_index=index,seed=seed,result=tag,character='IRONCLAD',ascension=10,act=raw['act']+1,
                floor=raw['floor'],seconds=raw['elapsed_ms']/1000,game_errors=raw['game_errors'],
                random_decisions=sum(raw['brains'].get(key,0) for key in ('random','play')),
                decisions=sum(raw['surfaces'].values()),failure=raw.get('failure'))


def peak_working_set_mb(process):
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [('cb',wintypes.DWORD),('page_faults',wintypes.DWORD)] + [
            (field,ctypes.c_size_t) for field in ['peak_working','working','peak_paged','paged',
                                                  'peak_nonpaged','nonpaged','pagefile','peak_pagefile']]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    queried = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(process._handle)),
                                                       ctypes.byref(counters),counters.cb)
    return round(counters.peak_working / 2**20,1) if queried else None


def game(index, seed, folder, command, env, repo):
    file = folder/'raw'/f'{index:04d}.jsonl'
    log = folder/'logs'/f'{index:04d}.log'
    start = time.monotonic()
    try:
        argv = [*command,'--start',str(index),'--n','1','--records',str(file),'--progress']
        with log.open('xb') as out, subprocess.Popen(argv,env=env,cwd=repo,stdout=out,stderr=subprocess.STDOUT,
                                                     creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            try:
                proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            peak = peak_working_set_mb(proc)
        row = parse_record(file,index,seed)
        row['exit_code'] = proc.returncode
        row['peak_working_set_mb'] = peak
        return row
    except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
        tag = 'timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'driver_error'
        return dict(panel_index=index,seed=seed,character='IRONCLAD',ascension=10,result=tag,failure=str(exc),
                    seconds=time.monotonic()-start)


def publish(db, folder, earlier):
    path = folder/'results.pending'
    with path.open('w',encoding='utf-8',newline='\n') as out:
        for row, in db.execute('SELECT record FROM reservations WHERE record IS NOT NULL ORDER BY idx'):
            out.write(row+'\n')
    os.replace(path,folder/'results.jsonl')
    if earlier:
        merged = folder.parent/'results.pending'
        with merged.open('wb') as out:
            out.write(earlier.read_bytes())
            out.write((folder/'results.jsonl').read_bytes())
        os.replace(merged,folder.parent/'results.jsonl')


def audit(folder, panel, phase):
    file = folder/'state.sqlite'
    counts = Counter()
    placeholder_rows = []
    game_error_rows = []
    missing_raw = []
    with sqlite3.connect(file.resolve(strict=True).as_uri()+'?mode=ro',uri=True) as db:
        stored = db.execute('SELECT idx,seed,record FROM reservations ORDER BY idx').fetchall()
    raw_folder = folder/'raw'
    if phase == 1 and not raw_folder.exists():
        raw_folder = folder.parent/'raw'
    for index,seed,line in stored:
        if panel[index] != seed or (index < 17) != (phase == 1):
            raise ValueError(f'Invalid phase or seed for reservation {index}')
        if not line:
            counts['in_progress'] += 1
            continue
        saved = json.loads(line)
        counts[saved['result']] += 1
        source = raw_folder/f'{index:04d}.jsonl'
        if not source.is_file() or not source.stat().st_size:
            missing_raw.append(index)
            continue
        row = parse_record(source,index,seed)
        if row['result'] != saved['result']:
            raise ValueError(f'Raw outcome does not match the journal at {index}')
        if row['random_decisions']:
            placeholder_rows.append([index,row['random_decisions']])
        if row['game_errors']:
            game_error_rows.append([index,row['game_errors']])
    print(json.dumps(dict(phase=phase,reservations=len(stored),outcomes=counts,settled_without_raw=missing_raw,
                          rows_with_placeholder_decisions=placeholder_rows,rows_with_game_errors=game_error_rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,default=DEFAULT_WORK,help='Output directory of prepare_spire_zero.py')
    parser.add_argument('--output',type=Path,required=True,help='Private output root shared by both panel phases')
    parser.add_argument('--phase',type=int,choices=[1,2],required=True)
    parser.add_argument('--panel',type=Path,default=PROJECT/'runs/baseline-20261203/seeds.txt')
    parser.add_argument('--diagnostic',type=Path,help='Separate non-panel seed list, with visibility probes enabled')
    parser.add_argument('--audit-only',action='store_true',help='Read the formal journal and native game records to verify outcomes and placeholder counts')
    parser.add_argument('--workers',type=int,default=4,help='Concurrent games; root search stays at two threads per game')
    parser.add_argument('--worker-file',type=Path,help='Optional file containing 0 to drain, or 1 to 20 concurrent games')
    parser.add_argument('--game',type=Path,default=DEFAULT_GAME)
    parser.add_argument('--dotnet',type=Path,default=PROJECT/'runs/engine-deploy/dotnet-win/dotnet.exe')
    args = parser.parse_args()
    verify(args.panel,PANEL_SHA)
    panel = args.panel.read_text(encoding='utf-8-sig').splitlines()
    if len(panel) != 1000 or len(set(panel)) != 1000:
        raise ValueError('Formal panel must contain 1000 unique seeds')
    if args.audit_only:
        if args.diagnostic:
            raise ValueError('--audit-only reads the formal results')
        audit(args.output.resolve()/f'phase{args.phase}',panel,args.phase)
        return
    if not 1 <= args.workers <= 20:
        raise ValueError('--workers must be 1..20')
    repo = args.build.resolve(strict=True)/'upstream'
    bin_dir = repo/'src/Sts2Ai.SimWorker/bin/Release/net9.0'
    engine = repo/'engine/target/x86_64-pc-windows-gnu/release/sts2ai_engine.dll'
    source = repo/'engine/crates/sts2ai-engine/src'
    schema = source/'gen/schema.json'
    if hashlib.sha256((source/'determinize.rs').read_text(encoding='utf-8').encode()).hexdigest() != SEARCH_SOURCE_SHA[args.phase]:
        raise ValueError('Search source does not match requested phase')
    game_bin = args.game.resolve()/'data_sts2_windows_x86_64'
    verify(game_bin/'sts2.dll',GAME_SHA)
    if json.loads((game_bin.parent/'release_info.json').read_bytes())['version'] != 'v0.114.0':
        raise ValueError('Unexpected installed game release')
    verify(bin_dir/'veteran-profile.json',PROFILE_SHA)
    for name,expected in WEIGHTS.items():
        verify(repo/'weights/all'/name,expected)
    seed_file = (args.diagnostic or args.panel).resolve(strict=True)
    seeds = seed_file.read_text(encoding='utf-8-sig').splitlines()
    output = args.output.resolve()
    folder = output/f'phase{args.phase}'
    earlier = None
    if args.diagnostic:
        if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & set(panel) or any(not s.strip() for s in seeds):
            raise ValueError('Diagnostic seeds must be unique, nonempty and outside the panel')
        folder = output/f'diagnostic-{args.phase}-{digest(seed_file)[:16]}'
        start,stop = 0,len(seeds)
    elif args.phase == 1:
        start,stop = 0,17
    else:
        start,stop = 17,1000
        earlier = output/'phase1/results.jsonl'
        rows = [json.loads(line) for line in earlier.read_bytes().splitlines()]
        if [(r['panel_index'],r['seed']) for r in rows] != list(enumerate(seeds[:17])):
            raise ValueError('All 17 preceding reservations must be accounted for in phase1/results.jsonl')
    for sub in ['raw','logs']:
        (folder/sub).mkdir(parents=True,exist_ok=True)
    host = bin_dir/'Sts2Ai.SimWorker.dll'
    env = os.environ.copy()
    for key in ['SHINNKU_OPENER_AUDIT','SHINNKU_VISIBILITY_AUDIT','SHINNKU_BOSS_AUDIT']:
        env.pop(key,None)
    if args.diagnostic:
        env['SHINNKU_VISIBILITY_AUDIT']='1'
    env.update(STS2_GAME_VERSION='v0.114.0',STS2_BIN_DIR=str(game_bin),STS2AI_ENGINE_LIB=str(engine),
               STS2AI_ENGINE_SCHEMA=str(schema),DOTNET_ReadyToRun='0',DOTNET_PROCESSOR_COUNT='2',OMP_NUM_THREADS='1')
    command = [str(args.dotnet.resolve(strict=True)),str(host),'run','--champion','eval/champions/nosl.json',
               '--value','weights/all/v0-nosl-2.json','--env','NoSL','--character','IRONCLAD','--asc','10',
               '--workers','2','--seeds',str(seed_file),'--max-decisions','20000']
    manifest = dict(model='shinnku Spire Zero public general NoSL champion',ascension=10,environment='NoSL',character='IRONCLAD',
                    mode='standard',max_steps=20000,timeout_seconds=1800,worlds=8,nodes=300,search_threads=2,
                    policy_random_salt='strict-nosl-benchmark',source_revision=REVISION,game='v0.114.0',game_build=26909018,
                    panel_sha256=digest(seed_file),weights_sha256=WEIGHTS,start_index=start,end_index=stop-1,
                    bin_sha256={p.name:digest(p) for p in [host,bin_dir/'Sts2Ai.Harness.dll',bin_dir/'veteran-profile.json',engine,schema]})
    with (folder/'owner.lock').open('a+b') as lock, sqlite3.connect(folder/'state.sqlite') as db:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS reservations (idx INTEGER PRIMARY KEY, seed TEXT UNIQUE, started TEXT, record TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS configuration (json TEXT)')
        config = json.dumps(manifest,sort_keys=True)
        saved = db.execute('SELECT json FROM configuration').fetchone()
        if saved and saved[0] != config:
            raise ValueError('Previously reserved configuration differs')
        if not saved:
            db.execute('INSERT INTO configuration VALUES (?)',(config,))
            db.commit()
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        # An existing reservation is consumed even if its process or the coordinator died.
        for idx,seed in db.execute('SELECT idx,seed FROM reservations WHERE record IS NULL').fetchall():
            file = folder/'raw'/f'{idx:04d}.jsonl'
            if file.is_file() and file.stat().st_size:
                row = parse_record(file,idx,seed)
                db.execute('UPDATE reservations SET record=? WHERE idx=?',(json.dumps(row),idx))
                db.commit()
        claimed = dict(db.execute('SELECT idx,seed FROM reservations'))
        if any(i < start or i >= stop or seeds[i] != seed for i,seed in claimed.items()):
            raise ValueError('Reservation does not belong to this panel slice')
        waiting = iter(i for i in range(start,stop) if i not in claimed)
        active = {}
        paused = False
        with ThreadPoolExecutor(20 if args.worker_file else args.workers) as pool:
            while True:
                target = args.workers
                if args.worker_file and args.worker_file.exists():
                    target = int(args.worker_file.read_text().strip())
                    if not 0 <= target <= 20:
                        raise ValueError('Worker target must be 0..20')
                while not paused and len(active) < target:
                    i = next(waiting,None)
                    if i is None:
                        break
                    db.execute('INSERT INTO reservations VALUES(?,?,?,NULL)',(i,seeds[i],datetime.now(timezone.utc).isoformat()))
                    db.commit()
                    active[pool.submit(game,i,seeds[i],folder,command,env,repo)] = i
                if not active:
                    break
                done,_ = wait(active,return_when=FIRST_COMPLETED)
                for future in done:
                    i = active.pop(future)
                    row = future.result()
                    db.execute('UPDATE reservations SET record=? WHERE idx=?',(json.dumps(row),i))
                    db.commit()
                publish(db,folder,earlier)
                print(dict(db.execute("SELECT json_extract(record,'$.result'),COUNT(*) FROM reservations WHERE record IS NOT NULL GROUP BY 1")),flush=True)
                errors = db.execute("SELECT json_extract(record,'$.failure'),count(*) FROM reservations WHERE json_extract(record,'$.result') NOT IN ('win','loss') GROUP BY 1 HAVING count(*)>=2").fetchall()
                if args.phase == 1 and not args.diagnostic:
                    known = 'EngineException: sz_pimc: NoSL could not draw a queued move with the public intent'
                    errors = [(reason,n) for reason,n in errors if reason != known]
                elif args.phase == 2 and not args.diagnostic:
                    monitored = ('EngineException: sz_pimc: arena 12 is full',
                                 'EngineException: sz_pimc: NoSL could not draw a queued move with the public intent',
                                 'EngineException: sz_pimc: a world drawn at a card prompt: NoSL could not draw a queued move with the public intent')
                    for known in monitored:
                        recent = db.execute("SELECT COUNT(*) FROM (SELECT record FROM reservations WHERE record IS NOT NULL ORDER BY idx DESC LIMIT 50) WHERE json_extract(record,'$.failure')=?",(known,)).fetchone()[0]
                        if recent < 5:
                            errors = [(reason,n) for reason,n in errors if reason != known]
                if errors:
                    paused = True
        publish(db,folder,earlier)
        if paused:
            raise RuntimeError(f'Recurrent technical outcomes halted dispatch: {errors}')
        if db.execute('SELECT count(*) FROM reservations WHERE record IS NULL').fetchone()[0]:
            raise RuntimeError('Unsettled reservations were kept; no corresponding game has been relaunched')


if __name__ == '__main__':
    main()
