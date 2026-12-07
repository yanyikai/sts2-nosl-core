"""Compare both NoSL builds on an off-panel Test Subject fixture from SimWorker parity --dump."""

import argparse
import ctypes as ct
import json
from pathlib import Path


class Buffer(ct.Structure):
    _fields_ = [('ptr',ct.c_void_p),('size',ct.c_size_t)]


def library(path):
    dll = ct.CDLL(str(path.resolve(strict=True)))
    types = {
        'world_import': ([ct.c_char_p,ct.c_size_t,ct.c_uint64],ct.c_uint64),
        'world_determinize': ([ct.c_uint64,ct.c_uint64],ct.c_uint64),
        'world_hidden_key': ([ct.c_uint64],ct.c_uint64),
        'world_observe': ([ct.c_uint64,ct.POINTER(Buffer)],ct.c_int),
        'world_legal': ([ct.c_uint64,ct.POINTER(Buffer)],ct.c_int),
        'buf_free': ([Buffer],None),
        'world_free': ([ct.c_uint64],None),
    }
    for name,(args,result) in types.items():
        function = getattr(dll,'sz_'+name)
        function.argtypes = args
        function.restype = result
    return dll


def visible(dll, function, world):
    response = Buffer()
    if function(world,ct.byref(response)) != 0:
        raise RuntimeError('Engine did not return the visible state')
    try:
        return ct.string_at(response.ptr,response.size)
    finally:
        dll.sz_buf_free(response)


def check(path, folder):
    dll = library(path)
    rows = {}
    for src in folder.glob('*.export.json'):
        stem = src.name.split('.')[0]
        if not stem.isdigit():
            continue
        index = int(stem)
        body = src.read_bytes()
        world = dll.sz_world_import(body,len(body),0)
        if not world:
            raise ValueError(f'Invalid original world at decision {index}')
        handles = [world]
        try:
            observation = json.loads((folder/f'{index}.observation.json').read_bytes())
            operations = (dll.sz_world_observe,dll.sz_world_legal)
            reference = [visible(dll,f,world) for f in operations]
            if json.loads(reference[0]) != observation:
                raise ValueError(f'Original game and imported observation differ at decision {index}')
            a,b = [dll.sz_world_determinize(world,salt) for salt in (473123,79123)]
            handles.extend([a,b])
            if a and b:
                replay = dll.sz_world_determinize(a,79123)
                handles.append(replay)
                if not replay or dll.sz_world_hidden_key(replay) != dll.sz_world_hidden_key(b):
                    raise ValueError(f'Redraw depends on the first hidden state at decision {index}')
                if dll.sz_world_hidden_key(a) == dll.sz_world_hidden_key(world):
                    raise ValueError(f'Hidden state did not change at decision {index}')
                for sampled in (a,b,replay):
                    if [visible(dll,f,sampled) for f in operations] != reference:
                        raise ValueError(f'Public state or legal actions changed at decision {index}')
            rows[index] = (bool(a and b),observation['enemies'][0]['max_hp'])
        finally:
            for handle in handles:
                if handle:
                    dll.sz_world_free(handle)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1-engine',type=Path,required=True)
    parser.add_argument('--phase2-engine',type=Path,required=True)
    parser.add_argument('--fixture',type=Path,required=True,help='Single off-panel combat directory with combat.json and numbered exports')
    args = parser.parse_args()
    encounter = json.loads((args.fixture/'combat.json').read_bytes())
    if (encounter['game'],encounter['encounter'],encounter['ascension']) != ('v0.114.0','TEST_SUBJECT_BOSS',10):
        raise ValueError('Expected a v0.114.0 A10 Test Subject combat fixture')
    before = check(args.phase1_engine,args.fixture)
    after = check(args.phase2_engine,args.fixture)
    recovered = [i for i,(ok,_) in before.items() if not ok and after[i][0]]
    failures = [i for i,(ok,_) in after.items() if not ok]
    print(json.dumps(dict(decisions=len(after),forms=sorted({hp for _,hp in after.values()}),
                          fixed=sorted(recovered),remaining_failures=sorted(failures))))
    if not recovered or failures:
        raise RuntimeError('Fixture does not establish recovery with unchanged public state')


if __name__ == '__main__':
    main()
