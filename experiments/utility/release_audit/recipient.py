"""Local two-projection file handoff. No client factors enter the recipient."""
import json
import struct
import sys
from pathlib import Path
from time import perf_counter_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"verified"))
import loop

# Fixed-order artifact: one header followed by two row-major (A, B) arrays.
HEADER = struct.Struct("<III")
VALUES = struct.Struct("<1152i")


def encode(seed, j, pair):
    chunks = []
    for layer in loop.LAYERS:
        padded = loop.pad(pair[layer])
        chunks.append(HEADER.pack(seed, j, len(pair[layer].a.rows))+
                      VALUES.pack(*padded["a"], *padded["b"]))
    return b"".join(chunks)


class Reject(ValueError):
    pass


def check(test, reason):
    if not test:
        raise Reject(reason)


class Receiver:
    def __init__(self, seed, digest, verifier):
        self.src = loop.source(seed)
        self.seed = seed
        self.digest = digest
        self.verifier = verifier
        self.state = (0, loop.sha(["p333", seed, self.src["manifest"]]), (8,8))

    def accept(self, buf, rows):
        j, head, previous = self.state
        start = clock()
        check(len(buf)==2*(HEADER.size+VALUES.size), "length")
        factors, ranks = [], []
        for i,layer in enumerate(loop.LAYERS):
            offset = i*(HEADER.size+VALUES.size)
            seed, number, r = HEADER.unpack_from(buf, offset)
            check((seed,number)==(self.seed,j+1), "round")
            meta = loop.metadata(seed,j+1,layer,previous[i],self.src)
            check(meta==rows[i]["meta"] and r==meta["ro"] and r in (8,9), "rank")
            values = VALUES.unpack_from(buf, offset+HEADER.size)
            a,b = values[:576],values[576:]
            check(not any(a[64*r:]) and not any(x for p,x in enumerate(b) if p%9>=r), "padding")
            factors.append(dict(a=a,b=b))
            ranks.append(r)
        parsed = clock()
        # Use the pinned native factor-plan encoder only for its candidate digest.
        # Fixed placeholders are discarded, never used to authorize a client.
        for row,factor in zip(rows,factors):
            zero = dict(a=[0]*576,b=[0]*576)
            result = self.digest.call(state=row["state"], witness=dict(
                candidate=factor,clients=[zero]*row["meta"]["n"]))
            check(result["candidate_digest"]==row["plan"]["candidate_digest"],"digest")
        hashed = clock()
        for row in rows:
            head = loop.validate(row, row["meta"], head, self.verifier)
        self.state = (j+1,head,tuple(ranks))
        return dict(parse_ms=(parsed-start)/1e6,digest_rpc_ms=(hashed-parsed)/1e6,
                    verify_rpc_ms=(clock()-hashed)/1e6)


def main(exe):
    digest, verifier = loop.Worker(exe,"replay"),loop.Worker(exe,0)
    try:
        prior = None
        for line in sys.stdin:
            seed, j, filename = json.loads(line)
            if j==1:
                recipient = Receiver(seed,digest,verifier)
            assert recipient.seed==seed and recipient.state[0]==j-1
            path = Path(filename)
            rows = loop.read(loop.R/f"{seed}-{j}.json")
            start = clock()
            buf = path.read_bytes()
            read = clock()
            obs = recipient.accept(buf,rows)
            elapsed = (clock()-start)/1e6
            # Repeat each rejection against a fresh copy of the prior state.
            probe = Receiver(seed,digest,verifier)
            if j>1:
                probe.state = prior
            prior = recipient.state
            changed = bytearray(buf)
            changed[HEADER.size] ^= 1
            stale = bytearray(buf)
            struct.pack_into("<I",stale,4,j-1)
            padded = bytearray(buf)
            assert rows[0]["meta"]["ro"]==8
            struct.pack_into("<i",padded,HEADER.size+4*8*64,1)
            tests = dict(length=buf[:len(buf)//2],round=stale,padding=padded,digest=changed)
            rejected = []
            for label, bad in tests.items():
                state = probe.state
                try:
                    probe.accept(bad,rows)
                except Reject as e:
                    assert str(e)==label and probe.state==state
                    rejected.append(label)
                else:
                    raise ValueError(label)
            print(json.dumps(dict(seed=seed,round=j,bytes=len(buf),read_ms=(read-start)/1e6,
                       **obs,total_ms=elapsed,head=recipient.state[1],rejected=rejected)),flush=True)
    finally:
        digest.close()
        verifier.close()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main(sys.argv[1])
