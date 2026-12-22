"""Build isolated width-64 benchmark workers. No changes to production CLI."""
import json
import subprocess
import sys
from pathlib import Path

proof = Path('proof').resolve()
dest = Path(sys.argv[1]).resolve()
dest.mkdir(parents=True, exist_ok=True)

def change(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'unexpected upstream source: {old}')
    return src.replace(old,new)

def patch(name, pairs):
    src = (proof/name).read_text()
    for old,new in pairs:
        src = change(src,old,new)
    target = dest/Path(name).name
    target.write_text(src)
    return {str(proof/name):str(target)}

common = patch('activation.go',[
 ('len(b.Candidate.A) != outputWidth*rank','len(b.Candidate.A)%outputWidth != 0 || len(b.Candidate.A)/outputWidth < 8 || len(b.Candidate.A)/outputWidth > 10'),
 ('aggregationErrorNormBits(n, rank)','aggregationErrorNormBits(n, len(c.Base.Candidate.A)/outputWidth)'),
 ('n == 4 && rank <= 8','n == 4 && rank <= 8 && len(c.Base.Candidate.A) <= 8*outputWidth')])
common.update(patch('aggregation_error.go',[
 ('return k == rank ||','return (k >= 8 && k <= 10 && rank >= 8 && rank <= 10) || k == rank ||')]))
common.update(patch('activation_online_test.go',[
 ('zkfed_rank5 || zkfed_rank6 || zkfed_rank8','zkfed_rank8 || zkfed_rank9'),
 ('modes = []string{"dense", "shared"}','modes = []string{os.Getenv("VARIABLE_MODE")}'),
 ('pins := map', '''out, err := strconv.Atoi(os.Getenv("VARIABLE_OUTPUT"))
    scaleMust(t, err)
    if !live || (n != 4 && n != 11) || out<8 || out>10 || (n==4 && modes[0]!="shared") || (n==11 && modes[0]!="dense") { t.Fatal("shape") }
    pins := map'''),
 ('newAggregationErrorCircuit(n, rank)','newAggregationErrorCircuit(n, out)'),
 ('a.cs, err = frontend.Compile','begin := time.Now()\n        a.cs, err = frontend.Compile'),
 ('a.pk, a.vk, err = groth16.Setup','compiled := time.Since(begin).Seconds()\n        begin = time.Now()\n        a.pk, a.vk, err = groth16.Setup'),
 ('var buf bytes.Buffer\n\t\t_, e := a.vk','setup := time.Since(begin).Seconds()\n        var buf bytes.Buffer\n\t\t_, e := a.vk'),
 ('"mode": name, "rank": rank','"compile":compiled,"setup":setup,"out":out,"mode": name, "rank": rank'),
 ('w.Candidate.validAtRank(rank)','w.Candidate.validAtRank(out)'),
 ('w.Candidate.digest()','w.Candidate.digestAtRank(out)'),
 ('for i, x := range w.Clients {\n\t\t\tif !x.validAtRank', 'if out != rank {plan.Version=aggregationMixedRankVersion;plan.OutputRank=out}\n        for i, x := range w.Clients {\n\t\t\tif !x.validAtRank'),
 ('w.Candidate, rank)','w.Candidate, out)')]))
worker = dest/'activation_online_test.go'
worker.write_text(change(worker.read_text(), 'a.pk, a.vk, err = groth16.Setup(a.cs)', """
        path := os.Getenv("VARIABLE_CACHE")
        if path=="" { t.Fatal("no private run directory") }
        if os.Getenv("VARIABLE_RELOAD") == "1" {
            a.pk, a.vk = groth16.NewProvingKey(curve), groth16.NewVerifyingKey(curve)
            f,e := os.Open(path)
            scaleMust(t,e)
            _,e = a.pk.ReadFrom(f)
            scaleMust(t,e)
            _,e = a.vk.ReadFrom(f)
            scaleMust(t,e)
            scaleMust(t,f.Close())
        } else {
            a.pk, a.vk, err = groth16.Setup(a.cs)
            scaleMust(t,err)
        }
"""))
worker.write_text(change(worker.read_text(), 'var buf bytes.Buffer\n\t\t_, e := a.vk', """
        if os.Getenv("VARIABLE_RELOAD")!="1" {
            f,e := os.OpenFile(path,os.O_CREATE|os.O_EXCL|os.O_WRONLY,0600)
            scaleMust(t,e)
            _,e=a.pk.WriteRawTo(f)
            scaleMust(t,e)
            _,e=a.vk.WriteTo(f)
            scaleMust(t,e)
            scaleMust(t,f.Close())
        }
        var buf bytes.Buffer
        _, e := a.vk"""))
for rank in [8,9,10]:
    files = common.copy()
    if rank==10:
        name = 'internal/layout/rank_nine.go'
        if not (proof/name).exists():
            name='rank_nine.go'
        files.update(patch(name,[(' = 9\n',' = 10\n')]))
    overlay=dest/f'{rank}.json'
    overlay.write_text(json.dumps({'Replace':files}))
    subprocess.run(['go','test','-vet=off','-overlay',str(overlay),'-c','-tags',
        f'zkfed_width64 zkfed_packed_statement zkfed_rank{min(rank,9)}','-o',str(dest/f'r{rank}')],cwd=proof,check=True)
