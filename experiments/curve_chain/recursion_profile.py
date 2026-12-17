"""Compile-only gnark instrumentation. Never modify the module cache or use the probes to prove."""
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile


def once(text, needle, replacement):
    if text.count(needle)!=1:
        raise ValueError(needle)
    return text.replace(needle,replacement)


def instrument(g):
    builder=g/'frontend/cs/r1cs/builder.go'
    src=once(builder.read_text(),'import (','import (\n"fmt"')
    src+='''
func (b *builder[E]) Trace21016(stage string) {
    fmt.Println("trace",stage,b.cs.GetNbConstraints())
}
'''
    files={builder:src}
    def mark(path,api,entries):
        src=path.read_text()
        for needle,label in entries:
            hook=f'{api}.Compiler().(interface{{ Trace21016(string) }}).Trace21016("{label}")'
            src=once(src,needle,hook+'\n'+needle)
        files[path]=src

    mark(g/'std/recursion/groth16/verifier.go','v.api',[
        ('isValid, err := v.IsValidProof(vk, proof, witness, opts...)','start'),
        ('hashToField.Write(v.curve.MarshalG1(proof.Commitments[i].G1El)...)','hash_start'),
        ('res := v.scalarApi.FromBits(v.api.ToBinary(h)...)','hash_end'),
        ('switch len(vk.CommitmentKeys) {','scalar_end'),
        ('kSum, err := v.curve.MultiScalarMul(inP, inS,','msm_start'),
        ('kSum = v.curve.AddUnified(kSum, &vk.G1.K[0])','msm_end'),
        ('for i := range proof.Commitments {','base_end'),
        ('if opt.forceSubgroupCheck {','add_end'),
        ('pairing, err := v.pairing.Pair([]*G1El{kSum,','main_pair_start'),
        ('return v.pairing.IsEqual(pairing, &vk.E), nil','main_pair_end')])
    sw=g/'std/algebra/native/sw_bls12377'
    p=sw/'pairing2.go'
    last='res[1] = c.api.Mul(xZ, yZ)'
    files[p]=once(p.read_text(),last,last+'\nc.api.Compiler().(interface{ Trace21016(string) }).Trace21016("marshal_end")')
    mark(sw/'pairing.go','api',[
        ('// hint the non-residue witness','pedersen_start'),
        ('residueWitnessInv.Inverse(api, residueWitness)','inverse_start'),
        ('// init Miller loop accumulator to residueWitness','loop_start'),
        ('// Check that  res * scalingFactor','loop_end')])
    return files


def reuse(g,w,source,overlay):
    # Keep the canonical digest decomposition and hand its same low bits
    # directly to FromBits. Leave the commitment and subgroup checks intact.
    h=g/'std/recursion/wrapped_hash.go'
    v=g/'std/recursion/groth16/verifier.go'
    s=once(h.read_text(),'func (h *shortCircuitHash) Sum() frontend.Variable {',
           '''func (h *shortCircuitHash) Sum() frontend.Variable {
    return bits.FromBinary(h.api,h.SumBits21016())
}
func (h *shortCircuitHash) SumBits21016() []frontend.Variable {''')
    s=once(s,'''res = bits.FromBinary(h.api, resBts[:((h.outSize+7)/8-1)*8])
	return res''','''return resBts[:((h.outSize+7)/8-1)*8]''')
    t=once(overlay.get(v) or v.read_text(),'h := hashToField.Sum()',
           '''digestBits := hashToField.(interface{SumBits21016() []frontend.Variable}).SumBits21016()
        if len(digestBits)!=248 { panic("expected BLS12-377 short digest") }''')
    t=once(t,'v.scalarApi.FromBits(v.api.ToBinary(h)...)','v.scalarApi.FromBits(digestBits...)')
    # This probe stops after solver controls, before any outer setup.
    source=once(source,'pk, vk, e := groth16.Setup(cs)',
                'if hetero { return }; pk, vk, e := groth16.Setup(cs)')
    return {h:s,v:t,w:source}


def build(dest):
    repo=Path(__file__).resolve().parents[2]
    proof=repo/'proof'
    def go(*args):
        return subprocess.check_output(['go',*args],cwd=proof,text=True).strip()
    module=go('list','-m','-f','{{.Version}} {{.Dir}}','github.com/consensys/gnark')
    version,path=module.split(' ',1)
    if version!='v0.16.5':
        raise ValueError(version)
    common={p:p.read_text().replace('zkfed_rank5','zkfed_rank8',1)
            for p in proof.glob('curve_*test.go')}
    w=proof/'curve_window_test.go'
    src=once(common[w],'import (','import (\n"crypto/sha256"')
    common[w]=once(src,'if sweepMask {\n\t\treturn','''if sweepMask {
        h:=sha256.New()
        _,err:=cs.WriteTo(h)
        must295(t,err)
        fmt.Printf("digest %x\\n",h.Sum(nil))
        return''')
    with tempfile.TemporaryDirectory() as tmp:
        local=Path(tmp)/"gnark"
        shutil.copytree(path,local)
        mod=Path(tmp)/"local.mod"
        mod.write_text((proof/"go.mod").read_text()+f"\nreplace github.com/consensys/gnark => {local}\n")
        shutil.copyfile(proof/"go.sum",mod.with_suffix(".sum"))
        traced=instrument(local)
        traced[w]=once(common[w],'return err\n\t\t\t}\n\t\t}\n\t\tapi.ToBinary(api.Sub(radius295, sum)', '''return err
            }
            api.Compiler().(interface{Trace21016(string)}).Trace21016("end")
        }
        api.ToBinary(api.Sub(radius295, sum)''')
        for mode,files in [('clean',common),('profile',common|traced),
                           ('reuse',common|reuse(local,w,common[w],{})),
                           ('detail',common|traced|reuse(local,w,traced[w],traced))]:
            if len(sys.argv)>2 and mode!=sys.argv[2]:
                continue
            overlay={}
            for i,(p,src) in enumerate(files.items()):
                target=Path(tmp)/f'{mode}{i}.go'
                target.write_text(src)
                overlay[str(p)]=str(target)
            config=Path(tmp)/f'{mode}.json'
            config.write_text(json.dumps({'Replace':overlay}))
            go('test','-c','-modfile',str(mod),'-overlay',str(config),'-tags',
               'zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank8','-o',str(dest/mode),'.')


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
