"""Insert read-only R1CS counters into a disposable source copy. Never prove with this binary."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def instrument(directory):
    def mark(file,needle,stage):
        path=directory/file
        text=path.read_text()
        if text.count(needle)!=1:
            raise ValueError((file,needle))
        path.write_text(text.replace(needle,f'count21012(api,"{stage}")\n\t'+needle))
    mark('aggregation_budget.go','// Range check before expanding.', 'routing')
    mark('aggregation_budget.go','for _, values := range [][]frontend.Variable{f.A, f.B}', 'route_end')
    mark('aggregation_error.go','if !packedStatementTensors || inputWidth > 512', 'packed_range')
    mark('aggregation_error.go','hasher.Reset()\n\t\thasher.Write(statementAdapterDomain)', 'weights_meta')
    mark('aggregation_error.go','return hasher.Sum()', 'adapter_hash')
    mark('statement_poseidon.go','for _, value := range t.values {\n\t\tbiasedBits(api, value, valueBits)', 'adapter_hash')
    mark('statement_poseidon.go','return encodeCheckedTensor(api, t)', 'digit_range')
    mark('aggregation_error.go','hasher.Reset()\n\thasher.Write(fields...)','weights_meta')
    mark('aggregation_error.go','// The factors represent','authorization')
    mark('aggregation_error.go','var squared frontend.Variable','factor_scaling')
    mark('aggregation_error.go','// Both operands are below','gram')
    mark('aggregation_error.go','api.ToBinary(api.Sub(c.Threshold, squared), normBits)\n\treturn nil','gram_end')
    mark('curve_link_test.go','h, err := poseidon2.New(api)', 'threshold')
    mark('curve_state_test.go','if open {','link')
    mark('curve_state_test.go','api.AssertIsEqual(c.Core.Node.RoundState[0], c.Start)','initial_hash')
    mark('curve_state_test.go','api.AssertIsEqual(h.Sum(), c.Core.Node.RoundState[1])','state')
    path=directory/'curve_open_test.go'
    text=path.read_text().replace('cs, e := frontend.Compile(inner292.ScalarField(), r1cs.NewBuilder, c)',
        'if mode!="full11" && mode!="root11"{continue}; cs, e := frontend.Compile(inner292.ScalarField(),r1cs.NewBuilder,c,frontend.IgnoreUnconstrainedInputs())')
    path.write_text(text)
    (directory/'counter.go').write_text('''package main
import("fmt";"github.com/consensys/gnark/frontend";"github.com/consensys/gnark/constraint")
func count21012(api frontend.API,label string){
 cs,err:=api.Compiler().(frontend.Builder[constraint.U64]).Compile()
 if err!=nil{panic(err)}
 fmt.Println("counter",label,cs.GetNbConstraints())
}
''')

if __name__=='__main__':
    repo=Path(__file__).resolve().parents[3]
    out=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)/'proof'
        shutil.copytree(repo/'proof',work)
        instrument(work)
        for path in work.glob('curve_*test.go'):
            path.write_text(path.read_text().replace('zkfed_rank5','zkfed_rank8',1))
        subprocess.run(['go','test','-c','-tags','zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank8','-o',str(out),'.'],cwd=work,check=True)
