"""Compile a single 2048 x 2048, two-client, rank-two pilot via an isolated overlay.

The production build files and the supported production shapes are unchanged.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PROOF = HERE.parents[2]/"proof"


def build(exe):
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        replacements = {}
        def patch(rel, edits, original=None):
            path = PROOF/rel
            source = (original or path).read_text()
            for before,after in edits:
                if source.count(before)!=1:
                    raise ValueError(f"unexpected {rel} source")
                source = source.replace(before,after)
            output = td/path.name
            output.write_text(source)
            replacements[str(path)] = str(output)
        patch("internal/layout/width_512.go",[("InputWidth  = 512","InputWidth  = 2048"),
                                              ("OutputWidth = 512","OutputWidth = 2048")])
        patch("activation.go", [("inputWidth > 512", "inputWidth != 2048"),
                         ("rank > 16 || len(b.Clients) < 2 || len(b.Clients) > 16",
                          "rank != 2 || len(b.Clients) != 2 || !b.LowRank || c.SeparateGram")])
        patch("aggregation_error.go",[("inputWidth > 512 || outputWidth > 512 || rank > 16",
               "inputWidth != 2048 || outputWidth != 2048 || rank != 2 || len(c.Clients) != 2 || metric == nil || !c.LowRank"),
             ("aggregation errors require packed statements, widths at most 512 and rank at most 16",
              "pilot restricted to the two-client shared activation relation at width 2048 and rank 2")])
        patch("pilot_test.go",[("(zkfed_width64 || zkfed_width128 || zkfed_width256)",
                                "zkfed_width512")],HERE.parent/"verified/worker_test.go")
        overlay = td/"build.json"
        overlay.write_text(json.dumps({"Replace":replacements}))
        subprocess.run(["go","test","-buildvcs=false","-vet=off","-overlay",overlay,
                        "-tags","zkfed_width512 zkfed_rank2 zkfed_packed_statement",
                        "-c","-o",Path(exe).resolve()],cwd=PROOF,check=True)


if __name__=="__main__":
    build(sys.argv[1])
