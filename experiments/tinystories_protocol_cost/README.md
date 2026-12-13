# TinyStories protocol cost replay

Run `python experiments/tinystories_protocol_cost/test_collect.py` to check the published records. Run `python experiments/tinystories_protocol_cost/collect.py experiments/tinystories_protocol_cost` to regenerate the two summary tables.

Full cryptographic replay requires the local model, validation data, archived client proofs, private inputs and setup keys used by the earlier dynamic loop. From the repository root, run `bash experiments/tinystories_protocol_cost/replay.sh TOOLCHAIN DYNAMIC_LOOP NEW_DIRECTORY`. Setup is randomized. Keep the generated files private.

## Matched aggregation measurements

Each round of the dynamic value projection supplies one Q16 client set, one output and one budget. The dense and Gram circuits prove the upper bound. The two minimum-rank configurations also prove that rank four misses the budget. The three-term circuit is the archived profile. The shorter profiles use the first sufficient prefix from the archived witness, two terms in round one and one term in each later round. They require separate keys. This is a retrospective comparison.

The eight rounds use cyclic orders followed by reversed cyclic orders, placing each configuration in each position twice. Each proof command runs in a separate process with GOMAXPROCS=8. CLI wall time includes process startup and loading the proving key. The gnark solver and prover timers are embedded measurements, not additional time to add to CLI latency. Key generation and preparation of input files are outside the timer. All values describe this host and one eight-round trajectory. Dense and Gram proofs are also checked against the three-term minimum verification key and must fail.

## Communication accounting

Both runs use seed 20261214, four clients, two local steps, eight rounds, two final-block projections, balanced SVD and a Frobenius budget of 0.002. The output projection stays at rank four. The fixed value projection uses rank eight with Gram proofs. The dynamic value projection moves from four to five with minimum-rank proofs. Differences cover both rank choice and the resulting training trajectories.

Each client uploads the serialized bundle, statement and JSON adapter for both steps. A publication consists of the round plan, receipt, aggregation plan, proof and candidate. The transcript counts each upload and publication once. The unicast scenario counts each upload once and each publication four times. These are serialized application payloads. They exclude private witnesses, local setup, key distribution, the initial model, local schedule files, transport headers, compression and retries. No network traffic was captured. Only the byte comparison uses the fixed chain. Use the isolated paired run for timing comparisons, since setup and other work can overlap the fixed-chain run.
