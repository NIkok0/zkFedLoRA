package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
)

func storeSnapshotFile(root *os.Root, source, destination string, limit int64) error {
	in, err := root.OpenFile(source, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil
	} // Failed reads are invalid submissions in the frozen view.
	defer in.Close()
	info, err := in.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > limit {
		return nil
	}
	data, err := io.ReadAll(io.LimitReader(in, limit+1))
	if err != nil || int64(len(data)) > limit {
		return nil
	}
	return writeNewSynced(destination, data)
}

func freezeStoreSubmissions(directory string, plan roundPlan, incoming string) error {
	root, err := os.OpenRoot(incoming)
	if err != nil {
		return err
	}
	defer root.Close()
	if err := os.Mkdir(directory, 0700); err != nil {
		return err
	}
	files := []struct {
		name  string
		limit int64
	}{
		{"statement.bin", int64(decoderStatementSize)}, {"adapter.json", maxRoundAdapterJSON}, {"decoder.bin", int64(maxLinkedBytes)},
	}
	for _, client := range plan.Clients {
		dest := clientDir(directory, client.ID)
		if err := os.Mkdir(dest, 0700); err != nil {
			return err
		}
		for step := range max(1, plan.LocalSteps) {
			target := localStepDir(dest, step, plan.LocalSteps)
			if plan.LocalSteps > 1 {
				if err := os.Mkdir(target, 0700); err != nil {
					return err
				}
			}
			for _, file := range files {
				rel := filepath.Join(localStepDir(filepath.Base(dest), step, plan.LocalSteps), file.name)
				if err := storeSnapshotFile(root, rel, filepath.Join(target, file.name), file.limit); err != nil {
					return err
				}
			}
			if plan.LocalSteps > 1 {
				if err := syncDirectory(target); err != nil {
					return err
				}
			}
		}
		if err := syncDirectory(dest); err != nil {
			return err
		}
	}
	return syncDirectory(directory)
}

func openDecoderStoreRound(root, schedulePath string) error {
	var schedule nextDecoderSchedule
	if err := readRoundJSON(schedulePath, maxRoundJSON, &schedule); err != nil {
		return err
	}
	return lockStore(root, func() error {
		state, err := readStoreState(root)
		if err != nil {
			return err
		}
		if state.Active != nil {
			return fmt.Errorf("round %d is already active", state.Active.Round)
		}
		if len(state.History) >= maxStoreSnapshots {
			return fmt.Errorf("decoder store snapshot capacity reached")
		}

		head := state.History[len(state.History)-1]
		directory := filepath.Join(root, storeSnapshots, head.Directory)
		previous, err := readRoundAuthorization(filepath.Join(directory, "plan.json"))
		if err != nil {
			return err
		}
		if hexDigest(previous.digest) != head.PlanDigest {
			return fmt.Errorf("stored head plan digest mismatch")
		}
		raw, err := readLimited(filepath.Join(directory, "result.json"), maxRoundJSON)
		if err != nil {
			return err
		}
		if hexDigest(hashNative("decoder-store-result", raw)) != head.ResultDigest {
			return fmt.Errorf("stored head result digest mismatch")
		}
		var result roundResult
		if err := decodeRoundJSON(raw, &result); err != nil {
			return err
		}
		if result.StateDigest != head.StateDigest || result.AdapterDigest != head.AdapterDigest {
			return fmt.Errorf("stored head does not match its result")
		}
		next, err := deriveNextDecoderPlan(previous, result, schedule)
		if err != nil {
			return err
		}
		state.Active = &next.plan
		state.Revision++
		if _, err := replaceStoreState(root, state); err != nil {
			return err
		}
		fmt.Printf("OPENED ROUND %d from state %s\n", state.Active.Round, head.StateDigest)
		return nil
	})
}

func finalizeDecoderStoreRound(root string, requested uint64, incoming string) error {
	// Reading a renamed manifest yields a complete immutable revision.
	before, err := readStoreState(root)
	if err != nil {
		return err
	}
	if before.Active == nil || before.Active.Round != requested {
		return fmt.Errorf("round %d is not active; refresh decoder store status", requested)
	}
	if len(before.History) >= maxStoreSnapshots {
		return fmt.Errorf("decoder store snapshot capacity reached")
	}
	authorized, err := authorizeRound(*before.Active)
	if err != nil {
		return err
	}
	vk, err := loadStoreVK(root, before)
	if err != nil {
		return err
	}

	snapshotRoot := filepath.Join(root, storeSnapshots)
	directory, err := os.MkdirTemp(snapshotRoot, "snapshot-")
	if err != nil {
		return err
	}
	published := false
	defer func() {
		if !published {
			os.RemoveAll(directory)
		}
	}()
	planBytes, err := marshalStoreJSON(authorized.plan)
	if err != nil {
		return err
	}
	if err := writeNewSynced(filepath.Join(directory, "plan.json"), planBytes); err != nil {
		return err
	}

	submissions := filepath.Join(directory, "submissions")
	if err := freezeStoreSubmissions(submissions, authorized.plan, incoming); err != nil {
		return err
	}
	result, err := collectAuthorizedRound(vk, authorized, submissions)
	if err != nil {
		return err
	}
	resultBytes, err := marshalStoreJSON(result)
	if err != nil {
		return err
	}
	if err := writeNewSynced(filepath.Join(directory, "result.json"), resultBytes); err != nil {
		return err
	}
	if err := syncDirectory(directory); err != nil {
		return err
	}
	if err := syncDirectory(snapshotRoot); err != nil {
		return err
	}

	ref := decoderSnapshot{
		Round: requested, Directory: filepath.Base(directory), PlanDigest: result.PlanDigest,
		StateDigest: result.StateDigest, AdapterDigest: result.AdapterDigest,
		ResultDigest: hexDigest(hashNative("decoder-store-result", resultBytes)),
	}
	err = lockStore(root, func() error {
		current, err := readStoreState(root)
		if err != nil {
			return err
		}
		if current.Revision != before.Revision || current.Active == nil || current.Active.Round != requested ||
			current.KeyDigest != before.KeyDigest {
			return fmt.Errorf("active round changed during verification; round %d was not committed", requested)
		}
		active, err := authorizeRound(*current.Active)
		if err != nil {
			return err
		}
		if active.digest != authorized.digest {
			return fmt.Errorf("active round plan changed during verification")
		}
		current.History = append(current.History, ref)
		current.Active = nil
		current.Revision++
		published, err = replaceStoreState(root, current)
		return err
	})
	if err != nil {
		return err
	}
	fmt.Printf("COMMITTED ROUND %d %s (%d accepted, %d rejected)\n",
		requested, result.StateDigest, len(result.Accepted), len(result.Rejected))
	return nil
}

func auditDecoderStore(keyPath, genesisPath, schedulePath, root string) error {
	expected, err := readRoundAuthorization(genesisPath)
	if err != nil {
		return err
	}
	var schedule decoderChainSchedule
	if err := readRoundJSON(schedulePath, maxDecoderChainJSON, &schedule); err != nil {
		return err
	}
	if schedule.Version != decoderChainVersion || len(schedule.Rounds) > maxDecoderSchedules {
		return fmt.Errorf("invalid decoder chain schedule")
	}
	state, err := readStoreState(root)
	if err != nil {
		return err
	}
	if len(state.History) != len(schedule.Rounds)+1 {
		return fmt.Errorf("published snapshot count does not match the trusted schedule")
	}
	rawKey, vk, err := storeKeyBytes(keyPath)
	if err != nil {
		return err
	}
	if storeKeyDigest(rawKey) != state.KeyDigest {
		return fmt.Errorf("trusted verifier key does not match store")
	}
	if _, err := loadStoreVK(root, state); err != nil {
		return err
	}
	for i, ref := range state.History {
		directory := filepath.Join(root, storeSnapshots, ref.Directory)
		observed, err := readRoundAuthorization(filepath.Join(directory, "plan.json"))
		if err != nil {
			return fmt.Errorf("round %d snapshot plan: %w", ref.Round, err)
		}
		if ref.Round != expected.plan.Round || observed.digest != expected.digest || hexDigest(expected.digest) != ref.PlanDigest {
			return fmt.Errorf("round %d snapshot does not match the trusted chain", ref.Round)
		}
		resultPath := filepath.Join(directory, "result.json")
		raw, err := readLimited(resultPath, maxRoundJSON)
		if err != nil {
			return err
		}
		if hexDigest(hashNative("decoder-store-result", raw)) != ref.ResultDigest {
			return fmt.Errorf("round %d snapshot result digest mismatch", ref.Round)
		}
		var claimed roundResult
		if err := decodeRoundJSON(raw, &claimed); err != nil {
			return err
		}
		result, err := verifyRoundReceipt(vk, expected, filepath.Join(directory, "submissions"), claimed)
		if err != nil {
			return fmt.Errorf("round %d snapshot: %w", ref.Round, err)
		}
		if result.StateDigest != ref.StateDigest || result.AdapterDigest != ref.AdapterDigest {
			return fmt.Errorf("round %d snapshot result differs from its manifest", ref.Round)
		}
		if i == len(schedule.Rounds) {
			fmt.Printf("ACCEPT STORE %d rounds, head round %d state %s\n",
				i+1, result.Round, result.StateDigest)
			break
		}
		expected, err = deriveNextDecoderPlan(expected, result, schedule.Rounds[i])
		if err != nil {
			return fmt.Errorf("advance store after round %d: %w", ref.Round, err)
		}
	}
	return nil
}
