package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/consensys/gnark/backend/groth16"
)

const (
	decoderStoreVersion = "zkfedlora/decoder-store/" + statementVersion
	maxStoreSnapshots   = 1024
	maxStoreManifest    = 1 << 20
	maxStoreVK          = 64 * 1024
	storeManifest       = "state.json"
	storeKey            = "vk.bin"
	storeSnapshots      = "snapshots"
)

type decoderStoreState struct {
	Version   string            `json:"version"`
	Revision  uint64            `json:"revision"`
	KeyDigest string            `json:"key_digest"`
	Genesis   roundPlan         `json:"genesis"`
	Active    *roundPlan        `json:"active"`
	History   []decoderSnapshot `json:"history"`
}

type decoderSnapshot struct {
	Round         uint64 `json:"round"`
	Directory     string `json:"directory"`
	PlanDigest    string `json:"plan_digest"`
	StateDigest   string `json:"state_digest"`
	AdapterDigest string `json:"adapter_digest"`
	ResultDigest  string `json:"result_digest"`
}

func lockStore(root string, operation func() error) error {
	file, err := os.OpenFile(filepath.Join(root, ".lock"), os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	defer file.Close()
	for {
		err = syscall.Flock(int(file.Fd()), syscall.LOCK_EX)
		if !errors.Is(err, syscall.EINTR) {
			break
		}
	}
	if err != nil {
		return err
	}
	return operation()
}

func syncDirectory(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	return errors.Join(file.Sync(), file.Close())
}

func writeSynced(file *os.File, data []byte) error {
	if _, err := file.Write(data); err != nil {
		return errors.Join(err, file.Close())
	}
	return errors.Join(file.Sync(), file.Close())
}

func writeNewSynced(path string, data []byte) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	return writeSynced(file, data)
}

func marshalStoreJSON(value any) ([]byte, error) {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// installed reports whether rename already made the new state visible. A later
// fsync error must never trigger deletion of a referenced proof snapshot.
func replaceStoreState(root string, state decoderStoreState) (installed bool, err error) {
	data, err := marshalStoreJSON(state)
	if err != nil {
		return false, err
	}
	if len(data) > maxStoreManifest {
		return false, fmt.Errorf("decoder store manifest is too large")
	}
	return replaceSynced(root, storeManifest, data)
}

func replaceSynced(root, name string, data []byte) (bool, error) {
	file, err := os.CreateTemp(root, ".write-")
	if err != nil {
		return false, err
	}
	temp := file.Name()
	defer os.Remove(temp)
	if err := writeSynced(file, data); err != nil {
		return false, err
	}
	if err := os.Rename(temp, filepath.Join(root, name)); err != nil {
		return false, err
	}
	return true, syncDirectory(root)
}

func readStoreState(root string) (decoderStoreState, error) {
	var state decoderStoreState
	if err := readRoundJSON(filepath.Join(root, storeManifest), maxStoreManifest, &state); err != nil {
		return state, err
	}
	if err := state.validate(); err != nil {
		return state, err
	}
	return state, nil
}

func (s decoderStoreState) validate() error {
	if s.Version != decoderStoreVersion || len(s.History) > maxStoreSnapshots {
		return fmt.Errorf("invalid decoder store version or history length")
	}
	if _, err := canonicalDigest(s.KeyDigest); err != nil {
		return fmt.Errorf("invalid decoder store key digest")
	}
	genesis, err := authorizeRound(s.Genesis)
	if err != nil {
		return fmt.Errorf("invalid store genesis: %w", err)
	}
	expectedRound := genesis.plan.Round
	revision := 2 * uint64(len(s.History))
	seen := make(map[string]bool)
	for i, ref := range s.History {
		suffix := strings.TrimPrefix(ref.Directory, "snapshot-")
		if ref.Round != expectedRound || suffix == "" || suffix == ref.Directory ||
			strings.Trim(suffix, "0123456789") != "" || seen[ref.Directory] {
			return fmt.Errorf("invalid snapshot reference")
		}
		seen[ref.Directory] = true
		for _, digest := range []string{ref.PlanDigest, ref.StateDigest, ref.AdapterDigest, ref.ResultDigest} {
			if _, err := canonicalDigest(digest); err != nil {
				return fmt.Errorf("invalid snapshot digest")
			}
		}
		if i == 0 && ref.PlanDigest != hexDigest(genesis.digest) {
			return fmt.Errorf("snapshot does not match store genesis")
		}
		if expectedRound == math.MaxUint64 && (i+1 < len(s.History) || s.Active != nil) {
			return fmt.Errorf("decoder round counter overflow")
		}
		expectedRound++
	}
	if s.Active != nil {
		revision++
		active, err := authorizeRound(*s.Active)
		if err != nil {
			return fmt.Errorf("invalid active round: %w", err)
		}
		if len(s.History) == 0 {
			if active.digest != genesis.digest {
				return fmt.Errorf("active round does not match store genesis")
			}
		} else {
			head := s.History[len(s.History)-1]
			if active.plan.Round != expectedRound || active.plan.RunID != genesis.plan.RunID ||
				active.plan.ParentState != head.StateDigest || active.plan.InitialAdapter != head.AdapterDigest ||
				active.plan.FrozenBase != genesis.plan.FrozenBase {
				return fmt.Errorf("active round does not match store head")
			}
		}
	}
	if revision == 0 || s.Revision != revision {
		return fmt.Errorf("invalid decoder store revision")
	}
	return nil
}

func storeKeyBytes(path string) ([]byte, groth16.VerifyingKey, error) {
	raw, err := readLimited(path, maxStoreVK)
	if err != nil {
		return nil, nil, err
	}
	key := groth16.NewVerifyingKey(curve)
	reader := bytes.NewReader(raw)
	if _, err := key.ReadFrom(reader); err != nil {
		return nil, nil, err
	}
	if reader.Len() != 0 {
		return nil, nil, fmt.Errorf("trailing verifier key bytes")
	}
	return raw, key, nil
}

func storeKeyDigest(raw []byte) string {
	return hexDigest(hashNative("decoder-store-verifier-key", raw))
}

func loadStoreVK(root string, state decoderStoreState) (groth16.VerifyingKey, error) {
	raw, key, err := storeKeyBytes(filepath.Join(root, storeKey))
	if err != nil {
		return nil, err
	}
	if storeKeyDigest(raw) != state.KeyDigest {
		return nil, fmt.Errorf("store verifier key differs from pinned digest")
	}
	return key, nil
}

func initDecoderStore(keyPath, genesisPath, root string) error {
	genesis, err := readRoundAuthorization(genesisPath)
	if err != nil {
		return err
	}
	raw, _, err := storeKeyBytes(keyPath)
	if err != nil {
		return err
	}
	if err := os.Mkdir(root, 0700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	return lockStore(root, func() error {
		if _, err := os.Stat(filepath.Join(root, storeManifest)); err == nil {
			return fmt.Errorf("decoder store is already initialized")
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		folder := filepath.Join(root, storeSnapshots)
		if err := os.Mkdir(folder, 0700); err != nil && !errors.Is(err, os.ErrExist) {
			return err
		}
		info, err := os.Stat(folder)
		if err != nil {
			return err
		}
		if !info.IsDir() {
			return fmt.Errorf("snapshot path is not a directory")
		}
		keyFile := filepath.Join(root, storeKey)
		if prior, err := readLimited(keyFile, maxStoreVK); err == nil {
			if !bytes.Equal(prior, raw) {
				return fmt.Errorf("existing decoder store key does not match")
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		} else if _, err := replaceSynced(root, storeKey, raw); err != nil {
			return err
		}
		state := decoderStoreState{
			Version: decoderStoreVersion, Revision: 1, KeyDigest: storeKeyDigest(raw),
			Genesis: genesis.plan, Active: &genesis.plan, History: []decoderSnapshot{},
		}
		if _, err := replaceStoreState(root, state); err != nil {
			return err
		}
		if err := syncDirectory(filepath.Dir(filepath.Clean(root))); err != nil {
			return err
		}
		fmt.Printf("INITIALIZED DECODER STORE round=%d\n", state.Active.Round)
		return nil
	})
}

func printDecoderStore(root string, planOnly bool) error {
	state, err := readStoreState(root)
	if err != nil {
		return err
	}
	var value any = state
	if planOnly {
		if state.Active == nil {
			return fmt.Errorf("decoder store has no active round")
		}
		value = *state.Active
	}
	data, err := marshalStoreJSON(value)
	if err != nil {
		return err
	}
	_, err = os.Stdout.Write(data)
	return err
}
