package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFreezeStoreSubmissionsCopiesOnlyPublicFiles(t *testing.T) {
	root := t.TempDir()
	incoming := filepath.Join(root, "incoming")
	client := clientDir(incoming, 7)
	if err := os.MkdirAll(client, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(client, "statement.bin"), []byte("public statement"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(client, "witness.json"), []byte("private data"), 0600); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(root, "outside.json")
	if err := os.WriteFile(outside, []byte("other data"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(client, "adapter.json")); err != nil {
		t.Fatal(err)
	}
	destination := filepath.Join(root, "snapshot")
	if err := freezeStoreSubmissions(destination, roundPlan{Clients: []roundClient{{ID: 7}}}, incoming); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(client, "statement.bin"), []byte("replaced statement"), 0600); err != nil {
		t.Fatal(err)
	}
	copied, err := os.ReadFile(filepath.Join(clientDir(destination, 7), "statement.bin"))
	if err != nil || string(copied) != "public statement" {
		t.Fatalf("snapshot changed: %q %v", copied, err)
	}
	for _, name := range []string{"witness.json", "adapter.json"} {
		if _, err := os.Stat(filepath.Join(clientDir(destination, 7), name)); !os.IsNotExist(err) {
			t.Fatalf("snapshot unexpectedly contains %s", name)
		}
	}
}
