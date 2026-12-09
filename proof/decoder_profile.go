package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

type decoderProfile struct {
	start time.Time
	ms    map[string]float64
}

func startDecoderProfile() *decoderProfile {
	if os.Getenv("ZKFED_PROFILE_DECODER") != "1" {
		return nil
	}
	return &decoderProfile{start: time.Now(), ms: make(map[string]float64)}
}

func (p *decoderProfile) lap(stage string) {
	if p != nil {
		now := time.Now()
		p.ms[stage] = float64(now.Sub(p.start)) / float64(time.Millisecond)
		p.start = now
	}
}

func (p *decoderProfile) report() error {
	if p == nil {
		return nil
	}
	encoded, err := json.Marshal(p.ms)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(os.Stderr, "ZKFED_DECODER_STAGES_MS=%s\n", encoded)
	return err
}
