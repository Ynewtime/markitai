//go:build windows

package main

import (
	"os"
	"os/exec"
)

// attachReadyPipe is a no-op on Windows, where os/exec does not inherit
// ExtraFiles; awaitReady falls back to its fast exponential backoff probe.
func attachReadyPipe(*exec.Cmd) (*os.File, *os.File) { return nil, nil }
