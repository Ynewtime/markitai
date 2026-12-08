//go:build unix

package main

import (
	"os"
	"os/exec"
)

// attachReadyPipe gives the supervised child an inherited write pipe at fd 3
// (MARKITAI_READY_FD=3) so it can signal readiness immediately before serving
// HTTP, avoiding polling latency. The caller closes w after cmd.Start and
// passes r to awaitReady.
func attachReadyPipe(cmd *exec.Cmd) (r, w *os.File) {
	r, w, err := os.Pipe()
	if err != nil {
		return nil, nil
	}
	cmd.ExtraFiles = append(cmd.ExtraFiles, w)
	fd := 3 + len(cmd.ExtraFiles) - 1
	cmd.Env = append(cmd.Env, "MARKITAI_READY_FD="+itoa(fd))
	return r, w
}

func itoa(n int) string {
	if n == 3 {
		return "3"
	}
	var buf [12]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
