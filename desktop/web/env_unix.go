//go:build unix

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// loginTimeout bounds the shell: a startup file that waits for input or the
// network must not hold the window on Starting. VS Code waits as long for
// the same environment (application.shellEnvironmentResolutionTimeout).
const loginTimeout = 10 * time.Second

// loginEnv is the environment of the user's login shell. Finder and desktop
// launchers start apps with PATH=/usr/bin:/bin:/usr/sbin:/sbin and none of
// the user's startup files, which would leave serve without Homebrew,
// ~/.local/bin, the subscription CLIs, exported keys and MARKITAI_HOME. An
// app started from a terminal, which is its controlling terminal, already
// has that environment. TERM does not tell: a desktop started from a
// console by exec (Hyprland, sway) hands TERM=linux to the apps it starts,
// in sessions of their own, which have no terminal. On failure it returns
// fallbackEnv and why, naming the shell.
// envCacheEntry is the stat-fingerprinted login environment kept in
// PathUserData/env-cache.json so warm GUI launches skip spawning an
// interactive login shell when none of the user's shell startup files changed.
type envCacheEntry struct {
	Version int      `json:"version"`
	Shell   string   `json:"shell"`
	Home    string   `json:"home"`
	Key     string   `json:"key"`
	Env     []string `json:"env"`
}

// cachedLoginEnv returns an Env resolver that caches the resolved login shell
// environment at cachePath keyed by the (mtime, size) of shell startup files.
// On a warm hit it returns in <0.5 ms with zero shell spawn; on a miss or
// after any rc/profile edit it resolves via loginEnv and updates the cache.
func cachedLoginEnv(cachePath string) func(context.Context) ([]string, error) {
	return func(ctx context.Context) ([]string, error) {
		if hasTerminal() {
			return userEnv(os.Environ()), nil
		}
		shell := loginShell()
		home := os.Getenv("HOME")
		key := shellFingerprint(home)
		if cachePath != "" && home != "" {
			if env, ok := readEnvCache(cachePath, shell, home, key); ok {
				return env, nil
			}
		}
		env, err := shellEnv(ctx, shell)
		if err != nil {
			return fallbackEnv(), fmt.Errorf("%s: %w", shell, err)
		}
		if cachePath != "" && home != "" {
			writeEnvCache(cachePath, envCacheEntry{
				Version: 1,
				Shell:   shell,
				Home:    home,
				Key:     key,
				Env:     env,
			})
		}
		return env, nil
	}
}

func loginShell() string {
	shell := os.Getenv("SHELL")
	if shell == "" {
		shell = "/bin/sh"
		if runtime.GOOS == "darwin" {
			shell = "/bin/zsh"
		}
	}
	return shell
}

// shellFingerprint stats the standard system and user shell startup files so
// any edit, creation or deletion invalidates the cached login environment.
func shellFingerprint(home string) string {
	zdot := os.Getenv("ZDOTDIR")
	if zdot == "" {
		zdot = home
	}
	paths := []string{
		"/etc/paths",
		"/etc/zshenv",
		"/etc/zprofile",
		"/etc/zshrc",
		"/etc/profile",
	}
	if home != "" {
		paths = append(paths,
			filepath.Join(zdot, ".zshenv"),
			filepath.Join(zdot, ".zprofile"),
			filepath.Join(zdot, ".zshrc"),
			filepath.Join(zdot, ".zlogin"),
			filepath.Join(home, ".profile"),
			filepath.Join(home, ".bash_profile"),
			filepath.Join(home, ".bash_login"),
			filepath.Join(home, ".bashrc"),
			filepath.Join(home, ".cshrc"),
			filepath.Join(home, ".login"),
			filepath.Join(home, ".config", "fish", "config.fish"),
		)
	}
	var b strings.Builder
	b.WriteString(os.Getenv("MARKITAI_HOME"))
	b.WriteByte(0)
	b.WriteString(zdot)
	for _, p := range paths {
		b.WriteByte('|')
		if info, err := os.Stat(p); err == nil {
			b.WriteString(strconv.FormatInt(info.Size(), 16))
			b.WriteByte(':')
			b.WriteString(strconv.FormatInt(info.ModTime().UnixNano(), 16))
		}
	}
	return b.String()
}

func readEnvCache(path, shell, home, key string) ([]string, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, false
	}
	var entry envCacheEntry
	if json.Unmarshal(b, &entry) != nil {
		return nil, false
	}
	if entry.Version != 1 || entry.Shell != shell || entry.Home != home || entry.Key != key {
		return nil, false
	}
	if value(entry.Env, "PATH") == "" {
		return nil, false
	}
	return entry.Env, true
}

func writeEnvCache(path string, entry envCacheEntry) {
	b, err := json.Marshal(entry)
	if err != nil {
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		_ = os.Remove(tmp)
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
	}
}

func loginEnv(ctx context.Context) ([]string, error) {
	if hasTerminal() {
		return userEnv(os.Environ()), nil
	}
	shell := loginShell()
	env, err := shellEnv(ctx, shell)
	if err != nil {
		return fallbackEnv(), fmt.Errorf("%s: %w", shell, err)
	}
	return env, nil
}

// shellEnv runs shell as an interactive login shell, so that it reads the
// startup files a terminal's does, and has it print its environment. A job a
// startup file leaves running (`sleep 3 &!`, a daemon) may hold the output
// open after the shell exits: once the shell has exited the job goes with its
// process group, and one in a session of its own is given a second more. What
// the shell printed between the markers by then is its environment.
func shellEnv(ctx context.Context, shell string) ([]string, error) {
	marker := "markitai-env-" + string(newToken())[:16]
	script := "printf %s " + marker + "; env -0; printf %s " + marker
	ctx, cancel := context.WithTimeout(ctx, loginTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, shell, "-l", "-i", "-c", script)
	if name := filepath.Base(shell); name == "csh" || name == "tcsh" {
		// They take -l only as their one flag, read .cshrc in every shell,
		// and the script from stdin.
		cmd = exec.CommandContext(ctx, shell, "-l")
		cmd.Stdin = strings.NewReader(script + "\n")
	}
	cmd.Env = userEnv(os.Environ())
	// Setsid starts the shell in a new session (and process group with pgid == pid)
	// with no controlling terminal so interactive shells never block on SIGTTIN/SIGTTOU
	// when launched from a process that inherited a PTY.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	stdout, err := newOutput()
	if err != nil {
		return nil, err
	}
	defer stdout.r.Close()
	stderr, err := newOutput()
	if err != nil {
		stdout.w.Close()
		return nil, err
	}
	defer stderr.r.Close()
	cmd.Stdout, cmd.Stderr = stdout.w, stderr.w
	err = cmd.Start()
	stdout.w.Close()
	stderr.w.Close()
	if err != nil {
		return nil, err
	}
	err = cmd.Wait()
	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return nil, fmt.Errorf("its startup files did not finish within %v", loginTimeout)
	}
	end := time.Now().Add(time.Second)
	out, errOut := stdout.until(end), stderr.until(end)
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			if lines := strings.Split(strings.TrimSpace(string(errOut)), "\n"); lines[len(lines)-1] != "" {
				return nil, fmt.Errorf("%w: %s", err, lines[len(lines)-1])
			}
		}
		return nil, err
	}
	return parseLoginEnv(out, marker)
}

// output is a pipe for a child's output, read to its end on a goroutine of
// its own, so that a holder that keeps it open holds nobody.
type output struct {
	r, w *os.File
	buf  bytes.Buffer
	done chan struct{}
}

func newOutput() (*output, error) {
	r, w, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	o := &output{r: r, w: w, done: make(chan struct{})}
	go func() {
		_, _ = o.buf.ReadFrom(r)
		close(o.done)
	}()
	return o, nil
}

// until is what was read once the pipe ended, or at end if it had not.
func (o *output) until(end time.Time) []byte {
	_ = o.r.SetReadDeadline(end)
	<-o.done
	return o.buf.Bytes()
}

// fallbackEnv is the app's own environment with the usual tool directories
// added to PATH.
func fallbackEnv() []string {
	env := userEnv(os.Environ())
	path := filepath.SplitList(value(env, "PATH"))
	for _, dir := range []string{"/opt/homebrew/bin", "/usr/local/bin", filepath.Join(os.Getenv("HOME"), ".local", "bin")} {
		if !slices.Contains(path, dir) {
			path = append(path, dir)
		}
	}
	return append(env, "PATH="+strings.Join(path, string(filepath.ListSeparator)))
}

// hasTerminal reports whether the app has a controlling terminal: it was
// started from one, in its session. A variable for the tests, which run
// from a terminal or not.
var hasTerminal = func() bool {
	fd, err := syscall.Open("/dev/tty", syscall.O_RDWR|syscall.O_CLOEXEC, 0)
	if err != nil {
		return false
	}
	syscall.Close(fd)
	return true
}
