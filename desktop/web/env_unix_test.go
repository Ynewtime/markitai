//go:build unix

package main

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// launchedFromFinder runs loginEnv as a launch from Finder or a desktop
// launcher does: no terminal, no TERM, the user's SHELL, and a HOME holding
// files.
func launchedFromFinder(t *testing.T, ctx context.Context, shell string, files map[string]string) ([]string, error) {
	t.Helper()
	withTerminal(t, false)
	if _, err := os.Stat(shell); err != nil {
		t.Skipf("%s is not installed", shell)
	}
	home := t.TempDir()
	for name, body := range files {
		path := filepath.Join(home, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("HOME", home)
	t.Setenv("MARKITAI_HOME", filepath.Join(home, "markitai-home"))
	t.Setenv("SHELL", shell)
	t.Setenv("TERM", "")
	for _, name := range []string{"ENV", "ZDOTDIR", "BASH_ENV"} {
		unsetenv(t, name)
	}
	t.Setenv("MARKITAI_PROBE", "")
	return loginEnv(ctx)
}

// withTerminal has the app started from a terminal or not.
func withTerminal(t *testing.T, has bool) {
	saved := hasTerminal
	t.Cleanup(func() { hasTerminal = saved })
	hasTerminal = func() bool { return has }
}

// A desktop that a console started by exec (Hyprland, sway) hands its apps
// TERM=linux but no terminal: they get the login shell's environment, and
// an app started from a terminal keeps the terminal's.
func TestLoginEnvGoesByTheTerminalNotTERM(t *testing.T) {
	env, err := launchedFromFinder(t, context.Background(), "/bin/sh", map[string]string{".profile": "export MARKITAI_PROBE=profile\n"})
	if err != nil || value(env, "MARKITAI_PROBE") != "profile" {
		t.Fatalf("without TERM: %v, %v", err, value(env, "MARKITAI_PROBE"))
	}
	t.Setenv("TERM", "linux")
	env, err = loginEnv(context.Background())
	if err != nil || value(env, "MARKITAI_PROBE") != "profile" {
		t.Errorf("TERM=linux without a terminal skipped the login shell: %v, %q", err, value(env, "MARKITAI_PROBE"))
	}
	withTerminal(t, true)
	t.Setenv("MARKITAI_PROBE", "terminal")
	env, err = loginEnv(context.Background())
	if err != nil || value(env, "MARKITAI_PROBE") != "terminal" {
		t.Errorf("from a terminal: %v, %q", err, value(env, "MARKITAI_PROBE"))
	}
}

func unsetenv(t *testing.T, name string) {
	t.Setenv(name, "")
	if err := os.Unsetenv(name); err != nil {
		t.Fatal(err)
	}
}

func TestLoginEnvReadsEachShellsStartupFiles(t *testing.T) {
	cases := []struct {
		shell string
		files map[string]string
		want  []string
	}{
		{"/bin/zsh", map[string]string{".zprofile": "export MARKITAI_LOGIN=zprofile\n",
			".zshrc": "export MARKITAI_PROBE=zshrc\n"}, []string{"MARKITAI_LOGIN=zprofile", "MARKITAI_PROBE=zshrc"}},
		{"/bin/bash", map[string]string{".bash_profile": "export MARKITAI_PROBE=bash_profile\n"},
			[]string{"MARKITAI_PROBE=bash_profile"}},
		{"/bin/dash", map[string]string{".profile": "export MARKITAI_PROBE=profile\n"},
			[]string{"MARKITAI_PROBE=profile"}},
		{"/usr/bin/dash", map[string]string{".profile": "export MARKITAI_PROBE=profile\n"},
			[]string{"MARKITAI_PROBE=profile"}},
		{"/bin/tcsh", map[string]string{".cshrc": "setenv MARKITAI_PROBE cshrc\n", ".login": "setenv MARKITAI_LOGIN login\n"},
			[]string{"MARKITAI_PROBE=cshrc", "MARKITAI_LOGIN=login"}},
		{"/bin/csh", map[string]string{".cshrc": "setenv MARKITAI_PROBE cshrc\n", ".login": "setenv MARKITAI_LOGIN login\n"},
			[]string{"MARKITAI_PROBE=cshrc", "MARKITAI_LOGIN=login"}},
		{"/usr/bin/fish", map[string]string{".config/fish/config.fish": "set -gx MARKITAI_PROBE config\n"},
			[]string{"MARKITAI_PROBE=config"}},
	}
	for _, tc := range cases {
		t.Run(tc.shell, func(t *testing.T) {
			env, err := launchedFromFinder(t, context.Background(), tc.shell, tc.files)
			if err != nil {
				t.Fatalf("loginEnv: %v", err)
			}
			for _, want := range tc.want {
				if !slices.Contains(env, want) {
					t.Errorf("the login environment lacks %s: %q", want, env)
				}
			}
			if value(env, "PATH") == "" || value(env, "HOME") != os.Getenv("HOME") {
				t.Errorf("the login environment lost PATH or HOME: %q", env)
			}
		})
	}
}

// A startup file that leaves a job running with the shell's output (an
// update check or a daemon started with &) costs neither the environment
// nor the app's time: the shell's own jobs end with it, and a job in a
// session of its own is given a second.
func TestLoginEnvDoesNotWaitForJobsHoldingTheOutput(t *testing.T) {
	cases := []struct {
		name, shell, file, body string
	}{
		{"zsh", "/bin/zsh", ".zshrc", "export MARKITAI_PROBE=kept\nsleep 30 &!\necho $! > \"$HOME/job.pid\"\n"},
		{"bash", "/bin/bash", ".bash_profile", "export MARKITAI_PROBE=kept\n(sleep 30 & echo $! > \"$HOME/job.pid\")\n"},
		{"session of its own", "/bin/zsh", ".zshrc", "export MARKITAI_PROBE=kept\n" +
			`/usr/bin/perl -MPOSIX -e 'POSIX::setsid() or die; open(F, ">", "$ENV{HOME}/ready"); close(F); sleep 6' &!` + "\n" +
			`while [ ! -e "$HOME/ready" ]; do sleep 0.01; done` + "\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := os.Stat("/usr/bin/perl"); err != nil && strings.Contains(tc.body, "perl") {
				t.Skip("no /usr/bin/perl")
			}
			started := time.Now()
			env, err := launchedFromFinder(t, context.Background(), tc.shell, map[string]string{tc.file: tc.body})
			took := time.Since(started)
			if err != nil || !slices.Contains(env, "MARKITAI_PROBE=kept") {
				t.Fatalf("loginEnv = %v; the login environment has MARKITAI_PROBE=kept: %v", err, slices.Contains(env, "MARKITAI_PROBE=kept"))
			}
			if took > 3*time.Second {
				t.Errorf("loginEnv took %v", took)
			}
			b, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), "job.pid"))
			if err != nil {
				return
			}
			job, _ := strconv.Atoi(strings.TrimSpace(string(b)))
			for deadline := time.Now().Add(time.Second); job > 0 && alive(job); time.Sleep(20 * time.Millisecond) {
				if time.Now().After(deadline) {
					_ = syscall.Kill(job, syscall.SIGKILL)
					t.Fatalf("the startup file's job %d outlived the login shell", job)
				}
			}
		})
	}
}

func TestLoginEnvGivesUpOnASlowShell(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	started := time.Now()
	env, err := launchedFromFinder(t, ctx, "/bin/bash", map[string]string{".bash_profile": "sleep 30\n"})
	if err == nil || !strings.Contains(err.Error(), "/bin/bash") {
		t.Errorf("loginEnv = %v; want an error naming the shell", err)
	}
	if took := time.Since(started); took > 5*time.Second {
		t.Errorf("loginEnv took %v past its deadline", took)
	}
	if value(env, "PATH") == "" {
		t.Errorf("the fallback environment has no PATH: %q", env)
	}
}

func TestCachedLoginEnvHitsWithoutShellAndInvalidatesOnChange(t *testing.T) {
	withTerminal(t, false)
	shell := "/bin/sh"
	if _, err := os.Stat(shell); err != nil {
		t.Skipf("%s is not installed", shell)
	}
	home := t.TempDir()
	profile := filepath.Join(home, ".profile")
	countFile := filepath.Join(home, "runs.txt")
	writeProfile := func(val string) {
		body := "export MARKITAI_CACHED=" + val + "\necho run >> \"" + countFile + "\"\n"
		if err := os.WriteFile(profile, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	writeProfile("v1")
	t.Setenv("HOME", home)
	t.Setenv("MARKITAI_HOME", filepath.Join(home, "markitai-home"))
	t.Setenv("SHELL", shell)
	t.Setenv("TERM", "")
	for _, name := range []string{"ENV", "ZDOTDIR", "BASH_ENV"} {
		unsetenv(t, name)
	}
	cachePath := filepath.Join(t.TempDir(), "env-cache.json")
	resolve := cachedLoginEnv(cachePath)

	env1, err := resolve(context.Background())
	if err != nil || value(env1, "MARKITAI_CACHED") != "v1" {
		t.Fatalf("first resolve: %v, %q", err, value(env1, "MARKITAI_CACHED"))
	}
	info, err := os.Stat(cachePath)
	if err != nil {
		t.Fatalf("cache file missing: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("cache file mode = %o; want 0600", info.Mode().Perm())
	}

	// Second call must hit cache without spawning the shell again.
	env2, err := resolve(context.Background())
	if err != nil || value(env2, "MARKITAI_CACHED") != "v1" {
		t.Fatalf("cached resolve: %v, %q", err, value(env2, "MARKITAI_CACHED"))
	}
	runs, _ := os.ReadFile(countFile)
	if got := len(strings.Split(strings.TrimSpace(string(runs)), "\n")); got != 1 {
		t.Fatalf("shell ran %d times across 2 launches; want 1 (cache hit)", got)
	}

	// Editing .profile changes its size/mtime and invalidates the cache.
	writeProfile("v2-updated")
	env3, err := resolve(context.Background())
	if err != nil || value(env3, "MARKITAI_CACHED") != "v2-updated" {
		t.Fatalf("invalidated resolve: %v, %q", err, value(env3, "MARKITAI_CACHED"))
	}
	runs, _ = os.ReadFile(countFile)
	if got := len(strings.Split(strings.TrimSpace(string(runs)), "\n")); got != 2 {
		t.Fatalf("shell ran %d times after edit; want 2", got)
	}
}
