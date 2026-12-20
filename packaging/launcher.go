// hf2ollama launcher - tiny native launcher for the packaged app.
// Console subsystem (CLI app): output stays visible in the console window.
//   - resolves the install dir (dir of this exe)
//   - verifies the runtime (app\hf2ollama-app.exe + version.json)
//   - single instance via named mutex
//   - logs to %LOCALAPPDATA%\hf2ollama\logs\launcher.log
//   - friendly error dialog on failure, --selftest exits 0 on success
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const (
	appName    = "hf2ollama"
	appExeRel  = `app\hf2ollama-app.exe`
	verFile    = "version.json"
	mutexName  = `Local\hf2ollama_launcher_mutex`
	logFile    = "launcher.log"
)

var (
	kernel32                = syscall.NewLazyDLL("kernel32.dll")
	user32                  = syscall.NewLazyDLL("user32.dll")
	procCreateMutexW        = kernel32.NewProc("CreateMutexW")
	procWaitForSingleObject = kernel32.NewProc("WaitForSingleObject")
	procMessageBoxW         = user32.NewProc("MessageBoxW")
)

func main() {
	// Only --selftest is ours; every other argument passes through to the app.
	selftest := false
	pass := make([]string, 0, len(os.Args))
	for _, a := range os.Args[1:] {
		if a == "--selftest" || a == "-selftest" {
			selftest = true
			continue
		}
		pass = append(pass, a)
	}
	if selftest {
		os.Exit(runSelftest())
	}

	// Single instance.
	h, err := createMutex(mutexName)
	if err != nil {
		fatal("Could not create single-instance lock: " + err.Error())
	}
	r, _, _ := procWaitForSingleObject.Call(h, 0)
	if r == 0x102 { // WAIT_TIMEOUT
		fatal(appName + " is already running.")
	}
	defer syscall.CloseHandle(syscall.Handle(h))

	installDir, err := installDir()
	if err != nil {
		fatal("Could not resolve the install directory: " + err.Error())
	}
	logDir := filepath.Join(localDir(), "logs")
	_ = os.MkdirAll(logDir, 0o755)
	// Informational lines go to the log file only (this is a CLI app; stderr
	// belongs to the app itself). Fatal errors still print and show a dialog.
	logf := func(format string, a ...any) {
		line := fmt.Sprintf(format, a...)
		if f, e := os.OpenFile(filepath.Join(logDir, logFile), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); e == nil {
			fmt.Fprintf(f, "%s %s\n", now(), line)
			f.Close()
		}
	}

	appExe := filepath.Join(installDir, appExeRel)
	if _, e := os.Stat(appExe); e != nil {
		fatal("Runtime not found at " + appExe + ". Reinstall " + appName + ".")
	}
	if _, e := os.Stat(filepath.Join(installDir, verFile)); e != nil {
		fatal("Installation is incomplete (version.json missing). Reinstall " + appName + ".")
	}
	logf("launching %s", appExe)

	cmd := exec.Command(appExe, pass...)
	cmd.Dir = installDir
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if e := cmd.Run(); e != nil {
		logf("launch failed: %v", e)
		fatal("Failed to launch " + appName + ":\n" + e.Error())
	}
}

func runSelftest() int {
	passed, failed := 0, 0
	check := func(name string, ok bool, detail string) {
		if ok {
			fmt.Printf("[PASS] %s\n", name)
			passed++
		} else {
			if detail == "" {
				detail = "failed"
			}
			fmt.Printf("[FAIL] %s: %s\n", name, detail)
			failed++
		}
	}

	h, err := createMutex(`Local\hf2ollama_launcher_selftest_mutex`)
	check("single-instance mutex", err == nil, fmt.Sprint(err))
	if err == nil {
		syscall.CloseHandle(syscall.Handle(h))
	}

	dir, err := installDir()
	check("install dir resolved", err == nil && dir != "", fmt.Sprint(err))

	_, err = os.Stat(filepath.Join(dir, appExeRel))
	check("runtime present ("+appExeRel+")", err == nil, fmt.Sprint(err))

	ver, err := readVersion(filepath.Join(dir, verFile))
	check("version.json readable", err == nil && ver != "", fmt.Sprint(err))

	logDir := filepath.Join(localDir(), "logs")
	err = os.MkdirAll(logDir, 0o755)
	if err == nil {
		f, e2 := os.CreateTemp(logDir, "selftest-*.tmp")
		if e2 == nil {
			f.Close()
			os.Remove(f.Name())
		}
		err = e2
	}
	check("log dir writable", err == nil, fmt.Sprint(err))

	appExe := filepath.Join(dir, appExeRel)
	out, err := exec.Command(appExe, "--version").CombinedOutput()
	check("app --version", err == nil && strings.Contains(string(out), appName), fmt.Sprint(err, " output: ", string(out)))

	fmt.Printf("%s launcher self-test: %d passed, %d failed\n", appName, passed, failed)
	if failed > 0 {
		return 1
	}
	return 0
}

func installDir() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	if resolved, e := filepath.EvalSymlinks(exe); e == nil {
		exe = resolved
	}
	return filepath.Dir(exe), nil
}

func localDir() string {
	if d := os.Getenv("LOCALAPPDATA"); d != "" {
		return filepath.Join(d, appName)
	}
	return "."
}

func readVersion(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var v struct {
		Version string `json:"version"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		return "", err
	}
	return strings.TrimSpace(v.Version), nil
}

func now() string {
	return time.Now().Format("2006-01-02 15:04:05")
}

func createMutex(name string) (uintptr, error) {
	p, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return 0, err
	}
	h, _, e := procCreateMutexW.Call(0, 0, uintptr(unsafe.Pointer(p)))
	if h == 0 {
		return 0, e
	}
	return h, nil
}

func messageBox(text string) {
	title, _ := syscall.UTF16PtrFromString(appName + " - Error")
	t, _ := syscall.UTF16PtrFromString(text)
	procMessageBoxW.Call(0, uintptr(unsafe.Pointer(t)), uintptr(unsafe.Pointer(title)), 0x10|0x40000)
}

func fatal(msg string) {
	fmt.Fprintln(os.Stderr, appName+": "+msg)
	messageBox(msg)
	os.Exit(1)
}