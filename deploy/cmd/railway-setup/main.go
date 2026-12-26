// Command railway-setup reconciles SubFrame's stateless Railway deployment
// against deploy/platform.yaml.
//
//	railway-setup doctor   check CLI version, login, workspace, Go, Dockerfile
//	railway-setup plan     preview IaC and project changes (exit 2 if pending)
//	railway-setup apply    create/update project, IaC, domain, upload, verify
//	railway-setup up       upload this checkout and deploy via Dockerfile
//	railway-setup verify   GET /healthz on every public service
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/jayleaton/recipe-kit/deploy/platform"
)

var commands = []string{"doctor", "plan", "apply", "up", "verify"}

func main() {
	os.Exit(run())
}

func run() int {
	const (
		defaultWait = 15 * time.Minute
		minArgs     = 2
	)
	flags := flag.NewFlagSet("railway-setup", flag.ContinueOnError)
	configPath := flags.String("config", "platform.yaml", "path to platform.yaml")
	iacPath := flags.String("iac", ".railway/railway.go", "path to the Railway Go IaC entry point")
	destruct := flags.Bool("confirm-destructive", false, "allow apply to delete resources removed from platform.yaml")
	onlyEnv := flags.String("env", "", "up, verify: target only this environment (default: all)")
	yes := flags.Bool("yes", envBool("PLATFORM_YES"), "create project without interactive prompt (PLATFORM_YES=1)")
	jsonOut := flags.Bool("json", envBool("PLATFORM_JSON"), "emit JSON summary on stdout and logs on stderr (PLATFORM_JSON=1)")
	wait := flags.Duration("wait", defaultWait, "apply: how long to wait for deployments to settle")
	projectFlag := flags.String("project", "", "override project name at runtime (PLATFORM_PROJECT)")
	workspaceFlag := flags.String("workspace", "", "override workspace name or ID at runtime (PLATFORM_WORKSPACE)")
	regionFlag := flags.String("region", "", "override region at runtime (PLATFORM_REGION)")
	envsFlag := flags.String("environments", "", "override environments at runtime (PLATFORM_ENVIRONMENTS)")

	flags.Usage = func() {
		fmt.Fprintf(flags.Output(), "usage: railway-setup %s [flags]\n", strings.Join(commands, "|"))
		flags.PrintDefaults()
	}
	if len(os.Args) < minArgs || !slices.Contains(commands, os.Args[1]) {
		flags.Usage()
		return exitError
	}
	command := os.Args[1]
	if err := flags.Parse(os.Args[minArgs:]); err != nil {
		return exitError
	}

	var out io.Writer = os.Stdout
	if *jsonOut {
		out = os.Stderr
	}
	runner := &setup{
		out:      out,
		apply:    command == "apply",
		destruct: *destruct,
		yes:      *yes,
		jsonOut:  *jsonOut,
	}
	runner.sum.Command = command
	overrides := runtimeOverrides{
		project:      *projectFlag,
		workspace:    *workspaceFlag,
		region:       *regionFlag,
		environments: *envsFlag,
	}
	return runner.finish(runner.execute(command, *configPath, *iacPath, *onlyEnv, *wait, overrides))
}

type runtimeOverrides struct {
	project      string
	workspace    string
	region       string
	environments string
}

func (runner *setup) execute(command, configPath, iacPath, onlyEnv string, wait time.Duration, overrides runtimeOverrides) error {
	absConfig, err := filepath.Abs(configPath)
	if err != nil {
		return err
	}
	if runner.iacFile, err = filepath.Abs(iacPath); err != nil {
		return err
	}
	runner.cfgPath = absConfig
	runner.root = filepath.Dir(filepath.Dir(filepath.Dir(runner.iacFile)))

	cfg, err := platform.Load(absConfig)
	if err != nil {
		return err
	}
	cfg = cfg.WithEnvOverrides(os.Getenv)
	if value := strings.TrimSpace(overrides.project); value != "" {
		cfg.Project = value
	}
	if value := strings.TrimSpace(overrides.workspace); value != "" {
		cfg.Workspace = value
	}
	if value := strings.TrimSpace(overrides.region); value != "" {
		cfg.Region = value
	}
	if raw := strings.TrimSpace(overrides.environments); raw != "" {
		var list platform.Environments
		for item := range strings.SplitSeq(raw, ",") {
			if trimmed := strings.TrimSpace(item); trimmed != "" {
				list = append(list, trimmed)
			}
		}
		if len(list) > 0 {
			cfg.Environments = list
		}
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	runner.cfg = cfg

	if onlyEnv != "" && !runner.cfg.Has(onlyEnv) {
		return fmt.Errorf("-env %q is not in platform.yaml environments %v", onlyEnv, []string(runner.cfg.Environments))
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	runner.rw = newCLI()
	runner.rw.stdout = runner.out
	runner.rw.extraEnv = []string{
		"PLATFORM_CONFIG=" + absConfig,
		"PLATFORM_PROJECT=" + runner.cfg.Project,
		"PLATFORM_WORKSPACE=" + runner.cfg.Workspace,
		"PLATFORM_REGION=" + runner.cfg.Region,
		"PLATFORM_ENVIRONMENTS=" + strings.Join(runner.cfg.Environments, ","),
	}
	if err := runner.rw.checkVersion(ctx); err != nil {
		if command == "doctor" {
			runner.report(check{
				Name:   "railway cli",
				Status: "fail",
				Detail: err.Error(),
				Fix:    "install or upgrade Railway CLI (https://docs.railway.com/cli), then run railway login",
			})
			return withCode(exitPreflight, "preflight failed")
		}
		return err
	}

	switch command {
	case "doctor":
		return runner.doctor(ctx)
	case "plan", "apply":
		return runner.reconcile(ctx, wait)
	case "up":
		if err := runner.findProject(ctx); err != nil {
			return err
		}
		envs := runner.targetEnvs(onlyEnv)
		for _, env := range envs {
			if err := runner.upload(ctx, env, false); err != nil {
				return err
			}
		}
		return runner.health(ctx, wait, envs)
	case "verify":
		if err := runner.findProject(ctx); err != nil {
			return err
		}
		return runner.health(ctx, 0, runner.targetEnvs(onlyEnv))
	}
	return nil
}

func (runner *setup) targetEnvs(onlyEnv string) []string {
	if onlyEnv != "" {
		return []string{onlyEnv}
	}
	return []string(runner.cfg.Environments)
}

func (runner *setup) reconcile(ctx context.Context, wait time.Duration) error {
	runner.say("platform.yaml: project %q, environments %v, repo %q (upload mode)",
		runner.cfg.Project, []string(runner.cfg.Environments), runner.cfg.Repo)
	if err := runner.ensureProject(ctx); err != nil {
		return err
	}
	if err := runner.ensureEnvironments(ctx); err != nil {
		return err
	}
	for _, env := range runner.cfg.Environments {
		runner.say("\n== %s", env)
		if err := runner.reconcileEnv(ctx, env); err != nil {
			return err
		}
	}
	if !runner.apply {
		runner.sum.Pending = runner.pending
		if runner.pending > 0 {
			runner.say("\nChanges pending in %d step(s) above. Apply with: make railway-apply", runner.pending)
			return withCode(exitPending, "%d change(s) pending", runner.pending)
		}
		runner.say("\nUp to date.")
		return nil
	}

	runner.sum.Source = "upload"
	for _, env := range runner.cfg.Environments {
		if err := runner.upload(ctx, env, true); err != nil {
			runner.say("  ! %v", err)
		}
	}
	runner.next(`repo: "" deploys by upload: ship updates with make railway-up`)
	runner.recordCustomDomainSteps(ctx)
	runner.say("\nWaiting for deployments (up to %s)...", wait)
	return runner.health(ctx, wait, runner.cfg.Environments)
}

func (runner *setup) reconcileEnv(ctx context.Context, env string) error {
	for _, name := range runner.cfg.HandSet(env) {
		runner.say("left as it is (manual in platform.yaml per_environment.%s): %s", env, name)
	}
	if err := runner.iac(ctx, env); err != nil {
		return err
	}
	if runner.apply {
		if err := runner.findProject(ctx); err != nil {
			return err
		}
	}
	if err := runner.clearWatchPaths(ctx, env); err != nil {
		return err
	}
	return runner.ensureDomains(ctx, env)
}

func (runner *setup) confirm(question string) error {
	if runner.yes {
		return nil
	}
	if stty(context.Background(), "-g") != nil {
		return withCode(exitConfirm, "%s Re-run with --yes (or PLATFORM_YES=1) to confirm", question)
	}
	fmt.Fprintf(os.Stderr, "%s [y/N] ", question)
	line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	if answer := strings.ToLower(strings.TrimSpace(line)); answer == "y" || answer == "yes" {
		return nil
	}
	return withCode(exitConfirm, "not confirmed")
}

func stty(ctx context.Context, arg string) error {
	cmd := exec.CommandContext(ctx, "stty", arg)
	cmd.Stdin = os.Stdin
	return cmd.Run()
}

func envBool(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "1", "true", "yes":
		return true
	}
	return false
}
