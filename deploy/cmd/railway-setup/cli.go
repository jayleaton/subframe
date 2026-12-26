package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

const (
	versionParts     = 3
	whoamiAttempts   = 3
	whoamiBackoffSec = 2
	maxTailBytes     = 2000
)

// minCLI is the oldest Railway CLI verified against Go IaC evaluation.
var minCLI = [versionParts]int{5, 71, 0}

// cli invokes the Railway CLI with explicit project/environment flags so
// behavior never depends on local `railway link` state.
type cli struct {
	bin       string
	projectID string
	extraEnv  []string
	stdout    io.Writer
}

func newCLI() *cli {
	bin := strings.TrimSpace(os.Getenv("RAILWAY_BIN"))
	if bin == "" {
		bin = "railway"
	}
	return &cli{bin: bin, stdout: os.Stdout}
}

func (client *cli) command(ctx context.Context, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, client.bin, args...)
	cmd.Env = append(os.Environ(), client.extraEnv...)
	if client.projectID != "" {
		cmd.Env = append(cmd.Env, "RAILWAY_PROJECT_ID="+client.projectID)
	}
	return cmd
}

func (client *cli) output(ctx context.Context, stdin []byte, args ...string) ([]byte, error) {
	cmd := client.command(ctx, args...)
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return stdout.Bytes(), fmt.Errorf("railway %s: %w%s", args[0], err, tail(stderr.String()))
	}
	return stdout.Bytes(), nil
}

func (client *cli) stream(ctx context.Context, args ...string) (int, error) {
	return client.streamIn(ctx, "", args...)
}

func (client *cli) streamIn(ctx context.Context, dir string, args ...string) (int, error) {
	cmd := client.command(ctx, args...)
	cmd.Dir = dir
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, client.stdout, os.Stderr
	err := cmd.Run()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return exit.ExitCode(), nil
	}
	if err != nil {
		return -1, err
	}
	return 0, nil
}

func (client *cli) json(ctx context.Context, out any, args ...string) error {
	output, err := client.output(ctx, nil, append(args, "--json")...)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(output, out); err != nil {
		return fmt.Errorf("railway %s: decoding JSON: %w", args[0], err)
	}
	return nil
}

func (client *cli) gql(ctx context.Context, query string, vars map[string]any, out any) error {
	if vars == nil {
		vars = map[string]any{}
	}
	encoded, err := json.Marshal(vars)
	if err != nil {
		return err
	}
	output, runErr := client.output(ctx, encoded, "api", query, "--variables", "@-")
	var resp struct {
		Data   json.RawMessage `json:"data"`
		Errors []struct {
			Message string `json:"message"`
		} `json:"errors"`
	}
	if err := json.Unmarshal(output, &resp); err != nil {
		if runErr != nil {
			return runErr
		}
		return fmt.Errorf("railway api: decoding response: %w", err)
	}
	if len(resp.Errors) > 0 {
		msgs := make([]string, len(resp.Errors))
		for index, item := range resp.Errors {
			msgs[index] = item.Message
		}
		return fmt.Errorf("railway api: %s", strings.Join(msgs, "; "))
	}
	if runErr != nil {
		return runErr
	}
	if out == nil {
		return nil
	}
	return json.Unmarshal(resp.Data, out)
}

func (client *cli) checkVersion(ctx context.Context) error {
	output, err := client.output(ctx, nil, "--version")
	if err != nil {
		return fmt.Errorf("the Railway CLI is required (https://docs.railway.com/cli): %w", err)
	}
	fields := strings.Fields(string(output))
	if len(fields) == 0 {
		return errors.New("railway --version printed nothing")
	}
	parts := strings.Split(strings.TrimPrefix(fields[len(fields)-1], "v"), ".")
	var got [versionParts]int
	for index := 0; index < versionParts && index < len(parts); index++ {
		got[index], _ = strconv.Atoi(parts[index])
	}
	for index := range got {
		if got[index] != minCLI[index] {
			if got[index] < minCLI[index] {
				return fmt.Errorf("railway CLI %s is too old: need %d.%d.%d or newer (railway upgrade)",
					strings.TrimSpace(string(output)), minCLI[0], minCLI[1], minCLI[2])
			}
			break
		}
	}
	for attempt := range whoamiAttempts {
		if _, err = client.output(ctx, nil, "whoami", "--json"); err == nil {
			return nil
		}
		delay := time.Duration((attempt+1)*whoamiBackoffSec) * time.Second
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
	}
	return fmt.Errorf("not logged in to Railway: run railway login: %w", err)
}

func tail(text string) string {
	text = strings.TrimSpace(text)
	if len(text) > maxTailBytes {
		text = text[len(text)-maxTailBytes:]
	}
	if text == "" {
		return ""
	}
	return "\n" + text
}
