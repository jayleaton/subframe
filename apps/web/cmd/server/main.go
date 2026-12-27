// Command server runs the SubFrame web application (server serve).
package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/jayleaton/recipe-kit/apps/web/internal/access"
	"github.com/jayleaton/recipe-kit/apps/web/internal/api"
	"github.com/jayleaton/recipe-kit/apps/web/internal/config"
	"github.com/jayleaton/recipe-kit/apps/web/internal/server"
	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
	"github.com/jayleaton/recipe-kit/apps/web/ui"
)

const (
	shutdownTimeout   = 15 * time.Second
	readHeaderTimeout = 10 * time.Second
	readTimeout       = 15 * time.Second
	writeTimeout      = 30 * time.Second
	idleTimeout       = 2 * time.Minute
	exitUsage         = 2
)

func main() {
	command := "serve"
	if len(os.Args) > 1 {
		command = os.Args[1]
	}
	if command != "serve" {
		fmt.Fprintf(os.Stderr, "usage: server [serve]\n")
		os.Exit(exitUsage)
	}

	cfg, err := config.Load(os.Getenv)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	logger := newLogger(cfg.Env)
	slog.SetDefault(logger)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := serve(ctx, cfg, logger); err != nil {
		logger.Error("serve failed", "err", err)
		stop()
		os.Exit(1)
	}
}

func serve(ctx context.Context, cfg config.Config, logger *slog.Logger) error {
	store := server.NewDirStore(cfg.DocsRoot)
	docsService, err := services.NewDocsService(store, services.DocsOptions{
		RepoURL:     cfg.RepoURL,
		RepoPrivate: cfg.Features.RepoPrivate,
		VerifyLinks: cfg.Env == config.Development,
	})
	if err != nil {
		return fmt.Errorf("load docs from %s: %w", cfg.DocsRoot, err)
	}
	catalogService := services.NewCatalogService(services.CatalogOptions{
		AppName:     cfg.AppName,
		RepoURL:     cfg.RepoURL,
		RepoPrivate: cfg.Features.RepoPrivate,
	})

	gate := access.NewGate(access.AnonymousResolver)
	siteAPI := api.NewSite(catalogService, docsService, gate)
	webUI := ui.New(ui.Deps{
		API:       api.NewClient(siteAPI),
		Gate:      gate,
		Features:  cfg.Features,
		AppName:   cfg.AppName,
		PublicURL: cfg.PublicURL,
		RepoURL:   cfg.RepoURL,
		Secure:    cfg.PublicURL.Scheme == "https",
		Logger:    logger,
	})

	handler := server.New(server.Deps{
		Config: cfg,
		Log:    logger,
		Site:   siteAPI,
		UI:     webUI.Handler(),
	})

	httpServer := &http.Server{
		Addr:              cfg.Addr,
		Handler:           handler,
		ReadHeaderTimeout: readHeaderTimeout,
		ReadTimeout:       readTimeout,
		WriteTimeout:      writeTimeout,
		IdleTimeout:       idleTimeout,
		ErrorLog:          slog.NewLogLogger(logger.Handler(), slog.LevelWarn),
	}

	errChan := make(chan error, 1)
	go func() { errChan <- httpServer.ListenAndServe() }()
	logger.Info("listening", "addr", cfg.Addr, "public_url", cfg.PublicURL.String(), "docs_root", cfg.DocsRoot, "env", cfg.Env)

	select {
	case err := <-errChan:
		return err
	case <-ctx.Done():
	}
	logger.Info("shutting down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := httpServer.Shutdown(shutdownCtx); err != nil {
		_ = httpServer.Close()
		return err
	}
	if err := <-errChan; !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func newLogger(env config.Env) *slog.Logger {
	opts := &slog.HandlerOptions{Level: slog.LevelInfo}
	if env == config.Production {
		return slog.New(slog.NewJSONHandler(os.Stdout, opts))
	}
	return slog.New(slog.NewTextHandler(os.Stdout, opts))
}
