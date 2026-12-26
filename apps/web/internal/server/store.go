package server

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/jayleaton/recipe-kit/apps/web/internal/services"
)

// DirStore adapts a repository root directory to services.ContentStore.
type DirStore struct {
	root string
}

var _ services.ContentStore = (*DirStore)(nil)

// NewDirStore returns a ContentStore rooted at root.
func NewDirStore(root string) *DirStore {
	return &DirStore{root: root}
}

func (store *DirStore) resolve(relativePath string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(relativePath))
	if filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
		return "", fmt.Errorf("path escapes root: %s", relativePath)
	}
	return filepath.Join(store.root, clean), nil
}

// ReadFile reads relativePath inside the configured root directory.
func (store *DirStore) ReadFile(relativePath string) ([]byte, error) {
	fullPath, err := store.resolve(relativePath)
	if err != nil {
		return nil, err
	}
	return os.ReadFile(fullPath)
}

// ReadDir returns entry names inside relativePath.
func (store *DirStore) ReadDir(relativePath string) ([]string, error) {
	fullPath, err := store.resolve(relativePath)
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(fullPath)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names, nil
}

// Exists reports whether relativePath exists under root.
func (store *DirStore) Exists(relativePath string) bool {
	fullPath, err := store.resolve(relativePath)
	if err != nil {
		return false
	}
	_, err = os.Stat(fullPath)
	return err == nil
}
