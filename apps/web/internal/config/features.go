package config

// Features holds runtime feature flags derived from environment config.
type Features struct {
	// RepoPrivate hides GitHub links on the landing page and marks docs repo links with a lock.
	RepoPrivate bool
}

// FeaturesFor returns the feature flags for env.
func FeaturesFor(_ Env, repoPrivate bool) Features {
	return Features{RepoPrivate: repoPrivate}
}
