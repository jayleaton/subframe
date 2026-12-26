# SubFrame site

The landing page and docs for [subframe.sh](https://subframe.sh): static HTML, built from the repo's own docs, skills and templates.

```sh
npm ci
npm run build            # type-check, build and link-check into dist/
npm run preview          # serve dist/ on http://127.0.0.1:4173
npm run check:scaffolds  # run the hero command for Rust, C, C++ and Zig, up to a live server
```

`check:scaffolds` needs the toolchains listed in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Release checklist

1. **Open the repo.** Once the GitHub repository is public, set `repoPrivate: false` in [`src/brand.ts`](src/brand.ts). That one line removes the lock icons and every "private for now" note. Until then, leave it `true`.
2. **Build and check.** Run `npm ci`, `npm run build` and `npm run check:scaffolds` here, then `make check` at the repo root.
3. **Deploy `dist/`** to one of the hosts below.
4. **Look at the live site.** Open `/`, `/docs/`, a missing URL (it should show the 404 page), `/robots.txt`, `/sitemap.xml`, `/llms.txt` and `/og-card.png`.

`dist/` is ready to upload as it is:

| Host | Settings | Files it reads |
| --- | --- | --- |
| Cloudflare Pages | Root directory `/`, build command `cd site && npm ci && npm run build`, output `site/dist`, Node 22.18 or newer | `_headers`, `404.html` |
| Netlify | Same as Cloudflare Pages | `_headers`, `404.html` |
| GitHub Pages | Publish the contents of `dist/`, then set the custom domain and turn on HTTPS | `CNAME`, `.nojekyll`, `404.html` |

The build reads files outside `site/`, so the host needs the whole repository. To move the site, change `siteUrl` in `src/brand.ts`: canonical links, share tags, the sitemap, `robots.txt` and `CNAME` all follow it.
