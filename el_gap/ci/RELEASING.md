# Releasing EL LLVM from `el-release`

The `el-release` branch is the release branch: every commit that lands on it is built, tested
and published as a GitHub release by `.github/workflows/el-release.yml`. The branch is
protected so that it only changes through a merged pull request, or a push by someone on the
bypass list.

| Event | What the workflow does |
| --- | --- |
| Pull request into `el-release` (opened, new commits) | build, lit tests, runtimes, package: the toolchain and `install.sh` are attached to the run (14 days). No release. |
| Push to `el-release` (merged pull request, bypass push, creation of the branch) | the same, then publishes the release `el-llvm-<VERSION>-<commit12>`: the toolchain tarball, its `.sha256` and a new `install.sh`. |
| "Run workflow" by hand | as before, with the inputs `ref`, `version`, `release`, `prerelease`, `changes_since`. |

`releases/latest/download/install.sh` always serves the `install.sh` of the newest full
release, so the one-line install of the README and `el-llvm update` pick up each new release
without anything else to do. The release page explains how to install, check, use and update it
(written by `release-notes.sh`).

## One-time setup

You need admin rights on `EEESlab/llvm-project` and `gh` logged in (`gh auth login`), or the
same steps in the web UI.

### 1. Push the branch with the release workflow

```sh
git push -u origin port/el-gap9-llvm-runtimes
```

### 2. Create `el-release` from `gap9`

`gap9` does not have `el-release.yml` yet, so creating the branch starts no workflow: the
release workflow arrives on `el-release` with the first pull request (step 5), and its merge
makes the first release.

```sh
gh api -X POST repos/EEESlab/llvm-project/git/refs \
  -f ref=refs/heads/el-release -f sha="$(gh api repos/EEESlab/llvm-project/commits/gap9 --jq .sha)"
```

(or `git push origin origin/gap9:refs/heads/el-release`, or in the web UI: Branches > New
branch). Once `el-release` has the workflow, creating a branch from it, or any other push to
it, is a release.

### 3. Protect it with a ruleset

Settings > Rules > Rulesets > New branch ruleset, or:

```sh
gh api -X POST repos/EEESlab/llvm-project/rulesets --input - <<'EOF'
{
  "name": "el-release",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["refs/heads/el-release"], "exclude": [] } },
  "bypass_actors": [
    { "actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always" }
  ],
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    { "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": true,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false
      } }
  ]
}
EOF
```

- `pull_request`: no direct pushes; changes come through a pull request. Set
  `required_approving_review_count` to 1 or more to require a review (GitHub does not let the
  author approve their own pull request, so keep 0 if you are the only maintainer).
- `deletion`, `non_fast_forward`: the branch cannot be deleted or force-pushed, so the commit of
  every release stays on it.
- `bypass_actors`: who may push directly. `RepositoryRole` 5 is the Admin role (4 is Maintain).
  Add a team with `"actor_type": "Team"` and its id (`gh api orgs/EEESlab/teams/<slug> --jq .id`),
  Individual users cannot be bypass actors: give them a role or add them to a team. `bypass_mode: "pull_request"`
  instead of `"always"` lets them bypass only in a pull request (merge without the review), not
  push.
- Optional: require the pull request build before merging with a `required_status_checks` rule
  on the check `Build, test and package`. It then waits for the full build (hours) and the merge
  builds again for the release.

Check it: `gh api repos/EEESlab/llvm-project/rules/branches/el-release`. A direct push by
someone not on the bypass list is refused with `GH013: Repository rule violations`.

### 4. Actions permissions

The release job asks for `contents: write` in the workflow. If the organization limits the
`GITHUB_TOKEN` (Settings > Actions > General > Workflow permissions), allow it for this
repository. The default "Allow all actions" is needed for `actions/checkout`, `cache`,
`upload-artifact` and `download-artifact`.

### 5. Open the first pull request

```sh
gh pr create -R EEESlab/llvm-project --base el-release --head port/el-gap9-llvm-runtimes \
  --title "EL LLVM 0.3: runtime libraries built with LLVM, releases from el-release"
```

GitHub runs a pull request workflow from the pull request's merge commit, so this one builds
and tests itself. Merging it publishes the first `el-llvm-*` release (a cold build can take
more than 6 hours, see [Long builds](#long-builds)).

## Making a release

1. Bring the changes to a branch (for example from `gap9`) and bump `el_gap/ci/VERSION` when the
   release changes something users see (`0.3` -> `0.4`). The same `VERSION` on a new commit is
   fine: the commit is part of the release name.
2. Open a pull request into `el-release`:
   ```sh
   gh pr create -R EEESlab/llvm-project --base el-release --head gap9 --title "Release 0.4"
   ```
   The workflow builds and tests it; the toolchain and `install.sh` of the run (Actions > the run
   > Artifacts) can be tried before merging:
   `bash install.sh --from-file el-llvm-*-linux-x86_64.tar.gz`.
3. Merge it. The push to `el-release` builds again and publishes the release. When it is done:
   ```sh
   gh release view -R EEESlab/llvm-project          # the newest release
   curl -fsSL https://github.com/EEESlab/llvm-project/releases/latest/download/install.sh | bash
   el-llvm doctor --run
   ```

Use "Create a merge commit" or "Squash" for the pull request: the release is built from the
commit on `el-release`, and its change list runs from the previous `el-llvm-*` release to it (for the first one, the
last `gap9-llvm-*` release: the releases before the rename).

A pre-release, or a build of another ref without touching `el-release`: Actions > "EL LLVM
release" > Run workflow (`prerelease` on, or `release` off for artifacts only).

## Long builds

A cold build (no ccache) can take longer than the 6-hour limit of a GitHub-hosted runner. The
build step stops at 300 minutes and saves the ccache: open the run and click "Re-run failed
jobs", which continues from it. Later runs on `el-release` reuse its ccache and are much faster. The ccache of a pull request run is not visible to `el-release` (GitHub scopes caches to
the branch; only the default branch's caches are visible to every branch), so the first release on
`el-release` is cold.

## When a release fails

- Lit tests: the run shows the failures (artifact `lit-results`); new expected failures go in
  `el_gap/ci/known-failures.txt` with the reason.
- `package.sh` smoke tests: they compile and link C and C++ with the bundled libraries; the log
  says which check failed.
- Publish: a re-run of the release job replaces the assets of the same tag
  (`gh release upload --clobber`).
- A bad release: mark it a pre-release (`gh release edit <tag> --prerelease`) so `--latest` and
  `el-llvm update` skip it, then merge the fix into `el-release`. Users go back with
  `el-llvm update --version <previous>`.
