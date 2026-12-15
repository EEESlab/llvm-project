#!/usr/bin/env bash
# Write the description of a GAP9 LLVM release (Markdown) on stdout: what it
# is, the commands to install, update and use it, and the commits since the
# previous release.
#
#   gap9/ci/release-notes.sh <tag> <commit sha> [<previous ref>]
#
# <previous ref> (a tag, branch or commit) is what the change list starts
# from; by default the newest earlier gap9-llvm-* release of the repository
# (for a full release the newest full release, for a pre-release the newest
# release of either kind). Without one (the first release) it lists the last
# FIRST_RELEASE_COMMITS (default 30) commits.
# Environment: REPO (default $GITHUB_REPOSITORY), GH_TOKEN for gh, PRERELEASE
# (true|false). Needs gh and python3.
set -euo pipefail
TAG=${1:?usage: release-notes.sh <tag> <sha> [<previous ref>]}
SHA=${2:?usage: release-notes.sh <tag> <sha> [<previous ref>]}
PREV=${3:-}
REPO=${REPO:-${GITHUB_REPOSITORY:?set REPO=<owner/name>}}
PRERELEASE=${PRERELEASE:-false}
NFIRST=${FIRST_RELEASE_COMMITS:-30}
TAG_PREFIX=gap9-llvm-
VERSION=${TAG#"$TAG_PREFIX"}
REL=${VERSION%-*}
BASE=https://github.com/$REPO/releases
TMP=$(mktemp -d)
trap 'rm -rf -- "$TMP"' EXIT

# The previous release: the newest gap9-llvm-* release other than this one
# (published before it, when this one already exists).
if [ -z "$PREV" ]; then
  gh api "repos/$REPO/releases?per_page=100" > "$TMP/releases.json"
  PREV=$(python3 -I - "$TMP/releases.json" "$TAG" "$TAG_PREFIX" "$PRERELEASE" <<'EOF'
import json, sys
rels, tag, prefix, pre = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4] == "true"
me = [r for r in rels if r["tag_name"] == tag]
before = me[0]["published_at"] if me and me[0].get("published_at") else None
rels = [r for r in rels if r["tag_name"].startswith(prefix) and r["tag_name"] != tag and not r["draft"]
        and (pre or not r["prerelease"]) and r.get("published_at")
        and (before is None or r["published_at"] < before)]
rels.sort(key=lambda r: r["published_at"], reverse=True)
print(rels[0]["tag_name"] if rels else "")
EOF
)
fi

# The commits: PREV...SHA through the compare API (no full clone needed), or
# the last NFIRST commits up to SHA for a first release. One JSON object per
# commit: sha, subject, body, author, date.
if [ -n "$PREV" ]; then
  gh api --paginate "repos/$REPO/compare/$PREV...$SHA?per_page=100" \
    --jq '.commits[] | {sha, message: .commit.message, author: .commit.author.name, date: .commit.author.date}' > "$TMP/commits.jsonl"
  PREV_SHOW=$PREV; [[ $PREV =~ ^[0-9a-f]{40}$ ]] && PREV_SHOW=${PREV:0:12}
  RANGE="since [\`$PREV_SHOW\`](https://github.com/$REPO/compare/$PREV...$SHA)"
else
  gh api "repos/$REPO/commits?sha=$SHA&per_page=$NFIRST" \
    --jq '.[] | {sha, message: .commit.message, author: .commit.author.name, date: .commit.author.date}' > "$TMP/commits.jsonl"
  RANGE="(first release: the last $NFIRST commits)"
fi

cat <<EOF
GAP9 LLVM **$VERSION**: clang, ld.lld and the \`llvm-*\` binutils for GAP9 and el1, with the runtime libraries built with it (newlib, compiler-rt, libc++: no GCC needed). Built and tested by CI from [\`${SHA:0:12}\`](https://github.com/$REPO/commit/$SHA).

## Install

This release:
\`\`\`sh
curl -fsSL $BASE/download/$TAG/install.sh | bash
\`\`\`
Or save the installer (any release's works) and choose:
\`\`\`sh
curl -fsSLO $BASE/download/$TAG/install.sh
bash install.sh                        # this release ($VERSION)
bash install.sh --latest               # the newest release
bash install.sh --version $REL           # the newest $REL build
bash install.sh --commit ${SHA:0:12}   # the build of a commit
bash install.sh --tag $TAG
\`\`\`
Offline, with the tarball of this release downloaded next to the installer:
\`\`\`sh
bash install.sh --from-file gap9-llvm-$VERSION-linux-x86_64.tar.gz   # checks the .sha256 next to it
\`\`\`
It installs into \`~/.gap9-llvm/$VERSION\`, points \`~/.gap9-llvm/current\` at it and writes \`~/.gap9-llvm/env.sh\` (\`GAP_RISCV_LLVM_TOOLCHAIN\`, \`PATH\`), sourced from \`~/.bashrc\` (\`--no-modify-rc\` to skip). Options: \`--prefix <dir>\`, \`--pre\`, \`--force\`, \`--quiet\`, \`--yes\`, \`--help\`. Needs Linux x86_64, glibc 2.35+ (Ubuntu 22.04 or newer, WSL), curl and python3.

## Use

\`\`\`sh
source ~/.gap9-llvm/env.sh                       # in this shell (new shells do it from ~/.bashrc)

# GAP9 SDK (5.22.8 or newer)
source \$GAP_SDK_HOME/configs/gap9_evk_audio.sh
cmake -B build-llvm -DCONFIG_TOOLCHAIN_LLVM=y && cmake --build build-llvm --target run

# el SDK
source <el_sdk>/sourceme.sh
make toolchain=llvm target=el.el1.evk all run    # or target=gap.gap9.evk
\`\`\`

## Manage

\`\`\`sh
gap9-llvm version                      # this install: version, commit, clang
gap9-llvm doctor [--run]               # check the setup, build (and run) the SDK helloworld
gap9-llvm list                         # the releases available
gap9-llvm update                       # install the newest release and switch to it
gap9-llvm update --version $VERSION    # or a given one (--commit <sha>, --tag <tag>): also to go back
gap9-llvm uninstall
\`\`\`

## Changes $RANGE

EOF

# compare lists oldest first, commits newest first: print newest first.
ORDER=newest; [ -n "$PREV" ] && ORDER=oldest
python3 -I - "$TMP/commits.jsonl" "$REPO" "$ORDER" <<'EOF'
import json, sys
path, repo, order = sys.argv[1], sys.argv[2], sys.argv[3]
commits = [json.loads(l) for l in open(path) if l.strip()]
if order == "oldest":
    commits.reverse()                  # newest first
LIMIT = 100000                         # GitHub caps a release body at 125000 characters
if not commits:
    print("No new commits.")
    sys.exit(0)
out = []
for c in commits:
    subj = c["message"].splitlines()[0].strip()
    out.append(f"- {subj} ([`{c['sha'][:12]}`](https://github.com/{repo}/commit/{c['sha']}), {c['author']})")
text = "\n".join(out)
full = ["", f"<details><summary>Full commit messages ({len(commits)})</summary>", ""]
for c in commits:
    full += [f"#### `{c['sha'][:12]}` {c['author']}, {c['date'][:10]}", "", "```", c["message"].strip().replace("```", "'''"), "```", ""]
full.append("</details>")
full = "\n".join(full)
if len(text) + len(full) <= LIMIT:
    text += "\n" + full
elif len(text) > LIMIT:
    text = text[:LIMIT].rsplit("\n", 1)[0] + "\n- ... (list truncated: see the compare link above)"
print(text)
EOF
