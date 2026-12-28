#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0"
  echo "Commit web/dist/ to the local web branch without switching branches or pushing."
}

if (($#)); then
  if [[ $# == 1 && ("$1" == -h || "$1" == --help) ]]; then
    usage
    exit 0
  fi
  usage >&2
  exit 1
fi

fail() {
  echo "Deploy failed: $*" >&2
  exit 1
}

web_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dist="$web_root/dist"
branch=refs/heads/web
repo_git_dir="$(git -C "$web_root" rev-parse --absolute-git-dir)"

for file in index.html .nojekyll revision.txt; do
  [[ -f "$dist/$file" ]] || fail "Missing web/dist/$file; run ./web/build.sh first."
done

revision="$(<"$dist/revision.txt")"
[[ "$revision" =~ ^[0-9a-f]+(-dirty)?$ ]] || fail "Invalid build revision in web/dist/revision.txt."

# Never advance the web branch while it is checked out in any worktree.
worktrees="$(git -C "$web_root" worktree list --porcelain)"
while IFS= read -r entry; do
  [[ "$entry" != "branch $branch" ]] || fail "The web branch is checked out; switch it away first."
done <<<"$worktrees"

previous="$(git -C "$web_root" rev-parse --verify --quiet "$branch" || true)"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

# Stage web/dist/ into a private temporary index so main and its index stay untouched.
dist_git() {
  GIT_INDEX_FILE="$scratch/index" git --git-dir="$repo_git_dir" --work-tree="$dist" -C "$dist" "$@"
}

dist_git read-tree --empty
dist_git add --all --force -- .
tree="$(dist_git write-tree)"

parents=()
if [[ -n "$previous" ]]; then
  if [[ "$tree" == "$(git -C "$web_root" rev-parse "$previous^{tree}")" ]]; then
    echo "The web branch already matches web/dist/."
    exit 0
  fi
  parents=(-p "$previous")
fi

commit="$(git -C "$web_root" commit-tree "$tree" "${parents[@]}" \
  -m "chore: update web site to $revision" \
  -m "Publish the static WebAssembly build from web/dist/ at the branch root.")"

git -C "$web_root" update-ref -m "deploy web/dist/" "$branch" "$commit" "$previous"

echo ""
echo "====================================================="
echo "Updated local web branch to $commit ($revision)."
echo "Push when ready: git push origin web"
