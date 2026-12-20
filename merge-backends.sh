#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash merge-backends.sh [--check | --apply-remote | --help]

  --check         Test local backend/* branches against local main (default).
                  Uses a temporary worktree and branch; neither main nor the
                  current worktree is changed.
  --apply-remote  Merge the fetched origin/backend/* refs into this checkout.
                  Intended for CI only; fetch those refs before invoking it.

Branches are merged in alphabetical order. A conflict or an empty branch set
fails the command. This checks Git merges, not compilation or runtime behavior.
On the fork, push backend/* branches to origin before pushing main or running
the container workflow manually on main with the tag input left blank. CI uses
the remote branches, publishes the merged edge image, and never pushes the
temporary merge commits. Release-tag builds do not include backend branches.
EOF
}

mode="${1:---check}"
if [ "$#" -gt 1 ]; then
    usage >&2
    exit 2
fi

case "$mode" in
    --help) usage; exit 0 ;;
    --check) prefix=refs/heads/backend/ ;;
    --apply-remote) prefix=refs/remotes/origin/backend/ ;;
    *) usage >&2; exit 2 ;;
esac

repo=$(git rev-parse --show-toplevel)
refs=$(git -C "$repo" for-each-ref --sort=refname --format='%(refname)' "$prefix")
if [ -z "$refs" ]; then
    echo "No branches found under $prefix" >&2
    exit 1
fi

merge_branches() {
    local worktree=$1 ref commit
    while IFS= read -r ref; do
        commit=$(git -C "$repo" rev-parse --verify "${ref}^{commit}")
        echo "Merging $ref ($commit)"
        if ! git -C "$worktree" -c user.name='Lemonade backend merge' \
            -c user.email='backend-merge@users.noreply.github.com' \
            -c commit.gpgsign=false merge --no-ff --no-edit "$commit"; then
            echo "Merge failed for $ref; conflicting files:" >&2
            git -C "$worktree" diff --name-only --diff-filter=U >&2
            return 1
        fi
    done <<< "$refs"
}

if [ "$mode" = --apply-remote ]; then
    if ! git -C "$repo" diff --quiet || ! git -C "$repo" diff --cached --quiet; then
        echo "Refusing to merge into a checkout with tracked changes." >&2
        exit 1
    fi
    merge_branches "$repo"
    echo "Backend branches merged into this checkout."
    exit 0
fi

base=$(git -C "$repo" rev-parse --verify 'refs/heads/main^{commit}')
temp_dir=$(mktemp -d "${TMPDIR:-/tmp}/lemonade-backend-merge.XXXXXXXX")
worktree="$temp_dir/worktree"
branch="backend-merge-check-${temp_dir##*.}"
created=false

cleanup() {
    local result=0
    if [ "$created" = true ]; then
        git -C "$repo" worktree remove --force "$worktree" || result=1
        git -C "$repo" branch -D "$branch" || result=1
    fi
    rmdir "$temp_dir" || result=1
    return "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

git -C "$repo" worktree add -b "$branch" "$worktree" "$base"
created=true
merge_branches "$worktree"
cleanup
trap - EXIT
echo "Success: all local backend branches merge cleanly into local main."
