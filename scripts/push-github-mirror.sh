#!/usr/bin/env bash
# Publish a scrubbed mirror of this repo to GitHub.
#
#   ./scripts/push-github-mirror.sh            # rewrite local master and force-push it
#   GITHUB_URL=https://github.com/<you>/<repo>.git ./scripts/push-github-mirror.sh
#
# Why this is a script and not `git push github master`: the public copy carries a *rewritten* history on
# purpose. Internal identifiers are replaced inside every blob, so the SHAs differ from origin's master, and
# pushing local master would do two bad things at once -- fast-forward the mirror onto the unscrubbed blobs
# (they stay reachable through history, which is the whole reason to rewrite before the first push rather
# than committing a "remove internal hostnames" afterwards) and make the two remotes impossible to
# reconcile by merge. So the mirror is rebuilt from scratch each run: clone, rewrite, prove zero hits,
# force-push. Origin (the internal GitLab) keeps the literal history; nobody outside it can read it.
#
# Substitutions live in configs/github-scrub.txt so they are reviewable and one place. The script refuses to
# push anything still matching that list, which is the difference between a scrub and a hope.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE/.." rev-parse --show-toplevel)"
BRANCH="${1:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}"
URL="${GITHUB_URL:-https://github.com/buckleyconor/microducks.git}"
SCRUB="$HERE/../configs/github-scrub.txt"

[ -f "$SCRUB" ] || { echo "no substitution list at $SCRUB"; exit 1; }
git -C "$REPO" status --porcelain --untracked-files=no | grep -q . && \
  echo "  [note] uncommitted changes in $REPO -- the mirror is built from HEAD, not the working tree."

GREP_ARGS=""   # grep -e <pattern> ...
SED_ARGS=""    # sed -e s#<pattern>#<replacement>#g ...
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  pat="${line%%==>*}"; rep="${line#*==>}"
  [ -n "$pat" ] && [ -n "$rep" ] && [ "$pat" != "$rep" ] || continue
  case "$pat$rep" in *'#'*) echo "  [FAIL] pattern/replacement may not contain '#': $line"; exit 1 ;; esac
  GREP_ARGS="$GREP_ARGS -e $pat"
  SED_ARGS="$SED_ARGS -e s#$pat#$rep#g"
done < "$SCRUB"
[ -n "$SED_ARGS" ] || { echo "no usable patterns in $SCRUB"; exit 1; }
echo "mirror: $REPO ($BRANCH) -> $URL"
echo "  substitutions: $(grep -cE '^[^#].*==>' "$SCRUB")  (from configs/github-scrub.txt)"

WORK=$(mktemp -d)/mirror
git clone -q "$REPO" "$WORK" || { echo "  [FAIL] clone of the local repo failed"; exit 1; }
git -C "$WORK" checkout -q "$BRANCH" || { echo "  [FAIL] no branch $BRANCH to mirror"; exit 1; }

# The rewrite runs in a throwaway clone, so refs/original there is a backup of nothing that matters and the
# local repo is never touched. --tree-filter checks each commit out; 115 small commits take seconds.
cat > "$WORK/../scrub.sh" <<EOF
#!/usr/bin/env bash
grep -rIlZ $GREP_ARGS --exclude-dir=.git . 2>/dev/null | xargs -0 -r sed -i $SED_ARGS
exit 0
EOF
( cd "$WORK" && FILTER_BRANCH_SQUELCH_WARNING=1 git filter-branch -f \
    --tree-filter "bash '$WORK/../scrub.sh'" -- "$BRANCH" ) > "$WORK/../filter.log" 2>&1 \
  || { echo "  [FAIL] rewrite failed:"; tail -5 "$WORK/../filter.log"; exit 1; }

HITS=$( cd "$WORK" && git grep -I $GREP_ARGS $(git rev-list "$BRANCH") 2>/dev/null | wc -l )
if [ "$HITS" != "0" ]; then
  echo "  [FAIL] $HITS matches survive on $BRANCH's ancestry -- refusing to push. First ones:"
  ( cd "$WORK" && git grep -In $GREP_ARGS "$(git rev-parse "$BRANCH")" 2>/dev/null | head -5 )
  exit 1
fi
echo "  rewritten: $(git -C "$WORK" rev-list --count "$BRANCH") commits, zero matches on the whole ancestry"
echo "  what changed at the tip:"
( cd "$WORK" && git diff --stat "$BRANCH" refs/original/refs/heads/"$BRANCH" 2>/dev/null | tail -8 ) \
  | sed 's/^/    /'

git -C "$WORK" remote add mirror "$URL" 2>/dev/null
git -C "$WORK" config 'credential.https://github.com.helper' \
  '!f(){ test -f "$HOME/.github-token" && { echo username=buckleyconor; echo "password=$(cat "$HOME/.github-token")"; }; }; f'
GIT_TERMINAL_PROMPT=0 git -C "$WORK" push -f mirror "$BRANCH" 2>&1 | tail -3

LOCAL=$(git -C "$REPO" rev-parse --short "$BRANCH")
MIRROR=$(git -C "$WORK" rev-parse --short "$BRANCH")
echo
echo "  origin  $BRANCH: $LOCAL   (literal history, internal remotes)"
echo "  mirror  $BRANCH: $MIRROR   (scrubbed; different SHAs by design, not a merge target)"
echo "  Same content, different hashes: do not merge between them. Re-run this script to resync."
rm -rf "$(dirname "$WORK")"
