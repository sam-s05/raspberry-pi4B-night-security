#!/usr/bin/env bash
# Sync the project code from the laptop to the Pi (~/night_security).
# Never copies the venv, model, media, secrets or runtime state.
set -euo pipefail
cd "$(dirname "$0")"

# Windows editors can save CRLF line endings, which break scripts on the Pi.
# Convert them to LF before uploading and say which files were fixed.
fixed=0
while IFS= read -r -d '' f; do
  # -U: binary mode, otherwise Git Bash's grep hides the \r on Windows
  if grep -qU $'\r' "$f"; then
    sed -i 's/\r$//' "$f"
    echo "fixed CRLF -> LF: ${f#./}"
    fixed=$((fixed + 1))
  fi
done < <(find . \( -name .git -o -name .venv -o -name media -o -name '*_ncnn_model' -o -name __pycache__ \) -prune \
              -o -type f \( -name '*.py' -o -name '*.sh' -o -name '*.service' -o -name '*.html' -o -name '*.js' -o -name '*.css' \) -print0)
[ "$fixed" -eq 0 ] && echo "line endings OK (all LF)"

tar czf - \
  --exclude=.git \
  --exclude=AGENTS.md \
  --exclude=CLAUDE.md \
  --exclude=.venv \
  --exclude=media \
  --exclude=.env \
  --exclude=state.json \
  --exclude='*_ncnn_model' \
  --exclude='*.pt' \
  --exclude=__pycache__ \
  --exclude='app.log*' \
  . | ssh pi "mkdir -p ~/night_security && cd ~/night_security && tar xzf -"

echo "Deployed to pi:~/night_security"
