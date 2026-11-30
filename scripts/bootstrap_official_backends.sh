#!/usr/bin/env bash
set -euo pipefail

REPOS_DIR="${1:-./external_repos}"
mkdir -p "$REPOS_DIR"

clone_if_missing() {
  local url="$1"
  local dest="$2"
  if [ ! -d "$dest/.git" ]; then
    git clone --depth 1 "$url" "$dest"
  else
    echo "[skip] $dest already exists"
  fi
}

clone_if_missing https://github.com/mims-harvard/GNNDelete.git "$REPOS_DIR/GNNDelete"
clone_if_missing https://github.com/MinChen00/Graph-Unlearning.git "$REPOS_DIR/Graph-Unlearning"
clone_if_missing https://github.com/yushundong/IDEA.git "$REPOS_DIR/IDEA"
clone_if_missing https://github.com/Aliezzz/AGU.git "$REPOS_DIR/AGU"

echo
echo "Repository checkout completed."
echo "Create one environment per backend, then install the official repo requirements."
echo
echo "Suggested env names:"
echo "  conda create -n xgu-gnndelete python=3.10 -y"
echo "  conda create -n xgu-grapheraser python=3.6.10 -y"
echo "  conda create -n xgu-idea python=3.10 -y"
echo "  conda create -n xgu-agu python=3.10 -y"
echo
echo "Then install each repo's own requirements inside its env."
