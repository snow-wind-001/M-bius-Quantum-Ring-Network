#!/usr/bin/env bash
# Pick the available master when building a standalone article archive.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )) && [[ ! -f paper.tex ]]; then
    if [[ -f journal.tex ]]; then set -- journal; else set -- blind; fi
fi
dest=$(mktemp -d)
trap 'rm -rf "$dest"' EXIT
run_latex() {
    pdflatex -file-line-error -interaction=nonstopmode -halt-on-error \
        -output-directory="$dest" "$1.tex" >"$dest/pass.txt" || {
        tail -48 "$dest/pass.txt"; exit 1
    }
}
publish() {
    local name=${1##*/}
    grep -E 'Warning|Overfull|Output written' "$dest/$name.log" || true
    if grep -Eq 'undefined references|undefined citations|Citation .*undefined|Overfull|Rerun to get' "$dest/$name.log"; then
        exit 1
    fi
    cp "$dest/$name.pdf" "$1.pdf"
}
article() {
    run_latex "$1"
    ( cd "$dest" && BIBINPUTS="$OLDPWD:" BSTINPUTS="$OLDPWD:" bibtex "$1" ) >"$dest/bib.txt" || {
        cat "$dest/bib.txt"; exit 1
    }
    grep -E 'Warning|Error' "$dest/bib.txt" || true
    run_latex "$1"
    run_latex "$1"
    if grep -q 'Rerun to get' "$dest/$1.log"; then run_latex "$1"; fi
    publish "$1"
}
journal_assets() {
    for fig in network cell admission; do
        run_latex "figures/$fig"
        publish "figures/$fig"
    done
    run_latex journal/caption-sheet
    run_latex journal/caption-sheet
    publish journal/caption-sheet
}
case "${1:-paper}" in
    paper) article paper ;;
    blind) journal_assets; article journal-blind ;;
    journal|all)
        journal_assets
        run_latex journal/title-page
        run_latex journal/title-page
        publish journal/title-page
        article journal
        article journal-blind
        if [[ $1 == all ]]; then article paper; fi ;;
    *) echo "Usage: bash build.sh [paper|journal|blind|all]" >&2; exit 2 ;;
esac
