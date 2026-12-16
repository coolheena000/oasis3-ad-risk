#!/bin/bash
# Download OASIS3 T1w scans, several at a time, in ONE terminal.
# Safe to stop (Ctrl+C) and re-run: finished sessions are skipped.
#
# Usage: ./download_parallel.sh [workers]      (default 4)

PROJECT="$(cd "$(dirname "$0")" && pwd)"
export DIR="$PROJECT/mri_all"
IDS="$PROJECT/download_subset_ids.csv"
WORKERS="${1:-4}"
export NITRC_USER="henaparween"
export LOG="$PROJECT/download_log.txt"
export COOKIE="$PROJECT/.nitrc_cookie.txt"

mkdir -p "$DIR"
read -s -p "NITRC IR password: " PASS; echo
if ! curl -f -k -s -u "$NITRC_USER:$PASS" --cookie-jar "$COOKIE" \
     "https://www.nitrc.org/ir/data/JSESSION" > /dev/null; then
    echo "Login failed - wrong password?"; rm -f "$COOKIE"; exit 1
fi
unset PASS
chmod 600 "$COOKIE"
echo "Logged in. Downloading with $WORKERS workers. Progress also goes to download_log.txt"

dl_one() {
    id="$1"; sub="${id%%_*}"; out="$DIR/$id"
    # skip if already complete
    if [ -d "$out" ] && [ ! -d "$out/scans" ] && [ -n "$(find "$out" -name '*.nii.gz' | head -1)" ]; then
        return 0
    fi
    rm -rf "$out" "$out.zip"
    url="https://www.nitrc.org/ir/data/archive/projects/OASIS3/subjects/$sub/experiments/$id/scans/T1w/files?format=zip"
    curl -s -k --retry 3 --cookie "$COOKIE" -o "$out.zip" "$url"
    if zip -Tq "$out.zip" > /dev/null 2>&1; then
        unzip -q -o "$out.zip" -d "$DIR"
        for s in "$out"/scans/*/; do
            [ -d "$s" ] || continue
            name=$(basename "$s" | cut -d- -f1)
            mkdir -p "$out/$name"
            mv "$s"resources/*/files/* "$out/$name/"
        done
        rm -rf "$out/scans"
        echo "$(date +%H:%M:%S) OK   $id" | tee -a "$LOG"
    else
        echo "$(date +%H:%M:%S) FAIL $id (no T1w or server error - re-run later)" | tee -a "$LOG"
    fi
    rm -f "$out.zip"
}
export -f dl_one

tail -n +2 "$IDS" | tr -d '\r' | xargs -P "$WORKERS" -I{} bash -c 'dl_one "$@"' _ {}

done_n=$(ls -d "$DIR"/OAS*/ 2>/dev/null | wc -l | tr -d ' ')
echo "Finished pass. Sessions in mri_all: $done_n / $(($(wc -l < "$IDS") - 1))"
echo "If some FAILED, just run this script again - it only retries what is missing."
curl -s -k --cookie "$COOKIE" -X DELETE "https://www.nitrc.org/ir/data/JSESSION" > /dev/null
rm -f "$COOKIE"
