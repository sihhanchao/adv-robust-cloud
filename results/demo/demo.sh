#!/usr/bin/env bash
# Part C demo for the 1.5-minute recording.
# Usage (from anywhere on the Mac):
#   API=http://<api-e2-2 external IP>:8080 bash results/demo/demo.sh
# Add SHOW_PICTURE=1 to pop up the clean + perturbation = adversarial picture first
# (off by default: the picture is on its own slide before the demo).
# Press Enter to move to the next step, so you control the pace while recording.

set -u
API="${API:?set API=http://<external IP>:8080 first}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG="$HERE/raw"
CLASSES=(airplane automobile bird cat deer dog frog horse ship truck)

B=$'\e[1m'; G=$'\e[32m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'

ask() {  # ask <step title> <file> <query> <expected label>
  local title="$1" file="$2" query="$3" expect="$4"
  printf "\n${B}%s${N}\n" "$title"
  printf "${D}POST /predict?%s   file=%s${N}\n" "$query" "$(basename "$file")"
  local out
  out=$(curl -s -F "file=@$file" "$API/predict?$query")
  python3 - "$out" "$expect" <<'PY'
import json, sys
classes = "airplane automobile bird cat deer dog frog horse ship truck".split()
r = json.loads(sys.argv[1]); expect = sys.argv[2]
name = classes[r["label"]]; conf = max(r["probs"])
ok = name == expect
color = "\033[32m" if ok else "\033[31m"
mark = "correct" if ok else f"WRONG (true: {expect})"
print(f"  -> {color}\033[1m{name}\033[0m  ({conf:.0%})  {color}{mark}\033[0m"
      f"   server time {r['decode_ms'] + r['preprocess_ms'] + r['inference_ms']:.0f} ms")
PY
}

wait_enter() { read -r -p "" _; }

BIG="$HERE/big"
show_img() {  # show_img <file in results/demo/big> ... ; inline images, iTerm2 only
  [ "${TERM_PROGRAM:-}" = "iTerm.app" ] || return 0
  for f in "$@"; do
    printf "\033]1337;File=inline=1;height=7;preserveAspectRatio=1:%s\a  " "$(base64 < "$BIG/$f" | tr -d '\n')"
  done
  printf "\n"
}

clear
printf "${B}Adversarial robustness on a cloud API${N}  ${D}(%s)${N}\n" "$API"
curl -s "$API/health" | python3 -c "import json,sys; h=json.load(sys.stdin); print('  models:', ', '.join(h['models']))"
wait_enter

# Pop-up picture: clean + perturbation = adversarial (Quick Look on macOS).
# Press Esc to close the picture, then Enter in the terminal to continue.
EXPLAIN=$BIG/ex3_automobile_explained.png
if [ "${SHOW_PICTURE:-0}" != 1 ]; then
  :  # picture is shown on the slide instead
elif [ "$(uname)" = Darwin ] && [ -f "$EXPLAIN" ]; then
  qlmanage -p "$EXPLAIN" >/dev/null 2>&1 &
  QL=$!
  wait_enter
  kill "$QL" 2>/dev/null
else
  show_img ex3_automobile_clean.png ex3_automobile_adv_baseline.png
  printf "${D}  left: clean    right: adversarial (eps = 8/255)${N}\n"
  wait_enter
fi

ask "1. Clean image -> baseline" \
    $IMG/ex3_automobile_clean.png        "model=baseline&defense=none"   automobile; wait_enter
ask "2. Adversarial image -> baseline" \
    $IMG/ex3_automobile_adv_baseline.png "model=baseline&defense=none"   automobile; wait_enter
ask "3. Same adversarial image -> baseline + JPEG q50" \
    $IMG/ex3_automobile_adv_baseline.png "model=baseline&defense=jpeg50" automobile; wait_enter
ask "4. Adaptive (BPDA) attack on JPEG -> baseline + JPEG q50" \
    $IMG/ex3_automobile_adv_jpeg_bpda.png "model=baseline&defense=jpeg50" automobile; wait_enter
ask "5. Attack crafted against fast_at -> fast_at" \
    $IMG/ex3_automobile_adv_fast_at.png  "model=fast_at&defense=none"    automobile; wait_enter

ask "6a. Randomized smoothing, N = 1" \
    $IMG/ex3_automobile_clean.png "model=gaussian&defense=none&n=1"  automobile
ask "6b. Randomized smoothing, N = 10" \
    $IMG/ex3_automobile_clean.png "model=gaussian&defense=none&n=10" automobile; wait_enter

printf "\n${B}7. Rate limit: 40 requests at once from one IP${N}\n"
( for i in $(seq 40); do
    curl -s -o /dev/null -w "%{http_code}\n" -F "file=@$IMG/ex3_automobile_clean.png" \
      "$API/predict?model=baseline&defense=none" &
  done; wait ) | sort | uniq -c | while read -r count code; do
    case "$code" in
      200) printf "  ${G}%3s x 200 OK${N}\n" "$count" ;;
      429) printf "  ${R}%3s x 429 Too Many Requests${N}\n" "$count" ;;
      *)   printf "  ${D}%3s x %s (other / connection error)${N}\n" "$count" "$code" ;;
    esac
  done
printf "\n${D}done${N}\n"
