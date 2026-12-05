#!/bin/zsh
# T11: one evaluation on the MEDIQA test sets, test_chat and test_sum.
# Configs are fixed from validation before any test data is seen:
#   TF-IDF greedy as the baseline, full Viterbi at alpha 0.5 and mu 2.0, and the
#   dialogue vote at alpha 0.5, the TF-IDF best from the T6 sweep.
# Guarded so it cannot run by accident: FINAL_TEST_GO=1 zsh scripts/run_final_test.sh [split ...]
# With no split given it runs test_chat then test_sum.
set -e
if [[ "$FINAL_TEST_GO" != "1" ]]; then
  echo "Refusing to touch the test sets. Run with FINAL_TEST_GO=1 once Zubin says go."
  exit 1
fi
cd "$(dirname "$0")/.."
run() {  # split search [extra args]
  local split=$1 search=$2; shift 2
  echo "=== $split tfidf $search start $(date)"
  .venv/bin/python scripts/run_pipeline.py --model tfidf --search $search --split $split "$@" 2>&1 | grep -v Warning
  .venv/bin/python scripts/evaluate.py --predictions results/pipeline/${split}_tfidf_${search}_predictions.json --split $split 2>&1 | grep -v Warning
  echo "=== $split tfidf $search done $(date)"
}
splits=("$@")
(( ${#splits} )) || splits=(test_chat test_sum)
for split in $splits; do
  run $split vote --alpha 0.5
  run $split greedy
  run $split viterbi --alpha 0.5 --mu 2.0
done
echo "=== ALL DONE $(date)"
