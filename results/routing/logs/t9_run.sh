#!/bin/zsh
# T9: full generation and evaluation on validation for every router and both classifiers.
# Each classifier's viterbi and vote use its own best settings from the T6 sweep.
cd ~/soapnotegenerator
run() {  # model search [extra args]
  local model=$1 search=$2; shift 2
  echo "=== $model $search start $(date)"
  .venv/bin/python scripts/run_pipeline.py --model $model --search $search --split validation "$@" 2>&1 | grep -v Warning
  .venv/bin/python scripts/evaluate.py --predictions results/pipeline/validation_${model}_${search}_predictions.json --split validation 2>&1 | grep -v Warning
  echo "=== $model $search done $(date)"
}
run tfidf viterbi --alpha 0.5 --mu 2.0
run tfidf vote --alpha 0.5
run tfidf greedy
run biobert viterbi --alpha 0.75 --mu 2.0
run biobert vote --alpha 0.75
run biobert greedy
run tfidf beam
run biobert beam
echo "=== ALL DONE $(date)"
