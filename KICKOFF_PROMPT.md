Read CLAUDE.md, TASKS.md and docs/progress_report.tex. Then work through TASKS.md in order, starting at T0 and stopping after T8.

For each task:
- make the change
- run pytest
- mark the task done in TASKS.md
- log what you ran and the exact numbers in DEVLOG.md
- commit with a message like "T4: Viterbi decoder over augmented states"

Rules that matter most:
- Never write a number you did not get from a run in this repo. Use "pending" instead.
- Tune only on the validation split. Do not touch test_chat or test_sum.
- Do not modify Stage 1, Stage 2 or the alignment code.
- If the T1 data audit contradicts the "Known data facts" section of CLAUDE.md, stop and tell me before writing the router.

When you finish T8, give me a short summary: the ablation table, which success criteria were met, and anything that surprised you.
