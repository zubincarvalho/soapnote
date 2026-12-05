DEMO PROMPTS

Start the demo:   .venv/bin/python web/app.py     then open http://127.0.0.1:8000
Each file lists the form fields. Paste the text between the ----- lines into the matching
box. After Generate, open "Routing" under the note to see each utterance's section.

What each scenario showed when run through the demo on 2026-12-04, routing per utterance:

  01 Hypothetical acute visit, full history, exam and plan, all fields filled
     Greedy  S S S S S S S S S S
     Viterbi S S S S S S S S S S
     Vote    S S S S S S S S S S
     Use it to show full note generation from the form. Every router keeps it in S,
     because a whole mixed visit looks like the mostly-S training data.

  02 Hypothetical labs and exam review, notes only
     Greedy  S S S S S
     Viterbi O O O O O
     Vote    O O O O O
     Greedy sends it to S. The structured router pools the evidence across the whole
     conversation and routes it to O, the correct section.

  03 Real MTS-Dialog validation dialogue 99, gold section A, notes only
     Greedy  S S S S S S S
     Viterbi A A A A A A A
     Vote    A A A A A A A
     Matches the gold label. On the validation run, greedy routed 0 of its 5 labeled
     utterances correctly and the structured router 5 of 5.

Things to know while presenting:
- Note text comes from the form fields: Subjective from the encounter notes, Objective
  from Vitals and labs, Assessment and Plan from the full encounter. The router decides
  the Routing panel, not the note text. With Vitals empty, Objective is left empty.
- Filling the other fields adds extra lines, such as "presents with ..." and "Vitals and
  labs: ...", which the router also sees. For scenarios 02 and 03, leave them empty to
  reproduce the routing above.
- FLAN-T5 sometimes gets pronouns wrong, for example "He" for a female patient. That is
  generator output, not something the router controls.
- Each generation takes about 20 seconds while the test-set runs share the GPU, and a
  few seconds once they finish.
