"""Filled-in Clinic Log for the sample learner work (Credit default scenario).
Numbers are copied from the executed notebook outputs; re-run make_sample.sh if the helpers change."""
import json
from pathlib import Path

A = "*Your answer:*  \n"

answers = {
    "scenario": "Credit default",
    "group": "Sample group (instructor-made example)",
    "code": {
        '# Test a hypothesis: change ONE thing. Example:\n# run_experiment(case1, "drop_feature", "column_name")':
            'run_experiment(case1, "drop_feature", "collections_contacts")',
        '# Experiments: change ONE thing each time. Examples:\n# run_experiment(case2, "class_weight", "balanced")\n# run_experiment(case2, "threshold", 0.2)':
            'run_experiment(case2, "class_weight", "balanced", note="reweight the rare class")\n'
            'run_experiment(case2, "threshold", 0.3, note="flag more applicants")\n'
            'run_experiment(case2, "threshold", 0.15, note="flag even more")\n'
            'run_experiment(case2, "threshold", 0.1, note="check whether going lower is worth it")',
        '# Example: final_test(case2, "threshold", 0.2)':
            'final_test(case2, "threshold", 0.15)',
    },
    "md": {
        "log0_answer": A + (
            "Keep `max_depth = 6`. It cut the training–validation gap from +0.22 to about +0.11 "
            "(train 0.898, validation 0.789) and slightly raised validation recall (0.667 → 0.733). "
            "Depth 4 gives the same validation accuracy but lower recall. "
            "In the learning curve, validation accuracy rose from 0.67 to 0.78 and is still rising, "
            "so more data would probably help too."),
        "log1_answer": A + """1. **Symptom.** Validation accuracy is 0.981 and recall is 0.928. Predicting loan default a year ahead is hard, so scores this close to perfect are suspicious. Training (0.994) and validation (0.981) are also almost equal.

2. **Hypotheses.** (a) Data leakage: a column reveals the outcome. (b) The problem is truly easy. (c) Overfitting.

3. **Evidence.**

| Hypothesis | If true, we would expect… | What we saw | Supported? |
|---|---|---|---|
| Leakage | One column dominates; it is only known after the outcome | `collections_contacts` has importance 0.82; the next column has 0.04. Collections only contacts borrowers who have already missed payments. | Yes |
| Truly easy | Several sensible columns share the work | The sensible columns each have 0.04 or less | No |
| Overfitting | Training far above validation | Gap is only +0.01; learning curve is flat at 0.98 from 240 rows | No |

4. **Test.** We dropped `collections_contacts` (one change). Validation accuracy fell 0.981 → 0.811 and recall fell 0.928 → 0.289. Almost all of the "skill" came from that one column.

5. **Conclusion.** Target leakage. No applicant has had a collections contact at the time they apply, so the model would lose most of its accuracy in real use. Do not deploy on Monday. **Message to the manager:** "The 98% score comes from a column we only see after a borrower defaults. Without it, the model catches only about 29% of defaulters, so we need to rebuild it with information available at application time." """,
        "log2_answer": A + """**A. Diagnosis.** Only 5.0% of applicants default, so a model that approves everyone would already score about 95% accuracy. Our model's 0.962 accuracy hides the real problem: it caught only 20 of 60 defaulters. Training and validation scores are close (0.964 vs 0.962), which rules out overfitting. The likely cause is **class imbalance judged with the wrong metric**, made worse by a default threshold of 0.5 that flags very few applicants (2.2%).

**B. Experiment record.**

| # | Change (one only) | Why it might help | Result (validation: missed / false alarms) | Keep? |
|---|---|---|---|---|
| 1 | `class_weight = "balanced"` | Makes missed defaulters count more during training | Missed 40 → 13, but false alarms 6 → 142 (precision 0.25) | No: too many good applicants flagged |
| 2 | `threshold = 0.3` | Flags more applicants without retraining | Missed 31, false alarms 15 | Better, but still misses half |
| 3 | `threshold = 0.15` | Flags still more | **Missed 20, false alarms 48** (recall 0.67, precision 0.45) | **Yes** |
| 4 | `threshold = 0.1` | Check whether going lower is worth it | Missed 17, false alarms 87 | No: 3 more defaulters caught for 39 more false alarms |

**C. Decision.** Use the original model with **threshold 0.15**, which catches twice as many defaulters as the original (40 instead of 20 of 60). A missed defaulter costs the lender most of a loan, but a false alarm denies credit to a qualified person. Lowering the threshold to 0.1 would catch only 3 more defaulters while flagging 39 more good applicants, so we stopped at 0.15. Because about 48 of 1,140 repayers are still flagged, we recommend that a **human reviewer** checks flagged applications before any denial.

**D. Trade-off.** We give up precision (0.77 → 0.45) and a little accuracy (0.962 → 0.943) to catch twice as many defaulters. If wrongly denying credit is the bigger harm for this lender, a higher threshold such as 0.3 would be easier to defend.""",
        "log2_final": A + (
            "On the test set, threshold 0.15 missed 15 of 60 defaulters and raised 51 false alarms (recall 0.750). "
            "These results are close to validation (20 missed, 48 false alarms), so the improvement holds on new data. "
            "We ran the test once and did not change the threshold afterward."),
        "ai_answer": "**The AI's answer (paste or summarize):**  \n"
                     "*[In development: this section will show a real Gemini response to the prepared prompt, "
                     "followed by the group's critique.]*",
        "log_ai_answer": A + "*[In development: see note above.]*",
        "exit": A + (
            "1. Overfitting, because training accuracy stays at 0.99 while validation is only 0.81. "
            "Leakage is unlikely since 0.81 is a realistic score, and with 30% failures the classes are fairly balanced.\n"
            "2. Since validation is still rising, I would add training data or limit the tree depth. "
            "If the gap narrows and validation improves, the change worked.\n"
            "3. I will check what the model relies on and whether each top feature would be known at prediction time."),
    },
}

Path(__file__).with_name("sample_answers.json").write_text(json.dumps(answers, indent=1))
print("ok")
