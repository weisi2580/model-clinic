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
            "The learning curve's validation line rose from 0.67 to 0.78 as training rows grew from 54 to 540 and has not "
            "flattened, so collecting more data would probably help too."),
        "log1_answer": A + """1. **Symptom.** Validation accuracy 0.981, precision 0.988, recall 0.928. Predicting loan default a year ahead is hard, so near-perfect scores are suspicious. Training (0.994) and validation (0.981) are almost equal, so the two sets agree.

2. **Hypotheses.** (a) Data leakage: a column reveals the outcome. (b) The problem is truly easy. (c) Overfitting.

3. **Evidence.**

| Hypothesis | If true, we would expect… | What we saw | Supported? |
|---|---|---|---|
| Leakage | One column dominates; it is only known after the outcome | `collections_contacts` has importance 0.82; the next column has 0.04. Collections only contacts borrowers who have already missed payments. | Yes |
| Truly easy | Several sensible columns share the work | Income, debt-to-income, and late payments together have less than 0.10 importance | No |
| Overfitting | Training far above validation | Gap is only +0.01; learning curve is flat at 0.98 from 240 rows | No |

4. **Test.** We dropped `collections_contacts` (one change). Validation accuracy fell 0.981 → 0.811 and recall fell 0.928 → 0.289. Almost all of the "skill" came from that one column.

5. **Conclusion.** Target leakage. When a loan application arrives, the applicant has had no collections contacts yet, so the model would lose most of its accuracy in real use. Do not deploy on Monday. **Message to the manager:** "The 98% score depends on a column we only have after a borrower defaults; without it the model catches about 29% of defaulters, so we need to rebuild it using only information available at application time." """,
        "log2_answer": A + """**A. Diagnosis.** Only 5.0% of applicants default, so a model that approves everyone would already score about 95% accuracy. Our model's 0.962 validation accuracy hides the real problem: it caught only 20 of 60 defaulters (recall 0.33). The training and validation scores are close (0.964 vs 0.962), which rules out overfitting. The likely cause is **class imbalance judged with the wrong metric**, combined with a default threshold of 0.5 that rarely flags anyone (2.2% flagged).

**B. Experiment record.**

| # | Change (one only) | Why it might help | Result (validation: missed / false alarms) | Keep? |
|---|---|---|---|---|
| 1 | `class_weight = "balanced"` | Makes missed defaulters count more during training | Missed 40 → 13, but false alarms 6 → 142 (precision 0.25) | No: too many good applicants flagged |
| 2 | `threshold = 0.3` | Flags more applicants without retraining | Missed 31, false alarms 15 | Better, but still misses half |
| 3 | `threshold = 0.15` | Flags still more | **Missed 20, false alarms 48** (recall 0.67, precision 0.45) | **Yes** |
| 4 | `threshold = 0.1` | Check whether going lower is worth it | Missed 17, false alarms 87 | No: 3 more defaulters caught for 39 more false alarms |

**C. Decision.** Use the original model with **threshold 0.15**. It catches twice as many defaulters as the original (40 instead of 20 of 60). A missed defaulter means the lender loses most of a loan, so catching more of them matters. A false alarm, though, means a qualified person is denied credit. Going from 0.15 to 0.1 would catch only 3 more defaulters while flagging 39 more good applicants, so we stopped at 0.15. Because 48 of 1,140 repayers are still flagged, we recommend that flagged applications go to a **human reviewer** before any decision to deny.

**D. Trade-off.** We accept lower precision (0.77 → 0.45) and slightly lower accuracy (0.962 → 0.943) to catch twice as many defaulters. If the lender decided that wrongly denying credit is the bigger harm, a higher threshold such as 0.3 would be easier to defend.""",
        "log2_final": A + (
            "Test set (1,200 rows), threshold 0.15: accuracy 0.945, precision 0.469, recall 0.750; 15 of 60 defaulters missed "
            "and 51 false alarms. On validation we had recall 0.667, 20 missed, and 48 false alarms, so the test set agrees: "
            "the improvement holds on new data. We ran the test once and did not change the threshold afterward."),
        "ai_answer": "**The AI's answer (paste or summarize):**  \n"
                     "*[In development: this sample will include a real Gemini in Colab response, captured with the prepared prompt, "
                     "and the group's critique of it.]*",
        "log_ai_answer": A + "*[In development: see note above.]*",
        "exit": A + (
            "1. Overfitting (high variance). Training accuracy stays at 0.99 while validation is 0.81, and the gap is large. "
            "A validation score of 0.81 is realistic, which makes leakage unlikely, and with 30% failures the classes are fairly balanced.\n"
            "2. Add training data, since validation is still rising, or reduce model complexity (for example, limit tree depth). "
            "It worked if the gap narrows and validation accuracy and recall on failures rise.\n"
            "3. I will check what the model relies on and whether each top feature would be known at prediction time."),
    },
}

Path(__file__).with_name("sample_answers.json").write_text(json.dumps(answers, indent=1))
print("ok")
