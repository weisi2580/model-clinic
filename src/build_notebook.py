"""Build the learner notebook (and an optional filled-in sample) for Model Clinic.

Usage:  python build_notebook.py                      -> notebooks/Model_Clinic.ipynb
        python build_notebook.py --sample answers.json -> notebooks/Model_Clinic_Sample_Credit_Default.ipynb
"""
import json
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
HELPERS = (ROOT / "src" / "clinic_helpers.py").read_text()

cells = []


def md(text, key=None):
    c = nbf.v4.new_markdown_cell(text.strip("\n"))
    c.metadata["clinic_key"] = key
    cells.append(c)


def code(text, form=False):
    c = nbf.v4.new_code_cell(text.strip("\n"))
    if form:
        c.metadata["cellView"] = "form"
    cells.append(c)


ANSWER = "*Your answer:*  \n"

# ---------------------------------------------------------------------------
md("""
# Model Clinic: Diagnosing and Improving Machine Learning Models

In this workshop your group runs a **model clinic**. Each "patient" is a trained machine learning model with something wrong. Your group's job is to **find the evidence, name the most likely cause, test one treatment at a time, and make a decision you can defend.**

**Before you start**

1. **Save your own copy:** *File → Save a copy in Drive*. Changes to the original will not be saved.
2. **Run the Setup cell** below, then the *Choose your scenario* cell. (*Runtime → Run all* also works.)
3. **Cells with a title** are tools. Run them with the ▶ button or **Ctrl/Cmd + Enter**. You do not need to read the setup code.
4. **Write in the Clinic Log cells.** Double-click a Clinic Log cell to edit it. Your group submits the Recorder's copy.

**AI in this workshop: evidence first.** Do not ask Gemini or any other AI tool to interpret a model until your group has written its own diagnosis for that case. You may ask AI to explain a Python error message at any time; note it in the AI Use Note at the end. In Part 4 you will ask Gemini for a second opinion and check it against your evidence.

| Part | What you do | Time |
|---|---|---|
| 1 | Practice patient (your instructor leads) | 15 min |
| 2 | Case 1: "Too good to be true" | 30 min |
| 3 | Case 2: "High accuracy, missed cases" | 35 min |
| 4 | AI second opinion | 15 min |
| 5 | Debrief and exit ticket | 15 min |
""")

code("#@title ⚙️ Setup: run this first (you do not need to read this code)\n" + HELPERS
     + '\nprint("Setup complete. Now run the next cell to choose your scenario.")', form=True)

code('''
#@title ① Choose your scenario, then run this cell
SCENARIO = "Customer churn"  #@param ["Customer churn", "Credit default", "Insurance claim fraud"]
GROUP_NAME = ""  #@param {type:"string"}
print(f"Scenario: {SCENARIO} | Group: {GROUP_NAME or '(add your group name)'}")
''', form=True)

md("""
**Group roles** (switch roles between Case 1 and Case 2)

- **Driver** runs the cells and shares the screen.
- **Recorder** writes in the Clinic Log.
- **Skeptic** asks "What is our evidence?" before the group accepts a claim.
- **Reporter** shares the group's conclusion in the debrief. (In a group of three, the Recorder also reports.)
""")

md("""
## The diagnosis cycle

| Step | Question | Tools |
|---|---|---|
| 1. Symptom | What looks wrong? Quote the numbers. | `report_card` |
| 2. Hypotheses | What could cause it? Name **at least two** possibilities. | Common causes below |
| 3. Evidence | If each cause were true, what would we expect to see? What do we see? | `learning_curve`, `confusion`, `feature_importance`, `data_dictionary`, `peek` |
| 4. Experiment | Change **one thing**. Did it help on the measure that matters? | `run_experiment`, `experiment_history` |
| 5. Decision | Keep it, reject it, or investigate further? What do we give up? | `final_test` (once) |

**Common causes (reference card)**

| Cause | What it means | Typical evidence |
|---|---|---|
| Overfitting | The model memorizes the training data and performs poorly on new data. | Training score far above validation; gap shrinks with a simpler model or more data. |
| Underfitting | The model is too simple to capture the pattern. | Training and validation scores are both low and close together. |
| Data leakage | A feature contains information that would not be available when the prediction is made. | Scores that seem too good; one feature does almost all the work; it only makes sense after the outcome. |
| Class imbalance + the wrong metric | One class is rare, so accuracy looks high even when the model misses most rare cases. | Accuracy close to the share of the majority class; low recall on the rare class. |

**Tools**

| Call | What it shows |
|---|---|
| `report_card(case)` | Accuracy, precision, recall, F1 on training vs. validation |
| `learning_curve(case, metric="accuracy")` | How scores change as the training set grows |
| `confusion(case)` | Caught, missed, and false-alarm counts |
| `feature_importance(case)` | Which columns the model relies on |
| `data_dictionary(case)` / `peek(case)` | What each column means / sample rows and class balance |
| `run_experiment(case, change, value)` | Change one thing (`"drop_feature"`, `"max_depth"`, `"class_weight"`, `"threshold"`) and compare with the original |
| `final_test(case, change, value)` | Score your chosen version once on the locked test set |
""")

# ---------------------------------------------------------------------------
md("""
## Part 1 · Practice patient (instructor-led, about 15 minutes)

Follow along in your own copy while your instructor thinks aloud. Watch **how** your instructor moves through each step of the diagnosis cycle.
""")
code("case0 = open_case(0)")
code("report_card(case0)")
code("learning_curve(case0)")
code('run_experiment(case0, "max_depth", 4)')
code('run_experiment(case0, "max_depth", 6)')
md("""
### Worked Clinic Log: Practice patient

*Your instructor completes steps 1–4 with you. Your group completes step 5.*

1. **Symptom.** Training accuracy is 1.00, but validation accuracy is much lower (see the report card). The model is perfect on data it has seen and much weaker on new data.
2. **Hypotheses.** (a) Overfitting: an unlimited-depth tree memorizes the training rows. (b) Leakage: unlikely, because leakage usually makes *validation* look too good as well. (c) Underfitting: ruled out, because training accuracy is perfect.
3. **Evidence.** In the learning curve, the training line stays at 1.00 at every size while validation stays well below it. That is the signature of high variance (overfitting).
4. **Experiment.** Limit the tree depth (one change). With `max_depth` 4 or 6, the training score drops and the gap narrows. Validation accuracy stays about the same or improves slightly, depending on the scenario.
5. **Decision (your group).** Which depth would you keep, and why? What does the learning curve suggest about collecting more data?
""", key="log0")
md(ANSWER, key="log0_answer")

# ---------------------------------------------------------------------------
md("""
## Part 2 · Case 1: "Too good to be true" (about 30 minutes)

Run `open_case(1)` to read the case brief. Use the diagnosis cycle. Choose your own tools and order; you do not need to run every cell below.
""")
code("case1 = open_case(1)")
code("report_card(case1)")
code("data_dictionary(case1)")
code("feature_importance(case1)")
code("learning_curve(case1)")
code('# Test a hypothesis: change ONE thing. Example:\n# run_experiment(case1, "drop_feature", "column_name")\n')
code('#@title Stuck? Choose a hint level (1 = nudge, 2 = where to look, 3 = what to try) and run\nlevel = 1  #@param [1, 2, 3]\nhint(1, level)', form=True)
md("""
### Clinic Log: Case 1

1. **Symptom.** What looks wrong or suspicious? Quote at least two numbers.

2. **Hypotheses.** List at least two possible causes.

3. **Evidence.** For each hypothesis: what would you expect to see if it were true, and what did you actually see?

| Hypothesis | If true, we would expect… | What we saw (output + numbers) | Supported? |
|---|---|---|---|
| | | | |
| | | | |

4. **Test.** What one change did you run, and what happened?

5. **Conclusion.** What is the most likely cause, and why did you rule out the others? **Should the model be deployed on Monday?** Write the one-sentence message you would send the manager.
""", key="log1")
md(ANSWER, key="log1_answer")

# ---------------------------------------------------------------------------
md("""
## Part 3 · Case 2: "High accuracy, missed cases" (about 35 minutes)

This is the central case. Diagnose the model, then **run at least two experiments** and choose a version based on what a missed case and a false alarm each mean in your scenario. More than one version can be defended. Back your choice with evidence.
""")
code("case2 = open_case(2)")
code("peek(case2)")
code("report_card(case2)")
code("confusion(case2)")
code('# Experiments: change ONE thing each time. Examples:\n# run_experiment(case2, "class_weight", "balanced")\n# run_experiment(case2, "threshold", 0.2)\n')
code("experiment_history(case2)")
code('#@title Stuck? Choose a hint level and run\nlevel = 1  #@param [1, 2, 3]\nhint(2, level)', form=True)
md("""
### Clinic Log: Case 2

**A. Diagnosis.** What is wrong with this model, and what is your evidence? Explain why the accuracy number is misleading here.

**B. Experiment record.** One row per experiment.

| # | Change (one only) | Why it might help | Result on the measure that matters | Keep? |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |

**C. Decision.** Which version do you recommend? Justify it with what a missed case and a false alarm each mean in this scenario, and **who is affected** by each.

**D. Trade-off.** What do you give up with this choice?
""", key="log2")
md(ANSWER, key="log2_answer")
md("""
**E. Final check.** Run `final_test` **once** with your chosen change. Then record the result: does the test set agree with your validation results?
""")
code('# Example: final_test(case2, "threshold", 0.2)\n')
md(ANSWER, key="log2_final")

# ---------------------------------------------------------------------------
md("""
## Part 4 · AI second opinion (about 15 minutes)

Your group has now committed to its own diagnosis of Case 2. Next, ask an AI assistant for a second opinion and **check it the same way you checked the model: against evidence.**

1. Open **Gemini** in Colab (the Gemini button or side panel). If Gemini is not available to you, use the saved AI response your instructor provides.
2. Paste the prompt below **exactly as written**, so groups can compare answers.
3. Paste or summarize the AI's answer in the first cell below.
4. Complete the critique.

> **Prepared prompt:** You are reviewing the Case 2 binary classification model in this notebook. Using only the outputs already shown in this notebook, (1) state the most likely problem with the original model, (2) recommend one change, and (3) list the specific numbers from the outputs that support each claim. If something cannot be determined from these outputs, say so.

*The data is synthetic, so no personal information is shared with the AI tool.*
""")
md("**The AI's answer (paste or summarize):**  \n", key="ai_answer")
md("""
### Clinic Log: AI critique

| AI claim | Supported by our evidence? (Yes / No / Can't tell) | Which output and numbers show it? |
|---|---|---|
| | | |
| | | |

1. What did the AI get right? What did it miss, overstate, or claim without evidence? Did it consider what the errors mean in this scenario?

2. Would you change your Case 2 decision? Why or why not?
""", key="log_ai")
md(ANSWER, key="log_ai_answer")

# ---------------------------------------------------------------------------
md("""
## Part 5 · Debrief and individual exit ticket (about 15 minutes)

**Debrief (whole class).** Groups that chose different scenarios compare: Did the same problem look the same in churn, credit, and fraud? Did you choose the same threshold or weighting? Why or why not?

**Exit ticket (on your own, about 5 minutes).** A model predicts which factory machines will fail next week.

- Training accuracy 0.99, validation accuracy 0.81.
- Learning curve: training accuracy stays near 0.99 at every size; validation accuracy rises from 0.70 to 0.81 and is still rising at the largest training size.
- 30% of machines in the data failed.

1. What is the most likely problem? Name the evidence that points to it.
2. What would you do next, and what result would tell you it worked?
3. Next time a model looks great, what will you check first?
""")
md(ANSWER, key="exit")

md("""
## AI Use Note and submission

List **every** use of an AI tool during the workshop (including help with error messages).

| When (Part) | Tool | What we asked | How we used or checked the response |
|---|---|---|---|
| 4 | Gemini in Colab | Prepared prompt (second opinion on Case 2) | |
| | | | |

**Submit:** the Recorder shares this notebook with the instructor (*Share* → add the instructor → *Commenter*), or downloads it (*File → Download → .ipynb*) and uploads it as instructed. Each learner submits their own exit ticket.
""", key="ai_note")

md("""
---
*Model Clinic* by Weisi Liu. Notebook and materials licensed under CC BY 4.0, except where noted. All data is synthetic and generated in this notebook.
""")


def build(answers=None, out=None):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"},
                   "colab": {"provenance": [], "toc_visible": True}}
    out_cells = []
    for c in cells:
        c = nbf.from_dict(json.loads(json.dumps(c)))
        key = c.metadata.pop("clinic_key", None)
        if answers and c.cell_type == "code" and c.source.startswith("#@title ① Choose"):
            c.source = c.source.replace('SCENARIO = "Customer churn"', f'SCENARIO = "{answers["scenario"]}"')
            c.source = c.source.replace('GROUP_NAME = ""', f'GROUP_NAME = "{answers["group"]}"')
        if answers and c.cell_type == "code" and key is None and c.source in answers.get("code", {}):
            c.source = answers["code"][c.source]
        if answers and key in answers.get("md", {}):
            c.source = answers["md"][key]
        out_cells.append(c)
    nb.cells = out_cells
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--sample":
        build(json.loads(Path(sys.argv[2]).read_text()),
              ROOT / "notebooks" / "Model_Clinic_Sample_Credit_Default.ipynb")
    else:
        build(None, ROOT / "notebooks" / "Model_Clinic.ipynb")
