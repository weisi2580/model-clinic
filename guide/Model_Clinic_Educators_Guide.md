---
title: "Model Clinic: Diagnosing and Improving Machine Learning Models"
subtitle: "Educator's Guide · Working draft, December 6, 2026"
author: "Weisi Liu"
lang: en-US
---

# Title and author

**Model Clinic: Diagnosing and Improving Machine Learning Models**
A two-hour, hands-on workshop for upper-level undergraduates in machine learning or predictive analytics.

Author: Weisi Liu, University of Missouri

**Start here:** [Open the learner notebook in Google Colab](https://colab.research.google.com/github/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic.ipynb) · [View the sample learner work](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb)

# Overview

**The need.** Many machine learning courses teach students how to *build* models. Far fewer teach them how to tell whether a model can be trusted, or what to do when it cannot. Industry work and research, however, involve a lot of diagnosis: a model scores well, or suspiciously well, and someone has to work out why. As AI tools increasingly build models automatically, this judgment matters more, not less. CS2023 lists machine learning evaluation, including "what can go wrong with the evaluation process," as core content (Joint Task Force on Computing Curricula, 2024).

**What learners do.** Groups of 3–4 run a "model clinic" in a prepared Google Colab notebook. Each "patient" is a trained model with a planted problem. Learners:

- read diagnostic evidence (metrics across data splits, learning curves, confusion matrices, feature importance);
- weigh at least two possible causes against that evidence;
- run controlled experiments that change one thing at a time;
- choose a version of the model by weighing what a missed case and a false alarm each mean in context; and
- check an AI assistant's diagnosis against their own evidence.

**Why it matters.** Learners practice a transferable *diagnosis cycle* (Symptom → Hypotheses → Evidence → Experiment → Decision) on the kinds of problems that most often mislead people in practice: overfitting, data leakage, and class imbalance judged with the wrong metric.

# Learners

**Intended learners.** Juniors and seniors in Computer Science, Data Science, or Information Science, taking an introductory machine learning or predictive analytics course. The workshop fits mid-semester, after the supervised learning unit.

**Prior knowledge assumed**

- Training basic classifiers in Python with scikit-learn (logistic regression, decision trees, random forests)
- Train/validation/test splits; accuracy, precision, recall, and F1
- Learning curves and confusion matrices have been introduced in class
- Has used Jupyter Notebook or Google Colab (running cells, editing text cells)

**Digital skills assumed.** Signing in to a Google account, copying a file to Google Drive, and sharing a link. Learners do **not** need to write code from scratch. Each diagnostic tool is a one-line call.

**Learner variability to plan for**

- Programming fluency varies widely, especially between CS majors and DS/IS majors.
- Career interests vary (technology, finance, healthcare), so learners choose one of three parallel scenarios.
- Most learners have access to generative AI, including Gemini inside Colab.

**Assumptions.** Learners have the prior knowledge above. A focused, structured practice session can help learners adopt a diagnosis process they can use again. Realistic synthetic data can prompt genuine diagnostic reasoning.

# Setting

- **Delivery:** face-to-face, synchronous, in a classroom or lab.
- **Grouping:** groups of 3–4, each learner on their own laptop, one shared group notebook for the Clinic Log.
- **Facilitators:** the course instructor leads. If available, a teaching assistant circulates to answer questions and troubleshoot. Campus IT can confirm account access before the session.

# Session time and spacing

- **Learner time:** 2 hours in one session (a 2-hour lab, or one long class meeting).
- **Before the session:** a 5-minute access check (open the notebook link, make a copy, run the first two cells).
- **After the session:** facilitator feedback on the Clinic Logs at the next class meeting.
- **Shorter version:** to run in 75 minutes, see *Adaptation notes*.

# Learning objective(s)

By the end of the workshop, learners will be able to:

1. **Analyze** training outputs (metrics across data splits, learning curves, confusion matrices, feature importance) to identify symptoms of model problems and distinguish among possible causes. *(Bloom's: Analyze)*
2. **Evaluate** proposed improvements through controlled experiments and justify a final choice using the application context, including the unequal consequences of different errors. *(Bloom's: Evaluate)*
3. **Critique** an AI assistant's diagnosis by checking each of its claims against the evidence in the notebook. *(Bloom's: Evaluate)*

**How these address the need.** Objectives 1 and 2 are the diagnosis and improvement cycle itself. Objective 3 applies the same evidence standard to AI output, which learners will meet in practice.

# Evidence of learning

Learners produce two things. Neither needs to be graded. Both give the facilitator evidence for feedback.

**1. Group Clinic Log (in the notebook).** Guided prompts after each case:

- *Case 1:* symptom, at least two hypotheses, an evidence table, one test, and a conclusion with a one-sentence message to the manager.
- *Case 2:* diagnosis, an experiment record (at least two experiments), a decision with trade-offs, and a single final test.
- *AI critique:* a claim-by-claim check of Gemini's second opinion.

**2. Individual exit ticket (in the notebook, Part 5).** A new, text-only case (a machine-failure model that is overfitting). Learners name the problem, cite the evidence, and propose a next step with a success check.

**Criteria for judging and giving feedback**

| Criterion (objective) | Meets the objective | Developing | Not yet |
|---|---|---|---|
| **Uses evidence** (1) | Claims cite specific outputs and numbers | Cites outputs but not the numbers that matter | Claims without evidence |
| **Distinguishes causes** (1) | Weighs at least two causes and explains why the others were ruled out | Lists alternatives but does not rule them out | Names one cause only |
| **Controls the experiment** (2) | Changes one thing at a time; compares with the original; uses the test set once | Mostly controlled; some steps unclear | Changes several things at once, or tunes on the test set |
| **Justifies the decision in context** (2) | Weighs what a missed case and a false alarm each mean and who is affected; states the trade-off | Mentions the context but does not connect it to the choice | Chooses by accuracy alone |
| **Critiques AI output** (3) | Checks each AI claim against notebook evidence; notes what the AI missed or assumed | Agrees or disagrees with the AI without checking specific claims | Copies the AI's answer as its own |

**Exit ticket key.** (1) Overfitting: training accuracy stays near 0.99 while validation is 0.81. Leakage is unlikely because validation is not suspiciously high, and the classes are not severely imbalanced (30% failures). (2) Add training data (validation is still rising) or reduce complexity; it worked if the gap narrows and validation improves. (3) Any sound first check, such as feature availability at prediction time, class balance, or the gap between training and validation.

# Technology and preparation

**What learners need**

- A **laptop or Chromebook** with a current web browser and internet access. Phones and tablets are not suitable: the notebook needs a keyboard and a wide screen.
- A **Google account** to run Google Colab (free; nothing to install). The free Colab tier is enough: everything runs on CPU in seconds.
- **Gemini in Colab** for Part 4 (optional but recommended). Availability depends on account type and campus settings. If Gemini is unavailable, use the saved AI response (see *Materials*).

**Tools**

- **Google Colab** (<https://colab.research.google.com>): learners run the prepared notebook, diagnose models, and run experiments.
- **Model Clinic notebook:** [Model_Clinic.ipynb](https://colab.research.google.com/github/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic.ipynb). This is the starting point. It contains the case briefs, the tools, the Clinic Log, the hints, and the AI activity. All data is synthetic and generated inside the notebook, so there are no data files to distribute.

**Facilitator preparation (about 45 minutes, once)**

1. **One week before:** ask campus IT whether student Google accounts can use Colab and Gemini in Colab. Decide on Part 4: live Gemini, or the saved response.
2. Open the notebook link, choose *File → Save a copy in Drive*, and select *Runtime → Run all*. It should finish in about a minute with no errors.
3. Work through one scenario yourself using the **Facilitator key** (Appendix A). The *Credit default* sample is a complete worked example.
4. Share the notebook link with learners (for example, in the LMS) with **Viewer** access. Each learner makes their own copy, so the original stays clean.
5. Prepare a shared board (whiteboard or a shared slide) with three columns, one per scenario, for the debrief.
6. **Optional:** print the diagnosis cycle and the common-causes card (both are in the notebook) for groups who prefer paper.

**Settings and options in the notebook**

- **Scenario dropdown:** *Customer churn*, *Credit default*, or *Insurance claim fraud*. The planted problems are the same in all three, so groups can choose freely.
- **Hiding Gemini:** learners who want to avoid AI suggestions while coding can hide Colab's generative AI features in Colab's settings (*Tools → Settings*; menu labels may change).

**Alternative to Colab.** The notebook also runs in JupyterLab or VS Code with Python 3.10+ and `scikit-learn`, `pandas`, and `matplotlib`. Some screen-reader users prefer this route.

# Materials and resources

**Learner materials** (all inside the notebook)

| Material | Where |
|---|---|
| Workshop overview, AI expectations, group roles | Notebook, top |
| Diagnosis cycle, common-causes card, tool list | Notebook, "The diagnosis cycle" |
| Practice patient with worked Clinic Log (faded) | Part 1 |
| Case 1 and Case 2 briefs, data dictionaries, tools, tiered hints | Parts 2–3 |
| Clinic Log prompts and tables | After each case |
| Prepared Gemini prompt and AI critique table | Part 4 |
| Exit ticket; AI Use Note; submission steps | Part 5 and end |

**Facilitator materials**

| Material | Where |
|---|---|
| This guide, including the criteria table | This document |
| Facilitator key: planted problems, expected evidence, common misconceptions | Appendix A |
| Sample learner work (Credit default) | [Model_Clinic_Sample_Credit_Default.ipynb](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb) |
| Saved AI response for Part 4 | *In development* |
| Source code for the notebook (to modify cases) | `src/` folder in the project files |

**Access.** All links are set to *Anyone with the link can view*. Learners work in their own copies.

# Activity sequence and facilitation

| Time | Activity | Learners | Facilitator | Feedback |
|---|---|---|---|---|
| Before | Access check (5 min) | Open link, save a copy, run the first two cells | Post link; note anyone with access problems | Fix access before class |
| 0:00–0:10 | **Opening: "Would you ship it?"** | Form groups and assign roles; choose a scenario | Show a 98%-accuracy model and ask "Would you deploy this? What would you check first?" Introduce the diagnosis cycle | Collect first instincts on the board, to revisit at the end |
| 0:10–0:25 | **Part 1: Practice patient** (worked example) | Follow along in their own copies; complete step 5 of the worked log | Think aloud through steps 1–4 (overfitting): *what I look at, what I expect, what I see* | Check two or three groups' step 5 answers aloud |
| 0:25–0:55 | **Part 2: Case 1, "Too good to be true"** (leakage) | Diagnose with the tools; complete Clinic Log 1 | Circulate. Ask, don't tell (prompts below). Point stuck groups to the hint cell | At 0:50, each group posts a one-line diagnosis on the board |
| 0:55–1:00 | Mini-debrief and short break | Rotate roles | Name the pattern: "too good" is a symptom; ask *when would we know this value?* | Whole-class correction of any misdiagnoses |
| 1:00–1:35 | **Part 3: Case 2, "High accuracy, missed cases"** (central task) | Diagnose; run at least two one-change experiments; decide using the scenario context; run `final_test` once | Circulate; press for justification: *Why that threshold? Who is affected by a false alarm?* | Live feedback on experiment control and justification |
| 1:35–1:50 | **Part 4: AI second opinion** | Run the prepared Gemini prompt; critique claim by claim; decide whether to revise | Make sure each group wrote its own diagnosis first. Provide the saved response if Gemini is unavailable | Ask one group to share an AI claim they rejected, and why |
| 1:50–2:00 | **Part 5: Debrief and exit ticket** | Compare across scenarios; complete the individual exit ticket | Lead cross-scenario comparison (see below); return to the opening instincts | Exit tickets show who can transfer the cycle |
| After | Feedback | Recorder shares the notebook; learners submit exit tickets | Review logs with the criteria table; return brief feedback at the next class | Written feedback on one strength and one next step per group |

**Questions to ask while circulating (ask, don't tell)**

- "What number made you suspicious? What would that number look like if the model were healthy?"
- "You have one hypothesis. What else could produce the same symptom? How would you tell them apart?"
- "Would you know this column's value at the moment you need the prediction?"
- "What exactly changed between these two runs? Only one thing?"
- "If you predicted 'no' for every row, what would your accuracy be?"
- "Who is affected by a missed case? Who is affected by a false alarm?"

**Cross-scenario debrief prompts**

- "Every group found the same planted problems. Did they *look* the same in churn, credit, and fraud?"
- "Compare the versions groups chose. Did the scenario change what you were willing to give up?"
- "What will you check first the next time a model looks great?"

**If time runs short.** Shorten Part 1 to a 10-minute demonstration. Keep Part 3 whole: it is the central task. Part 4 can move to a short after-class assignment.

# Learner supports and accessibility

| Barrier | Support prepared | What the facilitator should know |
|---|---|---|
| Varying programming fluency | Setup code is hidden; each diagnostic is a one-line call; a tool table and examples are in each section | Learners should spend their effort on reasoning, not syntax. Steer anyone debugging setup back to the evidence |
| Getting stuck on a case | Three-level hints in each case (1 nudge, 2 where to look, 3 what to try), controlled by the learner | Encourage level 1 first. Hints do not give the conclusion |
| An open-ended task can overwhelm | Worked example with faded steps; the same five-step log for every case; group roles | Model the cycle explicitly in Part 1. Refer back to the same step names |
| Color vision differences, low vision | Colorblind-safe palette; solid vs dashed lines with markers; direct labels; counts and words inside confusion-matrix cells; large fonts | No chart relies on color alone |
| Screen-reader use; preference for text | A short description in small print under every chart gives the same numbers as text; results are shown as real tables | The descriptions also let all learners quote exact numbers in their logs |
| Unfamiliar application domain | Three scenario choices; a plain-language data dictionary for every case | Let groups switch scenarios before Part 2 if they want |
| Account or access problems | Pre-session access check; a local Jupyter route; the saved AI response for Part 4 | Pair any learner without access with a group member's screen for the session |
| Unequal participation | Rotating roles (Driver, Recorder, Skeptic, Reporter) | Check that the Skeptic role is active. It protects the evidence standard |

**Accessibility checks completed for this draft:** chart design (no color-only meaning; direct labels), text equivalents for every chart, and real headings and tables in the notebook and the guide. **Still to do:** a screen-reader pass through the notebook in Colab.

# AI expectations

**Learner-facing instructions (shown at the top of the notebook and in Part 4):**

> **AI in this workshop: evidence first.** Do not ask Gemini or any other AI tool to interpret a model until your group has written its own diagnosis for that case. You may ask AI to explain a Python error message at any time; note it in the AI Use Note at the end. In Part 4 you will ask Gemini for a second opinion and check it against your evidence.

> **Part 4 prepared prompt:** You are reviewing the Case 2 binary classification model in this notebook. Using only the outputs already shown in this notebook, (1) state the most likely problem with the original model, (2) recommend one change, and (3) list the specific numbers from the outputs that support each claim. If something cannot be determined from these outputs, say so.

> **Acknowledgment:** List every use of an AI tool during the workshop in the AI Use Note table (when, tool, what you asked, how you used or checked the response).

**Purpose of these boundaries**

- *Diagnosis is the skill being learned.* If an AI tool interprets the evidence first, learners practice accepting a diagnosis rather than reaching one.
- *Error messages are not the skill being learned.* Allowing AI help with syntax keeps learners with less programming experience focused on the reasoning.
- *Critiquing AI is itself a target skill (Objective 3).* Using the same prompt in every group makes answers comparable and shows that AI output varies between runs.

**What AI helps with, and what stays with learners**

| AI may help with | Learners remain responsible for |
|---|---|
| Explaining Python error messages | Interpreting every metric and chart |
| A second opinion on Case 2, *after* the group's diagnosis | Deciding which AI claims the evidence supports |
| | The final decision, its trade-offs, and the message to stakeholders |

**Access, verification, and privacy**

- *Access:* Gemini in Colab may be unavailable on some campus accounts. The saved response keeps Part 4 identical for everyone.
- *Verification:* the critique table requires learners to tie each AI claim to a specific output and number in the notebook.
- *Privacy:* all data is synthetic and generated in the notebook. No personal or institutional data is shared with the AI tool. Learners should not paste personal information into AI prompts.

# Sample learner work

[Model_Clinic_Sample_Credit_Default.ipynb](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb) is a fully run copy of the notebook with a completed Clinic Log for the *Credit default* scenario. I wrote it as an example of work that meets the criteria. It is not real learner work.

**How it meets the objectives and criteria**

- *Objective 1:* in Case 1, the log weighs three hypotheses in an evidence table. It identifies `collections_contacts` (importance 0.82) as leakage, because collections contact happens only after missed payments. A one-change test confirms it: validation accuracy falls from 0.981 to 0.811, and recall from 0.928 to 0.289.
- *Objective 2:* in Case 2, the log explains why 96% accuracy is misleading when 5% of applicants default. It runs four one-change experiments and chooses threshold 0.15. That choice doubles the number of defaulters caught (20 → 40 of 60). The log rejects a lower threshold because it would catch only 3 more defaulters while flagging 39 more qualified applicants, and it recommends human review of flagged applications. It runs the test set once (recall 0.750), and the result agrees with validation.
- *Objective 3:* the AI critique section will be completed with a real Gemini response *(in development)*. No AI output has been invented for the sample.

# Adaptation notes

**Essential components** (keep these): the five-step diagnosis cycle; evidence before AI; one change per experiment; a decision justified by context, not accuracy alone.

**Adapting the experience**

- **Shorter session (75 minutes):** skip Part 1 (assign it as pre-work), keep Parts 2–3, and move Part 4 to homework.
- **Graduate or advanced learners:** remove the hints and the worked example or add the extension task below.
- **Business or analytics programs:** emphasize the stakeholder side of Case 2; have Reporters present to a "manager" played by the facilitator.
- **Online synchronous:** use breakout rooms; groups share a single notebook copy; the debrief board becomes a shared slide.
- **Extension, or a second session:** each group designs a model with a planted flaw and clues for another group to diagnose. Building a flaw that can be diagnosed requires a deep understanding of the cause.
- **New cases:** cases are defined in a few lines of `clinic_helpers.py` (scenario features, what each error means, the planted problem). Another educator can add a scenario without changing the activity.
- **Later adaptation:** the same diagnosis cycle can be applied to error analysis of large language model (LLM) applications.

**Platform dependencies.** Google Colab and a Google account (replaceable by any Jupyter environment). Gemini in Colab for Part 4 (replaceable by any approved AI chat tool, or by the saved response).

# Sources and acknowledgments

- **Created by the author:** the learning design, the notebook and helper code, all case scenarios and synthetic data generators, the Clinic Log, the hints, the criteria, and the sample learner work.
- **Software:** Google Colab; Python libraries scikit-learn, pandas, NumPy, and matplotlib (open source, BSD-style licenses). Gemini in Colab is a Google product with its own terms of use.
- **Design references:** curriculum alignment with CS2023 AI-ML (Joint Task Force on Computing Curricula, 2024) and the National Academies (2018) report on data science for undergraduates. The colorblind-safe palette is from Okabe and Ito (2008). Accessibility practices follow Mizzou Online's *Skills-based Digital Accessibility Checklist*.

**References**

Joint Task Force on Computing Curricula. (2024). *Computer science curricula 2023*. Association for Computing Machinery. <https://doi.org/10.1145/3664191>

National Academies of Sciences, Engineering, and Medicine. (2018). *Data science for undergraduates: Opportunities and options*. The National Academies Press. <https://doi.org/10.17226/25104>

Okabe, M., & Ito, K. (2008). *Color universal design (CUD): How to make figures and presentations that are friendly to colorblind people*. <https://jfly.uni-koeln.de/color/>

# Optional author credit and open license

*Model Clinic: Diagnosing and Improving Machine Learning Models* by Weisi Liu is licensed under a [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). This covers the guide, the notebook, the helper code, and the sample work. **Exclusions:** Google Colab, Gemini, and the Python libraries are third-party products under their own terms.

---

# Appendix A: Facilitator key

*For facilitators only. Do not share this appendix with learners before the session.*

**Planted problems** (the same in all three scenarios)

| Case | Planted problem | Model | Key evidence |
|---|---|---|---|
| Practice | Overfitting (unlimited-depth tree, small training set) | Decision tree | Training 1.00 vs validation about 0.7–0.8; the learning curve's training line stays flat at 1.00 |
| 1 | Target leakage: one column is only recorded *after* the outcome | Random forest | Validation accuracy about 0.97–0.98; one column has about 0.8 of the importance; dropping it gives about 0.81 accuracy and recall below 0.30 |
| 2 | Class imbalance (5% positives) judged by accuracy; default threshold 0.5 | Logistic regression | About 95–96% accuracy, close to the "predict no for everyone" baseline; recall 0.22–0.33. There is no single correct fix: judge the justification, not the threshold chosen |

**Leaky column by scenario:** churn `retention_offer_sent` (sent after a cancellation request); credit `collections_contacts` (contacts follow missed payments); fraud `special_investigation_opened` (opened after a claim is flagged and reviewed).

**Common misconceptions to listen for**

- "The scores are high, so the model is good." Ask what the scores would be for a useless model.
- "Train and validation are close, so nothing is wrong." Leakage and imbalance both produce small gaps.
- "Drop the most important feature" as a general fix. It is only correct when that feature is unavailable at prediction time.
- Changing several settings at once, or re-running `final_test` until the result looks good.
- Choosing the version with the highest F1 or accuracy without reference to the scenario or the people affected.
