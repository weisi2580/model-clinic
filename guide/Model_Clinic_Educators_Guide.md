# Title and author

**Model Clinic: Diagnosing and Improving Machine Learning Models**  
Weisi Liu, University of Missouri

**Start here:** [Open the learner notebook in Google Colab](https://colab.research.google.com/github/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic.ipynb) · [View the sample learner work](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb)

# Overview

Machine learning courses teach concepts such as overfitting and data leakage, but students rarely get to apply them to a model that has actually gone wrong. In this workshop, groups run a "model clinic" in a prepared Google Colab notebook, where each "patient" is a model with a planted problem such as overfitting or data leakage. Learners work out what is wrong from the evidence and test fixes one at a time. At the end, they compare their diagnosis with one from an AI assistant. This kind of diagnosis is a routine part of data science work, and CS2023 lists model evaluation as core content (Joint Task Force on Computing Curricula, 2024).

# Learners

- **Who:** juniors and seniors in Computer Science, Data Science, or Information Science, about halfway through an introductory machine learning course.
- **Prior knowledge:** learners can train classifiers with scikit-learn and have already seen learning curves and confusion matrices in class.
- **Digital skills:** learners can run cells in Colab and save a copy to Google Drive. They do not need to write new code, because each diagnostic tool is a one-line call.
- **Variability:** programming fluency varies, especially between CS and DS/IS majors. Career interests also vary, so groups can choose among three scenarios: customer churn, credit default, or insurance fraud.
- **Assumption:** a short, structured practice session can help learners adopt a diagnosis process they will reuse.

# Setting

Face-to-face and synchronous, in a classroom or lab. Learners work in groups of 3–4, each on their own laptop. The instructor leads the session, and a teaching assistant can circulate if one is available.

# Session time and spacing

One 2-hour session. Learners do a 5-minute access check beforehand, and the instructor returns feedback at the next class.

# Learning objective(s)

By the end of the workshop, learners will be able to:

1. **Analyze** diagnostic outputs to identify symptoms of model problems and distinguish among possible causes.
2. **Evaluate** proposed improvements through controlled experiments and justify a final choice using the application context, including the different consequences of different errors.
3. **Critique** an AI assistant's diagnosis by checking each of its claims against the evidence in the notebook.

# Evidence of learning

- **Group Clinic Log (in the notebook):** guided prompts after each case.
  - Case 1: the group weighs possible causes with evidence and reaches a conclusion.
  - Case 2: the group records its experiments and justifies a decision.
  - Part 4: the group checks each claim in the AI's answer.
- **Individual exit ticket (Part 5):** a short new case in which each learner names the problem and suggests a next step, with evidence for both.

**Criteria for feedback** (ungraded)

| Criterion (objective) | Meets | Developing | Not yet |
|---|---|---|---|
| **Uses evidence** (1) | Cites specific outputs and numbers | Cites outputs without the key numbers | Makes claims without evidence |
| **Distinguishes causes** (1) | Weighs two or more causes and rules out the others | Lists alternatives without ruling them out | Names one cause only |
| **Controls the experiment** (2) | Changes one thing at a time; uses the test set once | Mostly controlled | Changes several things at once, or tunes on the test set |
| **Justifies the decision** (2) | Weighs what a missed case and a false alarm each mean, and who is affected | Mentions the context without linking it to the choice | Chooses by accuracy alone |
| **Critiques AI output** (3) | Checks each AI claim against the notebook | Agrees or disagrees without checking claims | Copies the AI's answer |

**Exit ticket key:** the model is overfitting, since training accuracy is 0.99 while validation is only 0.81. Because validation is still rising, more data or a simpler model should help. The fix works if the gap narrows and validation improves.

# Technology and preparation

**Learners need:** a laptop or Chromebook with internet access (phones are too small for the notebook) and a Google account for **Google Colab**, which is free and needs no installation. Part 4 uses **Gemini in Colab**, whose availability depends on campus account settings.

**Starting point:** the [Model Clinic notebook](https://colab.research.google.com/github/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic.ipynb) contains everything learners need. The data is synthetic and is generated when the notebook runs, so there are no files to distribute.

**Facilitator preparation (about 45 minutes):**

1. One week before, ask campus IT whether students can use Colab and Gemini in Colab.
2. Open the notebook, save a copy to Drive, and choose *Runtime → Run all*. It should finish in about a minute.
3. Work through one scenario with Appendix A and the sample learner work.
4. Post the notebook link in the LMS so each learner can save their own copy.
5. Prepare a board with one column per scenario for the debrief.

**Alternative:** the notebook also runs in JupyterLab or VS Code with Python 3.10 or later.

# Materials and resources

**Learner materials** (all in the notebook):

- Group roles and AI expectations
- The diagnosis cycle and a card of common causes
- A practice patient with a worked example
- Case 1 and Case 2, each with a brief, tools, and hints
- Clinic Log prompts, the Gemini prompt, and the exit ticket

**Facilitator materials:**

- This guide and Appendix A (planted problems and common misconceptions)
- [Sample learner work](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb) (Credit default scenario)
- Saved Gemini response for Part 4 *(in development)*

All links are public and view-only, and learners work in their own copies.

# Activity sequence and facilitation

| Time | Activity | Learners | Facilitator and feedback |
|---|---|---|---|
| Before | Access check (5 min) | Open the link and run the first two cells | Help anyone who cannot get in |
| 0:00–0:10 | **Opening: "Would you ship it?"** | Form groups and choose a scenario | Show a 98%-accuracy model and ask what to check first; introduce the diagnosis cycle |
| 0:10–0:25 | **Part 1: Practice patient** (overfitting) | Follow along; complete the last step of the worked log | Think aloud through each step, then hear two or three groups' answers |
| 0:25–0:55 | **Part 2: Case 1** (leakage) | Diagnose and complete Clinic Log 1 | Circulate and ask questions (below); at 0:50, each group posts a one-line diagnosis |
| 0:55–1:00 | Mini-debrief and break | Rotate roles | Name the pattern: a score that is too good is itself a symptom |
| 1:00–1:35 | **Part 3: Case 2** (imbalance; central task) | Run at least two experiments and choose a version | Ask why they chose that version and who each error affects |
| 1:35–1:50 | **Part 4: AI second opinion** | Run the prepared Gemini prompt; critique each claim | Confirm each group wrote its own diagnosis first; one group shares a claim they rejected |
| 1:50–2:00 | **Part 5: Debrief and exit ticket** | Compare across scenarios; complete the exit ticket | Ask whether the same problem looked the same in other scenarios |
| After | Feedback | Recorder shares the notebook | Use the criteria table; return one strength and one next step per group |

**Questions to ask while circulating:**

- "What number made you suspicious?"
- "What else could cause the same symptom? How would you tell them apart?"
- "Would you know this column's value at the moment you make the prediction?"
- "If you predicted 'no' for every row, what would your accuracy be?"

**If time runs short:** shorten Part 1 and move Part 4 to homework, but keep Part 3 whole.

# Learner supports and accessibility

| Barrier | Support prepared |
|---|---|
| Varying programming fluency | Setup code is hidden; each tool is a one-line call |
| Getting stuck | Three levels of hints per case; a worked example in Part 1 |
| Color vision or low vision | Colorblind-safe colors; line styles and labels carry the meaning |
| Screen readers, or a chart that will not load | A short description with the key numbers under every chart |
| Unfamiliar domain | Choice of three scenarios; plain-language data dictionary |
| Account problems | Access check before class; local Jupyter option; saved Gemini response |

Facilitators should steer learners from debugging toward reading the evidence, and check that the group's Skeptic role is active.

# AI expectations

**Learner-facing instructions (in the notebook):**

> **Evidence first.** Do not ask Gemini or any other AI tool to interpret a model until your group has written its own diagnosis for that case. You may ask AI to explain a Python error message at any time. In Part 4 you will ask Gemini for a second opinion and check it against your evidence. Record every AI use in the AI Use Note.

> **Part 4 prompt:** You are reviewing the Case 2 binary classification model in this notebook. Use only the outputs already shown in this notebook.
> 1. What is the most likely problem with the original model?
> 2. What one change do you recommend?
> 3. Which numbers from the outputs support each claim?
>
> If the outputs cannot answer a question, say so.

**Why:** diagnosis is the skill being learned, so learners need to reach their own diagnosis before seeing the AI's. Allowing help with error messages keeps their attention on reasoning, and using the same prompt in every group makes the AI answers comparable.

**Learners remain responsible for** the final decision. They read the outputs themselves and judge which of the AI's claims the evidence supports.

**Access and privacy:** if Gemini is unavailable, groups use the saved response. All data is synthetic, so no personal data reaches the AI tool.

# Sample learner work

[The sample](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb) is a fully run notebook with a completed Clinic Log for the Credit default scenario, written by the author.

- **Objective 1:** the log identifies `collections_contacts` (importance 0.82) as leakage, since collections calls happen only after missed payments. Dropping it lowers validation accuracy from 0.981 to 0.811.
- **Objective 2:** the log explains why 96% accuracy is misleading when only 5% of applicants default. After four experiments, it chooses a threshold of 0.15, which doubles the number of defaulters caught (from 20 to 40 of 60). It rejects a lower threshold because that would catch only 3 more defaulters while flagging 39 more qualified applicants.
- **Objective 3:** the AI critique will be added with a real Gemini response *(in development)*.

# Adaptation notes

**Essential components:**

- The five-step diagnosis cycle
- Evidence before AI
- One change per experiment
- A decision justified by the scenario

**Ways to adapt:**

- **75 minutes:** assign Part 1 as pre-work and move Part 4 to homework.
- **Advanced learners:** remove the hints and worked example.
- **Online:** use breakout rooms, with one shared notebook per group.
- **Extension:** groups design a model with a planted flaw for another group to diagnose.
- **New scenarios:** each scenario is defined in a few lines of `clinic_helpers.py`.

**Platform dependencies:** Colab (any Jupyter environment works) and Gemini in Colab (any approved AI tool, or the saved response).

# Sources and acknowledgments

- **Created by the author:** all materials in this guide and its repository.
- **Third-party software:** Google Colab and Gemini are covered by Google's terms, and the Python libraries are open source.
- **References:** Joint Task Force on Computing Curricula. (2024). *Computer science curricula 2023*. ACM. <https://doi.org/10.1145/3664191>. Chart colors follow the Okabe and Ito (2008) colorblind-safe palette (<https://jfly.uni-koeln.de/color/>).

# Optional author credit and open license

*Model Clinic* by Weisi Liu is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Excludes Google Colab, Gemini, and the Python libraries.

---

# Appendix A: Facilitator key

*For facilitators only.*

| Case | Planted problem | Key evidence |
|---|---|---|
| Practice | Overfitting (unlimited-depth decision tree) | Training 1.00 vs validation 0.7–0.8 |
| 1 | Leakage: one column is recorded only after the outcome | 97–98% accuracy; one column carries about 0.8 of the importance; dropping it gives about 0.81 |
| 2 | Class imbalance (5% positives) judged by accuracy | 95–96% accuracy with recall 0.22–0.33. Several fixes can be defended; judge the justification |

**Leaky column:** churn `retention_offer_sent`; credit `collections_contacts`; fraud `special_investigation_opened`.

**Common misconceptions:**

- "High scores mean a good model."
- "Training and validation are close, so nothing is wrong."
- Changing several settings at once, or re-running the final test until it looks good.
- Choosing by accuracy or F1 alone.
