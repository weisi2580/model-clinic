# Model Clinic: Diagnosing and Improving Machine Learning Models

A two-hour, hands-on workshop for upper-level undergraduates in machine learning or predictive analytics. Groups act as a "model clinic": they diagnose trained models with planted problems (overfitting, data leakage, and class imbalance judged with the wrong metric), test one change at a time, choose a model version by weighing what a missed case and a false alarm each mean, and check an AI assistant's diagnosis against their own evidence.

**Working draft, December 2026.**

| | |
|---|---|
| **Educator's Guide** | [Read online](guide/Model_Clinic_Educators_Guide.md) |
| **Learner notebook** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic.ipynb) |
| **Sample learner work** (Credit default scenario) | [View the completed notebook](https://github.com/weisi2580/model-clinic/blob/main/notebooks/Model_Clinic_Sample_Credit_Default.ipynb) |

**Try it in about 15 minutes:** open the learner notebook in Colab → *File → Save a copy in Drive* → *Runtime → Run all* → pick a scenario → go to **Part 3 (Case 2)**.

## Repository contents

- `notebooks/Model_Clinic.ipynb`: the learner notebook (all data is synthetic and generated in the notebook)
- `notebooks/Model_Clinic_Sample_Credit_Default.ipynb`: a fully run example with a completed Clinic Log
- `guide/Model_Clinic_Educators_Guide.md`: the Educator's Guide
- `src/clinic_helpers.py`: case generator and diagnostic tools (embedded in the notebook at build time)
- `src/build_notebook.py`: rebuilds the learner notebook and the sample from `clinic_helpers.py` and `sample_answers.py`

## License

Weisi Liu, *Model Clinic*. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party tools (Google Colab, Gemini, Python libraries) are under their own terms.
