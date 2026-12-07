# Model Clinic helper code
# Author: Weisi Liu. License: CC BY 4.0 (see Educator's Guide).
# Learners do not need to read this file. It builds the synthetic "patients",
# trains their models, and provides one-line diagnostic tools with
# accessible output (every chart has a short text description underneath).

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Display settings (accessibility)
# ---------------------------------------------------------------------------
SCENARIO = "Customer churn"   # set in the "Choose your scenario" cell
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"   # Okabe-Ito, colorblind-safe
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
})


def _say(text):
    display(Markdown(text))


def _caption(text):
    """Small-print description under each chart, so the evidence is also available as text."""
    display(HTML(f'<p style="font-size:0.85em;color:#333;margin-top:2px;max-width:46em">'
                 f'<b>Chart description:</b> {text}</p>'))


# ---------------------------------------------------------------------------
# Scenarios: same structure, same planted problems, different contexts
# ---------------------------------------------------------------------------
def _gamma(k, s, lo=None, hi=None, integer=False):
    def f(rng, n):
        x = rng.gamma(k, s, n)
        if lo is not None or hi is not None:
            x = np.clip(x, lo, hi)
        return np.round(x).astype(int) if integer else np.round(x, 1)
    return f


def _poisson(lam):
    return lambda rng, n: rng.poisson(lam, n)


def _binary(p):
    return lambda rng, n: (rng.random(n) < p).astype(int)


def _lognormal(mu, sigma, scale=1.0):
    return lambda rng, n: np.round(rng.lognormal(mu, sigma, n) * scale, 1)


def _beta(a, b):
    return lambda rng, n: np.round(rng.beta(a, b, n), 2)


def _choice(values, p):
    return lambda rng, n: rng.choice(values, n, p=p)


def _normal(m, s, lo, hi):
    return lambda rng, n: np.clip(np.round(rng.normal(m, s, n)), lo, hi).astype(int)


SCENARIOS = {
    "Customer churn": dict(
        setting="a subscription streaming service",
        unit="customer", positive="cancels within 90 days",
        pos_short="churner", neg_short="stayer",
        features=[
            ("tenure_months", "Months the customer has been subscribed", _gamma(2, 12, 1, 120, True), -0.9),
            ("monthly_fee", "Current monthly price of the plan (USD)", _choice([8.99, 13.99, 19.99], [0.4, 0.4, 0.2]), 0.4),
            ("hours_watched_30d", "Hours of video watched in the last 30 days", _gamma(2, 10), -1.0),
            ("support_tickets_90d", "Support tickets opened in the last 90 days", _poisson(0.8), 0.6),
            ("payment_failures_12m", "Failed card payments in the last 12 months", _poisson(0.3), 0.7),
            ("num_profiles", "Viewer profiles on the account", _choice([1, 2, 3, 4, 5], [0.3, 0.3, 0.2, 0.1, 0.1]), -0.3),
            ("discount_active", "1 if the customer currently has a promotional discount", _binary(0.25), -0.2),
            ("household_size_est", "Estimated household size from the sign-up survey", _choice([1, 2, 3, 4, 5], [0.25, 0.3, 0.2, 0.15, 0.1]), 0.0),
        ],
        leak=("retention_offer_sent",
              "1 if the retention team has sent this customer a 'please stay' offer "
              "(the team sends it after a customer submits a cancellation request)"),
        miss_desc="a customer who is about to leave gets no attention and is lost",
        alarm_desc="a loyal customer receives a discount offer the company did not need to give",
    ),
    "Credit default": dict(
        setting="a regional lender reviewing personal-loan applications",
        unit="applicant", positive="defaults within 12 months",
        pos_short="defaulter", neg_short="repayer",
        features=[
            ("annual_income_k", "Annual income (thousands of USD)", _lognormal(4.0, 0.45), -0.5),
            ("debt_to_income", "Monthly debt payments divided by monthly income", _beta(2, 5), 0.9),
            ("credit_utilization", "Share of available credit currently in use", _beta(2, 3), 0.8),
            ("late_payments_24m", "Late payments on any account in the last 24 months", _poisson(0.5), 1.0),
            ("loan_amount_k", "Requested loan amount (thousands of USD)", _lognormal(2.5, 0.5), 0.3),
            ("employment_years", "Years at current employer", _gamma(2, 3, 0, 40), -0.4),
            ("open_accounts", "Number of open credit accounts", _poisson(4), 0.1),
            ("recent_inquiries_6m", "Credit inquiries in the last 6 months", _poisson(1), 0.4),
        ],
        leak=("collections_contacts",
              "Number of times the collections department has contacted this borrower"),
        miss_desc="a loan is approved for someone who will not repay it, and the lender loses most of the money",
        alarm_desc="a qualified applicant is denied credit, and the lender loses a good customer",
    ),
    "Insurance claim fraud": dict(
        setting="a health insurer screening submitted claims",
        unit="claim", positive="is confirmed as fraudulent",
        pos_short="fraudulent claim", neg_short="legitimate claim",
        features=[
            ("claim_amount", "Amount billed on the claim (USD)", _lognormal(6.5, 0.8), 0.6),
            ("days_since_policy_start", "Days between policy start and the claim", _gamma(2, 200, 1, 3000, True), -0.6),
            ("prior_claims_3y", "Claims filed under this policy in the last 3 years", _poisson(1.5), 0.5),
            ("provider_claim_volume_30d", "Claims the billing provider submitted in the last 30 days", _gamma(2, 40, 1, 2000, True), 0.8),
            ("procedure_codes_on_claim", "Number of procedure codes billed on the claim", _poisson(2), 0.5),
            ("out_of_network", "1 if the provider is outside the insurer's network", _binary(0.2), 0.7),
            ("patient_age", "Age of the patient", _normal(45, 15, 18, 90), 0.0),
            ("submitted_on_weekend", "1 if the claim was submitted on a weekend", _binary(0.2), 0.2),
        ],
        leak=("special_investigation_opened",
              "1 if the Special Investigations Unit has opened a case file on this claim"),
        miss_desc="a fraudulent claim is paid in full",
        alarm_desc="an honest claim goes to manual review, and the patient's payment is delayed",
    ),
}

CASES = {
    0: dict(title="Practice patient: 'Perfect in training, disappointing in validation'",
            n=900, prevalence=0.35, signal=2.0, noise=0.6, leak=False, model="tree"),
    1: dict(title="Case 1: 'Too good to be true'",
            n=4000, prevalence=0.22, signal=1.0, noise=0.8, leak=True, model="forest"),
    2: dict(title="Case 2: 'High accuracy, missed cases'",
            n=6000, prevalence=0.05, signal=1.5, noise=0.8, leak=False, model="logistic"),
}

BRIEFS = {
    0: ("A teammate trained a decision tree for {setting}. It scored perfectly on the training "
        "data, but the validation score was disappointing. Your instructor will diagnose this "
        "patient with you, step by step."),
    1: ("A new analyst built a model for {setting} in one afternoon. Validation accuracy is "
        "**{val_acc:.0%}**. The manager wants to deploy it on Monday. "
        "**Should we trust this model? If not, why not, and what should change?**"),
    2: ("The team's model for {setting} reports **{val_acc:.0%} validation accuracy**, and the team "
        "is ready to celebrate. The business cares about each {unit} that {positive}. "
        "A **missed case** means {miss_desc}. A **false alarm** means {alarm_desc}. "
        "**Is this model doing the job it was built for? What change would you make, and why?**"),
}


class Case:
    """One 'patient': data splits, a trained model, and its history of experiments."""

    def __init__(self, number, scenario):
        self.number, self.scenario_name = number, scenario
        self.cfg, self.sc = CASES[number], SCENARIOS[scenario]
        self.threshold = 0.5
        self.dropped = []
        self.history = []
        self._tested = False
        self._make_data()
        self.model = self._build_model()
        self.model.fit(self.X_train, self.y_train)

    # ----- data ----------------------------------------------------------
    def _make_data(self):
        cfg, sc = self.cfg, self.sc
        seed = 1000 * self.number + list(SCENARIOS).index(self.scenario_name)
        rng = np.random.default_rng(seed)
        n = cfg["n"]
        cols, z = {}, []
        for name, _, sampler, w in sc["features"]:
            x = sampler(rng, n)
            cols[name] = x
            xs = (x - x.mean()) / (x.std() + 1e-9)
            z.append(w * xs)
        lin = cfg["signal"] * np.sum(z, axis=0)
        f = [c[0] for c in sc["features"]]
        # a mild interaction so trees and linear models disagree a little
        a, b = (cols[f[1]] - cols[f[1]].mean()) / cols[f[1]].std(), (cols[f[3]] - cols[f[3]].mean()) / cols[f[3]].std()
        lin = lin + 0.3 * a * b + rng.normal(0, cfg["noise"], n)
        lo, hi = -15.0, 15.0
        for _ in range(60):                       # choose intercept to hit target prevalence
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(lin + mid)))).mean() > cfg["prevalence"]:
                hi = mid
            else:
                lo = mid
        p = 1 / (1 + np.exp(-(lin + mid)))
        y = (rng.random(n) < p).astype(int)
        df = pd.DataFrame(cols)
        if cfg["leak"]:
            name = sc["leak"][0]
            if name == "collections_contacts":
                leak = np.where(y == 1, np.where(rng.random(n) < 0.93, rng.poisson(3, n) + 1, 0),
                                np.where(rng.random(n) < 0.02, 1, 0))
            else:
                leak = np.where(y == 1, (rng.random(n) < 0.93).astype(int),
                                (rng.random(n) < 0.015).astype(int))
            # place the leaky column among the others so it does not stand out by position
            df.insert(4, name, leak)
        self.df = df
        self.y = pd.Series(y, name="target")
        X_tmp, self.X_test, y_tmp, self.y_test = train_test_split(
            df, self.y, test_size=0.2, stratify=self.y, random_state=seed)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    def _build_model(self, max_depth="default", class_weight="default"):
        kind = self.cfg["model"]
        if kind == "tree":
            md = None if max_depth == "default" else max_depth
            cw = None if class_weight == "default" else class_weight
            return DecisionTreeClassifier(max_depth=md, class_weight=cw, random_state=0)
        if kind == "forest":
            md = 10 if max_depth == "default" else max_depth
            cw = None if class_weight == "default" else class_weight
            return RandomForestClassifier(n_estimators=150, max_depth=md, class_weight=cw,
                                          random_state=0, n_jobs=-1)
        cw = None if class_weight == "default" else class_weight
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight=cw, max_iter=1000))

    def features(self):
        return [c for c in self.X_train.columns if c not in self.dropped]


def _predict(model, X, threshold):
    return (model.predict_proba(X)[:, 1] >= threshold).astype(int)


def _metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0))


def _errors(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(fn), int(fp)


# ---------------------------------------------------------------------------
# Learner-facing tools
# ---------------------------------------------------------------------------
def open_case(number):
    """Load a patient for the chosen scenario and print its case brief."""
    case = Case(number, SCENARIO)
    val_acc = accuracy_score(case.y_val, _predict(case.model, case.X_val, case.threshold))
    sc = case.sc
    _say(f"### {case.cfg['title']}\n**Scenario:** {SCENARIO}. Each row is one {sc['unit']}; "
         f"the target is 1 if the {sc['unit']} {sc['positive']}.\n\n"
         + BRIEFS[number].format(val_acc=val_acc, **sc))
    _say(f"*Data: {len(case.X_train):,} training rows, {len(case.X_val):,} validation rows. "
         f"A test set of {len(case.X_test):,} rows is locked away until you make a final decision.*")
    return case


def data_dictionary(case):
    """Plain-language meaning of every column."""
    rows = [(n, d) for n, d, _, _ in case.sc["features"]]
    if case.cfg["leak"]:
        rows.insert(4, case.sc["leak"])
    rows.append(("target", f"1 if the {case.sc['unit']} {case.sc['positive']}, otherwise 0"))
    with pd.option_context("display.max_colwidth", None):
        display(pd.DataFrame(rows, columns=["column", "meaning"]).set_index("column"))


def peek(case, rows=5):
    """First few rows of the training data and the class balance."""
    display(case.X_train.head(rows))
    pos = case.y_train.mean()
    print(f"Class balance (training): {pos:.1%} {case.sc['pos_short']}s (target = 1), "
          f"{1 - pos:.1%} {case.sc['neg_short']}s (target = 0).")


def report_card(case):
    """Metrics on the training and validation sets, side by side."""
    X_tr, X_va = case.X_train[case.features()], case.X_val[case.features()]
    rows = {}
    for label, X, y in [("Training", X_tr, case.y_train), ("Validation", X_va, case.y_val)]:
        pred = _predict(case.model, X, case.threshold)
        m = _metrics(y, pred)
        m["share predicted positive"] = pred.mean()
        rows[label] = m
    table = pd.DataFrame(rows).T.round(3)
    display(table)


def learning_curve(case, metric="accuracy"):
    """Train on growing slices of the training set; compare training vs validation scores."""
    fn = {"accuracy": accuracy_score, "recall": recall_score, "f1": f1_score,
          "precision": precision_score}[metric]
    feats = case.features()
    sizes = np.linspace(0.1, 1.0, 7)
    n_tr, tr_s, va_s = [], [], []
    for frac in sizes:
        k = int(frac * len(case.X_train))
        Xs, ys = case.X_train[feats].iloc[:k], case.y_train.iloc[:k]
        m = clone(case.model).fit(Xs, ys)
        n_tr.append(k)
        tr_s.append(fn(ys, _predict(m, Xs, case.threshold)))
        va_s.append(fn(case.y_val, _predict(m, case.X_val[feats], case.threshold)))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(n_tr, tr_s, color=BLUE, ls="-", marker="o", lw=2.5)
    ax.plot(n_tr, va_s, color=ORANGE, ls="--", marker="s", lw=2.5)
    ax.text(n_tr[-1] * 1.02, tr_s[-1], "Training", color=BLUE, va="center", fontweight="bold")
    ax.text(n_tr[-1] * 1.02, va_s[-1], "Validation", color=ORANGE, va="center", fontweight="bold")
    ax.set_xlim(0, n_tr[-1] * 1.25)
    ax.set_ylim(min(min(tr_s), min(va_s)) - 0.05, 1.02)
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"Learning curve ({metric}): solid = training, dashed = validation")
    ax.grid(alpha=0.3)
    plt.show()
    _caption(f"Training {metric} (solid line) and validation {metric} (dashed line) as the training set grows. "
             "Training examples: training / validation: "
             + "; ".join(f"{n}: {t:.2f} / {v:.2f}" for n, t, v in zip(n_tr, tr_s, va_s))
             + f". At full size the gap is {tr_s[-1] - va_s[-1]:+.2f}.")


def confusion(case, split="validation"):
    """Confusion matrix with counts and plain-language labels."""
    X, y = (case.X_val, case.y_val) if split == "validation" else (case.X_train, case.y_train)
    pred = _predict(case.model, X[case.features()], case.threshold)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pos, neg = case.sc["pos_short"], case.sc["neg_short"]
    mat = np.array([[tn, fp], [fn, tp]])
    labels = [[f"{tn:,}\ncorrectly cleared", f"{fp:,}\nfalse alarms"],
              [f"{fn:,}\nmissed", f"{tp:,}\ncaught"]]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            dark = mat[i, j] > mat.max() * 0.55
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=13,
                    color="white" if dark else "black", fontweight="bold")
    ax.set_xticks([0, 1], [f"Predicted\n{neg}", f"Predicted\n{pos}"])
    ax.set_yticks([0, 1], [f"Actual\n{neg}", f"Actual\n{pos}"])
    ax.set_title(f"Confusion matrix ({split} set)")
    for s in ax.spines.values():
        s.set_visible(False)
    for edge in (-0.5, 0.5, 1.5):            # visible cell borders, even on pale cells
        ax.axhline(edge, color=GREY, lw=1)
        ax.axvline(edge, color=GREY, lw=1)
    plt.show()
    _caption(f"{split.capitalize()} set. Of {tp + fn:,} actual {pos}s, the model caught {tp:,} and missed {fn:,}. "
             f"Of {tn + fp:,} actual {neg}s, {tn:,} were correctly cleared and {fp:,} were false alarms.")


def feature_importance(case, top=10):
    """Which columns the model leans on most."""
    feats = case.features()
    m = case.model
    if hasattr(m, "feature_importances_"):
        imp, kind = m.feature_importances_, "importance (share of total)"
    else:
        coef = m[-1].coef_[0]
        imp, kind = np.abs(coef) / np.abs(coef).sum(), "relative weight (|coefficient| share)"
    s = pd.Series(imp, index=feats).sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1))
    ax.barh(s.index, s.values, color=BLUE)
    for i, v in enumerate(s.values):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center")
    ax.set_xlabel(kind)
    ax.set_title("What the model relies on")
    ax.set_xlim(0, s.max() * 1.18)
    plt.show()
    ranked = s.sort_values(ascending=False)
    _caption("Horizontal bars, longest first, showing " + kind + ": "
             + ", ".join(f"{k} {v:.2f}" for k, v in ranked.items()) + ".")


def run_experiment(case, change, value, note=""):
    """Change ONE thing, retrain, and compare with the original model on the validation set.

    change: "drop_feature" (value = column name), "max_depth" (value = int or None),
            "class_weight" (value = "balanced" or None), "threshold" (value = 0-1)
    """
    feats, thr = case.features(), case.threshold
    md, cw = "default", "default"
    if change == "drop_feature":
        if value not in feats:
            print(f"'{value}' is not a column. Check the spelling with data_dictionary(case).")
            return
        feats = [f for f in feats if f != value]
    elif change == "max_depth":
        md = value
    elif change == "class_weight":
        cw = value
    elif change == "threshold":
        thr = float(value)
    else:
        print('change must be "drop_feature", "max_depth", "class_weight", or "threshold".')
        return
    new = case._build_model(md, cw) if change in ("max_depth", "class_weight") else clone(case.model)
    new.fit(case.X_train[feats], case.y_train)
    rows = {}
    for label, m, f, t in [("Original", case.model, case.features(), case.threshold),
                           (f"{change} = {value}", new, feats, thr)]:
        tr = _metrics(case.y_train, _predict(m, case.X_train[f], t))
        pred = _predict(m, case.X_val[f], t)
        va = _metrics(case.y_val, pred)
        row = {"train accuracy": tr["accuracy"], "val accuracy": va["accuracy"],
               "val precision": va["precision"], "val recall": va["recall"], "val F1": va["f1"]}
        row["val missed"], row["val false alarms"] = _errors(case.y_val, pred)
        rows[label] = row
    table = pd.DataFrame(rows).T
    table = table.round(3)
    table[["val missed", "val false alarms"]] = table[["val missed", "val false alarms"]].astype(int)
    display(table)
    e = list(rows.values())[1]
    print(f"Only one thing changed: {change} = {value}. Everything else (data split, other settings) is the same.")
    case.history.append({"change": change, "value": value, **{k: round(v, 3) for k, v in e.items()}, "note": note})


def experiment_history(case):
    """Every experiment you have run on this case."""
    if not case.history:
        print("No experiments yet. Use run_experiment(case, change, value).")
    else:
        display(pd.DataFrame(case.history))


def final_test(case, change=None, value=None):
    """Score your chosen version ONCE on the locked test set."""
    if case._tested:
        print("Note: you already looked at the test set. In real projects, re-checking the test set "
              "after more tuning makes the test score optimistic. Record your first result.")
    case._tested = True
    feats, thr, md, cw = case.features(), case.threshold, "default", "default"
    if change == "drop_feature":
        feats = [f for f in feats if f != value]
    elif change == "max_depth":
        md = value
    elif change == "class_weight":
        cw = value
    elif change == "threshold":
        thr = float(value)
    m = case._build_model(md, cw) if change in ("max_depth", "class_weight") else clone(case.model)
    m.fit(case.X_train[feats], case.y_train)
    pred = _predict(m, case.X_test[feats], thr)
    r = _metrics(case.y_test, pred)
    msg = (f"Test set ({len(case.y_test):,} rows), version '{change} = {value}' "
           if change else f"Test set ({len(case.y_test):,} rows), original model ")
    msg += f": accuracy {r['accuracy']:.3f}, precision {r['precision']:.3f}, recall {r['recall']:.3f}, F1 {r['f1']:.3f}"
    missed, alarms = _errors(case.y_test, pred)
    msg += f"; missed {missed} of {int(case.y_test.sum())} actual positives, {alarms} false alarms"
    print(msg + ".")


HINTS = {
    0: ["Compare the training and validation rows of the report card. What does a large gap usually mean?",
        "Look at the learning curve. Is the training line near 1.00 while validation stays much lower?",
        "Try run_experiment(case, 'max_depth', 4). Does the gap shrink? Does validation improve?"],
    1: ["Accuracy this high on a messy real-world problem is itself a symptom. What could make a problem look this easy?",
        "Run feature_importance(case). Is one column doing almost all of the work? Read its meaning in data_dictionary(case).",
        "Ask of that column: would we know its value at the moment we need the prediction, or only after the outcome? "
        "Then test it: run_experiment(case, 'drop_feature', '<column name>')."],
    2: ["Look at the class balance from peek(case). If you predicted 'no' for every row, what accuracy would you get?",
        "Run confusion(case). How many actual positives did the model catch? Which kind of error matters more in this scenario, and to whom?",
        "Two levers each change one thing: run_experiment(case, 'class_weight', 'balanced') and "
        "run_experiment(case, 'threshold', 0.2). Compare missed cases and false alarms before you decide."],
}


def hint(case_number, level):
    """Tiered hints: level 1 = nudge, 2 = where to look, 3 = what to try."""
    print(f"Hint {level} for case {case_number}: {HINTS[case_number][level - 1]}")
