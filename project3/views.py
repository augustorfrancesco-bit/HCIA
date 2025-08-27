import io
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from django.http import JsonResponse
from django.shortcuts import render
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from palmerpenguins import load_penguins


# helper to load and clean dataset
def _load_clean_penguins():
    df = load_penguins()
    df = df.dropna().reset_index(drop=True)
    X = df.drop("species", axis=1)
    y = df["species"]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ])

    return X, y, preprocessor, categorical_cols, numeric_cols


# decision tree pipeline
def _dt_pipeline(random_state=42, max_depth=None, min_samples_leaf=1, ccp_alpha=0.0, preprocessor=None):
    dt = DecisionTreeClassifier(
        random_state=random_state,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", dt),
    ])


# get names of features after encoding
def _feature_names_from_preprocessor(fitted_prep, categorical_cols, numeric_cols):
    try:
        return fitted_prep.get_feature_names_out().tolist()
    except:
        names = []
        for name, trans, cols in fitted_prep.transformers_:
            if name == "cat":
                ohe = trans
                cats = getattr(ohe, "categories_", [])
                for c_name, c_vals in zip(categorical_cols, cats):
                    for v in c_vals:
                        names.append(f"{c_name}_{v}")
            elif name == "num":
                names += numeric_cols
        return names


# creates a tree plot and encodes it
def _plot_tree_image(estimator, feature_names):
    fig, ax = plt.subplots(figsize=(16, 10))
    plot_tree(
        estimator,
        feature_names=feature_names,
        class_names=estimator.classes_,
        filled=True,
        impurity=True,
        rounded=True,
        ax=ax
    )
    ax.set_title("Decision Tree (Palmer Penguins)")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def index(request):
    context = {
        "defaults": {
            "max_depth": "",
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
            "test_size": 0.2,
            "random_state": 42,
        }
    }
    return render(request, "project3/index.html", context)


# task 1: decision tree basic training + image
def task1_decision_tree(request):
    try:
        max_depth_raw = request.POST.get("max_depth", "").strip()
        max_depth = int(max_depth_raw) if max_depth_raw != "" else None
    except:
        max_depth = None

    try:
        min_samples_leaf = int(request.POST.get("min_samples_leaf", 1))
        if min_samples_leaf < 1:
            min_samples_leaf = 1
    except:
        min_samples_leaf = 1

    try:
        ccp_alpha = float(request.POST.get("ccp_alpha", 0.0))
        if ccp_alpha < 0:
            ccp_alpha = 0.0
    except:
        ccp_alpha = 0.0

    try:
        test_size = float(request.POST.get("test_size", 0.2))
        if not (0.05 <= test_size <= 0.5):
            test_size = 0.2
    except:
        test_size = 0.2

    try:
        random_state = int(request.POST.get("random_state", 42))
    except:
        random_state = 42

    penguins = load_penguins()
    penguins = penguins.dropna().reset_index(drop=True)
    X = penguins.drop("species", axis=1)
    y = penguins["species"]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ])

    dt = DecisionTreeClassifier(
        random_state=random_state,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
    )

    clf = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", dt),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    fitted_prep = clf.named_steps["preprocessor"]
    fitted_dt = clf.named_steps["classifier"]
    num_leaves = fitted_dt.get_n_leaves()

    try:
        feature_names = fitted_prep.get_feature_names_out().tolist()
    except:
        feature_names = []
        for name, trans, cols in fitted_prep.transformers_:
            if name == "cat":
                ohe = trans
                cats = ohe.categories_
                for c_name, c_vals in zip(categorical_cols, cats):
                    for v in c_vals:
                        feature_names.append(f"{c_name}_{v}")
            elif name == "num":
                feature_names += numeric_cols

    fig, ax = plt.subplots(figsize=(16, 10))
    plot_tree(
        fitted_dt,
        feature_names=feature_names,
        class_names=fitted_dt.classes_,
        filled=True,
        impurity=True,
        rounded=True,
        ax=ax
    )

    metrics_text = (
        f"Test Accuracy: {accuracy:.3f}\n"
        f"Number of Leaves: {num_leaves}\n"
        f"Max Depth: {'' if max_depth is None else max_depth}\n"
        f"Min Samples/Leaf: {min_samples_leaf}\n"
        f"CCP Alpha: {ccp_alpha}\n"
        f"Test Size: {test_size}\n"
        f"Random State: {random_state}"
    )

    plt.gcf().text(
        0.01, 0.99, metrics_text,
        ha='left', va='top',
        fontsize=12,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='black')
    )

    ax.set_title("Decision Tree (Palmer Penguins)")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    tree_image_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return render(request, "project3/task1_tree.html", {
        "tree_image": tree_image_b64,
    })


# task 2: lambda slider (ccp_alpha)
def task2_page(request):
    random_state = 42
    test_size = 0.2
    min_samples_leaf = 1

    X, y, preprocessor, cat_cols, num_cols = _load_clean_penguins()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train_t = preprocessor.fit_transform(X_train)
    base_dt = DecisionTreeClassifier(random_state=random_state, min_samples_leaf=min_samples_leaf)
    path = base_dt.cost_complexity_pruning_path(X_train_t, y_train)
    max_alpha = float(path.ccp_alphas.max()) if len(path.ccp_alphas) else 0.02
    if max_alpha <= 0:
        max_alpha = 0.02

    context = {
        "defaults": {
            "lambda_init": 0.0,
            "lambda_max": max_alpha,
            "lambda_step": round(max_alpha / 100, 6) if max_alpha > 0 else 0.0002,
            "random_state": random_state,
            "test_size": test_size,
            "min_samples_leaf": min_samples_leaf,
        }
    }
    return render(request, "project3/task2.html", context)


def task2_run(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    def _get_float_from_post(name, default):
        try:
            return float(request.POST.get(name, default))
        except:
            return default

    def _get_int_from_post(name, default):
        try:
            return int(request.POST.get(name, default))
        except:
            return default

    lam = _get_float_from_post("lambda", 0.0)
    random_state = _get_int_from_post("random_state", 42)
    test_size = _get_float_from_post("test_size", 0.2)
    min_samples_leaf = _get_int_from_post("min_samples_leaf", 1)

    X, y, preprocessor, cat_cols, num_cols = _load_clean_penguins()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = _dt_pipeline(
        random_state=random_state,
        max_depth=None,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=max(lam, 0.0),
        preprocessor=preprocessor,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    fitted_prep = clf.named_steps["preprocessor"]
    fitted_dt = clf.named_steps["classifier"]
    num_leaves = fitted_dt.get_n_leaves()
    depth = getattr(fitted_dt, "tree_", None).max_depth if getattr(fitted_dt, "tree_", None) is not None else None

    loss = 1.0 - float(accuracy)
    objective = loss + float(lam) * float(num_leaves)

    feature_names = _feature_names_from_preprocessor(fitted_prep, cat_cols, num_cols)
    tree_image_b64 = _plot_tree_image(fitted_dt, feature_names)

    return JsonResponse({
        "accuracy": round(float(accuracy), 6),
        "num_leaves": int(num_leaves),
        "depth": None if depth is None else int(depth),
        "lambda": float(lam),
        "objective": round(float(objective), 6),
        "tree_image": tree_image_b64,
    })


# task 3: logistic regression + sparsity
def task3_index(request):
    context = {
        "defaults": {
            "lambda_min": 0.0001,
            "lambda_max": 50.0,
            "lambda_init": 0.1,
            "lambda_step": 0.1,
            "test_size": 0.2,
            "random_state": 42,
        }
    }
    return render(request, "project3/task3.html", context)


def task3_run(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    try:
        lam = float(request.POST.get("lambda", 0.01))
        test_size = float(request.POST.get("test_size", 0.2))
        random_state = int(request.POST.get("random_state", 42))
    except Exception as e:
        return JsonResponse({"error": str(e)})

    penguins = load_penguins().dropna().reset_index(drop=True)
    X = penguins.drop("species", axis=1)
    y = penguins["species"]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    C_value = 1.0 / lam if lam > 0 else 1e6
    clf = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            penalty="l1", solver="saga", multi_class="multinomial",
            C=C_value, max_iter=5000, random_state=random_state))
    ])

    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))

    coef = clf.named_steps["classifier"].coef_
    used_features = int(np.sum(np.any(coef != 0, axis=0)))

    ell = 1 - acc
    obj = ell + lam * used_features
    C_value = 1.0 / lam if lam > 0 else 1e6
    C_value = max(min(C_value, 1e6), 1e-6)

    return JsonResponse({
        "accuracy": acc,
        "num_features": used_features,
        "objective": obj,
        "lambda": lam,
    })


# task 4: counterfactual examples
def mad_weighted_l1(x, candidates, X_all):
    mads = np.median(np.abs(X_all - np.median(X_all, axis=0)), axis=0)
    mads[mads == 0] = 1.0
    return np.sum(np.abs(candidates - x) / mads, axis=1)


def task4(request):
    df = load_penguins().dropna().reset_index(drop=True)
    y = df["species"]
    X = pd.get_dummies(df.drop("species", axis=1))

    labels = ["Adelie", "Chinstrap", "Gentoo"]

    clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
    clf.fit(X, y)

    counterfactuals = None
    selected_label = None

    if request.method == "POST":
        try:
            example_id = int(request.POST.get("example_id", 0))
            selected_label = request.POST.get("target_label")
        except:
            example_id, selected_label = 0, None

        example_id = max(0, min(example_id, len(X) - 1))

        x = X.iloc[example_id].values.reshape(1, -1)
        N = 2000
        counterfactuals = []

        for scale in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
            noise = np.random.normal(0, scale, size=(N, X.shape[1]))
            candidates = x + noise
            preds = clf.predict(candidates)
            valid_idx = np.where(preds == selected_label)[0]
            if valid_idx.size:
                valid_cands = candidates[valid_idx]
                dists = mad_weighted_l1(x, valid_cands, X.values)
                order = np.argsort(dists)[:5]
                for i in order:
                    counterfactuals.append({
                        "distance": float(dists[i]),
                        "features": dict(zip(X.columns, valid_cands[i]))
                    })
                break

    return render(request, "project3/task4.html", {
        "labels": labels,
        "max_index": len(X) - 1,
        "counterfactuals": counterfactuals,
        "selected_label": selected_label,
    })
