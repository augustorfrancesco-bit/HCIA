import os
import pickle
import pandas as pd
from django.conf import settings
from django.shortcuts import render, redirect
from django.http import HttpResponse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from . import active_learning as al

DATA_PATH = os.path.join(settings.MEDIA_ROOT, "uploaded.csv")
MODEL_PATH = os.path.join(settings.BASE_DIR, "project2", "classifier.pkl")
VECTORIZER_PATH = os.path.join(settings.BASE_DIR, "project2", "vectorizer.pkl")

def get_dataset():
    """
    Load dataset. If user uploaded one, use it. 
    Otherwise, fall back to IMDB dataset (will cache it).
    """
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    else:
        from datasets import load_dataset  # type: ignore # lazy import so django doesn’t crash if not installed

        dataset = load_dataset("imdb")
        df = pd.DataFrame({
            "review": dataset["train"]["text"] + dataset["test"]["text"],
            "sentiment": (
                ["pos" if l == 1 else "neg" for l in dataset["train"]["label"]] +
                ["pos" if l == 1 else "neg" for l in dataset["test"]["label"]]
            )
        })
        os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
        df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    return df

# Task 1: plain supervised learning
def index(request):
    return render(request, "project2/index.html")

def train_classifier(request):
    df = get_dataset()
    X, y = df["review"], df["sentiment"]

    # simple train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # text -> vectors
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    # basic logistic regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # save model + vectorizer
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    # evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # add an extra f1_score key because easier for templates
    for label, metrics in report.items():
        if isinstance(metrics, dict) and "f1-score" in metrics:
            metrics["f1_score"] = metrics["f1-score"]

    return render(request, "project2/results.html", {
        "accuracy": acc,
        "report": report,
        "mode": "Trained"
    })


def load_classifier(request):
    # make sure we have something saved
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return HttpResponse("No saved model found. Please train first.")

    df = get_dataset()
    X, y = df["review"], df["sentiment"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    X_test_vec = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    for label, metrics in report.items():
        if isinstance(metrics, dict) and "f1-score" in metrics:
            metrics["f1_score"] = metrics["f1-score"]

    return render(request, "project2/results.html", {
        "accuracy": acc,
        "report": report,
        "mode": "Loaded"
    })

# Task 2: interactive active learning
def task2_index(request):
    strategies = [
        "random", "least_confidence", "margin", "entropy",
        "density", "cluster", "diversity", "combined"
    ]
    return render(request, "project2/task2_index.html", {"strategies": strategies})


def task2_start(request):
    df = get_dataset()
    X, y = df["review"].tolist(), df["sentiment"].tolist()

    # split into pool/test
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # pull params from form
    seed_size = int(request.POST.get("seed_size", 10))
    batch_size = int(request.POST.get("batch_size", 10))
    strategy = request.POST.get("strategy", "least_confidence")
    labeled_idx = list(range(seed_size))
    unlabeled_idx = list(range(seed_size, len(X_pool)))

    # keep things in session (quick and dirty, but works for demos)
    request.session["X_pool"] = X_pool
    request.session["y_pool"] = y_pool
    request.session["X_test"] = X_test
    request.session["y_test"] = y_test
    request.session["labeled_idx"] = [int(i) for i in labeled_idx]
    request.session["unlabeled_idx"] = [int(i) for i in unlabeled_idx]
    request.session["batch_size"] = batch_size
    request.session["strategy"] = strategy

    return redirect("project2:task2_step")


def task2_step(request):
    X_pool = request.session["X_pool"]
    y_pool = request.session["y_pool"]
    X_test = request.session["X_test"]
    y_test = request.session["y_test"]
    labeled_idx = request.session["labeled_idx"]
    unlabeled_idx = request.session["unlabeled_idx"]
    batch_size = request.session["batch_size"]
    strategy = request.session["strategy"]
    # collect current labeled samples
    X_labeled = [X_pool[i] for i in labeled_idx]
    y_labeled = [y_pool[i] for i in labeled_idx]
    # vectorize again each step (not super efficient, but fine for now)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_labeled_vec = vectorizer.fit_transform(X_labeled)
    X_test_vec = vectorizer.transform(X_test)
    X_unlabeled_vec = vectorizer.transform([X_pool[i] for i in unlabeled_idx])

    model = LogisticRegression(max_iter=1000)
    model.fit(X_labeled_vec, y_labeled)
    y_pred_test = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred_test)
    report = classification_report(y_test, y_pred_test, output_dict=True)

    for label, metrics in report.items():
        if isinstance(metrics, dict) and "f1-score" in metrics:
            metrics["f1_score"] = metrics["f1-score"]

    # choose query strategy
    strategy_func = {
        "random": al.random_sampling,
        "least_confidence": al.least_confidence_sampling,
        "margin": al.margin_sampling,
        "entropy": al.entropy_sampling,
        "density": al.density_sampling,
        "cluster": al.cluster_sampling,
        "diversity": al.diversity_sampling,
        "combined": al.combined_sampling,
    }.get(strategy, al.random_sampling)

    query_indices = strategy_func(model, X_unlabeled_vec, unlabeled_idx, batch_size)

    # update pools
    labeled_idx.extend(query_indices)
    unlabeled_idx = [idx for idx in unlabeled_idx if idx not in query_indices]

    request.session["labeled_idx"] = [int(i) for i in labeled_idx]
    request.session["unlabeled_idx"] = [int(i) for i in unlabeled_idx]

    return render(request, "project2/task2_step.html", {
        "accuracy": acc,
        "report": report,
        "mode": f"AL Step - Strategy: {strategy}",
        "labeled_count": len(labeled_idx),
        "remaining_count": len(unlabeled_idx)
    })


def task3_simulation(request):
    df = get_dataset()
    X, y = df["review"].tolist(), df["sentiment"].tolist()

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    seed_size = int(request.GET.get("seed_size", 20))
    batch_size = int(request.GET.get("batch_size", 20))
    max_iterations = int(request.GET.get("max_iter", 20))
    strategy = request.GET.get("strategy", "least_confidence")

    labeled_idx = list(range(seed_size))
    unlabeled_idx = list(range(seed_size, len(X_pool)))

    accuracies = []

    for _ in range(max_iterations):
        X_labeled = [X_pool[i] for i in labeled_idx]
        y_labeled = [y_pool[i] for i in labeled_idx]

        vectorizer = TfidfVectorizer(max_features=5000)
        X_labeled_vec = vectorizer.fit_transform(X_labeled)
        X_test_vec = vectorizer.transform(X_test)
        X_unlabeled_vec = vectorizer.transform([X_pool[i] for i in unlabeled_idx])

        model = LogisticRegression(max_iter=1000)
        model.fit(X_labeled_vec, y_labeled)

        y_pred_test = model.predict(X_test_vec)
        acc = accuracy_score(y_test, y_pred_test)
        accuracies.append(acc)

        if acc >= 0.90 or not unlabeled_idx:  # stop early if we're good enough
            break

        # pick next batch
        if strategy == "random":
            query_indices = al.random_sampling(unlabeled_idx, batch_size)
        elif strategy == "least_confidence":
            query_indices = al.least_confidence_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "margin":
            query_indices = al.margin_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "entropy":
            query_indices = al.entropy_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "density":
            query_indices = al.density_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "cluster":
            query_indices = al.cluster_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "diversity":
            query_indices = al.diversity_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        elif strategy == "combined":
            query_indices = al.combined_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size)
        else:
            query_indices = al.random_sampling(unlabeled_idx, batch_size)

        # simulate annotation
        labeled_idx.extend(query_indices)
        unlabeled_idx = [idx for idx in unlabeled_idx if idx not in query_indices]

    final_report = classification_report(y_test, y_pred_test, output_dict=True)
    for label, metrics in final_report.items():
        if isinstance(metrics, dict) and "f1-score" in metrics:
            metrics["f1_score"] = metrics["f1-score"]

    return render(request, "project2/task3_results.html", {
        "accuracies": accuracies,
        "final_accuracy": accuracies[-1],
        "iterations": len(accuracies),
        "report": final_report,
        "strategy": strategy
    })


def project2_index(request):
    return render(request, "project2/index.html")
