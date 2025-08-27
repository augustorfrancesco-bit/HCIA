import os
import pandas as pd
from django.conf import settings
from django.http import HttpResponse
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def frange(start, stop, step):
    value = start
    while value <= stop:
        yield round(value, 4)
        value += step


def upload_and_train(request):
    context = {}
    csv_path = os.path.join(settings.MEDIA_ROOT, "uploaded.csv")

    # CSV Upload
    if request.method == "POST" and "upload_csv" in request.POST:
        csv_file = request.FILES.get("csv_file")
        if not csv_file:
            return HttpResponse("No file selected.")

        # Making sure it is a CSV file
        if not csv_file.name.endswith(".csv"):
            return HttpResponse("Please upload a .csv file.")

        fs = FileSystemStorage(location=settings.MEDIA_ROOT)

        # overwrite existing file
        if fs.exists("uploaded.csv"):
            fs.delete("uploaded.csv")

        filename = fs.save("uploaded.csv", csv_file)

        # read csv
        df = pd.read_csv(fs.path(filename), encoding="utf-8-sig")
        context["table"] = df.to_html(
            classes="table table-striped", index=False
        )

        return render(request, "project1/upload_and_train.html", context)

    # Training
    if request.method == "POST" and "train_classifier" in request.POST:
        if not os.path.exists(csv_path):
            return HttpResponse("Please upload a dataset first.")
        # parameters with default options
        test_size = float(request.POST.get("test_size", 0.2))
        c_start = float(request.POST.get("c_start", 0.5))
        c_end = float(request.POST.get("c_end", 2.0))
        c_step = float(request.POST.get("c_step", 0.5))
        iter_start = int(request.POST.get("iter_start", 100))
        iter_end = int(request.POST.get("iter_end", 500))
        iter_step = int(request.POST.get("iter_step", 100))

        # read dataset
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        df.columns = df.columns.str.strip()

        if not {"review", "sentiment"}.issubset(df.columns):
            return HttpResponse(
                f"CSV must contain 'review' and 'sentiment' columns. Found: {df.columns.tolist()}"
            )
        X, y = df["review"], df["sentiment"]

        # split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        # vectorize text
        vectorizer = TfidfVectorizer(max_features=5000)
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        results = []
        for C in frange(c_start, c_end, c_step):
            for max_iter in range(iter_start, iter_end + 1, iter_step):
                model = LogisticRegression(C=C, max_iter=max_iter)
                model.fit(X_train_vec, y_train)

                y_pred = model.predict(X_test_vec)
                acc = accuracy_score(y_test, y_pred)
                report = classification_report(
                    y_test, y_pred, output_dict=True
                )
                f1_weighted = report["weighted avg"]["f1-score"]

                results.append(
                    {
                        "C": C,
                        "max_iter": max_iter,
                        "accuracy": acc,
                        "f1_weighted": f1_weighted,
                    }
                )
        return render(
            request,
            "project1/results.html",
            {"results": results, "test_size": test_size},
        )
    return render(request, "project1/upload_and_train.html", context)
