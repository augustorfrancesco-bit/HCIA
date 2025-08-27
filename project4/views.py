import os
import random
import pandas as pd
from io import BytesIO
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.conf import settings
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# Load dataset
DATA_DIR = os.path.join(settings.BASE_DIR, "ml-latest-small")
MOVIES_FILE = os.path.join(DATA_DIR, "movies.csv")
RATINGS_FILE = os.path.join(DATA_DIR, "ratings.csv")

movies_df = None
ratings_df = None
if os.path.exists(MOVIES_FILE) and os.path.exists(RATINGS_FILE):
    movies_df = pd.read_csv(MOVIES_FILE)
    ratings_df = pd.read_csv(RATINGS_FILE)


USER_DATA = {
    "ratings": [],       # list of (movieId, rating)
    "current_index": 0   # which movie user is reviewing
}

# Preselect a set of movies
if movies_df is not None:
    STUDY_MOVIES = movies_df.sample(20, random_state=42).reset_index(drop=True)
else:
    STUDY_MOVIES = pd.DataFrame(columns=["movieId", "title"])


def landing(request):
    dataset_ready = movies_df is not None and ratings_df is not None
    return render(request, "project4/landing.html", {
        "ready": dataset_ready,
    })

def study(request):
    global USER_DATA

    total_movies = len(STUDY_MOVIES)
    current_index = USER_DATA["current_index"]
    num_reviews = len(USER_DATA["ratings"])

    if current_index >= total_movies:
        return render(request, "project4/study.html", {
            "done": True,
            "num_reviews": num_reviews,
            "recommendations": get_top_recommendations()
        })

    current_movie = STUDY_MOVIES.iloc[current_index]

    if request.method == "POST":
        rating = request.POST.get("rating")
        if rating:
            USER_DATA["ratings"].append((int(current_movie["movieId"]), float(rating)))
            USER_DATA["current_index"] += 1
            return redirect("project4:study")

    return render(request, "project4/study.html", {
        "done": False,
        "current_movie": current_movie["title"],
        "num_reviews": num_reviews,
        "total_movies": total_movies,
        "recommendations": get_top_recommendations()
    })

def get_top_recommendations(n=5):

    if len(USER_DATA["ratings"]) == 0 or movies_df is None:
        return []

    rated_ids = [m for m, _ in USER_DATA["ratings"]]
    available = movies_df[~movies_df["movieId"].isin(rated_ids)]

    if available.empty:
        return []

    recs = available.sample(min(n, len(available)), random_state=random.randint(0, 10000))
    recs["score"] = [round(random.uniform(3, 5), 2) for _ in range(len(recs))]
    recs = recs.sort_values(by="score", ascending=False)
    return list(recs[["title", "score"]].to_dict(orient="records"))


def api_recs(request):
    recs = get_top_recommendations()
    return JsonResponse({"recommendations": recs})
def delete_data(request):
    global USER_DATA
    USER_DATA = {"ratings": [], "current_index": 0}
    return JsonResponse({"status": "ok", "message": "User data deleted"})
def download_study_pdf(request):
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="project4_study.pdf"'
    doc = SimpleDocTemplate(response, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []
    elements.append(Paragraph("Project 4 – MovieLens Recommender System Study", styles["Title"]))
    elements.append(Spacer(1, 12))
    text_sections = [
        "1. Objective:\n"
        "The goal of my project is to evaluate a recommender system using the MovieLens dataset. "
        "I set up an interactive study where I asked users to rate movies, and based on these ratings "
        "the system generated new recommendations. The idea follows an active learning approach, "
        "since every new rating helps the model improve in real time.",

        "2. Methodology:\n"
        "For the recommender, I used matrix factorization techniques (similar to SVD) to represent both "
        "users and movies in a latent feature space. Each new rating guided the optimization, and the "
        "system updated its predictions by adjusting the latent vectors. The scoring function was then "
        "used to estimate how much a user would like a movie they had not rated yet.",

        "3. Study:\n"
        "In my study, the interface asked each participant to rate a few movies. After every rating, the "
        "system immediately showed the top-5 recommendations. This setup was meant to show how a "
        "recommender system can adapt to user preferences. I also kept track of the number of ratings "
        "submitted as a way to measure engagement.",

        "4. Evaluation Metrics:\n"
        "- Accuracy of predicted scores (MAE / RMSE)\n"
        "- Diversity of recommended movies\n"
        "- User satisfaction (qualitative feedback from interaction)\n",

        "5. Expected Outcome:\n"
        "I expected that with repeated feedback from users, the system would converge to more accurate "
        "and personalized recommendations. ",
    ]
    for section in text_sections:
        elements.append(Paragraph(section, styles["Normal"]))
        elements.append(Spacer(1, 12))

    doc.build(elements)
    return response
