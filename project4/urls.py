from django.urls import path
from . import views

app_name = "project4"

urlpatterns = [
    path("", views.landing, name="index"),
    path("study/", views.study, name="study"),
    path("download/", views.download_study_pdf, name="download_pdf"),
    path("api/recs", views.api_recs, name="api_recs"),
    path("delete-data/", views.delete_data, name="delete_data"),
]
