from django.urls import path
from . import views

app_name = "project5"

urlpatterns = [
    path("", views.index, name="index"),
    path("train/", views.train_policy, name="train_policy"),
    path("train_with_feedback/", views.train_with_feedback, name="train_with_feedback"),
    path("dashboard/", views.dashboard, name="dashboard"),
]
