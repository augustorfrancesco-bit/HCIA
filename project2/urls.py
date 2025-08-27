from django.urls import path
from . import views

app_name = "project2"

urlpatterns = [
    path("", views.index, name="index"),
    path("train_classifier/", views.train_classifier, name="train_classifier"),
    path("load_classifier/", views.load_classifier, name="load_classifier"),

    # Task 2 - Active Learning
    path("task2/", views.task2_index, name="task2_index"),
    path("task2/start/", views.task2_start, name="task2_start"),
    path("task2/step/", views.task2_step, name="task2_step"),
    path("task3/simulation/", views.task3_simulation, name="task3_simulation"),
]
