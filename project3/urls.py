from django.urls import path
from . import views

app_name = "project3"

urlpatterns = [
    path("", views.index, name="index"),
    path("task1/", views.task1_decision_tree, name="task1"),
    path("task2/", views.task2_page, name="task2"),       
    path("task2/run/", views.task2_run, name="task2_run"),  
    path("task3/", views.task3_index, name="task3"),
    path("task3/run/", views.task3_run, name="task3_run"),       
    path("task4/", views.task4, name="task4"),
]
