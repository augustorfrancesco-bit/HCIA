from django.urls import path
from . import views

app_name = "project1"

urlpatterns = [
    path("", views.upload_and_train, name="index"), 
]
