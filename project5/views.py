import time
import os
from django.shortcuts import render, redirect
from django.urls import reverse
from django.conf import settings
from django.http import HttpResponse, JsonResponse

from .models import Policy
from . import utils

MEDIA_ROOT = getattr(settings, "MEDIA_ROOT", os.path.join(settings.BASE_DIR, "media"))

# default folder to store policies for project5
POLICY_DIR = os.path.join(MEDIA_ROOT, "project5", "policies")
os.makedirs(POLICY_DIR, exist_ok=True)


def index(request):
    policies = Policy.objects.all().order_by("-created_at")
    return render(request, "project5/index.html", {"policies": policies})


def train_policy(request):
    epochs = int(request.GET.get("epochs", 600))
    n_trajectories = int(request.GET.get("n", 32))
    timestamp = int(time.time())
    name = f"baseline_{timestamp}"
    fname = f"{name}.pt"
    model_path = os.path.join(POLICY_DIR, fname)
    logs, policy = utils.train_policy_torch(model_path,
                                           epochs=epochs,
                                           n_trajectories=n_trajectories,
                                           lr=1e-3)
    pol = Policy.objects.create(name=name, model_path=model_path, accuracy=logs.get("final_avg_reward"))
    return render(request, "project5/train_result.html", {"policy": pol, "logs": logs, "mode": "baseline"})


def train_with_feedback(request):
    try:
        baseline = Policy.objects.latest("created_at")
    except Policy.DoesNotExist:
        return HttpResponse("No baseline policy found. Train baseline first.", status=400)

    if not os.path.exists(baseline.model_path):
        return HttpResponse("Baseline model file missing on disk.", status=500)

    # load baseline policy
    base_policy = utils.load_policy(baseline.model_path)

    # sample pairs and simulate fake user preferences
    pairs = utils.sample_pairs_for_feedback(base_policy, n_pairs=30)
    pref_list = []
    for L, R in pairs:
        winner = utils.fake_user_choice(L, R)
        pref_list.append((L, R, winner))

    # fit Bradley-Terry linear weights
    learned_weights = utils.fit_bradley_terry(pref_list)

    # retrain RLHF starting from baseline
    timestamp = int(time.time())
    name = f"rlhf_{timestamp}"
    fname = f"{name}.pt"
    model_path = os.path.join(POLICY_DIR, fname)
    logs, new_policy = utils.retrain_with_learned_reward(base_policy,
                                                         weights=learned_weights,
                                                         model_path=model_path,
                                                         epochs=600,
                                                         n_trajectories=32,
                                                         kl_beta=0.02)

    pol = Policy.objects.create(name=name, model_path=model_path, accuracy=logs.get("final_avg_reward"))
    return render(request, "project5/train_result.html", {"policy": pol, "logs": logs, "mode": "rlhf", "weights": learned_weights})


def dashboard(request):
    policies = Policy.objects.all().order_by("-created_at")
    baseline = policies.filter(name__startswith="baseline").first()
    rlhf = policies.filter(name__startswith="rlhf").first()

    baseline_epochs, baseline_rewards = utils.safe_load_curves_for_model(baseline.model_path) if baseline else ([], [])
    rlhf_epochs, rlhf_rewards = utils.safe_load_curves_for_model(rlhf.model_path) if rlhf else ([], [])

    context = {
        "baseline": baseline,
        "rlhf": rlhf,
        "baseline_epochs": baseline_epochs,
        "baseline_rewards": baseline_rewards,
        "rlhf_epochs": rlhf_epochs,
        "rlhf_rewards": rlhf_rewards,
    }
    return render(request, "project5/dashboard.html", context)
