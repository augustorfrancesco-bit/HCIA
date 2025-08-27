from django.db import models

from django.db import models

class Policy(models.Model):
    name = models.CharField(max_length=200)
    model_path = models.CharField(max_length=500)
    created_at = models.DateTimeField(auto_now_add=True)
    accuracy = models.FloatField(null=True, blank=True)

    def __str__(self):
        return f"{self.name} ({self.created_at:%Y-%m-%d %H:%M})"


class TrainingRun(models.Model):
    KIND_CHOICES = (
        ("reinforce", "Reinforce"),
        ("rlhf", "RLHF"),
    )
    policy = models.ForeignKey(Policy, on_delete=models.CASCADE)
    kind = models.CharField(max_length=16, choices=KIND_CHOICES)
    avg_reward = models.FloatField(default=0.0)
    organic_rate = models.FloatField(default=0.0)  # ratio of episodes that picked organic cheese
    normal_rate = models.FloatField(default=0.0)   # ratio of episodes that picked normal cheese
    trap_rate = models.FloatField(default=0.0)     # ratio of episodes that hit trap
    reward_epochs = models.JSONField(default=list) # list of epoch indexes
    reward_values = models.JSONField(default=list) # list of avg rewards by epoch
    notes = models.TextField(blank=True, default="")

    def __str__(self):
        return f"{self.kind} — {self.policy.name}"


class Preference(models.Model):
    left_traj = models.JSONField()
    right_traj = models.JSONField()
    winner = models.CharField(max_length=1, choices=(("L", "Left"), ("R", "Right")))


class LearnedReward(models.Model):
    weights = models.JSONField(default=list)
    notes = models.TextField(blank=True, default="")
