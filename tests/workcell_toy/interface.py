"""The interface of the made-up workcell."""
import torch


class Interface:
    METRICS = {"near_object": "1 where the point is at the object", "held": "1 while the object is held", "near_target": "1 where the object is at the target"}
    FEATURES = ["object_x", "object_y", "target_x", "target_y", "held"]
    ACTIONS = ["speed_x", "speed_y"]
    STEPS = 2
    ROUND_SECONDS = 4.0
    FACTS = "A point carries objects to a target."

    def __init__(self, model, settings, scenes, device):
        self.speed, self.delivered = settings["speed"], torch.zeros(scenes, dtype=torch.long, device=device)

    def reset(self, which, obs):
        self.delivered[which] = 0

    def begin(self, which, obs):
        self.delivered = torch.where(which, obs["delivered"], self.delivered)

    def look(self, obs):
        near = lambda a, b: 1 - (obs[a] - obs[b]).norm(dim=1) / 3
        return {"features": torch.cat([obs["object"] - obs["at"], obs["target"] - obs["at"], obs["held"][:, None].float()], 1),
                "metrics": {"near_object": near("at", "object"), "held": obs["held"].float(), "near_target": near("object", "target")},
                "success": obs["delivered"] > self.delivered, "failure": torch.zeros_like(obs["held"])}

    def act(self, action, obs):
        return action * self.speed
