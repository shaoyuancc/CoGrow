"""The interface of the task: what is measured, what the controllers see, and how their outputs move the robot.

All tensors have one row per scene and are on self.device. obs is the observation that the brief of the workcell describes, with a first dimension for the scenes.
CoGrow trains the controllers, and its planner decides from the metrics which skills there are, in which order, and what each is rewarded for.
"""
import torch


class Interface:
    # name -> what it says, for the planner. Every metric is from 0 to 1, and larger means further. Rewards, conditions and branches can only use these
    METRICS = {}
    FEATURES = []  # A name for every number that the controllers see. Scale them to about -1 to 1
    ACTIONS = []  # A name for every number that the controllers put out, each from -1 to 1
    STEPS = 5  # Control steps for which one output of the controller holds
    ROUND_SECONDS = 20.0  # A round that takes longer has failed
    ROUNDS = None  # After so many rounds that succeeded in a row, the scene starts again in training. None: it never does because of that
    PRIOR = None  # {metric: weight}, the rewards of the first skill. None: the same weight for all. They must not sum to more than 1
    FACTS = """"""  # What the planner should know about the task and the robot besides the names above
    EXTRA_FILES = ()  # Files next to this one that it needs

    def __init__(self, model, settings, scenes, device):
        """model is the MuJoCo model. What a scene has to remember goes into tensors with one row per scene, as attributes of self, such as
        self.target = torch.zeros(scenes, dtype=torch.long, device=device). They are saved and restored with the scene."""
        self.device = device

    def reset(self, which, obs):
        """The scenes marked in which (scenes, bool) have just started. Clear what they remember."""

    def begin(self, which, obs):
        """A new round begins in the marked scenes, after a reset or after the round before has ended. A round is one pass through the skill tree, and the final policy
        goes on with the next round until its time is over. When a round begins, success must not be true already."""

    def look(self, obs):
        """What there is to see and to measure now. This must not change what a scene remembers."""
        return {"features": None,  # scenes x features
                "metrics": {},  # name -> scenes
                "success": None,  # scenes, bool: the round has reached its goal. The planner cannot change this
                "failure": None}  # scenes, bool: the round cannot succeed any more. It ends without a reward

    def act(self, action, obs):
        """Called at every control step with the last output of the controller (scenes x actions, -1 to 1). Returns the command for the robot, scenes x numbers."""
        raise NotImplementedError
