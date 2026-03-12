from enum import Enum

class GoalSelectionStrategy(Enum):
    FUTURE = 0
    FINAL = 1
    EPISODE = 2

KEY_TO_GOAL_STRATEGY = {
    "future": GoalSelectionStrategy.FUTURE,
    "final": GoalSelectionStrategy.FINAL,
    "episode": GoalSelectionStrategy.EPISODE,
}