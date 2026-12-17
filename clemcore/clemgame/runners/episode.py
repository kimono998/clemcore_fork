import threading
from contextlib import nullcontext
from typing import List, ContextManager

from clemcore.backends import Model
from clemcore.clemgame.envs.pettingzoo.master import GameMasterEnv


class RunStopped(BaseException):
    """Raised in a thread that tries to continue after the run has stopped. Ends the thread quietly."""


class RunLock:
    """The lock of a parallel run. Once stopped, taking it raises RunStopped: no more turns, callbacks or files."""

    def __init__(self):
        self._lock = threading.Lock()
        self.stopped = False

    def stop(self):
        self.stopped = True

    def __enter__(self):
        self._lock.acquire()
        if self.stopped:
            self._lock.release()
            raise RunStopped()

    def __exit__(self, *exc):
        self._lock.release()


def play_episode(game_env: GameMasterEnv, row: dict, player_models: List[Model], lock: ContextManager = None):
    """Play one game instance from start to end, shared by the sequential and the parallel runner.

    Everything but the player's reply runs under the lock (if given), so that game code and callbacks of
    different episodes never run at the same time. Only the wait for the model overlaps.
    """
    lock = lock or nullcontext()
    with lock:
        game_env.reset(options={
            "player_models": player_models,
            "experiment": row["experiment"],
            "game_instance": row["game_instance"]
        })
        for model in player_models:
            model.reset()  # this is mainly to notify slurk backends; other models are state-less anyway
    for agent_id in game_env.agent_iter():  # when there is no agent left, the episode is done
        with lock:
            context, reward, termination, truncation, info = game_env.last(observe=True)
            player = game_env.player_by_agent_id[agent_id]
        if termination or truncation:
            # None actions remove the agent from the game during step(None)
            # This is essential to observe the final reward, e.g., for the describer, when the guesser wins
            response = None
        else:
            try:
                response = player(context)
            except Exception as e:
                # The env only reports errors raised in its own methods, so we report a failed request here
                with lock:
                    game_env.callbacks.on_game_end(game_env.game_master, game_env.game_instance, e)
                raise
        with lock:
            game_env.step(response)
