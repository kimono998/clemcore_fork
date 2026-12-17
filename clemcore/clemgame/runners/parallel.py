import logging
import threading
from typing import List

from tqdm import tqdm

from clemcore.backends import Model
from clemcore.clemgame import GameBenchmarkCallbackList, GameInstances, GameBenchmark
from clemcore.clemgame.envs.pettingzoo.master import GameMasterEnv
from clemcore.clemgame.runners.episode import play_episode

module_logger = logging.getLogger(__name__)
stdout_logger = logging.getLogger("clemcore.run")


def run(game_benchmark: GameBenchmark,
        game_instances: GameInstances,
        player_models: List[Model],
        *,
        callbacks: GameBenchmarkCallbackList,
        batch_size: int
        ):
    """Play up to batch_size episodes at the same time, each in its own thread with its own game master.

    A thread plays one whole episode, then takes the next one. Everything but the wait for a model's reply runs
    under one lock, so game code and callbacks never run at the same time.
    Requires models that accept parallel requests (see Model.supports_parallel_requests).
    """
    assert Model.all_support_parallel_requests(player_models), \
        "Not all player models support parallel requests. Use the sequential runner instead."
    callbacks.on_benchmark_start(game_benchmark)
    lock = threading.Lock()
    rows = iter(game_instances)
    stop = threading.Event()  # set on interrupt: no new episodes
    error_count = 0
    progress = tqdm(total=len(game_instances), desc="Playing game instances")

    def play_rows():
        nonlocal error_count
        while not stop.is_set():
            with lock:
                row = next(rows, None)
            if row is None:
                return
            game_env = GameMasterEnv(game_benchmark, callbacks=callbacks)
            try:
                play_episode(game_env, row, player_models, lock)
            except Exception:  # continue with other instances if something goes wrong
                module_logger.exception(f"{game_benchmark.game_name}: Exception for instance "
                                        f"{row['game_instance']['game_id']} (but continue)")
                with lock:
                    error_count += 1
            with lock:
                progress.update()

    threads = [threading.Thread(target=play_rows) for _ in range(min(batch_size, len(game_instances)))]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    except BaseException:
        stop.set()
        raise
    progress.close()
    if error_count > 0:
        stdout_logger.error(
            f"{game_benchmark.game_name}: '{error_count}' exceptions occurred: See clembench.log for details.")
    callbacks.on_benchmark_end(game_benchmark)
