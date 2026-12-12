"""Local SwanLab runs paired with Lightning's versioned CSV logs."""

from argparse import Namespace
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path

from lightning.pytorch.loggers import CSVLogger, Logger
from lightning.pytorch.loggers.logger import rank_zero_experiment
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from .swanlab_store import PROJECT, registry_lock, shared_log_dir


def training_loggers(folder, stage, *, tag=str):
    # The first logger owns the CSV path used in validation reports.
    csv = CSVLogger(folder, name="logs", version=None)
    return [csv, LocalSwanLabLogger(folder, stage, version=csv.version, tag=tag)]


def swanlab_session(trainer):
    """Keep fit and an optional final validate in the same local experiment."""
    return next((log for log in trainer.loggers if isinstance(log, LocalSwanLabLogger)), nullcontext())


class LocalSwanLabLogger(Logger):
    name = PROJECT

    def __init__(self, folder, stage, *, version, tag=str):
        super().__init__()
        folder = Path(folder)
        self._version = version
        self._experiment_name = f"{folder.name[:64]}-{stage}-v{version}"
        self._tag = tag
        self._run = None
        self._in_session = False

    @property
    def version(self):
        return self._version

    @property
    def log_dir(self):
        return str(shared_log_dir())

    @property
    @rank_zero_experiment
    def experiment(self):
        if self._run is None:
            # The SDK otherwise catches the dashboard import error in a callback.
            if find_spec("swanboard") is None:
                raise ModuleNotFoundError("Local logging requires swanlab[dashboard]. See docs/swanlab.md")
            import swanlab
            from swanlab.deprecated.local import LocalCallbacker

            directory = shared_log_dir()
            lock = registry_lock(directory)
            with lock:
                self._run = swanlab.init(
                    project=self.name, name=self._experiment_name, log_dir=str(directory),
                    mode="local", parallel="none",
                    # Avoid inherited HTTP callbacks and invoking package managers.
                    settings={"integration": {"webhook": {"url": ""}},
                              "probe": {"requirements": False}},
                )
            # In 0.10.7 a background thread registers each new metric with
            # several queries. Concurrent registrations can drop a whole batch.
            # Lock this run's registration only, leaving point writes parallel.
            for callback in self._run._callbacker.registered_callbacks:
                if isinstance(callback, LocalCallbacker):
                    callback._create_column = lock(callback._create_column)
        return self._run

    @rank_zero_only
    def log_hyperparams(self, params):
        self.experiment.config.update(vars(params) if isinstance(params, Namespace) else dict(params))

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        self.experiment.log({self._tag(key): value for key, value in metrics.items()}, step=step)

    def __enter__(self):
        self._in_session = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._in_session = False
        self.finalize("success" if exc is None else "failed", error=exc)

    @rank_zero_only
    def finalize(self, status, *, error=None):
        # Lightning finalizes after *each* loop, including fit before validate.
        if self._run is None or self._in_session:
            return
        run, self._run = self._run, None
        if status == "success":
            run.finish()
        else:
            interrupted = status == "aborted" or isinstance(error, KeyboardInterrupt)
            run.finish(state="aborted" if interrupted else "crashed",
                       error=repr(error) if error is not None else f"Lightning status: {status}")
