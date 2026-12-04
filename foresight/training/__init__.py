"""Lightning tasks for forecasting, shared detection and Event self-supervision."""

from .base import CHECKPOINT_FORMAT
from .detector import DetectorTask
from .predictor import PredictorTask
from .event_ssl import EventSSLTask

__all__ = ["CHECKPOINT_FORMAT", "DetectorTask", "PredictorTask", "EventSSLTask"]
