
import logging
import json
from collections import defaultdict
from datetime import datetime, timezone
from threading import Lock


class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        if hasattr(record, "event_data"):
            log_data.update(record.event_data)

        return json.dumps(log_data)


logger = logging.getLogger("zomato_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


class APIMetrics:
    def __init__(self):
        self.lock = Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.endpoint_requests = defaultdict(int)
        self.endpoint_errors = defaultdict(int)
        self.eta_predictions = 0
        self.cancel_predictions = 0
        self.support_requests = 0

    def record_request(self, endpoint, status_code):
        with self.lock:
            self.total_requests += 1
            self.endpoint_requests[endpoint] += 1

            if status_code >= 400:
                self.total_errors += 1
                self.endpoint_errors[endpoint] += 1

    def record_prediction(self, prediction_type):
        with self.lock:
            if prediction_type == "eta":
                self.eta_predictions += 1
            elif prediction_type == "cancel":
                self.cancel_predictions += 1
            elif prediction_type == "support":
                self.support_requests += 1

    def snapshot(self):
        with self.lock:
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "endpoint_requests": dict(self.endpoint_requests),
                "endpoint_errors": dict(self.endpoint_errors),
                "eta_predictions": self.eta_predictions,
                "cancel_predictions": self.cancel_predictions,
                "support_requests": self.support_requests,
            }


metrics = APIMetrics()


def log_event(event, **kwargs):
    logger.info(
        event,
        extra={"event_data": kwargs}
    )
