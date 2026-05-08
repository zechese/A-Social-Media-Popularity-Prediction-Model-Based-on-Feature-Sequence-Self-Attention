from datetime import datetime
import os


class RunLogger:
    def __init__(self, log_dir, prefix):
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"{prefix}_{timestamp}.log")

    def log(self, message=""):
        text = str(message)
        print(text)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
