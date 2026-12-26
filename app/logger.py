import json
import os
from datetime import datetime
from typing import Any, Dict, List


class JsonActionLogger:
    """Логгер действий пользователя в структурированный JSON-файл."""

    def __init__(self, log_dir: str = "logs", filename: str = "user_actions.json"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.filepath = os.path.join(self.log_dir, filename)
        self._init_file()

    def _init_file(self) -> None:
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    def log(self, action: str, status: str = "SUCCESS", details: Dict[str, Any] = None) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": action,
            "status": status,
            "details": details or {}
        }
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            data = []

        data.append(entry)

        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return entry

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data[-limit:]
        except Exception:
            return []

    def clear_logs(self) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
