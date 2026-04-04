from __future__ import annotations

from typing import Any

import pandas as pd


class InMemoryDataStore:
    def __init__(self) -> None:
        self.user_data: dict[str, pd.DataFrame] = {}

    def save_user_transactions(self, user_id: str, df: pd.DataFrame) -> None:
        self.user_data[user_id] = df.copy()

    def get_user_transactions(self, user_id: str) -> pd.DataFrame:
        if user_id not in self.user_data:
            return pd.DataFrame()
        return self.user_data[user_id].copy()

    def get_all_transactions(self) -> pd.DataFrame:
        if not self.user_data:
            return pd.DataFrame()
        return pd.concat(self.user_data.values(), ignore_index=True)

    def user_exists(self, user_id: str) -> bool:
        return user_id in self.user_data