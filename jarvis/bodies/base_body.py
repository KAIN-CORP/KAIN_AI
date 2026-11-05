"""Minimal abstract body interface for sensors and actuators."""

from abc import ABC, abstractmethod


class BaseBody(ABC):
    @abstractmethod
    def sensors(self) -> dict: ...

    @abstractmethod
    def actuators(self) -> dict: ...

    @abstractmethod
    def execute(self, action: dict) -> dict: ...

    @abstractmethod
    def stop(self) -> None: ...

