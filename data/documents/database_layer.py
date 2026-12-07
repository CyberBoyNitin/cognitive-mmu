"""Database access layer for the example application."""

from dataclasses import dataclass


@dataclass
class PoolSettings:
    max_connections: int = 16
    idle_timeout_seconds: int = 30


class ConnectionPool:
    """Reuse open database connections across incoming requests."""

    def __init__(self, settings: PoolSettings) -> None:
        self.settings = settings
        self._idle: list[object] = []
        self._active = 0

    def acquire(self) -> object:
        if self._idle:
            return self._idle.pop()
        if self._active >= self.settings.max_connections:
            raise RuntimeError("connection pool exhausted")
        self._active += 1
        return object()

    def release(self, connection: object) -> None:
        self._idle.append(connection)


# The pool is created once at startup and shared by all request handlers.
# Connections that exceed the idle timeout are closed by the janitor task.
