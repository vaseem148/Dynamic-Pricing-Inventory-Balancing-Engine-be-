"""Settings from the environment, typed and checked. A value that cannot be read stops the start; it never falls back to
an open development mode."""

import os
from functools import lru_cache
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_SECRET = "development-only-secret-0123456789-abcdef"  # noqa: S105 - refused in production
DEV_DATABASE_URL = "postgresql://thaman:thaman@127.0.0.1:55020/thaman"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class Env(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    env: Literal["development", "test", "production"] = "development"
    app_version: str = Field(default="1.0.0", max_length=40)
    host: str = "127.0.0.1"
    port: int = Field(default=4020, ge=1, le=65535)

    database_url: str = DEV_DATABASE_URL
    db_pool_size: int = Field(default=6, ge=2, le=50)

    # Turns the addresses of visitors into marks for the limits: the addresses themselves are never stored.
    secret_key: str = DEV_SECRET

    # The web site: allowed as the origin of writes and of the live stream (comma separated).
    web_origins: str = "http://localhost:3020"
    # The address of this API as a browser sees it, for the live stream.
    public_url: str = "http://localhost:4020"
    # The same random string as in the web server. With it the API believes the visitor's address that the web server
    # passes on. Without it, PROXY_HOPS says how many proxies stand in front (each adds one X-Forwarded-For entry).
    proxy_secret: str | None = None
    proxy_hops: int = Field(default=0, ge=0, le=5)

    # A day of the market in seconds of our time, while somebody looks.
    seconds_per_day: int = Field(default=120, ge=5, le=86_400)
    # `fake` answers in the place of the science: small made-up numbers, for the tests of the service.
    science: Literal["real", "fake"] = "real"

    log_format: Literal["console", "json"] = "console"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def _refuse_unclear(self) -> Self:
        host = urlsplit(self.database_url).hostname or ""
        if self.env == "production":
            if self.secret_key == DEV_SECRET or len(self.secret_key) < 32:
                raise ValueError("SECRET_KEY must be a random string of 32 or more characters")
            if self.database_url == DEV_DATABASE_URL:
                raise ValueError("DATABASE_URL is required in production")
            if self.proxy_secret is not None and len(self.proxy_secret) < 32:
                raise ValueError("PROXY_SECRET must have 32 or more characters")
            if self.science != "real":
                raise ValueError("SCIENCE=fake is only for tests")
        elif host not in LOCAL_HOSTS and "env" not in self.model_fields_set:
            # Somebody deployed this and forgot ENV. Development mode has a public secret.
            raise ValueError("The database is not on this computer: set ENV to production or development")
        return self

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def allowed_origins(self) -> frozenset[str]:
        return frozenset(o.strip().rstrip("/") for o in self.web_origins.split(",") if o.strip())


@lru_cache
def get_env() -> Env:
    # One thread for linear algebra: the matrices are small, and many threads on them are forty times slower.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # The tests must not depend on what a developer has in .env.
    return Env(_env_file=None) if os.environ.get("ENV") == "test" else Env()
