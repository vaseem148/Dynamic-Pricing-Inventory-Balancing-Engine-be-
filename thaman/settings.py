"""Django settings. Everything that differs between places comes from `thaman.env`."""

from urllib.parse import parse_qsl, unquote, urlsplit

import structlog
from structlog.typing import Processor

from thaman.env import get_env

env = get_env()


def database(url: str) -> dict[str, object]:
    parts = urlsplit(url)
    if parts.scheme not in {"postgres", "postgresql"} or not parts.hostname:
        raise ValueError("DATABASE_URL has to look like postgresql://user:password@host:5432/name")
    return {
        "ENGINE": "django.db.backends.postgresql",
        "HOST": parts.hostname,
        "PORT": parts.port or 5432,
        "NAME": unquote(parts.path.lstrip("/")),
        "USER": unquote(parts.username or ""),
        "PASSWORD": unquote(parts.password or ""),
        "CONN_HEALTH_CHECKS": True,  # a small database goes to sleep, and its connections with it
        "OPTIONS": {
            **dict(parse_qsl(parts.query)),
            "pool": {"min_size": 1, "max_size": env.db_pool_size, "timeout": 10},
        },
    }


SECRET_KEY = env.secret_key
DEBUG = False  # errors are problem documents in every environment; the log has the details
ALLOWED_HOSTS = ["*"]  # no page is built from the Host header; the origin of every write is checked instead
APPEND_SLASH = False

INSTALLED_APPS = [
    "django.contrib.postgres",
    "procrastinate.contrib.django",
    "thaman.desks",
]
PROCRASTINATE_AUTODISCOVER_MODULE_NAME = None  # the jobs are named one by one:
PROCRASTINATE_IMPORT_PATHS = ["thaman.night.jobs", "thaman.desk.jobs"]
MIDDLEWARE: list[str] = []
ROOT_URLCONF = "thaman.urls"
ASGI_APPLICATION = "thaman.asgi.application"

DATABASES = {"default": database(env.database_url)}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LANGUAGE_CODE = "en"
USE_I18N = False
USE_TZ = True
TIME_ZONE = "UTC"  # instants are UTC; "today" is the day in Dubai, see thaman/common/clock.py

DATA_UPLOAD_MAX_MEMORY_SIZE = 1_000_000

_shared: list[Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.processors.add_log_level,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
]
structlog.configure(
    processors=[*_shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.make_filtering_bound_logger(env.log_level),
)
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "structured": {
            "()": structlog.stdlib.ProcessorFormatter,
            "foreign_pre_chain": _shared,
            "processors": [
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                structlog.processors.JSONRenderer()
                if env.log_format == "json"
                else structlog.dev.ConsoleRenderer(colors=False),
            ],
        }
    },
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "structured"}},
    "root": {"handlers": ["console"], "level": env.log_level},
}
