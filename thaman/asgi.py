import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "thaman.settings")
application = get_asgi_application()

from thaman.desks.loop import Loop  # noqa: E402 - Django has to be ready

loop = Loop()
loop.start()
