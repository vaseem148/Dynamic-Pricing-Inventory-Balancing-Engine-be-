"""The address of the visitor, for the limits. Worked out here and nowhere else."""

import hashlib
import hmac

from django.http import HttpRequest

from thaman.env import get_env


def address(request: HttpRequest) -> str:
    """The web server passes the visitor's address on, and proves with the shared secret that it is the web server.
    Without that proof the address is what PROXY_HOPS trusted proxies saw, or the other end of the connection."""
    env = get_env()
    proof, told = request.headers.get("X-Thaman-Proxy"), request.headers.get("X-Thaman-Client")
    if env.proxy_secret and proof and told and hmac.compare_digest(proof.encode(), env.proxy_secret.encode()):
        return told[:64]
    if env.proxy_hops:
        seen = [
            part.strip() for part in request.headers.get("X-Forwarded-For", "").split(",") if part.strip()
        ]
        if len(seen) >= env.proxy_hops:
            return seen[-env.proxy_hops][:64]
    return str(request.META.get("REMOTE_ADDR") or "unknown")


def address_key(request: HttpRequest) -> str:
    """Stands for the address in the database, which never keeps the address itself."""
    return hmac.new(get_env().secret_key.encode(), address(request).encode(), hashlib.sha256).hexdigest()[:32]
