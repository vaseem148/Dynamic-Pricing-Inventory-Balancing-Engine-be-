"""Coming, going, and looking at the same desk as somebody else."""

from django.db import transaction

from science.catalogue import catalogue
from thaman.common.problems import Problem
from thaman.contract.desk import Role
from thaman.desk import log
from thaman.desks.clock import lock
from thaman.desks.models import Session
from thaman.desks.opening import open_desk, remove
from thaman.desks.visits import Visit, begin


def store_of(role: Role, store_id: int | None) -> int | None:
    """A store manager has a store, the first one if none is named; nobody else may name one."""
    if role == "store":
        store_id = 1 if store_id is None else store_id
        if not 1 <= store_id <= len(catalogue().stores):
            raise Problem(404, "not_found", "There is no such store.")
        return store_id
    if store_id is not None:
        raise Problem(422, "invalid", "Only a store manager has a store.")
    return None


def sign_in(role: Role, store_id: int | None) -> tuple[Visit, str]:
    with transaction.atomic():
        desk = open_desk()
        session, token = begin(desk, role, store_id)
        visit = Visit(desk, role, store_id, session.token_hash)
        log.write(desk, visit, "signed_in")
    return visit, token


def change_role(visit: Visit, role: Role, store_id: int | None) -> Visit:
    changed = Visit(visit.desk, role, store_id, visit.token_hash)
    if (role, store_id) == (visit.role, visit.store_id):
        return changed
    with transaction.atomic():
        if not Session.objects.filter(pk=visit.token_hash).update(role=role, store_id=store_id):
            raise Problem(401, "not_signed_in", "Please sign in first.")
        log.write(visit.desk, changed, "role_changed")
    return changed


def sign_out(visit: Visit) -> None:
    """The desk is only thrown away with its last browser."""
    with transaction.atomic():
        lock(visit.desk.pk)
        Session.objects.filter(pk=visit.token_hash).delete()
        if not Session.objects.filter(desk=visit.desk).exists():
            remove([visit.desk.pk])


def start_again(visit: Visit) -> Visit:
    """A new desk for the same browser, in the same role."""
    with transaction.atomic():
        lock(visit.desk.pk)
        desk = open_desk()
        Session.objects.filter(desk=visit.desk).update(desk=desk)
        remove([visit.desk.pk])
        again = Visit(desk, visit.role, visit.store_id, visit.token_hash)
        log.write(desk, again, "signed_in")
    return again
