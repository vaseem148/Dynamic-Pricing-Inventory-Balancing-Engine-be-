"""The operations of the API, one module for each part of it."""

# Every operation may be refused with a problem document: not signed in, not allowed, not there, too late, not valid,
# too often.
REFUSED = frozenset({401, 403, 404, 409, 422, 429})
