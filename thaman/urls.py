from django.http import HttpRequest, HttpResponse
from django.urls import path

from thaman.api import api
from thaman.common.problems import Problem, problem_response
from thaman.stream.view import stream

urlpatterns = [path("api/v1/stream", stream), path("api/v1/", api.urls)]


def not_found(request: HttpRequest, exception: Exception) -> HttpResponse:
    return problem_response(Problem(404, "not_found", "There is nothing at this address."))


def server_error(request: HttpRequest) -> HttpResponse:
    return problem_response(Problem(500, "internal", "Something went wrong on our side."))


handler404 = not_found
handler500 = server_error
