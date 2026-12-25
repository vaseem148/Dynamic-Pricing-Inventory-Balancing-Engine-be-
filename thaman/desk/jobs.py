"""The jobs of this part of the service. The web process only puts them into the queue: whatever loads the science is
imported when a job runs, in the worker."""

from procrastinate.contrib.django import app


@app.task(name="answer_question", queue="night")
def answer_question(*, question_id: int) -> None:
    from thaman.desk.answers import answer

    answer(question_id)


@app.task(name="run_lab", queue="lab", lock="lab")  # one after the other: a night always finds a free hand
def run_lab(*, run_id: int) -> None:
    from thaman.desk.laboratory import run

    run(run_id)
