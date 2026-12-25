"""Settings of the test run. They have to be in place before Django reads anything, which is earlier than conftest.py."""

import os

os.environ["ENV"] = "test"
# Made-up numbers in the place of the science, because they are there at once. test_real_nights.py takes the real ones.
os.environ["SCIENCE"] = "fake"
if url := os.environ.get("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = url

from thaman.settings import *  # noqa: F403
