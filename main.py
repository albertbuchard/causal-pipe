"""Run the small, headless static demo. See examples/ for SEM and PySR runs."""

from examples._standalone import default_example_config
from examples.easy import compare_easy_dataset


if __name__ == "__main__":
    compare_easy_dataset(default_example_config())
