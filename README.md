# MyGPT2026
Training of a LLM resembling GPT2 for learning purposes. 

Install the course environment and prepare the laptop data as described in
[Setup](setup.md) and [Assignment 1](assignment1/assignment.md).

Run the tests and the laptop baseline from this repository's root.

```sh
python -m pytest assignment1/tests -q
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-baseline --device cpu
```

The model changes, test results and GPU pilot commands are documented in the
[code review](assignment1/code-review.md).

The [experiment log](assignment1/experiments.md) records the GELU and
FineWeb-Edu runs, their data and hardware, and the files needed to reproduce them.
