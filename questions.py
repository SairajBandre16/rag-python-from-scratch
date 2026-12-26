# (question, evidence phrase copied from the docs, regex a correct answer must match)
ANSWERABLE = [
    ("How long does Docker wait before it force kills a container on docker stop?",
     "waits 10 seconds by default", r"\b10 ?(s\b|sec|seconds)|ten seconds"),
    ("What exit code did kill -TERM give a Python script without a signal handler?",
     "exit code 143", r"\b143\b"),
    # ... 26 more
]
UNANSWERABLE = [
    "How do I send an SMS with Twilio from Python?",
    "What port does pgbouncer listen on by default?",
    # ... 6 more
]
