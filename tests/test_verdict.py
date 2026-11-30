from satisfaction.config import Config
from satisfaction.identity import IdentityGallery
from satisfaction.verdict import Judge

HAPPY = {"happy": 90.0, "neutral": 10.0}
ANGRY = {"angry": 80.0, "neutral": 20.0}
NEUTRAL = {"neutral": 95.0, "sad": 5.0}


def new_person(cfg):
    return IdentityGallery(cfg).create(None, 0.0)


def test_unknown_until_two_readings():
    cfg = Config()
    judge, person = Judge(cfg), new_person(cfg)
    assert judge.status(person)[1] == "Unknown"
    judge.update(person, HAPPY)
    assert judge.status(person)[1] == "Unknown"


def test_verdict_locks_and_never_changes():
    cfg = Config(lock_after=3)
    judge, person = Judge(cfg), new_person(cfg)
    for _ in range(5):
        judge.update(person, HAPPY)
    assert person.locked == "Satisfied"
    for _ in range(20):                      # a long angry stretch afterwards must not matter
        judge.update(person, ANGRY)
    assert judge.status(person)[1] == "Satisfied"


def test_dissatisfied_locks_too():
    cfg = Config(lock_after=3)
    judge, person = Judge(cfg), new_person(cfg)
    for _ in range(5):
        judge.update(person, ANGRY)
    assert person.locked == "Dissatisfied"


def test_neutral_breaks_the_streak():
    cfg = Config(lock_after=3, votes=2)
    judge, person = Judge(cfg), new_person(cfg)
    for reading in (HAPPY, HAPPY, NEUTRAL, NEUTRAL):
        judge.update(person, reading)
    assert person.locked is None      # two clear readings, then neutral: not enough to lock
    assert person.streak == 0


def test_lock_disabled():
    cfg = Config(lock_after=0)
    judge, person = Judge(cfg), new_person(cfg)
    for _ in range(10):
        judge.update(person, HAPPY)
    assert person.locked is None
    assert judge.status(person)[1] == "Satisfied"


def test_two_color_counts_neutral_as_satisfied():
    cfg = Config(two_color=True, lock_after=0)
    judge, person = Judge(cfg), new_person(cfg)
    for _ in range(3):
        judge.update(person, NEUTRAL)
    assert judge.status(person)[1] == "Satisfied"
