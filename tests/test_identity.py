import numpy as np

from satisfaction.config import Config
from satisfaction.identity import IdentityGallery, unit


def vec(*values):
    return unit(np.array(values, dtype=np.float32))


def test_same_face_matches_and_different_face_does_not():
    gallery = IdentityGallery(Config())
    alice = gallery.create(vec(1, 0, 0, 0), 0.0)
    person, score = gallery.match(vec(0.97, 0.1, 0, 0))
    assert person is alice and score > 0.9
    nobody, _ = gallery.match(vec(0, 1, 0, 0))
    assert nobody is None


def test_person_already_on_screen_is_excluded():
    gallery = IdentityGallery(Config())
    alice = gallery.create(vec(1, 0, 0, 0), 0.0)
    person, _ = gallery.match(vec(1, 0, 0, 0), exclude={alice.id})
    assert person is None             # one person cannot be in two boxes at once


def test_anonymous_people_are_never_matched():
    gallery = IdentityGallery(Config())
    gallery.create(None, 0.0)
    person, _ = gallery.match(vec(1, 0, 0, 0))
    assert person is None


def test_add_embedding_needs_novelty_and_consistency():
    gallery = IdentityGallery(Config())
    alice = gallery.create(vec(1, 0, 0, 0), 0.0)
    assert not gallery.add_embedding(alice, vec(1, 0, 0, 0))        # duplicate: not useful
    assert not gallery.add_embedding(alice, vec(0, 1, 0, 0))        # a different person: not trusted
    assert gallery.add_embedding(alice, vec(0.7, 0.5, 0, 0))        # new angle of the same person
    assert len(alice.embeddings) == 2


def test_embedding_cap():
    cfg = Config(max_embeddings=2)
    gallery = IdentityGallery(cfg)
    alice = gallery.create(vec(1, 0, 0, 0), 0.0)
    assert gallery.add_embedding(alice, vec(0.7, 0.5, 0, 0))
    assert not gallery.add_embedding(alice, vec(0.7, 0, 0.5, 0))
