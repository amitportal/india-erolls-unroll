"""Unit test for the joint 17-role cover assignment model and adversarial PageCritic."""

import pytest

torch = pytest.importorskip("torch")

from unroll.train_cover_assignment import Assignment, PageCritic  # noqa: E402


def test_assignment_and_page_critic_forward_shapes():
    roles, candidates, visual_dim, batch = 17, 41, 228, 4
    model = Assignment(roles, visual_dim)
    critic = PageCritic(roles, visual_dim)
    anchors = torch.rand(batch, roles, 4)
    locations = torch.rand(batch, candidates, 4)
    ink = torch.rand(batch, candidates, visual_dim)

    logits = model(anchors, locations, ink)
    assert logits.shape == (batch, roles, candidates)
    probs = logits.softmax(dim=-1)
    score = critic(probs, anchors, locations, ink)
    assert score.shape == (batch,)
