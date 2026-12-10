import torch

from recsys.model import UserTower, ItemTower, retrieval_loss


def test_tower_shapes_and_mask():
    user = UserTower(5, 6, 4, 8)
    item = ItemTower(6, 4, 8)
    u = user(torch.tensor([2]), torch.tensor([[0, 2]]), torch.tensor([[0, 2]]), torch.tensor([[False, True]]))
    v = item(torch.tensor([2]), torch.tensor([2]))
    assert u.shape == v.shape == (1, 8)
    assert torch.isfinite(u).all()


def test_duplicate_targets_are_not_negatives():
    scores = torch.tensor([[2., 2., 0.], [2., 2., 0.], [0., 0., 2.]], requires_grad=True)
    loss = retrieval_loss(scores, torch.tensor([2, 2, 3]), [[4], [4], [2]])
    assert torch.isfinite(loss)
    loss.backward()
    assert scores.grad[0, 1] == 0
