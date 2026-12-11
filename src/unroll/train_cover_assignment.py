"""Train a joint cover assignment model with an optional adversarial critic."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Assignment(nn.Module):
    def __init__(self, roles, visual_size):
        super().__init__()
        self.roles = nn.Parameter(torch.randn(roles, 24) * 0.1)
        self.anchors = nn.Linear(4, 24)
        self.values = nn.Sequential(nn.Linear(visual_size + 4, 32), nn.GELU())
        self.page = nn.MultiheadAttention(24, 4, batch_first=True)
        self.edge = nn.Sequential(nn.Linear(24 + 32 + 4, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, anchors, locations, ink):
        query = self.roles + self.anchors(anchors)
        context, _ = self.page(query, query, query, need_weights=False)
        query = (query + context).unsqueeze(2).expand(-1, -1, locations.shape[1], -1)
        regions = self.values(torch.cat((locations, ink), dim=-1))
        regions = regions.unsqueeze(1).expand(-1, anchors.shape[1], -1, -1)
        delta = (locations.unsqueeze(1) - anchors.unsqueeze(2)) * 12
        return self.edge(torch.cat((query, regions, delta), dim=-1)).squeeze(-1)


class PageCritic(nn.Module):
    def __init__(self, roles, visual_size):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(visual_size, 16), nn.GELU())
        self.score = nn.Sequential(nn.Linear(roles * 24 + 1, 64), nn.GELU(),
                                   nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, assignments, anchors, locations, ink):
        selected = assignments @ torch.cat((locations, self.visual(ink)), dim=-1)
        delta = (selected[:, :, :4] - anchors) * 12
        duplicates = (assignments.sum(dim=1) - 1).clamp_min(0).sum(dim=1, keepdim=True)
        page = torch.cat((anchors, delta, selected[:, :, 4:]), dim=-1).flatten(1)
        return self.score(torch.cat((page, duplicates), dim=-1)).squeeze(-1)


def _dataset(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(torch.from_numpy(data[key]) for key in ("arr_0", "arr_1", "arr_2", "arr_3"))


def _fit(data, steps, adversarial):
    torch.manual_seed(812903)
    anchors, locations, ink, targets = data
    _, roles, _ = anchors.shape
    model = Assignment(roles, ink.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    if adversarial:
        critic = PageCritic(roles, ink.shape[-1])
        critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=0.001)
    weights = torch.ones(roles)
    weights[-1] = 5
    sampler = torch.Generator().manual_seed(409)
    for step in range(steps):
        selection = torch.randint(len(anchors), (24,), generator=sampler)
        page = anchors[selection], locations[selection], ink[selection]
        approved = targets[selection]
        logits = model(*page)
        logprobs = logits.log_softmax(dim=-1)
        loss = -(logprobs.masked_fill(~approved, -1e8).logsumexp(dim=-1) * weights).mean()
        if adversarial:
            samples = F.gumbel_softmax(logits, tau=0.75, hard=True)
            selected = torch.multinomial(approved.float().flatten(0, 1), 1).reshape(approved.shape[:2])
            verified = F.one_hot(selected, num_classes=approved.shape[-1]).float()
            real_score = critic(verified, *page)
            fake_score = critic(samples.detach(), *page)
            critic_loss = (F.softplus(-real_score).mean() + F.softplus(fake_score).mean()) / 2
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()
            critic.requires_grad_(False)
            loss += 0.12 * F.softplus(-critic(samples, *page)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if adversarial:
            critic.requires_grad_(True)
        if step in (0, steps // 2, steps - 1):
            selected = approved.gather(-1, logits.argmax(dim=-1, keepdim=True)).squeeze(-1)
            print(json.dumps({"step": step + 1, "adversarial": adversarial,
                              "loss": round(loss.item(), 4), "train_pin": round(selected[:, -1].float().mean().item(), 3)}),
                  flush=True)
    return model.eval()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--steps", type=int, default=650)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Training steps must be positive")
    torch.set_num_threads(2)
    data = _dataset(args.work / "train.npz")
    models = {name: _fit(data, args.steps, adversarial) for name, adversarial in
              (("joint_supervised", False), ("joint_adversarial", True))}
    for name, model in models.items():
        torch.save(model.state_dict(), args.work / f"{name}.pt")
    for split in ("development", "test", "challenge"):
        anchors, locations, ink, _ = _dataset(args.work / f"{split}.npz")
        predictions = {}
        for name, model in models.items():
            with torch.inference_mode():
                choices = model(anchors, locations, ink).argmax(dim=-1).numpy()
            predictions[name] = choices
            print(json.dumps({"split": split, "model": name, "other_roles_agree_with_profile":
                              round((choices[:, :-1] == np.arange(choices.shape[1] - 1)).mean(), 4)}), flush=True)
        np.savez_compressed(args.work / f"{split}-predictions.npz", **predictions)


if __name__ == "__main__":
    main()
