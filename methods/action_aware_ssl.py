import torch
from torch import nn

from losses.simclr import SimCLR


class MLPHead(nn.Module):
    def __init__(
        self,
        n,
        in_feature,
        hidden_feature,
        out_feature,
        bias=False,
    ):
        super().__init__()

        layers = []

        for i in range(n):
            in_f = (
                in_feature
                if i == 0
                else hidden_feature
            )

            layers.append(
                nn.Linear(
                    in_f,
                    hidden_feature,
                    bias=bias,
                )
            )
            layers.append(
                nn.BatchNorm1d(
                    hidden_feature
                )
            )
            layers.append(
                nn.ReLU(inplace=True)
            )

        layers.append(
            nn.Linear(
                hidden_feature,
                out_feature,
            )
        )

        self.layers = nn.Sequential(
            *layers
        )

    def forward(self, x):
        return self.layers(x)


class ActionAwareSSL:
    """
    AA-SSL / AA-SimCLR from Aubret et al.

    Learns to align:

        action_head(a_t,t+1)

    with:

        action_projection([h_t, h_t+1])

    The standard SimCLR loss h_t <-> h_t+1 is
    provided separately by the existing `ssl` module.
    """

    def __init__(
        self,
        cfg,
        model,
        fabric,
        *args,
        **kwargs,
    ):
        self.weight = cfg.weight
        self.fabric = fabric

        self.action_size = getattr(
            cfg,
            "action_size",
            2,
        )

        # g2([h_t, h_t+1])
        model.add_module(
            "action_projection",
            MLPHead(
                cfg.num_layers,
                2 * cfg.num_input,
                cfg.num_hidden,
                cfg.num_output,
            ),
        )

        # g1(a_t,t+1)
        model.add_module(
            "action_head",
            nn.Sequential(
                MLPHead(
                    cfg.num_layers,
                    self.action_size,
                    cfg.num_hidden,
                    cfg.num_output,
                ),
                nn.BatchNorm1d(
                    cfg.num_output,
                    affine=False,
                ),
            ),
        )

        self.loss = SimCLR(
            fabric,
            cfg.temperature,
        )

        self.loss_store = (
            self.fabric.to_device(
                torch.zeros((1,))
            )
        )

        self.loss_cpt = 1e-5

    def __call__(
        self,
        model,
        out,
        action,
        *args,
        **kwargs,
    ):
        action = action.float()

        # g1(a)
        action_rep = model.action_head(
            action
        )

        # g2([h_t, h_t+1])
        pair_rep = model.action_projection(
            torch.cat(
                (
                    out[0],
                    out[1],
                ),
                dim=1,
            )
        )

        # losses/simclr.py expects [B, K, D]
        if action_rep.ndim == 2:
            action_rep = (
                action_rep.unsqueeze(1)
            )

        if pair_rep.ndim == 2:
            pair_rep = (
                pair_rep.unsqueeze(1)
            )

        loss = self.loss(
            action_rep,
            pair_rep,
        ).mean()

        weighted_loss = (
            self.weight * loss
        )

        self.loss_store += (
            weighted_loss.detach()
        )

        self.loss_cpt += 1

        return weighted_loss

    @torch.no_grad()
    def eval(
        self,
        *args,
        **kwargs,
    ):
        out = {
            "action_loss": (
                self.loss_store.item()
                / self.loss_cpt
            ),

            # AP action_acc is future-latent
            # retrieval. AA-SSL has no equivalent.
            "action_acc": float("nan"),
        }

        self.loss_store[:] = 0
        self.loss_cpt = 1e-5

        return out