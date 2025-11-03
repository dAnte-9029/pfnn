import torch
import torch.nn as nn


class PFNN(nn.Module):
    """
    A minimal Phase-Functioned Neural Network for per-timestep regression.
    Assumes the last input column is phase in [0,1). The remaining D-1 columns
    are treated as static features.
    """

    def __init__(self, input_dim: int, output_dim: int, nslices: int = 6, hidden: int = 32):
        super().__init__()
        assert input_dim >= 2, "input_dim should include at least one static feature and one phase column"
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.nslices = nslices
        self.hidden = hidden

        d_static = input_dim - 1
        # Phase-conditioned weights (nslices, out, in)
        self.W1 = nn.Parameter(torch.empty(nslices, hidden, d_static))
        self.b1 = nn.Parameter(torch.empty(nslices, hidden))
        self.W2 = nn.Parameter(torch.empty(nslices, output_dim, hidden))
        self.b2 = nn.Parameter(torch.empty(nslices, output_dim))

        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

        self.act = nn.ReLU()

    @staticmethod
    def _cubic_interp(y0, y1, y2, y3, mu):
        """Cubic interpolation used in PFNN slicing. mu shape (B,1,1) or (B,1)."""
        return (
            (-0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3) * mu ** 3
            + (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3) * mu ** 2
            + (-0.5 * y0 + 0.5 * y2) * mu
            + y1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) with last column phase in [0,1)
        phase = x[:, -1]
        x_static = x[:, :-1]
        B = x.shape[0]

        pscale = self.nslices * phase
        mu = (pscale % 1.0).view(B, 1, 1)
        p1 = (pscale.long()) % self.nslices
        p0 = (p1 - 1) % self.nslices
        p2 = (p1 + 1) % self.nslices
        p3 = (p1 + 2) % self.nslices

        # Interpolate layer 1 weights/bias
        W1_i = self._cubic_interp(self.W1[p0], self.W1[p1], self.W1[p2], self.W1[p3], mu)
        b1_i = self._cubic_interp(
            self.b1[p0].unsqueeze(-1),
            self.b1[p1].unsqueeze(-1),
            self.b1[p2].unsqueeze(-1),
            self.b1[p3].unsqueeze(-1),
            mu,
        ).squeeze(-1)
        H1 = torch.bmm(W1_i, x_static.unsqueeze(-1)).squeeze(-1) + b1_i
        H1 = self.act(H1)

        # Interpolate layer 2 weights/bias
        W2_i = self._cubic_interp(self.W2[p0], self.W2[p1], self.W2[p2], self.W2[p3], mu)
        b2_i = self._cubic_interp(
            self.b2[p0].unsqueeze(-1),
            self.b2[p1].unsqueeze(-1),
            self.b2[p2].unsqueeze(-1),
            self.b2[p3].unsqueeze(-1),
            mu,
        ).squeeze(-1)
        out = torch.bmm(W2_i, H1.unsqueeze(-1)).squeeze(-1) + b2_i
        return out
