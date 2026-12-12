"""Small neural networks in pure NumPy: MLP, autoencoder, VAE and GAN.

Why NumPy: the data are 30 tabular features and a few hundred fraud cases, so the
networks are tiny (two hidden layers of 64 units). Writing them by hand keeps the
repository free of a deep-learning framework (fast CI, small Docker image) and
makes every gradient explicit and explainable at the viva.

Conventions: inputs are (n, d) float arrays, already standardised. Every layer
caches what its backward pass needs. `backward(grad)` returns the gradient with
respect to the layer input and stores parameter gradients for the optimiser.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- layers
class Dense:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, gain: float = 2.0):
        self.W = rng.normal(0, np.sqrt(gain / n_in), (n_in, n_out))  # He initialisation
        self.b = np.zeros(n_out)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.gW = self.x.T @ g
        self.gb = g.sum(0)
        return g @ self.W.T

    def params(self):
        return [(self.W, "gW"), (self.b, "gb")]


class LeakyReLU:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def forward(self, x):
        self.mask = x > 0
        return np.where(self.mask, x, self.alpha * x)

    def backward(self, g):
        return np.where(self.mask, g, self.alpha * g)

    def params(self):
        return []


class MLP:
    """Dense -> LeakyReLU -> ... -> Dense (linear output)."""

    def __init__(self, sizes: list[int], rng: np.random.Generator, out_gain: float = 1.0):
        self.layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            self.layers.append(Dense(a, b, rng, gain=out_gain if last else 2.0))
            if not last:
                self.layers.append(LeakyReLU())

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def params(self):
        return [(layer, p, name) for layer in self.layers for p, name in layer.params()]


class Adam:
    def __init__(self, nets: list[MLP], lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999):
        self.items = [item for net in nets for item in net.params()]
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = [np.zeros_like(p) for _, p, _ in self.items]
        self.v = [np.zeros_like(p) for _, p, _ in self.items]

    def step(self):
        self.t += 1
        for i, (layer, p, name) in enumerate(self.items):
            g = getattr(layer, name)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def _batches(n, batch, rng):
    idx = rng.permutation(n)
    for s in range(0, n, batch):
        yield idx[s:s + batch]


# ----------------------------------------------------------------------------- autoencoder
class AutoEncoder:
    """Trained on legitimate transactions only; anomaly score = reconstruction error."""

    def __init__(self, d: int, hidden: int = 32, bottleneck: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.net = MLP([d, hidden, bottleneck, hidden, d], rng)
        self.rng = rng

    def fit(self, X, epochs: int = 15, batch: int = 256, lr: float = 1e-3):
        opt = Adam([self.net], lr)
        self.history = []
        for _ in range(epochs):
            tot = 0.0
            for b in _batches(len(X), batch, self.rng):
                x = X[b]
                r = self.net.forward(x)
                diff = r - x
                tot += float((diff ** 2).sum())
                self.net.backward(2 * diff / diff.size)
                opt.step()
            self.history.append(tot / X.size)
        return self

    def score(self, X):
        return ((self.net.forward(X) - X) ** 2).mean(1)


# ----------------------------------------------------------------------------- VAE
class VAE:
    """Gaussian VAE. Loss = mean squared reconstruction error (summed over features) + beta * KL."""

    def __init__(self, d: int, latent: int = 4, hidden: int = 64, beta: float = 1.0, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.enc = MLP([d, hidden, hidden, 2 * latent], self.rng)
        self.dec = MLP([latent, hidden, hidden, d], self.rng)
        self.latent, self.beta = latent, beta

    def encode(self, X):
        h = self.enc.forward(X)
        mu, logvar = h[:, :self.latent], np.clip(h[:, self.latent:], -8, 8)
        return mu, logvar

    def decode(self, Z):
        return self.dec.forward(Z)

    def fit(self, X, epochs: int = 400, batch: int = 64, lr: float = 1e-3):
        opt = Adam([self.enc, self.dec], lr)
        self.history = []
        for _ in range(epochs):
            rec_tot = kl_tot = 0.0
            for b in _batches(len(X), batch, self.rng):
                x = X[b]
                n = len(x)
                mu, logvar = self.encode(x)
                std = np.exp(0.5 * logvar)
                eps = self.rng.standard_normal(mu.shape)
                z = mu + std * eps  # reparameterisation trick
                r = self.dec.forward(z)
                diff = r - x
                rec = (diff ** 2).sum(1).mean()
                kl = (-0.5 * (1 + logvar - mu ** 2 - np.exp(logvar)).sum(1)).mean()
                rec_tot += rec * n
                kl_tot += kl * n
                # backward through decoder
                gz = self.dec.backward(2 * diff / n)
                # through z = mu + std*eps and the KL term
                gmu = gz + self.beta * mu / n
                glogvar = gz * eps * 0.5 * std + self.beta * 0.5 * (np.exp(logvar) - 1) / n
                self.enc.backward(np.hstack([gmu, glogvar]))
                opt.step()
            self.history.append((rec_tot / len(X), kl_tot / len(X)))
        return self

    def sample(self, n: int, rng: np.random.Generator | None = None):
        rng = rng or self.rng
        return self.decode(rng.standard_normal((n, self.latent)))

    def kl_per_dim(self, X):
        mu, logvar = self.encode(X)
        return (-0.5 * (1 + logvar - mu ** 2 - np.exp(logvar))).mean(0)


# ----------------------------------------------------------------------------- GAN
class GAN:
    """Non-saturating GAN (Goodfellow et al., 2014) with an MLP generator and discriminator.

    Discriminator: maximise log D(x) + log(1 - D(G(z))). Generator: maximise log D(G(z)).
    Small instance noise on real samples and label smoothing (0.9) stabilise training
    on only a few hundred real frauds.
    """

    def __init__(self, d: int, z_dim: int = 16, hidden: int = 64, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.G = MLP([z_dim, hidden, hidden, d], self.rng)
        self.D = MLP([d, hidden, hidden, 1], self.rng)
        self.z_dim = z_dim

    @staticmethod
    def _sig(x):
        return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

    def fit(self, X, steps: int = 4000, batch: int = 64, lr: float = 2e-4, noise: float = 0.05):
        optD = Adam([self.D], lr, b1=0.5)
        optG = Adam([self.G], lr, b1=0.5)
        self.history = []
        n = len(X)
        for step in range(steps):
            # ---- discriminator
            xr = X[self.rng.integers(0, n, batch)] + noise * self.rng.standard_normal((batch, X.shape[1]))
            xf = self.G.forward(self.rng.standard_normal((batch, self.z_dim)))
            xb = np.vstack([xr, xf])
            y = np.concatenate([np.full(batch, 0.9), np.zeros(batch)])
            logit = self.D.forward(xb)[:, 0]
            p = self._sig(logit)
            lossD = -np.mean(y * np.log(p + 1e-8) + (1 - y) * np.log(1 - p + 1e-8))
            self.D.backward(((p - y) / len(y))[:, None])
            optD.step()
            # ---- generator (non-saturating loss: -log D(G(z)))
            z = self.rng.standard_normal((batch, self.z_dim))
            xf = self.G.forward(z)
            logit = self.D.forward(xf)[:, 0]
            p = self._sig(logit)
            lossG = -np.mean(np.log(p + 1e-8))
            gx = self.D.backward(((p - 1) / batch)[:, None])  # gradient w.r.t. the fake samples
            self.G.backward(gx)
            optG.step()  # only G is updated here; D's gradients are discarded
            if step % 50 == 0:
                self.history.append((step, float(lossD), float(lossG)))
        return self

    def sample(self, n: int, rng: np.random.Generator | None = None):
        rng = rng or self.rng
        return self.G.forward(rng.standard_normal((n, self.z_dim)))


# ----------------------------------------------------------------------------- SMOTE
def smote(X_min: np.ndarray, n_new: int, k: int = 5, seed: int = 0) -> np.ndarray:
    """SMOTE (Chawla et al., 2002): points on segments between a minority sample and one of its k neighbours."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    neigh = nn.kneighbors(X_min, return_distance=False)[:, 1:]
    base = rng.integers(0, len(X_min), n_new)
    mate = neigh[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    return X_min[base] + gap * (X_min[mate] - X_min[base])
