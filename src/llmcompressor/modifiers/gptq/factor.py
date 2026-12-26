"""Streaming Nyström statistics and blocked GPTQ for H = diag(d) + U Uᵀ."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def effective_rank(width: int, rank: int | None) -> int | None:
    """Keep the dense matrix when Ω, HΩ and the diagonal would cost as much."""
    return rank if rank is not None and 2 * rank + 1 < width else None


@dataclass
class FactorHessian:
    """H = diag(diagonal) + factor @ factor.T, optionally batched."""

    diagonal: torch.Tensor
    factor: torch.Tensor

    def to(self, weights):
        expected = (weights.size(0), weights.size(-1))
        if (
            self.diagonal.shape != expected
            or self.factor.ndim != 3
            or self.factor.shape[:2] != expected
        ):
            raise ValueError(
                "Expected diagonal [batch, width] and factor [batch, width, rank]"
            )
        return FactorHessian(self.diagonal.to(weights), self.factor.to(weights))

    def full_diagonal(self):
        return self.diagonal + self.factor.square().sum(-1)

    def solve(self, weights, blocksize, damping, update):
        """Overwrite a disposable FP32 [batch, rows, width] stack with GPTQ.

        update(target, upper, out, errors, costs, *, i1) rounds a block,
        writing its quantized weights, normalized errors and squared errors.
        Keep only a rank-wide state for the effect on later blocks.
        """
        blocks, scaled, bad, raw = self.factorize(weights, blocksize, damping)
        state = weights.new_zeros(*weights.shape[:2], self.factor.size(-1))
        losses = weights.new_zeros(weights.shape[:2])
        for index, (upper, gain) in enumerate(blocks):
            start = index * blocksize
            stop = start + upper.size(-1)
            out = weights[:, :, start:stop]
            target = (
                torch.baddbmm(out, state, scaled[:, start:stop].mT)
                if start
                else out.clone()
            )
            original = out.clone() if raw else None
            errors = torch.empty_like(target)
            costs = torch.empty_like(target)
            update(target, upper, out, errors, costs, i1=start)
            losses += costs.sum(2) / 2
            if stop < weights.size(-1):
                # Usually E R = target - Q and gain = R A. If D has zeros,
                # accumulate the original prefix residual times U instead.
                state.baddbmm_(original - out if raw else errors, gain)
        return losses.sum(1), bad

    def factorize(self, weights, blocksize, damping):
        diagonal = self.full_diagonal()
        dead = diagonal == 0
        # Leave empty layers singular so RTN uses the original weights.
        dead &= ~dead.all(-1, keepdim=True)
        weights.masked_fill_(dead[:, None], 0)
        damp = damping * diagonal.masked_fill_(dead, 1).mean(-1, keepdim=True)
        d = self.diagonal + dead + damp
        # Zero residual variance need not imply a singular Hessian.
        if damping == 0 and (d == 0).any():
            return _factorize_undamped(d, self.factor, blocksize)
        return _factorize_blocks(d, self.factor, blocksize)


def _sketch_mm(left, right):
    # The statistics are FP32 even if the surrounding model uses autocast.
    if torch.is_autocast_enabled(left.device.type):
        with torch.autocast(left.device.type, enabled=False):
            return left @ right
    return left @ right


@dataclass
class NystromSketch:
    """One-pass sufficient statistics. Input rows must be masked and FP32."""

    projection: torch.Tensor
    product: torch.Tensor
    squares: torch.Tensor

    @classmethod
    def create(cls, width, rank, seed, device):
        rng = torch.Generator(device=device).manual_seed(seed)
        omega = torch.randn(
            width, min(rank, width), generator=rng, device=device, dtype=torch.float32
        ).mul_(width**-0.5)
        return cls(omega, torch.zeros_like(omega), omega.new_zeros(width))

    @property
    def device(self):
        return self.projection.device

    def update(self, x):
        """Accumulate the masked token rows shared with dense GPTQ."""
        self.squares.add_(torch.linalg.vector_norm(x, dim=0).square_(), alpha=2)
        projected = _sketch_mm(x, self.projection)
        self.product.addmm_(x.T, projected, alpha=2)

    def finish(self, num_tokens):
        # Y = H Ω. Use the pseudoinverse on the resolved eigenspace of ΩᵀY.
        y = self.product / num_tokens
        diagonal = self.squares / num_tokens
        core = _sketch_mm(self.projection.T, y)
        finite = core.isfinite().all()
        core = torch.where(finite, (core + core.T) * 0.5, 0.0)
        values, vectors = torch.linalg.eigh(core)
        tol = values[-1] * (len(values) * torch.finfo(values.dtype).eps)
        inv_root = torch.where(values > tol, values.rsqrt(), 0.0)
        u = _sketch_mm(y, vectors).mul_(inv_root)
        # In exact arithmetic diag(U Uᵀ) <= diag(H). Repair roundoff overshoot.
        power = u.square().sum(-1)
        ratio = diagonal / power.clamp_min(torch.finfo(power.dtype).tiny)
        u.mul_(ratio.clamp(0, 1).sqrt_().unsqueeze(-1))
        # An invalid observation can spoil every projected row, even known zeros.
        dead = diagonal == 0
        u.masked_fill_(dead.unsqueeze(-1), 0)
        d = (diagonal - u.square().sum(-1)).clamp_min_(0)
        return FactorHessian(d.masked_fill_(~finite & ~dead, float("nan")), u)


# Small factorizations for several column blocks share a linalg launch.
FACTOR_CHUNK = 8


def _factorize_blocks(diagonal, factor, blocksize):
    """Form the diagonal blocks and cross-block factors of the GPTQ update.

    For block B with suffix J, A = U_B (I + U_Jᵀ D_J⁻¹ U_J)⁻¹ and
    K = D_B + A U_Bᵀ. Reversing the Cholesky of K gives an upper V with
    K = V Vᵀ, so R = V⁻¹ satisfies Rᵀ R = K⁻¹.
    """
    batch, width, rank = factor.shape
    k = min(blocksize, width)
    count = math.ceil(width / k)
    bad = ~((diagonal > 0) & diagonal.isfinite()).all(-1) | ~factor.isfinite().all(
        dim=(-2, -1)
    )
    d = torch.where(bad[:, None], 1.0, diagonal)
    u = torch.where(bad[:, None, None], 0.0, factor)
    pad = count * k - width
    if pad:
        d, u = F.pad(d, (0, pad), value=1.0), F.pad(u, (0, 0, 0, pad))
    d = d.reshape(batch, count, k)
    u = u.reshape(batch, count, k, rank)
    eye = torch.eye(k, device=u.device, dtype=u.dtype)
    suffix = torch.eye(rank, device=u.device, dtype=u.dtype).expand(batch, -1, -1)
    uppers = u.new_empty(batch, count, k, k)
    gains = torch.empty_like(u)
    # Both the suffix Grams and forward compensation use D^{-1} U.
    scaled = u / d.unsqueeze(-1)
    for stop in range(count, 0, -FACTOR_CHUNK):
        start = max(stop - FACTOR_CHUNK, 0)
        ub, db = u[:, start:stop], d[:, start:stop]
        gram = ub.mT @ scaled[:, start:stop]
        # Exclusive right-to-left sum, without subtracting nearly equal matrices.
        cum = gram.flip((1,)).cumsum(1).flip((1,))
        right = torch.cat((cum[:, 1:], torch.zeros_like(cum[:, :1])), dim=1)
        lower, info = torch.linalg.cholesky_ex(right + suffix[:, None])
        # solve_triangular propagates failures as data; bad layers get RTN below.
        a = torch.linalg.solve_triangular(lower, ub.mT, upper=False)
        a = torch.linalg.solve_triangular(lower.mT, a, upper=True).mT
        schur = a @ ub.mT
        schur = (schur + schur.mT) * 0.5
        schur.diagonal(dim1=-2, dim2=-1).add_(db)
        reverse, info_k = torch.linalg.cholesky_ex(schur.flip((-1, -2)))
        upper = torch.linalg.solve_triangular(reverse, eye, upper=False).flip((-1, -2))
        uppers[:, start:stop] = upper
        gains[:, start:stop] = upper @ a
        bad |= (info.ne(0) | info_k.ne(0)).any(-1)
        suffix = suffix + cum[:, 0]

    if bad.any():
        uppers[bad] = eye
        gains[bad] = 0
        scaled[bad] = 0
    blocks = list(zip(uppers.unbind(1), gains.unbind(1)))
    if pad:
        r, gain = blocks[-1]
        blocks[-1] = r[:, :-pad, :-pad], gain[:, :-pad]
    # Positive D uses the kernel's normalized errors (E R = target - Q).
    return blocks, scaled.flatten(1, 2)[:, :width], bad, False


def _factorize_undamped(d, u, blocksize):
    """Undamped semidefinite D: eliminate suffix blocks without dividing by D.

    C starts at I. Each Schur complement is K = D_B + U_B C U_Bᵀ.
    L = K⁻¹ U_B C maps the accumulated *original* prefix residual to this
    block. Eliminating B changes C to C - (U_B C)ᵀ L.
    """
    batch, width, rank = u.shape
    # This branch also admits singular H. FP64 keeps a zero Schur pivot
    # distinguishable from subtraction noise after eliminating its suffix.
    u64, d64 = u.double(), d.double()
    bad = ~((d >= 0) & d.isfinite()).all(-1) | ~u.isfinite().all(dim=(-2, -1))
    # Scale each pivot by its own column energy, including after reversal.
    tol = (d64 + u64.square().sum(-1)) * (width * torch.finfo(u64.dtype).eps)
    c = torch.eye(rank, dtype=u64.dtype, device=u.device).expand(batch, -1, -1)
    left = torch.empty_like(u)
    blocks = []
    for start in reversed(range(0, width, blocksize)):
        sl = slice(start, min(start + blocksize, width))
        ub = u64[:, sl]
        a = ub @ c
        k = a @ ub.mT
        k = (k + k.mT) * 0.5
        k.diagonal(dim1=-2, dim2=-1).add_(d64[:, sl])
        chol, info = torch.linalg.cholesky_ex(k.flip((-2, -1)))
        pivots = chol.diagonal(dim1=-2, dim2=-1).square()
        bad |= info.ne(0) | (pivots <= tol[:, sl].flip((-1,))).any(-1)
        eye = torch.eye(k.size(-1), dtype=k.dtype, device=k.device)
        r = torch.linalg.solve_triangular(chol, eye, upper=False).flip((-2, -1))
        transfer = r.mT @ (r @ a)
        c = c - a.mT @ transfer
        left[:, sl] = transfer.to(u.dtype)
        blocks.append((r.to(u.dtype), u[:, sl]))
    left.masked_fill_(bad[:, None, None], 0)
    if bad.any():
        for i, (r, ub) in enumerate(blocks):
            r[bad] = torch.eye(r.size(-1), device=r.device, dtype=r.dtype)
            blocks[i] = r, ub.masked_fill(bad[:, None, None], 0)
    return blocks[::-1], left, bad, True
