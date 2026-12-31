"""Unlabelled appearance moments and an invertible 192-dimensional low-frequency code."""
from __future__ import annotations

from typing import NamedTuple

import torch

SIDE = 56
CHANNELS = 4
BUCKETS = 32**3
MODES = ("full", "mass", "no_heading", "heading", "replace")
OUTPUTS = ("code","rotated",*(f"{view}_{mode}" for view in ("low","raw","complete") for mode in MODES))


def _check(value, message: str) -> None:
    if not value:
        raise ValueError(message)


def shrink(images: torch.Tensor) -> torch.Tensor:
    """Use integer arithmetic to reduce [...,224,224,3] bytes to [...,56,56,3]."""
    _check(images.dtype==torch.uint8 and images.ndim>=4 and images.shape[-3:]==(224,224,3)
           and images.numel(), "Expect nonempty 224x224 RGB bytes")
    blocks = images.reshape(-1,SIDE,4,SIDE,4,3).sum((2,4),dtype=torch.int32)
    return ((blocks+8)//16).to(torch.uint8).reshape(*images.shape[:-3],SIDE,SIDE,3)


class Counts(NamedTuple):
    frequency: torch.Tensor
    changing: torch.Tensor
    active: torch.Tensor

    @classmethod
    def empty(cls, device: torch.device) -> Counts:
        return cls(torch.zeros(BUCKETS,device=device,dtype=torch.int64),
                   torch.zeros(BUCKETS,device=device,dtype=torch.int64),
                   torch.zeros(SIDE,SIDE,device=device,dtype=torch.bool))

    def add(self, movie: torch.Tensor) -> None:
        """Consume [B,T,56,56,3] training-only image blocks without episode boundaries crossed."""
        _check(movie.dtype==torch.uint8 and movie.ndim==5 and movie.shape[1]>=2
               and movie.shape[2:]==(SIDE,SIDE,3) and len(movie)>0
               and movie.device==self.frequency.device, "Incomplete training sequence")
        q = (movie >> 3).int()
        index = (q[...,0]*32+q[...,1])*32+q[...,2]
        delta = movie.int().diff(dim=1)
        moving = delta.square().sum(-1)>16**2
        for count, ids in ((self.frequency,index),
                           (self.changing,index[:,1:][moving]),
                           (self.changing,index[:,:-1][moving])):
            count.add_(torch.bincount(ids.flatten(),minlength=BUCKETS))
        self.active.logical_or_(moving.any((0,1)))

    def appearance(self) -> Appearance:
        device = self.frequency.device
        ids = torch.arange(BUCKETS,device=device)
        bins = torch.stack((ids//1024,ids//32%32,ids%32),1)
        selected = [bins[self.frequency.argmax()]]
        for _ in range(CHANNELS):
            dist = (bins[:,None]-torch.stack(selected)).square().sum(-1).min(1).values
            scores = dist*self.changing
            _check(scores.max()>0, "Too few distinct colors with temporal support")
            selected.append(bins[scores.argmax()])
        return Appearance(8.*torch.stack(selected).double()+3.5,self.active.clone())


class Appearance(NamedTuple):
    centers: torch.Tensor
    active: torch.Tensor

    def weights(self, images: torch.Tensor) -> torch.Tensor:
        """Soft color responses on [B,56,56,3], with a fixed training-only activity mask."""
        _check(images.ndim==4 and len(images)>0 and images.shape[1:]==(SIDE,SIDE,3)
               and self.centers.shape==(CHANNELS+1,3) and self.centers.dtype==torch.float64
               and self.active.shape==(SIDE,SIDE) and self.active.dtype==torch.bool
               and self.centers.device==self.active.device==images.device
               and torch.isfinite(images).all(), "Incorrect image or color dictionary")
        r = (self.centers[:,None]-self.centers).square().sum(-1)
        r.fill_diagonal_(torch.inf)
        radius = r[1:].min(1).values
        _check(torch.isfinite(radius).all() and radius.min()>0, "Invalid color prototypes")
        flat = images.double().reshape(len(images),-1,3)
        rgb = self.centers[1:]
        distance = (flat.square().sum(-1)[:,None]+rgb.square().sum(-1)[:,None]-2.*(rgb@flat.mT))
        raw = (1.-2.*distance.clamp_min(0.)/radius[:,None]).clamp_min(0.).square()
        return raw.reshape(-1,CHANNELS,SIDE,SIDE)*self.active


class Charts(NamedTuple):
    rotation: torch.Tensor
    basis: torch.Tensor
    grid: torch.Tensor

    @classmethod
    def build(cls, device: torch.device) -> Charts:
        """Rotation of color coordinates and 8 cosine modes on a 56x56 sampling grid."""
        q = torch.tensor([[1.,1.,1.],[0.,-1.,1.],[-2.,1.,1.]],device=device,dtype=torch.float64)
        q = q/q.norm(dim=-1,keepdim=True)
        grid = (torch.arange(SIDE,device=device,dtype=q.dtype)+.5)/SIDE
        k = torch.arange(8,device=device,dtype=q.dtype)
        basis = torch.cos(torch.pi*grid[:,None]*k)/8.**.5
        basis[:,0] /= 2.**.5
        return cls(q,basis,2.*grid-1.)

    def rotate(self, code: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        _check(code.ndim>=2 and code.shape[-1]==192 and code.dtype==torch.float64
               and code.numel() and code.device==self.rotation.device and torch.isfinite(code).all(),
               "Expect a finite batch of 192-dimensional FP64 data")
        q = self.rotation.T if inverse else self.rotation
        return (q@code.reshape(-1,3,64)).reshape_as(code)

    def reconstruct(self, anchor: torch.Tensor, center: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Only the first 128 rotated coordinates may enter the shape map."""
        _check(anchor.ndim==2 and anchor.shape[1]==128 and center.shape==scale.shape==(192,)
               and center.dtype==scale.dtype==anchor.dtype==torch.float64
               and center.device==scale.device==anchor.device and torch.isfinite(center).all()
               and torch.isfinite(scale).all() and scale.min()>0,"Invalid low-pass reconstruction")
        code = self.rotate(torch.nn.functional.pad(anchor,(0,64)),inverse=True)
        return self.render(code,center,scale)

    def render(self, code: torch.Tensor, center: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Diagnostic interpolation from all three channels. It does not give an inverse for a lift."""
        _check(code.ndim==2 and code.shape[1]==192 and center.shape==scale.shape==(192,)
               and center.dtype==scale.dtype==code.dtype==torch.float64 and code.device==self.basis.device
               and center.device==scale.device==code.device and torch.isfinite(code).all()
               and torch.isfinite(center).all() and torch.isfinite(scale).all() and scale.min()>0,
               "Invalid low-frequency data")
        parts = (code*scale+center).reshape(-1,3,8,8)
        image = self.basis@parts@self.basis.T
        return image.permute(0,2,3,1).mul(255.).clamp(0.,255.)

    def moments(self, weights: torch.Tensor) -> torch.Tensor:
        """Mass, position, radius and six complex moments as [B,C,16] real coordinates."""
        _check(weights.ndim==4 and weights.shape[2:]==(SIDE,SIDE) and weights.numel()
               and weights.device==self.grid.device and weights.dtype==torch.float64
               and torch.isfinite(weights).all() and weights.min()>=0.,"Invalid weights")
        shape = weights.shape[:2]
        w = weights.reshape(-1,SIDE,SIDE)
        mass = w.sum((1,2))
        mass = torch.where(mass>1.e-12,mass,0.)
        w = w*(mass>0)[:,None,None]
        w = w/torch.where(mass>0.,mass,1.)[:,None,None]
        cx, cy = w.sum(1)@self.grid, w.sum(2)@self.grid
        x = self.grid[None,None,:]-cx[:,None,None]
        y = self.grid[None,:,None]-cy[:,None,None]
        def avg(a):
            return (w*a).sum((1,2))
        r2 = x*x+y*y
        r3 = r2*r2.sqrt()
        q2 = avg(r2)
        d2 = q2.clamp_min(SIDE**-2)
        d3 = avg(r3).clamp_min(SIDE**-3)
        d4 = avg(r2*r2).clamp_min(SIDE**-4)
        xx, xy = x*x-y*y, 2.*x*y
        m2 = avg(xx)/d2, avg(xy)/d2
        m3 = avg(x*xx-y*xy)/d3, avg(y*xx+x*xy)/d3
        m4 = avg(xx*xx-xy*xy)/d4, avg(2.*xx*xy)/d4
        skew = avg(r2*x)/d3, avg(r2*y)/d3
        def product(a,b):
            real = a[0]*b[0]+a[1]*b[1]
            imag = a[1]*b[0]-a[0]*b[1]
            norm = torch.hypot(real,imag).clamp_min(.01)
            return real/norm,imag/norm
        values = (mass/SIDE**2,cx,cy,q2.sqrt(),*m2,*m3,*m4,*skew,*product(m3,m2),*product(m4,m3))
        return torch.stack(values,1).reshape(*shape,16)


class Normalization(NamedTuple):
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, data: torch.Tensor) -> Normalization:
        _check(data.ndim==3 and data.shape[1:]==(CHANNELS,16) and data.numel()
               and data.dtype==torch.float64 and torch.isfinite(data).all(), "Invalid shape calibration")
        return cls(data.mean(0),data.std(0,correction=0).clamp_min(.01))

    def apply(self, data: torch.Tensor) -> torch.Tensor:
        _check(data.ndim==3 and data.shape[1:]==self.mean.shape==self.scale.shape==(CHANNELS,16)
               and torch.isfinite(data).all() and torch.isfinite(self.mean).all() and
               torch.isfinite(self.scale).all() and self.scale.min()>0,"Invalid shape samples")
        return ((data-self.mean)/self.scale).clamp(-4.,4.)


def lift(rotated: torch.Tensor, features: torch.Tensor, mode: str = "full",
         inverse: bool = False) -> torch.Tensor:
    """Shear the last 64 coordinates. Inversion needs features from the unchanged anchor."""
    _check(mode in MODES and rotated.ndim==2 and rotated.shape[1]==192 and len(rotated)>0
           and features.shape==(len(rotated),CHANNELS,16) and torch.isfinite(features).all()
           and rotated.device==features.device and rotated.dtype==features.dtype==torch.float64
           and torch.isfinite(rotated).all(),"Inconsistent shape lifting inputs")
    extra = features
    if mode in ("mass","no_heading","heading"):
        extra = features.clone()
        if mode=="heading":
            extra[...,:10] = 0.
        else:
            extra[...,4 if mode=="mass" else 10:] = 0.
    correction = extra.flatten(1)
    if mode=="replace":
        _check(not inverse, "Replaced channels have no inverse")
        tail = correction
    else:
        tail = rotated[:,128:]-correction if inverse else rotated[:,128:]+correction
    return torch.cat((rotated[:,:128],tail),1)


class ShapeCode(NamedTuple):
    """A frozen calibration, shared with the deployed RGB encoder."""
    chart: Charts
    appearance: Appearance
    center: torch.Tensor
    scale: torch.Tensor
    low: Normalization
    raw: Normalization

    def features(self, anchor: torch.Tensor, raw: torch.Tensor | None = None) -> torch.Tensor:
        if raw is None:
            image = self.chart.reconstruct(anchor,self.center,self.scale)
            stats = self.low
        else:
            _check(raw.shape==(len(anchor),SIDE,SIDE,3) and raw.dtype==torch.uint8,
                   "Expected the corresponding high-resolution image blocks")
            image,stats = raw,self.raw
        return stats.apply(self.chart.moments(self.appearance.weights(image)))

    def encode(self, code: torch.Tensor, raw: torch.Tensor | None = None,
               mode: str = "full") -> torch.Tensor:
        _check(code.ndim==2, "Expected rows of image coefficients")
        rotated = self.chart.rotate(code)
        features = self.features(rotated[:,:128],raw)
        return lift(rotated,features,mode)

    def decode_low(self, z: torch.Tensor) -> torch.Tensor:
        """Invert the additive low-frequency variant. Raw or replaced tails are outside this contract."""
        _check(z.ndim==2 and z.shape[1]==192, "Expected 192 columns")
        x = lift(z,self.features(z[:,:128]),inverse=True)
        return self.chart.rotate(x,inverse=True)
