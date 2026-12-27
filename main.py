#!/usr/bin/env python3
"""Generate the competition entry PNG: "The Cat Who Definitely Didn't Touch the Sofa".

Standard library only (Python 3.12+/3.13+). Renders at 2048x2048 using a fast
planar RGB canvas plus a zero-overlap single-pass MaskCanvas compositor for the
feathered wall shadow, then 2x2 box-downsamples to a deterministic 1024x1024
RGB PNG with adaptive per-row filtering and zlib level-9 compression.

Usage:
    python3 main.py [output_path]
Default output path: /output/entry.png
"""

from __future__ import annotations

import math
import os
import random
import re
import struct
import sys
import zlib

# Final output dimensions and 2x supersampling factor.
OUT_W = 1024
OUT_H = 1024
SCALE = 2
W = OUT_W * SCALE
H = OUT_H * SCALE

RGB = tuple[int, int, int]
Pt = tuple[float, float]


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def clamp_byte(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c1: RGB, c2: RGB, t: float) -> RGB:
    t = clamp(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t + 0.5),
        int(c1[1] + (c2[1] - c1[1]) * t + 0.5),
        int(c1[2] + (c2[2] - c1[2]) * t + 0.5),
    )


def make_lut(color: int, alpha: float) -> bytes:
    inv = 1.0 - alpha
    add = color * alpha
    return bytes(clamp_byte(v * inv + add) for v in range(256))


def make_rgb_luts(color: RGB, alpha: float) -> tuple[bytes, bytes, bytes]:
    return (
        make_lut(color[0], alpha),
        make_lut(color[1], alpha),
        make_lut(color[2], alpha),
    )


def bezier_cubic(p0: Pt, p1: Pt, p2: Pt, p3: Pt, steps: int = 24) -> list[Pt]:
    pts: list[Pt] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (
            mt * mt * mt * p0[0]
            + 3.0 * mt * mt * t * p1[0]
            + 3.0 * mt * t * t * p2[0]
            + t * t * t * p3[0]
        )
        y = (
            mt * mt * mt * p0[1]
            + 3.0 * mt * mt * t * p1[1]
            + 3.0 * mt * t * t * p2[1]
            + t * t * t * p3[1]
        )
        pts.append((x, y))
    return pts


def closed_bezier_poly(
    segments: list[tuple[Pt, Pt, Pt, Pt]], steps_per_seg: int = 16
) -> list[Pt]:
    pts: list[Pt] = []
    for p0, p1, p2, p3 in segments:
        seg = bezier_cubic(p0, p1, p2, p3, steps_per_seg)
        pts.extend(seg[:-1])
    return pts


def round_poly_pts(x: float, y: float, w: float, h: float, r: float, segs: int = 12) -> list[Pt]:
    r = min(r, w * 0.5, h * 0.5)
    pts: list[Pt] = []
    corners = [
        (x + w - r, y + r, -math.pi * 0.5, 0.0),
        (x + w - r, y + h - r, 0.0, math.pi * 0.5),
        (x + r, y + h - r, math.pi * 0.5, math.pi),
        (x + r, y + r, math.pi, math.pi * 1.5),
    ]
    for cx, cy, a0, a1 in corners:
        for i in range(segs + 1):
            a = a0 + (a1 - a0) * (i / segs)
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    return pts


def rotate_pts(pts: list[Pt], cx: float, cy: float, angle_deg: float) -> list[Pt]:
    rad = math.radians(angle_deg)
    ca = math.cos(rad)
    sa = math.sin(rad)
    return [
        (cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca)
        for x, y in pts
    ]


def poly_bounds(pts: list[Pt]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


class Canvas:
    """Fast planar RGB bytearray canvas with C-speed span fills and LUT blending."""

    def __init__(self, width: int, height: int, scale: int = SCALE) -> None:
        self.w = width
        self.h = height
        self.scale = scale
        n = width * height
        self.r = bytearray(n)
        self.g = bytearray(n)
        self.b = bytearray(n)
        self._lut_cache: dict[tuple[int, int, int, int], tuple[bytes, bytes, bytes]] = {}
        self._solid_cache: dict[RGB, tuple[bytes, bytes, bytes]] = {}

    def _get_luts(self, color: RGB, alpha: float) -> tuple[bytes, bytes, bytes]:
        aq = int(clamp(alpha) * 255.0 + 0.5)
        key = (color[0], color[1], color[2], aq)
        luts = self._lut_cache.get(key)
        if luts is None:
            luts = make_rgb_luts(color, aq / 255.0)
            if len(self._lut_cache) < 4096:
                self._lut_cache[key] = luts
        return luts

    def _get_row_unit(self, color: RGB) -> tuple[bytes, bytes, bytes]:
        unit = self._solid_cache.get(color)
        if unit is None:
            unit = (
                bytes([color[0]]) * self.w,
                bytes([color[1]]) * self.w,
                bytes([color[2]]) * self.w,
            )
            if len(self._solid_cache) < 1024:
                self._solid_cache[color] = unit
        return unit

    def fill_span(self, y: int, x0: int, x1: int, color: RGB, alpha: float = 1.0) -> None:
        if y < 0 or y >= self.h or alpha <= 0.0:
            return
        if x0 < 0:
            x0 = 0
        if x1 > self.w:
            x1 = self.w
        if x1 <= x0:
            return
        base = y * self.w
        i = base + x0
        j = base + x1
        if alpha >= 0.996:
            n = x1 - x0
            ur, ug, ub = self._get_row_unit(color)
            self.r[i:j] = ur[:n]
            self.g[i:j] = ug[:n]
            self.b[i:j] = ub[:n]
        else:
            lr, lg, lb = self._get_luts(color, alpha)
            self.r[i:j] = self.r[i:j].translate(lr)
            self.g[i:j] = self.g[i:j].translate(lg)
            self.b[i:j] = self.b[i:j].translate(lb)

    def fill_rect_px(
        self, x0: int, y0: int, x1: int, y1: int, color: RGB, alpha: float = 1.0
    ) -> None:
        if alpha <= 0.0:
            return
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(self.w, x1)
        y1 = min(self.h, y1)
        if x1 <= x0 or y1 <= y0:
            return
        w = self.w
        r, g, b = self.r, self.g, self.b
        if alpha >= 0.996:
            n = x1 - x0
            ur, ug, ub = self._get_row_unit(color)
            sr, sg, sb = ur[:n], ug[:n], ub[:n]
            for y in range(y0, y1):
                base = y * w
                r[base + x0 : base + x1] = sr
                g[base + x0 : base + x1] = sg
                b[base + x0 : base + x1] = sb
        else:
            lr, lg, lb = self._get_luts(color, alpha)
            for y in range(y0, y1):
                base = y * w
                i = base + x0
                j = base + x1
                r[i:j] = r[i:j].translate(lr)
                g[i:j] = g[i:j].translate(lg)
                b[i:j] = b[i:j].translate(lb)

    def fill_rect(
        self, x: float, y: float, w: float, h: float, color: RGB, alpha: float = 1.0
    ) -> None:
        s = self.scale
        self.fill_rect_px(
            int(round(x * s)),
            int(round(y * s)),
            int(round((x + w) * s)),
            int(round((y + h) * s)),
            color,
            alpha,
        )

    def fill_vgrad(
        self, x: float, y: float, w: float, h: float, c_top: RGB, c_bot: RGB, alpha: float = 1.0
    ) -> None:
        s = self.scale
        x0 = max(0, int(round(x * s)))
        x1 = min(self.w, int(round((x + w) * s)))
        y0 = max(0, int(round(y * s)))
        y1 = min(self.h, int(round((y + h) * s)))
        if x1 <= x0 or y1 <= y0:
            return
        span_h = max(1, y1 - y0 - 1)
        for py in range(y0, y1):
            self.fill_span(py, x0, x1, lerp_rgb(c_top, c_bot, (py - y0) / span_h), alpha)

    def fill_bilerp_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        tl: RGB,
        tr: RGB,
        bl: RGB,
        br: RGB,
    ) -> None:
        """Smooth banding-free bilinear RGB gradient (computed directly per pixel row)."""
        s = self.scale
        x0 = max(0, int(round(x * s)))
        x1 = min(self.w, int(round((x + w) * s)))
        y0 = max(0, int(round(y * s)))
        y1 = min(self.h, int(round((y + h) * s)))
        rw = x1 - x0
        rh = y1 - y0
        if rw <= 0 or rh <= 0:
            return
        # Precompute horizontal blend fraction at 2x resolution, stride 2px?
        # Even smoother: exact per-row interpolation between left and right endpoints.
        inv_w = 1.0 / max(1, rw - 1)
        inv_h = 1.0 / max(1, rh - 1)
        rr = self.r
        gg = self.g
        bb = self.b
        sw = self.w
        # Build row bytearrays with 2-pixel pair smoothing (invisible after 2x downsample!).
        hw = (rw + 1) // 2
        row_r = bytearray(rw)
        row_g = bytearray(rw)
        row_b = bytearray(rw)
        for py in range(y0, y1):
            ty = (py - y0) * inv_h
            lr = tl[0] + (bl[0] - tl[0]) * ty
            lg = tl[1] + (bl[1] - tl[1]) * ty
            lb = tl[2] + (bl[2] - tl[2]) * ty
            rr_c = tr[0] + (br[0] - tr[0]) * ty
            rg_c = tr[1] + (br[1] - tr[1]) * ty
            rb_c = tr[2] + (br[2] - tr[2]) * ty
            dr = (rr_c - lr) * inv_w * 2.0
            dg = (rg_c - lg) * inv_w * 2.0
            db = (rb_c - lb) * inv_w * 2.0
            vr, vg, vb = lr, lg, lb
            idx = 0
            for _ in range(hw):
                cr = int(vr + 0.5)
                cg = int(vg + 0.5)
                cb = int(vb + 0.5)
                row_r[idx] = cr
                row_g[idx] = cg
                row_b[idx] = cb
                if idx + 1 < rw:
                    row_r[idx + 1] = cr
                    row_g[idx + 1] = cg
                    row_b[idx + 1] = cb
                idx += 2
                vr += dr
                vg += dg
                vb += db
            base = py * sw + x0
            rr[base : base + rw] = row_r
            gg[base : base + rw] = row_g
            bb[base : base + rw] = row_b

    def fill_poly(self, pts: list[Pt], color: RGB, alpha: float = 1.0) -> None:
        if len(pts) < 3 or alpha <= 0.0:
            return
        s = self.scale
        spts = [(x * s, y * s) for x, y in pts]
        ys = [p[1] for p in spts]
        y_min = max(0, int(math.floor(min(ys))))
        y_max = min(self.h - 1, int(math.ceil(max(ys))))
        if y_max < y_min:
            return
        n = len(spts)
        edges: list[tuple[float, float, float, float]] = []
        for i in range(n):
            x0, y0 = spts[i]
            x1, y1 = spts[(i + 1) % n]
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
        if not edges:
            return
        w = self.w
        solid = alpha >= 0.996
        if solid:
            ur, ug, ub = self._get_row_unit(color)
        else:
            lr, lg, lb = self._get_luts(color, alpha)
        r, g, b = self.r, self.g, self.b
        xs: list[float] = []
        for py in range(y_min, y_max + 1):
            yf = py + 0.5
            xs.clear()
            for y0, y1, x0, inv_m in edges:
                if y0 <= yf < y1:
                    xs.append(x0 + (yf - y0) * inv_m)
            if len(xs) < 2:
                continue
            xs.sort()
            base = py * w
            for k in range(0, len(xs) - 1, 2):
                lx = max(0, int(round(xs[k])))
                rx = min(w, int(round(xs[k + 1])))
                if rx <= lx:
                    continue
                i = base + lx
                j = base + rx
                if solid:
                    m = rx - lx
                    r[i:j] = ur[:m]
                    g[i:j] = ug[:m]
                    b[i:j] = ub[:m]
                else:
                    r[i:j] = r[i:j].translate(lr)
                    g[i:j] = g[i:j].translate(lg)
                    b[i:j] = b[i:j].translate(lb)

    def fill_poly_vgrad(
        self, pts: list[Pt], c_top: RGB, c_bot: RGB, alpha: float = 1.0
    ) -> None:
        if len(pts) < 3 or alpha <= 0.0:
            return
        s = self.scale
        spts = [(x * s, y * s) for x, y in pts]
        ys = [p[1] for p in spts]
        y_min = max(0, int(math.floor(min(ys))))
        y_max = min(self.h - 1, int(math.ceil(max(ys))))
        if y_max < y_min:
            return
        span_h = max(1.0, float(y_max - y_min))
        n = len(spts)
        edges: list[tuple[float, float, float, float]] = []
        for i in range(n):
            x0, y0 = spts[i]
            x1, y1 = spts[(i + 1) % n]
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
        xs: list[float] = []
        for py in range(y_min, y_max + 1):
            yf = py + 0.5
            xs.clear()
            for y0, y1, x0, inv_m in edges:
                if y0 <= yf < y1:
                    xs.append(x0 + (yf - y0) * inv_m)
            if len(xs) < 2:
                continue
            xs.sort()
            c = lerp_rgb(c_top, c_bot, (py - y_min) / span_h)
            for k in range(0, len(xs) - 1, 2):
                self.fill_span(py, int(round(xs[k])), int(round(xs[k + 1])), c, alpha)

    def fill_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: RGB,
        alpha: float = 1.0,
        angle_deg: float = 0.0,
    ) -> None:
        if rx <= 0.0 or ry <= 0.0 or alpha <= 0.0:
            return
        if abs(angle_deg) < 0.05:
            s = self.scale
            scx = cx * s
            scy = cy * s
            srx = rx * s
            sry = ry * s
            y0 = max(0, int(math.floor(scy - sry)))
            y1 = min(self.h - 1, int(math.ceil(scy + sry)))
            w = self.w
            solid = alpha >= 0.996
            if solid:
                ur, ug, ub = self._get_row_unit(color)
            else:
                lr, lg, lb = self._get_luts(color, alpha)
            r, g, b = self.r, self.g, self.b
            inv_sry = 1.0 / sry
            for py in range(y0, y1 + 1):
                dy = (py + 0.5 - scy) * inv_sry
                t = 1.0 - dy * dy
                if t <= 0.0:
                    continue
                hx = srx * math.sqrt(t)
                lx = max(0, int(round(scx - hx)))
                rx_i = min(w, int(round(scx + hx)))
                if rx_i <= lx:
                    continue
                base = py * w
                i = base + lx
                j = base + rx_i
                if solid:
                    m = rx_i - lx
                    r[i:j] = ur[:m]
                    g[i:j] = ug[:m]
                    b[i:j] = ub[:m]
                else:
                    r[i:j] = r[i:j].translate(lr)
                    g[i:j] = g[i:j].translate(lg)
                    b[i:j] = b[i:j].translate(lb)
        else:
            steps = max(28, int(max(rx, ry) * 0.55))
            rad = math.radians(angle_deg)
            ca = math.cos(rad)
            sa = math.sin(rad)
            pts = [
                (
                    cx + math.cos(2.0 * math.pi * i / steps) * rx * ca - math.sin(2.0 * math.pi * i / steps) * ry * sa,
                    cy + math.cos(2.0 * math.pi * i / steps) * rx * sa + math.sin(2.0 * math.pi * i / steps) * ry * ca,
                )
                for i in range(steps)
            ]
            self.fill_poly(pts, color, alpha)

    def fill_circle(self, cx: float, cy: float, radius: float, color: RGB, alpha: float = 1.0) -> None:
        self.fill_ellipse(cx, cy, radius, radius, color, alpha)

    def fill_soft_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: RGB,
        max_alpha: float,
        layers: int = 16,
        power: float = 1.7,
        angle_deg: float = 0.0,
    ) -> None:
        if layers <= 1 or max_alpha <= 0.0:
            self.fill_ellipse(cx, cy, rx, ry, color, max_alpha, angle_deg)
            return
        for i in range(layers):
            t = 1.0 - i / layers
            scale_r = 0.14 + 0.86 * t
            step_a = max_alpha * (1.0 / layers) * (1.0 + (1.0 - t) * power)
            step_a = clamp(step_a * 0.86, 0.008, 0.65)
            self.fill_ellipse(cx, cy, rx * scale_r, ry * scale_r, color, step_a, angle_deg)

    def fill_round_rect(
        self, x: float, y: float, w: float, h: float, r: float, color: RGB, alpha: float = 1.0
    ) -> None:
        self.fill_poly(round_poly_pts(x, y, w, h, r), color, alpha)

    def fill_round_rect_vgrad(
        self, x: float, y: float, w: float, h: float, r: float, c_top: RGB, c_bot: RGB, alpha: float = 1.0
    ) -> None:
        self.fill_poly_vgrad(round_poly_pts(x, y, w, h, r), c_top, c_bot, alpha)

    def stroke_polyline(
        self,
        pts: list[Pt],
        width_start: float,
        width_end: float | None,
        color: RGB,
        alpha: float = 1.0,
        caps: bool = True,
        closed: bool = False,
    ) -> None:
        if len(pts) < 2 or alpha <= 0.0:
            return
        if width_end is None:
            width_end = width_start
        if closed:
            pts = list(pts) + [pts[0]]
        left: list[Pt] = []
        right: list[Pt] = []
        n = len(pts)
        for i in range(n):
            t = i / (n - 1)
            hw = 0.5 * lerp(width_start, width_end, t)
            if i == 0:
                dx = pts[1][0] - pts[0][0]
                dy = pts[1][1] - pts[0][1]
            elif i == n - 1:
                dx = pts[-1][0] - pts[-2][0]
                dy = pts[-1][1] - pts[-2][1]
            else:
                dx = pts[i + 1][0] - pts[i - 1][0]
                dy = pts[i + 1][1] - pts[i - 1][1]
            ln = math.hypot(dx, dy)
            nx, ny = (0.0, -1.0) if ln < 1e-6 else (-dy / ln, dx / ln)
            left.append((pts[i][0] + nx * hw, pts[i][1] + ny * hw))
            right.append((pts[i][0] - nx * hw, pts[i][1] - ny * hw))
        self.fill_poly(left + right[::-1], color, alpha)
        if caps and not closed:
            self.fill_circle(pts[0][0], pts[0][1], width_start * 0.5, color, alpha)
            self.fill_circle(pts[-1][0], pts[-1][1], width_end * 0.5, color, alpha)

    def stroke_bezier(
        self,
        p0: Pt,
        p1: Pt,
        p2: Pt,
        p3: Pt,
        w0: float,
        w1: float,
        color: RGB,
        alpha: float = 1.0,
        steps: int = 24,
        caps: bool = True,
    ) -> None:
        self.stroke_polyline(bezier_cubic(p0, p1, p2, p3, steps), w0, w1, color, alpha, caps=caps)


class MaskCanvas:
    """1-channel overwrite mask enabling zero-overlap multi-level soft shadows."""

    def __init__(self, width: int, height: int, scale: int = SCALE) -> None:
        self.w = width
        self.h = height
        self.scale = scale
        self.buf = bytearray(width * height)
        self._val_cache: dict[int, bytes] = {}
        self.y_min = height
        self.y_max = 0

    def _unit(self, val: int) -> bytes:
        u = self._val_cache.get(val)
        if u is None:
            u = bytes([val]) * self.w
            self._val_cache[val] = u
        return u

    def _span(self, py: int, x0: int, x1: int, val: int) -> None:
        if py < 0 or py >= self.h:
            return
        if x0 < 0:
            x0 = 0
        if x1 > self.w:
            x1 = self.w
        if x1 <= x0:
            return
        if py < self.y_min:
            self.y_min = py
        if py > self.y_max:
            self.y_max = py
        base = py * self.w
        self.buf[base + x0 : base + x1] = self._unit(val)[: x1 - x0]

    def fill_poly(self, pts: list[Pt], val: int) -> None:
        if len(pts) < 3:
            return
        s = self.scale
        spts = [(x * s, y * s) for x, y in pts]
        ys = [p[1] for p in spts]
        y_min = max(0, int(math.floor(min(ys))))
        y_max = min(self.h - 1, int(math.ceil(max(ys))))
        edges: list[tuple[float, float, float, float]] = []
        n = len(spts)
        for i in range(n):
            x0, y0 = spts[i]
            x1, y1 = spts[(i + 1) % n]
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
        if not edges:
            return
        xs: list[float] = []
        for py in range(y_min, y_max + 1):
            yf = py + 0.5
            xs.clear()
            for y0, y1, x0, inv_m in edges:
                if y0 <= yf < y1:
                    xs.append(x0 + (yf - y0) * inv_m)
            if len(xs) < 2:
                continue
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                self._span(py, int(round(xs[k])), int(round(xs[k + 1])), val)

    def fill_ellipse(self, cx: float, cy: float, rx: float, ry: float, val: int, angle_deg: float = 0.0) -> None:
        if abs(angle_deg) < 0.05:
            s = self.scale
            scx, scy, srx, sry = cx * s, cy * s, rx * s, ry * s
            y0 = max(0, int(math.floor(scy - sry)))
            y1 = min(self.h - 1, int(math.ceil(scy + sry)))
            inv_sry = 1.0 / max(1e-6, sry)
            for py in range(y0, y1 + 1):
                dy = (py + 0.5 - scy) * inv_sry
                t = 1.0 - dy * dy
                if t <= 0.0:
                    continue
                hx = srx * math.sqrt(t)
                self._span(py, int(round(scx - hx)), int(round(scx + hx)), val)
        else:
            steps = max(28, int(max(rx, ry) * 0.55))
            rad = math.radians(angle_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            pts = [
                (
                    cx + math.cos(2.0 * math.pi * i / steps) * rx * ca - math.sin(2.0 * math.pi * i / steps) * ry * sa,
                    cy + math.cos(2.0 * math.pi * i / steps) * rx * sa + math.sin(2.0 * math.pi * i / steps) * ry * ca,
                )
                for i in range(steps)
            ]
            self.fill_poly(pts, val)

    def fill_circle(self, cx: float, cy: float, r: float, val: int) -> None:
        self.fill_ellipse(cx, cy, r, r, val)

    def stroke_bezier(
        self, p0: Pt, p1: Pt, p2: Pt, p3: Pt, w0: float, w1: float, val: int, steps: int = 26
    ) -> None:
        pts = bezier_cubic(p0, p1, p2, p3, steps)
        left: list[Pt] = []
        right: list[Pt] = []
        n = len(pts)
        for i in range(n):
            t = i / (n - 1)
            hw = 0.5 * lerp(w0, w1, t)
            if i == 0:
                dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
            elif i == n - 1:
                dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
            else:
                dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
            ln = math.hypot(dx, dy)
            nx, ny = (0.0, -1.0) if ln < 1e-6 else (-dy / ln, dx / ln)
            left.append((pts[i][0] + nx * hw, pts[i][1] + ny * hw))
            right.append((pts[i][0] - nx * hw, pts[i][1] - ny * hw))
        self.fill_poly(left + right[::-1], val)
        self.fill_circle(pts[0][0], pts[0][1], w0 * 0.5, val)
        self.fill_circle(pts[-1][0], pts[-1][1], w1 * 0.5, val)

    def composite_onto(self, canvas: Canvas, color: RGB, level_alphas: dict[int, float]) -> None:
        """Composite each disjoint level via C-speed regex contiguous-run matching."""
        if self.y_max < self.y_min:
            return
        patterns = {lv: re.compile(bytes([lv]) + b"+") for lv in sorted(level_alphas)}
        w = self.w
        buf = self.buf
        for py in range(self.y_min, self.y_max + 1):
            row = bytes(buf[py * w : (py + 1) * w])
            if not any(row):
                continue
            for lv, pat in patterns.items():
                alpha = level_alphas[lv]
                for m in pat.finditer(row):
                    canvas.fill_span(py, m.start(), m.end(), color, alpha)


# ---------------------------------------------------------------------------
# Scene Drawing Functions
# ---------------------------------------------------------------------------

def draw_room_background(c: Canvas, rng: random.Random) -> None:
    # Smooth banding-free golden-hour wall (bright sunlit left, cozy honey right).
    c.fill_bilerp_rect(
        0, 0, 1024, 608,
        tl=(255, 240, 206),
        tr=(228, 184, 140),
        bl=(246, 204, 152),
        br=(208, 158, 114),
    )

    # Soft organic plaster washes for warm painterly texture (never striped).
    for _ in range(72):
        px = rng.uniform(0, 1024)
        py = rng.uniform(0, 520)
        rx = rng.uniform(60, 165)
        ry = rng.uniform(32, 90)
        if rng.random() < 0.55:
            c.fill_ellipse(px, py, rx, ry, (255, 244, 218), rng.uniform(0.025, 0.06))
        else:
            c.fill_ellipse(px, py, rx, ry, (192, 140, 98), rng.uniform(0.02, 0.045))

    # Subtle wainscoting panel molding on lower wall.
    c.fill_rect(0, 502, 1024, 5, (255, 244, 224), 0.78)
    c.fill_rect(0, 507, 1024, 4, (176, 130, 92), 0.42)
    c.fill_bilerp_rect(
        0, 511, 1024, 92,
        tl=(236, 198, 152),
        tr=(208, 164, 122),
        bl=(222, 178, 132),
        br=(192, 146, 104),
    )
    for px in range(18, 1000, 166):
        c.fill_rect(px, 522, 142, 66, (244, 210, 168), 0.36)
        c.fill_rect(px, 522, 142, 3.5, (176, 132, 92), 0.36)
        c.fill_rect(px, 522, 3.5, 66, (176, 132, 92), 0.28)
        c.fill_rect(px, 584.5, 142, 3.5, (255, 238, 208), 0.44)

    # Stepped cream baseboard molding.
    c.fill_vgrad(0, 600, 1024, 44, (248, 232, 206), (218, 188, 152))
    c.fill_rect(0, 600, 1024, 4.5, (255, 248, 232), 0.88)
    c.fill_rect(0, 612, 1024, 2.5, (176, 138, 104), 0.42)
    c.fill_rect(0, 641, 1024, 6, (96, 56, 30), 0.58)

    # Warm honey-oak hardwood planks with perspective stagger & soft wood grain.
    c.fill_bilerp_rect(
        0, 645, 1024, 379,
        tl=(206, 144, 82),
        tr=(168, 108, 56),
        bl=(172, 110, 56),
        br=(122, 72, 36),
    )
    plank_ys = [645, 682, 726, 776, 834, 900, 972, 1024]
    plank_shifts = [10, -8, 16, -12, 6]
    for r_idx in range(len(plank_ys) - 1):
        y0 = plank_ys[r_idx]
        y1 = plank_ys[r_idx + 1]
        ph = y1 - y0
        x = -((r_idx * 187) % 260)
        p_idx = r_idx * 3
        while x < 1024:
            pw = 215 + ((r_idx * 61 + p_idx * 43) % 120)
            sh = plank_shifts[p_idx % len(plank_shifts)]
            tint = (232, 178, 118) if sh > 0 else (112, 66, 32)
            c.fill_rect(x, y0, pw, ph, tint, abs(sh) * 0.011)
            # Subtle wood grain streaks + occasional warm knot.
            for g_i in range(5):
                gy = y0 + (g_i + 0.4) * (ph / 5.0) + rng.uniform(-1.5, 1.5)
                c.fill_rect(x + 5, gy, pw - 10, rng.uniform(1.0, 2.2), (104, 58, 28), rng.uniform(0.06, 0.14))
            if rng.random() < 0.35:
                kx = x + rng.uniform(35, pw - 35)
                ky = y0 + rng.uniform(8, ph - 8)
                c.fill_ellipse(kx, ky, rng.uniform(5, 10), rng.uniform(2.2, 3.8), (88, 48, 22), 0.24)
            if 0 < x < 1024:
                c.fill_rect(x - 1, y0, 2.2, ph, (84, 46, 22), 0.42)
            x += pw
            p_idx += 1
        c.fill_rect(0, y0, 1024, 2.4, (82, 44, 20), 0.44)
        c.fill_rect(0, y0 + 2.4, 1024, 1.4, (242, 198, 144), 0.22)

    # Golden window light pool falling softly across floor left.
    c.fill_soft_ellipse(248, 792, 345, 190, (255, 234, 176), 0.26, layers=14, power=1.5)


def draw_wall_art(c: Canvas) -> None:
    # Slightly crooked abstract golden-hills painting (no text, no people).
    cx, cy = 796.0, 194.0
    ang = -7.2
    fw, fh = 190.0, 148.0

    def rrect(x: float, y: float, w: float, h: float) -> list[Pt]:
        return rotate_pts([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], cx, cy, ang)

    # Wire & brass nail above slightly tilted frame.
    c.stroke_polyline([(cx - 44, cy - fh * 0.5 + 4), (cx, cy - fh * 0.5 - 26), (cx + 44, cy - fh * 0.5 + 4)], 2.2, 2.2, (98, 68, 48), 0.65)
    c.fill_circle(cx, cy - fh * 0.5 - 26, 4.4, (86, 56, 38), 0.92)
    c.fill_circle(cx - 1.2, cy - fh * 0.5 - 27, 1.6, (226, 186, 134), 0.7)

    # Soft layered wall drop shadow.
    sh = [(px + 12, py + 15) for px, py in rrect(cx - fw * 0.5, cy - fh * 0.5, fw, fh)]
    c.fill_poly(sh, (108, 68, 48), 0.22)
    c.fill_poly([(px - 3, py - 3) for px, py in sh], (108, 68, 48), 0.22)

    # Walnut frame with bevel highlights.
    c.fill_poly(rrect(cx - fw * 0.5, cy - fh * 0.5, fw, fh), (104, 62, 36), 1.0)
    c.fill_poly(rrect(cx - fw * 0.5 + 4, cy - fh * 0.5 + 4, fw - 8, fh - 8), (146, 94, 56), 1.0)
    c.fill_poly(rrect(cx - fw * 0.5 + 11, cy - fh * 0.5 + 11, fw - 22, fh - 22), (249, 238, 216), 1.0)

    # Artwork sky & rolling warm hills.
    ax, ay, aw, ah = cx - fw * 0.5 + 24, cy - fh * 0.5 + 22, fw - 48, fh - 44
    c.fill_poly_vgrad(rrect(ax, ay, aw, ah), (248, 218, 168), (236, 184, 130))
    sx, sy = rotate_pts([(ax + 44, ay + 36)], cx, cy, ang)[0]
    c.fill_soft_ellipse(sx, sy, 28, 28, (255, 214, 128), 0.35, layers=6)
    c.fill_circle(sx, sy, 19, (234, 118, 54), 0.96)
    h1 = rotate_pts(
        [(ax, ay + ah), (ax, ay + 56), (ax + 44, ay + 38), (ax + 98, ay + 62), (ax + aw, ay + 46), (ax + aw, ay + ah)],
        cx, cy, ang,
    )
    c.fill_poly(h1, (64, 118, 116), 1.0)
    h2 = rotate_pts(
        [(ax, ay + ah), (ax, ay + 74), (ax + 58, ay + 58), (ax + aw, ay + 78), (ax + aw, ay + ah)],
        cx, cy, ang,
    )
    c.fill_poly(h2, (192, 98, 56), 1.0)
    # Subtle glass sheen diagonal across framed art.
    sheen = rotate_pts([(ax + 12, ay), (ax + 42, ay), (ax + 10, ay + ah), (ax, ay + ah)], cx, cy, ang)
    c.fill_poly(sheen, (255, 250, 236), 0.14)


def draw_sunbeam(c: Canvas) -> None:
    # Soft diagonal sunlit window shafts framing the guilty shadow stage.
    c.fill_poly([(0, 0), (350, 0), (880, 620), (320, 1024), (0, 1024)], (255, 242, 200), 0.11)
    c.fill_poly([(0, 80), (240, 0), (700, 560), (210, 920), (0, 720)], (255, 248, 218), 0.11)


def draw_potted_plant(c: Canvas) -> None:
    # Graceful organic teardrop leaves behind right sofa corner.
    def draw_leaf(p0: Pt, p1: Pt, p2: Pt, p3: Pt, width: float, col: RGB, hi: RGB) -> None:
        stem = bezier_cubic(p0, p1, p2, p3, 20)
        # Soft cast shadow on sunlit wall.
        sh_stem = [(px + 13, py + 11) for px, py in stem]
        c.stroke_polyline(sh_stem[:14], 5.0, 2.2, (112, 72, 48), 0.14)
        base = stem[9]
        tip = stem[-1]
        dx, dy = tip[0] - base[0], tip[1] - base[1]
        ln = math.hypot(dx, dy)
        ux, uy = dx / max(1e-6, ln), dy / max(1e-6, ln)
        nx, ny = -uy, ux
        # Curved organic teardrop blade.
        p_l1 = (base[0] + ux * ln * 0.28 + nx * width * 0.95, base[1] + uy * ln * 0.28 + ny * width * 0.95)
        p_l2 = (base[0] + ux * ln * 0.72 + nx * width * 0.65, base[1] + uy * ln * 0.72 + ny * width * 0.65)
        p_r1 = (base[0] + ux * ln * 0.28 - nx * width * 0.95, base[1] + uy * ln * 0.28 - ny * width * 0.95)
        p_r2 = (base[0] + ux * ln * 0.72 - nx * width * 0.65, base[1] + uy * ln * 0.72 - ny * width * 0.65)
        blade = closed_bezier_poly([
            (base, p_l1, p_l2, tip),
            (tip, p_r2, p_r1, base),
        ], steps_per_seg=14)
        c.fill_poly([(px + 13, py + 11) for px, py in blade], (112, 72, 48), 0.14)
        c.stroke_polyline(stem[:12], 5.8, 3.0, (52, 92, 54), 1.0)
        c.fill_poly(blade, col, 1.0)
        # Half-leaf sunlit highlight side.
        hi_blade = bezier_cubic(base, p_l1, p_l2, tip, 14) + [base]
        c.fill_poly(hi_blade, hi, 0.34)
        # Midrib vein.
        c.stroke_polyline([base, (base[0] + ux * ln * 0.88, base[1] + uy * ln * 0.88)], 2.4, 0.6, (166, 212, 138), 0.5)

    bx, by = 958.0, 424.0
    draw_leaf((bx, by), (918, 354), (866, 266), (912, 198), 32, (52, 114, 68), (118, 178, 108))
    draw_leaf((bx, by), (976, 338), (1012, 246), (1002, 178), 34, (44, 98, 58), (98, 158, 92))
    draw_leaf((bx, by), (904, 386), (842, 334), (812, 272), 28, (66, 130, 76), (132, 192, 114))
    draw_leaf((bx, by), (986, 382), (1026, 326), (1034, 260), 28, (56, 118, 68), (112, 170, 102))
    draw_leaf((bx, by), (944, 370), (908, 300), (888, 246), 24, (82, 148, 86), (154, 210, 128))

    # Terracotta pot rim peeking behind right corner of sofa.
    c.fill_round_rect_vgrad(910, 412, 92, 88, 10, (198, 104, 62), (152, 72, 40))
    c.fill_round_rect_vgrad(903, 403, 106, 20, 7, (218, 124, 78), (176, 86, 48))
    c.fill_rect(908, 423, 96, 5, (124, 56, 30), 0.55)


def draw_guilty_cat_shadow(c: Canvas) -> None:
    """Giant seamless organic cat shadow clawing toward the torn sofa arm.

    Rendered onto a 1-channel overwrite MaskCanvas with 5 smooth optical-penumbra
    growth levels so overlapping anatomy NEVER double-exposes.
    """
    mask = MaskCanvas(c.w, c.h, c.scale)

    def paint_silhouette(val: int, grow: float) -> None:
        # Organic curved arched-back torso rising from behind the innocent cat.
        torso = closed_bezier_poly([
            ((194 - grow, 540), (156 - grow, 420), (144 - grow, 272 - grow), (218, 198 - grow)),
            ((218, 198 - grow), (284, 134 - grow), (362, 160 - grow), (412 + grow, 204)),
            ((412 + grow, 204), (446 + grow, 268), (418 + grow, 418), (344 + grow, 548)),
            ((344 + grow, 548), (294, 562), (242, 560), (194 - grow, 540)),
        ], steps_per_seg=18)
        mask.fill_poly(torso, val)

        # Expressive puffy S-curved tail arcing dramatically on the left.
        mask.stroke_bezier(
            (196, 444), (46 - grow, 354), (42 - grow, 168 - grow), (138, 112 - grow),
            50 + grow * 1.6, 26 + grow * 1.2, val, steps=28
        )
        # Organic flared tail fur wisps (not stiff triangles).
        for p0, p1, p2, p3, ws in [
            ((104, 314), (78 - grow, 296), (62 - grow, 286), (50 - grow, 276), 16),
            ((90, 238), (64 - grow, 218), (50 - grow, 206), (40 - grow, 194), 15),
            ((104, 166), (82 - grow, 146), (72 - grow, 130), (66 - grow, 116), 13),
        ]:
            mask.stroke_bezier(p0, p1, p2, p3, ws + grow * 0.7, 3.0 + grow * 0.3, val, steps=10)

        # Rounded mischievous feline head in 3/4 right-facing profile.
        hx, hy = 426.0, 180.0
        mask.fill_ellipse(hx, hy, 60 + grow, 50 + grow, val, angle_deg=10)
        # Curved back ear.
        ear_l = closed_bezier_poly([
            ((hx - 42 - grow * 0.5, hy - 14), (hx - 54 - grow * 0.7, hy - 66), (hx - 52 - grow * 0.6, hy - 102 - grow), (hx - 36, hy - 108 - grow)),
            ((hx - 36, hy - 108 - grow), (hx - 20, hy - 94), (hx - 8, hy - 66), (hx + 2, hy - 38)),
            ((hx + 2, hy - 38), (hx - 14, hy - 22), (hx - 30, hy - 16), (hx - 42 - grow * 0.5, hy - 14)),
        ], steps_per_seg=10)
        mask.fill_poly(ear_l, val)
        # Curved front ear.
        ear_r = closed_bezier_poly([
            ((hx - 2, hy - 40), (hx + 8, hy - 78), (hx + 22, hy - 108 - grow), (hx + 34 + grow * 0.3, hy - 108 - grow)),
            ((hx + 34 + grow * 0.3, hy - 108 - grow), (hx + 46 + grow * 0.6, hy - 82), (hx + 52 + grow * 0.6, hy - 44), (hx + 48 + grow * 0.5, hy - 12)),
            ((hx + 48 + grow * 0.5, hy - 12), (hx + 30, hy - 16), (hx + 12, hy - 28), (hx - 2, hy - 40)),
        ], steps_per_seg=10)
        mask.fill_poly(ear_r, val)

        # Rounded feline muzzle + cheeky cheek fluff.
        mask.fill_ellipse(hx + 46 + grow * 0.4, hy + 8, 30 + grow * 0.6, 20 + grow * 0.5, val, angle_deg=14)
        mask.fill_ellipse(hx + 40, hy + 28, 22 + grow * 0.4, 10 + grow * 0.3, val, angle_deg=24)
        # Fluffy back cheek ruff silhouettes.
        mask.stroke_bezier((hx - 30, hy + 8), (hx - 54 - grow, hy + 16), (hx - 66 - grow, hy + 24), (hx - 74 - grow, hy + 30), 22 + grow, 4 + grow * 0.3, val, steps=10)
        # 3 unmistakable cat whisker silhouettes extending forward from muzzle!
        if grow <= 5.0:
            for dy, droop in [(-4, -14), (4, 2), (12, 18)]:
                mask.stroke_bezier(
                    (hx + 64, hy + 8 + dy),
                    (hx + 88, hy + 6 + dy + droop * 0.2),
                    (hx + 110, hy + 10 + dy + droop * 0.6),
                    (hx + 128, hy + 14 + dy + droop),
                    4.2 + grow * 0.5, 1.2 + grow * 0.2, val, steps=10
                )

        # Upper outstretched lunging arm & splayed curved claws!
        mask.stroke_bezier(
            (390, 240), (470, 224 - grow * 0.4), (538, 250), (586 + grow * 0.5, 308),
            44 + grow * 1.4, 30 + grow * 1.2, val, steps=22
        )
        px1, py1 = 592.0, 318.0
        mask.fill_ellipse(px1, py1, 29 + grow, 23 + grow, val, angle_deg=32)
        for p0, p1, p2, p3 in [
            ((px1 + 14, py1 - 14), (px1 + 38, py1 - 18), (px1 + 64, py1 - 8), (px1 + 82 + grow, py1 + 18)),
            ((px1 + 18, py1 - 2), (px1 + 46, py1 + 0), (px1 + 68, py1 + 18), (px1 + 80 + grow, py1 + 48)),
            ((px1 + 14, py1 + 10), (px1 + 38, py1 + 22), (px1 + 52, py1 + 44), (px1 + 58 + grow, py1 + 74)),
            ((px1 + 2, py1 + 16), (px1 + 18, py1 + 34), (px1 + 22, py1 + 58), (px1 + 20 + grow, py1 + 84)),
        ]:
            mask.stroke_bezier(p0, p1, p2, p3, 12 + grow * 0.7, 2.0 + grow * 0.2, val, steps=12)

        # Lower lunging arm & splayed curved claws reaching straight into torn sofa arm!
        mask.stroke_bezier(
            (372, 322), (446, 338), (498, 376), (534 + grow * 0.4, 428),
            40 + grow * 1.3, 26 + grow * 1.1, val, steps=22
        )
        px2, py2 = 540.0, 436.0
        mask.fill_ellipse(px2, py2, 24 + grow, 19 + grow, val, angle_deg=36)
        for p0, p1, p2, p3 in [
            ((px2 + 12, py2 - 12), (px2 + 34, py2 - 12), (px2 + 54, py2 + 4), (px2 + 68 + grow, py2 + 28)),
            ((px2 + 14, py2 + 2), (px2 + 36, py2 + 10), (px2 + 50, py2 + 28), (px2 + 56 + grow, py2 + 56)),
            ((px2 + 6, py2 + 12), (px2 + 22, py2 + 26), (px2 + 28, py2 + 48), (px2 + 24 + grow, py2 + 72)),
        ]:
            mask.stroke_bezier(p0, p1, p2, p3, 10 + grow * 0.6, 1.8 + grow * 0.2, val, steps=12)

    # Paint outermost penumbra first, overwriting inward to core (zero overlaps!).
    paint_silhouette(1, grow=15.0)
    paint_silhouette(2, grow=9.5)
    paint_silhouette(3, grow=5.0)
    paint_silhouette(4, grow=2.0)
    paint_silhouette(5, grow=0.0)

    # Composite in a single clean pass onto the sunlit wall!
    mask.composite_onto(
        c,
        color=(68, 40, 52),
        level_alphas={
            1: 0.08,
            2: 0.16,
            3: 0.28,
            4: 0.46,
            5: 0.72,
        },
    )

    # Subtle sunlit-wall mischievous eye slit & grin glint cut softly inside shadow head.
    wall_gleam = (242, 196, 146)
    c.fill_poly([(436, 166), (464, 158), (456, 174)], wall_gleam, 0.34)
    c.stroke_bezier((446, 194), (462, 200), (478, 196), (490, 186), 3.6, 1.0, wall_gleam, 0.28, steps=10)

    # Expressive curved swipe motion lines connecting shadow claws straight to torn sofa arm!
    for idx, (x0, y0, x1, y1) in enumerate([
        (634, 368, 528, 488),
        (658, 386, 558, 504),
        (606, 396, 504, 506),
    ]):
        c.stroke_bezier(
            (x0, y0),
            ((x0 + x1) * 0.5 + 22, (y0 + y1) * 0.5 - 14),
            ((x0 + x1) * 0.5 + 6, (y0 + y1) * 0.5 + 12),
            (x1, y1),
            5.0 - idx * 0.8,
            1.2,
            (78, 46, 56),
            0.28,
        )


def draw_rug(c: Canvas) -> None:
    cx, cy = 278.0, 846.0
    c.fill_soft_ellipse(cx + 8, cy + 12, 256, 98, (68, 34, 14), 0.36, layers=9, power=1.5)
    rings = [
        (246, 92, (142, 58, 40)),
        (232, 87, (224, 182, 130)),
        (213, 79, (176, 84, 52)),
        (190, 70, (240, 212, 168)),
        (162, 59, (60, 114, 108)),
        (132, 48, (228, 186, 132)),
        (100, 36, (172, 80, 50)),
        (68, 24, (238, 208, 162)),
    ]
    for rx, ry, col in rings:
        c.fill_ellipse(cx, cy, rx, ry, col, 1.0)
    # Soft braided stitch rhythm.
    for ring_rx, ring_ry in [(223, 83), (176, 64), (116, 42)]:
        for i in range(48):
            a = 2.0 * math.pi * i / 48.0
            sx = cx + math.cos(a) * ring_rx
            sy = cy + math.sin(a) * ring_ry
            c.fill_ellipse(sx, sy, 3.6, 1.8, (102, 44, 26), 0.24, angle_deg=math.degrees(a) + 90)


def draw_stuffing_puff(c: Canvas, cx: float, cy: float, size: float, rng: random.Random) -> None:
    """Lush layered cotton/foam stuffing cloud with warm sunlit crown."""
    lobes: list[tuple[float, float, float]] = [(0.0, 0.0, 0.54)]
    count = 7
    for i in range(count):
        a = 2.0 * math.pi * i / count + rng.uniform(-0.24, 0.24)
        dist = size * rng.uniform(0.32, 0.52)
        rad = size * rng.uniform(0.28, 0.42)
        lobes.append((math.cos(a) * dist, math.sin(a) * dist, rad / size))
    for lx, ly, lr in lobes:
        c.fill_circle(cx + lx + size * 0.08, cy + ly + size * 0.14, size * lr, (18, 42, 46), 0.24)
    for lx, ly, lr in lobes:
        c.fill_circle(cx + lx, cy + ly + size * 0.07, size * lr, (216, 208, 194), 1.0)
    for lx, ly, lr in lobes:
        c.fill_circle(cx + lx - size * 0.04, cy + ly - size * 0.03, size * lr * 0.88, (248, 243, 228), 1.0)
    for lx, ly, lr in lobes[:4]:
        c.fill_circle(cx + lx - size * 0.09, cy + ly - size * 0.10, size * lr * 0.52, (255, 255, 249), 0.94)
    # Tiny wispy cotton curl escaping the puff.
    c.stroke_bezier(
        (cx + size * 0.25, cy - size * 0.2),
        (cx + size * 0.65, cy - size * 0.45),
        (cx + size * 0.88, cy - size * 0.15),
        (cx + size * 0.72, cy + size * 0.15),
        size * 0.12, size * 0.03, (252, 248, 236), 0.86, steps=10
    )


def draw_fur_tuft(
    c: Canvas, cx: float, cy: float, scale: float, angle_deg: float, rng: random.Random
) -> None:
    """Delicate wispy ginger-and-cream cat fur clump matching our innocent tabby."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def xf(x: float, y: float) -> Pt:
        return (cx + (x * ca - y * sa) * scale, cy + (x * sa + y * ca) * scale)

    c.fill_ellipse(cx + 1.0, cy + 2.5, 11 * scale, 4 * scale, (26, 40, 42), 0.18, angle_deg=angle_deg)
    # Fine curved multi-strand fur wisps fanning from one soft center.
    strands = [
        ((-12, 2), (-4, -6), (5, -8), (13, -3), (226, 126, 50), 3.0),
        ((-9, 4), (-1, -3), (7, -4), (15, 2), (246, 174, 96), 2.5),
        ((-11, -1), (-3, -9), (4, -12), (11, -8), (194, 96, 36), 2.2),
        ((-7, 3), (1, -4), (6, -5), (12, -1), (255, 238, 206), 1.6),
    ]
    for p0, p1, p2, p3, col, w0 in strands:
        jx = rng.uniform(-1.5, 1.5)
        jy = rng.uniform(-1.5, 1.5)
        c.stroke_bezier(
            xf(p0[0] + jx, p0[1] + jy),
            xf(p1[0] + jx, p1[1] + jy),
            xf(p2[0] + jx, p2[1] + jy),
            xf(p3[0] + jx, p3[1] + jy),
            w0 * scale, 0.55 * scale, col, 0.94, steps=10
        )


def draw_curved_claw_tear(
    c: Canvas, p0: Pt, p1: Pt, p2: Pt, p3: Pt, w0: float, pale: RGB, dark: RGB
) -> None:
    pts = bezier_cubic(p0, p1, p2, p3, 18)
    c.stroke_polyline(pts, w0, 1.1, pale, 0.72)
    off_pts = [(x + 1.8, y + 1.8) for x, y in pts]
    c.stroke_polyline(off_pts, max(1.4, w0 * 0.48), 0.6, dark, 0.86)


def draw_sofa(c: Canvas, rng: random.Random) -> None:
    teal_hi = (78, 160, 168)
    teal_mid = (36, 106, 116)
    teal_dk = (18, 64, 72)
    teal_deep = (10, 38, 44)
    piping = (96, 174, 180)
    wood_leg = (106, 60, 32)
    wood_leg_hi = (152, 96, 54)

    # Rich floor contact shadow grounding entire sofa.
    c.fill_soft_ellipse(706, 808, 304, 58, (50, 26, 14), 0.52, layers=11, power=1.5)

    # Tapered walnut legs.
    for lx, ly, w_top, w_bot, h_leg in [
        (444, 756, 22, 14, 58),
        (920, 756, 22, 14, 58),
        (518, 748, 18, 12, 44),
        (850, 748, 18, 12, 44),
    ]:
        leg = [(lx - w_top * 0.5, ly), (lx + w_top * 0.5, ly), (lx + w_bot * 0.5, ly + h_leg), (lx - w_bot * 0.5, ly + h_leg)]
        c.fill_poly(leg, wood_leg, 1.0)
        c.fill_poly([leg[0], (lx - 1, ly), (lx - 1, ly + h_leg), leg[3]], wood_leg_hi, 0.52)

    # Sofa back frame (rounded top silhouette).
    back_poly = round_poly_pts(426, 392, 536, 274, 40)
    c.fill_poly_vgrad(back_poly, teal_mid, teal_deep)
    c.fill_soft_ellipse(694, 408, 220, 18, teal_hi, 0.36, layers=6)
    # Recessed inner backrest where right back cushion toppled off!
    c.fill_round_rect(696, 422, 226, 178, 20, teal_deep, 0.78)
    c.fill_soft_ellipse(808, 520, 96, 62, (16, 56, 64), 0.32, layers=6)
    # Curved claw rake tracks on exposed backrest.
    for dx in (0, 18, 36):
        draw_curved_claw_tear(
            c,
            (736 + dx, 456), (766 + dx, 478), (796 + dx, 506), (824 + dx, 540),
            3.6, (124, 184, 188), teal_deep
        )

    # Left back cushion (plush pillowed cushion, slightly askew).
    bc_pts = rotate_pts(round_poly_pts(478, 406, 228, 190, 28), 592, 501, -2.8)
    c.fill_poly([(px + 10, py + 12) for px, py in bc_pts], teal_deep, 0.56)
    c.fill_poly_vgrad(bc_pts, (62, 142, 152), (22, 74, 82))
    c.stroke_polyline(bc_pts, 3.0, 3.0, piping, 0.45, closed=True)
    c.fill_soft_ellipse(560, 450, 82, 34, teal_hi, 0.5, layers=7)
    # Tuft button & subtle radiating creases.
    c.fill_circle(590, 496, 10, teal_deep, 0.78)
    c.fill_circle(588, 494, 5.5, (28, 84, 92), 0.85)
    for ang_d in (-35, 35, 145, -145):
        r = math.radians(ang_d)
        c.stroke_polyline([(590 + math.cos(r) * 10, 496 + math.sin(r) * 10), (590 + math.cos(r) * 32, 496 + math.sin(r) * 26)], 3.2, 0.8, teal_deep, 0.34)
    # Curved claw slashes across upper-left back cushion.
    for dx in (0, 15, 30):
        draw_curved_claw_tear(
            c,
            (496 + dx, 444), (512 + dx, 480), (528 + dx, 514), (548 + dx, 550),
            4.2, (158, 212, 214), teal_deep
        )

    # Sofa lower apron/skirt box.
    c.fill_round_rect_vgrad(414, 678, 558, 90, 20, teal_mid, teal_deep)
    c.fill_rect(424, 678, 538, 7, (8, 28, 34), 0.68)
    c.stroke_polyline([(424, 756), (962, 756)], 2.6, 2.6, (28, 86, 94), 0.48)

    # Left seat cushion (hero cat-shaped dent zone!).
    lsc = round_poly_pts(466, 576, 250, 118, 28)
    c.fill_poly_vgrad(lsc, (64, 146, 156), (22, 72, 80))
    c.stroke_polyline(lsc, 2.8, 2.8, piping, 0.46, closed=True)
    c.fill_round_rect(488, 582, 206, 14, 7, (96, 174, 182), 0.42)

    # Right seat cushion (slightly pushed askew).
    rc_pts = rotate_pts(round_poly_pts(704, 578, 226, 116, 28), 817, 636, 1.8)
    c.fill_poly_vgrad(rc_pts, (56, 134, 144), (18, 64, 72))
    c.stroke_polyline(rc_pts, 2.8, 2.8, piping, 0.42, closed=True)
    c.fill_soft_ellipse(796, 606, 74, 18, teal_hi, 0.36, layers=6)
    for dx in (0, 14, 27):
        draw_curved_claw_tear(
            c,
            (780 + dx, 600), (798 + dx, 624), (818 + dx, 646), (840 + dx, 670),
            3.6, (152, 204, 206), teal_deep
        )

    # **THE UNMISTAKABLE CAT-SHAPED SLEEPING DENT** on left seat cushion!
    dcx, dcy = 598.0, 630.0
    # Warm rim compression highlight framing the entire dent.
    c.fill_soft_ellipse(dcx, dcy + 14, 98, 36, (108, 182, 188), 0.34, layers=6)
    # Soft dark curled cat-body depression (deep, crystal clear at 160px!).
    c.fill_soft_ellipse(dcx + 10, dcy + 2, 74, 30, (6, 26, 32), 0.88, layers=10, power=1.8)
    # Distinct round cat-head hollow on left side.
    c.fill_ellipse(dcx - 42, dcy - 4, 31, 22, (6, 24, 30), 0.84)
    # Crisp twin triangular cat-ear indentations crowning the head hollow!
    c.fill_poly([(dcx - 66, dcy - 10), (dcx - 64, dcy - 38), (dcx - 44, dcy - 18)], (6, 24, 30), 0.84)
    c.fill_poly([(dcx - 42, dcy - 18), (dcx - 28, dcy - 40), (dcx - 20, dcy - 12)], (6, 24, 30), 0.84)
    # Curled tail hollow wrapping along right/front edge.
    c.stroke_bezier(
        (dcx + 68, dcy), (dcx + 92, dcy + 18), (dcx + 42, dcy + 36), (dcx - 10, dcy + 28),
        14, 7, (6, 24, 30), 0.68, steps=16
    )
    # Bright plush lower lip rim catching sunlit bounce light -> instant 3D hollow!
    c.stroke_bezier(
        (dcx - 68, dcy + 22), (dcx - 12, dcy + 42), (dcx + 50, dcy + 38), (dcx + 86, dcy + 16),
        6.0, 1.4, (118, 190, 194), 0.56, steps=18
    )
    # Delicate wispy ginger fur tufts (kept mostly on rim so cat-dent silhouette stays crystal clear!).
    for fx, fy, fsc, fang in [
        (572, 652, 1.0, -14),
        (634, 650, 1.05, 16),
        (658, 622, 0.9, -32),
        (532, 616, 0.85, 28),
        (596, 626, 0.82, 8),
        (626, 618, 0.78, -22),
    ]:
        draw_fur_tuft(c, fx, fy, fsc, fang, rng)

    # Right armrest.
    r_arm = round_poly_pts(910, 486, 94, 276, 36)
    c.fill_poly_vgrad(r_arm, teal_mid, teal_deep)
    c.fill_soft_ellipse(950, 514, 34, 26, teal_hi, 0.44, layers=6)
    c.fill_rect(910, 512, 9, 224, teal_deep, 0.48)

    # **LEFT ARMREST** — hero shredded wreckage zone RIGHT beside the innocent cat!
    l_arm = round_poly_pts(388, 488, 108, 276, 42)
    c.fill_poly_vgrad(l_arm, (72, 154, 164), teal_deep)
    c.fill_soft_ellipse(432, 520, 40, 28, (116, 192, 198), 0.58, layers=7)
    c.stroke_polyline(l_arm, 2.8, 2.8, piping, 0.42, closed=True)
    c.fill_rect(486, 518, 10, 224, (6, 24, 30), 0.56)

    # Bold organic curved claw swipe tears across rolled arm!
    for p0, p1, p2, p3 in [
        ((398, 516), (416, 548), (440, 586), (464, 622)),
        ((418, 510), (438, 542), (460, 580), (482, 616)),
        ((438, 512), (456, 542), (474, 574), (492, 606)),
        ((396, 594), (416, 626), (438, 662), (458, 694)),
        ((414, 614), (434, 646), (454, 678), (472, 708)),
    ]:
        draw_curved_claw_tear(c, p0, p1, p2, p3, 5.2, (168, 218, 218), (8, 30, 36))

    # Jagged dark rip gashes showing dark inner upholstery + warm foam core.
    gash1 = [
        (404, 542), (424, 532), (446, 548), (472, 576),
        (484, 614), (468, 628), (446, 606), (422, 576), (402, 558),
    ]
    c.fill_poly(gash1, (8, 26, 32), 1.0)
    c.fill_poly([(414, 548), (436, 546), (462, 578), (470, 606), (450, 598), (424, 566)], (232, 212, 168), 0.78)

    gash2 = [
        (410, 640), (432, 636), (456, 664), (466, 696),
        (444, 694), (422, 666),
    ]
    c.fill_poly(gash2, (8, 28, 34), 0.98)

    # **BURSTING WHITE COTTON STUFFING PUFFS** pouring lushly from the ripped arm!
    draw_stuffing_puff(c, 452, 564, 36, rng)
    draw_stuffing_puff(c, 422, 586, 28, rng)
    draw_stuffing_puff(c, 476, 600, 30, rng)
    draw_stuffing_puff(c, 442, 616, 24, rng)
    draw_stuffing_puff(c, 438, 664, 22, rng)
    draw_stuffing_puff(c, 464, 682, 16, rng)

    # Hanging frayed teal fabric shreds drooping naturally with gravity!
    for rib_pts in [
        [(412, 574), (400, 614), (408, 636), (418, 610), (426, 580)],
        [(446, 608), (442, 650), (452, 668), (460, 642), (458, 606)],
        [(470, 614), (484, 652), (496, 662), (486, 632), (480, 612)],
    ]:
        c.fill_poly(rib_pts, (42, 118, 128), 1.0)
        c.stroke_polyline(rib_pts[:3], 2.2, 0.8, (148, 206, 208), 0.68)


def draw_toppled_cushion(c: Canvas, rng: random.Random) -> None:
    """Plump 3D rounded upholstered sofa cushion slumped askew on the floor."""
    cx, cy = 758.0, 818.0
    ang = 20.0
    w, h = 216.0, 146.0
    r = 28.0

    # Grounded warm floor contact shadow.
    c.fill_soft_ellipse(cx + 8, cy + 78, 152, 40, (48, 26, 14), 0.56, layers=10, power=1.5)

    # Top rounded face polygon.
    top_pts = rotate_pts(round_poly_pts(cx - w * 0.5, cy - h * 0.5, w, h, r, segs=12), cx, cy, ang)
    # Bottom/side thickness extrusion directly downwards for real 3D plush cushion volume.
    depth = 26.0
    bot_pts = [(px, py + depth) for px, py in top_pts]
    # Build side wall silhouette connecting lower edges cleanly (convex wrap via polygon fill).
    c.fill_poly(bot_pts, (12, 42, 50), 1.0)
    # Connect left and right outer vertical corners smoothly with intermediate slices.
    for s_i in range(1, 5):
        dy = depth * (s_i / 5.0)
        col = lerp_rgb((28, 86, 94), (12, 42, 50), s_i / 5.0)
        c.fill_poly([(px, py + dy) for px, py in top_pts], col, 1.0)

    # Main plush top cushion face with gradient and piping seam!
    c.fill_poly_vgrad(top_pts, (68, 152, 160), (24, 78, 88))
    c.stroke_polyline(top_pts, 3.0, 3.0, (108, 184, 190), 0.56, closed=True)
    c.fill_soft_ellipse(cx - 26, cy - 26, 78, 36, (108, 188, 194), 0.44, layers=7, angle_deg=ang)

    # Button tuft dimple + creases.
    bx, by = rotate_pts([(cx, cy)], cx, cy, ang)[0]
    c.fill_circle(bx, by, 10, (10, 38, 44), 0.78)
    c.fill_circle(bx - 2, by - 2, 5.5, (30, 90, 98), 0.88)
    for ang_d in (-25, 45, 135, -135):
        rad = math.radians(ang_d + ang)
        c.stroke_polyline([(bx + math.cos(rad) * 10, by + math.sin(rad) * 10), (bx + math.cos(rad) * 32, by + math.sin(rad) * 24)], 3.0, 0.8, (10, 38, 44), 0.36)

    # Claw rip + cotton stuffing puff bursting from upper-right corner!
    tx, ty = rotate_pts([(cx + 62, cy - 36)], cx, cy, ang)[0]
    c.fill_ellipse(tx, ty, 24, 11, (8, 28, 34), 0.96, angle_deg=ang - 12)
    draw_stuffing_puff(c, tx + 6, ty - 4, 21, rng)

    # Organic curved claw swipe marks across toppled cushion.
    for dy in (-14, 0, 14):
        s_pt, m_pt, e_pt = rotate_pts(
            [(cx - 72, cy + dy), (cx - 40, cy + dy + 8), (cx - 8, cy + dy + 22)],
            cx, cy, ang
        )
        draw_curved_claw_tear(c, s_pt, m_pt, m_pt, e_pt, 4.0, (158, 212, 214), (10, 36, 42))

    # Clinging wispy ginger fur tufts.
    draw_fur_tuft(c, cx - 32, cy + 30, 1.15, -22, rng)
    draw_fur_tuft(c, cx + 32, cy + 34, 0.9, 32, rng)


def draw_scattered_evidence(c: Canvas, rng: random.Random) -> None:
    # Mid-air drifting cotton fluff wisps near the torn arm.
    draw_stuffing_puff(c, 526, 514, 17, rng)
    draw_stuffing_puff(c, 574, 548, 12, rng)
    draw_stuffing_puff(c, 502, 650, 15, rng)

    # Floor trail of stuffing & wispy ginger fur tufts stopping innocently right by the cat!
    draw_stuffing_puff(c, 536, 796, 17, rng)
    draw_stuffing_puff(c, 470, 838, 14, rng)
    draw_stuffing_puff(c, 608, 868, 16, rng)
    draw_stuffing_puff(c, 412, 892, 12, rng)
    draw_fur_tuft(c, 496, 804, 1.05, 24, rng)
    draw_fur_tuft(c, 562, 836, 1.1, -30, rng)
    draw_fur_tuft(c, 444, 868, 0.95, 48, rng)
    draw_fur_tuft(c, 636, 898, 1.1, -12, rng)
    draw_fur_tuft(c, 378, 918, 0.88, 16, rng)


def draw_innocent_cat(c: Canvas) -> None:
    """Cohesive, plump, spotless, utterly angelic ginger-and-cream tabby."""
    fur_rim = (255, 224, 162)
    fur_hi = (250, 186, 108)
    fur_mid = (228, 130, 54)
    fur_dk = (178, 84, 30)
    fur_stripe = (148, 62, 18)
    cream_hi = (255, 249, 238)
    cream_mid = (242, 224, 196)
    cream_sh = (210, 180, 148)
    pink_ear = (238, 160, 152)
    pink_nose = (218, 112, 120)

    cx = 258.0
    # Warm grounded floor contact shadow.
    c.fill_soft_ellipse(cx + 14, 846, 156, 44, (60, 32, 16), 0.5, layers=10, power=1.5)

    # Curled fluffy tabby tail wrapped neatly around right side onto the braided rug.
    tail_pts = bezier_cubic((cx + 76, 784), (cx + 186, 814), (cx + 174, 890), (cx + 58, 874), steps=30)
    c.stroke_polyline(tail_pts, 46, 36, fur_mid, 1.0)
    for idx in (5, 10, 15, 20, 24):
        tx, ty = tail_pts[idx]
        c.fill_circle(tx, ty, 13.5, fur_stripe, 0.62)
    c.stroke_polyline(tail_pts[:18], 13, 9, fur_hi, 0.52)
    c.fill_circle(tail_pts[-1][0], tail_pts[-1][1], 17, cream_hi, 0.96)

    # Cohesive plump sitting pear-shaped torso (smoothly bridges neck -> haunches!).
    body_poly = closed_bezier_poly([
        ((cx - 88, 566), (cx - 122, 648), (cx - 134, 756), (cx - 98, 826)),
        ((cx - 98, 826), (cx - 64, 862), (cx + 68, 862), (cx + 104, 824)),
        ((cx + 104, 824), (cx + 136, 752), (cx + 122, 644), (cx + 88, 566)),
        ((cx + 88, 566), (cx + 52, 540), (cx - 52, 540), (cx - 88, 566)),
    ], steps_per_seg=18)
    c.fill_poly(body_poly, fur_mid, 1.0)
    # Soft directional warm-left highlight and cool-right core shadow on torso.
    c.fill_soft_ellipse(cx - 46, 696, 82, 128, fur_hi, 0.44, layers=7)
    c.fill_soft_ellipse(cx + 64, 728, 72, 122, fur_dk, 0.36, layers=7)

    # Tabby flank stripes hugging plump curved sides.
    for sy_off, rx_off, ang in [
        (-54, -74, -22), (-18, -88, -14), (18, -92, -4), (52, -84, 8),
        (-46, 76, 22), (-10, 90, 14), (26, 92, 4), (58, 84, -8),
    ]:
        c.fill_ellipse(cx + rx_off, 726 + sy_off, 28, 9.5, fur_stripe, 0.56, angle_deg=ang)

    # Cozy golden rim light hugging the true left torso curve (subtle & painterly).
    c.stroke_bezier(
        (cx - 86, 594), (cx - 115, 668), (cx - 121, 744), (cx - 94, 808),
        5.5, 2.0, fur_rim, 0.36, steps=20
    )

    # Soft immaculate cream-white chest bib rising seamlessly to the chin!
    c.fill_ellipse(cx, 696, 76, 134, cream_mid, 1.0)
    c.fill_ellipse(cx - 8, 684, 62, 114, cream_hi, 0.9)
    # Subtle soft chin shadow cast downward onto fluffy chest ruff.
    c.fill_soft_ellipse(cx + 2, 588, 74, 28, cream_sh, 0.62, layers=7)

    # Front legs & neatly tucked spotless cream paws (claws 100% hidden!).
    for side in (-1, 1):
        lx = cx + side * 38
        c.fill_ellipse(lx + side * 4, 762, 31, 78, cream_sh, 0.54)
        c.fill_ellipse(lx, 758, 28, 76, cream_hi, 1.0)
        px, py = cx + side * 36, 832
        c.fill_ellipse(px, py + 4, 31, 20, cream_sh, 0.66)
        c.fill_ellipse(px, py, 30, 19, cream_hi, 1.0)
        for tx_off in (-10, 0, 10):
            c.stroke_polyline([(px + tx_off, py - 2), (px + tx_off, py + 13)], 2.3, 1.3, (172, 138, 112), 0.72)

    # --- BIGGER, CLOSER HEAD (slight innocent tilt, zero gap into neck!) ---
    hx, hy = cx - 2.0, 492.0
    tilt = -4.2

    def hpt(x: float, y: float) -> Pt:
        return rotate_pts([(hx + x, hy + y)], hx, hy, tilt)[0]

    def hpoly(pts: list[Pt]) -> list[Pt]:
        return rotate_pts([(hx + x, hy + y) for x, y in pts], hx, hy, tilt)

    # Pointed rounded ears with warm pink inner shell & fluffy tufts.
    for side in (-1, 1):
        outer = hpoly([(side * 24, -68), (side * 88, -146), (side * 104, -26)])
        c.fill_poly(outer, fur_mid if side == 1 else fur_hi, 1.0)
        c.fill_poly(
            hpoly([(side * 24, -68), (side * 88, -146), (side * 68, -68)]),
            fur_dk,
            0.34 if side == 1 else 0.14,
        )
        inner = hpoly([(side * 44, -58), (side * 81, -116), (side * 86, -38)])
        c.fill_poly(inner, pink_ear, 0.94)
        c.fill_poly(hpoly([(side * 50, -58), (side * 74, -92), (side * 76, -44)]), (252, 200, 190), 0.56)
        c.stroke_polyline(hpoly([(side * 40, -46), (side * 60, -64)]), 6.0, 1.4, cream_hi, 0.92)

    # Plump fluffy round head + cheek puffs.
    c.fill_ellipse(hx, hy, 120, 102, fur_mid, 1.0, angle_deg=tilt)
    c.fill_ellipse(*hpt(-72, 28), 58, 44, fur_hi, 0.58, angle_deg=tilt - 14)
    c.fill_ellipse(*hpt(72, 28), 58, 44, fur_mid, 0.88, angle_deg=tilt + 14)
    c.fill_soft_ellipse(*hpt(-40, -36), 74, 52, (255, 208, 136), 0.5, layers=7, angle_deg=tilt)
    c.fill_soft_ellipse(*hpt(58, 18), 56, 58, fur_dk, 0.28, layers=6, angle_deg=tilt)
    # Soft sunlit rim hugging left ear & cheek.
    c.stroke_bezier(*hpoly([(-96, -24), (-118, 12), (-114, 54), (-78, 82)]), 7.0, 2.2, fur_rim, 0.58, steps=16)

    # Classic soft tabby "M" forehead markings & side cheek swirls.
    for stripe in [
        [(-26, -78), (-16, -48)],
        [(0, -82), (0, -46)],
        [(26, -78), (16, -48)],
        [(-108, 0), (-76, 4)],
        [(-112, 20), (-80, 20)],
        [(108, 0), (76, 4)],
        [(112, 20), (80, 20)],
    ]:
        c.stroke_polyline(hpoly(stripe), 11.0, 3.8, fur_stripe, 0.62)

    # Immaculate plump cream muzzle & chin pads (zero fluff, zero smirk!).
    c.fill_ellipse(*hpt(0, 42), 58, 42, cream_mid, 0.96, angle_deg=tilt)
    c.fill_ellipse(*hpt(-19, 34), 30, 24, cream_hi, 0.96, angle_deg=tilt)
    c.fill_ellipse(*hpt(19, 34), 30, 24, cream_hi, 0.96, angle_deg=tilt)
    c.fill_ellipse(*hpt(0, 56), 28, 19, cream_hi, 0.9, angle_deg=tilt)

    # **EXTRA-LARGE GLOSSY EMERALD-GREEN INNOCENT EYES** — instant #1 focal point!
    for side in (-1, 1):
        ex, ey = hpt(side * 46, -4)
        c.fill_ellipse(ex, ey - 2, 32, 34, (48, 24, 14), 0.8, angle_deg=tilt)
        c.fill_ellipse(ex, ey, 29, 31, (253, 249, 238), 0.98, angle_deg=tilt)
        c.fill_ellipse(ex, ey, 26.5, 28.5, (48, 146, 84), 1.0, angle_deg=tilt)
        c.fill_ellipse(ex, ey + 6, 22, 19, (128, 204, 90), 0.82, angle_deg=tilt)
        c.fill_ellipse(ex, ey - 9, 22, 14, (22, 80, 48), 0.72, angle_deg=tilt)
        c.fill_ellipse(ex, ey - 1, 15.5, 20, (12, 16, 18), 1.0, angle_deg=tilt)
        # Crisp glossy twin catchlights (window reflection + sparkle!).
        c.fill_ellipse(ex - 8, ey - 11, 8.2, 9.2, (255, 255, 255), 0.98, angle_deg=-18)
        c.fill_circle(ex + 6.5, ey + 9, 4.0, (255, 255, 248), 0.94)
        lash = hpoly([(side * 46 - 29, -13), (side * 46 - 9, -32), (side * 46 + 11, -32), (side * 46 + 29, -13)])
        c.stroke_polyline(lash, 5.6, 3.2, (34, 16, 10), 0.94)

    # Sweet tiny dusty-pink heart nose.
    c.fill_poly(hpoly([(-13, 20), (13, 20), (0, 34)]), pink_nose, 1.0)
    c.fill_ellipse(*hpt(-3, 22), 5.2, 2.6, (255, 222, 222), 0.88, angle_deg=tilt)

    # Pure angel closed `w` smile (spotless mouth & chin!).
    c.stroke_polyline(hpoly([(0, 33), (0, 43)]), 3.0, 2.6, (88, 42, 32), 0.96)
    c.stroke_bezier(*hpoly([(0, 43), (-9, 55), (-22, 52), (-28, 42)]), 3.0, 1.6, (88, 42, 32), 0.94, steps=12)
    c.stroke_bezier(*hpoly([(0, 43), (9, 55), (22, 52), (28, 42)]), 3.0, 1.6, (88, 42, 32), 0.94, steps=12)

    # Tiny delicate whisker pad dots.
    for side in (-1, 1):
        for dx, dy in [(28, 30), (36, 34), (30, 40)]:
            c.fill_circle(*hpt(side * dx, dy), 2.0, (176, 134, 104), 0.55)

    # Crisp curved cream-white whiskers.
    for side in (-1, 1):
        for wy, droop in [(28, -11), (36, 4), (44, 19)]:
            p0, p1, p2, p3 = hpoly([
                (side * 36, wy),
                (side * 80, wy + droop * 0.2),
                (side * 124, wy + droop * 0.65),
                (side * 154, wy + droop),
            ])
            c.stroke_bezier(p0, p1, p2, p3, 2.6, 0.7, (255, 250, 238), 0.94, steps=14)


def draw_atmosphere_and_vignette(c: Canvas, rng: random.Random) -> None:
    # Subtle golden sunlit dust motes floating in the open sunbeam (avoiding shadow core).
    for _ in range(24):
        mx = rng.uniform(25, 580)
        my = rng.uniform(40, 480)
        if 150 < mx < 460 and 140 < my < 420:
            continue
        mr = rng.uniform(1.4, 3.0)
        c.fill_circle(mx, my, mr, (255, 249, 226), rng.uniform(0.18, 0.42))

    # Gentle warm corner vignette pulling focus dead onto eyes -> shadow -> wreckage.
    vig_col = (48, 26, 18)
    for i in range(14):
        t = (i + 1) / 14.0
        thick = 16 + i * 7
        a = 0.022 * t * t
        c.fill_rect(0, 0, 1024, thick, vig_col, a)
        c.fill_rect(0, 1024 - thick, 1024, thick, vig_col, a)
        c.fill_rect(0, 0, thick, 1024, vig_col, a)
        c.fill_rect(1024 - thick, 0, thick, 1024, vig_col, a)


# ---------------------------------------------------------------------------
# Downsampling & Pure-Python Adaptive PNG Encoder (zlib + struct)
# ---------------------------------------------------------------------------

def downsample_2x_to_rgb_rows(c: Canvas) -> list[bytes]:
    ow = c.w // 2
    oh = c.h // 2
    sw = c.w
    r, g, b = c.r, c.g, c.b
    rows: list[bytes] = []
    for y in range(oh):
        r0 = (y * 2) * sw
        r1 = r0 + sw
        out = bytearray(ow * 3)
        oi = 0
        rr0, rr1 = r[r0 : r0 + sw], r[r1 : r1 + sw]
        gg0, gg1 = g[r0 : r0 + sw], g[r1 : r1 + sw]
        bb0, bb1 = b[r0 : r0 + sw], b[r1 : r1 + sw]
        for x in range(ow):
            k = x * 2
            k1 = k + 1
            out[oi] = (rr0[k] + rr0[k1] + rr1[k] + rr1[k1] + 2) >> 2
            out[oi + 1] = (gg0[k] + gg0[k1] + gg1[k] + gg1[k1] + 2) >> 2
            out[oi + 2] = (bb0[k] + bb0[k1] + bb1[k] + bb1[k1] + 2) >> 2
            oi += 3
        rows.append(bytes(out))
    return rows


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _score_filter(buf: bytearray) -> int:
    return sum(v if v < 128 else 256 - v for v in buf)


def encode_png(rows: list[bytes], width: int, height: int) -> bytes:
    bpp = 3
    row_len = width * bpp
    raw = bytearray()
    prev = bytes(row_len)
    cand_sub = bytearray(row_len)
    cand_up = bytearray(row_len)
    cand_avg = bytearray(row_len)
    cand_paeth = bytearray(row_len)

    for row in rows:
        best_type = 0
        best_data: bytes | bytearray = row
        best_score = sum(v if v < 128 else 256 - v for v in row)

        for i in range(row_len):
            a = row[i - bpp] if i >= bpp else 0
            cand_sub[i] = (row[i] - a) & 0xFF
        sc = _score_filter(cand_sub)
        if sc < best_score:
            best_score, best_type, best_data = sc, 1, bytes(cand_sub)

        for i in range(row_len):
            cand_up[i] = (row[i] - prev[i]) & 0xFF
        sc = _score_filter(cand_up)
        if sc < best_score:
            best_score, best_type, best_data = sc, 2, bytes(cand_up)

        for i in range(row_len):
            a = row[i - bpp] if i >= bpp else 0
            cand_avg[i] = (row[i] - ((a + prev[i]) >> 1)) & 0xFF
        sc = _score_filter(cand_avg)
        if sc < best_score:
            best_score, best_type, best_data = sc, 3, bytes(cand_avg)

        for i in range(row_len):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            cc = prev[i - bpp] if i >= bpp else 0
            cand_paeth[i] = (row[i] - _paeth(a, b, cc)) & 0xFF
        sc = _score_filter(cand_paeth)
        if sc < best_score:
            best_score, best_type, best_data = sc, 4, bytes(cand_paeth)

        raw.append(best_type)
        raw.extend(best_data)
        prev = row

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def render_image() -> bytes:
    rng = random.Random(20261227)
    canvas = Canvas(W, H, SCALE)
    draw_room_background(canvas, rng)
    draw_wall_art(canvas)
    draw_sunbeam(canvas)
    draw_potted_plant(canvas)
    draw_guilty_cat_shadow(canvas)
    draw_rug(canvas)
    draw_sofa(canvas, rng)
    draw_toppled_cushion(canvas, rng)
    draw_scattered_evidence(canvas, rng)
    draw_innocent_cat(canvas)
    draw_atmosphere_and_vignette(canvas, rng)
    rows = downsample_2x_to_rgb_rows(canvas)
    return encode_png(rows, OUT_W, OUT_H)


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/output/entry.png"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    png_bytes = render_image()
    with open(out_path, "wb") as f:
        f.write(png_bytes)


if __name__ == "__main__":
    main()
