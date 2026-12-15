"""Pure-HTTPS Cloud-Optimized GeoTIFF (COG) window reader using requests + certifi
+ tifffile, avoiding Windows GDAL/Schannel certificate-chain issues while keeping
full TLS certificate verification and minimal HTTP byte-range reads.
"""
from __future__ import annotations

import io
import math
import time
from typing import Optional

from affine import Affine
import numpy as np
from pyproj import CRS, Transformer
from rasterio.warp import Resampling, reproject
import requests
import tifffile


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests (strict TLS via requests)."""

    def __init__(self, url: str, session: Optional[requests.Session] = None, cache_block: int = 131072):
        self.url = url
        self.session = session or requests.Session()
        self.cache_block = cache_block
        self._buf_start = -1
        self._buf = b""
        self.pos = 0
        self.bytes_read = 0
        self.requests_made = 0

        for attempt in range(4):
            try:
                r = self.session.head(url, allow_redirects=True, timeout=30)
                r.raise_for_status()
                self.size = int(r.headers["Content-Length"])
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        for attempt in range(5):
            try:
                r = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end_inclusive}"},
                    timeout=60,
                )
                r.raise_for_status()
                data = r.content
                self.bytes_read += len(data)
                self.requests_made += 1
                return data
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size or n == 0:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)

        # Serve from small read-ahead buffer if fully covered (great for TIFF IFD/tag parsing)
        if self._buf_start >= 0 and self.pos >= self._buf_start and end <= self._buf_start + len(self._buf):
            off = self.pos - self._buf_start
            out = self._buf[off: off + (end - self.pos)]
            self.pos = end
            return out

        fetch_end = min(self.size, max(end, self.pos + self.cache_block))
        data = self._fetch_range(self.pos, fetch_end - 1)
        self._buf_start = self.pos
        self._buf = data
        out = data[: end - self.pos]
        self.pos += len(out)
        return out


def _extract_geotiff_crs_and_transform(page: tifffile.TiffPage, base_page: Optional[tifffile.TiffPage] = None) -> tuple[CRS, Affine]:
    """Parse CRS and Affine transform from GeoTIFF tags."""
    ref = base_page or page
    tags = ref.tags

    # Transform
    if "ModelPixelScaleTag" in tags and "ModelTiepointTag" in tags:
        sx, sy, _ = tags["ModelPixelScaleTag"].value
        tp = tags["ModelTiepointTag"].value
        i, j, _, x, y, _ = tp[:6]
        x0 = x - i * sx
        y0 = y + j * sy
        if base_page is not None and page is not base_page:
            sx = sx * (base_page.shape[1] / page.shape[1])
            sy = sy * (base_page.shape[0] / page.shape[0])
        transform = Affine(sx, 0.0, x0, 0.0, -sy, y0)
    elif "ModelTransformationTag" in tags:
        m = tags["ModelTransformationTag"].value
        transform = Affine(m[0], m[1], m[3], m[4], m[5], m[7])
    else:
        raise ValueError("GeoTIFF missing ModelPixelScaleTag/ModelTiepointTag")

    # CRS from GeoKeyDirectoryTag
    crs = None
    if "GeoKeyDirectoryTag" in tags:
        gk = tags["GeoKeyDirectoryTag"].value
        n_keys = gk[3]
        keys = {}
        for k in range(n_keys):
            key_id, tiff_tag_loc, count, val_off = gk[4 + 4 * k: 8 + 4 * k]
            if tiff_tag_loc == 0:
                keys[key_id] = val_off
        epsg = keys.get(3072) or keys.get(2048)
        if epsg and epsg != 32767:
            crs = CRS.from_epsg(int(epsg))
    if crs is None and "GeoAsciiParamsTag" in tags:
        ascii_val = str(tags["GeoAsciiParamsTag"].value)
        if "Canada Atlas Lambert" in ascii_val:
            crs = CRS.from_epsg(3979)
    if crs is None:
        raise ValueError("Could not parse CRS from GeoTIFF tags; pass src_crs_override")
    return crs, transform


def read_cog_window_to_grid(
    url: str,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    dst_crs: str | CRS,
    resampling: Resampling = Resampling.bilinear,
    src_crs_override: Optional[str | CRS] = None,
    src_nodata: Optional[float] = None,
    dst_nodata: float = np.nan,
    dst_dtype=np.float32,
    overview_level: int = 0,
    session: Optional[requests.Session] = None,
) -> tuple[Optional[np.ndarray], bool]:
    """Read ONLY the COG tiles intersecting the destination grid and reproject
    directly onto (dst_shape, dst_transform, dst_crs).

    Returns (array, has_overlap).
    """
    fh = HTTPRangeFile(url, session=session)
    with tifffile.TiffFile(fh) as tif:
        base_page = tif.pages[0]
        if overview_level > 0 and overview_level < len(tif.pages):
            page = tif.pages[overview_level]
        elif overview_level > 0 and base_page.subifds:
            idx = min(overview_level - 1, len(base_page.subifds) - 1)
            page = base_page.subifds[idx]
        else:
            page = base_page

        src_crs, src_transform = _extract_geotiff_crs_and_transform(page, base_page)
        if src_crs_override is not None:
            src_crs = CRS.from_user_input(src_crs_override)

        dst_h, dst_w = dst_shape
        # Sample 16 perimeter points of destination grid to compute tight source bbox
        xs_d = np.linspace(0, dst_w, 5)
        ys_d = np.linspace(0, dst_h, 5)
        gx, gy = np.meshgrid(xs_d, ys_d)
        dst_x = dst_transform.c + gx.ravel() * dst_transform.a
        dst_y = dst_transform.f + gy.ravel() * dst_transform.e

        transformer = Transformer.from_crs(dst_crs, src_crs, always_xy=True)
        sx, sy = transformer.transform(dst_x, dst_y)
        inv = ~src_transform
        scols, srows = inv * (sx, sy)

        pad = 4
        r0 = max(0, int(math.floor(np.min(srows))) - pad)
        r1 = min(page.shape[0], int(math.ceil(np.max(srows))) + pad)
        c0 = max(0, int(math.floor(np.min(scols))) - pad)
        c1 = min(page.shape[1], int(math.ceil(np.max(scols))) + pad)
        if r1 <= r0 or c1 <= c0:
            return None, False

        if not page.is_tiled:
            full = page.asarray()
            win_arr = full[r0:r1, c0:c1]
        else:
            th, tw = page.tilelength, page.tilewidth
            tiles_across = math.ceil(page.shape[1] / tw)
            tr0, tr1 = r0 // th, (r1 - 1) // th
            tc0, tc1 = c0 // tw, (c1 - 1) // tw

            win_h = (tr1 - tr0 + 1) * th
            win_w = (tc1 - tc0 + 1) * tw
            buf = np.zeros((win_h, win_w), dtype=page.dtype)

            offsets = page.dataoffsets
            counts = page.databytecounts

            # Gather needed tiles and coalesce contiguous HTTP byte ranges for speed
            needed = []
            for tr in range(tr0, tr1 + 1):
                for tc in range(tc0, tc1 + 1):
                    tidx = tr * tiles_across + tc
                    off = int(offsets[tidx])
                    cnt = int(counts[tidx])
                    if cnt > 0:
                        needed.append((off, cnt, tidx, tr - tr0, tc - tc0))
            needed.sort(key=lambda x: x[0])

            # Coalesce tiles within 64KB gaps (up to 4MB per HTTP GET)
            groups: list[list[tuple[int, int, int, int, int]]] = []
            for item in needed:
                if not groups:
                    groups.append([item])
                else:
                    g = groups[-1]
                    g_start = g[0][0]
                    prev_end = g[-1][0] + g[-1][1]
                    gap = item[0] - prev_end
                    new_span = (item[0] + item[1]) - g_start
                    if 0 <= gap <= 65536 and new_span <= 4 * 1024 * 1024:
                        g.append(item)
                    else:
                        groups.append([item])

            for g in groups:
                g_start = g[0][0]
                g_end = max(x[0] + x[1] for x in g)
                raw_block = fh._fetch_range(g_start, g_end - 1)
                for off, cnt, tidx, lr, lc in g:
                    tile_bytes = raw_block[off - g_start: off - g_start + cnt]
                    decoded, _, _ = page.decode(tile_bytes, tidx)
                    tile_2d = np.squeeze(decoded)
                    bh = min(th, tile_2d.shape[0])
                    bw = min(tw, tile_2d.shape[1])
                    buf[lr * th: lr * th + bh, lc * tw: lc * tw + bw] = tile_2d[:bh, :bw]

            # Slice exact requested window inside tile buffer
            sr0 = r0 - tr0 * th
            sc0 = c0 - tc0 * tw
            win_arr = buf[sr0: sr0 + (r1 - r0), sc0: sc0 + (c1 - c0)]

        win_transform = src_transform * Affine.translation(c0, r0)
        dst = np.full(dst_shape, dst_nodata, dtype=dst_dtype)
        reproject(
            source=win_arr,
            destination=dst,
            src_transform=win_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        return dst, True
