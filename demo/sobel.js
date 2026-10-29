// Sobel algorithm, no timing. Used by the page and by the workers.
// Parallel version: row strips with one ghost row above and below, like the MPI version.

function getPixel(img, w, h, x, y) {
  if (x < 0) x = 0;
  if (x >= w) x = w - 1;
  if (y < 0) y = 0;
  if (y >= h) y = h - 1;
  return img[y * w + x];
}

function sobelPixel(img, w, h, x, y) {
  const Gx = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
  const Gy = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
  let gx = 0, gy = 0, k = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++, k++) {
      const p = getPixel(img, w, h, x + j - 1, y + i - 1);
      gx += Gx[k] * p;
      gy += Gy[k] * p;
    }
  }
  let g = Math.trunc(Math.sqrt(gx * gx + gy * gy));
  if (g > 255) g = 255;
  return g;
}

function sobelSequential(img, w, h) {
  const edge = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) edge[y * w + x] = sobelPixel(img, w, h, x, y);
  }
  return edge;
}

function buildLocal(gray, w, y0, rows, isFirst, isLast) {
  const local = new Uint8Array((rows + 2) * w);
  local.set(gray.subarray(y0 * w, (y0 + rows) * w), w);
  if (isFirst) local.set(local.subarray(w, w + w), 0);
  else local.set(gray.subarray((y0 - 1) * w, y0 * w), 0);
  const lastOwned = rows * w;
  if (isLast) local.set(local.subarray(lastOwned, lastOwned + w), lastOwned + w);
  else local.set(gray.subarray((y0 + rows) * w, (y0 + rows + 1) * w), lastOwned + w);
  return local;
}

function rowsOf(h, partCount, p) {
  return Math.floor(h / partCount) + (p < (h % partCount) ? 1 : 0);
}

function computeStrip(local, w, rows) {
  const height = rows + 2;
  const edge = new Uint8Array(rows * w);
  for (let y = 1; y <= rows; y++) {
    for (let x = 0; x < w; x++) edge[(y - 1) * w + x] = sobelPixel(local, w, height, x, y);
  }
  return edge;
}

function toGray(rgba, pixelCount) {
  const gray = new Uint8Array(pixelCount);
  for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
    gray[p] = (rgba[i] * 299 + rgba[i + 1] * 587 + rgba[i + 2] * 114) / 1000 | 0;
  }
  return gray;
}

self.Sobel = {
  sequential: sobelSequential,
  buildLocal: buildLocal,
  rowsOf: rowsOf,
  computeStrip: computeStrip,
  toGray: toGray
};
