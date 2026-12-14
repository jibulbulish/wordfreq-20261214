// SPDX-License-Identifier: MIT
// Top-10 word frequency, fastest Node.
// Short words (<=11 letters) are packed base-27 into an exact integer key
// (27^11 < 2^53) and counted in a custom open-addressing table over typed
// arrays: no string allocation per word, identity is the packed key itself.
// The packed key scaled by 27^(11-len) orders numerically exactly as the
// word orders lexicographically (zero padding = prefix-first), so tie
// breaks at extraction need no decoding. Long words go to a second table
// keyed by a sampled hash (first 11 letters, length, middle and last
// letters); every hash hit is verified by comparing the actual bytes with
// Buffer.compare, so hash-collision word pairs are counted separately.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const name = readdirSync(inDir).find((f) => f.endsWith('.in'));
const buf = readFileSync(inDir + '/' + name);
const n = buf.length;

const POW27 = [1, 27, 729, 19683, 531441, 14348907, 387420489, 10460353203,
  282429536481, 7625597484987, 205891132094649, 5559060566555523];

// --- short-word table ---
// Start smaller than the distinct-word worst case: zeroing typed arrays
// costs CPU on every run, prose-like tests hold far fewer distinct words
// than n/11, and the 70% grow path below covers distinct-heavy tests
// with one rehash.
let size = 8192;
while (size < n / 24 && size < 131072) size <<= 1;
let mask = size - 1;
let shift = 32 - Math.log2(size);
let growAt = (size * 0.7) | 0;
let keys = new Float64Array(size);
let cnts = new Int32Array(size);
let lens = new Int8Array(size);
let slots = new Int32Array(size);
let nslots = 0;

// --- long-word table (allocated lazily) ---
let lsize = 0, lmask = 0, lshift = 0, lgrowAt = 0, lnslots = 0;
let lstart, llen, lcnt, lhash, lslots;

let i = 0;
while (i < n) {
  while (buf[i] < 97) i++;            // skip whitespace (buf[n] is undefined)
  if (i >= n) break;
  const s = i;
  let len = 0, key = 0, c;
  while (len < 11 && (c = buf[i]) >= 97) { key = key * 27 + (c - 96); len++; i++; }
  if (c >= 97) {                       // 12th letter: long word
    while (buf[i] >= 97) { len++; i++; }
    if (!lsize) {
      lsize = 4096; lmask = lsize - 1; lshift = 20; lgrowAt = (lsize * 0.6) | 0;
      lstart = new Int32Array(lsize); llen = new Int32Array(lsize);
      lcnt = new Int32Array(lsize); lhash = new Int32Array(lsize);
      lslots = new Int32Array(lsize);
    }
    const e = s + len;
    const h = (key | 0) ^ (len << 16) ^ (buf[e - 1] << 8) ^ buf[s + (len >> 1)];
    let idx = Math.imul(h, 2654435761) >>> lshift;
    for (;;) {
      if (lcnt[idx] === 0) {
        lstart[idx] = s; llen[idx] = len; lcnt[idx] = 1; lhash[idx] = h;
        lslots[lnslots++] = idx;
        if (lnslots >= lgrowAt) {
          const oslots = lslots, ost = lstart, ol = llen, oc = lcnt, oh = lhash, on = lnslots;
          lsize *= 2; lmask = lsize - 1; lshift--; lgrowAt = (lsize * 0.6) | 0;
          lstart = new Int32Array(lsize); llen = new Int32Array(lsize);
          lcnt = new Int32Array(lsize); lhash = new Int32Array(lsize);
          lslots = new Int32Array(lsize); lnslots = 0;
          for (let q = 0; q < on; q++) {
            const oi = oslots[q];
            let j = Math.imul(oh[oi], 2654435761) >>> lshift;
            while (lcnt[j]) j = (j + 1) & lmask;
            lstart[j] = ost[oi]; llen[j] = ol[oi]; lcnt[j] = oc[oi];
            lhash[j] = oh[oi]; lslots[lnslots++] = j;
          }
        }
        break;
      }
      if (llen[idx] === len && lhash[idx] === h &&
          buf.compare(buf, lstart[idx], lstart[idx] + len, s, e) === 0) {
        lcnt[idx]++;
        break;
      }
      idx = (idx + 1) & lmask;
    }
  } else {
    let idx = Math.imul((key | 0) ^ ((key / 16777216) | 0), 2654435761) >>> shift;
    for (;;) {
      const k = keys[idx];
      if (k === key) { cnts[idx]++; break; }
      if (k === 0) {
        keys[idx] = key; cnts[idx] = 1; lens[idx] = len; slots[nslots++] = idx;
        if (nslots >= growAt) {
          const oslots = slots, okeys = keys, ocnts = cnts, olens = lens, on = nslots;
          size *= 2; mask = size - 1; shift--; growAt = (size * 0.7) | 0;
          keys = new Float64Array(size); cnts = new Int32Array(size);
          lens = new Int8Array(size); slots = new Int32Array(size); nslots = 0;
          for (let q = 0; q < on; q++) {
            const oi = oslots[q], kk = okeys[oi];
            let j = Math.imul((kk | 0) ^ ((kk / 16777216) | 0), 2654435761) >>> shift;
            while (keys[j] !== 0) j = (j + 1) & mask;
            keys[j] = kk; cnts[j] = ocnts[oi]; lens[j] = olens[oi];
            slots[nslots++] = j;
          }
        }
        break;
      }
      idx = (idx + 1) & mask;
    }
  }
}

// --- extract top 10: bk = lex-order key, bc = count, bw = word if long ---
const bk = new Float64Array(10), bc = new Int32Array(10), bw = new Array(10).fill(null);
let nb = 0;
function insert(lk, c, w) {
  let j = nb < 10 ? nb : 9;
  while (j > 0) {
    const pc = bc[j - 1];
    if (pc > c) break;
    if (pc === c) {
      const pk = bk[j - 1];
      if (pk < lk) break;
      if (pk === lk) {
        const pw = bw[j - 1];
        if (pw === null) break;                 // existing short = prefix, first
        if (w !== null && pw < w) break;        // existing long lex-first
      }
    }
    bk[j] = bk[j - 1]; bc[j] = bc[j - 1]; bw[j] = bw[j - 1]; j--;
  }
  bk[j] = lk; bc[j] = c; bw[j] = w;
  if (nb < 10) nb++;
}
for (let k = 0; k < nslots; k++) {
  const idx = slots[k], c = cnts[idx];
  if (nb === 10 && c < bc[9]) continue;
  const lk = keys[idx] * POW27[11 - lens[idx]];
  if (nb === 10 && c === bc[9] && (lk > bk[9] || (lk === bk[9] && bw[9] === null))) continue;
  insert(lk, c, null);
}
for (let k = 0; k < lnslots; k++) {
  const idx = lslots[k], c = lcnt[idx];
  if (nb === 10 && c < bc[9]) continue;
  const st = lstart[idx];
  let lk = 0;
  for (let p = 0; p < 11; p++) lk = lk * 27 + (buf[st + p] - 96);
  const w = buf.toString('latin1', st, st + llen[idx]);
  if (nb === 10 && c === bc[9] &&
      (lk > bk[9] || (lk === bk[9] && (bw[9] === null || bw[9] < w)))) continue;
  insert(lk, c, w);
}

let out = '';
for (let j = 0; j < nb; j++) {
  let w = bw[j];
  if (w === null) {
    const ch = [];
    let lk = bk[j];
    for (let p = 10; p >= 0; p--) {
      const d = Math.floor(lk / POW27[p]) % 27;
      if (d) ch.push(96 + d);
    }
    w = String.fromCharCode(...ch);
  }
  out += w + ' ' + bc[j] + '\n';
}
writeFileSync(outDir + '/' + name.slice(0, -3) + '.out', out);
