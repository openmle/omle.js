// Special functions shared by the operators and the expression functions:
// the error function, the inverse standard normal CDF, numpy's interp.
// The inverse CDF is omle-runtime's, constant for constant.

/* eslint-disable no-loss-of-precision -- constants written as published */

// erf and erfc by W. J. Cody's rational Chebyshev approximations (CALERF,
// Netlib SPECFUN), accurate to about 1e-16.
const ERF_A = [3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
  3.20937758913846947e03, 1.85777706184603153e-1];
const ERF_B = [2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
  2.84423683343917062e03];
const ERF_C = [5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
  2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
  2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8];
const ERF_D = [1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
  1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
  3.43936767414372164e03, 1.23033935480374942e03];
const ERF_P = [3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
  1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2];
const ERF_Q = [2.56852019228982242e00, 1.87295284992346725e00, 5.27905102951428412e-1,
  6.05183413124413191e-2, 2.33520497626869185e-3];
const SQRPI = 5.6418958354775628695e-1;  // 1 / sqrt(pi)

/** erfc(|x|) for |x| > 0.46875. */
function erfcTail(y: number): number {
  let r: number;
  if (y <= 4) {
    let num = ERF_C[8]! * y, den = y;
    for (let i = 0; i < 7; i++) { num = (num + ERF_C[i]!) * y; den = (den + ERF_D[i]!) * y; }
    r = (num + ERF_C[7]!) / (den + ERF_D[7]!);
  } else {
    if (y >= 26.6) return 0;
    const z = 1 / (y * y);
    let num = ERF_P[5]! * z, den = z;
    for (let i = 0; i < 4; i++) { num = (num + ERF_P[i]!) * z; den = (den + ERF_Q[i]!) * z; }
    r = z * (num + ERF_P[4]!) / (den + ERF_Q[4]!);
    r = (SQRPI - r) / y;
  }
  const ysq = Math.trunc(y * 16) / 16, del = (y - ysq) * (y + ysq);
  return Math.exp(-ysq * ysq) * Math.exp(-del) * r;
}

export function erf(x: number): number {
  if (Number.isNaN(x)) return x;
  const y = Math.abs(x);
  if (y <= 0.46875) {
    const z = y > 1.11e-16 ? y * y : 0;
    let num = ERF_A[4]! * z, den = z;
    for (let i = 0; i < 3; i++) { num = (num + ERF_A[i]!) * z; den = (den + ERF_B[i]!) * z; }
    return x * (num + ERF_A[3]!) / (den + ERF_B[3]!);
  }
  const r = (0.5 - erfcTail(y)) + 0.5;
  return x < 0 ? -r : r;
}

export function erfc(x: number): number {
  if (Number.isNaN(x)) return x;
  const y = Math.abs(x);
  if (y <= 0.46875) return 1 - erf(x);
  const r = erfcTail(y);
  return x < 0 ? 2 - r : r;
}

// The inverse of the standard normal CDF, by Wichura's algorithm AS 241
// (PPND16), accurate to about 1e-16. 0 and 1 give -inf and +inf.
export function ppnd16(p: number): number {
  if (Number.isNaN(p)) return p;
  if (p <= 0.0) return -Infinity;
  if (p >= 1.0) return Infinity;
  const q = p - 0.5;
  if (Math.abs(q) <= 0.425) {
    const r = 0.180625 - q * q;
    return q *
           (((((((2509.0809287301226727 * r + 33430.575583588128105) * r +
                 67265.770927008700853) *
                    r +
                45921.953931549871457) *
                   r +
               13731.693765509461125) *
                  r +
              1971.5909503065514427) *
                 r +
             133.14166789178437745) *
                r +
            3.387132872796366608) /
           (((((((5226.495278852545925 * r + 28729.085735721942674) * r +
                 39307.89580009271061) *
                    r +
                21213.794301586595867) *
                   r +
               5394.1960214247511077) *
                  r +
              687.1870074920579083) *
                 r +
             42.313330701600911252) *
                r +
            1.0);
  }
  let r = q < 0.0 ? p : 1.0 - p;
  r = Math.sqrt(-Math.log(r));
  let val;
  if (r <= 5.0) {
    r -= 1.6;
    val = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r +
                0.24178072517745061177) *
                   r +
               1.27045825245236838258) *
                  r +
              3.64784832476320460504) *
                 r +
             5.7694972214606914055) *
                r +
            4.6303378461565452959) *
               r +
           1.42343711074968357734) /
          (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r +
                0.0151986665636164571966) *
                   r +
               0.14810397642748007459) *
                  r +
              0.68976733498510000455) *
                 r +
             1.6763848301838038494) *
                r +
            2.05319162663775882187) *
               r +
           1.0);
  } else {
    r -= 5.0;
    val =
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r +
              0.0012426609473880784386) *
                 r +
             0.026532189526576123093) *
                r +
            0.29656057182850489123) *
               r +
           1.7848265399172913358) *
              r +
          5.4637849111641143699) *
             r +
         6.6579046435011037772) /
        (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r +
              1.8463183175100546818e-5) *
                 r +
             7.868691311456132591e-4) *
                r +
            0.0148753612908506148525) *
               r +
           0.13692988092273580531) *
              r +
          0.59983220655588793769) *
             r +
         1.0);
  }
  return q < 0.0 ? -val : val;
}

// numpy.interp(x, xp, fp) for one x: the end values outside [xp[0], xp[n-1]];
// otherwise j, the last index with xp[j] <= x, and the line through j, j + 1.
export function npInterp(x: number, xp: ArrayLike<number>, fp: ArrayLike<number>, n: number): number {
  if (x > xp[n - 1]!) return fp[n - 1]!;
  if (x < xp[0]!) return fp[0]!;
  let lo = 0, hi = n;  // upper_bound
  while (lo < hi) { const m = (lo + hi) >> 1; if (xp[m]! <= x) lo = m + 1; else hi = m; }
  const j = lo - 1;
  if (j >= n - 1) return fp[n - 1]!;
  if (xp[j] === x) return fp[j]!;
  const slope = (fp[j + 1]! - fp[j]!) / (xp[j + 1]! - xp[j]!);
  let y = slope * (x - xp[j]!) + fp[j]!;
  if (Number.isNaN(y)) {
    y = slope * (x - xp[j + 1]!) + fp[j + 1]!;
    if (Number.isNaN(y) && fp[j] === fp[j + 1]) y = fp[j]!;
  }
  return y;
}
