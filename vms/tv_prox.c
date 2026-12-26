#include <math.h>
/* Dual projected-gradient steps for the proximal operator of lam*TV with f >= 0.
   p and q are warm-started. n x n image, row index = axis 0. */
void prox(int n, double *v, double *p, double *q, double lam, int it, double *u) {
  double g = 1.0 / (8 * lam);
  for (int k = 0; k <= it; k++) {
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
      int a = i * n + j; double d;
      if (i == 0) d = p[a]; else if (i == n - 1) d = -p[a - n]; else d = p[a] - p[a - n];
      if (j == 0) d += q[a]; else if (j == n - 1) d += -q[a - 1]; else d += q[a] - q[a - 1];
      double w = v[a] + lam * d; u[a] = w > 0 ? w : 0;
    }
    if (k == it) break;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
      int a = i * n + j;
      double x = (i < n - 1 ? u[a + n] - u[a] : 0), y = (j < n - 1 ? u[a + 1] - u[a] : 0);
      double P = p[a] + x * g, Q = q[a] + y * g, m = sqrt(P * P + Q * Q);
      if (m < 1) m = 1;
      p[a] = P / m; q[a] = Q / m;
    }
  }
}
