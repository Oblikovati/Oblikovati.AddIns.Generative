// SPDX-License-Identifier: Apache-2.0

/* Smooth extremes of the manufacturing filters (#15). The constants match
 * generative/mfg/softops.go. A term is (value, reference, total weight). */

const float SHARP = 20.0;
const float SHADOW_WIDTH = 1e-4;

float extremeSlope(vec3 term, float sharp, float x) {
    return exp(sharp * (x - term.y)) / term.z * (1.0 + sharp * (x - term.x));
}

/* smooth max(a, b), never less than a or b; dA receives the derivative with respect to a */
float softMax2(float a, float b, out float dA) {
    float d = a - b, root = sqrt(d * d + SHADOW_WIDTH * SHADOW_WIDTH);
    dA = 0.5 * (1.0 + d / root);
    return 0.5 * (a + b + root);
}

ivec3 coordOf(ivec3 dims, int i) { return ivec3(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y)); }

/* index of cell c, or -1 outside the lattice */
int cellOrAir(ivec3 dims, ivec3 c) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, dims))) return -1;
    return (c.z * dims.y + c.y) * dims.x + c.x;
}

/* cell (u, v) of layer k along a signed axis, or -1 outside the lattice */
int layerCell(ivec3 dims, int axis, int dirSign, int k, int u, int v) {
    ivec3 c;
    c[axis] = dirSign < 0 ? dims[axis] - 1 - k : k;
    c[(axis + 1) % 3] = u;
    c[(axis + 2) % 3] = v;
    return cellOrAir(dims, c);
}
