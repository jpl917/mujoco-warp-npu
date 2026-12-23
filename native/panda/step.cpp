// SPDX-License-Identifier: Apache-2.0
// A single AIV owns one world. State stays in UB for five implicitfast steps.
#include "../../third_party/spatialrt/ascend_npu/csrc/splitspace_ascend910b_common.h"
namespace panda {
using spatialrt_ascend_dev::asc_sincosf;
using Buf = __ubuf__ float *;
#define AI __aicore__ inline
constexpr int N = 27, Inputs = 192, Outputs = 88, Params = 512;
constexpr float dt = .002f;
struct V {
    float x, y, z;
};
struct R {
    V x, y, z;
}; // columns
AI V add(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
AI V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
AI V mul(V a, float k) { return {a.x * k, a.y * k, a.z * k}; }
AI V prod(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
AI V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
AI float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
AI float norm(V a) { return sqrt(dot(a, a)); }
AI float absf(float a) { return a < 0 ? -a : a; }
AI float maxf(float a, float b) { return a > b ? a : b; }
AI float sign(float a) { return a < 0 ? -1.f : 1.f; }
AI float at(V v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
AI V axis(R r, int i) { return i == 0 ? r.x : (i == 1 ? r.y : r.z); }
AI V get(Buf p) { return {p[0], p[1], p[2]}; }
AI void put(Buf p, V v) {
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}
AI R rot(Buf p) { return {get(p), get(p + 3), get(p + 6)}; }
AI void putRot(Buf p, R r) {
    put(p, r.x);
    put(p + 3, r.y);
    put(p + 6, r.z);
}
AI V mv(R r, V v) { return add(add(mul(r.x, v.x), mul(r.y, v.y)), mul(r.z, v.z)); }
AI V tmv(R r, V v) { return {dot(r.x, v), dot(r.y, v), dot(r.z, v)}; }
AI R mm(R a, R b) { return {mv(a, b.x), mv(a, b.y), mv(a, b.z)}; }
AI R quat(float w, float x, float y, float z) {
    float k = 2.f / (w * w + x * x + y * y + z * z);
    return {{1 - k * (y * y + z * z), k * (x * y + z * w), k * (x * z - y * w)},
            {k * (x * y - z * w), 1 - k * (x * x + z * z), k * (y * z + x * w)},
            {k * (x * z + y * w), k * (y * z - x * w), 1 - k * (x * x + y * y)}};
}
AI V shift(V acc, V alpha, V omega, V delta) {
    return add(add(acc, cross(alpha, delta)), cross(omega, cross(omega, delta)));
}
AI float impedance(float gap) {
    float x = absf(gap) * 1000.f;
    if (x >= 1.f)
        return .95f;
    return x <= .5f ? .9f + .1f * x * x : .95f - .1f * (1 - x) * (1 - x);
}
AI void clear(Buf p, int n) {
    for (int i = 0; i < n; ++i)
        p[i] = 0.f;
}

// Store only the lower triangle. Normalized columns stay in place for
// back substitution. Independent contact islands need no cross elimination.
AI void solve(Buf a, Buf b, int n) {
    for (int k = 0; k < n; ++k) {
        float inv = 1.f / a[k * (N + 1)];
        b[k] *= inv;
        for (int i = k + 1; i < n; ++i) {
            Buf dest = a + i * N;
            float mult = dest[k];
            if (mult == 0.f)
                continue;
            b[i] -= mult * b[k];
            dest[k] = mult * inv;
            for (int j = k + 1; j <= i; ++j)
                dest[j] -= mult * a[j * N + k];
        }
    }
    for (int i = n - 2; i >= 0; --i) {
        float s = 0;
        for (int j = i + 1; j < n; ++j)
            s += a[j * N + i] * b[j];
        b[i] -= s;
    }
}

// Scratch consists of disjoint regions of the same per-core unified buffer.
// Pose records store world origin and column-major orientation.
struct World {
    Buf p, q, v, ctrl, mu, external, wrench, acc;
    Buf mass, hess, rhs, smooth, damp, poses, joints, rows, limits, scratch;
    int count;
    int connected, grasped;
    AI void init(Buf params, Buf in, Buf work) {
        p = params;
        q = in;
        v = q + 30;
        ctrl = v + 27;
        mu = ctrl + 9;
        external = mu + 6;
        wrench = external + 27;
        acc = work;
        mass = acc + 32;
        hess = mass + 736;
        rhs = hess + 736;
        smooth = rhs + 32;
        damp = smooth + 32;
        poses = damp + 16;
        joints = poses + 15 * 12;
        limits = joints + 9 * 6;
        scratch = limits + 9 * 3;
        rows = scratch + 256;
    }
    AI V jointVelocity(int j, V pos) {
        Buf a = joints + j * 6;
        return j < 7 ? cross(get(a), sub(pos, get(a + 3))) : get(a);
    }
    AI void dynamics() {
        clear(mass, N * N);
        for (int i = 0; i < N; ++i)
            smooth[i] = external[i];
        R ident = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        V zero = {0, 0, 0}, omega = zero, alpha = zero, linear = zero;
        clear(poses, 24);
        putRot(poses + 3, ident);
        putRot(poses + 15, ident);
        // The two sliders share the hand as parent. The hand has no joint.
        V handAcc = zero;
        for (int b = 2; b <= 11; ++b) {
            Buf body = p + 32 * (b - 2);
            Buf parent = poses + 12 * (b == 11 ? 9 : b - 1);
            R base = rot(parent + 3);
            V dx = mv(base, get(body));
            V pos = add(get(parent), dx);
            R r = mm(base, rot(body + 3));
            linear = shift(b == 11 ? handAcc : linear, alpha, omega, dx);
            if (b < 9) {
                int j = b - 2;
                put(joints + 6 * j, r.z);
                put(joints + 6 * j + 3, pos);
                V w = mul(r.z, v[j]);
                alpha = add(alpha, cross(omega, w));
                omega = add(omega, w);
                float s, c;
                asc_sincosf(q[j], s, c);
                V x = add(mul(r.x, c), mul(r.y, s)), y = sub(mul(r.y, c), mul(r.x, s));
                r.x = x;
                r.y = y;
            } else if (b == 9) {
                handAcc = linear;
            } else {
                int j = b - 3;
                put(joints + 6 * j, r.y);
                V slide = mul(r.y, q[j]);
                pos = add(pos, slide);
                linear = add(shift(linear, alpha, omega, slide), mul(cross(omega, r.y), 2 * v[j]));
            }
            put(poses + b * 12, pos);
            putRot(poses + b * 12 + 3, r);
            V offset = mv(r, get(body + 12)), com = add(pos, offset);
            R axes = mm(r, rot(body + 15));
            V inertia = get(body + 24);
            float m = body[27];
            // Gravity compensation cancels gravitational bias on all arm links.
            V force = sub(get(wrench + b * 6), mul(shift(linear, alpha, omega, offset), m));
            V w = tmv(axes, omega);
            V torque = sub(tmv(axes, get(wrench + b * 6 + 3)),
                           add(prod(inertia, tmv(axes, alpha)), cross(w, prod(inertia, w))));
            int n = b < 9 ? b - 1 : (b == 9 ? 7 : 8);
            for (int k = 0; k < n; ++k) {
                int j = (k == 7 ? b - 3 : k);
                V jp = jointVelocity(j, com);
                V jr = j < 7 ? tmv(axes, get(joints + 6 * j)) : zero;
                smooth[j] += dot(jp, force) + dot(jr, torque);
                put(scratch + k * 6, jp);
                put(scratch + k * 6 + 3, jr);
                V weighted = prod(jr, inertia);
                for (int t = 0; t <= k; ++t) {
                    int l = t == 7 ? j : t;
                    float val = mass[j * N + l] + m * dot(jp, get(scratch + t * 6)) +
                                dot(weighted, get(scratch + t * 6 + 3));
                    mass[j * N + l] = val;
                    mass[l * N + j] = val;
                }
            }
        }
        for (int i = 0; i < 9; ++i) {
            Buf a = p + 320 + 8 * i;
            mass[i * N + i] += a[0];
            float f = a[1] * ctrl[i] + (-a[1] * q[i] - a[2] * v[i]);
            float sat = maxf(-a[3], -maxf(-f, -a[3]));
            damp[i] = dt * (1 + (absf(f) < a[3] ? a[2] : 0.f));
            smooth[i] += sat - v[i];
            float gap = q[i] - a[4], direction = 1;
            if (q[i] > a[5]) {
                gap = a[5] - q[i];
                direction = -1;
            }
            float imp = impedance(gap);
            limits[3 * i] = gap < 0 ? imp / ((1 - imp) * a[6]) : 0;
            limits[3 * i + 1] = direction;
            limits[3 * i + 2] = -2770.0831f * imp * gap - 105.26316f * v[i] * direction;
        }
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j <= i; ++j)
                hess[i * N + j] = mass[i * N + j];
        solve(hess, smooth, 9);
        for (int k = 0; k < 3; ++k) {
            int b = 12 + k, j = 9 + 6 * k;
            Buf obj = q + 9 + 7 * k;
            R r = quat(obj[3], obj[4], obj[5], obj[6]);
            put(poses + 12 * b, get(obj));
            putRot(poses + 12 * b + 3, r);
            Buf prop = p + 392 + k * 4;
            V I = get(prop + 1), w = get(v + j + 3);
            V torque = sub(tmv(r, get(wrench + 6 * b + 3)), cross(w, prod(I, w)));
            for (int t = 0; t < 3; ++t) {
                mass[(j + t) * (N + 1)] = prop[0];
                mass[(j + 3 + t) * (N + 1)] = prop[t + 1];
                smooth[j + t] =
                    (smooth[j + t] + wrench[6 * b + t]) / prop[0] - (t == 2 ? 9.81f : 0.f);
                smooth[j + 3 + t] = (smooth[j + 3 + t] + at(torque, t)) / prop[t + 1];
            }
        }
    }
    struct Box {
        V c;
        R r;
        V size;
    };
    struct Face {
        V c, n, u, v;
    };
    AI Box box(int g) {
        int b = g == 0 ? 0 : 9 + g;
        Buf pose = poses + b * 12, geom = p + 404 + 6 * g;
        R r = rot(pose + 3);
        return {add(get(pose), mv(r, get(geom))), r, get(geom + 3)};
    }
    AI float radius(Box a, V n) {
        V d = tmv(a.r, n);
        return absf(d.x) * a.size.x + absf(d.y) * a.size.y + absf(d.z) * a.size.z;
    }
    AI Face face(Box b, V n) {
        V a = tmv(b.r, n);
        int j = absf(a.y) > absf(a.x) ? 1 : 0;
        if (absf(a.z) > absf(at(a, j)))
            j = 2;
        int u = (j + 1) % 3, v = (j + 2) % 3;
        V normal = mul(axis(b.r, j), sign(at(a, j)));
        return {add(b.c, mul(normal, at(b.size, j))), normal, mul(axis(b.r, u), at(b.size, u)),
                mul(axis(b.r, v), at(b.size, v))};
    }
    AI V corner(Face f, int i) {
        return add(f.c, add(mul(f.u, i == 0 || i == 3 ? 1.f : -1.f), mul(f.v, i < 2 ? 1.f : -1.f)));
    }
    AI bool inside(Face f, V point) {
        V d = sub(point, f.c);
        return absf(dot(d, f.u)) <= dot(f.u, f.u) * 1.000001f &&
               absf(dot(d, f.v)) <= dot(f.v, f.v) * 1.000001f;
    }
    // Row layout: active dof count, impedance weight, mu², three reference
    // accelerations, residual and search direction. At most 9+6 dofs per pair.
    AI int columns(Buf row, int g, V point, V normal, V u, V t, float direction, int col) {
        if (g == 0)
            return col;
        int first = g < 3 ? 0 : 9 + (g - 3) * 6;
        int end = g < 3 ? 9 : first + 6;
        Buf pose = poses + (9 + g) * 12;
        for (int j = first; j < end; ++j) {
            V a;
            if (g < 3) {
                if (j >= 7 && j != 6 + g)
                    continue;
                a = jointVelocity(j, point);
            } else if (j < first + 3) {
                a = {j == first ? 1.f : 0.f, j == first + 1 ? 1.f : 0.f,
                     j == first + 2 ? 1.f : 0.f};
            } else {
                a = cross(get(pose + 3 + 3 * (j - first - 3)), sub(point, get(pose)));
            }
            row[16 + col] = j;
            row[32 + col] = direction * dot(a, normal);
            row[48 + col] = direction * dot(a, u);
            row[64 + col] = direction * dot(a, t);
            ++col;
        }
        return col;
    }
    AI V project(Buf row, Buf x) {
        V sum = {0, 0, 0};
        int n = int(row[0]);
        for (int j = 0; j < n; ++j) {
            float d = x[int(row[16 + j])];
            sum.x += row[32 + j] * d;
            sum.y += row[48 + j] * d;
            sum.z += row[64 + j] * d;
        }
        return sum;
    }
    AI void emit(int ga, int gb, int pair, V point, V n, float gap) {
        if (gap >= 0 || count >= 112)
            return;
        // The table is static. Multiple objects touching each other or
        // the arm require the full system; otherwise just one joins the arm.
        if (ga >= 3 || (ga > 0 && grasped && grasped != gb)) {
            connected = N;
        } else if (ga > 0 && connected != N) {
            grasped = gb;
            connected = 15;
        }
        Buf row = rows + 80 * count++;
        float f = maxf(1e-5f, maxf(mu[ga], mu[gb]));
        V tangent = absf(n.y) < .5f ? V{-n.z, 0, n.x} : V{n.y, -n.x, 0};
        V t = mul(tangent, 1.f / norm(tangent));
        V u = mul(cross(t, n), f);
        t = mul(t, f);
        int col = columns(row, ga, point, n, u, t, -1, 0);
        row[0] = columns(row, gb, point, n, u, t, 1, col);
        float imp = impedance(gap);
        row[1] = imp / ((1 - imp) * p[440 + pair]);
        row[2] = f * f * .2f;
        V ref = mul(project(row, v), -263.1579f);
        ref.x -= 17313.01939f * imp * gap;
        put(row + 3, ref);
    }
    AI V support(Box b, V n) {
        V d = tmv(b.r, n);
        return add(b.c, mv(b.r, prod(b.size, {sign(d.x), sign(d.y), sign(d.z)})));
    }
    AI void collide(int ga, int gb, int pair) {
        Box a = box(ga), b = box(gb);
        V delta = sub(b.c, a.c), n = {0, 0, 0};
        float best = -1.e20f;
        int winner = 0;
        float eps = 1.e-6f * ((a.size.x + a.size.y + a.size.z) + (b.size.x + b.size.y + b.size.z));
        for (int i = 0; i < 15; ++i) {
            V d;
            if (i < 6)
                d = i < 3 ? axis(a.r, i) : axis(b.r, i - 3);
            else {
                d = cross(axis(a.r, (i - 6) / 3), axis(b.r, i % 3));
                float len = norm(d);
                if (len <= 1.e-6f)
                    continue;
                d = mul(d, 1.f / len);
            }
            float dist = dot(delta, d);
            float gap = absf(dist) - radius(a, d) - radius(b, d);
            if (gap > eps)
                return;
            if (gap > best + ((i >= 6 && winner < 6) ? eps : 0.f)) {
                best = gap;
                winner = i;
                n = mul(d, sign(dist));
            }
        }
        if (winner >= 6) {
            V l = support(a, n), r = support(b, mul(n, -1));
            V u = axis(a.r, (winner - 6) / 3), t = axis(b.r, winner % 3), h = cross(u, t);
            V edge = add(l, mul(u, dot(cross(sub(r, l), t), h) / maxf(dot(h, h), 1.e-12f)));
            emit(ga, gb, pair, add(edge, mul(n, .5f * best)), n, best);
            return;
        }
        Face fa = face(a, n), fb = face(b, mul(n, -1));
        Face ref = winner < 3 ? fa : fb, inc = winner < 3 ? fb : fa;
        // Projected rectangle intersection: incident vertices, lifted
        // reference vertices and interior crossings of the sixteen edge pairs.
        int start = count;
        for (int i = 0; i < 24 && count < start + 8; ++i) {
            V pt;
            if (i < 4) {
                pt = corner(inc, i);
                if (!inside(ref, pt))
                    continue;
            } else if (i < 8) {
                V base = corner(ref, i - 4);
                pt = add(base, mul(ref.n, dot(sub(inc.c, base), inc.n) / dot(ref.n, inc.n)));
                if (!inside(inc, pt))
                    continue;
                bool duplicate = false;
                for (int j = 0; j < 4; ++j) {
                    V sep = sub(pt, corner(inc, j));
                    if (dot(sep, sep) <= 1.e-12f * (dot(inc.u, inc.u) + dot(inc.v, inc.v)))
                        duplicate = true;
                }
                if (duplicate)
                    continue;
            } else {
                int j = (i - 8) / 4, k = i % 4;
                V x = corner(ref, j), y = corner(inc, k), da = sub(corner(ref, (j + 1) % 4), x),
                  db = sub(corner(inc, (k + 1) % 4), y);
                float det = dot(cross(da, db), ref.n);
                if (absf(det) <= 1.e-6f * norm(da) * norm(db))
                    continue;
                float ta = dot(cross(sub(y, x), db), ref.n) / det;
                float tb = dot(cross(sub(y, x), da), ref.n) / det;
                if (ta <= 1.e-6f || ta >= .999999f || tb <= 1.e-6f || tb >= .999999f)
                    continue;
                pt = add(y, mul(db, tb));
            }
            float gap = dot(sub(pt, ref.c), ref.n);
            emit(ga, gb, pair, sub(pt, mul(ref.n, .5f * gap)), n, gap);
        }
    }
    // Exact elliptic cone derivatives in friction-scaled coordinates.
    struct Cone {
        V grad;
        float q, s, ratio, uy, uz;
    };
    AI Cone evaluate(Buf row, V r) {
        float length = sqrt(r.y * r.y + r.z * r.z);
        float inv = 1.f / maxf(length, 1.e-15f), mu2 = row[2];
        bool stick = length + mu2 * r.x <= 0.f && r.x < 0.f;
        float q = stick ? row[1] : 0.f, s = (!stick && r.x < length) ? row[1] / (1 + mu2) : 0.f;
        float normal = s * (r.x - length);
        float y = r.y * inv, z = r.z * inv;
        return {{q * r.x + normal, q / mu2 * r.y - normal * y, q / mu2 * r.z - normal * z},
                q,
                s,
                r.x * inv,
                y,
                z};
    }
    AI void assemble(Buf row) {
        V r = sub(project(row, acc), get(row + 3));
        put(row + 6, r);
        Cone c = evaluate(row, r);
        if (c.q == 0 && c.s == 0)
            return;
        float coeff = c.q / row[2] + c.s * (1 - c.ratio);
        int n = int(row[0]);
        for (int j = 0; j < n; ++j) {
            int col = int(row[16 + j]);
            float x = row[32 + j], y = row[48 + j], z = row[64 + j];
            rhs[col] -= x * c.grad.x + y * c.grad.y + z * c.grad.z;
            float u = c.uy * y + c.uz * z, common = c.s * (c.ratio * u - x);
            float hx = (c.q + c.s) * x - c.s * u, hy = coeff * y + c.uy * common,
                  hz = coeff * z + c.uz * common;
            for (int i = 0; i <= j; ++i) {
                int k = int(row[16 + i]);
                hess[col * N + k] += row[32 + i] * hx + row[48 + i] * hy + row[64 + i] * hz;
            }
        }
    }
    AI float product(int i, Buf a) {
        float value = 0;
        if (i >= 9)
            return mass[i * (N + 1)] * a[i];
        for (int j = 0; j < 9; ++j)
            value += mass[i * N + j] * a[j];
        return value;
    }
    AI void newton() {
        Buf diff = scratch, base = diff + 32, grad = base + 32;
        for (int i = 0; i < N; ++i)
            acc[i] = smooth[i];
        for (int iter = 0; iter < 8; ++iter) {
            for (int i = 0; i < N; ++i)
                diff[i] = acc[i] - smooth[i];
            for (int i = 0; i < N; ++i) {
                base[i] = product(i, diff);
                rhs[i] = -base[i];
                int start = i < connected ? 0 : 9 + ((i - 9) / 6) * 6;
                for (int j = start; j <= i; ++j)
                    hess[i * N + j] = mass[i * N + j];
            }
            for (int j = 0; j < 9; ++j) {
                Buf lim = limits + 3 * j;
                float d = lim[1] * acc[j] - lim[2];
                if (d < 0) {
                    rhs[j] -= lim[1] * d * lim[0];
                    hess[j * (N + 1)] += lim[0];
                }
            }
            for (int j = 0; j < count; ++j)
                assemble(rows + 80 * j);
            for (int i = 0; i < N; ++i)
                grad[i] = rhs[i];
            solve(hess, rhs, connected);
            for (int i = connected; i < N; i += 6)
                solve(hess + i * (N + 1), rhs + i, 6);
            float linear = 0, quadratic = 0, tol = 0;
            for (int j = 0; j < N; ++j) {
                linear += base[j] * rhs[j];
                quadratic += product(j, rhs) * rhs[j];
                tol += grad[j] * rhs[j];
            }
            for (int j = 0; j < count; ++j)
                put(rows + 80 * j + 9, project(rows + 80 * j, rhs));
            float scale = 1;
            for (int trial = 0; trial < 12; ++trial) {
                float slope = linear + scale * quadratic;
                for (int j = 0; j < 9; ++j) {
                    Buf lim = limits + 3 * j;
                    float d = lim[1] * (acc[j] + scale * rhs[j]) - lim[2];
                    if (d < 0)
                        slope += lim[0] * d * lim[1] * rhs[j];
                }
                for (int j = 0; j < count; ++j) {
                    Buf row = rows + 80 * j;
                    V along = get(row + 9);
                    slope += dot(evaluate(row, add(get(row + 6), mul(along, scale))).grad, along);
                }
                if (slope <= 1.e-5f * absf(tol))
                    break;
                scale *= .5f;
            }
            bool changed = false;
            for (int j = 0; j < N; ++j) {
                float next = acc[j] + scale * rhs[j];
                if (next != acc[j])
                    changed = true;
                acc[j] = next;
            }
            if (!changed)
                break;
        }
    }
    // Move the held object next to the nine robot coordinates for the
    // factorization only. Each other free body remains a 6x6 diagonal block.
    AI void compact(int start) {
        for (int k = 0; k < 6; ++k) {
            int a = 9 + k, b = start + k;
            float temp = smooth[a];
            smooth[a] = smooth[b];
            smooth[b] = temp;
            temp = mass[a * (N + 1)];
            mass[a * (N + 1)] = mass[b * (N + 1)];
            mass[b * (N + 1)] = temp;
        }
        for (int i = 0; i < count; ++i) {
            Buf row = rows + 80 * i;
            for (int j = 0; j < int(row[0]); ++j) {
                int id = int(row[16 + j]);
                if (id >= start && id < start + 6)
                    row[16 + j] = id - start + 9;
                else if (id >= 9 && id < 15)
                    row[16 + j] = id - 9 + start;
            }
        }
    }
    AI void step() {
        dynamics();
        count = 0;
        connected = 9;
        grasped = 0;
        int pair = 0;
        for (int a = 0; a < 5; ++a)
            for (int b = a + 1; b < 6; ++b) {
                if (a == 1 && b == 2)
                    continue;
                collide(a, b, pair++);
            }
        int start = (connected == 15 && grasped > 3) ? 9 + 6 * (grasped - 3) : 0;
        if (start)
            compact(start);
        newton();
        if (start) {
            // Only the arm block of mass is needed for the implicit update.
            for (int k = 0; k < 6; ++k) {
                float temp = acc[9 + k];
                acc[9 + k] = acc[start + k];
                acc[start + k] = temp;
            }
        }
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j <= i; ++j)
                hess[i * N + j] = mass[i * N + j];
        for (int i = 0; i < 9; ++i) {
            hess[i * (N + 1)] += damp[i];
            rhs[i] = product(i, acc);
        }
        solve(hess, rhs, 9);
        for (int i = 0; i < 9; ++i) {
            v[i] += dt * rhs[i];
            q[i] += dt * v[i];
        }
        for (int j = 9; j < N; ++j)
            v[j] += dt * acc[j];
        for (int k = 0; k < 3; ++k) {
            Buf state = q + 9 + 7 * k;
            put(state, add(get(state), mul(get(v + 9 + 6 * k), dt)));
            V w = get(v + 12 + 6 * k), im = get(state + 4);
            float speed = norm(w), s, c;
            asc_sincosf(.5f * dt * speed, s, c);
            V u = mul(w, speed > 1.e-15f ? s / speed : .5f * dt);
            float real = state[3] * c - dot(im, u);
            V next = add(add(mul(u, state[3]), mul(im, c)), cross(im, u));
            float inv = 1.f / sqrt(real * real + dot(next, next));
            state[3] = real * inv;
            put(state + 4, mul(next, inv));
        }
    }
};
} // namespace panda
extern "C" __global__ __aicore__ void panda_control(GM_ADDR params, GM_ADDR inputs,
                                                    GM_ADDR outputs) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace panda;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> local;
    // The workspace below uses 2,101 fixed slots plus 112 x 80 for contacts.
    static_assert((Params + Inputs + 2101 + 112 * 80) * sizeof(float) <= 65536, "UB overflow");
    pipe.InitBuffer(local, 65536);
    auto mem = local.Get<float>();
    auto ub = reinterpret_cast<Buf>(mem.GetPhyAddr());
    int world = AscendC::GetBlockIdx();
    AscendC::GlobalTensor<float> cfg, states, result;
    cfg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(params));
    states.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputs) + world * Inputs);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputs) + world * Outputs);
    AscendC::DataCopy(mem, cfg, Params);
    AscendC::DataCopy(mem[Params], states, Inputs);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    World w;
    w.init(ub, ub + Params, ub + Params + Inputs);
    for (int k = 0; k < 5; ++k)
        w.step();
    for (int i = 0; i < N; ++i)
        w.q[57 + i] = w.acc[i];
    for (int i = 84; i < Outputs; ++i)
        w.q[i] = 0;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(result, mem[Params], Outputs);
    AscendC::PipeBarrier<PIPE_ALL>();
}
extern "C" void mjw_panda_control_v1(uint32_t worlds, void *stream, uint8_t *params,
                                     uint8_t *inputs, uint8_t *outputs) {
    panda_control<<<worlds, nullptr, stream>>>(params, inputs, outputs);
}
