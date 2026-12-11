#include "shaped_mag.h"

#include "pulseq/resonance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace shaped
{

    double PathLimit::operator()(double p) const
    {
        if (at.size() == 1 || p <= at.front())
            return value.front();
        if (p >= at.back())
            return value.back();
        const auto upper = std::upper_bound(at.begin(), at.end(), p);
        const size_t i = static_cast<size_t>(upper - at.begin());
        const double w = (p - at[i - 1]) / (at[i] - at[i - 1]);
        return value[i - 1] + w * (value[i] - value[i - 1]);
    }

    namespace
    {

        double curvature_radius(const Spline_TrajFunc& path, double p)
        {
            v3 d1;
            v3 d2;
            path.getDkDp(&d1, p);
            path.getD2kDp2(&d2, p);
            const double bend = v3::norm(v3::cross(d1, d2));
            return bend > 0.0 ? std::pow(v3::norm(d1), 3.0) / bend : 1e300;
        }

        // The largest gradient norm reachable from g along the path direction
        // at p within one step of slew s; false when none is.
        bool reach(const Spline_TrajFunc& path, double p, double sign, const v3& g,
                   double s, double dt, v3* unit, double* norm)
        {
            v3 dkdp;
            path.getDkDp(&dkdp, p);
            *unit = dkdp / (v3::norm(dkdp) * sign);
            const double b = -2.0 * v3::inner(g, *unit);
            const double c = v3::inner(g, g) - (s * dt) * (s * dt);
            const double delta = b * b - 4.0 * c;
            *norm = std::fabs((-b + (delta < 0.0 ? 0.0 : std::sqrt(delta))) / 2.0);
            return delta >= 0.0;
        }

        double step_arc(const Spline_TrajFunc& path, const v3& g, double dt, double p,
                        double sign)
        {
            const double l = v3::norm(g) * dt;
            v3 d;
            path.getDkDp(&d, p);
            const double k1 = 1.0 / (v3::norm(d) * sign);
            path.getDkDp(&d, p + k1 * l);
            const double k2 = 1.0 / (v3::norm(d) * sign);
            return l * 0.5 * (k1 + k2);
        }

        double bound(const Spline_TrajFunc& path, const PathLimit& slew, const PathLimit& grad,
                     double p, double norm)
        {
            norm = std::min(norm, grad(p));
            return std::min(norm, std::sqrt(slew(p) * curvature_radius(path, p)));
        }

    } // namespace

    namespace
    {
        bool solve_path(Spline_TrajFunc& path, const PathLimit& slew,
                        const PathLimit& grad, double dt, long oversampling, double g0,
                        double g1, Solved* out);
    }

    bool solve(const vv3& samples, const PathLimit& slew, const PathLimit& grad, double dt,
               long oversampling, double g0, double g1, Solved* out)
    {
        Spline_TrajFunc path(samples);
        return solve_path(path, slew, grad, dt, oversampling, g0, g1, out);
    }

    namespace
    {
    bool solve_path(Spline_TrajFunc& path, const PathLimit& slew, const PathLimit& grad,
                    double dt, long oversampling, double g0, double g1, Solved* out)
    {
        const double p0 = path.getP0();
        const double p1 = path.getP1();
        const double h = dt / static_cast<double>(oversampling);
        const double span = std::fabs(p1 - p0);

        // Backward sweep from the end: the largest norm from which the end is
        // still reachable at every arc length.
        std::vector<double> back_p{p1};
        std::vector<double> back_norm;
        {
            v3 unit;
            path.getDkDp(&unit, p1);
            unit = unit / -v3::norm(unit);
            v3 g = unit * bound(path, slew, grad, p1, g1);
            back_norm.push_back(v3::norm(g));
            for (;;)
            {
                const double p = back_p.back();
                double norm = 0.0;
                reach(path, p, -1.0, g, slew(p), h, &unit, &norm);
                g = unit * bound(path, slew, grad, p, norm);
                const double next = p + step_arc(path, g, h, p, -1.0);
                if (std::fabs(p - p1) >= (1.0 - 1e-6) * span)
                    break;
                back_p.push_back(next);
                back_norm.push_back(v3::norm(g));
                if (back_p.size() > 50000000)
                    return false;
            }
        }
        std::reverse(back_p.begin(), back_p.end());
        std::reverse(back_norm.begin(), back_norm.end());
        PathLimit backward{back_p, back_norm};

        // Forward sweep, held under the backward one.
        std::vector<double> fore_p{p0};
        {
            v3 unit;
            path.getDkDp(&unit, p0);
            unit = unit / v3::norm(unit);
            v3 g = unit * std::min(bound(path, slew, grad, p0, g0), backward(p0));
            for (;;)
            {
                const double p = fore_p.back();
                double norm = 0.0;
                reach(path, p, 1.0, g, slew(p), h, &unit, &norm);
                norm = std::min(norm, backward(p));
                g = unit * norm;
                const double next = p + step_arc(path, g, h, p, 1.0);
                if (std::fabs(p - p0) >= (1.0 - 1e-6) * span)
                    break;
                fore_p.push_back(next);
                if (fore_p.size() > 50000000)
                    return false;
            }
        }

        // One raster sample per `oversampling` steps, the gradient as the
        // k-space step between them.
        std::vector<double> arc;
        for (size_t i = 0; i < fore_p.size(); ++i)
            if (static_cast<long>(i) % oversampling == oversampling / 2)
                arc.push_back(fore_p[i]);
        out->gradient.clear();
        out->arc.clear();
        v3 k0;
        v3 k1;
        for (size_t i = 1; i < arc.size(); ++i)
        {
            path.getK(&k1, arc[i]);
            path.getK(&k0, arc[i - 1]);
            out->gradient.push_back((k1 - k0) / dt);
            out->arc.push_back(arc[i]);
        }
        return out->gradient.size() >= 2;
    }

    } // namespace

    namespace
    {
        constexpr double kPi = 3.14159265358979323846;
        // A response this close to the target is not lowered again, which ends
        // the rounds the raster's quantisation would otherwise keep alive.
        constexpr double kPnsSlack = 1.01;

        std::vector<double> nerve_response(const vv3& g, const Shaping& shaping)
        {
            std::vector<std::array<double, 3>> axes(g.size());
            const pulseq::PnsModel& model = *shaping.model;
            bool alike = model.kind == pulseq::PnsModel::Kind::Chronaxie;
            for (int a = 1; a < 3 && alike; ++a)
                alike = model.rheobase[a] == model.rheobase[0] && model.alpha[a] == model.alpha[0];
            std::vector<double> worst;
            // Under any rotation the waveform can land on any axis: an axis-dependent
            // model is read with the gradient on each cyclic assignment of axes.
            for (int shift = 0; shift < (alike ? 1 : 3); ++shift)
            {
                for (size_t n = 0; n < g.size(); ++n)
                    for (int a = 0; a < 3; ++a)
                        axes[n][static_cast<size_t>((a + shift) % 3)] = g[n][a];
                std::vector<double> r = pulseq::pns_waveform(axes, shaping.dt, model, shaping.gamma);
                if (worst.empty())
                    worst = std::move(r);
                else
                    for (size_t n = 0; n < r.size(); ++n)
                        worst[n] = std::max(worst[n], r[n]);
            }
            return worst;
        }

        // Rotation frequency of the gradient vector at each sample, in Hz.
        std::vector<double> rotation_frequency(const vv3& g, double dt)
        {
            std::vector<double> f(g.size(), 0.0);
            for (size_t n = 1; n + 1 < g.size(); ++n)
            {
                const v3 dg = (g[n + 1] - g[n - 1]) / (2.0 * dt);
                const double m2 = v3::inner(g[n], g[n]);
                if (m2 > 0.0)
                    f[n] = v3::norm(v3::cross(g[n], dg)) / (2.0 * kPi * m2);
            }
            return f;
        }

        // Lowers `limit` at the grid points between arcs `lo` and `hi` to `value`.
        void lower(const std::vector<double>& grid, std::vector<double>* limit, double lo,
                   double hi, double value)
        {
            auto first = std::lower_bound(grid.begin(), grid.end(), std::min(lo, hi));
            auto last = std::upper_bound(grid.begin(), grid.end(), std::max(lo, hi));
            if (first != grid.begin())
                --first;
            if (last == grid.end())
                --last;
            for (auto it = first; it <= last; ++it)
            {
                double& v = (*limit)[static_cast<size_t>(it - grid.begin())];
                v = std::min(v, value);
            }
        }

        // Arcs of the samples either side of sample j, the stretch of path it plays.
        double arc_before(const std::vector<double>& arc, size_t j)
        {
            return arc[j ? j - 1 : 0];
        }

        double arc_after(const std::vector<double>& arc, size_t j)
        {
            return arc[std::min(j + 1, arc.size() - 1)];
        }

        // Running minimum, then running mean, over `width` samples centred on
        // each: every value ends at or below the one it replaces, and the
        // result changes by at most the step it eases over `width` samples.
        std::vector<double> ease(const std::vector<double>& target, long width)
        {
            const size_t n = target.size();
            if (width < 2 || n < 2)
                return target;
            const size_t half = static_cast<size_t>(width / 2);
            std::vector<double> low(n);
            for (size_t i = 0; i < n; ++i)
            {
                const size_t from = i > half ? i - half : 0;
                const size_t to = std::min(n - 1, i + half);
                low[i] = *std::min_element(target.begin() + static_cast<std::ptrdiff_t>(from),
                                           target.begin() + static_cast<std::ptrdiff_t>(to) + 1);
            }
            std::vector<double> sum(n + 1, 0.0);
            for (size_t i = 0; i < n; ++i)
                sum[i + 1] = sum[i] + low[i];
            std::vector<double> eased(n);
            for (size_t i = 0; i < n; ++i)
            {
                const size_t from = i > half ? i - half : 0;
                const size_t to = std::min(n - 1, i + half);
                eased[i] = (sum[to + 1] - sum[from]) / static_cast<double>(to + 1 - from);
            }
            return eased;
        }

        // Lowers `limit` along the stretch each sample plays to the eased
        // `target`, where that is below what the limit holds there.
        void lower_eased(const std::vector<double>& target, const std::vector<double>& arc,
                         const std::vector<double>& grid, long width, double floor,
                         std::vector<double>* limit)
        {
            const PathLimit was{grid, *limit};
            const std::vector<double> eased = ease(target, width);
            for (size_t j = 0; j < eased.size(); ++j)
                if (eased[j] < was(arc[j]))
                    lower(grid, limit, arc_before(arc, j), arc_after(arc, j),
                          std::max(floor, eased[j]));
        }

        // Lowers the slew limit over the window before every sample whose nerve
        // response passes the target, by the ratio it passes it by; true when any is.
        bool lower_slew_for_nerve(const vv3& g, const std::vector<double>& arc,
                                  const std::vector<double>& grid, const Shaping& shaping,
                                  long window, long width, double floor,
                                  std::vector<double>* slew)
        {
            const size_t n = g.size();
            const std::vector<double> r = nerve_response(g, shaping);
            std::vector<double> factor(n, 1.0);
            bool lowered = false;
            for (size_t i = 0; i < n; ++i)
                if (r[i] > kPnsSlack * shaping.pns_target)
                {
                    lowered = true;
                    const size_t from = i > static_cast<size_t>(window) ? i - window : 0;
                    for (size_t j = from; j <= i; ++j)
                        factor[j] = std::min(factor[j], shaping.pns_target / r[i]);
                }
            if (!lowered)
                return false;
            const PathLimit was{grid, *slew};
            std::vector<double> target(n);
            for (size_t j = 0; j < n; ++j)
            {
                target[j] = was(arc[j]);
                if (factor[j] >= 1.0)
                    continue;
                const double played = v3::norm(g[j] - (j ? g[j - 1] : v3())) / shaping.dt;
                const double held = std::min(target[j], std::max(played, floor));
                target[j] = std::max(floor, held * factor[j]);
            }
            lower_eased(target, arc, grid, width, floor, slew);
            return true;
        }

        // Caps the amplitude limit where a gradient above a band's tolerance
        // rotates at a frequency in the band, widened by `widen` (negative for
        // a band not held), to the amplitude that rotates just below it;
        // returns the samples found in a band.
        size_t cap_for_bands(const vv3& g, const std::vector<double>& arc,
                             const std::vector<double>& grid, const Shaping& shaping,
                             const std::vector<double>& widen, long width,
                             std::vector<double>* grad)
        {
            const std::vector<double> f = rotation_frequency(g, shaping.dt);
            const PathLimit was{grid, *grad};
            std::vector<double> target(g.size());
            for (size_t j = 0; j < g.size(); ++j)
                target[j] = was(arc[j]);
            size_t hits = 0;
            for (size_t b = 0; b < shaping.bands.size(); ++b)
            {
                if (widen[b] < 0.0)
                    continue;
                const Band& band = shaping.bands[b];
                const double below = band.f_min - widen[b];
                if (below <= 0.0)
                    continue;
                for (size_t j = 0; j < g.size(); ++j)
                {
                    const double amplitude = v3::norm(g[j]);
                    if (f[j] <= below || f[j] >= band.f_max + widen[b] ||
                        amplitude <= band.tolerance)
                        continue;
                    ++hits;
                    target[j] = std::min(target[j], 0.98 * amplitude * below / f[j]);
                }
            }
            if (hits)
                lower_eased(target, arc, grid, width, 0.0, grad);
            return hits;
        }

        // Failing windows per band of the waveform's spectrum, every band on every axis.
        std::vector<int64_t> failing_windows(const vv3& g, const Shaping& shaping)
        {
            pulseq::Sequence seq;
            seq.set_rasters(1e-6, shaping.dt, 100e-9, shaping.dt);
            pulseq::Block block;
            block.duration = static_cast<double>(g.size()) * shaping.dt;
            int32_t* channel[3] = {&block.gx, &block.gy, &block.gz};
            std::vector<double> wave(g.size());
            for (int a = 0; a < 3; ++a)
            {
                double peak = 0.0;
                for (const v3& sample : g)
                    peak = std::max(peak, std::fabs(sample[a]));
                if (peak == 0.0)
                    continue;
                for (size_t n = 0; n < g.size(); ++n)
                    wave[n] = g[n][a] / peak;
                const int shape = seq.register_raw_shape(wave.data(), static_cast<int>(wave.size()));
                const double row[pulseq::ARB_WIDTH] = {
                    peak, g.front()[a], g.back()[a], static_cast<double>(shape), 0.0, 0.0};
                *channel[a] = seq.register_arbitrary(row);
            }
            if (!block.gx && !block.gy && !block.gz)
                return std::vector<int64_t>(shaping.bands.size(), 0);
            seq.compress_shapes();
            seq.add_block(block);
            std::vector<pulseq::ForbiddenBand> guarded;
            for (const Band& band : shaping.bands)
            {
                pulseq::ForbiddenBand one;
                one.f_min = band.f_min;
                one.f_max = band.f_max;
                one.threshold = band.tolerance > 0.0 ? shaping.spectrum_line : shaping.spectrum_floor;
                one.gradient_limit = band.tolerance > 0.0 ? band.tolerance : 0.0;
                guarded.push_back(one);
            }
            pulseq::ResonanceOptions options;
            options.window = shaping.spectrum_window;
            options.stride = 0.5 * shaping.spectrum_window;
            return pulseq::mech_resonance(seq, guarded, options).band_violations;
        }
    } // namespace

    namespace
    {
        // Arc lengths from the path's start to its end, at least 64 of them.
        std::vector<double> arc_grid(Spline_TrajFunc& path, size_t samples)
        {
            const double p0 = path.getP0();
            const double p1 = path.getP1();
            const size_t points = std::max<size_t>(samples, 64);
            std::vector<double> grid(points);
            for (size_t i = 0; i < points; ++i)
                grid[i] = p0 + (p1 - p0) * static_cast<double>(i) / static_cast<double>(points - 1);
            if (p1 < p0)
                std::reverse(grid.begin(), grid.end());
            return grid;
        }

        // Samples of the past three chronaxies (1 ms under SAFE), the stretch a
        // response is lowered over.
        long nerve_window(const Shaping& shaping)
        {
            if (shaping.model == nullptr)
                return 0;
            const double span = shaping.model->kind == pulseq::PnsModel::Kind::Chronaxie
                ? 3.0 * shaping.model->chronaxie
                : 1e-3;
            return static_cast<long>(std::lround(span / shaping.dt));
        }

        // The swept gradient with its ramps from and to zero, and the arc each sample reaches.
        bool played(Spline_TrajFunc& path, const PathLimit& slew_at, const PathLimit& grad_at,
                    const Shaping& shaping, vv3* g, std::vector<double>* arc)
        {
            Solved solved;
            if (!solve_path(path, slew_at, grad_at, shaping.dt, shaping.oversampling,
                            shaping.start_at_zero ? 0.0 : shaping.max_grad,
                            shaping.end_at_zero ? 0.0 : shaping.max_grad, &solved))
                return false;
            g->clear();
            arc->clear();
            if (shaping.start_at_zero)
            {
                Mag::ramp_front(g, solved.gradient.front(), v3(), slew_at(solved.arc.front()),
                                shaping.dt);
                arc->assign(g->size(), solved.arc.front());
            }
            g->insert(g->end(), solved.gradient.begin(), solved.gradient.end());
            arc->insert(arc->end(), solved.arc.begin(), solved.arc.end());
            if (shaping.end_at_zero)
            {
                vv3 ramp;
                Mag::ramp_back(&ramp, solved.gradient.back(), v3(), slew_at(solved.arc.back()),
                               shaping.dt);
                g->insert(g->end(), ramp.begin(), ramp.end());
                arc->insert(arc->end(), ramp.size(), solved.arc.back());
            }
            return true;
        }
    } // namespace

    namespace
    {
        // The limits along the path a design is solved under, lowered from read to read.
        struct Design
        {
            Spline_TrajFunc& path;
            const Shaping& shaping;
            std::vector<double> grid;
            std::vector<double> slew;
            std::vector<double> grad;
            /** Per band, how far it is widened on each side (Hz); negative while not held. */
            std::vector<double> widen;
            std::vector<double> arc;
            double floor;
            long window;
            long slew_width;
            long band_width;

            Design(Spline_TrajFunc& p, const Shaping& s, size_t samples)
                : path(p),
                  shaping(s),
                  grid(arc_grid(p, samples)),
                  slew(grid.size(), s.max_slew),
                  grad(grid.size(), s.max_grad),
                  widen(s.bands.size(), -1.0),
                  floor(s.slew_floor * s.max_slew),
                  window(nerve_window(s)),
                  slew_width(std::lround(s.slew_ease / s.dt)),
                  band_width(std::lround(s.band_ease / s.dt))
            {
            }

            // Solves under the limits and lowers them, round by round, until
            // neither the nerve response nor a held band lowers them again.
            bool settle(vv3* gradient, int* rounds)
            {
                size_t last_hits = SIZE_MAX;
                for (int round = 1;; ++round)
                {
                    ++*rounds;
                    if (!played(path, PathLimit{grid, slew}, PathLimit{grid, grad}, shaping,
                                gradient, &arc))
                        return false;
                    if (round >= shaping.rounds)
                        return true;
                    const bool lowered = shaping.model != nullptr &&
                        lower_slew_for_nerve(*gradient, arc, grid, shaping, window, slew_width,
                                             floor, &slew);
                    const size_t hits = hold_bands(*gradient);
                    const bool bands_settled = hits == 0 || hits >= last_hits;
                    last_hits = hits;
                    if (!lowered && bands_settled)
                        return true;
                }
            }

            size_t hold_bands(const vv3& gradient)
            {
                return cap_for_bands(gradient, arc, grid, shaping, widen, band_width, &grad);
            }

            // Widens every band `gradient` fails and returns its failing windows.
            int64_t widen_failing(const vv3& gradient)
            {
                const std::vector<int64_t> failing = failing_windows(gradient, shaping);
                int64_t total = 0;
                for (size_t b = 0; b < failing.size(); ++b)
                {
                    if (failing[b] == 0)
                        continue;
                    total += failing[b];
                    widen[b] = widen[b] < 0.0 ? shaping.widen_first : widen[b] + shaping.widen_step;
                }
                return total;
            }
        };
    } // namespace

    bool shape(const vv3& samples, const Shaping& shaping, vv3* gradient, int* rounds)
    {
        Spline_TrajFunc path(samples);
        Design design(path, shaping, samples.size());
        *rounds = 0;
        if (shaping.bands.empty())
            return design.settle(gradient, rounds);
        vv3 best;
        int64_t best_failing = 0;
        for (int read = 0; read < std::max(1, shaping.band_rounds); ++read)
        {
            if (!design.settle(gradient, rounds))
                return false;
            const int64_t failing = design.widen_failing(*gradient);
            if (best.empty() || failing < best_failing ||
                (failing == best_failing && gradient->size() < best.size()))
            {
                best = *gradient;
                best_failing = failing;
            }
            if (failing == 0)
                break;
            design.hold_bands(*gradient);
        }
        *gradient = best;
        return true;
    }

} // namespace shaped
