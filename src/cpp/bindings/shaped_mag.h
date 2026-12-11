// Time-optimal gradient along a sampled k-space path under slew and
// amplitude limits that vary along the path.
//
// The backward-forward sweep of MRArbGrad's Mag solver (external/MRArbGrad,
// MIT, Copyright 2026 Rui Luo; see external/NOTICE.md), with its two scalar
// limits read instead at the path parameter each step reaches.

#pragma once

#include <vector>

#include "mag/Mag.h"
#include "pulseq/pns.hpp"

namespace shaped
{

    /** A limit along the path: values at increasing arc lengths, linear between them, held past the ends. */
    struct PathLimit
    {
        std::vector<double> at;
        std::vector<double> value;
        double operator()(double p) const;
    };

    struct Solved
    {
        /** One sample per raster interval, in the path's unit per second. */
        vv3 gradient;
        /** Arc length reached at each gradient sample's end. */
        std::vector<double> arc;
    };

    /**
     * Solve the sweep over the cubic spline through `samples`, parameterised
     * by arc length. Each step's slew bound is `slew(p)` and its amplitude
     * bound `grad(p)`, beside the curvature bound sqrt(slew(p) R(p)).
     * Returns false when the sweep fails.
     */
    bool solve(
        const vv3& samples,
        const PathLimit& slew,
        const PathLimit& grad,
        double dt,
        long oversampling,
        double g0,
        double g1,
        Solved* out);

    /** A forbidden band: frequencies in Hz, tolerance as a gradient amplitude in the path's unit per second. */
    struct Band
    {
        double f_min;
        double f_max;
        double tolerance;
    };

    struct Shaping
    {
        double max_slew;
        double max_grad;
        double dt;
        long oversampling = 8;
        bool start_at_zero = true;
        bool end_at_zero = true;
        /** Nerve model the waveform is held under, at `pns_target` of its threshold; none when null. */
        const pulseq::PnsModel* model = nullptr;
        double pns_target = 1.0;
        /** Hz per tesla, to read the path's unit per second as a gradient. */
        double gamma = 42.576e6;
        std::vector<Band> bands;
        /** Window (s) the waveform's spectrum is read over, on every axis. */
        double spectrum_window = 20e-3;
        /** Line amplitude (path unit per second) a band with no tolerance may not exceed. */
        double spectrum_floor = 0.0;
        /** Line amplitude a band with a tolerance must hold before its tolerance applies. */
        double spectrum_line = 0.0;
        /** Half-width (Hz) a failing band is first widened by, and then added each read. */
        double widen_first = 50.0;
        double widen_step = 25.0;
        /** Spectrum reads before the design with the fewest failing windows is kept. */
        int band_rounds = 12;
        /** Slew is never lowered below this fraction of `max_slew`. */
        double slew_floor = 0.25;
        /** Spans (s) a lowered slew limit and a band's amplitude cap are eased over. */
        double slew_ease = 0.2e-3;
        double band_ease = 2e-3;
        /** Solves per spectrum read. */
        int rounds = 8;
    };

    /**
     * Time-optimal gradient along the path whose slew is lowered locally
     * where the waveform's nerve response passes the target, over the three
     * chronaxies before it, and which is held out of every band its spectrum
     * fails.
     *
     * The spectrum is read as `pulseq::mech_resonance` reads a sequence,
     * every band guarding every axis. A band it fails caps the amplitude
     * where the rotation frequency |g x g'| / (2 pi |g|^2) of a gradient above
     * the band's tolerance falls in the band, widened on both sides by
     * `widen_first`, then `widen_step` more after each read the band still
     * fails. Lowered limits are carried from round to round, and each is eased
     * by a running minimum and a running mean over `slew_ease` or `band_ease`,
     * so the envelope bends rather than steps. Ramps from and to zero are included.
     * Returns the passing design, or the one with the fewest failing windows
     * (then the shortest) after `band_rounds` reads.
     */
    bool shape(const vv3& samples, const Shaping& shaping, vv3* gradient, int* rounds);

} // namespace shaped
