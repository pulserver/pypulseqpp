// A nerve model as the Python layer packs it: kind, SAFE rows, chronaxie row.

#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulseq/pns.hpp"

namespace pypulseqpp_bindings
{

    /** SAFE rows are (a1, a2, a3, tau1, tau2, tau3, stim_limit, g_scale) per axis; the
     *  chronaxie row is (chronaxie, rheobase x y z, alpha x y z). */
    inline pulseq::PnsModel pns_model(const std::string& kind,
                                      const std::vector<std::array<double, 8>>& safe,
                                      const std::array<double, 7>& chronaxie)
    {
        pulseq::PnsModel model;
        if (kind == "safe")
        {
            if (safe.size() != 3)
                throw std::invalid_argument("a SAFE model has one coefficient set per axis");
            model.kind = pulseq::PnsModel::Kind::Safe;
            for (size_t axis = 0; axis < 3; ++axis)
            {
                const std::array<double, 8>& c = safe[axis];
                pulseq::SafeAxis& into = model.safe[axis];
                for (int stage = 0; stage < 3; ++stage)
                {
                    into.a[stage] = c[static_cast<size_t>(stage)];
                    into.tau_ms[stage] = c[static_cast<size_t>(3 + stage)];
                }
                into.stim_limit = c[6];
                into.g_scale = c[7];
            }
        }
        else if (kind == "chronaxie")
        {
            model.kind = pulseq::PnsModel::Kind::Chronaxie;
            model.chronaxie = chronaxie[0];
            for (size_t axis = 0; axis < 3; ++axis)
            {
                model.rheobase[axis] = chronaxie[1 + axis];
                model.alpha[axis] = chronaxie[4 + axis];
            }
        }
        else
        {
            throw std::invalid_argument("kind is 'safe' or 'chronaxie'");
        }
        return model;
    }

} // namespace pypulseqpp_bindings
