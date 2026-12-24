/*
 * MIT License
 *
 * Copyright (c) 2021 CSCS, ETH Zurich
 *               2021 University of Basel
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*! @file
 * @brief Artifical viscosity switches
 *
 * @author Ruben Cabezon <ruben.cabezon@unibas.ch>
 */

#pragma once

#include "cstone/traversal/ijloop/ijloop.hpp"

#include "sph/table_lookup.hpp"

namespace sph
{
// TODO (comoving): check again if everything here is consistent with the comoving propagator, in particular the divv and graddivv terms.
template<class T, class Tc>
struct AVswitchesInteraction
{
    const T* wh;
    Tc       K;

    template<class ParticleData>
    constexpr auto operator()(const ParticleData& iData, const ParticleData& jData, cstone::Vec3<Tc> const& r_ij,
                              T r2) const
    {
        const auto [i, iPos, hi, xmi, kxi, divv_i, alpha_i, vxi, vyi, vzi, ci, c11i, c12i, c13i, c22i, c23i, c33i] =
            iData;
        const auto [j, jPos, hj, xmj, kxj, divv_j, alpha_j, vxj, vyj, vzj, cj, c11j, c12j, c13j, c22j, c23j, c33j] =
            jData;

        T rx = r_ij[0];
        T ry = r_ij[1];
        T rz = r_ij[2];

        auto hiInv  = T(1) / hi;
        auto hiInv3 = hiInv * hiInv * hiInv;

        T dist = std::sqrt(r2);

        T vx_ij = vxi - vxj;
        T vy_ij = vyi - vyj;
        T vz_ij = vzi - vzj;

        T rv           = rx * vx_ij + ry * vy_ij + rz * vz_ij;
        T vijsignal_ij = 0.0;
        // TODO (comoving): ci and cj are assumed (and currently are) the physical sound speeds,
        // measured the gas at rest (roughly speaking). We then add the approaching velocity to 
        // get the total signal velocity relative to the Hubble flow, since we use the 
        // peculiar velocity in the calculation of rv. 
        if (rv < T(0)) { vijsignal_ij = ci + cj - T(3) * rv / dist; }

        T v1 = dist * hiInv;
        T Wi = K * hiInv3 * lt::lookup(wh, v1);

        T termA1 = -(c11i * rx + c12i * ry + c13i * rz) * Wi;
        T termA2 = -(c12i * rx + c22i * ry + c23i * rz) * Wi;
        T termA3 = -(c13i * rx + c23i * ry + c33i * rz) * Wi;

        T volj   = xmj / kxj;
        T factor = volj * (divv_i - divv_j);

        T graddivv_x = factor * termA1;
        T graddivv_y = factor * termA2;
        T graddivv_z = factor * termA3;
        // TODO (comoving): the divv_i and divv_j are the comoving peculiar velocity divergence: it must be noted that
        // including the Hubble flow term here would give no contribution since it is uniform and the difference 
        // divv_i - divv_j would cancel it out.  
        return std::make_tuple(graddivv_x, graddivv_y, graddivv_z, cstone::ijloop::reduction::max(vijsignal_ij));
    }
};

/*! @brief Per-particle update of the artificial viscosity coefficient alpha
 *
 * hubbleDivv and hScale members default to the identity and are only set by the comoving propagator, where lengths are
 * comoving (h = h_phys / a) and divv is the comoving gradient of the peculiar velocity (divv = a * div_r(v_pec)):
 *
 * - hubbleDivv is added to divv_i to obtain a times the total physical divergence, Hubble flow included,
 *   a * (div_r(v_pec) + 3*H) = divv_i + 3*adot. Both the shock trigger and the h*|divv| limiter need the total one:
 *   it is the physical convergence of the flow that compresses the gas, and the expansion opposes it. The term
 *   h^2*|grad(divv)| needs no correction: a uniform offset has no gradient (and graddivv is built from the
 *   difference divv_i - divv_j anyway), and the powers of a cancel against those of h.
 * - hScale converts the smoothing length in the decay time scale h / (decay_constant * vsig) into a physical
 *   length, since vsig is a physical velocity and dt a physical time step.
 */
template<class T, class Tc>
struct AVswitchesPostamble
{
    T  alphamin, alphamax, decay_constant;
    Tc dt;
    T  hubbleDivv{0};
    T  hScale{1};

    template<class ParticleData, class Result>
    constexpr auto operator()(const ParticleData& iData, const Result& result) const
    {
        auto [i, iPos, hi, xmi, kxi, divv_i, alpha_i, vxi, vyi, vzi, ci, c11i, c12i, c13i, c22i, c23i, c33i] = iData;
        auto [graddivv_x, graddivv_y, graddivv_z, vijsignalr_i]                                              = result;
        T vijsignal_i = std::max(vijsignalr_i, T(1e-40));

        T graddivv = std::sqrt(graddivv_x * graddivv_x + graddivv_y * graddivv_y + graddivv_z * graddivv_z);
        // TODO (comoving): this is a·∇_r·v_pec + a·3H
        T divvTot  = divv_i + hubbleDivv;

        T alphaloc = 0;
        if (divvTot < T(0))
        {
            T a_const = hi * hi * graddivv;
            // TODO (comoving): note that the expansion factor in hi cancels against the one in divvTot, 
            // so the result is the same as in physical coordinates. The same applies to a_const. 
            // So alphaloc is computed in the physical frame taking into account the peculiar velocity divergence 
            // and the Hubble flow.
            alphaloc  = alphamax * a_const / (a_const + hi * std::abs(divvTot) + T(0.05) * ci);
        }

        if (alphaloc >= alpha_i) { alpha_i = alphaloc; }
        else
        {
            T decay    = hScale * hi / (decay_constant * vijsignal_i);
            T alphadot = 0.0;
            if (alphaloc >= alphamin) { alphadot = (alphaloc - alpha_i) / decay; }
            else { alphadot = (alphamin - alpha_i) / decay; }
            alpha_i += alphadot * dt;
        }

        return std::make_tuple(alpha_i);
    }
};

template<class Neighborhood, class Tc, class T>
void AVswitchesIjLoop(Neighborhood const& neighborhood, Tc K, Tc dt, T alphamin, T alphamax, T decay_constant,
                      const T* xm, const T* kx, const T* divv, const T* alpha, const T* vx, const T* vy, const T* vz,
                      const T* c, const T* c11, const T* c12, const T* c13, const T* c22, const T* c23, const T* c33,
                      const T* wh, T* alpha_out, T hubbleDivv = 0, T hScale = 1)
{
    neighborhood.ijLoop(std::make_tuple(xm, kx, divv, alpha, vx, vy, vz, c, c11, c12, c13, c22, c23, c33),
                        std::make_tuple(alpha_out), AVswitchesInteraction<T, Tc>{wh, K},
                        AVswitchesPostamble<T, Tc>{alphamin, alphamax, decay_constant, dt, hubbleDivv, hScale});
}

} // namespace sph
