// +=== CLAUDE ADDED (begin): 26 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   SrcStrategic::integrate() forwards the shape-derivative flags to whichever integrator it selects
//   (line integration, singularity subtraction, or plain quadrature). The selection logic itself is
//   unchanged.
//
// ADDED / CHANGED LINES
//   L64-L66      changed  signature extended with optional argument(s): shape_grad_terms,
//                         shape_hess_terms  [replaces original L33]
//   L97-L99      changed  call to src_line_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L60]
//   L106-L108    changed  call to src_sthgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L63]
//   L115-L117    changed  call to src_shgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L66]
//   L124-L126    changed  call to src_hgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L69]
// ===============================================================================================

// +=== CLAUDE ADDED (end) ========================================================================+
// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file
* Strategic auto-integration over the source triangle for RWG-based BEM operators.
*/

#include "rwg/integrators/src/strategic.hpp"

#include "types.hpp"
#include "constants.hpp"
#include "geometry/primitives/triangle.hpp"


namespace bem::rwg
{

SrcResult SrcStrategic::integrate(
    const Complex k,
    const Triangle<2>& src_tri,
    ConstEigRef<EigMatNX<Float, 3>> r_obs,
    const bool g_terms,
    // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 33: =================+
    // |   original L33: const bool grad_g_terms
    // +--- CLAUDE CHANGED: new code follows ------------------------------------------------------+
    const bool grad_g_terms,
    const bool shape_grad_terms,
    const bool shape_hess_terms
    // +=== CLAUDE CHANGED (end) ==================================================================+
    )
{

    EigColVecN<Float, 3> src_tri_centroid = EigColVecN<Float, 3>::Zero(3, 1);
    src_tri_centroid.topRows(2) = src_tri.centroid();
    EigRowVec<Float> r_obs_dist = (r_obs.colwise() - src_tri_centroid).colwise().norm();

    Float min_dist = r_obs_dist.minCoeff();
    Float longest_edge_wvl = src_tri.longest_edge_length() * std::real(k) / two_pi;

    Float skin_depth = -one / std::imag(k);
    if (std::isfinite(skin_depth) && settings_.threshold_skin_depths > float_eps)
        if (min_dist > std::max(settings_.threshold_skin_depths * skin_depth, 2 * src_tri.longest_edge_length()))
            return src_hgf_.zeros(k, src_tri, r_obs);

    Float threshold_dist = settings_.threshold_dist_singularity < 0 ?
        src_tri.longest_edge_length() * 5 : settings_.threshold_dist_singularity;

    Float threshold_line_int = settings_.threshold_length_line_int < 0 ?
        one : settings_.threshold_length_line_int;

    bool line_integration = threshold_line_int >= 0 && longest_edge_wvl >= threshold_line_int;
    bool singularity_subtraction = min_dist <= threshold_dist;
    bool singularity_separation = false;

    if (line_integration)
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 60: =============+
        // |   original L60: return src_line_.integrate(k, src_tri, r_obs, g_terms, grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return src_line_.integrate(
            k, src_tri, r_obs, g_terms, grad_g_terms, shape_grad_terms, shape_hess_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

    else if (singularity_subtraction)
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 63: =============+
        // |   original L63: return src_sthgf_.integrate(k, src_tri, r_obs, g_terms, grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return src_sthgf_.integrate(
            k, src_tri, r_obs, g_terms, grad_g_terms, shape_grad_terms, shape_hess_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

    else if (singularity_separation)
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 66: =============+
        // |   original L66: return src_shgf_.integrate(k, src_tri, r_obs, g_terms, grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return src_shgf_.integrate(
            k, src_tri, r_obs, g_terms, grad_g_terms, shape_grad_terms, shape_hess_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

    else
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 69: =============+
        // |   original L69: return src_hgf_.integrate(k, src_tri, r_obs, g_terms, grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return src_hgf_.integrate(
            k, src_tri, r_obs, g_terms, grad_g_terms, shape_grad_terms, shape_hess_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

};

}

