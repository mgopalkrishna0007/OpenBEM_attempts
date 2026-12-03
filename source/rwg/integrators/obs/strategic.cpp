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
//   ObsStrategic::integrate() forwards shape_terms to the selected observation integrator. The choice
//   between singularity subtraction and plain quadrature is unchanged, so the derivative uses the same
//   integration strategy as the operator itself.
//
// ADDED / CHANGED LINES
//   L67-L68      changed  signature extended with optional argument(s): shape_terms  [replaces
//                         original L36]
//   L102         changed  call to line_.integrate() now forwards shape_terms  [replaces original
//                         L66]
//   L110-L112    changed  call to sthgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L70]
//   L119-L121    changed  call to shgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L73]
//   L128-L130    changed  call to hgf_.integrate() now forwards the shape-derivative flag(s)
//                         [replaces original L76]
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
* Strategic auto-integration over the observation and source triangles for RWG-based BEM operators.
*/

#include "rwg/integrators/obs/strategic.hpp"

#include "types.hpp"
#include "constants.hpp"
#include "geometry/primitives/triangle.hpp"
#include "geometry/operations.hpp"


namespace bem::rwg
{

ObsResult ObsStrategic::integrate(
    const Complex k,
    const Triangle<3>& obs_tri,
    const Triangle<2>& src_tri,
    const bool g_term,
    const bool rs_g_terms,
    const bool grad_g_terms,
    // +=== CLAUDE CHANGED (begin): 2 lines below replace main @ e0f667c line 36: =================+
    // |   original L36: const bool rot_grad_g_terms
    // +--- CLAUDE CHANGED: new code follows ------------------------------------------------------+
    const bool rot_grad_g_terms,
    const bool shape_terms
    // +=== CLAUDE CHANGED (end) ==================================================================+
    )
{

    Float dist = (obs_tri.centroid() - src_tri.to_3d().centroid()).norm();
    Float longest_edge_wvl = src_tri.longest_edge_length() * std::real(k) / two_pi;

    Float skin_depth = -one / std::imag(k);
    if (std::isfinite(skin_depth) && settings_.threshold_skin_depths > float_eps)
        if (dist > std::max(settings_.threshold_skin_depths * skin_depth, 2 * src_tri.longest_edge_length()))
            return ObsResult();

    Float threshold_dist = settings_.threshold_dist_singularity < 0 ?
        src_tri.longest_edge_length() * 2 : settings_.threshold_dist_singularity;

    Float threshold_line_int = settings_.threshold_length_line_int < 0 ?
        one : settings_.threshold_length_line_int;

    bool line_integration = threshold_line_int >= 0 &&
        longest_edge_wvl >= threshold_line_int;

    bool singularity_subtraction = (
        GeometryOps<3>::common_vertices(obs_tri, src_tri.to_3d()) > 0 ||
        dist <= threshold_dist
        );

    bool singularity_separation = false;

    if (line_integration)
        return line_.integrate(
            // +=== CLAUDE CHANGED (begin): 1 line below replaces main @ e0f667c line 66: ==========+
            // |   original L66: k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms
            // +--- CLAUDE CHANGED: new code follows ----------------------------------------------+
            k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms, shape_terms
            // +=== CLAUDE CHANGED (end) ==========================================================+
            );

    else if (singularity_subtraction)
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 70: =============+
        // |   original L70: return sthgf_.integrate(k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return sthgf_.integrate(
            k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms, shape_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

    else if (singularity_separation)
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 73: =============+
        // |   original L73: return shgf_.integrate(k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return shgf_.integrate(
            k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms, shape_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

    else
        // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 76: =============+
        // |   original L76: return hgf_.integrate(k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms);
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        return hgf_.integrate(
            k, obs_tri, src_tri, g_term, rs_g_terms, grad_g_terms, rot_grad_g_terms, shape_terms
            );
        // +=== CLAUDE CHANGED (end) ==============================================================+

};

}

