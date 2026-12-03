// +=== CLAUDE ADDED (begin): 22 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   SrcQuadrature computes the new moments by Gauss quadrature on the source triangle: the kernel's
//   compute_grad() (and compute_hess()) at the quadrature points is weighted by x', y', x'^2, x'y',
//   y'^2 (and 1, x', y' for the Hessian). When this SrcQuadrature is the remainder integrator inside
//   SrcSingularity, its kernel is the singularity-subtracted kernel, so these are the smooth remainders
//   that complement the closed-form singular parts.
//
// ADDED / CHANGED LINES
//   L59-L61      changed  signature extended with optional argument(s): shape_grad_terms,
//                         shape_hess_terms  [replaces original L32]
//   L111-L150    added    quadrature of the new moments: rs_grad_g, rsrs_grad_g (kernel
//                         compute_grad) and hess_g, rs_hess_g (kernel compute_hess)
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
* Quadrature over the source triangle for RWG-based BEM operators.
*/

#include "rwg/integrators/src/quadrature.hpp"

#include "types.hpp"
#include "geometry/primitives/triangle.hpp"


namespace bem::rwg
{

SrcResult SrcQuadrature::integrate(
    const Complex k,
    const Triangle<2>& src_tri,
    ConstEigRef<EigMatNX<Float, 3>> r_obs,
    const bool g_terms,
    // +=== CLAUDE CHANGED (begin): 3 lines below replace main @ e0f667c line 32: =================+
    // |   original L32: const bool grad_g_terms
    // +--- CLAUDE CHANGED: new code follows ------------------------------------------------------+
    const bool grad_g_terms,
    const bool shape_grad_terms,
    const bool shape_hess_terms
    // +=== CLAUDE CHANGED (end) ==================================================================+
    )
{

    // Lambda used for iterative or adaptive numerical integration
    auto eval = [&](ConstEigRef<EigMatNX<Float, 2>> r_src) -> EigRowVec<Complex>
    {
        EigMatNX<Float, 3> r_src_3d = EigMatNX<Float, 3>::Zero(3, r_src.cols());
        r_src_3d.topRows(2) = r_src;
        return kernel_->compute(r_obs.rowwise().mean(), r_src_3d, k);
    };

    // Get the quadrature points and weights
    QuadratureData<2> qd = tri_quad_->compute(src_tri, eval);

    EigMatNX<Float, 3> points_3d = EigMatNX<Float, 3>::Zero(3, qd.points.cols());
    points_3d.topRows(2) = qd.points;

    // Assemble the integration results
    SrcResult result;

    if (g_terms)
    {
        result.g.setZero(1, r_obs.cols());
        result.rs_g.setZero(2, r_obs.cols());

        for (std::size_t ro = 0; ro < r_obs.cols(); ++ro)
        {
            EigRowVec<Complex> gw = kernel_->compute(
                r_obs.col(ro), points_3d, k
                ).array() * qd.weights.array();
            result.g[ro] = gw.array().sum();
            result.rs_g.col(ro) = qd.points * gw.transpose();
        }
    }

    if (grad_g_terms)
    {
        result.grad_g.setZero(3, r_obs.cols());

        for (std::size_t ro = 0; ro < r_obs.cols(); ++ro)
        {
            result.grad_g.col(ro) = kernel_->compute_grad(
                r_obs.col(ro), points_3d, k
                ) * qd.weights.transpose();
        }
    }

    // +=== CLAUDE ADDED (begin): 40 lines, not in main @ e0f667c =================================+
    if (shape_grad_terms || shape_hess_terms)
    {
        // Quadrature weights multiplied by the source-coordinate monomials x', y', x'^2, x'y', y'^2
        const EigRowVec<Float> wx = qd.weights.array() * qd.points.row(0).array();
        const EigRowVec<Float> wy = qd.weights.array() * qd.points.row(1).array();
        const EigRowVec<Float> wxx = wx.array() * qd.points.row(0).array();
        const EigRowVec<Float> wxy = wx.array() * qd.points.row(1).array();
        const EigRowVec<Float> wyy = wy.array() * qd.points.row(1).array();

        if (shape_grad_terms)
        {
            result.rs_grad_g.setZero(6, r_obs.cols());
            result.rsrs_grad_g.setZero(9, r_obs.cols());

            for (std::size_t ro = 0; ro < r_obs.cols(); ++ro)
            {
                const EigMatNX<Complex, 3> grad = kernel_->compute_grad(r_obs.col(ro), points_3d, k);
                result.rs_grad_g.col(ro).segment<3>(0) = grad * wx.transpose();
                result.rs_grad_g.col(ro).segment<3>(3) = grad * wy.transpose();
                result.rsrs_grad_g.col(ro).segment<3>(0) = grad * wxx.transpose();
                result.rsrs_grad_g.col(ro).segment<3>(3) = grad * wxy.transpose();
                result.rsrs_grad_g.col(ro).segment<3>(6) = grad * wyy.transpose();
            }
        }

        if (shape_hess_terms)
        {
            result.hess_g.setZero(6, r_obs.cols());
            result.rs_hess_g.setZero(12, r_obs.cols());

            for (std::size_t ro = 0; ro < r_obs.cols(); ++ro)
            {
                const EigMatNX<Complex, 6> hess = kernel_->compute_hess(r_obs.col(ro), points_3d, k);
                result.hess_g.col(ro) = hess * qd.weights.transpose();
                result.rs_hess_g.col(ro).segment<6>(0) = hess * wx.transpose();
                result.rs_hess_g.col(ro).segment<6>(6) = hess * wy.transpose();
            }
        }
    }

    // +=== CLAUDE ADDED (end) ====================================================================+
    return result;

};

}

