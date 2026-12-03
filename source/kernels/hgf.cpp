// +=== CLAUDE ADDED (begin): 18 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   Implements HGF::compute_hess():
//       grad grad G = e^{-jkR}/(4 pi) [ (3 + 3jkR - k^2 R^2)/R^5 R R^T - (1 + jkR)/R^3 I ],
//   with R = r_obs - r_src. Used by SrcQuadrature when Hessian shape terms are requested (shape
//   derivative of the field projector).
//
// ADDED / CHANGED LINES
//   L82-L112     added    implementation of HGF::compute_hess()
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
* Scalar Green's function kernels for homogeneous, linear, and isotropic materials.
*/

#include "kernels/hgf.hpp"

#include <cassert>
#include <limits>
#include <cmath>

#include "types.hpp"
#include "constants.hpp"


namespace bem
{

EigRowVec<Complex> HGF::compute(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigRowVec<Float> r = (r_src.colwise() - r_obs).colwise().norm();
    assert(r.array().all() > 0 && "HGF::compute(): Distance must be greater than 0.");
    return Eigen::exp(-J * k * r.array()) / r.array() / four_pi;
}


EigMatNX<Complex, 3> HGF::compute_grad(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigMatNX<Float, 3> r_diff = -(r_src.colwise() - r_obs);
    EigRowVec<Float> r = r_diff.colwise().norm();
    assert(r.array().all() > 0 && "HGF::compute_grad(): Distance must be greater than 0.");

    const EigRowVec<Complex> jkr = J * k * r.array();
    const EigRowVec<Complex> scalar_term = -Eigen::exp(-jkr.array()) * (one + jkr.array()) /
        (r.array() * r.array() * r.array()) / four_pi;

    return r_diff.array().rowwise() * scalar_term.array();
}


// +=== CLAUDE ADDED (begin): 31 lines, not in main @ e0f667c =====================================+
EigMatNX<Complex, 6> HGF::compute_hess(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigMatNX<Float, 3> r_diff = -(r_src.colwise() - r_obs);
    EigRowVec<Float> r = r_diff.colwise().norm();
    assert(r.array().all() > 0 && "HGF::compute_hess(): Distance must be greater than 0.");

    const EigRowVec<Complex> jkr = J * k * r.array();
    const EigRowVec<Float> r_sq = r.array() * r.array();
    const EigRowVec<Complex> e = Eigen::exp(-jkr.array()) / four_pi;

    // coefficients of R R^T and of the identity
    const EigRowVec<Complex> c_rr = e.array() * (3.0 + 3.0 * jkr.array() + jkr.array() * jkr.array()) /
        (r_sq.array() * r_sq.array() * r.array());
    const EigRowVec<Complex> c_id = -e.array() * (one + jkr.array()) / (r_sq.array() * r.array());

    EigMatNX<Complex, 6> hess (6, r.cols());
    hess.row(0) = c_rr.array() * r_diff.row(0).array() * r_diff.row(0).array() + c_id.array();
    hess.row(1) = c_rr.array() * r_diff.row(0).array() * r_diff.row(1).array();
    hess.row(2) = c_rr.array() * r_diff.row(0).array() * r_diff.row(2).array();
    hess.row(3) = c_rr.array() * r_diff.row(1).array() * r_diff.row(1).array() + c_id.array();
    hess.row(4) = c_rr.array() * r_diff.row(1).array() * r_diff.row(2).array();
    hess.row(5) = c_rr.array() * r_diff.row(2).array() * r_diff.row(2).array() + c_id.array();

    return hess;
}


// +=== CLAUDE ADDED (end) ========================================================================+
EigRowVec<Complex> SingularitySubtractedHGF::compute(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigRowVec<Float> r = (r_src.colwise() - r_obs).colwise().norm();
    assert(r.array().all() > 0 && "SingularitySubtractedHGF::compute(): Distance must be greater than 0.");
    return (Eigen::exp(-J * k * r.array()) - one) / r.array() / four_pi;
}


EigMatNX<Complex, 3> SingularitySubtractedHGF::compute_grad(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigMatNX<Float, 3> r_diff = -(r_src.colwise() - r_obs);
    EigRowVec<Float> r = r_diff.colwise().norm();
    assert(r.array().all() > 0 && "SingularitySubtractedHGF::compute_grad(): Distance must be greater than 0.");

    const EigRowVec<Complex> jkr = J * k * r.array();
    const EigRowVec<Float> r_sq = r.array() * r.array();
    const EigRowVec<Float> r_cu = r_sq.array() * r.array();

    EigRowVec<Complex> scalar_term = -(
        Eigen::exp(-jkr.array()) * (one + jkr.array()) - (one + half * k * k * r_sq.array())
        ) / r_cu.array() / four_pi;

    return r_diff.array().rowwise() * scalar_term.array();
}


EigRowVec<Complex> SingularitySubtractedTaylorHGF::compute(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigRowVec<Float> r = (r_src.colwise() - r_obs).colwise().norm();

    if (std::real(k) == 0.0)
        return EigRowVec<Complex>::Zero(1, r.cols());

    const Float tol = KERNEL_DEFAULT_TOL;
    const Complex jk = J * k;
    const EigRowVec<Complex> jkr = jk * r;

    EigRowVec<Complex> multiplier = EigRowVec<Complex>::Constant(1, r.cols(), -jk);
    EigRowVec<Complex> val = multiplier;

    for (uint32_t jj = 2; true; jj++)
    {
        multiplier.array() *= -jkr.array() / (Float)jj;
        val += multiplier;
        if ((multiplier.cwiseAbs2().array() <= tol * tol * val.cwiseAbs2().array()).all())
            break;
    }
    val.array() /= four_pi;

    return val;
}


EigMatNX<Complex, 3> SingularitySubtractedTaylorHGF::compute_grad(
    ConstEigRef<EigColVecN<Float, 3>> r_obs,
    ConstEigRef<EigMatNX<Float, 3>> r_src,
    const Complex k
    ) const
{
    EigMatNX<Float, 3> r_diff = -(r_src.colwise() - r_obs);
    EigRowVec<Float> r = r_diff.colwise().norm();

    if (std::real(k) == 0.0)
        return EigMatNX<Complex, 3>::Zero(3, r.cols());

    const Float tol = KERNEL_DEFAULT_TOL;
    const Complex jk = J * k;
    const Complex jkc = jk * k * k;
    const EigRowVec<Complex> jkr = jk * r;

    EigRowVec<Complex> multiplier = jkc * (one + jkr.array()) / (Float)6.0;
    EigRowVec<Complex> scalar_term = -jkc / two + multiplier.array();
    for (uint32_t jj = 4; true; jj++)
    {
        multiplier.array() *= -jkr.array() / (Float)jj;
        scalar_term += multiplier;
        if ((multiplier.cwiseAbs2().array() <= tol * tol * scalar_term.cwiseAbs2().array()).all())
            break;
    }
    scalar_term *= -1.0 / four_pi;

    return r_diff.array().rowwise() * scalar_term.array();
}

}
