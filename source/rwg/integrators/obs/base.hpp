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
//   OBSERVATION-TRIANGLE MOMENTS OF grad G.
//   New member ObsResult::grad_g_shape (3 x 60): entry (c, 6a + b) is
//       int_obs m_a(r) int_src n_b(r') d_c G dS' dS,
//   with observation monomials m = (1, x, y, z, x^2, xy, xz, y^2, yz, z^2) and source monomials
//   n = (1, x', y', x'^2, x'y', y'^2), in the source triangle's local frame. Together with the
//   existing rs_g (bilinear moments of G) this contains every integral the derivative of the L
//   operator needs. ObsIntegratorBase::integrate() gets the optional flag shape_terms (default
//   false). The member is an empty dynamic matrix unless requested, so it costs nothing otherwise.
//
// ADDED / CHANGED LINES
//   L74-L87      added    member ObsResult::grad_g_shape (3 x 60 moments of grad G) with
//                         documentation
//   L109-L110    added    documentation of new argument(s) shape_terms
//   L149-L150    changed  signature extended with optional argument(s): shape_terms  [replaces
//                         original L98]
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
* Base class for integration over the observation triangle for RWG-based BEM operators.
*/

#ifndef BEM_RWG_OPINT_OBS_BASE_H
#define BEM_RWG_OPINT_OBS_BASE_H

#include <memory>
#include <stdexcept>

#include "types.hpp"
#include "geometry/primitives/triangle.hpp"


namespace bem::rwg
{

/**
* \addtogroup rwgopintobs
* @{
*/

/**
* @brief Data structure to hold the results of integration over the observation triangle.
*/
struct ObsResult
{
    Complex g = 0;
    EigRowVecN<Complex, 12> rs_g = EigRowVecN<Complex, 12>::Zero();
    EigRowVecN<Complex, 9> grad_g = EigRowVecN<Complex, 9>::Zero();
    EigRowVecN<Complex, 15> rot_grad_g = EigRowVecN<Complex, 15>::Zero();
    // +=== CLAUDE ADDED (begin): 14 lines, not in main @ e0f667c =================================+

    /**
    * @brief Moments of the kernel gradient for shape derivatives (empty unless requested).
    * @details
    * A 3 x 60 matrix with entries
    * \f[
    * \int_{\mathrm{obs\_tri}} d\mathcal{S}\,m_a(\vec{r})
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,n_b(\vec{r}\,')\,\partial_c G(k, \vec{r}, \vec{r}\,')
    * \f]
    * at row \f$ c \f$ and column \f$ 6a + b \f$, where \f$ m_a \f$ runs over the observation
    * monomials \f$ (1, x, y, z, x^2, xy, xz, y^2, yz, z^2) \f$ and \f$ n_b \f$ over the source monomials
    * \f$ (1, x', y', x'^2, x'y', y'^2) \f$, in the local coordinate system of the source triangle.
    */
    EigMat<Complex> grad_g_shape;
    // +=== CLAUDE ADDED (end) ====================================================================+
};


/**
* @brief Base class for integration over the observation triangle for RWG-based BEM operators.
*/
class ObsIntegratorBase
{
public:

    /**
    * @brief Computes the integral over the observation triangle.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_tri - Observation triangle in the local coordinate system of `src_tri`.
    * @param[in] src_tri - Source triangle in 2D space.
    * @param[in] g_term - Whether to compute the scalar kernel term (optional).
    * @param[in] rs_g_terms - Whether to compute the vector kernel termss (optional).
    * @param[in] grad_g_terms - Whether to compute the gradient kernel terms (optional).
    * @param[in] rot_grad_g_terms - Whether to compute the rotated gradient kernel terms (optional).
    // +=== CLAUDE ADDED (begin): 2 lines, not in main @ e0f667c ==================================+
    * @param[in] shape_terms - Whether to compute the kernel-gradient moments needed for shape
    * derivatives, `ObsResult::grad_g_shape` (optional).
    // +=== CLAUDE ADDED (end) ====================================================================+
    * @return Integration result.
    * @details
    * If `g_term` is true, computes
    * \f[
    * \int_{\mathrm{obs\_tri}} d\mathcal{S}\,
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')
    * \f]
    * for the scalar kernel \f$ G(k, \vec{r}, \vec{r}\,') \f$.
    * If `rs_g_terms` is true, computes terms related to
    * \f[
    * \int_{\mathrm{obs\_tri}} d\mathcal{S}\,\vec{r}\cdot
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,\vec{r}\,'\,G(k, \vec{r}, \vec{r}\,')
    * \f]
    * for the scalar kernel \f$ G(k, \vec{r}, \vec{r}\,') \f$.
    * If `grad_g_terms` is true, computes terms related to
    * \f[
    * \int_{\mathrm{obs\_tri}} d\mathcal{S}\,\vec{r}\cdot
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,\nabla G(k, \vec{r}, \vec{r}\,')\times\vec{r}\,'
    * \f]
    * for the scalar kernel \f$ G(k, \vec{r}, \vec{r}\,') \f$.
    * If `rot_grad_g_terms` is true, computes terms related to
    * \f[
    * \int_{\mathrm{obs\_tri}} d\mathcal{S}\,\hat{n}\times\vec{r}\cdot
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,\nabla G(k, \vec{r}, \vec{r}\,')\times\vec{r}\,'
    * \f]
    * for the scalar kernel \f$ G(k, \vec{r}, \vec{r}\,') \f$.
    */
    virtual ObsResult integrate(
        const Complex k,
        const Triangle<3>& obs_tri,
        const Triangle<2>& src_tri,
        const bool g_term = true,
        const bool rs_g_terms = true,
        const bool grad_g_terms = true,
        // +=== CLAUDE CHANGED (begin): 2 lines below replace main @ e0f667c line 98: =============+
        // |   original L98: const bool rot_grad_g_terms = true
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        const bool rot_grad_g_terms = true,
        const bool shape_terms = false
        // +=== CLAUDE CHANGED (end) ==============================================================+
        ) = 0;


    /**
    * @brief Returns a unique pointer to a newly constructed object of the derived type.
    * @return Unique pointer to the new object.
    */
    virtual std::unique_ptr<ObsIntegratorBase> clone() const
    { throw std::runtime_error("ObsIntegratorBase::clone(): Not implemented."); };


    /**
    * @brief Virtual destructor.
    */
    virtual ~ObsIntegratorBase() = default;

};

/**
* @}
*/

}

#endif
