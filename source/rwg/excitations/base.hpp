// +=== CLAUDE ADDED (begin): 17 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   Adds the optional virtual function ExcitationBase::compute_shape() (default throws): derivatives
//   of the tested excitation of one triangle with respect to its vertex coordinates.
//
// ADDED / CHANGED LINES
//   L41-L42      added    <stdexcept>
//   L101-L119    added    declaration(s) with documentation: compute_shape()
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
* Base class for computing excitation vector coefficients for RWG-based BEM systems.
*/

#ifndef BEM_RWG_EXC_BASE_H
#define BEM_RWG_EXC_BASE_H

// +=== CLAUDE ADDED (begin): 2 lines, not in main @ e0f667c ======================================+
#include <stdexcept>

// +=== CLAUDE ADDED (end) ========================================================================+
#include "types.hpp"
#include "rwg/function_space.hpp"


namespace bem
{
// Forward declarations
template <uint8_t dim> class Triangle;
}


namespace bem::rwg
{

/**
* \addtogroup rwgexc
* @{
*/

/**
* @brief Base class for generating excitation coefficients for RWG-based BEM systems.
*/
class ExcitationBase
{
public:

    /**
    * @brief Returns the degrees of freedom for the testing function space.
    * @return Observation degrees of freedom.
    */
    virtual OperatorDof obs_dof() const = 0;


    /**
    * @brief Computes the excitation coefficients for each degree of freedom associated with
    * the observation triangle.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_tri - Observation triangle in the local coordinate system of `src_tri`.
    * @return Excitation coefficient matrix, where each row corresponds to each degree of freedom
    * associated with `obs_tri`, and each column corresponds to each excitation when there is more
    * than one excitation (i.e., more than one right-hand side). The number of excitations and various
    * other settings should be provided via the inheriting class's methods.
    */
    virtual EigMat<Complex> compute(
        const Complex k,
        const Triangle<3>& obs_tri
        ) = 0;


    /**
    * @brief Returns the number of excitations (right-hand sides) to be generated.
    * @return Number of excitations (right-hand sides).
    */
    virtual Index num_excitations() const = 0;


    // +=== CLAUDE ADDED (begin): 19 lines, not in main @ e0f667c =================================+
    /**
    * @brief Computes the shape derivatives of the tested excitation for a given observation triangle.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_tri - Observation triangle.
    * @return Derivatives of the tested excitation with respect to the vertex coordinates of
    * `obs_tri`. Rows correspond to observation degrees of freedom, and columns are ordered as
    * `9 * excitation + 3 * vertex + component`.
    * @details
    * The testing functions follow the deformation through the Piola transform, as in
    * Kataja and Toivanen, Eng. Anal. Bound. Elem. 37, 2013. Excitations that do not support shape
    * derivatives may leave the default implementation, which throws.
    */
    virtual EigMat<Complex> compute_shape(
        const Complex k,
        const Triangle<3>& obs_tri
        )
    { throw std::runtime_error("ExcitationBase::compute_shape(): Not implemented."); };


    // +=== CLAUDE ADDED (end) ====================================================================+
    /**
    * @brief Virtual destructor.
    */
    virtual ~ExcitationBase() = default;

};

/**
* @}
*/

}

#endif
