// +=== CLAUDE ADDED (begin): 16 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   ProjectorAssembler: declarations of assemble_shape_derivative() and shape_sensitivity().
//
// ADDED / CHANGED LINES
//   L114-L145    added    declaration(s) with documentation: assemble_shape_derivative(),
//                         shape_sensitivity()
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
* Classes for assembling RWG-based BEM projector matrices.
*/

#ifndef BEM_RWG_PROJ_ASSEMBLER_H
#define BEM_RWG_PROJ_ASSEMBLER_H

#include <vector>

#include "types.hpp"
#include "geometry/mesh/triangle_mesh.hpp"
#include "geometry/point_cloud.hpp"
#include "rwg/assemblers/base.hpp"


namespace bem
{
// Forward declarations
template <typename T> class MatrixBase;
template <uint8_t dim> class PointCloud;
}


namespace bem::rwg
{

// Forward declarations
class ProjectorBase;

/**
* \addtogroup assm
* @{
*/

/**
* @brief Class for generating projector matrices for RWG-based systems.
* @tparam obs_dim - Dimension of the projected fields.
*/
template <uint8_t obs_dim = 3>
class ProjectorAssembler: public ProjectorAssemblerBase<obs_dim>
{

    using base = ProjectorAssemblerBase<obs_dim>;

public:

    /**
    * @brief Constructs a `ProjectorAssembler` for given observation points and source mesh.
    * @param[in] obs_cloud - Observation point cloud on which to project fields.
    * @param[in] mesh - Source triangle mesh for which the projector matrix is to be assembled.
    * @param[in] elems - Source triangle indices for which the projector matrix is to be assembled.
    */
    ProjectorAssembler(
        const PointCloud<3>& obs_cloud,
        const TriangleMesh<3>& mesh,
        EigRowVec<Index> elems = EigRowVec<Index>::Zero(1, 0)
        ):
            obs_cloud_(obs_cloud),
            mesh_(mesh),
            elems_(elems)
    {
        if (elems_.cols() == 0)
            elems_ = EigRowVec<Index>::LinSpaced(mesh_.num_elems(), 0, mesh_.num_elems() - 1);
        return;
    };


    /**
    * @brief Assembles the projector matrix for edge-based RWG source functions.
    * @param[out] mat - Matrix to store the assembled projector coefficients, with columns corresponding
    * to source mesh edges, and rows corresponding to observation points.
    * @param[in] op - Projector object that computes the coefficients to assemble into `mat`.
    * @param[in] k - Complex wavenumber.
    */
    void assemble(
        MatrixBase<Complex>& mat,
        ProjectorBase& op,
        const Complex k
        ) override;


    // +=== CLAUDE ADDED (begin): 32 lines, not in main @ e0f667c =================================+
    /**
    * @brief Assembles the shape derivative of the projector matrix for a given vertex velocity field.
    * @param[out] mat - Matrix to store \f$ \partial_s \mathbf{P} \f$, with the same layout as in `assemble()`.
    * @param[in] op - Projector object; must implement `ProjectorBase::compute_shape()`.
    * @param[in] k - Complex wavenumber.
    * @param[in] velocity - Velocity of each mesh vertex (3 x number of vertices).
    */
    void assemble_shape_derivative(
        MatrixBase<Complex>& mat,
        ProjectorBase& op,
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> velocity
        );


    /**
    * @brief Computes the shape sensitivity \f$ \mathbf{y}^T(\partial\mathbf{P}/\partial\vec{r}_v)\,\mathbf{x} \f$
    * with respect to every mesh vertex \f$ \vec{r}_v \f$.
    * @param[in] op - Projector object; must implement `ProjectorBase::compute_shape()`.
    * @param[in] k - Complex wavenumber.
    * @param[in] x - Column vector of source coefficients (one entry per mesh edge).
    * @param[in] y - Column vector of weights for the projected field components.
    * @return Sensitivity with respect to the coordinates of each vertex (3 x number of vertices).
    */
    EigMatNX<Complex, 3> shape_sensitivity(
        ProjectorBase& op,
        const Complex k,
        ConstEigRef<EigColVec<Complex>> x,
        ConstEigRef<EigColVec<Complex>> y
        );


    // +=== CLAUDE ADDED (end) ====================================================================+
protected:

    const PointCloud<3>& obs_cloud_;
    const TriangleMesh<3>& mesh_;
    EigRowVec<Index> elems_;

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "rwg/assemblers/projector_assembler.cpp"
#endif

#endif
