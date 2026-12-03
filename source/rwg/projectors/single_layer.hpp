// +=== CLAUDE ADDED (begin): 20 lines, not in main @ e0f667c =====================================+
// ===============================================================================================
// CHANGES ON BRANCH develop_gopal (relative to the original OpenBEM, commit e0f667c)
// Purpose: analytical shape derivatives of the T-EFIE (Kataja & Toivanen, Eng. Anal.
// Bound. Elem. 37, 2013), incl. grad G moments with singularity subtraction.
// Line numbers refer to THIS file, including this header. "added" = new lines;
// "changed" = new lines that replace the original line(s) given in brackets;
// "removed" = original line no longer at that place. All other lines are original.
//
// DESCRIPTION
//   VectorHypersingularProj (the E-field projector of Tefie::j_projector) gets compute_shape() and a
//   new member src_integrator_, initialised in the constructor from the same integrator type as the
//   two existing sub-projectors.
//
// ADDED / CHANGED LINES
//   L245-L246    changed  constructor now also initialises the new member src_integrator_
//                         [replaces original L220]
//   L286-L310    added    declaration(s) with documentation: compute_shape()
//   L317         added    member src_integrator_ (std::shared_ptr<SrcIntegratorBase>)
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
* RWG-based single-layer potential BEM projectors.
*/

#ifndef BEM_RWG_PROJ_SINGLE_LAYER_H
#define BEM_RWG_PROJ_SINGLE_LAYER_H

#include <memory>

#include "types.hpp"
#include "geometry/primitives/triangle.hpp"
#include "rwg/function_space.hpp"
#include "rwg/integrators/src/base.hpp"
#include "rwg/integrators/obs/quadrature.hpp"
#include "rwg/projectors/base.hpp"


namespace bem::rwg
{

/**
* \addtogroup rwgproj
* @{
*/

/**
* @brief Class for computing the vector single-layer potential projector.
*/
class VectorSingleLayerProj: public ProjectorBase
{
public:

    /**
    * @brief Constructs a `VectorSingleLayerProj` object with a specified integration object.
    * @tparam SrcIntegratorType - Type of the source triangle integrator, derived from `SrcIntegratorBase`.
    * @param[in] src_integrator - Integration object for the source triangle (optional).
    */
    template <typename SrcIntegratorType = SrcStrategic>
    VectorSingleLayerProj(const SrcIntegratorType src_integrator = SrcStrategic()):
        src_integrator_(std::make_shared<SrcIntegratorType> (src_integrator)) {};


    /**
    * @brief Returns the degrees of freedom for the expansion function space.
    * @return Source degrees of freedom.
    */
    OperatorDof src_dof() const override { return OperatorDof::EDGE; };


    /**
    * @brief Computes the vector single-layer projector.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_points - Observation coordinates on which to project the generated field.
    * @param[in] src_tri - Source triangle.
    * @return Projected field components at each observation point, for each source triangle edge.
    * @details
    * Computes
    * \f[
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')\,\vec{f_n}(\vec{r}\,')
    * \f]
    * for each source triangle edge \f$ n \f$, where \f$ G(k, \vec{r}, \vec{r}\,') \f$ is a scalar kernel,
    * and \f$ \vec{f_n}(\vec{r}) \f$ is the RWG function associated with edge \f$ n \f$.
    * Rows of the output matrix are ordered by field components and then by observation points, and columns
    * correspond to source edges. I.e., each column of the output looks like
    * \f$ (F_{x1}, F_{y1}, F_{z1}), (F_{x2}, F_{y2}, F_{z2}), \ldots \f$, where
    * \f$ (F_{xi}, F_{yi}, F_{zi}) \f$ are the components of the projected field \f$ \vec{F} \f$
    * defined at the observation point \f$ (x_i, y_i, z_i) \f$.
    */
    EigMat<Complex> compute(
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> obs_points,
        const Triangle<3>& src_tri
        ) override;


protected:

    std::shared_ptr<SrcIntegratorBase> src_integrator_;

};


/**
* @brief Class for computing the scalar single-layer potential projector.
*/
class ScalarSingleLayerProj: public ProjectorBase
{
public:

    /**
    * @brief Constructs a `ScalarSingleLayerProj` object with a specified integration object.
    * @tparam SrcIntegratorType - Type of the source triangle integrator, derived from `SrcIntegratorBase`.
    * @param[in] src_integrator - Integration object for the source triangle (optional).
    */
    template <typename SrcIntegratorType = SrcStrategic>
    ScalarSingleLayerProj(const SrcIntegratorType src_integrator = SrcStrategic()):
        src_integrator_(std::make_shared<SrcIntegratorType> (src_integrator)) {};


    /**
    * @brief Returns the degrees of freedom for the expansion function space.
    * @return Source degrees of freedom.
    */
    OperatorDof src_dof() const override { return OperatorDof::FACE; };


    /**
    * @brief Computes the scalar single-layer projector.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_points - Observation coordinates on which to project the generated field.
    * @param[in] src_tri - Source triangle.
    * @return Projected field at each observation point, for each source triangle edge.
    * @details
    * Computes
    * \f[
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')\,h(\vec{r}\,')
    * \f]
    * where \f$ G(k, \vec{r}, \vec{r}\,') \f$ is a scalar kernel, and \f$ h(\vec{r}) \f$ is the
    * pulse function associated with the source triangle. Rows of the output matrix correspond to
    * observation points.
    */
    EigMat<Complex> compute(
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> obs_points,
        const Triangle<3>& src_tri
        ) override;


protected:

    std::shared_ptr<SrcIntegratorBase> src_integrator_;

};


/**
* @brief Class for computing the gradient of the scalar single-layer potential projector.
*/
class GradScalarSingleLayerProj: public ProjectorBase
{
public:

    /**
    * @brief Constructs a `GradScalarSingleLayerProj` object with a specified integration object.
    * @tparam SrcIntegratorType - Type of the source triangle integrator, derived from `SrcIntegratorBase`.
    * @param[in] src_integrator - Integration object for the source triangle (optional).
    */
    template <typename SrcIntegratorType = SrcStrategic>
    GradScalarSingleLayerProj(const SrcIntegratorType src_integrator = SrcStrategic()):
        src_integrator_(std::make_shared<SrcIntegratorType> (src_integrator)) {};


    /**
    * @brief Returns the degrees of freedom for the expansion function space.
    * @return Source degrees of freedom.
    */
    OperatorDof src_dof() const override { return OperatorDof::FACE; };


    /**
    * @brief Computes the gradient of the scalar single-layer projector.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_points - Observation coordinates on which to project the generated field.
    * @param[in] src_tri - Source triangle.
    * @return Projected field components at each observation point, for each source triangle edge.
    * @details
    * Computes
    * \f[
    * \nabla\int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')\,h(\vec{r}\,')
    * \f]
    * where \f$ G(k, \vec{r}, \vec{r}\,') \f$ is a scalar kernel, and \f$ h(\vec{r}) \f$ is the
    * pulse function associated with the source triangle. Rows of the output matrix are ordered by
    * field components and then by observation points, and columns correspond to source edges.
    * I.e., each column of the output looks like
    * \f$ (F_{x1}, F_{y1}, F_{z1}), (F_{x2}, F_{y2}, F_{z2}), \ldots \f$, where
    * \f$ (F_{xi}, F_{yi}, F_{zi}) \f$ are the components of the gradient of the projected scalar field,
    * defined at the observation point \f$ (x_i, y_i, z_i) \f$.
    */
    EigMat<Complex> compute(
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> obs_points,
        const Triangle<3>& src_tri
        ) override;


protected:

    std::shared_ptr<SrcIntegratorBase> src_integrator_;

};


/**
* @brief Class for computing the vector hypersingular potential projector.
*/
class VectorHypersingularProj: public ProjectorBase
{
public:

    /**
    * @brief Constructs a `VectorHypersingularProj` object with a specified integration object.
    * @tparam SrcIntegratorType - Type of the source triangle integrator, derived from `SrcIntegratorBase`.
    * @param[in] src_integrator - Integration object for the source triangle (optional).
    */
    template <typename SrcIntegratorType = SrcStrategic>
    VectorHypersingularProj(const SrcIntegratorType src_integrator = SrcStrategic()):
        // +=== CLAUDE CHANGED (begin): 2 lines below replace main @ e0f667c line 220: ============+
        // |   original L220: proj_g_(src_integrator), proj_gradg_(src_integrator) {};
        // +--- CLAUDE CHANGED: new code follows --------------------------------------------------+
        proj_g_(src_integrator), proj_gradg_(src_integrator),
        src_integrator_(std::make_shared<SrcIntegratorType> (src_integrator)) {};
        // +=== CLAUDE CHANGED (end) ==============================================================+


    /**
    * @brief Returns the degrees of freedom for the expansion function space.
    * @return Source degrees of freedom.
    */
    OperatorDof src_dof() const override { return OperatorDof::EDGE; };


    /**
    * @brief Computes the vector hypersingular projector.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_points - Observation coordinates on which to project the generated field.
    * @param[in] src_tri - Source triangle.
    * @return Projected field components at each observation point, for each source triangle edge.
    * @details
    * Computes
    * \f{align*}{
    * \int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')\vec{f_n}(\vec{r}\,')\, +
    * \frac{1}{k^2}\nabla\nabla\cdot\int_{\mathrm{src\_tri}} d\mathcal{S}'\,G(k, \vec{r}, \vec{r}\,')
    * \,\vec{f_n}(\vec{r}\,')
    * \f}
    * for each source triangle edge \f$ n \f$, where \f$ G(k, \vec{r}, \vec{r}\,') \f$ is a scalar kernel,
    * and \f$ \vec{f_n}(\vec{r}) \f$ is the RWG function associated with edge \f$ n \f$.
    * Rows of the output matrix are ordered by field components and then by observation points, and columns
    * correspond to source edges. I.e., each column of the output looks like
    * \f$ (F_{x1}, F_{y1}, F_{z1}), (F_{x2}, F_{y2}, F_{z2}), \ldots \f$, where
    * \f$ (F_{xi}, F_{yi}, F_{zi}) \f$ are the components of the projected field \f$ \vec{F} \f$
    * defined at the observation point \f$ (x_i, y_i, z_i) \f$.
    */
    EigMat<Complex> compute(
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> obs_points,
        const Triangle<3>& src_tri
        ) override;


    // +=== CLAUDE ADDED (begin): 25 lines, not in main @ e0f667c =================================+
    /**
    * @brief Computes the shape derivatives of the vector hypersingular projector.
    * @param[in] k - Complex wavenumber.
    * @param[in] obs_points - Observation coordinates on which to project the generated field.
    * @param[in] src_tri - Source triangle.
    * @return Derivatives with respect to the vertex coordinates of `src_tri`; see
    * `ProjectorBase::compute_shape()` for the layout.
    * @details
    * For vertex \f$ m \f$ with hat function \f$ \lambda_m \f$ and a displacement along
    * \f$ \vec{\tau} \f$, the derivative of the projected field is
    * \f[
    * \int d\mathcal{S}'\left[\vec{\tau}\,(\nabla\lambda_m\cdot\vec{f_n})\,G
    * - \vec{f_n}\,\lambda_m\,\nabla G\cdot\vec{\tau}\right]
    * - \frac{\nabla\cdot\vec{f_n}}{k^2}\int d\mathcal{S}'\,\lambda_m\,\nabla\nabla G\cdot\vec{\tau},
    * \f]
    * where \f$ \nabla \f$ acts on the observation point. The observation points must not lie close
    * to the source triangle (e.g. far-field or radar cross-section evaluations).
    */
    EigMat<Complex> compute_shape(
        const Complex k,
        ConstEigRef<EigMatNX<Float, 3>> obs_points,
        const Triangle<3>& src_tri
        ) override;


    // +=== CLAUDE ADDED (end) ====================================================================+
protected:

    VectorSingleLayerProj proj_g_;
    GradScalarSingleLayerProj proj_gradg_;
    // +=== CLAUDE ADDED (begin): 1 line, not in main @ e0f667c ===================================+
    std::shared_ptr<SrcIntegratorBase> src_integrator_;
    // +=== CLAUDE ADDED (end) ====================================================================+

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "rwg/projectors/single_layer.cpp"
#endif

#endif
