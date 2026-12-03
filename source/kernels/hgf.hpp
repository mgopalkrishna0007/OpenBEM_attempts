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
//   Declares HGF::compute_hess(), the Hessian of G = exp(-jkR)/(4 pi R) with respect to the
//   observation point. Only the plain HGF kernel implements it; the singularity-subtracted kernels do
//   not (Hessian moments are only requested for observation points away from the source triangle).
//
// ADDED / CHANGED LINES
//   L103-L123    added    declaration(s) with documentation: compute_hess()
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

#ifndef BEM_KERNEL_HGF_H
#define BEM_KERNEL_HGF_H

#include "types.hpp"
#include "kernels/base.hpp"


namespace bem
{

/**
* \addtogroup kern
* @{
*/

/**
* @brief Class for computing the scalar Green's function for homogeneous, linear, and isotropic materials.
*/
class HGF: public ScalarKernelBase<3>
{
public:

    /**
    * @brief Computes the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Kernel value.
    * @details
    * Computes
    * \f[
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|}
    * \f]
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber.
    */
    EigRowVec<Complex> compute(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;


    /**
    * @brief Computes the gradient of the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Components of the gradient of the kernel.
    * @details
    * Computes
    * \f[
    * \nabla\left(\frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|}\right) =
    * -(\vec{r} - \vec{r}\,')\left(1 + jk|\vec{r} - \vec{r}\,'|\right)
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|^3}
    * \f]
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber.
    */
    EigMatNX<Complex, 3> compute_grad(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;

    // +=== CLAUDE ADDED (begin): 21 lines, not in main @ e0f667c =================================+

    /**
    * @brief Computes the Hessian of the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Unique components of the Hessian, ordered as \f$ (xx, xy, xz, yy, yz, zz) \f$.
    * @details
    * With \f$ \vec{R} = \vec{r} - \vec{r}\,' \f$ and \f$ R = |\vec{R}| \f$, computes
    * \f[
    * \nabla\nabla\left(\frac{e^{-jkR}}{4\pi R}\right) =
    * \frac{e^{-jkR}}{4\pi}\left[\frac{3 + 3jkR - k^2R^2}{R^5}\,\vec{R}\vec{R}^T
    * - \frac{1 + jkR}{R^3}\,\mathbf{I}\right].
    * \f]
    */
    EigMatNX<Complex, 6> compute_hess(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;

    // +=== CLAUDE ADDED (end) ====================================================================+
};


/**
* @brief Class for computing the scalar Green's function for homogeneous, linear, and isotropic materials,
* with the singular term(s) explicitly subtracted out.
*/
class SingularitySubtractedHGF: public ScalarKernelBase<3>
{
public:

    /**
    * @brief Computes the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Kernel value.
    * @details
    * Computes
    * \f[
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|} - \frac{1}{4\pi|\vec{r} - \vec{r}\,'|}
    * \f]
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber.
    */
    EigRowVec<Complex> compute(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;


    /**
    * @brief Computes the gradient of the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Components of the gradient of the kernel.
    * @details
    * Computes
    * \f{align*}{
    * \nabla\left(\frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|}
    * - \frac{1}{4\pi|\vec{r} - \vec{r}\,'|}\right) &=\\
    * -(\vec{r} - \vec{r}\,')&\left[\left(1 + jk|\vec{r} - \vec{r}\,'|\right)
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|^3} -
    * \frac{1}{4\pi|\vec{r} - \vec{r}\,'|^3} - \left(\frac{1}{2}\right)
    * \frac{k^2}{4\pi|\vec{r} - \vec{r}\,'|}\right]
    * \f}
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber.
    */
    EigMatNX<Complex, 3> compute_grad(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;

};


/**
* @brief Class for computing the scalar Green's function for homogeneous, linear, and isotropic materials,
* with the singular term(s) implicitly subtracted using the Taylor series expansion of the kernel.
*/
class SingularitySubtractedTaylorHGF: public ScalarKernelBase<3>
{
public:

    /**
    * @brief Computes the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Kernel value.
    * @details
    * Computes
    * \f[
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|} - \frac{1}{4\pi|\vec{r} - \vec{r}\,'|}
    * \f]
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber. The singular term is never actually computed; it is implicitly
    * subtracted out using the Taylor series expansion
    * \f[
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|} = \frac{1}{4\pi|\vec{r} - \vec{r}\,'|}
    * + \frac{(-jk)}{4\pi} + \frac{(-jk)^2}{4\pi\cdot 2!}|\vec{r} - \vec{r}\,'| + \ldots
    * \f]
    * truncated when the next term is smaller than the tolerance `KERNEL_DEFAULT_TOL` relative to the sum so far.
    */
    EigRowVec<Complex> compute(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;


    /**
    * @brief Computes the gradient of the kernel for given observation and source points.
    * @param[in] r_obs - Observer position vector.
    * @param[in] r_src - Set of source position vectors.
    * @param[in] k - Complex wavenumber.
    * @return Components of the gradient of the kernel.
    * @details
    * Computes
    * \f{align*}{
    * \nabla\left(\frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|}
    * - \frac{1}{4\pi|\vec{r} - \vec{r}\,'|}\right) &=\\
    * -(\vec{r} - \vec{r}\,')&\left[\left(1 + jk|\vec{r} - \vec{r}\,'|\right)
    * \frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|^3} -
    * \frac{1}{4\pi|\vec{r} - \vec{r}\,'|^3} - \left(\frac{1}{2}\right)
    * \frac{k^2}{4\pi|\vec{r} - \vec{r}\,'|}\right]
    * \f}
    * where \f$ \vec{r} \f$ is the observer position vector, \f$ \vec{r}\,' \f$ is the source position vector,
    * and \f$ k \f$ is the complex wavenumber. The singular term is never actually computed; it is implicitly
    * subtracted out using the Taylor series expansion
    * \f[
    * \nabla\left(\frac{e^{-jk|\vec{r} - \vec{r}\,'|}}{4\pi|\vec{r} - \vec{r}\,'|}\right) =
    * -\frac{\vec{r} - \vec{r}\,'}{4\pi|\vec{r} - \vec{r}\,'|}\left[
    * \frac{1}{|\vec{r} - \vec{r}\,'|^2} - \frac{(-jk)^2}{2!} - 2\frac{(-jk)^3}{3!}|\vec{r} - \vec{r}\,'|
     + \ldots\right]
    * \f]
    * truncated when the next term is smaller than the tolerance `KERNEL_DEFAULT_TOL` relative to the sum so far.
    */
    EigMatNX<Complex, 3> compute_grad(
        ConstEigRef<EigColVecN<Float, 3>> r_obs,
        ConstEigRef<EigMatNX<Float, 3>> r_src,
        const Complex k
        ) const override;

};

/**
* @}
*/

}

#ifndef BEM_LINKED
#include "kernels/hgf.cpp"
#endif

#endif
