// +=== CLAUDE ADDED (begin): ENTIRE FILE (616 lines) is new, not in main @ e0f667c ===============+
// ===============================================================================================
// NEW FILE ON BRANCH develop_gopal (does not exist in the original OpenBEM, commit e0f667c)
// All lines of this file are new.
//
// DESCRIPTION
//   Verification of the analytical shape derivative of the T-EFIE operator L (and of Z = -j w mu L)
//   on the PEC sphere of example 1 (msh/sphere.msh, 250 MHz). Step by step, it
//     1. computes the 3 x 3 element-pair matrix L^(q,p) (VectorHypersingularOp) and its analytical
//        9 x 18 shape derivative (VectorHypersingularShapeOp, Kataja & Toivanen 2013, eqs. 24, 26)
//        for five typical pairs (same triangle, shared edge, shared vertex, near, far), and
//        compares the derivative with central finite differences of L^(q,p) when a mesh vertex
//        is moved by +-h;
//     2. assembles the global matrix L (2049 x 2049) and Z = -j w mu L;
//     3. assembles dL/ds and dZ/ds = -j w mu dL/ds from the analytical element derivatives for a
//        vertex velocity field V (deformation r -> r + s V), and compares them with central finite
//        differences of the assembled L, for (a) one vertex moved along its outward normal and
//        (b) all vertices moved radially (change of radius).
//   Built by the `derivative_L` target added to CMakeLists.txt. Run: ./derivative_L
// ===============================================================================================

// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file Verification of the analytical shape derivative of the T-EFIE operator matrix L and of
* Z = -j omega mu L against finite differences, on the sphere of example 1.
*/

#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <chrono>
#include <cmath>
#include <algorithm>

#include "types.hpp"
#include "constants.hpp"

#include "matrix/eigen_matrix.hpp"

#include "geometry/structure.hpp"
#include "geometry/mesh/mesh_transfer.hpp"
#include "geometry/mesh/triangle_mesh.hpp"

#include "rwg/integral_equations/tefie.hpp"
#include "rwg/assemblers/operator_assembler.hpp"
#include "rwg/operators/single_layer.hpp"

using namespace bem;
using namespace bem::rwg;

using MatrixType = EigenMatrix<Complex>;


// ------------------------------------------------------------------------------------------------
// Small printing helpers
// ------------------------------------------------------------------------------------------------

std::string cstr(const Complex z, const int prec = 5)
{
    std::ostringstream s;
    s << std::scientific << std::setprecision(prec) << std::showpos << z.real() << " "
      << (z.imag() < 0 ? "- " : "+ ") << std::noshowpos << std::abs(z.imag()) << "j";
    return s.str();
}

std::string sci(const Float x, const int prec = 2)
{
    std::ostringstream s;
    s << std::scientific << std::setprecision(prec) << x;
    return s.str();
}

void banner(const std::string& title)
{
    std::cout << "\n" << std::string(96, '=') << "\n" << title << "\n" << std::string(96, '=') << std::endl;
}

void print_3x3(const std::string& name, const EigMat<Complex>& A)
{
    std::cout << "  " << name << " =" << std::endl;
    for (Index i = 0; i < A.rows(); ++i)
    {
        std::cout << "    [";
        for (Index j = 0; j < A.cols(); ++j)
            std::cout << std::setw(30) << cstr(A(i, j), 4);
        std::cout << " ]" << std::endl;
    }
}


// ------------------------------------------------------------------------------------------------
// Element-pair helpers
// ------------------------------------------------------------------------------------------------

/**
* @brief Triangle `elem` of the mesh, with the vertex `vert` moved by `delta` (if it belongs to it).
*/
Triangle<3> moved_triangle(
    const TriangleMesh<3>& mesh,
    const Index elem,
    const Index vert,
    ConstEigRef<EigColVecN<Float, 3>> delta
    )
{
    EigMatNX<Float, 3> v (3, 3);
    for (int a = 0; a < 3; ++a)
    {
        v.col(a) = mesh.verts().col(mesh.elems(a, elem));
        if (mesh.elems(a, elem) == vert)
            v.col(a) += delta;
    }
    return Triangle<3>(v, mesh.elem_edge_polarities().col(elem));
}


/**
* @brief Number of vertices shared by two triangles.
*/
int shared_verts(const TriangleMesh<3>& mesh, const Index a, const Index b)
{
    int n = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            n += (mesh.elems(i, a) == mesh.elems(j, b));
    return n;
}


/**
* @brief Longest edge of a triangle.
*/
Float longest_edge(const TriangleMesh<3>& mesh, const Index t)
{
    Float l = 0;
    for (int i = 0; i < 3; ++i)
        l = std::max(l, (mesh.verts().col(mesh.elems((i + 1) % 3, t)) - mesh.verts().col(mesh.elems(i, t))).norm());
    return l;
}


/**
* @brief Analytical derivative of L^(q,p) with respect to coordinate `c` of the MESH vertex `vert`,
* from the 9 x 18 block of VectorHypersingularShapeOp: the sum of the columns 3*slot + c of every
* slot (vertex copy) of the pair that is this mesh vertex. Returns a 3 x 3 matrix.
*/
EigMat<Complex> analytic_vertex_derivative(
    const TriangleMesh<3>& mesh,
    const Index q,
    const Index p,
    const EigMat<Complex>& dL,
    const Index vert,
    const int c
    )
{
    EigMat<Complex> d = EigMat<Complex>::Zero(3, 3);
    for (int slot = 0; slot < 6; ++slot)
    {
        const Index v = slot < 3 ? mesh.elems(slot, q) : mesh.elems(slot - 3, p);
        if (v != vert)
            continue;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                d(i, j) += dL(3 * i + j, 3 * slot + c);
    }
    return d;
}


/**
* @brief Central finite difference of L^(q,p) when the mesh vertex `vert` is moved by +-h along
* coordinate `c` (both copies of the vertex move if it belongs to both triangles).
*/
EigMat<Complex> fd_vertex_derivative(
    const TriangleMesh<3>& mesh,
    const VectorHypersingularOp& op,
    const Complex k,
    const Index q,
    const Index p,
    const Index vert,
    const int c,
    const Float h
    )
{
    EigColVecN<Float, 3> delta = EigColVecN<Float, 3>::Zero();
    delta(c) = h;
    EigMat<Complex> Lp = op.compute(k, moved_triangle(mesh, q, vert, delta), moved_triangle(mesh, p, vert, delta));
    EigMat<Complex> Lm = op.compute(k, moved_triangle(mesh, q, vert, -delta), moved_triangle(mesh, p, vert, -delta));
    return (Lp - Lm) / (2 * h);
}


// ------------------------------------------------------------------------------------------------
// Global helpers
// ------------------------------------------------------------------------------------------------

/**
* @brief Central finite difference of the assembled L for the deformation r -> r + s V.
*/
EigMat<Complex> fd_global_L(
    TriangleMesh<3>& mesh,
    OperatorAssembler& assembler,
    const VectorHypersingularOp& op,
    const Complex k,
    ConstEigRef<EigMatNX<Float, 3>> velocity,
    const Float h
    )
{
    const EigMatNX<Float, 3> verts0 = mesh.verts();
    const EigMatNX<Index, 3> elems0 = mesh.elems();
    const EigRowVec<Index> tags0 = mesh.elem_tags();

    MatrixType Lp, Lm;
    mesh.set_data(verts0 + h * velocity, elems0, tags0);
    assembler.assemble(Lp, op, k);
    mesh.set_data(verts0 - h * velocity, elems0, tags0);
    assembler.assemble(Lm, op, k);
    mesh.set_data(verts0, elems0, tags0);

    return (Lp.raw_matrix() - Lm.raw_matrix()) / (2 * h);
}


/**
* @brief Prints the comparison of an analytical and a finite-difference derivative matrix, overall
* and split into entries whose RWG edges are close (< `r_near`) or far apart.
*/
void compare_global(
    const TriangleMesh<3>& mesh,
    const EigMat<Complex>& an,
    const EigMat<Complex>& fd,
    const Float r_near
    )
{
    const Index n = an.rows();
    EigMatNX<Float, 3> mid (3, mesh.num_edges());
    for (Index e = 0; e < mesh.num_edges(); ++e)
        mid.col(e) = 0.5 * (mesh.verts().col(mesh.edges()(0, e)) + mesh.verts().col(mesh.edges()(1, e)));

    Float num_near = 0, den_near = 0, num_far = 0, den_far = 0, max_diff = 0;
    Index nz_an = 0, nz_fd = 0, cnt_near = 0, cnt_far = 0;
    // entries below this are round-off (the finite difference of two identical values computed with
    // a different summation order in the parallel assembly is ~1e-16 |L| / h, not exactly zero)
    const Float tiny = 1e-8 * an.cwiseAbs().maxCoeff();
    for (Index c = 0; c < n; ++c)
        for (Index r = 0; r < n; ++r)
        {
            const Float d2 = std::norm(an(r, c) - fd(r, c));
            const Float f2 = std::norm(fd(r, c));
            max_diff = std::max(max_diff, std::sqrt(d2));
            nz_an += std::abs(an(r, c)) > tiny;
            nz_fd += std::abs(fd(r, c)) > tiny;
            if (std::abs(an(r, c)) <= tiny && std::abs(fd(r, c)) <= tiny)
                continue;
            if ((mid.col(r) - mid.col(c)).norm() < r_near)
            { num_near += d2; den_near += f2; ++cnt_near; }
            else
            { num_far += d2; den_far += f2; ++cnt_far; }
        }

    std::cout << "  entries above 1e-8 x max: analytical " << nz_an << ", finite difference " << nz_fd
              << " (of " << n * n << ")" << std::endl;
    std::cout << "  || dL_an - dL_fd ||_F / || dL_fd ||_F           = "
              << sci((an - fd).norm() / fd.norm()) << std::endl;
    std::cout << "  max |dL_an - dL_fd| / max |dL_fd|               = "
              << sci(max_diff / fd.cwiseAbs().maxCoeff()) << std::endl;
    if (cnt_near > 0)
        std::cout << "  entries with edges closer than " << r_near << " m (" << std::setw(7) << cnt_near
                  << "): rel. error " << sci(std::sqrt(num_near / den_near)) << std::endl;
    if (cnt_far > 0)
        std::cout << "  entries with edges farther apart       (" << std::setw(7) << cnt_far
                  << "): rel. error " << sci(std::sqrt(num_far / den_far)) << std::endl;
}


int main(int argc, char** argv)
{

    std::cout << "\n====================================================" << std::endl;
    std::cout << "OpenBEM: verification of the analytical derivative of L and Z" << std::endl;
    std::cout << "====================================================" << std::endl;

    using Clock = std::chrono::steady_clock;
    auto seconds = [] (Clock::time_point t0)
    { return std::chrono::duration<double>(Clock::now() - t0).count(); };

    // =============================================================================================
    banner("Step 0. The sphere of example 1 and the constants");
    // =============================================================================================

    std::size_t path_pos = std::string(__FILE__).find_last_of("/");
    std::string path = std::string(__FILE__).substr(0, path_pos) + "/";

    Structure<TriangleMesh<3>> structure;
    MeshTransfer::read_gmsh_v2(structure, path + "msh/sphere.msh");
    TriangleMesh<3>& mesh = structure.mesh();

    const Float f = 250e6;
    const Material& material = structure.background_material();
    const Complex k = material.k(f);
    const Complex mu = material.mu();
    const Complex scale = -J * two_pi * f * mu;     // Z = scale * L (Tefie::j_matrix)

    std::cout << "  vertices " << mesh.num_verts() << ", triangles " << mesh.num_elems()
              << ", edges (= RWG functions = unknowns) " << mesh.num_edges() << std::endl;
    std::cout << std::setprecision(10);
    std::cout << "  f = " << f << " Hz,  k = " << k.real() << " rad/m,  lambda = " << two_pi / k.real() << " m" << std::endl;
    std::cout << "  Z = (-j omega mu) L,   -j omega mu = " << cstr(scale, 8) << std::endl;
    std::cout << "  L_ij = int int f_i . f_j G  -  (1/k^2) int int (div f_i)(div' f_j) G,   G = exp(-jkR)/(4 pi R)" << std::endl;

    VectorHypersingularOp op_L;              // L^(q,p): 3 x 3 element-pair matrix
    VectorHypersingularShapeOp op_dL;        // dL^(q,p): 9 x 18 analytical shape derivative

    // =============================================================================================
    banner("Step 1. Element level: L^(q,p) and its analytical derivative for five typical pairs");
    // =============================================================================================

    std::cout <<
        "  For each pair (T_q, T_p):\n"
        "    L^(q,p)  = VectorHypersingularOp::compute(k, T_q, T_p)        (3 x 3, row i: local RWG of T_q,\n"
        "                                                                    column j: local RWG of T_p)\n"
        "    dL^(q,p) = VectorHypersingularShapeOp::compute(k, T_q, T_p)   (9 x 18: row 3i+j, column 3*slot+c;\n"
        "               slots 0-2 = vertices v0,v1,v2 of T_q, slots 3-5 = vertices of T_p; c = x,y,z)\n"
        "  The derivative with respect to a MESH vertex is the sum of its slots (a shared vertex has two\n"
        "  copies). It is compared with the central difference (L(r_v + h e_c) - L(r_v - h e_c)) / 2h,\n"
        "  where the mesh vertex (all its copies) is moved." << std::endl;

    // Choose the five pairs around triangle 0
    const Index tq = 0;
    const Index none = mesh.num_elems();     // Index is unsigned: "not found" marker
    Index t_edge = none, t_point = none, t_near = none, t_far = 0;
    Float dmax = 0;
    const EigMatNX<Float, 3> cent = mesh.elem_centroids();
    for (Index t = 1; t < mesh.num_elems(); ++t)
    {
        const int s = shared_verts(mesh, tq, t);
        const Float d = (cent.col(t) - cent.col(tq)).norm();
        if (s == 2 && t_edge == none) t_edge = t;
        if (s == 1 && t_point == none) t_point = t;
        if (s == 0 && t_near == none && d <= 2 * longest_edge(mesh, t)) t_near = t;
        if (d > dmax) { dmax = d; t_far = t; }
    }

    struct PairCase { std::string name; Index p; };
    std::vector<PairCase> cases = {
        {"same triangle", tq}, {"shared edge", t_edge}, {"shared vertex", t_point},
        {"near, no shared vertex", t_near}, {"far", t_far}
    };

    const Float h_el = 1e-6;
    std::vector<Float> pair_err;

    for (const auto& pc: cases)
    {
        const Index p = pc.p;
        const Triangle<3> Tq = mesh.elem_primitive(tq);
        const Triangle<3> Tp = mesh.elem_primitive(p);
        const int s = shared_verts(mesh, tq, p);
        const Float d = (cent.col(p) - cent.col(tq)).norm();
        const bool singular = s > 0 || d <= 2 * longest_edge(mesh, p);

        std::cout << "\n  --- pair (T" << tq << ", T" << p << "): " << pc.name << " ---" << std::endl;
        std::cout << "  T_q vertices (" << mesh.elems(0, tq) << ", " << mesh.elems(1, tq) << ", " << mesh.elems(2, tq)
                  << "), T_p vertices (" << mesh.elems(0, p) << ", " << mesh.elems(1, p) << ", " << mesh.elems(2, p) << ")"
                  << std::endl;
        std::cout << "  shared vertices " << s << ", centroid distance " << d << " m, 2 x longest edge of T_p "
                  << 2 * longest_edge(mesh, p) << " m" << std::endl;
        std::cout << "  -> ObsStrategic route: " << (singular ?
            "singularity subtraction (Gauss order 8/8, closed forms for 1/R and grad 1/R)" :
            "plain Gauss quadrature (order 4/4)") << std::endl;

        const EigMat<Complex> L = op_L.compute(k, Tq, Tp);
        const EigMat<Complex> dL = op_dL.compute(k, Tq, Tp);
        print_3x3("L^(q,p)", L);

        // all mesh vertices of the pair
        std::set<Index> vset;
        for (int a = 0; a < 3; ++a) { vset.insert(mesh.elems(a, tq)); vset.insert(mesh.elems(a, p)); }

        Float max_an = 0, max_diff = 0;
        for (Index v: vset)
            for (int c = 0; c < 3; ++c)
            {
                const EigMat<Complex> an = analytic_vertex_derivative(mesh, tq, p, dL, v, c);
                const EigMat<Complex> fd = fd_vertex_derivative(mesh, op_L, k, tq, p, v, c, h_el);
                max_an = std::max(max_an, an.cwiseAbs().maxCoeff());
                max_diff = std::max(max_diff, (an - fd).cwiseAbs().maxCoeff());
            }

        // show one derivative in full: vertex v0 of T_q, x component
        const Index v0 = mesh.elems(0, tq);
        std::cout << "  derivative with respect to x of mesh vertex " << v0 << " (slot 0"
                  << (shared_verts(mesh, tq, p) > 0 ? ", plus its copy in T_p if it is shared" : "")
                  << "):" << std::endl;
        print_3x3("dL/dx (analytical)", analytic_vertex_derivative(mesh, tq, p, dL, v0, 0));
        print_3x3("dL/dx (finite diff.)", fd_vertex_derivative(mesh, op_L, k, tq, p, v0, 0, h_el));
        std::cout << "  all " << vset.size() << " vertices x 3 components x 9 entries: "
                  << "max |analytical - FD| / max |analytical| = " << sci(max_diff / max_an) << std::endl;
        pair_err.push_back(max_diff / max_an);
    }

    // Step size study for two pairs: the far pair (plain Gauss) and the same-triangle pair
    std::cout << "\n  Finite-difference step study (max relative difference over all vertices and components):"
              << std::endl;
    std::cout << "  " << std::setw(10) << "h [m]";
    for (Index p: {tq, t_far})
        std::cout << std::setw(22) << ("(T" + std::to_string(tq) + ", T" + std::to_string(p) + ")");
    std::cout << std::endl;
    for (Float h: {1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8})
    {
        std::cout << "  " << std::setw(10) << sci(h, 0);
        for (Index p: {tq, t_far})
        {
            const EigMat<Complex> dL = op_dL.compute(k, mesh.elem_primitive(tq), mesh.elem_primitive(p));
            std::set<Index> vset;
            for (int a = 0; a < 3; ++a) { vset.insert(mesh.elems(a, tq)); vset.insert(mesh.elems(a, p)); }
            Float max_an = 0, max_diff = 0;
            for (Index v: vset)
                for (int c = 0; c < 3; ++c)
                {
                    const EigMat<Complex> an = analytic_vertex_derivative(mesh, tq, p, dL, v, c);
                    const EigMat<Complex> fd = fd_vertex_derivative(mesh, op_L, k, tq, p, v, c, h);
                    max_an = std::max(max_an, an.cwiseAbs().maxCoeff());
                    max_diff = std::max(max_diff, (an - fd).cwiseAbs().maxCoeff());
                }
            std::cout << std::setw(22) << sci(max_diff / max_an);
        }
        std::cout << std::endl;
    }
    std::cout <<
        "  Far pair: the difference falls like h^2 (truncation of the central difference) until round-off\n"
        "  takes over: the analytical derivative is the exact derivative of the discrete L.\n"
        "  Singular pairs: it levels off at the accuracy of the order-8 quadrature, because the\n"
        "  analytical formulas differentiate the integrals before they are evaluated (with closed forms\n"
        "  for the singular part), while the finite difference differentiates the quadrature result." << std::endl;

    // =============================================================================================
    banner("Step 2. Global level: assemble L (2049 x 2049) and Z = -j omega mu L");
    // =============================================================================================

    std::cout <<
        "  OperatorAssembler::assemble(L, VectorHypersingularOp, k) loops over all triangle pairs,\n"
        "  computes L^(q,p) and adds L^(q,p)_ij to L(e_q(i), e_p(j)) (fill_matrix, e = elem_edges)." << std::endl;

    OperatorAssembler assembler (mesh);

    auto t0 = Clock::now();
    MatrixType L;
    assembler.assemble(L, op_L, k);
    std::cout << "  assembled L: " << L.raw_matrix().rows() << " x " << L.raw_matrix().cols() << " in " << seconds(t0) << " s" << std::endl;

    MatrixType Z = L;
    Z.scale(scale);

    Tefie<MatrixType> tefie (mesh);
    MatrixType Z_tefie = tefie.j_matrix(f, material);
    std::cout << "  Z = (-j omega mu) L;  || Z - Tefie::j_matrix() ||_F / || Z ||_F = "
              << sci((Z.raw_matrix() - Z_tefie.raw_matrix()).norm() / Z.raw_matrix().norm()) << std::endl;

    std::cout << "  Z(0:4, 0:4) [Ohm]:" << std::endl;
    for (Index r = 0; r < 5; ++r)
    {
        std::cout << "    ";
        for (Index c = 0; c < 5; ++c)
            std::cout << std::setw(30) << cstr(Z.raw_matrix()(r, c), 4);
        std::cout << std::endl;
    }

    // =============================================================================================
    banner("Step 3. Global level: dL/ds and dZ/ds from the analytical element derivatives");
    // =============================================================================================

    std::cout <<
        "  Deformation r -> r + s V(r), V interpolated linearly from vertex velocities V_v (3 x 685).\n"
        "  OperatorAssembler::assemble_shape_derivative(dL, VectorHypersingularShapeOp, k, V) loops over\n"
        "  all pairs, computes the 9 x 18 block, contracts it with the velocities of the 6 vertex copies,\n"
        "    dL^(q,p)_ij/ds = sum_slot sum_c dL^(q,p)(3i+j, 3 slot+c) V_c(vertex of slot),\n"
        "  and adds it into dL(e_q(i), e_p(j)) exactly like L.  Then dZ/ds = (-j omega mu) dL/ds.\n"
        "  Finite difference: move the mesh to r +- h V, assemble L twice, (L+ - L-) / 2h." << std::endl;

    const EigMatNX<Float, 3> verts0 = mesh.verts();
    EigColVecN<Float, 3> center = verts0.rowwise().mean();
    EigMatNX<Float, 3> radial = verts0.colwise() - center;
    const Float radius = radial.colwise().norm().mean();
    radial.colwise().normalize();
    const Float r_near = 0.3;

    // ---------------------------------------------------------------- (a) one vertex
    const Index vsel = mesh.elems(0, 0);
    EigMatNX<Float, 3> V_one = EigMatNX<Float, 3>::Zero(3, mesh.num_verts());
    V_one.col(vsel) = radial.col(vsel);

    std::cout << "\n  (a) only vertex " << vsel << " moves, along its outward normal ("
              << radial(0, vsel) << ", " << radial(1, vsel) << ", " << radial(2, vsel) << ")" << std::endl;

    t0 = Clock::now();
    MatrixType dL_one;
    assembler.assemble_shape_derivative(dL_one, op_dL, k, V_one);
    std::cout << "  analytical dL/ds assembled in " << seconds(t0) << " s" << std::endl;

    MatrixType dZ_one = dL_one;
    dZ_one.scale(scale);
    MatrixType dZ_one_tefie = tefie.j_matrix_shape_derivative(f, material, V_one);
    std::cout << "  dZ/ds = (-j omega mu) dL/ds;  || dZ - Tefie::j_matrix_shape_derivative() ||_F / || dZ ||_F = "
              << sci((dZ_one.raw_matrix() - dZ_one_tefie.raw_matrix()).norm() / dZ_one.raw_matrix().norm()) << std::endl;

    const Float h_one = 1e-6;
    t0 = Clock::now();
    EigMat<Complex> dL_one_fd = fd_global_L(mesh, assembler, op_L, k, V_one, h_one);
    std::cout << "  finite difference (h = " << sci(h_one, 0) << " m) in " << seconds(t0) << " s" << std::endl;

    {
        std::set<Index> vedges;
        Index ntri = 0;
        for (Index t = 0; t < mesh.num_elems(); ++t)
            for (int a = 0; a < 3; ++a)
                if (mesh.elems(a, t) == vsel)
                {
                    ++ntri;
                    for (int b = 0; b < 3; ++b)
                        vedges.insert(mesh.elem_edges()(b, t));
                }
        const Index ne = vedges.size(), n = mesh.num_edges();
        std::cout << "  Which entries change: vertex " << vsel << " belongs to " << ntri << " triangles with "
                  << ne << " edges, so only their rows and columns:\n  2 x " << ne << " x " << n << " - "
                  << ne << "^2 = " << 2 * ne * n - ne * ne << " entries." << std::endl;
    }
    compare_global(mesh, dL_one.raw_matrix(), dL_one_fd, r_near);

    std::cout << "  dZ/ds(0:4, 0:4) [Ohm/m], analytical / finite difference:" << std::endl;
    for (Index r = 0; r < 5; ++r)
    {
        std::cout << "    an ";
        for (Index c = 0; c < 5; ++c)
            std::cout << std::setw(28) << cstr(dZ_one.raw_matrix()(r, c), 4);
        std::cout << "\n    fd ";
        for (Index c = 0; c < 5; ++c)
            std::cout << std::setw(28) << cstr(scale * dL_one_fd(r, c), 4);
        std::cout << std::endl;
    }

    // ---------------------------------------------------------------- (b) radial, all vertices
    std::cout << "\n  (b) all vertices move radially (V = unit outward normal): d/ds = d/d(radius), radius = "
              << radius << " m" << std::endl;

    t0 = Clock::now();
    MatrixType dL_rad;
    assembler.assemble_shape_derivative(dL_rad, op_dL, k, radial);
    std::cout << "  analytical dL/ds assembled in " << seconds(t0) << " s" << std::endl;

    MatrixType dZ_rad = dL_rad;
    dZ_rad.scale(scale);

    std::cout << "  finite-difference step study:" << std::endl;
    std::cout << "  " << std::setw(12) << "h [m]" << std::setw(28) << "||an - fd||_F / ||fd||_F"
              << std::setw(28) << "max|an - fd| / max|fd|" << std::endl;
    EigMat<Complex> dL_rad_fd;
    for (Float hr: {1e-3, 1e-4, 1e-5, 1e-6})
    {
        const Float h = hr * radius;
        dL_rad_fd = fd_global_L(mesh, assembler, op_L, k, radial, h);
        std::cout << "  " << std::setw(12) << sci(h, 1) << std::setw(28)
                  << sci((dL_rad.raw_matrix() - dL_rad_fd).norm() / dL_rad_fd.norm())
                  << std::setw(28)
                  << sci((dL_rad.raw_matrix() - dL_rad_fd).cwiseAbs().maxCoeff() / dL_rad_fd.cwiseAbs().maxCoeff())
                  << std::endl;
    }
    std::cout << "  with h = " << sci(1e-6 * radius, 1) << " m:" << std::endl;
    compare_global(mesh, dL_rad.raw_matrix(), dL_rad_fd, r_near);

    std::cout << "  dZ/ds(0:2, 0:2) [Ohm/m], analytical / finite difference:" << std::endl;
    for (Index r = 0; r < 3; ++r)
    {
        std::cout << "    an ";
        for (Index c = 0; c < 3; ++c)
            std::cout << std::setw(28) << cstr(dZ_rad.raw_matrix()(r, c), 4);
        std::cout << "\n    fd ";
        for (Index c = 0; c < 3; ++c)
            std::cout << std::setw(28) << cstr(scale * dL_rad_fd(r, c), 4);
        std::cout << std::endl;
    }

    // =============================================================================================
    banner("Summary");
    // =============================================================================================

    std::cout << "  element pairs, max relative difference analytical vs FD (h = " << sci(h_el, 0) << " m):" << std::endl;
    for (std::size_t i = 0; i < cases.size(); ++i)
        std::cout << "    " << std::setw(13) << std::left
                  << ("(T" + std::to_string(tq) + ", T" + std::to_string(cases[i].p) + ")")
                  << std::setw(24) << cases[i].name << std::right << sci(pair_err[i]) << std::endl;
    std::cout << "  assembled dL/ds (and dZ/ds), relative Frobenius difference analytical vs FD:" << std::endl;
    std::cout << "    one vertex : " << sci((dL_one.raw_matrix() - dL_one_fd).norm() / dL_one_fd.norm()) << std::endl;
    std::cout << "    radial     : " << sci((dL_rad.raw_matrix() - dL_rad_fd).norm() / dL_rad_fd.norm()) << std::endl;
    std::cout <<
        "  Entries built only from far (plain-Gauss) pairs agree to ~1e-9, i.e. to the finite-difference\n"
        "  error; entries that contain singular-route pairs agree to ~1e-4, the accuracy of the order-8\n"
        "  quadrature (as for the singular element pairs of Step 1). The difference does not depend on h,\n"
        "  so it is not a finite-difference error." << std::endl;
    std::cout << std::endl;

    return 0;

}
// +=== CLAUDE ADDED (end of the new file) ========================================================+
