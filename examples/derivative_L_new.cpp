// +=== CLAUDE ADDED (begin): ENTIRE FILE is new, not in main @ e0f667c ===========================+
// ===============================================================================================
// NEW FILE ON BRANCH develop_gopal (does not exist in the original OpenBEM, commit e0f667c)
// All lines of this file are new.
//
// DESCRIPTION
//   Compact check of the analytical shape derivative of the T-EFIE element-pair matrix L^(q,p)
//   (VectorHypersingularShapeOp, Kataja & Toivanen 2013, eqs. 24 and 26) against central finite
//   differences of VectorHypersingularOp, on the sphere of example 1 (250 MHz).
//   One vertex of the pair is moved at a time, by +-h along x, y and z. Prints the 9 x 18 matrix
//   of derivatives (rows 3i+j = entry (i,j) of L^(q,p); columns 3*k+c = coordinate c of the k-th
//   vertex of the pair) from both methods, and their difference.
//   Usage (from the examples directory):  ./derivative_L_new [q] [p] [h]
//   Defaults: q = 0, p = the triangle farthest from q, h = 1e-6 m.
//   Built by the `derivative_L_new` target in CMakeLists.txt. The longer, step-by-step version
//   (several pair types, assembled dL/ds and dZ/ds) is examples/derivative_L.cpp.
// ===============================================================================================

// OpenBEM - Copyright (C) 2026 Shashwat Sharma

// This file is part of OpenBEM.

// OpenBEM is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.

// You should have received a copy of the GNU General Public License along with OpenBEM.
// If not, see <https://www.gnu.org/licenses/>.


/**
* @file Compact verification of the analytical shape derivative of the T-EFIE element-pair
* matrix against central finite differences.
*/

#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cstdlib>
#include <algorithm>

#include "types.hpp"
#include "constants.hpp"

#include "geometry/structure.hpp"
#include "geometry/mesh/mesh_transfer.hpp"
#include "geometry/mesh/triangle_mesh.hpp"

#include "rwg/operators/single_layer.hpp"

using namespace bem;
using namespace bem::rwg;


/**
* @brief Triangle `elem` of the mesh, with the mesh vertex `vert` moved by `delta` (if it belongs to it).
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
* @brief Analytical derivative of L^(q,p) with respect to coordinate `c` of the MESH vertex `vert`:
* the sum of the columns 3*slot + c of the 9 x 18 block `dL` over every slot (vertex copy) of the
* pair that is this mesh vertex. Returns a 3 x 3 matrix.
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


/**
* @brief Prints a 9 x (3 * number of vertices) complex matrix, in groups of three vertices.
*/
void print_block(const std::string& name, const EigMat<Complex>& M, const std::vector<Index>& verts)
{
    std::cout << "\n" << name << std::endl;
    for (std::size_t g = 0; g < verts.size(); g += 3)
    {
        std::cout << "  row (i,j) ";
        for (std::size_t k = g; k < std::min(g + 3, verts.size()); ++k)
            for (const char* ax: {"x", "y", "z"})
                std::cout << std::setw(22) << ("v" + std::to_string(verts[k]) + " " + ax);
        std::cout << std::endl;
        for (Index r = 0; r < 9; ++r)
        {
            std::cout << "  " << r << " (" << r / 3 << "," << r % 3 << ")   ";
            for (std::size_t col = 3 * g; col < 3 * std::min(g + 3, verts.size()); ++col)
            {
                std::ostringstream s;
                s << std::scientific << std::setprecision(3) << std::showpos << M(r, col).real()
                  << M(r, col).imag() << "j";
                std::cout << std::setw(22) << s.str();
            }
            std::cout << std::endl;
        }
    }
}

// program sort of starts execution from here like python 
int main(int argc, char** argv)
{
    std::size_t path_pos = std::string(__FILE__).find_last_of("/");
    std::string path = std::string(__FILE__).substr(0, path_pos) + "/";
// reading the sphere mesh here 
    Structure<TriangleMesh<3>> structure;
    MeshTransfer::read_gmsh_v2(structure, path + "msh/sphere.msh");
    const TriangleMesh<3>& mesh = structure.mesh();

    const Float f = 250e6;
    const Complex k = structure.background_material().k(f);

    // The pair: q from the command line (default 0), p from the command line (default: the
    // triangle whose centroid is farthest from that of q), and the finite-difference step h.
    const Index q = argc > 1 ? std::atol(argv[1]) : 0;
    const EigMatNX<Float, 3> cent = mesh.elem_centroids();
    Index p = 0;
    for (Index t = 0; t < mesh.num_elems(); ++t)
        if ((cent.col(t) - cent.col(q)).norm() > (cent.col(p) - cent.col(q)).norm())
            p = t;
    if (argc > 2)
        p = std::atol(argv[2]);
    const Float h = argc > 3 ? std::atof(argv[3]) : 1e-6;

    // The mesh vertices of the pair, in slot order (v0, v1, v2 of T_q, then those of T_p),
    // each listed once. For a pair without shared vertices these are the 6 slots, so the
    // matrices below are 9 x 18; a shared vertex appears once and its derivative is the sum
    // of its two copies.
    std::vector<Index> verts;
    for (int slot = 0; slot < 6; ++slot)
    {
        const Index v = slot < 3 ? mesh.elems(slot, q) : mesh.elems(slot - 3, p);
        if (std::find(verts.begin(), verts.end(), v) == verts.end())
            verts.push_back(v);
    }
// some prints to add here 
    std::cout << "Sphere of example 1: " << mesh.num_verts() << " vertices, " << mesh.num_elems()
              << " triangles; f = " << f << " Hz, k = " << k.real() << " rad/m" << std::endl;
    std::cout << "Pair (T_q, T_p) = (T" << q << ", T" << p << "):  T_q vertices ("
              << mesh.elems(0, q) << ", " << mesh.elems(1, q) << ", " << mesh.elems(2, q) << "),  T_p vertices ("
              << mesh.elems(0, p) << ", " << mesh.elems(1, p) << ", " << mesh.elems(2, p) << ")" << std::endl;
    std::cout << "Each vertex is moved on its own by +-h = " << h << " m along x, y and z." << std::endl;

    // Analytical: the 9 x 18 block of VectorHypersingularShapeOp, collected per mesh vertex.
    VectorHypersingularOp op_L;
    VectorHypersingularShapeOp op_dL;
    const EigMat<Complex> dL = op_dL.compute(k, mesh.elem_primitive(q), mesh.elem_primitive(p));

    const Index nc = 3 * verts.size();
    EigMat<Complex> an (9, nc), fd (9, nc);
    for (std::size_t kv = 0; kv < verts.size(); ++kv)
        for (int c = 0; c < 3; ++c)
        {
            const EigMat<Complex> a = analytic_vertex_derivative(mesh, q, p, dL, verts[kv], c);
            const EigMat<Complex> d = fd_vertex_derivative(mesh, op_L, k, q, p, verts[kv], c, h);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    an(3 * i + j, 3 * kv + c) = a(i, j);
                    fd(3 * i + j, 3 * kv + c) = d(i, j);
                }
        }

    std::cout << "\nRows: entry (i,j) of L^(q,p), row = 3i+j.  Columns: coordinate x, y, z of each vertex.";
    print_block("ANALYTICAL  dL/dr  (" + std::to_string(9) + " x " + std::to_string(nc) + ")", an, verts);
    print_block("CENTRAL FINITE DIFFERENCE  (L(r+h) - L(r-h)) / 2h  (" + std::to_string(9) + " x "
                + std::to_string(nc) + ")", fd, verts);

    // Errors
    std::cout << std::scientific << std::setprecision(2) << std::noshowpos;
    std::cout << "\nmax |analytical - FD| / max |analytical|        = "
              << (an - fd).cwiseAbs().maxCoeff() / an.cwiseAbs().maxCoeff() << std::endl;
    std::cout << "||analytical - FD||_F / ||analytical||_F         = " << (an - fd).norm() / an.norm() << std::endl;
    std::cout << "per vertex (max over its 3 columns and 9 rows):" << std::endl;
    for (std::size_t kv = 0; kv < verts.size(); ++kv)
        std::cout << "  vertex " << std::setw(4) << verts[kv] << ":  "
                  << (an.middleCols(3 * kv, 3) - fd.middleCols(3 * kv, 3)).cwiseAbs().maxCoeff()
                     / an.cwiseAbs().maxCoeff() << std::endl;
    std::cout << "(Expected: ~1e-10 for a far pair; ~1e-5 for touching pairs, the accuracy of the order-8"
                 " singular quadrature.)" << std::endl;

    return 0;
}
// +=== CLAUDE ADDED (end of the new file) ========================================================+
