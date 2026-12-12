"""Numerical interpretation of OpenSees EXAMPLES/PlaneFrame/quick.in.

The native PlaneFrame model builder creates pattern 1 and passes pattern 0 to
addSP_Constraint and addNodalLoad, which rejects the published supports and
loads. This driver installs the published zero supports as fixed DOFs and
applies the load rows to pattern 1.
"""

from pathlib import Path

import openseespy.opensees as ops


def solve_quick_input(path):
    fields = iter(path.read_text().split())
    node_count, member_count, support_count, constraint_count, load_count = (
        int(next(fields)) for _ in range(5)
    )

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.geomTransf("Linear", 1)
    node_tags = []
    for _ in range(node_count):
        tag = int(next(fields))
        node_tags.append(tag)
        ops.node(tag, float(next(fields)), float(next(fields)))
    member_tags = []
    for _ in range(member_count):
        tag = int(next(fields))
        member_tags.append(tag)
        area, modulus, inertia = (float(next(fields)) for _ in range(3))
        first, second = (int(next(fields)) for _ in range(2))
        ops.element("elasticBeamColumn", tag, first, second, area, modulus, inertia, 1)

    supports = {}
    for _ in range(support_count):
        node, dof = int(next(fields)), int(next(fields))
        assert float(next(fields)) == 0.0
        supports.setdefault(node, [0, 0, 0])[dof] = 1
    for node, flags in supports.items():
        ops.fix(node, *flags)

    for _ in range(constraint_count):
        constrained, retained, rows, columns = (int(next(fields)) for _ in range(4))
        constrained_dofs = [int(next(fields)) + 1 for _ in range(rows)]
        retained_dofs = [int(next(fields)) + 1 for _ in range(columns)]
        for constrained_dof in constrained_dofs:
            terms = []
            for retained_dof in retained_dofs:
                coefficient = float(next(fields))
                if coefficient:
                    terms.extend((retained, retained_dof, -coefficient))
            ops.equationConstraint(constrained, constrained_dof, 1.0, *terms)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for _ in range(load_count):
        tag = int(next(fields))
        ops.load(tag, *(float(next(fields)) for _ in range(3)))
    assert next(fields, None) is None

    ops.constraints("Penalty", 1.0e8, 1.0e8)
    ops.numberer("RCM")
    ops.system("BandSPD")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0, 1, 1.0, 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0

    for tag in node_tags:
        ops.nodeDisp(tag)
    for tag in member_tags:
        ops.eleForce(tag)
    ops.wipe()


if __name__ == "__main__":
    solve_quick_input(Path(__file__).with_name("quick.in"))
