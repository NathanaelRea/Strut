"""Model and node dimensions, tags, coordinates, mass, time and empty responses."""

import numpy as np

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.getNodeTags()
ops.getEleTags()
ops.node(2, np.float64(1.5), 0)
ops.node(1, 0, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.mass(2, np.float64(2.0), 0)
ops.uniaxialMaterial("Elastic", 1, np.float64(120))
ops.element("truss", 15, 1, 2, np.float64(0.5), 1)
ops.element("truss", 12, 1, 2, 0.25, 1)

ops.getNodeTags()
ops.getEleTags()
ops.eleNodes(15)
ops.nodeCoord(2)
ops.nodeCoord(2, 1)
ops.getNDM()
ops.getNDM(2)
ops.getNDF()
ops.getNDF(2)
ops.nodeMass(2)
ops.nodeMass(2, 1)
ops.nodeDisp(2)
ops.nodeVel(2, 1)
ops.nodeAccel(2, 1)
ops.eleResponse(15, "unrecognizedResponse")
ops.getTime()
ops.setTime(np.float64(0.125))
ops.getTime()

ops.wipe()
ops.getTime()
ops.getNDM()
ops.getNDF()
ops.node(7, 0, 0)
ops.getNodeTags()
