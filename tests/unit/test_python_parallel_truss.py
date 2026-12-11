import pytest


class TwoPartitions:
    def Get_rank(self):
        return 0

    def Get_size(self):
        return 2


@pytest.mark.parametrize(
    ("override", "other_mass", "expected"),
    [((), (10.0, 20.0), [20.0, 40.0]), ((2.0,), (3.0, 5.0), [5.0, 5.0])],
)
def test_parallel_shared_node_mass_uses_each_ranks_last_assignment(
    override, other_mass, expected
):
    from strut._native import call
    from strut._parallel import ParallelTruss

    comm = TwoPartitions()
    first = ParallelTruss(comm, call)
    second = ParallelTruss(comm, call)
    model = ("basic", "-ndm", 2, "-ndf", 2)
    try:
        first.dispatch("wipe", ())
        first.dispatch("model", model)
        first.dispatch("node", (1, 0.0, 0.0, "-mass", 10.0, 20.0))
        if override:
            first.dispatch("mass", (1, *override))
        second.dispatch("wipe", ())
        second.dispatch("model", model)
        second.dispatch("node", (1, 0.0, 0.0, "-mass", *other_mass))
        settings = {
            "constraints": ("Transformation",),
            "numberer": ("ParallelPlain",),
            "algorithm": ("Linear",),
            "system": ("MPIDiagonal",),
            "integrator": ("ExplicitDifference",),
            "analysis": ("Transient",),
        }
        first.assemble(
            [
                (rank.model, rank.definitions, rank.masses, rank.patterns, settings)
                for rank in (first, second)
            ]
        )
        assert call("nodeMass", (1,)) == expected
    finally:
        first.dispatch("wipe", ())
