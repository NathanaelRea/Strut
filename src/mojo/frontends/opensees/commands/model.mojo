from solver.stochastic_process import StochasticDefinitions
from materials.uniaxial.tester import UniaxialTester
from ..reply import Reply
from ..state import CommandState
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, require, expect, doubles
from sections.tester import SectionTester, is_tester_command
from engine_api.builder.model import declare_model


def handle[
    A: CommandArgs
](mut s: CaseBuilder, mut state: CommandState, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "uniaxialTest" or command.endswith("UniaxialTest"):
        require(state.uniaxial_tester.enabled, "uniaxial tester model required")
        if command == "uniaxialTest":
            expect(n >= 2, "uniaxialTest expects a material tag")
            state.uniaxial_tester.select(args.integer(1), s.input.materials)
            return Reply(clear=True)
        if command == "strainUniaxialTest":
            expect(n >= 2, "strainUniaxialTest expects strain and optional temperature")
            var temperature: Optional[Float64] = None
            if n > 2:
                temperature = args.number(2)
            state.uniaxial_tester.strain(args.number(1), 0.0, temperature)
            return Reply(clear=True)
        return Reply(state.uniaxial_tester.response(command))
    if is_tester_command(command):
        require(state.section_tester.enabled, "sectionTest model required")
        if command == "sectionTest":
            expect(n >= 2, "sectionTest expects a section tag")
            var tag = args.integer(1)
            for section in s.input.sections:
                if section.id == tag:
                    state.section_tester.select(section, s.input)
                    return Reply(clear=True)
            raise Error("unknown section " + String(tag))
        if command == "strainSectionTest":
            expect(n >= 2, "strainSectionTest expects deformations")
            state.section_tester.set_strain(doubles(args, 1, n))
            return Reply(clear=True)
        if command == "responseSectionTest":
            expect(n >= 2, "responseSectionTest expects a response")
            return Reply(state.section_tester.response(args.word(1)))
        return Reply(
            state.section_tester.response(
                "force" if command == "stressSectionTest" else "stiffness"
            )
        )
    if command == "model":
        state.uniaxial_tester.enabled = False
        if n >= 2 and args.word(1) in [
            "test",
            "TestUniaxial",
            "testUniaxial",
            "UniaxialMaterialTest",
        ]:
            state.section_tester.enabled = False
            state.uniaxial_tester = UniaxialTester()
            state.uniaxial_tester.enabled = True
            if n == 3:
                state.uniaxial_tester.commit_interval = args.integer(2)
            declare_model(s, 3, 6)
            return Reply(clear=True)
        if n >= 2 and args.word(1) in [
            "sectionTest",
            "TestSection",
            "testSection",
            "SectionForceDeformationTest",
        ]:
            state.section_tester = SectionTester()
            state.section_tester.enabled = True
            if n == 3:
                state.section_tester.commit_interval = args.integer(2)
            declare_model(s, 3, 6)
            return Reply(clear=True)
        state.section_tester.enabled = False
        expect(n == 4 or n == 6, "expected model basic -ndm <ndm> ?-ndf <ndf>?")
        expect(
            args.word(2) == "-ndm" and (n == 4 or args.word(4) == "-ndf"),
            "expected model basic -ndm <ndm> ?-ndf <ndf>?",
        )
        require(
            args.word(1) in ["basic", "Basic", "BasicBuilder", "basicBuilder"],
            "model builder " + args.word(1),
        )
        var dimension = args.integer(3)
        require(1 <= dimension <= 3, "model dimension " + String(dimension))
        var dofs = args.integer(5) if n == 6 else 0
        if dofs == 0:
            dofs = dimension * (dimension + 1) // 2
        expect(dofs > 0, "model requires positive ndf")
        declare_model(s, dimension, dofs)
    elif command in ["getNDM", "getNDF"]:
        if n > 1:
            var tag = args.integer(1)
            expect(tag in s.nodes and tag not in s.analysis_state.removed_nodes, "unknown node")
            return Reply(s.nodes[tag].coordinate_count if command == "getNDM" else s.nodes[tag].ndf)
        if s.dimension > 0:
            return Reply(s.dimension if command == "getNDM" else s.dofs)
    elif command == "wipe":
        expect(n == 1 or (n == 2 and args.word(1).lower() == "all"), "expected wipe ?all?")
        if s.analysis_state.steps == 0:
            var next_mp_tag = s.next_mp_tag
            var detached = s.mp_detached
            var stochastic = StochasticDefinitions()
            swap(stochastic, s.stochastic)
            stochastic.parameters.clear()
            s = CaseBuilder()
            s.stochastic = stochastic^
            if detached:
                s.mp_detached = True
                s.next_mp_tag = next_mp_tag
            state = CommandState(state.scoped_patterns)
    elif command == "puts":
        require(n == 2 or (n == 3 and (args.word(1) == "stdout" or args.word(1) == "stderr")))
    elif command == "print":
        # Batch conversion records print commands as metadata. The solver ignores it.
        pass
    return Reply()
