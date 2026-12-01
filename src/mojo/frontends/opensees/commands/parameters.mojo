from ..reply import Reply
from .nd_materials import handle_soil_parameter
from engine_api.case_builder import CaseBuilder
from engine_api.builder.parameters import (
    define_permeability_parameter,
    set_element_parameter,
    update_material_stage,
    update_element_parameter,
)
from ..args import CommandArgs, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "updateMaterialStage":
        require(n == 5, "updateMaterialStage argument form")
        var material_first = args.word(1) == "-material" and args.word(3) == "-stage"
        require(
            material_first or (args.word(1) == "-stage" and args.word(3) == "-material"),
            "updateMaterialStage flags",
        )
        var first = args.integer(2)
        var second = args.integer(4)
        update_material_stage(
            s, first if material_first else second, second if material_first else first
        )
    elif command == "parameter":
        require(n == 5 and args.word(2) == "element", "parameter argument form")
        var name = args.word(4)
        require(
            name
            in [
                "pressureLowerSide",
                "pressureRightSide",
                "pressureUpperSide",
                "pressureLeftSide",
                "b1",
                "b2",
                "hPerm",
                "vPerm",
                "xPerm",
                "yPerm",
                "zPerm",
                "pressure",
                "rho",
                "stage",
                "Vp",
                "Vs",
            ],
            "parameter " + name,
        )
        var tag = args.integer(1)
        define_permeability_parameter(s, tag, args.integer(3), name)
        return Reply(tag)
    elif command == "updateParameter":
        require(n == 3, "updateParameter argument form")
        update_element_parameter(s, args.integer(1), args.number(2))
        return Reply(0)
    elif command == "setParameter":
        var status = handle_soil_parameter(s, n, args)
        if status:
            return status.take()
        require(n >= 6 and args.word(1) == "-value", "setParameter argument form")
        var name = args.word(n - 1)
        require(
            name in ["xPerm", "yPerm", "zPerm", "friction", "stage"],
            "setParameter " + name,
        )
        var selection = args.word(3)
        var ids: List[Int] = []
        if selection == "-eleRange":
            require(n == 7, "setParameter range form")
            var first = args.integer(4)
            var last = args.integer(5)
            for element in s.input.elements:
                if first <= element.id <= last:
                    ids.append(element.id)
        else:
            require(selection in ["-ele", "-element"], "setParameter element selection")
            for i in range(4, n - 1):
                var tag = args.integer(i)
                if tag not in ids:
                    ids.append(tag)
        sort(ids)
        set_element_parameter(s, ids, name, args.number(2))
        return Reply(0)
    return Reply()
