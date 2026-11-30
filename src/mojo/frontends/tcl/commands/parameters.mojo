from engine_api.case_builder import CaseBuilder
from engine_api.builder.parameters import (
    define_element_parameter,
    set_element_parameter,
    set_soil_elastic_parameter,
    update_material_stage,
    update_element_parameter,
)
from ..arguments import Raw, Words, integer, number, require, result, word


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "updateMaterialStage":
        require(n == 5, "updateMaterialStage argument form")
        var material_first = word(w, 1) == "-material" and word(w, 3) == "-stage"
        require(
            material_first or (word(w, 1) == "-stage" and word(w, 3) == "-material"),
            "updateMaterialStage flags",
        )
        var first = integer(interp, w, 2)
        var second = integer(interp, w, 4)
        update_material_stage(
            s, first if material_first else second, second if material_first else first
        )
    elif command == "parameter":
        require(n == 5 and word(w, 2) == "element", "parameter argument form")
        var name = word(w, 4)
        var tag = integer(interp, w, 1)
        define_element_parameter(s, tag, integer(interp, w, 3), name)
        result(interp, String(tag))
    elif command == "updateParameter":
        require(n == 3, "updateParameter argument form")
        update_element_parameter(s, integer(interp, w, 1), number(interp, w, 2))
        result(interp, "0")
    elif command == "setParameter":
        require(n >= 6 and word(w, 1) == "-value", "setParameter argument form")
        var name = word(w, n - 1)
        var soil = name in ["G", "K", "cohesion", "E", "nu", "v", "rho"]
        require(soil or name in ["xPerm", "yPerm", "zPerm", "friction"], "setParameter " + name)
        var end = n - 1
        var point = 0
        if soil and n >= 8 and word(w, n - 3) == "material":
            point = integer(interp, w, n - 2)
            if point <= 0:
                return
            end -= 2
        var selection = word(w, 3)
        var ids: List[Int] = []
        if selection == "-eleRange":
            require(end == 6, "setParameter range form")
            var first = integer(interp, w, 4)
            var last = integer(interp, w, 5)
            if soil and first > last:
                swap(first, last)
            for element in s.input.elements:
                if first <= element.id <= last:
                    ids.append(element.id)
        else:
            require(
                selection in ["-ele", "-element"] or (soil and selection == "-eles"),
                "setParameter element selection",
            )
            for i in range(4, end):
                var tag = integer(interp, w, i)
                if tag not in ids:
                    ids.append(tag)
        var value = number(interp, w, 2)
        if soil:
            set_soil_elastic_parameter(s, ids, point, name, value)
            result(interp, "")
        else:
            sort(ids)
            set_element_parameter(s, ids, name, value)
            result(interp, "0")
